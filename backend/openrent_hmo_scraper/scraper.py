# scraper.py
import importlib.util
import random
import re
import time
from urllib.parse import urljoin, urlencode

from bs4 import BeautifulSoup
import requests

try:
    from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential
except ImportError:  # Allow running backend pytest without workspace member's venv
    def retry_if_exception(predicate):
        return predicate

    def stop_after_attempt(max_attempts: int):
        return max_attempts

    def wait_exponential(multiplier: float = 1, min: float = 1, max: float = 60):
        return (multiplier, min, max)

    def retry(*, wait, stop, retry, reraise=True, before_sleep=None):
        import functools

        max_attempts = stop if isinstance(stop, int) else 5

        def decorator(fn):
            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                for attempt in range(1, max_attempts + 1):
                    try:
                        return fn(*args, **kwargs)
                    except Exception as exc:
                        if attempt >= max_attempts or not retry(exc):
                            raise

                        class _Outcome:
                            def exception(self):
                                return exc

                        class _State:
                            attempt_number = attempt
                            outcome = _Outcome()

                        state = _State()
                        if callable(wait):
                            delay = float(wait(state))
                        else:
                            mult, min_wait, max_wait = wait if isinstance(wait, tuple) else (2, 2, 60)
                            delay = sorted((min_wait, mult * (2 ** (attempt - 1)), max_wait))[1]
                        if before_sleep is not None:
                            before_sleep(state)
                        if delay > 0:
                            time.sleep(delay)
            return wrapper

        return decorator

from config import BASE_URL, DEFAULT_PARAMS, MAX_PAGES, MIN_REQUEST_DELAY, REQUEST_DELAY, SEARCH_PATH, USER_AGENT


NON_RETRYABLE_STATUS_CODES = frozenset({400, 403, 404, 410})

_PROPERTY_IDS_RE = re.compile(r"PROPERTYIDS\s*=\s*\[([^\]]*)\]")
_LISTING_ID_RE = re.compile(r"/(\d{5,9})/?(?:[?#].*)?$")


def parse_property_ids(html: str) -> list[int] | None:
    """Every advert id in the search's results, from the page's PROPERTYIDS array.

    OpenRent embeds the whole result set (all pages, ordered by distance) in the first
    search page, so one request lists every advert in the area. None when the array
    isn't there (page layout changed): the caller then falls back to pagination."""
    m = _PROPERTY_IDS_RE.search(html or "")
    if not m:
        return None
    out, seen = [], set()
    for tok in m.group(1).split(","):
        tok = tok.strip()
        if tok.isdigit() and int(tok) not in seen:
            seen.add(int(tok))
            out.append(int(tok))
    return out


def listing_id_from_url(url: str) -> int | None:
    m = _LISTING_ID_RE.search(str(url or ""))
    return int(m.group(1)) if m else None


class ListingGoneError(Exception):
    """Raised immediately for permanently unavailable listings (404/410)."""

    def __init__(self, url: str, status_code: int):
        self.url = url
        self.status_code = status_code
        super().__init__(f"HTTP {status_code} for {url}")


def bs_parser_name() -> str:
    """Use lxml when installed for 4-10x faster HTML parsing, else html.parser."""
    return "lxml" if importlib.util.find_spec("lxml") is not None else "html.parser"


def is_retryable_request_error(exc: BaseException) -> bool:
    """Retry network errors, 429, and 5xx; fail fast on 400/403/404/410."""
    if isinstance(exc, ListingGoneError):
        return False
    if isinstance(exc, requests.exceptions.HTTPError) and exc.response is not None:
        return exc.response.status_code not in NON_RETRYABLE_STATUS_CODES
    return isinstance(exc, requests.exceptions.RequestException)


def retry_wait_seconds(retry_state) -> float:
    """Wait helper for tenacity: skip extra sleep on 429 (pacer already cooled down)."""
    exc = retry_state.outcome.exception() if getattr(retry_state, "outcome", None) else None
    if (
        isinstance(exc, requests.exceptions.HTTPError)
        and getattr(exc, "response", None) is not None
        and exc.response.status_code == 429
    ):
        return 0.0
    attempt = max(1, int(getattr(retry_state, "attempt_number", 1)))
    return min(15.0, 2.0 * (2 ** (attempt - 1)))


def _parse_retry_after(response) -> float | None:
    raw = response.headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


class AdaptivePacer:
    """Shared request pacer: separates one-off 429 cooldowns from steady-state delay."""

    def __init__(
        self,
        base_delay: float = REQUEST_DELAY,
        min_delay: float = MIN_REQUEST_DELAY,
        max_delay: float = 10.0,
        cooldown_cap: float = 45.0,
        jitter: float = 0.5,
        sleep_fn=None,
    ):
        self.base_delay = max(0.0, float(base_delay))
        self.min_delay = max(0.0, min(float(min_delay), self.base_delay)) if self.base_delay > 0 else 0.0
        self.max_delay = max(float(max_delay), self.base_delay)
        self.cooldown_cap = max(0.0, float(cooldown_cap))
        self.jitter = max(0.0, float(jitter)) if self.base_delay > 0 else 0.0
        self.current_delay = self.base_delay
        self._consecutive_429 = 0
        self._success_streak = 0
        self._last_request_at = 0.0
        self._sleep = sleep_fn or time.sleep

    def wait(self) -> None:
        if self.current_delay <= 0 or self._last_request_at <= 0:
            self._last_request_at = time.monotonic()
            return
        target_delay = self.current_delay
        if self.jitter > 0:
            target_delay = max(0.5, target_delay + random.uniform(-self.jitter, self.jitter))
        elapsed = time.monotonic() - self._last_request_at
        remaining = target_delay - elapsed
        if remaining > 0:
            self._sleep(remaining)
        self._last_request_at = time.monotonic()

    def on_success(self) -> None:
        self._consecutive_429 = 0
        self._success_streak += 1
        if self.current_delay > self.base_delay and self._success_streak >= 5:
            self.current_delay = max(self.base_delay, round(self.current_delay - 0.5, 2))
            self._success_streak = 0
        elif self.min_delay > 0 and self._success_streak >= 25 and self.current_delay > self.min_delay:
            self.current_delay = max(self.min_delay, round(self.current_delay * 0.9, 2))
            self._success_streak = 0

    def on_rate_limit(self, retry_after: float | None = None) -> float:
        self._success_streak = 0
        self._consecutive_429 += 1
        if retry_after is not None:
            cooldown = min(self.cooldown_cap, max(0.0, float(retry_after)))
        else:
            cooldown = min(self.cooldown_cap, 20.0 + (self._consecutive_429 - 1) * 10.0)
        # Bump steady-state spacing modestly (capped at max_delay=10s) rather than locking at 60s
        self.current_delay = min(self.max_delay, max(self.base_delay, round(self.current_delay + 1.0, 2)))
        if cooldown > 0:
            self._sleep(cooldown)
        self._last_request_at = time.monotonic()
        return self.current_delay

    def on_server_error(self) -> None:
        self._success_streak = 0
        self.current_delay = min(self.max_delay, round(self.current_delay + 1.5, 2))


class OpenRentScraper:
    def __init__(
        self,
        base_url=BASE_URL,
        search_path=SEARCH_PATH,
        params=None,
        session=None,
        pacer: AdaptivePacer | None = None,
        timeout: int = 25,
    ):
        self.base_url = base_url
        self.search_path = search_path
        self.params = dict(params or DEFAULT_PARAMS)
        self.session = session or requests.Session()
        if "User-Agent" not in self.session.headers:
            self.session.headers.update({"User-Agent": USER_AGENT})
        self.pacer = pacer or AdaptivePacer()
        self.timeout = timeout
        self.last_pages_scanned = 0

    def _build_url(self, page=None):
        """Construct the full search URL with query parameters."""
        params = self.params.copy()
        if page and page > 1:
            params["skip"] = str((page - 1) * 20)  # OpenRent uses skip=20, 40...
        query_string = urlencode(params)
        return urljoin(self.base_url, f"{self.search_path}?{query_string}")

    @retry(
        wait=retry_wait_seconds,
        stop=stop_after_attempt(5),
        retry=retry_if_exception(is_retryable_request_error),
        reraise=True,
        before_sleep=lambda retry_state: print(
            f"Retrying search page after error (attempt {retry_state.attempt_number}): "
            f"{retry_state.outcome.exception()}"
        ),
    )
    def fetch_search_page(self, page=1):
        """Fetch a single search results page and return the HTML content."""
        url = self._build_url(page)
        print(f"Fetching: {url}")
        self.pacer.wait()
        response = self.session.get(url, timeout=self.timeout)
        if response.status_code == 429:
            retry_after = _parse_retry_after(response)
            print(f"Rate-limited (429). Retry-After: {retry_after if retry_after is not None else 'unspecified (adaptive cooldown)'}")
            self.pacer.on_rate_limit(retry_after=retry_after)
            response.raise_for_status()
        if response.status_code >= 500:
            self.pacer.on_server_error()
            response.raise_for_status()
        response.raise_for_status()
        self.pacer.on_success()
        return response.text

    def get_listing_links(self, html):
        """Extract individual property listing URLs from a search results page."""
        soup = BeautifulSoup(html, bs_parser_name())
        links = []
        seen = set()
        for a in soup.select("a"):
            href = a.get("href")
            if not href:
                continue
            if '/property/' in href or '/property-to-rent/' in href:
                full_url = urljoin(self.base_url, href)
                if full_url not in seen:
                    seen.add(full_url)
                    links.append(full_url)
        return links

    def scrape_ids(self, stop_check=None) -> tuple[list[int] | None, list[str]]:
        """(every advert id in the area, the links on the first page). One request."""
        if stop_check and stop_check():
            return None, []
        html = self.fetch_search_page(1)
        self.last_pages_scanned = 1
        ids = parse_property_ids(html)
        links = self.get_listing_links(html)
        if ids is not None:
            print(f"Search lists {len(ids)} advert id(s) (1 page fetched)")
        return ids, links

    def scrape_all(
        self,
        max_pages=MAX_PAGES,
        known_urls=None,
        stop_after_known_pages: int | None = None,
        eligible_fn=None,
        stop_check=None,
    ):
        """Iterate through search pages, stopping early once recent pages contain only known URLs."""
        all_links = []
        seen_in_crawl = set()
        consecutive_known_pages = 0
        pages_scanned = 0
        page = 1

        while True:
            if stop_check and stop_check():
                print("Stop requested before next search page.")
                break
            if max_pages and page > max_pages:
                break

            html = self.fetch_search_page(page)
            pages_scanned += 1
            links = self.get_listing_links(html)
            if not links:
                print(f"No more listings found on page {page}. Stopping.")
                break

            new_on_page = 0
            for link in links:
                if link not in seen_in_crawl:
                    seen_in_crawl.add(link)
                    all_links.append(link)
                    if known_urls is not None:
                        is_eligible = True if eligible_fn is None else eligible_fn(link)
                        if is_eligible and link not in known_urls:
                            new_on_page += 1

            if known_urls is not None and stop_after_known_pages and stop_after_known_pages > 0:
                if new_on_page == 0:
                    consecutive_known_pages += 1
                    if consecutive_known_pages >= stop_after_known_pages:
                        print(
                            f"Stopping pagination at page {page}: "
                            f"{consecutive_known_pages} consecutive pages with no new eligible listings."
                        )
                        break
                else:
                    consecutive_known_pages = 0

            page += 1

        self.last_pages_scanned = pages_scanned
        print(f"Total unique listings found: {len(all_links)} ({pages_scanned} page(s) scanned)")
        return all_links
