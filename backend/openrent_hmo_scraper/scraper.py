# scraper.py
import importlib.util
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
        mult, min_wait, max_wait = wait if isinstance(wait, tuple) else (2, 2, 60)

        def decorator(fn):
            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                for attempt in range(1, max_attempts + 1):
                    try:
                        return fn(*args, **kwargs)
                    except Exception as exc:
                        if attempt >= max_attempts or not retry(exc):
                            raise
                        delay = sorted((min_wait, mult * (2 ** (attempt - 1)), max_wait))[1]
                        if before_sleep is not None:
                            class _Outcome:
                                def exception(self):
                                    return exc
                            class _State:
                                attempt_number = attempt
                                outcome = _Outcome()
                            before_sleep(_State())
                        time.sleep(delay)
            return wrapper

        return decorator

from config import BASE_URL, DEFAULT_PARAMS, MAX_PAGES, REQUEST_DELAY, SEARCH_PATH, USER_AGENT


NON_RETRYABLE_STATUS_CODES = frozenset({400, 403, 404, 410})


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


class AdaptivePacer:
    """Shared request pacer that speeds up when healthy and backs off on 429/5xx."""

    def __init__(
        self,
        base_delay: float = REQUEST_DELAY,
        min_delay: float = 1.0,
        max_delay: float = 60.0,
        sleep_fn=None,
    ):
        self.base_delay = max(0.0, float(base_delay))
        self.min_delay = max(0.0, min(float(min_delay), self.base_delay)) if self.base_delay > 0 else 0.0
        self.max_delay = max(float(max_delay), self.base_delay)
        self.current_delay = self.base_delay
        self._success_streak = 0
        self._last_request_at = 0.0
        self._sleep = sleep_fn or time.sleep

    def wait(self) -> None:
        if self.current_delay <= 0 or self._last_request_at <= 0:
            self._last_request_at = time.monotonic()
            return
        elapsed = time.monotonic() - self._last_request_at
        remaining = self.current_delay - elapsed
        if remaining > 0:
            self._sleep(remaining)
        self._last_request_at = time.monotonic()

    def on_success(self) -> None:
        self._success_streak += 1
        if self.current_delay > self.base_delay and self._success_streak >= 10:
            self.current_delay = max(self.base_delay, self.current_delay * 0.85)
            self._success_streak = 0
        elif self.min_delay > 0 and self._success_streak >= 25 and self.current_delay > self.min_delay:
            self.current_delay = max(self.min_delay, self.current_delay * 0.9)
            self._success_streak = 0

    def on_rate_limit(self, retry_after: float | None = None) -> float:
        self._success_streak = 0
        backoff = max(self.current_delay * 2.0, float(retry_after or 30.0))
        self.current_delay = min(self.max_delay, max(self.base_delay, backoff))
        wait_for = min(self.max_delay, float(retry_after)) if retry_after else self.current_delay
        if wait_for > 0:
            self._sleep(wait_for)
        self._last_request_at = time.monotonic()
        return self.current_delay

    def on_server_error(self) -> None:
        self._success_streak = 0
        self.current_delay = min(self.max_delay, max(self.base_delay * 2.0, self.current_delay * 1.5))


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
        wait=wait_exponential(multiplier=2, min=REQUEST_DELAY, max=120),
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
            retry_after_raw = response.headers.get("Retry-After")
            retry_after = float(retry_after_raw) if retry_after_raw and retry_after_raw.isdigit() else 60.0
            print(f"Rate-limited (429). Retry-After: {retry_after}s")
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
