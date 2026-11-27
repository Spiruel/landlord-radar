# scraper.py
import time
import requests
from urllib.parse import urljoin, urlencode
from config import BASE_URL, SEARCH_PATH, DEFAULT_PARAMS, REQUEST_DELAY, MAX_PAGES, USER_AGENT

class OpenRentScraper:
    def __init__(self, base_url=BASE_URL, search_path=SEARCH_PATH, params=None):
        self.base_url = base_url
        self.search_path = search_path
        self.params = params or DEFAULT_PARAMS
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})

    def _build_url(self, page=None):
        """Construct the full search URL with query parameters."""
        params = self.params.copy()
        if page and page > 1:
            params["skip"] = str((page - 1) * 20)  # OpenRent uses skip=20, 40...
        query_string = urlencode(params)
        return urljoin(self.base_url, f"{self.search_path}?{query_string}")

    from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

    @retry(
        wait=wait_exponential(multiplier=2, min=REQUEST_DELAY, max=120),
        stop=stop_after_attempt(7),
        retry=retry_if_exception_type(requests.exceptions.RequestException),
        reraise=True,
        before_sleep=lambda retry_state: print(
            f"Retrying after error (attempt {retry_state.attempt_number}): "
            f"{retry_state.outcome.exception()}"
        )
    )
    def fetch_search_page(self, page=1):
        """Fetch a single search results page and return the HTML content."""
        url = self._build_url(page)
        print(f"Fetching: {url}")
        response = self.session.get(url, timeout=30)
        if response.status_code == 429:
            retry_after = int(response.headers.get("Retry-After", 60))
            print(f"Rate-limited (429). Retry-After: {retry_after}s")
            time.sleep(retry_after)
        response.raise_for_status()
        time.sleep(REQUEST_DELAY)  # be polite
        return response.text

    def get_listing_links(self, html):
        """Extract individual property listing URLs from a search results page."""
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        links = []
        # OpenRent property cards usually have 'a' tags with class 'pli' or similar.
        # This is a heuristic; adjust selectors as needed.
        for a in soup.select("a"):
            href = a.get("href")
            if href and ('/property/' in href or '/property-to-rent/' in href) and href not in links:
                full_url = urljoin(self.base_url, href)
                links.append(full_url)
        return links

    def scrape_all(self, max_pages=MAX_PAGES):
        """Iterate through pages, collect all listing links, and return them."""
        all_links = []
        page = 1
        while True:
            if max_pages and page > max_pages:
                break
            html = self.fetch_search_page(page)
            links = self.get_listing_links(html)
            if not links:
                print(f"No more listings found on page {page}. Stopping.")
                break
            all_links.extend(links)
            page += 1
        # Remove duplicates while preserving order
        unique_links = list(dict.fromkeys(all_links))
        print(f"Total unique listings found: {len(unique_links)}")
        return unique_links
