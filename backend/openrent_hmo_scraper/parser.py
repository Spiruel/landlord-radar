# parser.py
import hashlib
import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup
import requests

from config import REQUEST_DELAY, USER_AGENT
from scraper import (
    AdaptivePacer,
    ListingGoneError,
    _parse_retry_after,
    bs_parser_name,
    is_retryable_request_error,
    retry,
    retry_if_exception,
    retry_wait_seconds,
    stop_after_attempt,
)


class PropertyParser:
    def __init__(
        self,
        base_url,
        session=None,
        pacer: AdaptivePacer | None = None,
        timeout: int = 20,
    ):
        self.base_url = base_url
        self.session = session or requests.Session()
        if "User-Agent" not in self.session.headers:
            self.session.headers.update({"User-Agent": USER_AGENT})
        self.pacer = pacer or AdaptivePacer(base_delay=REQUEST_DELAY)
        self.timeout = timeout

    @retry(
        wait=retry_wait_seconds,
        stop=stop_after_attempt(5),
        retry=retry_if_exception(is_retryable_request_error),
        reraise=True,
        before_sleep=lambda retry_state: print(
            f"Retrying property fetch after error (attempt {retry_state.attempt_number}): "
            f"{retry_state.outcome.exception()}"
        ),
    )
    def fetch_property_page(self, url):
        """Fetch and return the HTML of a property page."""
        return self.fetch_property_page_with_url(url)[1]

    def fetch_property_by_id(self, listing_id):
        """(advert URL after OpenRent's redirect, HTML) for a bare advert id."""
        return self.fetch_property_page_with_url(f"{self.base_url.rstrip('/')}/{int(listing_id)}")

    def fetch_property_page_with_url(self, url):
        """(final URL after redirects, HTML) of a property page."""
        self.pacer.wait()
        response = self.session.get(url, timeout=self.timeout)
        if response.status_code in (404, 410):
            raise ListingGoneError(url, response.status_code)
        if response.status_code == 429:
            retry_after = _parse_retry_after(response)
            print(f"Rate-limited (429) on {url}. Retry-After: {retry_after if retry_after is not None else 'unspecified (adaptive cooldown)'}")
            self.pacer.on_rate_limit(retry_after=retry_after)
            response.raise_for_status()
        if response.status_code >= 500:
            self.pacer.on_server_error()
            response.raise_for_status()
        response.raise_for_status()
        self.pacer.on_success()
        return (getattr(response, "url", None) or url), response.text

    def parse_property(self, url, html):
        """Extract property details from the HTML."""
        soup = BeautifulSoup(html, bs_parser_name())
        lat, lng = self._get_lat_lng(soup)

        data = {
            "url": url,
            "title": self._get_title(soup),
            "price": self._get_price(soup),
            "location": self._get_location(soup),
            "bedrooms": self._get_bedrooms(soup),
            "bathrooms": self._get_bathrooms(soup),
            "property_type": self._get_property_type(soup),
            "description": self._get_description(soup),
            "features": self._get_features(soup),
            "epc_rating": self._get_epc_rating(soup),
            "date_available": self._get_date_available(soup),
            "is_hmo": self._is_hmo(soup),
            "landlord_id": self._get_landlord_id(soup),
            "landlord_name": self._get_landlord_name(soup),
            "lat": lat,
            "lng": lng,
            "raw_html_sha256": (
                hashlib.sha256(html.encode("utf-8", errors="replace")).hexdigest()
                if html is not None
                else None
            ),
        }
        return data

    def _get_title(self, soup):
        tag = soup.find("h1")
        return tag.get_text(strip=True) if tag else None

    def _get_price(self, soup):
        if soup.title:
            match = re.search(r'£([\d,.]+)', soup.title.get_text())
            if match:
                return f"£{match.group(1)}"
        return None

    def _get_location(self, soup):
        # The title usually contains the full location
        return self._get_title(soup)

    def _get_bedrooms(self, soup):
        rooms_td = soup.find(string=re.compile('Bedrooms', re.I))
        if rooms_td and rooms_td.parent and rooms_td.parent.parent:
            text = rooms_td.parent.parent.get_text(strip=True)
            digits = ''.join(filter(str.isdigit, text))
            if digits:
                return int(digits)
        
        # Fallback to title
        title = self._get_title(soup)
        if title:
            match = re.search(r'(\d+)\s+Bed', title, re.I)
            if match:
                return int(match.group(1))
        return None

    def _get_bathrooms(self, soup):
        rooms_td = soup.find(string=re.compile('Bathrooms', re.I))
        if rooms_td and rooms_td.parent and rooms_td.parent.parent:
            text = rooms_td.parent.parent.get_text(strip=True)
            digits = ''.join(filter(str.isdigit, text))
            if digits:
                return int(digits)
        return None

    def _get_property_type(self, soup):
        title = self._get_title(soup)
        if title:
            if 'Flat' in title or 'Apartment' in title:
                return 'Flat'
            elif 'House' in title:
                return 'House'
            elif 'Room' in title:
                return 'Room'
        return None

    def _get_description(self, soup):
        """The advert's full text (#descriptionText). The meta description is only a
        ~150-character teaser ending "...", and everything that reads the advert (who
        lives there, a resident landlord, a family let) needs the whole of it; the
        teaser is a fallback for a page without the full text."""
        full = soup.find(id="descriptionText")
        if full is not None:
            text = re.sub(r"[ \t]+", " ", full.get_text("\n", strip=True)).strip()
            if text:
                return text
        desc = soup.find('meta', property='og:description') or soup.find('meta', attrs={'name': 'twitter:description'})
        if desc:
            return desc.get('content')
        return None

    def _get_features(self, soup):
        """The property's "Features" table - real markup verified against
        sample.html: a series of <tr><td class="fw-medium">Label</td>
        <td>Value</td></tr> rows ("Furnishing" -> "Furnished", "EPC
        Rating" -> "C", etc; some values are an SVG tick/cross icon
        rather than text, e.g. "Fireplace", which get_text() on the value
        cell would return as "" - excluded rather than kept as an empty
        string, which would otherwise silently pollute the "Label: " join
        below with a trailing colon and nothing after it). Was a stub
        returning [] unconditionally until this session - a real gap:
        _get_epc_rating below existed only because it needed dedicated,
        structured access to one specific row (see its own docstring for
        why), but every OTHER feature was previously discarded outright.
        """
        features = []
        for label_cell in soup.find_all("td", class_="fw-medium"):
            value_cell = label_cell.find_next_sibling("td")
            if not value_cell:
                continue
            label = label_cell.get_text(strip=True)
            value = value_cell.get_text(strip=True)
            if label and value:
                features.append(f"{label}: {value}")
        return features

    def _get_epc_rating(self, soup):
        """The advert's own self-reported EPC rating letter, from the
        Features table (real markup verified against sample.html: a
        "EPC Rating" label cell followed by a sibling cell containing just
        the band letter, e.g. "C"). A dedicated extractor rather than
        parsing it back out of _get_features' "Label: Value" strings,
        since landlord_radar.openrent needs this as a clean, typed
        Listing.epc_band value for actual identity matching (see that
        module's own docstring) - the same reason landlord_id/lat/lng got
        dedicated columns instead of living only inside a generic blob.

        Real gap this closes: OpenRent surfaces this on every listing that
        has one (verified: https://www.openrent.co.uk/property-to-rent/
        romford/3-bed-terraced-house-high-road-rm6/2981297 shows "EPC
        Rating E" in its own Features table) - it was never captured at
        all before this session, so Listing.epc_band was always None on
        every real scraped listing, and text_rules.check_mees (which reads
        exactly that field) was permanently dormant on real data despite
        being fully implemented.
        """
        label_cell = soup.find("td", class_="fw-medium", string=re.compile(r"EPC\s*Rating", re.I))
        if not label_cell:
            return None
        value_cell = label_cell.find_next_sibling("td")
        if not value_cell:
            return None
        value = value_cell.get_text(strip=True)
        return value or None

    def _get_date_available(self, soup):
        return None

    def _get_landlord_id(self, soup):
        """OpenRent property pages link to /messagelandlord/<id>.

        CORRECTION (verified against real scraped data, not just
        sample.html): that id is NOT a stable, persistent per-landlord
        account id - it is numerically identical to the property's own
        listing id on every real row checked (e.g. .../3020676 links to
        /messagelandlord/3020676) - it's a /messagelandlord/<property-id>
        route, one per listing. So this value is unique per listing by
        construction and useless for clustering listings by landlord;
        _get_landlord_name's display name, despite being weaker in
        principle (collision-prone, page-structure-dependent), is the only
        field this scraper exposes that actually repeats across a real
        landlord's several properties - see landlord_radar.store.
        flagged_landlord_concentration, which groups on it instead. Kept
        here only as a per-listing reference id, not a landlord identity.
        """
        link = soup.find("a", href=re.compile(r"/messagelandlord/(\d+)"))
        if link:
            match = re.search(r"/messagelandlord/(\d+)", link["href"])
            if match:
                return match.group(1)
        return None

    def _get_landlord_name(self, soup):
        """Best-effort display name (e.g. "Chi Z.") from the "Meet the
        Landlord" card. Weaker than an id in principle - depends on page
        structure, not just a URL pattern, and two different real
        landlords could in theory share a display name - but prefer THIS
        for matching across a landlord's several properties, not
        _get_landlord_id: see that method's docstring for why its value is
        actually a per-listing id, not a per-landlord one, despite the
        name."""
        heading = soup.find("h2", string=re.compile(r"Meet the Landlord", re.I))
        if not heading:
            return None
        container = heading.find_parent("div", class_="vstack")
        if not container:
            return None
        name_tag = container.find("p", class_=re.compile("fw-medium"))
        return name_tag.get_text(strip=True) if name_tag else None

    def _get_lat_lng(self, soup):
        """Coordinates from the embedded map div's data-lat/data-lng
        attributes. Verified against a real saved property page
        (sample.html): <div id="map" data-lat="55.909714"
        data-lng="-3.223556" ...>.

        Captured because it's present even on adverts that withhold the
        street number (every real one scraped this session) - it's the
        one route back to real building-level identification for this
        source, via a UPRN gazetteer. Nothing on the landlord_radar side
        resolves these to anything yet: that needs an OS Open UPRN
        download (not yet obtained) to match against, and this project's
        own rule is not to guess at a schema for a dataset nobody has
        looked at - see landlord_radar.schema.Listing's lat/lng fields.
        This function only captures what's on the page; it stays inert
        downstream until that dataset exists.
        """
        div = soup.find("div", id="map")
        if not div:
            return None, None
        try:
            return float(div["data-lat"]), float(div["data-lng"])
        except (KeyError, ValueError, TypeError):
            return None, None

    def _is_hmo(self, soup):
        """Heuristic: check if description or title mentions HMO indicators."""
        text = ""
        desc = self._get_description(soup)
        if desc:
            text += desc.lower()
        title = self._get_title(soup)
        if title:
            text += title.lower()

        # Whole words only: "Richmond" and "Highmore" are not HMOs.
        return bool(re.search(r"\b(?:hmo|house in multiple occupation|house share|room only|"
                              r"multiple occupancy|sharers)\b", text))
