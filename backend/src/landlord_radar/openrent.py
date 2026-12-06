"""Parse the DuckDB output produced by the (separate, unrun-by-this-codebase)
openrent_hmo_scraper tool into canonical Listings.

This module only reads an already-written database file; it never fetches
anything itself and never runs that scraper, per the acquisition/analysis
split in README's "Scraping" section - the same split ingest.py and
pdf_tables.py follow for registers. The scraper's own storage.py owns that
file (openrent_hmo_scraper/hmo_properties.db by default): this module opens
it read-only, so it can never block or corrupt a scrape that's still
running, and never writes to it.

Table/column names below (the ``properties`` table: url, title, price,
location, bedrooms, bathrooms, property_type, description, features,
epc_rating, date_available, is_hmo, landlord_id, landlord_name, lat, lng,
last_seen) are verified against openrent_hmo_scraper/storage.py's init_db/
save_property, not guessed - unlike propertydata.py's stub, whose upstream
response shape was never seen. Worth knowing about that source: "location"
is currently always identical to "title" (the scraper's
PropertyParser._get_location just calls _get_title, so this module strips
the listing-type prefix itself - see _strip_listing_type_prefix); "features"
and "epc_rating" were BOTH stubs (always [] / always NULL) until this
session - real listing pages surface a "Features" table including an "EPC
Rating" row (verified against a real listing this session:
openrent.co.uk/property-to-rent/romford/3-bed-terraced-house-high-road-
rm6/2981297 shows "EPC Rating E"), which Listing.epc_band (and by
extension text_rules.check_mees, which reads it directly) was permanently
dormant on real data without; and "landlord_id" (parsed from OpenRent's
/messagelandlord/<id> link) is NOT a stable per-landlord advertiser id -
verified against real scraped data, it is numerically identical to the
listing's own URL id on every row checked, i.e. a per-property route, not
a persistent account id. "landlord_name" (a display name like "Chi Z." -
truncated, not guaranteed unique) is weaker in principle but is the field
that actually repeats across a real landlord's several properties on real
data - see triage._dedup_same_property and store.
flagged_landlord_concentration, both of which key on it instead. "lat"/
"lng" (from the listing's embedded map - see openrent_hmo_scraper/
parser.py's _get_lat_lng) are captured but not consumed by anything in
this codebase yet: resolving them to a UPRN needs an OS Open UPRN
download this project doesn't have, so Listing.lat/lng just pass through
for now, ready for whenever that dataset is obtained.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path

import duckdb
import pandas as pd

from .normalise import normalise_address
from .schema import Listing, Tenure


def parse_price(price_str: str | None) -> float | None:
    if not price_str:
        return None
    # Extract numbers, removing commas (e.g., "£2,400 per month" -> 2400.0)
    match = re.search(r'£?([\d,]+(\.\d{2})?)', price_str)
    if match:
        try:
            return float(match.group(1).replace(',', ''))
        except ValueError:
            pass
    return None


def extract_listing_id(url: str | None) -> str:
    """A stable id for a listing, preferring OpenRent's own property number.

    The fallback must be deterministic - hashing with the builtin hash()
    would give the same URL a different id on every process run (Python
    randomises string hashing per-process by default), silently breaking
    anything that relies on a listing keeping the same id across runs:
    re-triaging the same database twice, or deduplicating against a later
    scrape (see store.upsert_listings, which relies on exactly that).
    """
    if not url:
        return f"openrent-nourl-{hashlib.sha1(b'').hexdigest()[:12]}"
    match = re.search(r'/(\d+)/?$', url)
    if match:
        return f"openrent-{match.group(1)}"
    return f"openrent-{hashlib.sha1(url.encode('utf-8')).hexdigest()[:12]}"


# OpenRent titles - what the scraper's "location" field actually contains,
# per the module docstring - lead with a listing-type descriptor before the
# real address: "Room in a Shared House, Castle St, SK3" or "5 Bed Semi-
# Detached House, Boddens Hill Road, SK4". Left in, normalise_address()
# parses that descriptor as the street ("in a shared house", "bed semi-
# detached house") instead of the real one - verified against a sample of
# real scraped titles, not assumed. This strips one leading segment
# matching a known listing-type pattern; a title with no boilerplate, or a
# format not covered here, is left alone rather than guessed at.
_TITLE_PREFIX_RE = re.compile(
    r"^(?:\d+\s*bed\b[^,]*|room in a shared (?:house|flat)|studio\b[^,]*)\s*,\s*",
    re.IGNORECASE,
)


def _strip_listing_type_prefix(raw: str) -> str:
    return _TITLE_PREFIX_RE.sub("", raw, count=1)


_SELF_CONTAINED_RE = re.compile(r"\b(?<!not )(?<!non-)(?<!non )self[- ]?contained\b", re.IGNORECASE)
# Anything that says the unit shares a home, or is one of several let separately in it.
_SHARED_RE = re.compile(
    r"\b(?:shar(?:e|es|ed|ing)|sharers?|housemates?|flatmates?|communal|room[- ]by[- ]room|"
    r"per (?:room|person)|each)\b|£\s?[\d,]+(?:\.\d+)?\s*(?:pcm|pm)?\s*each",
    re.IGNORECASE)


def _self_contained_room(description: str | None) -> bool:
    """A "room" advert whose text says the unit is self-contained ("self-contained
    studio with its own kitchen and shower room") and never that anything is shared:
    one household, not a room in an HMO. Self-contained units are outside the HMO
    rules here (README, known limitations), so this must stay narrow: a self-contained
    studio "in a three-bedroom apartment let room by room", or sharing a kitchen, stays
    a room."""
    text = description or ""
    return bool(_SELF_CONTAINED_RE.search(text)) and not _SHARED_RE.search(text)


def _tenure_from_text(title: str, is_hmo: bool, description: str | None = None) -> Tenure:
    """Tenure from OpenRent's title, whose part before the first comma is the listing
    type: "Room in a Shared House", "Studio Flat", "Bedsit" or "<N> Bed <type>" (a
    whole home). Only that part is read: the rest is the address, and "Broomhill Road"
    is not a room. The scraper's is_hmo guess never turns a whole-home let into a room
    let (invariant 3: bedrooms are not households); it is a fallback only for titles of
    another shape."""
    head = (title or "").split(",")[0].strip().lower()
    if re.match(r"room\b", head) or re.search(r"\b(?:room|house|flat)\s?share\b", head):
        return Tenure.STUDIO if _self_contained_room(description) else Tenure.ROOM_ONLY
    if head.startswith("studio"):
        return Tenure.STUDIO
    if re.match(r"\d+\s*bed\b", head) or head.startswith("bedsit"):
        return Tenure.WHOLE_PROPERTY
    if re.search(r"\broom\b|\bshare\b", head) or is_hmo:
        return Tenure.ROOM_ONLY
    return Tenure.WHOLE_PROPERTY


_AVAILABLE_RE = re.compile(
    r"Available From:\s*(Today|Now|(\d{1,2})\s+([A-Za-z]+)(?:\s+(\d{4}))?)", re.IGNORECASE)


def available_from(description: str | None, seen: dt.date | None) -> dt.date | None:
    """When the let starts, from OpenRent's "Available From:" line ("Today", "01 July").
    The year is rarely given: the date is the first one on or after the advert was seen,
    allowing a fortnight for a date just gone. None when the advert doesn't say."""
    m = _AVAILABLE_RE.search(description or "")
    if not m or seen is None:
        return None
    if m.group(1).lower() in ("today", "now"):
        return seen
    try:
        month = dt.datetime.strptime(m.group(3)[:3].title(), "%b").month
        day = int(m.group(2))
        if m.group(4):
            return dt.date(int(m.group(4)), month, day)
        for year in (seen.year, seen.year + 1):
            d = dt.date(year, month, day)
            if d >= seen - dt.timedelta(days=14):
                return d
    except ValueError:
        return None
    return None


def _sighting_date(value: object) -> dt.date | None:
    """Return the calendar date of a scraper last_seen value, or None if absent/unparseable."""
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    if hasattr(value, "to_pydatetime"):
        return value.to_pydatetime().date()
    try:
        return dt.datetime.fromisoformat(str(value)).date()
    except ValueError:
        return None


def load_openrent_listings(db_path: str | Path, seen_date: dt.date | None = None) -> list[Listing]:
    """Parse the openrent_hmo_scraper's DuckDB output into canonical Listings.

    Opens the database read-only: this must never take a write lock against
    a scrape that might still be in progress, and never needs to.

    Raises FileNotFoundError rather than returning an empty list for a
    missing path: a silently empty listing set looks identical to "ran
    clean, no discrepancies found" further down the pipeline, which is the
    one failure mode this project can least afford to hide.
    """
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"No OpenRent scraper database found at {path}")

    conn = duckdb.connect(str(path), read_only=True)
    try:
        df = conn.execute("SELECT * FROM properties").fetchdf()
    finally:
        conn.close()
    # A NULL VARCHAR column comes back through pandas as float NaN, not
    # None - and pydantic's `str | None` fields reject NaN outright (it's
    # neither a valid string nor None). df.where(df.notna(), None) looks
    # like the idiomatic fix but silently does nothing on the Arrow-backed
    # "str" dtype DuckDB's fetchdf() returns here (verified: the NaN
    # survives it unchanged) - so this replaces cell by cell instead,
    # which works regardless of column dtype.
    rows = [
        {k: (None if pd.isna(v) else v) for k, v in row.items()}
        for row in df.to_dict("records")
    ]

    default_seen = seen_date or dt.date.today()
    listings: list[Listing] = []

    for item in rows:
        # The listing's own sighting date (scraper last_seen), not the run
        # date: licence status and register staleness must be judged as of
        # when the advert was actually observed. Stamping every listing with
        # today made a register older than the run look stale even for
        # adverts last seen before the snapshot, wrongly marking confirmed
        # absences provisional.
        seen = _sighting_date(item.get("last_seen")) or default_seen
        title = item.get("title") or ""
        raw_location = item.get("location") or title or "Unknown"
        address = normalise_address(_strip_listing_type_prefix(raw_location))

        features_raw = item.get("features")
        try:
            features = json.loads(features_raw) if isinstance(features_raw, str) else []
        except json.JSONDecodeError:
            features = []

        desc = item.get("description") or ""
        if features:
            desc += "\nFeatures: " + ", ".join(features)

        bedrooms = item.get("bedrooms")
        # Scraper output has been observed to return implausible values
        # (e.g. 50, for a single "Room in a Shared House" ad where sibling
        # rooms in the same house report 1) - a genuine scrape defect, not
        # a real 50-bedroom house. Treat as unknown rather than let it
        # inflate severity or read as a self-evidently broken finding to a
        # reviewer; required_licences already abstains cleanly on None.
        if bedrooms is not None and not (0 < bedrooms <= 20):
            bedrooms = None

        rent_pcm = parse_price(item.get("price"))
        # Same "implausible value from the scraper, not a real one" pattern
        # as bedrooms above, verified against real scraped data: "£100.00"
        # appears as the literal price string on 36 listings spanning wildly
        # different bedroom counts, property types and cities (a "Room in a
        # Shared House" in Birmingham, a "3 Bed Terraced House" in
        # Manchester, ...) - far more often than any neighbouring value
        # (£150 appears 4 times, £200 once), which is the signature of a
        # parse-failure sentinel/default, not real market rents clustering
        # there. A handful of other sub-£150 values exist too (£105, £130,
        # £135, ...) with no plausible reading as a genuine monthly rent for
        # a UK room or property let - the real distribution's continuum of
        # round numbers (£300, £350, £400, £450, £500, each with a dozen or
        # more listings) starts well above this. Below run_openrent_
        # pipeline.py's triage.check_cheap_room_outlier, an untouched £100
        # both fires as a spurious "severe" undersized-room flag on its own
        # listing AND drags down the postcode-area median every genuine
        # listing in that area is compared against - treating it as unknown
        # here, at the one place both consumers read from, fixes both at
        # once rather than patching each check separately.
        if rent_pcm is not None and rent_pcm < 150:
            rent_pcm = None

        listings.append(
            Listing(
                listing_id=extract_listing_id(item.get("url")),
                source="openrent",
                address=address,
                seen=seen,
                bedrooms=bedrooms,
                tenure=_tenure_from_text(title, bool(item.get("is_hmo", False)), desc),
                rent_pcm=rent_pcm,
                property_type=item.get("property_type"),
                description=desc,
                url=item.get("url"),
                agent=item.get("landlord_name"),
                landlord_id=item.get("landlord_id"),
                lat=item.get("lat"),
                lng=item.get("lng"),
                epc_band=item.get("epc_rating"),
                raw_html_sha256=item.get("raw_html_sha256"),
            )
        )

    return listings
