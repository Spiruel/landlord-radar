"""Tests for the OpenRent scraper-database parser.

Builds a tiny synthetic DuckDB file per test (invariant 7: synthetic,
inline, no network, no real scrape) matching the scraper's actual schema
(openrent_hmo_scraper/storage.py's init_db), rather than a guess.
"""

from __future__ import annotations

import datetime as dt
import json

import duckdb
import pytest

from landlord_radar.normalise import normalise_address
from landlord_radar.openrent import (
    _strip_listing_type_prefix,
    extract_listing_id,
    load_openrent_listings,
    parse_price,
)
from landlord_radar.schema import Tenure

SEEN = dt.date(2026, 9, 7)


def _make_db(tmp_path, rows: list[dict]):
    path = tmp_path / "hmo_properties.db"
    conn = duckdb.connect(str(path))
    conn.execute(
        """
        CREATE TABLE properties (
            url VARCHAR PRIMARY KEY,
            title VARCHAR,
            price VARCHAR,
            location VARCHAR,
            bedrooms INTEGER,
            bathrooms INTEGER,
            property_type VARCHAR,
            description VARCHAR,
            features VARCHAR,
            date_available VARCHAR,
            is_hmo BOOLEAN,
            last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    for row in rows:
        conn.execute(
            "INSERT INTO properties (url, title, price, location, bedrooms, bathrooms, "
            "property_type, description, features, date_available, is_hmo, last_seen) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                row.get("url"), row.get("title"), row.get("price"), row.get("location"),
                row.get("bedrooms"), row.get("bathrooms"), row.get("property_type"),
                row.get("description"), json.dumps(row.get("features", [])),
                row.get("date_available"), row.get("is_hmo", False), row.get("last_seen"),
            ],
        )
    conn.close()
    return path


def test_parse_price_variants():
    assert parse_price("£2,400 pcm") == 2400.0
    assert parse_price("£950.50") == 950.50
    assert parse_price(None) is None
    assert parse_price("Price on request") is None


def test_strip_listing_type_prefix_isolates_the_real_street():
    """Real OpenRent titles (verified against a sample of scraped data, not
    assumed): the listing-type descriptor must not survive into the street
    key, or every "Room in a Shared House" ad parses the same nonsense
    street and can never match a real register entry."""
    cases = [
        ("Room in a Shared House, Castle St, SK3", "Castle St, SK3"),
        ("Room in a Shared Flat, Oldfield Road, M5", "Oldfield Road, M5"),
        ("5 Bed End Terrace, Preston Road, M19", "Preston Road, M19"),
        ("4 Bed Semi-Detached House, Boddens Hill Road, SK4", "Boddens Hill Road, SK4"),
        ("2 Bed Flat, Mac Court, SK1", "Mac Court, SK1"),
    ]
    for raw, expected in cases:
        assert _strip_listing_type_prefix(raw) == expected

    # A title with no recognised boilerplate is left alone rather than
    # mangled by a guess.
    assert _strip_listing_type_prefix("Manchester, M15") == "Manchester, M15"


def test_stripped_title_produces_a_real_street_key():
    address = normalise_address(_strip_listing_type_prefix("5 Bed End Terrace, Preston Road, M19"))
    assert address.street_key == "preston rd"
    assert address.street_key != "bed end ter"


def test_extract_listing_id_prefers_url_property_number():
    assert extract_listing_id("https://www.openrent.co.uk/property-to-rent/leeds/1234567") == "openrent-1234567"


def test_extract_listing_id_is_deterministic_without_a_number():
    a = extract_listing_id("https://www.openrent.co.uk/some-listing")
    b = extract_listing_id("https://www.openrent.co.uk/some-listing")
    assert a == b
    assert extract_listing_id("https://www.openrent.co.uk/other-listing") != a


def test_extract_listing_id_handles_missing_url():
    assert extract_listing_id(None)  # doesn't crash, returns something


def test_load_openrent_listings_raises_on_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_openrent_listings(tmp_path / "does_not_exist.db")


def test_load_openrent_listings_parses_real_shaped_database(tmp_path):
    path = _make_db(tmp_path, [
        {
            "url": "https://www.openrent.co.uk/property-to-rent/leeds/1111111",
            "title": "6 Bed House Share, Kelsall Terrace, Leeds LS6 1RP",
            "price": "£2,400 pcm",
            "location": "6 Bed House Share, Kelsall Terrace, Leeds LS6 1RP",
            "bedrooms": 6,
            "bathrooms": 2,
            "property_type": "House",
            "description": "Six bedroom student house share, all bills included.",
            "is_hmo": True,
        },
        {
            "url": "https://www.openrent.co.uk/property-to-rent/leeds/2222222",
            "title": "Studio Flat, Leeds LS6",
            "price": "£950 pcm",
            "location": "Studio Flat, Leeds LS6",
            "bedrooms": 0,
            "bathrooms": 1,
            "property_type": "Flat",
            "description": "Modern studio flat.",
            "is_hmo": False,
        },
    ])

    listings = load_openrent_listings(path, seen_date=SEEN)
    assert len(listings) == 2

    hmo = listings[0]
    assert hmo.listing_id == "openrent-1111111"
    assert hmo.source == "openrent"
    assert hmo.bedrooms == 6
    assert hmo.tenure is Tenure.ROOM_ONLY
    assert hmo.rent_pcm == 2400.0
    assert hmo.seen == SEEN
    assert hmo.address.street_key

    studio = listings[1]
    assert studio.tenure is Tenure.STUDIO
    assert studio.rent_pcm == 950.0


def test_load_openrent_listings_uses_each_adverts_own_sighting_date(tmp_path):
    """A listing's seen date is the scraper's last_seen for that advert, not
    the run date: an advert last observed before a register snapshot must
    not be judged against that register as if it were seen today (which
    would wrongly mark a confirmed licence absence as provisional). Only a
    missing last_seen falls back to the caller's seen_date."""
    path = _make_db(tmp_path, [
        {
            "url": "https://www.openrent.co.uk/property-to-rent/liverpool/3333333",
            "title": "Room in a Shared House, Smithdown Road, L15",
            "location": "Room in a Shared House, Smithdown Road, L15",
            "last_seen": "2026-09-08 12:58:37",
        },
        {
            "url": "https://www.openrent.co.uk/property-to-rent/liverpool/4444444",
            "title": "Room in a Shared House, Lodge Lane, L8",
            "location": "Room in a Shared House, Lodge Lane, L8",
            "last_seen": None,
        },
    ])
    listings = {l.listing_id: l for l in load_openrent_listings(path, seen_date=dt.date(2026, 11, 27))}
    assert listings["openrent-3333333"].seen == dt.date(2026, 9, 8)
    assert listings["openrent-4444444"].seen == dt.date(2026, 11, 27)


def test_load_openrent_listings_rejects_implausible_bedroom_count(tmp_path):
    """Observed real scraper output: sibling room-ads for the same house
    mostly report bedrooms=1 (one row per room), but some report an
    implausible value like 50 - a scrape defect, not a real 50-bedroom
    house. Treat as unknown rather than let it inflate severity or read
    as an obviously-broken finding to a reviewer."""
    path = _make_db(tmp_path, [
        {
            "url": "https://www.openrent.co.uk/property-to-rent/manchester/4444444",
            "title": "Room in a Shared House, Demesne Road, M16",
            "price": "£550 pcm",
            "location": "Room in a Shared House, Demesne Road, M16",
            "bedrooms": 50,
            "property_type": "House",
            "description": "Room to let.",
        }
    ])
    listings = load_openrent_listings(path, seen_date=SEEN)
    assert listings[0].bedrooms is None


def test_load_openrent_listings_rejects_implausible_rent(tmp_path):
    """Observed real scraper output: "£100.00" appears as the literal price
    on 36 listings spanning wildly different bedroom counts, property types
    and cities - far more often than any neighbouring value, the signature
    of a parse-failure sentinel rather than a real rent. Treat as unknown
    for the same reason as the bedroom guard above: letting it through
    both fires a spurious cheap-room flag on its own listing and drags
    down the local median every genuine listing in that postcode area gets
    compared against."""
    path = _make_db(tmp_path, [
        {
            "url": "https://www.openrent.co.uk/property-to-rent/birmingham/7777777",
            "title": "Room in a Shared House, Nansen Road, B8",
            "price": "£100.00",
            "location": "Room in a Shared House, Nansen Road, B8",
            "bedrooms": 4,
            "property_type": "House",
            "description": "Room to let.",
        }
    ])
    listings = load_openrent_listings(path, seen_date=SEEN)
    assert listings[0].rent_pcm is None


def test_load_openrent_listings_appends_features_to_description(tmp_path):
    path = _make_db(tmp_path, [
        {
            "url": "https://www.openrent.co.uk/property-to-rent/leeds/3333333",
            "title": "4 Bed House, Leeds",
            "price": "£1,800 pcm",
            "location": "4 Bed House, Leeds LS6",
            "bedrooms": 4,
            "description": "Spacious family home.",
            "features": ["Garden", "Parking"],
            "is_hmo": False,
        }
    ])

    listings = load_openrent_listings(path, seen_date=SEEN)
    assert "Garden" in listings[0].description
    assert "Parking" in listings[0].description


def test_load_openrent_listings_passes_through_lat_lng(tmp_path):
    """Coordinates from the scraper's data-lat/data-lng attributes (see
    openrent_hmo_scraper/parser.py's _get_lat_lng) - captured but not
    resolved to anything yet, so this only checks they survive the load,
    not that anything downstream uses them."""
    path = tmp_path / "hmo_properties.db"
    conn = duckdb.connect(str(path))
    conn.execute(
        """
        CREATE TABLE properties (
            url VARCHAR PRIMARY KEY, title VARCHAR, price VARCHAR, location VARCHAR,
            bedrooms INTEGER, bathrooms INTEGER, property_type VARCHAR,
            description VARCHAR, features VARCHAR, date_available VARCHAR,
            is_hmo BOOLEAN, landlord_id VARCHAR, landlord_name VARCHAR,
            lat DOUBLE, lng DOUBLE, last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.execute(
        "INSERT INTO properties (url, title, location, features, lat, lng) VALUES (?, ?, ?, ?, ?, ?)",
        ["https://www.openrent.co.uk/x/5555555", "Room", "Room, Leeds", "[]", 55.909714, -3.223556],
    )
    conn.close()

    listings = load_openrent_listings(path, seen_date=SEEN)
    assert listings[0].lat == pytest.approx(55.909714)
    assert listings[0].lng == pytest.approx(-3.223556)


def test_load_openrent_listings_lat_lng_default_none_without_the_columns(tmp_path):
    """A database from before lat/lng existed (the _make_db fixture used
    throughout this file) must not error - SELECT * simply won't have
    them, and item.get(...) returns None."""
    path = _make_db(tmp_path, [
        {"url": "https://www.openrent.co.uk/x/6666666", "title": "Room", "location": "Room, Leeds"}
    ])
    listings = load_openrent_listings(path, seen_date=SEEN)
    assert listings[0].lat is None
    assert listings[0].lng is None


def test_load_openrent_listings_passes_through_epc_rating(tmp_path):
    """The advert's own self-reported EPC band (openrent_hmo_scraper's
    "Features" table - real gap closed this session, see parser.py's
    _get_epc_rating and this module's own docstring) must reach
    Listing.epc_band, the field text_rules.check_mees reads directly and
    was permanently dormant without."""
    path = tmp_path / "hmo_properties.db"
    conn = duckdb.connect(str(path))
    conn.execute(
        """
        CREATE TABLE properties (
            url VARCHAR PRIMARY KEY, title VARCHAR, price VARCHAR, location VARCHAR,
            bedrooms INTEGER, bathrooms INTEGER, property_type VARCHAR,
            description VARCHAR, features VARCHAR, date_available VARCHAR,
            is_hmo BOOLEAN, epc_rating VARCHAR, last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.execute(
        "INSERT INTO properties (url, title, location, features, epc_rating) VALUES (?, ?, ?, ?, ?)",
        ["https://www.openrent.co.uk/x/2981297", "Room", "Room, Romford", "[]", "E"],
    )
    conn.close()

    listings = load_openrent_listings(path, seen_date=SEEN)
    assert listings[0].epc_band == "E"


def test_load_openrent_listings_epc_band_default_none_without_the_column(tmp_path):
    path = _make_db(tmp_path, [
        {"url": "https://www.openrent.co.uk/x/7777777", "title": "Room", "location": "Room, Leeds"}
    ])
    listings = load_openrent_listings(path, seen_date=SEEN)
    assert listings[0].epc_band is None


def test_load_openrent_listings_opens_read_only(tmp_path):
    """Must never take a write lock - a concurrent scrape could still be
    writing to this same file."""
    path = _make_db(tmp_path, [
        {"url": "https://www.openrent.co.uk/x/4444444", "title": "Room", "location": "Room, Leeds"}
    ])
    load_openrent_listings(path, seen_date=SEEN)
    # If the above took a write lock and didn't release it, this second
    # independent connection would fail to open.
    conn = duckdb.connect(str(path), read_only=True)
    conn.execute("SELECT count(*) FROM properties").fetchone()
    conn.close()


def test_tenure_reads_the_listing_type_not_the_street_or_the_hmo_guess():
    from landlord_radar.openrent import _tenure_from_text
    from landlord_radar.schema import Tenure

    assert _tenure_from_text("Room in a Shared House, Broomhill Road, NG6", False) is Tenure.ROOM_ONLY
    # A whole home stays a whole home: the street's "room" and the scraper's guess don't count.
    assert _tenure_from_text("3 Bed Terraced House, Broomhill Road, NG6", False) is Tenure.WHOLE_PROPERTY
    assert _tenure_from_text("5 Bed End Terrace, Richmond Grove, M13", True) is Tenure.WHOLE_PROPERTY
    assert _tenure_from_text("Studio Flat, Roomer Lane, L1", True) is Tenure.STUDIO
    assert _tenure_from_text("Double room to let, Leeds", False) is Tenure.ROOM_ONLY


def test_a_self_contained_room_advert_is_a_studio_unless_anything_is_shared():
    from landlord_radar.openrent import _tenure_from_text
    from landlord_radar.schema import Tenure

    room = "Room in a Shared House, Gordon Street, CV1"
    own = "A self-contained studio with its own private kitchen and bathroom now available."
    assert _tenure_from_text(room, True, own) is Tenure.STUDIO
    # Self-contained but in a home let room by room, or sharing a kitchen: still a room.
    for text in ("The self-contained studio is offered on a room-by-room basis within a three-bedroom apartment.",
                 "Double room in two bedroom self contained flat. Share large shower room and kitchen.",
                 "2-BED SELF-CONTAINED FLAT - £625 PCM EACH - ALL BILLS INCLUDED",
                 "Lovely double room, not self-contained, close to the station."):
        assert _tenure_from_text(room, True, text) is Tenure.ROOM_ONLY, text
    assert _tenure_from_text(room, True, None) is Tenure.ROOM_ONLY


def test_available_from_takes_the_next_such_date_after_the_sighting():
    import datetime as dt

    from landlord_radar.openrent import available_from

    seen = dt.date(2026, 11, 20)
    assert available_from("... Rent PCM: £650, Available From: Today, Preferred", seen) == seen
    assert available_from("Available From: 01 July, Preferred Minimum", seen) == dt.date(2027, 7, 1)
    assert available_from("Available From: 15 November", seen) == dt.date(2026, 11, 15)  # just gone
    assert available_from("Available From: 01 March 2027", seen) == dt.date(2027, 3, 1)
    assert available_from("No date here", seen) is None
    assert available_from("Available From: 31 Smarch", seen) is None
