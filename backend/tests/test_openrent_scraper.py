"""Offline unit tests for the RPi OpenRent HMO scraper and target sync script."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import sys
import types

import duckdb
import pytest
import requests

BACKEND_DIR = Path(__file__).resolve().parents[1]
SCRAPER_DIR = BACKEND_DIR / "openrent_hmo_scraper"
SCRIPTS_DIR = BACKEND_DIR / "scripts"
for path_str in (str(SCRAPER_DIR), str(SCRIPTS_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

import config as scraper_config  # noqa: E402
import main as scraper_main  # noqa: E402
import parser as scraper_parser  # noqa: E402
import scraper as scraper_mod  # noqa: E402
import storage as scraper_storage  # noqa: E402
import sync_scraper_targets  # noqa: E402
from landlord_radar.openrent import load_openrent_listings  # noqa: E402


class _FakeResponse:
    def __init__(self, status_code: int = 200, text: str = "", headers: dict | None = None, url: str = ""):
        self.status_code = status_code
        self.text = text
        self.headers = headers or {}
        self.url = url

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"HTTP {self.status_code}", response=self)


class _FakeSession:
    def __init__(self, handler):
        self.handler = handler
        self.headers: dict[str, str] = {}
        self.calls: list[tuple[str, dict]] = []

    def get(self, url: str, **kwargs):
        self.calls.append((url, kwargs))
        return self.handler(url, kwargs)

    def close(self) -> None:
        pass


def _sample_row(url: str, title: str = "5 Bed Terraced House, Smithdown Road, L15", last_seen=None) -> dict:
    row = {
        "url": url,
        "title": title,
        "price": "£2,500 per month",
        "location": title,
        "bedrooms": 5,
        "bathrooms": 2,
        "property_type": "House",
        "description": "Licensed HMO student property",
        "features": ["Furnished", "EPC Rating: C"],
        "date_available": None,
        "is_hmo": True,
        "landlord_id": "3020676",
        "landlord_name": "Alex P.",
        "lat": 53.395,
        "lng": -2.92,
        "epc_rating": "C",
    }
    if last_seen is not None:
        row["last_seen"] = last_seen
    return row


def test_property_store_batching_touch_and_openrent_loader_compat(tmp_path):
    db_path = tmp_path / "hmo_properties.db"
    u1 = "https://www.openrent.co.uk/property-to-rent/liverpool/5-bed-house-l15/100001"
    u2 = "https://www.openrent.co.uk/property-to-rent/liverpool/room-in-shared-house-l7/100002"
    u3 = "https://www.openrent.co.uk/property-to-rent/liverpool/4-bed-house-l18/100003"

    with scraper_storage.PropertyStore(db_path, batch_size=2) as store:
        assert store.queue_upsert(_sample_row(u1)) == 0
        # Batch of 2 triggers automatic flush
        assert store.queue_upsert(_sample_row(u2, "Room in a Shared House, Holt Road, L7")) == 2
        assert store.queue_upsert(_sample_row(u3)) == 0
        assert store.flush() == 1

        known = store.load_known_urls()
        assert set(known) == {u1, u2, u3}

        bumped = dt.datetime(2026, 12, 1, 9, 30, 0)
        assert store.touch_seen([u1], now=bumped) == 1
        assert store.load_known_urls()[u1] == bumped

        store.record_crawl_state(
            "Liverpool",
            "active_indexed",
            full_crawl=False,
            pages_scanned=3,
            listings_found=40,
            new_or_updated=2,
            last_status="ok",
            crawled_at=bumped,
        )
        state = store.get_crawl_state()
        assert state["Liverpool"]["pages_scanned"] == 3
        assert state["Liverpool"]["last_full_crawled_at"] is None

    # Verify downstream landlord_radar.openrent.load_openrent_listings reads cleanly
    listings = load_openrent_listings(db_path)
    assert len(listings) == 3
    by_id = {l.listing_id: l for l in listings}
    assert by_id["openrent-100001"].seen == dt.date(2026, 12, 1)
    assert by_id["openrent-100002"].address.postcode_outward == "L7"
    assert by_id["openrent-100002"].address.street_key == "holt rd"


def test_delta_parquet_export_and_merge_keeps_newest(tmp_path):
    pi_db = tmp_path / "pi.db"
    local_db = tmp_path / "local.db"
    u1 = "https://www.openrent.co.uk/property-to-rent/liverpool/5-bed-l15/200001"
    u2 = "https://www.openrent.co.uk/property-to-rent/liverpool/room-l7/200002"

    t_old = dt.datetime(2026, 11, 1, 10, 0, 0)
    t_since = dt.datetime(2026, 11, 10, 0, 0, 0)
    t_new = dt.datetime(2026, 11, 20, 12, 0, 0)

    # Local already has newer u1 and does not have u2
    with scraper_storage.PropertyStore(local_db) as lstore:
        lstore.queue_upsert(_sample_row(u1, "Newer Local Title, Smithdown Road, L15", last_seen=t_new))
        lstore.flush()

    delta_file = tmp_path / "delta_run.parquet"
    with scraper_storage.PropertyStore(pi_db) as pstore:
        pstore.queue_upsert(_sample_row(u1, "Older Pi Title, Smithdown Road, L15", last_seen=dt.datetime(2026, 11, 15, 0, 0, 0)))
        pstore.queue_upsert(_sample_row(u2, "Room in a Shared House, Edge Lane, L7", last_seen=t_new))
        pstore.flush()
        count = pstore.export_delta_parquet(t_since, delta_file)
        assert count == 2

    # Also test merging an older delta file does not clobber newer local u1, while inserting u2
    merged = scraper_storage.merge_delta_parquets(local_db, [delta_file])
    assert merged == 2
    rows = {r["url"]: r for r in scraper_storage.load_all_properties(local_db)}
    assert rows[u1]["title"] == "Newer Local Title, Smithdown Road, L15"
    assert rows[u2]["title"] == "Room in a Shared House, Edge Lane, L7"
    assert t_old < t_since


def test_scraper_early_stop_on_known_pages_and_timeout():
    pages_html = {
        1: '<a href="/property-to-rent/liverpool/5-bed-l15/1">1</a>',
        2: '<a href="/property-to-rent/liverpool/5-bed-l15/2">2</a>',
        3: '<a href="/property-to-rent/liverpool/5-bed-l15/3">3</a>',
        4: '<a href="/property-to-rent/liverpool/5-bed-l15/4">4</a>',
    }
    requested_pages: list[tuple[int, int | None]] = []

    def handler(url: str, kwargs: dict):
        if "skip=20" in url:
            page = 2
        elif "skip=40" in url:
            page = 3
        elif "skip=60" in url:
            page = 4
        else:
            page = 1
        requested_pages.append((page, kwargs.get("timeout")))
        return _FakeResponse(200, pages_html.get(page, ""))

    session = _FakeSession(handler)
    pacer = scraper_mod.AdaptivePacer(base_delay=0.0, min_delay=0.0)
    s = scraper_mod.OpenRentScraper(params={"term": "Liverpool", "sort": "newest"}, session=session, pacer=pacer, timeout=25)

    # Page 1 is new, pages 2 and 3 are all known -> stops cleanly on page 3 (never requests page 4)
    known = {
        "https://www.openrent.co.uk/property-to-rent/liverpool/5-bed-l15/2": dt.datetime.now(),
        "https://www.openrent.co.uk/property-to-rent/liverpool/5-bed-l15/3": dt.datetime.now(),
    }
    links = s.scrape_all(known_urls=known, stop_after_known_pages=2)
    assert [p for p, _ in requested_pages] == [1, 2, 3]
    assert all(t == 25 for _, t in requested_pages)
    assert s.last_pages_scanned == 3
    assert len(links) == 3


def test_parser_no_retry_on_404_and_backoff_on_429():
    sleep_calls: list[float] = []
    calls: list[str] = []

    def handler_404(url: str, kwargs: dict):
        calls.append(url)
        assert kwargs.get("timeout") == 20
        return _FakeResponse(404, "Not found", url=url)

    pacer = scraper_mod.AdaptivePacer(base_delay=0.0, min_delay=0.0, sleep_fn=sleep_calls.append)
    parser = scraper_parser.PropertyParser("https://www.openrent.co.uk", session=_FakeSession(handler_404), pacer=pacer)

    with pytest.raises(scraper_mod.ListingGoneError):
        parser.fetch_property_page("https://www.openrent.co.uk/property-to-rent/foo/999")
    # 404 fails immediately without retry
    assert len(calls) == 1

    attempts = {"n": 0}

    def handler_429_then_ok(url: str, kwargs: dict):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return _FakeResponse(429, "Slow down", headers={"Retry-After": "12"}, url=url)
        return _FakeResponse(200, "<html><h1>5 Bed House, L15</h1></html>", url=url)

    pacer2 = scraper_mod.AdaptivePacer(base_delay=3.0, min_delay=2.0, max_delay=10.0, cooldown_cap=45.0, jitter=0.0, sleep_fn=sleep_calls.append)
    parser2 = scraper_parser.PropertyParser("https://www.openrent.co.uk", session=_FakeSession(handler_429_then_ok), pacer=pacer2)
    html = parser2.fetch_property_page("https://www.openrent.co.uk/property-to-rent/foo/123")
    assert "5 Bed House" in html
    assert attempts["n"] == 2
    assert pacer2.current_delay == 4.0  # modest bump, never locked at 60s
    assert 12.0 in sleep_calls
    # Retry-After=60 hits one-off cooldown_cap (45s) while steady-state stays <= max_delay (10s)
    pacer2.on_rate_limit(retry_after=60.0)
    assert sleep_calls[-1] == 45.0
    assert pacer2.current_delay <= 10.0
    for _ in range(10):
        pacer2.on_success()
    assert pacer2.current_delay == 4.0 or pacer2.current_delay <= 5.0


def test_pacer_no_double_sleep_and_429_decays():
    sleep_calls: list[float] = []
    attempts = {"n": 0}

    def handler_429(url: str, kwargs: dict):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return _FakeResponse(429, "Slow down", url=url)
        return _FakeResponse(200, "<html><h1>5 Bed House, L15</h1></html>", url=url)

    pacer = scraper_mod.AdaptivePacer(base_delay=3.0, min_delay=2.0, max_delay=10.0, cooldown_cap=45.0, jitter=0.0, sleep_fn=sleep_calls.append)
    parser = scraper_parser.PropertyParser("https://www.openrent.co.uk", session=_FakeSession(handler_429), pacer=pacer)
    parser.fetch_property_page("https://www.openrent.co.uk/property-to-rent/foo/123")
    # Unspecified Retry-After uses progressive 20s cooldown; retry_wait_seconds adds 0s on 429
    assert 20.0 in sleep_calls
    assert pacer.current_delay == 4.0
    for _ in range(10):
        pacer.on_success()
    assert pacer.current_delay == 3.0


def test_is_likely_hmo_excludes_studio_and_small_flats():
    assert scraper_main.is_likely_hmo("https://www.openrent.co.uk/property-to-rent/london/studio-flat-camden/1") is False
    assert scraper_main.is_likely_hmo("https://www.openrent.co.uk/property-to-rent/liverpool/1-bed-flat/2") is False
    assert scraper_main.is_likely_hmo("https://www.openrent.co.uk/property-to-rent/liverpool/2-bed-house/3") is False
    assert scraper_main.is_likely_hmo("https://www.openrent.co.uk/property-to-rent/london/room-in-a-shared-house-e8/4") is True
    assert scraper_main.is_likely_hmo("https://www.openrent.co.uk/property-to-rent/london/studio-room-in-shared-hmo/5") is True
    assert scraper_main.is_likely_hmo("https://www.openrent.co.uk/property-to-rent/liverpool/4-bed-terraced-house-l15/6") is True


def test_priority_score_three_tiers():
    assert scraper_main._priority_score("https://www.openrent.co.uk/property-to-rent/liverpool/room-in-shared-house/1") == 0
    assert scraper_main._priority_score("https://www.openrent.co.uk/property-to-rent/liverpool/5-bed-terraced-house/2") == 1
    assert scraper_main._priority_score("https://www.openrent.co.uk/property-to-rent/liverpool/10-bed-house/3") == 1
    assert scraper_main._priority_score("https://www.openrent.co.uk/property-to-rent/liverpool/3-bed-semi-detached/4") == 2
    assert scraper_main._priority_score("https://www.openrent.co.uk/property-to-rent/liverpool/4-bed-house/5") == 2


def test_select_ordered_locations_tier_and_stalest_first():
    targets = [
        {"location": "Liverpool", "tier": "high_confidence", "priority_score": 8.7},
        {"location": "L15", "tier": "high_confidence", "priority_score": 8.7},
        {"location": "Sheffield", "tier": "high_confidence", "priority_score": 7.9},
        {"location": "Camden", "tier": "high_confidence", "priority_score": 9.1},
        {"location": "Redbridge", "tier": "partial_indexed", "priority_score": 0.6},
        {"location": "Stockport", "tier": "stale_indexed", "priority_score": 0.0},
        {"location": "Leeds", "tier": "secondary", "priority_score": 0.0},
    ]
    crawl_state = {
        "Liverpool": {"last_crawled_at": dt.datetime(2026, 11, 29, 12, 0, 0)},
        "L15": {"last_crawled_at": dt.datetime(2026, 11, 20, 12, 0, 0)},
        # Sheffield & Camden uncrawled -> Camden outranks Sheffield due to higher priority_score
        "Stockport": {"last_crawled_at": dt.datetime(2026, 11, 1, 0, 0, 0)},
    }
    ordered_all = scraper_main.select_ordered_locations(targets, crawl_state, tier_filter="all")
    assert [t["location"] for t in ordered_all] == [
        "Camden",
        "Sheffield",
        "L15",
        "Liverpool",
        "Redbridge",
        "Stockport",
        "Leeds",
    ]

    hc_default = scraper_main.select_ordered_locations(targets, crawl_state)
    assert [t["location"] for t in hc_default] == ["Camden", "Sheffield", "L15", "Liverpool"]

    active_two = scraper_main.select_ordered_locations(targets, crawl_state, tier_filter="active", max_locations=2)
    assert [t["location"] for t in active_two] == ["Camden", "Sheffield"]

    active_all = scraper_main.select_ordered_locations(targets, crawl_state, tier_filter="active")
    assert [t["location"] for t in active_all] == ["Camden", "Sheffield", "L15", "Liverpool", "Redbridge"]

    priority_all = scraper_main.select_ordered_locations(targets, crawl_state, tier_filter="priority")
    assert [t["location"] for t in priority_all] == [
        "Camden",
        "Sheffield",
        "L15",
        "Liverpool",
        "Redbridge",
        "Stockport",
    ]

    # Incremental omits city-wide target when council already has observed districts; full keeps both
    city_plus_district = [
        {"location": "Liverpool", "tier": "high_confidence", "council": "Liverpool", "district_licences": None, "priority_score": 8.7},
        {"location": "L15", "tier": "high_confidence", "council": "Liverpool", "district_licences": 929, "priority_score": 8.7},
        {"location": "Cheltenham", "tier": "high_confidence", "council": "Cheltenham", "district_licences": None, "priority_score": 4.5},
    ]
    assert [t["location"] for t in scraper_main.select_ordered_locations(city_plus_district, {}, mode="incremental")] == [
        "L15",
        "Cheltenham",
    ]
    assert [t["location"] for t in scraper_main.select_ordered_locations(city_plus_district, {}, mode="full")] == [
        "Liverpool",
        "L15",
        "Cheltenham",
    ]


def test_scrape_location_dedup_fresh_ttl_skip_and_gone(tmp_path):
    db_path = tmp_path / "run.db"
    u_very_fresh = "https://www.openrent.co.uk/property-to-rent/liverpool/5-bed-l15/300001"
    u_touchable_fresh = "https://www.openrent.co.uk/property-to-rent/liverpool/5-bed-l15/300005"
    u_stale = "https://www.openrent.co.uk/property-to-rent/liverpool/4-bed-l15/300002"
    u_gone = "https://www.openrent.co.uk/property-to-rent/liverpool/room-l15/300003"
    u_studio = "https://www.openrent.co.uk/property-to-rent/liverpool/studio-flat-l15/300004"

    now = dt.datetime.now()
    with scraper_storage.PropertyStore(db_path) as store:
        store.queue_upsert(_sample_row(u_very_fresh, last_seen=now - dt.timedelta(hours=2)))
        store.queue_upsert(_sample_row(u_touchable_fresh, last_seen=now - dt.timedelta(days=2)))
        store.queue_upsert(_sample_row(u_stale, last_seen=now - dt.timedelta(days=20)))
        store.flush()

        class _FakeScraper:
            last_pages_scanned = 1

            def __init__(self, **kwargs):
                pass

            def scrape_all(self, **kwargs):
                return [u_very_fresh, u_touchable_fresh, u_stale, u_gone, u_studio]

        fetched_urls: list[str] = []

        def fake_fetch(self, url):
            fetched_urls.append(url)
            if url == u_gone:
                raise scraper_mod.ListingGoneError(url, 404)
            return "<html><title>£2,000 per month</title><h1>4 Bed House, Smithdown Road, L15</h1></html>"

        fake_parser = types.SimpleNamespace(
            session=None,
            pacer=None,
            fetch_property_page=types.MethodType(fake_fetch, object()),
            parse_property=lambda url, html: _sample_row(url),
        )
        touch_calls: list[list[str]] = []
        orig_touch = store.touch_seen

        def spy_touch(urls, now=None):
            touch_calls.append(list(urls))
            return orig_touch(urls, now=now)

        store.touch_seen = spy_touch

        counters = {"saved": 0, "skipped": 0, "skipped_fresh": 0, "deduped": 0, "gone": 0, "errors": 0}
        known = store.load_known_urls()
        run_seen: set[str] = set()

        scraper_main.scrape_location(
            {"location": "L15", "tier": "high_confidence"},
            fake_parser,
            store,
            counters,
            known_urls=known,
            seen_this_run=run_seen,
            mode="incremental",
            refresh_days=7,
            scraper_cls=_FakeScraper,
        )
        # Second location sees the same URLs again -> cross-location deduped
        scraper_main.scrape_location(
            {"location": "Liverpool", "tier": "high_confidence"},
            fake_parser,
            store,
            counters,
            known_urls=known,
            seen_this_run=run_seen,
            mode="incremental",
            refresh_days=7,
            scraper_cls=_FakeScraper,
        )

        assert fetched_urls == [u_gone, u_stale]  # room u_gone before 4-bed u_stale; fresh & studio skipped
        assert touch_calls == [[u_touchable_fresh]]  # <24h URL did not rewrite DuckDB; 2-day-old URL touched
        assert counters["saved"] == 1
        assert counters["skipped_fresh"] == 2
        assert counters["skipped"] == 1
        assert counters["gone"] == 1
        assert counters["deduped"] == 5

    # Verify incremental passes seen_this_run into scrape_all early-stop known_urls and caps max_pages=5
    recorded_kwargs: list[dict] = []

    class _SpyScraper:
        last_pages_scanned = 1

        def __init__(self, **kwargs):
            pass

        def scrape_all(self, **kwargs):
            recorded_kwargs.append(kwargs)
            return []

    seen_url = "https://www.openrent.co.uk/property-to-rent/liverpool/5-bed-l15/999001"
    with scraper_storage.PropertyStore(db_path) as spy_store:
        dummy_parser = types.SimpleNamespace(session=None, pacer=None)
        scraper_main.scrape_location(
            {"location": "L7", "tier": "high_confidence"},
            dummy_parser,
            spy_store,
            {"saved": 0, "skipped": 0, "skipped_fresh": 0, "deduped": 0, "gone": 0, "errors": 0},
            known_urls={},
            seen_this_run={seen_url},
            mode="incremental",
            scraper_cls=_SpyScraper,
        )
    assert recorded_kwargs[0]["max_pages"] == scraper_config.INCREMENTAL_MAX_PAGES
    assert seen_url in recorded_kwargs[0]["known_urls"]

    # Verify buffered crawl_state was flushed automatically on context exit
    with scraper_storage.PropertyStore(db_path) as verify_store:
        st = verify_store.get_crawl_state()
        assert "L15" in st and "Liverpool" in st


def test_sync_scraper_targets_generates_completeness_tiers(tmp_path):
    manifest = tmp_path / "registers_manifest.yaml"
    manifest.write_text(
        """
registers:
- path: camden.csv
  council: Camden
  snapshot_date: '2026-11-21'
- path: redbridge.xlsx
  council: Redbridge
  snapshot_date: '2026-11-20'
- path: stockport.xlsx
  council: Stockport
  snapshot_date: '2026-04-10'
""",
        encoding="utf-8",
    )
    reg_js = tmp_path / "registers.js"
    reg_js.write_text(
        'var MSC_REGISTERS = {"redbridge":{"council":"Redbridge","districts":["IG99"],"expected_hmos":2000},"ealing":{"council":"Ealing","districts":["W5"],"expected_hmos":8360}};',
        encoding="utf-8",
    )
    db_path = tmp_path / "quality.duckdb"
    with duckdb.connect(str(db_path)) as conn:
        conn.execute(
            "CREATE TABLE licences (council VARCHAR, postcode_outward VARCHAR, scheme VARCHAR, issued DATE, snapshot_date DATE)"
        )
        # Camden: issued every month for 59 months + recent snapshot -> high_confidence
        # Redbridge: recent snapshot, sparse issued dates (holes) -> partial_indexed
        # Stockport: snapshot_date 2026-04-10 (>180 days before 2026-11-30) -> stale_indexed
        rows = []
        y, m = 2026, 10
        for i in range(59):
            d = dt.date(y, m, 15)
            # Camden: 10 licences every month so official count & dates completeness are high
            for j in range(10):
                rows.append(("Camden", "NW1" if j % 2 == 0 else "NW5", "mandatory", d, dt.date(2026, 11, 21)))
            # Redbridge: missing most months (only 1 every 6 months, none in last 4) -> low date completeness (<0.75)
            if i >= 4 and i % 6 == 0:
                for _ in range(3):
                    rows.append(("Redbridge", "IG1", "mandatory", d, dt.date(2026, 11, 20)))
            if d <= dt.date(2026, 2, 28):
                for _ in range(3):
                    rows.append(("Stockport", "SK1", "mandatory", d, dt.date(2026, 4, 10)))
            m -= 1
            if m == 0:
                y -= 1
                m = 12
        conn.executemany("INSERT INTO licences VALUES (?, ?, ?, ?, ?)", rows)

    payload = sync_scraper_targets.build_targets(
        manifest_path=manifest,
        db_path=db_path,
        registers_js=reg_js,
        today=dt.date(2026, 11, 30),
    )
    by_loc = {t["location"]: t for t in payload["targets"]}
    assert by_loc["Camden"]["tier"] == "high_confidence"
    assert by_loc["Redbridge"]["tier"] == "partial_indexed"
    assert by_loc["Stockport"]["tier"] == "stale_indexed"
    assert by_loc["Ealing"]["tier"] == "secondary"

    # Observed DuckDB districts only when DuckDB has data for the indexed council (IG99 peripheral excluded)
    assert "IG1" in by_loc
    assert "IG99" not in by_loc

    locs = [t["location"] for t in payload["targets"]]
    assert locs.index("Camden") < locs.index("Redbridge") < locs.index("Stockport") < locs.index("Ealing")

    out = tmp_path / "targets.json"
    out.write_text(json.dumps(payload), encoding="utf-8")
    loaded = scraper_config.load_target_locations(out, include_secondary=False)
    assert all(e["tier"] != "secondary" for e in loaded)
    assert loaded[0]["register_completeness"] is not None
    assert loaded[0]["priority_score"] > 0


def test_incomplete_crawl_keeps_last_completed_time_and_goes_first(tmp_path):
    """A location cut off by the runtime cap or a 429 is retried first next run, not last."""
    t_old, t_new = dt.datetime(2026, 12, 1, 6, 0), dt.datetime(2026, 12, 4, 9, 0)
    db = tmp_path / "s.db"
    with scraper_storage.PropertyStore(db) as store:
        for loc in ("A", "B", "C"):
            store.record_crawl_state(loc, "high_confidence", last_status="ok", crawled_at=t_old)
    with scraper_storage.PropertyStore(db) as store:
        store.record_crawl_state("A", "high_confidence", last_status="ok", crawled_at=t_new)
        store.record_crawl_state("B", "high_confidence", last_status="stopped", crawled_at=t_new)
        store.record_crawl_state("C", "high_confidence", last_status="error", crawled_at=t_new)
        store.record_crawl_state("D", "high_confidence", last_status="error", crawled_at=t_new)
        pending = store.get_crawl_state()
        assert pending["B"]["last_crawled_at"] == t_old and pending["D"]["last_crawled_at"] is None
    with scraper_storage.PropertyStore(db) as store:
        state = store.get_crawl_state()
    assert state["A"]["last_crawled_at"] == t_new
    assert state["B"]["last_crawled_at"] == t_old and state["B"]["last_status"] == "stopped"
    assert state["C"]["last_crawled_at"] == t_old and state["C"]["last_status"] == "error"
    assert state["D"]["last_crawled_at"] is None
    targets = [{"location": loc, "tier": "high_confidence"} for loc in "ABCD"]
    order = [t["location"] for t in scraper_main.select_ordered_locations(targets, state)]
    assert order == ["D", "B", "C", "A"]


def test_pacer_default_floor_stays_near_base_delay():
    pacer = scraper_mod.AdaptivePacer(jitter=0.0, sleep_fn=lambda s: None)
    assert pacer.base_delay == scraper_config.REQUEST_DELAY
    for _ in range(500):
        pacer.on_success()
    assert pacer.current_delay == scraper_config.MIN_REQUEST_DELAY


def test_property_ids_parsed_from_search_page():
    html = "<script> var NUMBEROFPROPERTIES = 3; var PROPERTYIDS = [ 3134576,3119156,2953508,];</script>"
    assert scraper_mod.parse_property_ids(html) == [3134576, 3119156, 2953508]
    assert scraper_mod.parse_property_ids("<html>no list</html>") is None
    assert scraper_mod.listing_id_from_url("https://www.openrent.co.uk/property-to-rent/x/room-l7/3086883") == 3086883


def test_id_mode_fetches_only_unseen_adverts_and_remembers_small_ones(tmp_path):
    """One search request lists every advert. Known ones cost no request; an id found to
    be a 2-bed is never fetched again; new ones are fetched by id, rooms first."""
    base = "https://www.openrent.co.uk/property-to-rent/liverpool"
    known_url = f"{base}/5-bed-house-l7/100001"
    now = dt.datetime.now()
    pages = {
        100002: f"{base}/2-bed-flat-l7/100002",
        100003: f"{base}/room-in-a-shared-house-l7/100003",
        100004: f"{base}/6-bed-terraced-house-l7/100004",
    }

    class _IdScraper:
        last_pages_scanned = 1

        def __init__(self, **kwargs):
            pass

        def scrape_ids(self, stop_check=None):
            # 100005 is a studio whose slug shows on the first page: skipped with no request.
            return [100001, 100002, 100003, 100004, 100005], [known_url, f"{base}/studio-flat-l7/100005"]

    fetched: list[int] = []

    def fetch_by_id(i):
        fetched.append(i)
        return pages[i], "<html></html>"

    fake_parser = types.SimpleNamespace(session=None, pacer=None, fetch_property_by_id=fetch_by_id,
                                        parse_property=lambda url, html: _sample_row(url))

    def run(store):
        counters = {"saved": 0, "skipped": 0, "skipped_fresh": 0, "deduped": 0, "gone": 0, "errors": 0}
        scraper_main.scrape_location({"location": "L7", "tier": "high_confidence"}, fake_parser, store, counters,
                                     known_urls=store.load_known_urls(), seen_this_run=set(),
                                     scraper_cls=_IdScraper, refetch_days=30)
        store.flush()
        return counters

    db_path = tmp_path / "ids.db"
    with scraper_storage.PropertyStore(db_path) as store:
        store.queue_upsert(_sample_row(known_url, last_seen=now - dt.timedelta(days=2)))
        store.flush()
        c1 = run(store)
        assert fetched == [100004, 100003, 100002]  # slugs not on the first page: newest id first
        assert c1["saved"] == 2 and c1["skipped_fresh"] == 1 and c1["skipped"] == 2
        assert store.get_crawl_state()["L7"]["last_full_crawled_at"] is not None
        fetched.clear()
        c2 = run(store)
        assert fetched == []  # second run: nothing new, no advert fetched
        assert c2["skipped_fresh"] == 3 and c2["skipped"] == 2


def test_id_mode_reads_results_pages_to_skip_small_flats_without_fetching_them(tmp_path):
    base = "https://www.openrent.co.uk/property-to-rent/london"
    ids = list(range(200001, 200041))  # two results pages
    slugs = {i: (f"{base}/1-bed-flat-n1/{i}" if i % 4 else f"{base}/room-in-a-shared-flat-n1/{i}") for i in ids}

    class _PagedScraper:
        last_pages_scanned = 1

        def __init__(self, **kwargs):
            pass

        def scrape_ids(self, stop_check=None):
            return ids, [slugs[i] for i in ids[:20]]

        def fetch_search_page(self, page):
            return page

        def get_listing_links(self, page):
            return [slugs[i] for i in ids[(page - 1) * 20:page * 20]]

    fetched: list[int] = []
    fake_parser = types.SimpleNamespace(
        session=None, pacer=None, parse_property=lambda url, html: _sample_row(url),
        fetch_property_by_id=lambda i: (fetched.append(i), (slugs[i], "<html></html>"))[1])
    with scraper_storage.PropertyStore(tmp_path / "p.db") as store:
        counters = {"saved": 0, "skipped": 0, "skipped_fresh": 0, "deduped": 0, "gone": 0, "errors": 0}
        scraper_main.scrape_location({"location": "N1", "tier": "high_confidence"}, fake_parser, store, counters,
                                     known_urls={}, seen_this_run=set(), scraper_cls=_PagedScraper)
    assert sorted(fetched) == [i for i in ids if i % 4 == 0]  # only the rooms
    assert counters["result_pages"] == 1 and counters["skipped"] == 30


def test_description_is_the_full_advert_not_the_meta_teaser():
    from bs4 import BeautifulSoup

    html = ('<html><head><meta name="twitter:description" content="Room to rent. This is a family home.   ...">'
            '</head><body><div id="descriptionText" class="description-text"><p>Room to rent.</p>'
            '<p>This is a family home. You would live with the owner and her two children.</p></div></body></html>')
    parser = scraper_parser.PropertyParser("https://www.openrent.co.uk")
    text = parser._get_description(BeautifulSoup(html, "html.parser"))
    assert "live with the owner" in text and "..." not in text
    teaser_only = '<html><head><meta name="twitter:description" content="Room to rent ..."></head></html>'
    assert parser._get_description(BeautifulSoup(teaser_only, "html.parser")) == "Room to rent ..."


def test_parse_and_store_records_raw_html_sha256_and_archives_html(tmp_path):
    import hashlib

    html = '<html><body><h1>3 Bed House, Oak Road, Leeds</h1><div id="descriptionText"><p>Three sharers.</p></div></body></html>'
    parser = scraper_parser.PropertyParser("https://www.openrent.co.uk")
    data = parser.parse_property("https://www.openrent.co.uk/123456", html)
    expected = hashlib.sha256(html.encode("utf-8")).hexdigest()
    assert data["raw_html_sha256"] == expected

    db_path = tmp_path / "hash.db"
    with scraper_storage.PropertyStore(db_path) as store:
        store.queue_upsert(data)
        store.flush()
        row = store.conn.execute("SELECT raw_html_sha256 FROM properties WHERE url = ?", [data["url"]]).fetchone()
        assert row == (expected,)

    out_dir = tmp_path / "raw_html"
    digest = scraper_main._maybe_save_raw_html(out_dir, data["url"], html)
    assert digest == expected
    archived = list(out_dir.glob("123456_*.html"))
    assert len(archived) == 1 and archived[0].read_text(encoding="utf-8") == html
