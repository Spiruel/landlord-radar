"""End-to-end tests for scripts/run_openrent_pipeline.py.

Runs the actual main() against fully synthetic fixtures (invariant 7: no
real registers, no real scraper output, no network) and asserts on the
resulting DuckDB store's contents rather than screen-scraping the rich-
formatted console output, which is far more robust to report-formatting
changes and actually exercises the wiring between modules - exactly the
class of bug (a column/header mismatch, a gap-days-off-by-one) that has
previously only been caught by manual runs against real data.

scripts/ isn't a package, so the module is loaded by file path rather than
import.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

import duckdb
import pytest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "run_openrent_pipeline.py"

REGISTER_CSV = (
    "Case Reference,Premises Address,Post Code,Licence Type,"
    "Maximum number of persons,Date of Issue,Valid Until\n"
    'HMO/001,"1 Example Road, Leeds",LS6 1AA,Mandatory HMO,5,01/01/2020,31/12/2030\n'
)


def _load_script_module():
    spec = importlib.util.spec_from_file_location("run_openrent_pipeline_under_test", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_manifest(tmp_path: Path, *, snapshot: str = "2030-01-01") -> Path:
    # snapshot fixed safely in the future so the fixture's staleness is
    # never dependent on the wall-clock date the test happens to run on.
    (tmp_path / "register.csv").write_text(REGISTER_CSV)
    manifest = tmp_path / "registers_manifest.yaml"
    manifest.write_text(
        f'registers:\n  - path: register.csv\n    council: Leeds\n    snapshot_date: "{snapshot}"\n'
    )
    return manifest


def _make_schemes(tmp_path: Path) -> Path:
    schemes = tmp_path / "schemes.yaml"
    schemes.write_text("[]\n")  # no designations: mandatory-only, like the real placeholder file
    return schemes


def _make_openrent_db(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "hmo_properties.db"
    conn = duckdb.connect(str(path))
    conn.execute(
        """
        CREATE TABLE properties (
            url VARCHAR PRIMARY KEY, title VARCHAR, price VARCHAR, location VARCHAR,
            bedrooms INTEGER, bathrooms INTEGER, property_type VARCHAR, description VARCHAR,
            features VARCHAR, date_available VARCHAR, is_hmo BOOLEAN,
            landlord_id VARCHAR, landlord_name VARCHAR,
            last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    for row in rows:
        conn.execute(
            "INSERT INTO properties (url, title, price, location, bedrooms, bathrooms, "
            "property_type, description, features, date_available, is_hmo, landlord_id, landlord_name) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                row.get("url"), row.get("title"), row.get("price"), row.get("location"),
                row.get("bedrooms"), row.get("bathrooms"), row.get("property_type"),
                row.get("description"), json.dumps(row.get("features", [])),
                row.get("date_available"), row.get("is_hmo", False),
                row.get("landlord_id"), row.get("landlord_name"),
            ],
        )
    conn.close()
    return path


def _run(module, tmp_path: Path, *, openrent_db: Path, manifest: Path, schemes: Path) -> Path:
    store_path = tmp_path / "store.duckdb"
    argv = [
        "run_openrent_pipeline.py",
        "--openrent-db", str(openrent_db),
        "--store", str(store_path),
        "--manifest", str(manifest),
        "--schemes", str(schemes),
        "--min-score", "0.0",
    ]
    old_argv = sys.argv
    sys.argv = argv
    try:
        module.main()
    finally:
        sys.argv = old_argv
    return store_path


_ROOM_SHARE = {
    "price": "£2,400 pcm",
    "bedrooms": 6,
    "description": "Six bed house share, bills included, pppw.",
    "is_hmo": True,
}


def test_covered_listing_produces_at_least_one_flag(tmp_path):
    manifest = _make_manifest(tmp_path)
    schemes = _make_schemes(tmp_path)
    openrent_db = _make_openrent_db(tmp_path, [
        {
            **_ROOM_SHARE,
            "url": "https://www.openrent.co.uk/property-to-rent/leeds/1111111",
            "title": "6 Bed House Share, Kelsall Terrace, Leeds LS6 1RP",
            "location": "6 Bed House Share, Kelsall Terrace, Leeds LS6 1RP",
        },
    ])
    module = _load_script_module()
    store_path = _run(module, tmp_path, openrent_db=openrent_db, manifest=manifest, schemes=schemes)

    conn = duckdb.connect(str(store_path), read_only=True)
    n_listings = conn.execute("SELECT count(*) FROM listings").fetchone()[0]
    n_flags = conn.execute("SELECT count(*) FROM flags").fetchone()[0]
    conn.close()
    assert n_listings == 1
    assert n_flags >= 1


def test_out_of_area_listing_produces_no_absence_flags(tmp_path):
    """Same postcode-coverage gate as the unit tests in test_pipeline.py,
    exercised through the real script end to end: a Bristol listing against
    a register that only covers Leeds must not be flagged as unlicensed."""
    manifest = _make_manifest(tmp_path)
    schemes = _make_schemes(tmp_path)
    openrent_db = _make_openrent_db(tmp_path, [
        {
            **_ROOM_SHARE,
            "url": "https://www.openrent.co.uk/property-to-rent/bristol/2222222",
            "title": "6 Bed House Share, Other Road, Bristol BS1 1AA",
            "location": "6 Bed House Share, Other Road, Bristol BS1 1AA",
        },
    ])
    module = _load_script_module()
    store_path = _run(module, tmp_path, openrent_db=openrent_db, manifest=manifest, schemes=schemes)

    conn = duckdb.connect(str(store_path), read_only=True)
    n_flags = conn.execute("SELECT count(*) FROM flags").fetchone()[0]
    conn.close()
    assert n_flags == 0


def test_missing_openrent_db_exits_cleanly(tmp_path):
    manifest = _make_manifest(tmp_path)
    schemes = _make_schemes(tmp_path)
    module = _load_script_module()
    missing = tmp_path / "does_not_exist.db"
    argv = [
        "run_openrent_pipeline.py",
        "--openrent-db", str(missing),
        "--store", str(tmp_path / "store.duckdb"),
        "--manifest", str(manifest),
        "--schemes", str(schemes),
    ]
    old_argv = sys.argv
    sys.argv = argv
    try:
        with pytest.raises(SystemExit) as exc_info:
            module.main()
        assert exc_info.value.code == 1
    finally:
        sys.argv = old_argv


def test_no_listings_exits_without_crashing(tmp_path):
    manifest = _make_manifest(tmp_path)
    schemes = _make_schemes(tmp_path)
    openrent_db = _make_openrent_db(tmp_path, [])  # empty properties table
    module = _load_script_module()
    _run(module, tmp_path, openrent_db=openrent_db, manifest=manifest, schemes=schemes)  # must not raise


def test_store_accumulates_registers_across_runs(tmp_path):
    """A second run with the same store path must upsert, not duplicate -
    exercising store.upsert_register's real conflict path end to end."""
    manifest = _make_manifest(tmp_path)
    schemes = _make_schemes(tmp_path)
    openrent_db = _make_openrent_db(tmp_path, [
        {
            **_ROOM_SHARE,
            "url": "https://www.openrent.co.uk/property-to-rent/leeds/3333333",
            "title": "6 Bed House Share, Kelsall Terrace, Leeds LS6 1RP",
            "location": "6 Bed House Share, Kelsall Terrace, Leeds LS6 1RP",
        },
    ])
    module = _load_script_module()
    store_path = _run(module, tmp_path, openrent_db=openrent_db, manifest=manifest, schemes=schemes)
    _run(module, tmp_path, openrent_db=openrent_db, manifest=manifest, schemes=schemes)

    conn = duckdb.connect(str(store_path), read_only=True)
    n_licences = conn.execute("SELECT count(*) FROM licences").fetchone()[0]
    conn.close()
    assert n_licences == 1  # not 2


def test_split_district_takes_the_streets_council_not_the_districts():
    """RM8 is split between Barking and Dagenham and Redbridge. A street-only advert
    (no inward postcode) must not take the district's cached council before the
    street-level resolver: that applied B&D's designation to Redbridge homes."""
    from types import SimpleNamespace

    from landlord_radar.normalise import normalise_address

    mod = _load_script_module()
    listing = SimpleNamespace(address=normalise_address("Aldington Close, RM8"))
    district_cache = {"RM8": SimpleNamespace(council="Barking and Dagenham", ward=None)}
    resolver = SimpleNamespace(resolve=lambda ow, inw, sk: "Redbridge" if sk else None)
    assert mod.resolve_area(listing, district_cache, resolver).council == "Redbridge"
    # Nothing better known: the district cache is the fallback, as before.
    unknown = SimpleNamespace(resolve=lambda ow, inw, sk: None)
    assert mod.resolve_area(listing, district_cache, unknown).council == "Barking and Dagenham"
