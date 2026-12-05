"""The public data has one source, the store, and one way of being made.

scripts/rebuild_site.py and scripts/run_vision_batch.py both end in
webapp.publish_site_from_store; the raw payload is calibrated exactly once; and the
store export doesn't depend on DuckDB's scan order.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from landlord_radar.calibration import recalibrate_payload
from landlord_radar.normalise import normalise_address
from landlord_radar.schema import Flag, FlagKind, Listing, Severity, Tenure
from landlord_radar.store import (
    connect,
    insert_flags,
    property_rollup,
    upsert_listings,
    upsert_streetview_verifications,
)
from landlord_radar.streetview import StreetViewVerificationResult
from landlord_radar.triage import TriageResult
from landlord_radar.webapp import build_frontend_payload, build_site_payload, publish_site_from_store

BATCH_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "run_vision_batch.py"
RUN_ID = "run-20261127T120000Z"
LID = "openrent-201"


def _listing(lid: str, address: str, *, seen: dt.date, agent: str = "Terry S.", bedrooms: int = 5) -> Listing:
    return Listing(
        listing_id=lid, source="openrent", address=normalise_address(address), bedrooms=bedrooms,
        rent_pcm=900.0, tenure=Tenure.ROOM_ONLY, seen=seen, url=f"https://www.openrent.co.uk/{lid}",
        agent=agent, lat=53.4210, lng=-2.9520,
    )


def _flag(lid: str, kind: FlagKind, p_identity: float, p_breach: float) -> Flag:
    return Flag(listing_id=lid, kind=kind, severity=Severity.STRONG, p_identity=p_identity,
                p_breach=p_breach, statute="Housing Act 2004", evidence=["test evidence"])


def _epc(conn, lmk: str, uprn: str, address: str, band: str, lodged: str) -> None:
    a = normalise_address(address)
    conn.execute(
        "INSERT INTO epc_records (lmk_key, uprn, address_raw, street_key, primary_number, postcode_outward, "
        "postcode_inward, current_band, lodgement_date, total_floor_area, habitable_rooms) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 120.0, 6)",
        [lmk, uprn, address, a.street_key, a.primary_number, a.postcode_outward, a.postcode_inward, band, lodged],
    )


def _jpg(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xff\xd8" + b"0" * 400)


def _store(tmp_path: Path) -> Path:
    """One flagged listing on Gilroy Road whose address gives door 47; door 49 has its own EPC."""
    db = tmp_path / "store.duckdb"
    conn = connect(db)
    listing = _listing(LID, "47 Gilroy Road, L6 6BG", seen=dt.date(2026, 11, 20))
    upsert_listings(conn, [listing])
    insert_flags(conn, RUN_ID, [TriageResult(
        listing=listing, best_match=None, absence=None,
        flags=[_flag(LID, FlagKind.NO_LICENCE_SELECTIVE, 0.62, 0.92)],
    )])
    today = dt.date.today()
    conn.execute("INSERT INTO registers (council, snapshot_date, source_path, n_licences) VALUES ('Liverpool', ?, 'x', 1)", [today])
    conn.execute(
        "INSERT INTO licences (council, licence_id, street_key, primary_number, postcode_outward, address_raw, "
        "scheme, snapshot_date) VALUES ('Liverpool', 'L-1', 'gilroy rd', 3, 'L6', '3 Gilroy Road', 'selective', ?)",
        [today],
    )
    _epc(conn, "lmk-47", "U47", "47 Gilroy Road, L6 6BG", "C", "2020-01-01")
    _epc(conn, "lmk-49", "U49", "49 Gilroy Road, L6 6BG", "D", "2021-01-01")
    conn.close()
    return db


def _sv_result(lid: str) -> StreetViewVerificationResult:
    return StreetViewVerificationResult(
        listing_id=lid, status="confirmed_match",
        openrent_sv_lat=53.42101, openrent_sv_lng=-2.95203, openrent_sv_heading=81.234, openrent_sv_pitch=-1.5,
        panoid="pano-1", sv_reverse_address="49 Gilroy Road", inferred_door_number=49, ray_confirmed_uprn="U49",
        ray_lateral_offset_m=1.0, ray_forward_dist_m=12.0, has_exterior_photo=True,
        exterior_photo_url="https://example.com/ext.jpg", exterior_confidence=0.9, target_similarity=0.8,
        contrast_panoid="pano-2", contrast_address="51 Gilroy Road", contrast_similarity=0.5, contrast_margin=0.3,
        p_identity_before=0.62, p_identity_after=0.97,
        evidence_summary="ADVERT SHOWS DOOR NUMBER: 49 read in openrent_photo_2.jpg (OCR 0.99)",
        match_source="door_number", door_licensed=False,
    )


def _run_batch(monkeypatch, db: Path, cache: Path, docs: Path, public: Path) -> None:
    spec = importlib.util.spec_from_file_location("run_vision_batch_under_test", BATCH_SCRIPT)
    batch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch)

    def fake_verify(conn, *, listing_id, cache_root, **_kw):
        # What the real check leaves behind: its photos in the cache, its verdict returned.
        for name in ("openrent_exterior.jpg", "target_sv.jpg", "contrast_sv.jpg", "openrent_photo_2.jpg"):
            _jpg(Path(cache_root) / listing_id / name)
        return _sv_result(listing_id)

    class FakeSession:
        headers: dict = {}

        def close(self):
            pass

    monkeypatch.setattr(batch, "verify_listing_via_streetview", fake_verify)
    monkeypatch.setattr(batch, "LocalFrontageVisionModel", lambda: None)
    monkeypatch.setattr(batch.requests, "Session", FakeSession)
    monkeypatch.setattr(sys, "argv", [
        "run_vision_batch.py", "--db", str(db), "--cache-dir", str(cache), "--docs-dir", str(docs),
        "--output-public", str(public), "--site-dir", str(public.parent), "--scraper-db", str(db.parent / "no_scraper.db"), "--ids", LID,
    ])
    assert batch.main() == 0


def _without_generated_at(payload: dict) -> dict:
    return {k: v for k, v in payload.items() if k != "generated_at"}


def test_street_view_batch_and_rebuild_publish_the_same_data(tmp_path, monkeypatch):
    db, cache = _store(tmp_path), tmp_path / "cache"
    _run_batch(monkeypatch, db, cache, tmp_path / "b_docs", tmp_path / "b_front" / "data.json")
    # The rebuild (scripts/rebuild_site.py) on the store the batch left behind.
    publish_site_from_store(db, tmp_path / "a_docs", tmp_path / "a_front" / "data.json", streetview_cache_dir=cache)

    pub_a = json.loads((tmp_path / "a_front" / "data.json").read_text())
    pub_b = json.loads((tmp_path / "b_front" / "data.json").read_text())
    raw_a = json.loads((tmp_path / "a_docs" / "data.json").read_text())
    raw_b = json.loads((tmp_path / "b_docs" / "data.json").read_text())
    assert _without_generated_at(pub_a) == _without_generated_at(pub_b)
    assert _without_generated_at(raw_a) == _without_generated_at(raw_b)
    assert sorted(p.relative_to(tmp_path / "a_front") for p in (tmp_path / "a_front").rglob("*.jpg")) == \
        sorted(p.relative_to(tmp_path / "b_front") for p in (tmp_path / "b_front").rglob("*.jpg"))
    # The site gets the same data as the static API, in the same files.
    api_a, api_b = tmp_path / "a_front" / "api" / "v1", tmp_path / "b_front" / "api" / "v1"
    assert sorted(p.relative_to(api_a) for p in api_a.rglob("*.json")) == \
        sorted(p.relative_to(api_b) for p in api_b.rglob("*.json"))
    assert json.loads((api_a / "alerts.json").read_text())["properties"] == pub_a["properties"]

    # docs/data.json is the raw export, not a calibrated payload.
    assert not any("calibrated_flags" in p for p in raw_b["properties"])

    (prop,) = [p for p in raw_b["properties"] if p["listing_id"] == LID]
    sv = prop["sv_verification"]
    assert sv["status"] == "confirmed_match" and sv["verified_at"]
    # Everything the batch used to patch in by hand now comes from the store and the cache.
    assert (sv["sv_lat"], sv["sv_lng"], sv["sv_heading"]) == (53.42101, -2.95203, 81.234)
    assert sv["openrent_img_rel"] == f"sv_assets/{LID}/openrent_exterior.jpg"
    assert sv["sv_target_img_rel"] == f"sv_assets/{LID}/target_sv.jpg"
    assert sv["sv_contrast_img_rel"] == f"sv_assets/{LID}/contrast_sv.jpg"
    assert sv["door_number_img_rel"] == f"sv_assets/{LID}/number_photo.jpg" and sv["door_number_read"] == "49"
    assert "heading=81.23" in prop["streetview_url"] and "pitch=-1.50" in prop["streetview_url"]
    # A confirmed match takes the EPC of the house Street View confirmed, not of door 47.
    assert prop["epc_address"] == "49 Gilroy Road, L6 6BG" and prop["epc_lmk_key"] == "lmk-49"
    assert prop["epc_current_band"] == "D"


def test_confirmed_match_keeps_the_confirmed_doors_epc_through_calibration(tmp_path):
    db = _store(tmp_path)
    conn = connect(db)
    upsert_streetview_verifications(conn, [_sv_result(LID).to_store_row()])
    conn.close()
    (prop,) = [p for p in recalibrate_payload(build_site_payload(db))["properties"] if p["listing_id"] == LID]
    assert prop["determined_address"] == "49 Gilroy Road, L6 6BG"
    assert prop["epc_address"] == "49 Gilroy Road, L6 6BG" and prop["epc_current_band"] == "D"


def test_calibrating_twice_is_refused(tmp_path):
    raw = build_site_payload(_store(tmp_path))
    once = recalibrate_payload(raw)
    with pytest.raises(ValueError, match="already calibrated"):
        recalibrate_payload(once)
    # Calibration doesn't touch its input, so the raw payload can still be calibrated.
    assert recalibrate_payload(raw)["properties"] == once["properties"]


def test_store_export_is_the_same_every_time(tmp_path):
    db = _store(tmp_path)
    conn = connect(db)
    upsert_streetview_verifications(conn, [_sv_result(LID).to_store_row()])
    conn.close()
    first = build_site_payload(db)
    for _ in range(3):
        assert _without_generated_at(build_site_payload(db)) == _without_generated_at(first)


def _two_adverts_one_property(tmp_path: Path, *, first_insert: str, checked: str | None) -> Path:
    """Two adverts of the same property whose strongest flags tie."""
    db = tmp_path / f"tie-{first_insert}-{checked}.duckdb"
    conn = connect(db)
    ads = {
        "openrent-301": _listing("openrent-301", "Ullet Road, L8 3SR", seen=dt.date(2026, 10, 21)),
        "openrent-302": _listing("openrent-302", "Ullet Road, L8 3SR", seen=dt.date(2026, 10, 26)),
    }
    upsert_listings(conn, list(ads.values()))
    order = [first_insert] + [lid for lid in ads if lid != first_insert]
    for lid in order:
        insert_flags(conn, RUN_ID, [TriageResult(
            listing=ads[lid], best_match=None, absence=None,
            flags=[_flag(lid, FlagKind.NO_LICENCE_SELECTIVE, 0.6, 0.97)],
        )])
    if checked:
        row = _sv_result(checked).to_store_row() | {"status": "ambiguous_terrace", "listing_id": checked}
        upsert_streetview_verifications(conn, [row])
    conn.close()
    return db


@pytest.mark.parametrize("first_insert", ["openrent-301", "openrent-302"])
def test_tied_adverts_pick_the_checked_then_the_latest_advert(tmp_path, first_insert):
    for checked, expected in ((None, "openrent-302"), ("openrent-301", "openrent-301")):
        conn = connect(_two_adverts_one_property(tmp_path, first_insert=first_insert, checked=checked))
        df = property_rollup(conn, run_ids=[RUN_ID], top_n=10)
        conn.close()
        assert df["listing_id"].tolist() == [expected], (first_insert, checked)
        assert list(df["listing_ids"].iloc[0]) == ["openrent-301", "openrent-302"]


def test_reasons_keep_the_weakest_score_per_kind(tmp_path):
    db = tmp_path / "reasons.duckdb"
    conn = connect(db)
    listing = _listing("openrent-401", "12 Ullet Road, L8 3SR", seen=dt.date(2026, 10, 26))
    upsert_listings(conn, [listing])
    for run, p_id in ((RUN_ID, 0.50), (f"{RUN_ID}-secondpass", 0.48)):
        insert_flags(conn, run, [TriageResult(
            listing=listing, best_match=None, absence=None,
            flags=[_flag("openrent-401", FlagKind.NO_LICENCE_MANDATORY, p_id, 0.96)],
        )])
    payload = build_frontend_payload(conn, calibrate=False)
    conn.close()
    (prop,) = payload["properties"]
    # Two passes disagree: the home is judged on what both support.
    assert [(r["kind"], r["score"]) for r in prop["reasons_parsed"]] == [("no_licence_mandatory", 0.46)]


def test_epc_records_lodged_the_same_day_resolve_to_one_certificate(tmp_path):
    db = tmp_path / "epc.duckdb"
    conn = connect(db)
    listing = _listing("openrent-501", "18 Ashmount Road, N15 4DD", seen=dt.date(2026, 10, 26))
    upsert_listings(conn, [listing])
    insert_flags(conn, RUN_ID, [TriageResult(
        listing=listing, best_match=None, absence=None,
        flags=[_flag("openrent-501", FlagKind.ROOM_COUNT_INFLATION, 0.9, 0.7)],
    )])
    _epc(conn, "lmk-a", None, "Flat 1, 18 Ashmount Road, N15 4DD", "C", "2022-05-05")
    _epc(conn, "lmk-b", None, "Flat 6, 18 Ashmount Road, N15 4DD", "E", "2022-05-05")
    payload = build_frontend_payload(conn, calibrate=False)
    conn.close()
    (prop,) = payload["properties"]
    assert (prop["epc_lmk_key"], prop["epc_address"], prop["epc_current_band"]) == \
        ("lmk-b", "Flat 6, 18 Ashmount Road, N15 4DD", "E")
