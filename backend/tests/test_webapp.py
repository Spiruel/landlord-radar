"""Unit tests for the FastHTML geospatial and network-graph frontend (`webapp.py`)."""

from __future__ import annotations

import datetime as dt
import json

from starlette.testclient import TestClient

from landlord_radar.normalise import normalise_address
from landlord_radar.schema import Flag, FlagKind, Listing, Severity, Tenure
from landlord_radar.store import connect, insert_flags, upsert_listings
from landlord_radar.triage import TriageResult
from landlord_radar.webapp import (
    GLOSSARY_ITEMS,
    _compute_uncertainty_radius_m,
    build_frontend_payload,
    create_app,
    export_static_site,
)


def _populate_sample_store(db_path):
    conn = connect(db_path)
    seen = dt.date(2026, 10, 17)
    listings = [
        Listing(
            listing_id="openrent-101",
            source="openrent",
            address=normalise_address("Ferndale Avenue, E17"),
            bedrooms=5,
            rent_pcm=850.0,
            tenure=Tenure.ROOM_ONLY,
            seen=seen,
            url="https://www.openrent.co.uk/property-to-rent/london/room-in-a-shared-house-ferndale-avenue-e17/101",
            agent="Ashty S.",
            lat=51.581734,
            lng=-0.000938,
        ),
        Listing(
            listing_id="openrent-102",
            source="openrent",
            address=normalise_address("Greenside, RM8"),
            bedrooms=7,
            rent_pcm=925.0,
            tenure=Tenure.ROOM_ONLY,
            seen=seen,
            url="https://www.openrent.co.uk/property-to-rent/dagenham/room-in-a-shared-house-greenside-rm8/102",
            agent="Ashty S.",
            lat=51.563442,
            lng=0.121985,
        ),
    ]
    upsert_listings(conn, listings)
    results = [
        TriageResult(
            listing=listings[0],
            best_match=None,
            absence=None,
            flags=[
                Flag(
                    listing_id="openrent-101",
                    kind=FlagKind.MEES_BREACH,
                    severity=Severity.STRONG,
                    p_identity=0.92,
                    p_breach=0.70,
                    statute="MEES Regs 2015 reg 23",
                    evidence=[
                        "Matched EPC record's current band is F; MEES floor is band E.",
                        "CAVEAT: a closer, non-EPC-linked UPRN exists 3m from the pin - its own EPC status is unknown.",
                    ],
                )
            ],
        ),
        TriageResult(
            listing=listings[1],
            best_match=None,
            absence=None,
            flags=[
                Flag(
                    listing_id="openrent-102",
                    kind=FlagKind.ROOM_COUNT_INFLATION,
                    severity=Severity.REVIEW,
                    p_identity=0.98,
                    p_breach=0.70,
                    statute="Housing Act 2004 s.65",
                    evidence=["Advert lists 7 bedrooms; EPC records 3 habitable rooms in total."],
                )
            ],
        ),
    ]
    insert_flags(conn, "run-20261017T120000Z", results)
    conn.close()


def test_uncertainty_radius_scales_with_identity_and_closer_uprn_caveat():
    # High p_identity, no caveat -> tight radius
    r_tight = _compute_uncertainty_radius_m(0.99, has_closer_non_epc_uprn=False, closer_uprn_dist_m=None, is_street_level=False)
    # Closer non-EPC UPRN caveat -> wider uncertainty halo
    r_caveat = _compute_uncertainty_radius_m(0.99, has_closer_non_epc_uprn=True, closer_uprn_dist_m=5.0, is_street_level=False)
    # Street-level -> widest halo
    r_street = _compute_uncertainty_radius_m(0.30, has_closer_non_epc_uprn=False, closer_uprn_dist_m=None, is_street_level=True)
    # SV confirmed -> 7m tight ring
    r_sv = _compute_uncertainty_radius_m(0.85, has_closer_non_epc_uprn=True, closer_uprn_dist_m=4.0, is_street_level=False, sv_status="confirmed_match")

    assert r_sv < r_tight < r_caveat < r_street


def test_fasthtml_app_routes_and_static_export(tmp_path):
    db_path = tmp_path / "test.duckdb"
    _populate_sample_store(db_path)

    app = create_app(db_path)
    client = TestClient(app)

    res_html = client.get("/")
    assert res_html.status_code == 200
    assert "LANDLORD RADAR" in res_html.text
    assert "Why Landlord Radar Exists" in res_html.text
    assert "openrent-101" in res_html.text
    assert "Ashty S." in res_html.text
    # Mobile navigation bar & responsive attributes
    assert 'id="mobile-nav"' in res_html.text
    assert 'data-mobile-tab="list"' in res_html.text
    # OpenRent info box & direct links
    assert "openrent-infobox" in res_html.text
    assert "View Live Advert on OpenRent" in res_html.text
    assert "bindPopup" in res_html.text
    # Plain-English layperson language + expandable <details>
    assert "Fails Minimum Energy Standard (EPC Rated F or G)" in res_html.text
    assert "expandable-box" in res_html.text
    assert "How This Was Worked Out" in res_html.text
    # 5 new improvements (Export CSV, Copy Case Summary, Share Link, Multi-Sort, Theme Toggle)
    assert 'id="btn-export-csv"' in res_html.text
    assert "__copyCaseSummary" in res_html.text
    assert "__copyShareLink" in res_html.text
    assert 'id="select-sort"' in res_html.text
    assert 'id="btn-theme"' in res_html.text
    # Image Lightbox & Street View zoom
    assert 'id="modal-image-lightbox"' in res_html.text
    assert "__openImageLightbox" in res_html.text
    # EPC Direct Link & Tooltips on click
    assert "find-energy-certificate.service.gov.uk" in res_html.text
    assert "this.openTooltip()" in res_html.text
    # Verify pure OpenStreetMap basemap (no CartoDB)
    assert "cartodb" not in res_html.text.lower()
    assert "tile.openstreetmap.org" in res_html.text
    # Landlord straight lines (no centroid marker or centroid gfx)
    assert "Landlord Portfolio Centre" not in res_html.text
    assert "Landlord Link:" in res_html.text
    # Landlord Portfolio Drawer & Cohort Statistical Benchmarks
    assert "Cohort Statistical Benchmark" in res_html.text
    assert "Operational Footprint" in res_html.text
    assert "Est. Rent at Risk (RRO)" in res_html.text
    # Mobile UX additions (Locate Me, Bottom-sheet backdrop & drag handle, sticky action bar)
    assert 'id="btn-locate-me"' in res_html.text
    assert 'id="graph-trend-drawer-backdrop"' in res_html.text
    assert 'mobile-inspector-action-bar' in res_html.text
    assert 'drawer-drag-handle' in res_html.text

    # Divider & section borders
    assert 'id="right-panel-divider"' in res_html.text
    assert 'inspector-card-container' in res_html.text
    assert 'landlord-card-container' in res_html.text
    assert 'initPanelDivider' in res_html.text

    res_json = client.get("/api/data")
    assert res_json.status_code == 200
    data = res_json.json()
    assert data["stats"]["flagged_properties"] == 2
    assert len(data["landlords"]) == 1
    assert data["landlords"][0]["agent_name"] == "Ashty S."
    assert "max_span_km" in data["landlords"][0]
    assert "room_inflation_pct" in data["landlords"][0]
    assert "landlord_benchmarks" in data["stats"]
    assert data["stats"]["landlord_benchmarks"]["total_repeat_landlords"] == 1
    assert len(data["glossary"]) == len(GLOSSARY_ITEMS)
    assert "plain_summary" in data["glossary"][0]
    assert "tenant_guidance" in data["glossary"][0]

    out_dir = tmp_path / "static_out"
    idx = export_static_site(db_path, out_dir)
    assert idx.exists()
    assert (out_dir / "data.json").exists()
    exported_data = json.loads((out_dir / "data.json").read_text())
    assert len(exported_data["properties"]) == 2


def test_mees_refutation_and_register_staleness_in_frontend_payload(tmp_path):
    from landlord_radar.store import insert_flags, upsert_listings, upsert_streetview_verifications

    db_path = tmp_path / "test_refute.duckdb"
    conn = connect(db_path)
    seen = dt.date(2026, 10, 18)
    listing = Listing(
        listing_id="openrent-2964726",
        source="openrent",
        address=normalise_address("Norwood Road, S5"),
        bedrooms=5,
        rent_pcm=1200.0,
        tenure=Tenure.ROOM_ONLY,
        seen=seen,
        url="https://www.openrent.co.uk/2964726",
        agent="Test Agent",
        lat=53.406367,
        lng=-1.461878,
    )
    upsert_listings(conn, [listing])

    # Insert initial triage flags: mees_breach (imputed from neighbour 67 Band G) and no_licence_mandatory
    triage_res = TriageResult(
        listing=listing,
        best_match=None,
        absence=None,
        flags=[
            Flag(
                listing_id="openrent-2964726",
                kind=FlagKind.MEES_BREACH,
                severity=Severity.STRONG,
                p_identity=0.65,
                p_breach=0.65,
                statute="MEES Regs 2015 reg 23",
                evidence=["Matched EPC record's current band is G; MEES floor is band E."],
            ),
            Flag(
                listing_id="openrent-2964726",
                kind=FlagKind.NO_LICENCE_MANDATORY,
                severity=Severity.REVIEW,
                p_identity=0.25,
                p_breach=0.92,
                statute="Housing Act 2004 s.55",
                evidence=["PROVISIONAL: register snapshot is 45 day(s) older than this listing."],
            ),
        ],
    )
    insert_flags(conn, "run-20261018T191731Z", [triage_res])

    # Insert streetview verification refuting the MEES breach (door 69 verified Band D)
    sv_row = {
        "listing_id": "openrent-2964726",
        "status": "refuted_wrong_uprn",
        "openrent_sv_lat": 53.406367,
        "openrent_sv_lng": -1.461878,
        "openrent_sv_heading": 280.84,
        "openrent_sv_pitch": -0.16,
        "panoid": "pano_123",
        "sv_reverse_address": "69 Norwood Rd",
        "inferred_door_number": 69,
        "ray_confirmed_uprn": "100051043392",
        "ray_lateral_offset_m": 2.35,
        "ray_forward_dist_m": 16.83,
        "has_exterior_photo": True,
        "exterior_photo_url": "https://example.com/ext.jpg",
        "exterior_confidence": 0.82,
        "target_similarity": 0.61,
        "contrast_panoid": "pano_ctrl",
        "contrast_address": "96 Norwood Rd",
        "contrast_similarity": 0.68,
        "contrast_margin": -0.07,
        "p_identity_before": 0.25,
        "p_identity_after": 0.15,
        "evidence_summary": "REFUTED MEES BREACH: Exact SV door '69 Norwood Rd' is EPC Band D (compliant with MEES minimum Band E floor).",
        "verified_at": dt.datetime.now(dt.timezone.utc),
    }
    upsert_streetview_verifications(conn, [sv_row])

    # Insert EPC record for door 69 with Band D
    conn.execute(
        """
        INSERT INTO epc_records (
            lmk_key, uprn, address_raw, postcode_outward, postcode_inward,
            street_key, primary_number, current_band, lodgement_date,
            total_floor_area, habitable_rooms
        ) VALUES (
            'lmk_69a', '100051043392', '69a Norwood Road', 'S5', '7BP',
            'norwood road', 69, 'D', DATE '2024-01-01', 50.0, 5
        )
        """
    )

    payload = build_frontend_payload(conn)
    conn.close()

    props = [p for p in payload["properties"] if p["listing_id"] == "openrent-2964726"]
    assert len(props) == 1
    p = props[0]

    # Verify that MEES is refuted
    assert p["is_mees_refuted"] is True
    assert "mees_breach" not in p["flag_kinds"]
    assert "no_licence_mandatory" in p["flag_kinds"]
    assert len(p["refuted_flags"]) == 1
    assert p["refuted_flags"][0]["kind"] == "mees_breach"
    assert "Refuted via Door Verification" in p["refuted_flags"][0]["badge"]
    # Severity downgraded from strong to review because mees_breach was refuted
    assert p["severity"] == "review"
    # The camera ray can rule a house out, but an unconfirmed ray-hit house is never shown as
    # the advert's address or EPC: only a photo or house-number match identifies the home.
    assert p["epc_current_band"] is None
    assert p["epc_address"] is None
    assert p["determined_postcode_type"] == "street_district"


def test_shadow_hmo_evasion_score_and_flag():
    from types import SimpleNamespace
    from landlord_radar.schema import Tenure, FlagKind
    from landlord_radar.triage import compute_shadow_hmo_evasion_score, check_shadow_hmo_indicators

    # High risk listing with all 4 signals
    listing = SimpleNamespace(
        listing_id="test-shadow-1",
        bedrooms=5,
        rent_pcm=850.0,  # 850 / 5 = 170 <= 220 -> +30
        tenure=Tenure.ROOM_ONLY,  # room_only with no exterior -> +25
        description="Fortnightly communal cleaner included in rent. All bills covered.",  # +20
    )
    epc = SimpleNamespace(total_floor_area=45.0)  # 45 / 5 = 9.0 < 11.0 -> +30

    score, risk, signals = compute_shadow_hmo_evasion_score(
        listing,  # type: ignore[arg-type]
        epc=epc,  # type: ignore[arg-type]
        has_exterior_photo=False,
    )
    assert score == 100  # Capped at 100 (30 + 30 + 25 + 20 = 105 -> 100)
    assert risk == "High"
    assert len(signals) == 4

    flags = check_shadow_hmo_indicators(
        listing,  # type: ignore[arg-type]
        epc=epc,  # type: ignore[arg-type]
        has_exterior_photo=False,
    )
    assert len(flags) == 1
    assert flags[0].kind == FlagKind.SHADOW_HMO_INDICATOR
    assert flags[0].severity == Severity.STRONG
    assert "Multi-factor Shadow HMO Evasion Score: 100/100 (High Risk)" in flags[0].evidence[0]


def test_shadow_hmo_evasion_in_frontend_payload(tmp_path):
    from types import SimpleNamespace
    store_path = tmp_path / "test_shadow.duckdb"
    conn = connect(store_path)
    seen = dt.date(2026, 10, 17)
    listing = Listing(
        listing_id="openrent-shadow-1",
        source="openrent",
        address=normalise_address("10 Radford Road, Nottingham NG7 5FS"),
        bedrooms=5,
        rent_pcm=750.0,  # 150/bed
        tenure=Tenure.ROOM_ONLY,
        seen=seen,
        url="https://www.openrent.co.uk/property-to-rent/nottingham/10-radford-road/shadow-1",
        agent="Direct Landlord",
        lat=52.965,
        lng=-1.168,
        description="Fortnightly communal cleaner provided for shared kitchen and bathroom.",
    )
    upsert_listings(conn, [listing])
    flag = Flag(
        listing_id="openrent-shadow-1",
        kind=FlagKind.NO_LICENCE_MANDATORY,
        severity=Severity.STRONG,
        p_identity=0.95,
        p_breach=0.90,
        evidence=["No licence on Nottingham register."],
    )
    insert_flags(
        conn,
        "run-20261017T120000Z",
        [TriageResult(listing=listing, best_match=None, absence=None, flags=[flag])],
    )
    # Insert matching EPC with floor area 48m² (48/5 = 9.6m²/bed)
    conn.execute(
        """
        INSERT INTO epc_records (
            lmk_key, uprn, address_raw, postcode_outward, postcode_inward,
            street_key, primary_number, current_band, lodgement_date,
            total_floor_area, habitable_rooms
        ) VALUES (
            'lmk_radford', '100012345678', '10 Radford Road', 'NG7', '5FS',
            'radford rd', 10, 'D', DATE '2023-01-01', 48.0, 5
        )
        """
    )

    payload = build_frontend_payload(conn)
    conn.close()

    props = [p for p in payload["properties"] if p["listing_id"] == "openrent-shadow-1"]
    assert len(props) == 1
    p = props[0]
    assert p["evasion_score"] >= 50
    assert p["evasion_level"] == "High"
    assert "shadow_hmo_indicator" in p["flag_kinds"]
    assert any("Price distortion" in s for s in p["evasion_signals"])
    assert any("Floor area compression" in s for s in p["evasion_signals"])
    assert any("Communal cleaner" in s for s in p["evasion_signals"])


def test_evaluate_street_alternatives_discounts_when_licence_exists_on_street():
    from types import SimpleNamespace
    from landlord_radar.schema import Flag, FlagKind, Severity
    from landlord_radar.triage import StreetAlternativeContext, evaluate_street_alternatives

    listing = SimpleNamespace(listing_id="listing-street-1", bedrooms=5)
    flag = Flag(
        listing_id="listing-street-1",
        kind=FlagKind.NO_LICENCE_MANDATORY,
        severity=Severity.STRONG,
        p_identity=0.90,
        p_breach=0.85,
        evidence=["No licence for door 12."],
    )
    # A mandatory licence exists on the same street
    street_ctx = StreetAlternativeContext(
        n_licences=2,
        n_mandatory=1,
        max_licence_capacity=6,
    )

    updated_flags, status, notes = evaluate_street_alternatives(
        listing,  # type: ignore[arg-type]
        [flag],
        street_ctx,
        is_sv_confirmed=False,
    )
    assert status == "discounted_alternative_exists"
    assert len(updated_flags) == 1
    # Confidence discounted to prevent false positive from address matching
    assert updated_flags[0].p_identity < 0.90
    assert updated_flags[0].severity == Severity.REVIEW
    assert any("Street alternative found" in e for e in updated_flags[0].evidence)


def test_evaluate_street_alternatives_strong_when_zero_licences_on_street():
    from types import SimpleNamespace
    from landlord_radar.schema import Flag, FlagKind, Severity
    from landlord_radar.triage import StreetAlternativeContext, evaluate_street_alternatives

    listing = SimpleNamespace(listing_id="listing-street-2", bedrooms=5)
    flag = Flag(
        listing_id="listing-street-2",
        kind=FlagKind.NO_LICENCE_MANDATORY,
        severity=Severity.REVIEW,
        p_identity=0.75,
        p_breach=0.85,
        evidence=["No licence found."],
    )
    # Zero licences on the entire street
    street_ctx = StreetAlternativeContext(
        n_licences=0,
        n_mandatory=0,
    )

    updated_flags, status, notes = evaluate_street_alternatives(
        listing,  # type: ignore[arg-type]
        [flag],
        street_ctx,
        is_sv_confirmed=False,
    )
    assert status == "strong_no_alternatives"
    assert len(updated_flags) == 1
    # Severity elevated to strong because no compliant alternative exists on the street
    assert updated_flags[0].severity == Severity.STRONG
    assert any("Definitive street absence" in e for e in updated_flags[0].evidence)


def test_evaluate_street_alternatives_exempt_when_streetview_confirmed():
    from types import SimpleNamespace
    from landlord_radar.schema import Flag, FlagKind, Severity
    from landlord_radar.triage import StreetAlternativeContext, evaluate_street_alternatives

    listing = SimpleNamespace(listing_id="listing-street-3", bedrooms=5)
    flag = Flag(
        listing_id="listing-street-3",
        kind=FlagKind.NO_LICENCE_MANDATORY,
        severity=Severity.STRONG,
        p_identity=0.95,
        p_breach=0.90,
        evidence=["No licence for door 10."],
    )
    # A licence exists on the street, but Street View confirmed the exact door
    street_ctx = StreetAlternativeContext(
        n_licences=5,
        n_mandatory=2,
        max_licence_capacity=8,
    )

    updated_flags, status, notes = evaluate_street_alternatives(
        listing,  # type: ignore[arg-type]
        [flag],
        street_ctx,
        is_sv_confirmed=True,
    )
    assert status == "exempt_sv_confirmed"
    assert len(updated_flags) == 1
    # Exempt from ambiguity discount: confidence and severity preserved
    assert updated_flags[0].p_identity == 0.95
    assert updated_flags[0].severity == Severity.STRONG
    assert "Exempt from street-level alternative ambiguity discounting" in notes[0]


def test_evaluate_street_combinations_multi_flag_resolution():
    from types import SimpleNamespace
    from landlord_radar.schema import Flag, FlagKind, Severity
    from landlord_radar.triage import StreetBuildingProfile, evaluate_street_combinations

    listing = SimpleNamespace(listing_id="listing-combo-1", bedrooms=5)
    flag_hmo = Flag(
        listing_id="listing-combo-1",
        kind=FlagKind.NO_LICENCE_MANDATORY,
        severity=Severity.STRONG,
        p_identity=0.90,
        p_breach=0.85,
        evidence=["No licence for door 10."],
    )
    flag_mees = Flag(
        listing_id="listing-combo-1",
        kind=FlagKind.MEES_BREACH,
        severity=Severity.STRONG,
        p_identity=0.90,
        p_breach=0.70,
        evidence=["EPC Band G."],
    )

    # Scenario 1: Door 12 is Band C, but unlicensed. Door 14 is licensed, but Band G.
    # NO single building satisfies BOTH flags!
    buildings_no_match = [
        StreetBuildingProfile(door_id="12", current_band="C", has_mandatory=False),
        StreetBuildingProfile(door_id="14", current_band="G", has_mandatory=True, max_lic_cap=6),
    ]

    updated_flags, status, notes = evaluate_street_combinations(
        listing,  # type: ignore[arg-type]
        [flag_hmo, flag_mees],
        buildings_no_match,
        is_sv_confirmed=False,
    )
    assert status == "stronger_match"
    assert all(f.severity == Severity.STRONG for f in updated_flags)
    assert any("Even stronger match" in notes[0] for _ in [1])

    # Scenario 2: Door 16 is BOTH licensed AND Band C!
    # A single building exists that satisfies BOTH flags, so this could be a false positive!
    buildings_with_match = [
        StreetBuildingProfile(door_id="12", current_band="C", has_mandatory=False),
        StreetBuildingProfile(door_id="14", current_band="G", has_mandatory=True, max_lic_cap=6),
        StreetBuildingProfile(door_id="16", current_band="C", has_mandatory=True, max_lic_cap=6),
    ]

    updated_flags_2, status_2, notes_2 = evaluate_street_combinations(
        listing,  # type: ignore[arg-type]
        [flag_hmo, flag_mees],
        buildings_with_match,
        is_sv_confirmed=False,
    )
    assert status_2 == "weaker_match"
    assert all(f.severity == Severity.REVIEW for f in updated_flags_2)
    assert any("Weaker match" in notes_2[0] for _ in [1])
    assert "16" in notes_2[0]


def test_determined_address_and_clear_epc_link_text(tmp_path):
    """Test that determined postcode and address are computed and clear EPC link text is generated."""
    db_file = tmp_path / "test_epc_text.duckdb"
    conn = connect(db_file)

    seen = dt.date(2026, 10, 17)
    listings = [
        Listing(
            listing_id="openrent-door-1",
            source="openrent",
            address=normalise_address("Philip Road, RM13"),
            bedrooms=4,
            rent_pcm=1800.0,
            tenure=Tenure.WHOLE_PROPERTY,
            seen=seen,
            url="https://www.openrent.co.uk/1",
            agent="Agent A",
            lat=51.53,
            lng=0.18,
        ),
        Listing(
            listing_id="openrent-street-1",
            source="openrent",
            address=normalise_address("Dawlish Road, B29"),
            bedrooms=3,
            rent_pcm=1200.0,
            tenure=Tenure.WHOLE_PROPERTY,
            seen=seen,
            url="https://www.openrent.co.uk/2",
            agent="Agent B",
            lat=52.44,
            lng=-1.93,
        ),
    ]
    upsert_listings(conn, listings)

    results = [
        TriageResult(
            listing=listings[0],
            best_match=None,
            absence=None,
            flags=[
                Flag(
                    listing_id="openrent-door-1",
                    kind=FlagKind.NO_LICENCE_SELECTIVE,
                    severity=Severity.STRONG,
                    p_identity=0.95,
                    p_breach=0.85,
                    statute="Housing Act 2004 s.85",
                    evidence=["No licence found"],
                )
            ],
        ),
        TriageResult(
            listing=listings[1],
            best_match=None,
            absence=None,
            flags=[
                Flag(
                    listing_id="openrent-street-1",
                    kind=FlagKind.ROOM_COUNT_INFLATION,
                    severity=Severity.REVIEW,
                    p_identity=0.60,
                    p_breach=0.70,
                    statute="Housing Act 2004 s.65",
                    evidence=["Advert lists 3 beds; EPC has 2 rooms"],
                )
            ],
        ),
    ]
    insert_flags(conn, "run-20261017T120000Z", results)

    # Streetview verification with reverse address for openrent-door-1
    from landlord_radar.store import upsert_streetview_verifications
    sv_row = {
        "listing_id": "openrent-door-1",
        "status": "confirmed_match",
        "openrent_sv_lat": 51.53,
        "openrent_sv_lng": 0.18,
        "openrent_sv_heading": 120.0,
        "openrent_sv_pitch": 0.0,
        "panoid": "pano_p1",
        "sv_reverse_address": "50 Philip Road",
        "inferred_door_number": 50,
        "ray_confirmed_uprn": "100021354530",
        "has_exterior_photo": True,
        "target_similarity": 0.88,
        "verified_at": dt.datetime.now(dt.timezone.utc),
    }
    upsert_streetview_verifications(conn, [sv_row])

    # Insert EPC for 50 Philip Road
    conn.execute(
        """
        INSERT INTO epc_records (
            lmk_key, uprn, address_raw, postcode_outward, postcode_inward,
            street_key, primary_number, current_band, lodgement_date,
            total_floor_area, habitable_rooms
        ) VALUES (
            'lmk_philip_50', '100021354530', '50 Philip Road', 'RM13', '8LU',
            'philip road', 50, 'F', DATE '2023-05-01', 75.0, 4
        )
        """
    )

    payload = build_frontend_payload(conn)
    conn.close()

    p_door = next(p for p in payload["properties"] if p["listing_id"] == "openrent-door-1")
    assert p_door["determined_postcode"] == "RM13 8LU"
    assert p_door["determined_postcode_type"] == "exact_door"
    assert p_door["determined_address"] == "50 Philip Road"
    assert "RM13 8LU" in p_door["epc_link_text"]
    assert "RM13 8LU" in p_door["epc_btn_text"]
    assert "energy-certificate/lmk_philip_50" in p_door["epc_url"]

    p_street = next(p for p in payload["properties"] if p["listing_id"] == "openrent-street-1")
    assert p_street["determined_postcode"] == "B29"
    assert p_street["determined_postcode_type"] == "street_district"
    assert "B29" in p_street["epc_btn_text"]
    assert "B29" in p_street["epc_link_text"]

