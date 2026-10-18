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
    assert "Technical &amp; Legal Evidence" in res_html.text or "Technical & Legal Evidence" in res_html.text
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

    res_json = client.get("/api/data")
    assert res_json.status_code == 200
    data = res_json.json()
    assert data["stats"]["flagged_properties"] == 2
    assert len(data["landlords"]) == 1
    assert data["landlords"][0]["agent_name"] == "Ashty S."
    assert len(data["glossary"]) == len(GLOSSARY_ITEMS)
    assert "plain_summary" in data["glossary"][0]
    assert "tenant_guidance" in data["glossary"][0]

    out_dir = tmp_path / "static_out"
    idx = export_static_site(db_path, out_dir)
    assert idx.exists()
    assert (out_dir / "data.json").exists()
    exported_data = json.loads((out_dir / "data.json").read_text())
    assert len(exported_data["properties"]) == 2
