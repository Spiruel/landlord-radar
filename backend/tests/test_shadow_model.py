"""Unit tests for the zero-leakage trained Shadow HMO & evasion predictor."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from landlord_radar.shadow_model import (
    extract_shadow_features,
    parse_listing_features_json,
    scrub_hmo_definition_terms,
    train_evaluate_and_score_shadow_model,
)


def test_scrub_hmo_definition_terms_removes_leaky_tokens() -> None:
    raw = "6 bedroom HMO shared house fully licensed mandatory licence sharers students per room pppw flatshare family home no sharers"
    scrubbed = scrub_hmo_definition_terms(raw)
    low = scrubbed.lower()
    for leaky in ("hmo", "shared house", "licensed", "licence", "sharers", "6 bedroom", "student", "per room", "pppw", "flatshare", "family home"):
        assert leaky not in low


def test_extract_shadow_features_excludes_leaky_rule_proxies() -> None:
    df = pd.DataFrame([{
        "url": "https://www.openrent.co.uk/property-to-rent/manchester/house-m14/123456",
        "title": "Property on Oak Road, M14",
        "price": "£600.00",
        "location": "Oak Road, M14",
        "bedrooms": 5,
        "bathrooms": 1,
        "property_type": "House",
        "description": "Students welcome, bills included, weekly cleaner",
        "features": json.dumps(["Deposit: £200.00", "EPC Rating: F"]),
        "epc_rating": "F",
        "landlord_name": "Alice B.",
        "lat": 53.45,
        "lng": -2.22,
    }])
    X_num, _, _ = extract_shadow_features(df)
    for forbidden in (
        "rent_per_bed_vs_outward_median",
        "beds_per_bathroom",
        "is_flat",
        "is_house",
        "has_student",
        "epc_declared_band_ord",
        "simultaneous_room_count",
        "has_simultaneous_room_cluster",
    ):
        assert forbidden not in X_num.columns


def test_parse_listing_features_json_extracts_operational_fields() -> None:
    raw = json.dumps([
        "Deposit: £200.00",
        "Rent PCM: £2,400.00",
        "Preferred Minimum Tenancy: 2 Months",
        "Furnishing: Furnished",
        "Available From: Today",
        "EPC Not Required",
    ])
    parsed = parse_listing_features_json(raw)
    assert parsed["deposit_amount"] == 200.0
    assert parsed["feature_rent_pcm"] == 2400.0
    assert parsed["min_tenancy_months"] == 2.0
    assert parsed["furnishing_furnished"] == 1.0
    assert parsed["available_immediately"] == 1.0
    assert parsed["epc_not_required"] == 1.0


def test_grouped_cv_shadow_model_trains_and_discovers_unindexed() -> None:
    rng = np.random.default_rng(7)
    rows = []
    labelled = []

    # Create 24 distinct landlords across 2 active councils and 1 unindexed council
    for i in range(90):
        c_idx = i % 2
        council = "Manchester" if c_idx == 0 else "Liverpool"
        ow = "M14" if c_idx == 0 else "L15"
        landlord = f"Landlord {i // 3}"
        is_pos = (i % 5 == 0)
        rent = 420 + (i % 5) * 15 if is_pos else 1600 + (i % 4) * 100
        dep = 150 if is_pos else 1850
        feat = [
            f"Deposit: £{dep}.00",
            f"Rent PCM: £{2200 if is_pos else rent}.00",
            f"Preferred Minimum Tenancy: {2 if is_pos else 12} Months",
            "Furnishing: Furnished" if is_pos else "Furnishing: Unfurnished",
        ]
        if is_pos:
            feat.append("EPC Not Required")
        else:
            feat.append("EPC Rating: C")

        lid_num = 9000000 + i
        lid = f"openrent-{lid_num}"
        rows.append({
            "url": f"https://www.openrent.co.uk/property-to-rent/{council.lower()}/house-{ow.lower()}/{lid_num}",
            "title": f"Property on Street {i}, {ow}",
            "price": f"£{rent:.2f}",
            "location": f"Street {i}, {ow}",
            "bedrooms": 5 if is_pos else 3,
            "bathrooms": 1 if is_pos else 2,
            "property_type": "House",
            "description": (
                "All bills included weekly cleaner lockable door wifi"
                if is_pos
                else "Quiet family home with garden and driveway"
            ),
            "features": json.dumps(feat),
            "epc_rating": None if is_pos else "C",
            "landlord_name": landlord,
            "lat": 53.45 + (i * 0.001),
            "lng": -2.22 + (i * 0.001),
        })
        labelled.append({
            "listing_id": lid,
            "council": council,
            "postcode_outward": ow,
            "street_key": f"street {i}",
            "verdict_tier": "likely_illegal" if is_pos else "needs_review",
            "p_statutory": 0.90 if is_pos else 0.0,
            "flag_kinds": ["no_licence_mandatory"] if is_pos else [],
        })

    # Add an unindexed council candidate exhibiting the exact evasion operational profile
    rows.append({
        "url": "https://www.openrent.co.uk/property-to-rent/leeds/flat-ls6/9999999",
        "title": "Top floor flat, LS6",
        "price": "£410.00",
        "location": "Cardigan Rd, LS6",
        "bedrooms": 5,
        "bathrooms": 1,
        "property_type": "Flat",
        "description": "All bills included weekly cleaner lockable door wifi",
        "features": json.dumps([
            "Deposit: £120.00",
            "Rent PCM: £2400.00",
            "Preferred Minimum Tenancy: 2 Months",
            "Furnishing: Furnished",
            "EPC Not Required",
        ]),
        "epc_rating": None,
        "landlord_name": "Unknown Landlord X",
        "lat": 53.81,
        "lng": -1.58,
    })

    df = pd.DataFrame(rows)
    X_num, texts, _ = extract_shadow_features(df)
    assert len(X_num) == len(df)
    assert "deposit_weeks" in X_num.columns

    artifacts = train_evaluate_and_score_shadow_model(
        df, labelled, active_councils={"Manchester", "Liverpool"}
    )
    rep = artifacts.eval_report
    assert rep["status"] == "trained_and_evaluated"
    assert rep["cohort"] == "hmo_only_no_selective_or_mees"
    assert rep["fold_local_corpus_stats"] is True
    assert rep["council_balanced_weights"] is True
    assert rep["grouped_cv"]["roc_auc"] > 0.85
    assert rep["grouped_cv"]["pr_auc"] > 0.70
    assert rep["leave_one_council_out"]["pr_auc"] is not None
    assert "openrent-9999999" in artifacts.prob_by_listing_id
    assert artifacts.prob_by_listing_id["openrent-9999999"] > 0.50


def test_selective_and_mees_only_flags_are_excluded_from_hmo_positives() -> None:
    rows = []
    labelled = []
    for i in range(50):
        lid_num = 8000000 + i
        lid = f"openrent-{lid_num}"
        rows.append({
            "url": f"https://www.openrent.co.uk/property-to-rent/newham/house-e6/{lid_num}",
            "title": f"House on Road {i}, E6",
            "price": "£1500.00",
            "location": f"Road {i}, E6",
            "bedrooms": 3,
            "bathrooms": 1,
            "property_type": "House",
            "description": "Nice house with garden",
            "features": json.dumps(["Deposit: £1500.00"]),
            "epc_rating": "F",
            "landlord_name": f"Landlord {i}",
            "lat": 51.53 + i * 0.0005,
            "lng": 0.05 + i * 0.0005,
        })
        labelled.append({
            "listing_id": lid,
            "council": "Newham",
            "postcode_outward": "E6",
            "street_key": f"road {i}",
            "verdict_tier": "likely_illegal",
            "p_statutory": 0.85,
            "flag_kinds": ["no_licence_selective"] if i % 2 == 0 else ["mees_breach"],
        })
    art = train_evaluate_and_score_shadow_model(pd.DataFrame(rows), labelled, active_councils={"Newham"})
    assert art.eval_report["status"] == "insufficient_positives"
    assert art.eval_report["n_pos"] == 0


def test_scrub_location_terms_removes_the_adverts_own_place_names() -> None:
    from landlord_radar.shadow_model import scrub_location_terms

    out = scrub_location_terms(
        "Room in a Shared House, Prescot Street, L7 0AB near Liverpool uni, weekly cleaner",
        "Prescot Street, L7",
        "https://www.openrent.co.uk/property-to-rent/liverpool/room-l7/123",
    ).lower()
    for place in ("prescot", "street", "l7", "0ab", "liverpool"):
        assert place not in out
    assert "weekly cleaner" in out
