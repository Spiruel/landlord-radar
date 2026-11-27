"""Offline unit tests for advert floor-area parsing and EPC matching (`floor_area_match.py`)."""

from __future__ import annotations

from landlord_radar.floor_area_match import (
    match_floor_area_to_epcs,
    parse_advert_floor_area_sqm,
)


def test_parse_advert_floor_area_sqm_variants() -> None:
    assert parse_advert_floor_area_sqm("Spacious house approx 112 sqm across 3 floors") == 112.0
    assert parse_advert_floor_area_sqm("Total internal floor area: 86.5 m²") == 86.5
    assert parse_advert_floor_area_sqm("Approx 1,000 sq ft terraced home") is None  # comma in number not matched
    assert parse_advert_floor_area_sqm("Approx 1000 sq ft terraced home") == 92.9
    assert parse_advert_floor_area_sqm("Tiny 5 m² storage box") is None


def test_match_floor_area_to_epcs_and_overcrowding_risk() -> None:
    candidates = [
        {"lmk_key": "epc-1", "address_raw": "10 Elm Rd", "total_floor_area": 88.0},
        {"lmk_key": "epc-2", "address_raw": "12 Elm Rd", "total_floor_area": 140.0},
    ]
    res = match_floor_area_to_epcs(advert_sqm=90.0, bedrooms=9, epc_candidates=candidates)
    assert res["n_area_matches"] == 1
    assert res["matched_lmk_keys"] == ["epc-1"]
    assert res["area_per_bedroom_sqm"] == 10.0
    assert res["overcrowding_risk"] == "tight_subdivided_ratio"

    res_stat = match_floor_area_to_epcs(advert_sqm=35.0, bedrooms=6, epc_candidates=candidates)
    assert res_stat["overcrowding_risk"] == "statutory_below_6_51sqm"


def test_match_floor_area_skips_nan_epc_floor_area() -> None:
    candidates = [
        {"lmk_key": "epc-nan", "address_raw": "1 Elm Rd", "total_floor_area": float("nan")},
        {"lmk_key": "epc-ok", "address_raw": "3 Elm Rd", "total_floor_area": 80.0},
    ]
    res = match_floor_area_to_epcs(advert_sqm=None, bedrooms=4, epc_candidates=candidates)
    assert res["matched_epc_sqm"] == 80.0
    assert res["matched_lmk_keys"] == ["epc-ok"]
    assert res["area_per_bedroom_sqm"] == 20.0

    only_nan = match_floor_area_to_epcs(
        advert_sqm=float("nan"), bedrooms=4, epc_candidates=candidates[:1]
    )
    assert only_nan["matched_epc_sqm"] is None
    assert only_nan["area_per_bedroom_sqm"] is None
    assert only_nan["matched_lmk_keys"] == []
