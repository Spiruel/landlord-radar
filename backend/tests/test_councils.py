"""Tests for the postcodes.io-backed council/ward resolver.

No network access (invariant 7): fetch_postcode_areas is the only network-
touching function in this module and is never called directly here -
parse_postcode_area_records is tested against a synthetic dict shaped like
the real API response (field names verified this session against the live
service, see councils.py's own module docstring)."""

from __future__ import annotations

from landlord_radar.councils import (
    normalise_postcode_key,
    parse_outcode_area_record,
    parse_postcode_area_records,
)

# A real-shaped entry, field names as verified against api.postcodes.io this
# session (see module docstring).
_RAW_ENTRY = {
    "query": "SW1A 1AA",
    "result": {
        "postcode": "SW1A 1AA",
        "admin_district": "Westminster",
        "admin_ward": "St James's",
        "eastings": 529090,
        "northings": 179645,
        "codes": {"admin_district": "E09000033", "admin_ward": "E05013806"},
    },
}


def test_normalise_postcode_key_strips_space_and_upper_cases():
    assert normalise_postcode_key("sw1a 1aa") == "SW1A1AA"
    assert normalise_postcode_key("SW1A1AA") == "SW1A1AA"


def test_parse_postcode_area_records_maps_real_shaped_fields():
    areas = parse_postcode_area_records([_RAW_ENTRY])
    assert len(areas) == 1
    area = areas[0]
    assert area.postcode == "SW1A1AA"
    assert area.council == "Westminster"
    assert area.council_code == "E09000033"
    assert area.ward == "St James's"
    assert area.ward_code == "E05013806"
    assert area.easting == 529090
    assert area.northing == 179645


def test_parse_postcode_area_records_skips_a_null_result():
    """postcodes.io returns {"query": ..., "result": null} for a postcode
    it doesn't recognise - must be dropped, not crash or fabricate a row."""
    row = {"query": "ZZ99 9ZZ", "result": None}
    assert parse_postcode_area_records([row]) == []


def test_parse_postcode_area_records_skips_a_result_with_no_admin_district():
    row = {"query": "SW1A 1AA", "result": dict(_RAW_ENTRY["result"], admin_district=None)}
    assert parse_postcode_area_records([row]) == []


def test_parse_postcode_area_records_handles_missing_codes_object():
    row = {"query": "SW1A 1AA", "result": {k: v for k, v in _RAW_ENTRY["result"].items() if k != "codes"}}
    areas = parse_postcode_area_records([row])
    assert areas[0].council_code is None
    assert areas[0].ward_code is None


def test_parse_postcode_area_records_handles_no_ward():
    row = {"query": "SW1A 1AA", "result": dict(_RAW_ENTRY["result"], admin_ward=None)}
    areas = parse_postcode_area_records([row])
    assert areas[0].ward is None


def test_parse_postcode_area_records_handles_empty_input():
    assert parse_postcode_area_records([]) == []


# --------------------------------------------------------------------------
# fetch_outcode_areas / parse_outcode_area_record: the outward-code-only
# fallback (real field names/shape verified this session against api.
# postcodes.io/outcodes/{code} - see module docstring's limitation 3).
# --------------------------------------------------------------------------

def test_parse_outcode_area_record_resolves_a_single_council():
    result = {"admin_district": ["Waltham Forest"], "admin_ward": ["Chapel End", "Forest"], "eastings": 1, "northings": 2}
    area = parse_outcode_area_record("E17", result)
    assert area.postcode == "E17"
    assert area.council == "Waltham Forest"
    assert area.ward is None  # never resolved at outcode granularity - see docstring


def test_parse_outcode_area_record_refuses_a_straddling_outcode():
    """RM8 genuinely spans two authorities (verified this session) - must
    resolve to neither, not guess one."""
    result = {"admin_district": ["Barking and Dagenham", "Redbridge"]}
    assert parse_outcode_area_record("RM8", result) is None


def test_parse_outcode_area_record_handles_no_admin_district():
    assert parse_outcode_area_record("ZZ1", {"admin_district": []}) is None
    assert parse_outcode_area_record("ZZ1", {}) is None
