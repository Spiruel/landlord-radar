"""Tests for the PRS Exemptions Register fetcher/parser/resolver.

No network access (invariant 7): fetch_exemptions_by_postcode/fetch_
exemptions are the only network-touching functions in this module and are
never called directly here - parse_exemption_records and resolve_to_uprn
are tested against synthetic dicts/records shaped like the real API
response (field names verified this session against the live service, see
exemptions.py's own module docstring).
"""

from __future__ import annotations

import datetime as dt

from landlord_radar.epc import build_epc_index
from landlord_radar.exemptions import (
    EXEMPTION_DEFAULT_VALIDITY_YEARS,
    Exemption,
    parse_exemption_records,
    resolve_to_uprn,
)
from landlord_radar.normalise import normalise_address
from landlord_radar.schema import EpcRecord

# A real-shaped row, field names as verified against the live API this
# session (see module docstring).
_RAW_ROW = {
    "Id": "a0eQ2000007fTSCIA2",
    "Name": "0102532",
    "Status__c": "Received",
    "Full_Property_Address__c": "172 Prospect Road, SHEFFIELD, S17 4HY",
    "PropertyPostcode__c": "S17 4HY",
    "Registered_Date__c": "2025-11-22T00:00:00.000Z",
}


def test_parse_exemption_records_maps_real_shaped_fields():
    records = parse_exemption_records([_RAW_ROW])
    assert len(records) == 1
    rec = records[0]
    assert rec.exemption_id == "a0eQ2000007fTSCIA2"
    assert rec.reference == "0102532"
    assert rec.address.primary_number == 172
    assert rec.address.postcode_outward == "S17"
    assert rec.registered_date == dt.date(2025, 11, 22)
    assert rec.landlord_name is None


def test_parse_exemption_records_captures_landlord_name_when_present():
    row = dict(_RAW_ROW, LandlordBusinessName__c="RGI Property Group")
    records = parse_exemption_records([row])
    assert records[0].landlord_name == "RGI Property Group"


def test_parse_exemption_records_skips_rows_with_no_address():
    row = dict(_RAW_ROW)
    row["Full_Property_Address__c"] = None
    assert parse_exemption_records([row]) == []


def test_parse_exemption_records_skips_rows_with_no_registered_date():
    row = dict(_RAW_ROW)
    row["Registered_Date__c"] = None
    assert parse_exemption_records([row]) == []


def test_parse_exemption_records_skips_rows_with_an_unparseable_date():
    row = dict(_RAW_ROW, Registered_Date__c="not-a-date")
    assert parse_exemption_records([row]) == []


def _exemption(**kw) -> Exemption:
    base = dict(
        exemption_id="EX1", reference="0102532",
        address=normalise_address("12 Example Road, LS6 1AA"),
        landlord_name=None, registered_date=dt.date(2025, 1, 1),
    )
    base.update(kw)
    return Exemption(**base)


def test_is_presumed_current_within_default_validity_window():
    ex = _exemption(registered_date=dt.date(2024, 1, 1))
    assert ex.is_presumed_current(dt.date(2026, 1, 1)) is True


def test_is_presumed_current_false_past_the_default_window():
    ex = _exemption(registered_date=dt.date(2015, 1, 1))
    assert ex.is_presumed_current(dt.date(2026, 1, 1)) is False


def test_is_presumed_current_respects_a_custom_validity_window():
    ex = _exemption(registered_date=dt.date(2025, 6, 1))
    # 6 months later - inside a 5-year window, outside a 6-month one.
    as_of = dt.date(2026, 1, 1)
    assert ex.is_presumed_current(as_of) is True
    assert ex.is_presumed_current(as_of, validity_years=0) is False


def test_exemption_default_validity_is_five_years():
    assert EXEMPTION_DEFAULT_VALIDITY_YEARS == 5


# --------------------------------------------------------------------------
# resolve_to_uprn: bridges an exemption's free-text address to a real UPRN
# via the EPC address index, reusing epc.best_match rather than a second
# matcher (see exemptions.py's own docstring).
# --------------------------------------------------------------------------

def _epc(uprn: str, address: str) -> EpcRecord:
    return EpcRecord(lmk_key=f"EPC-{uprn}", uprn=uprn, address=normalise_address(address))


def test_resolve_to_uprn_matches_a_confident_exact_address():
    exemption = _exemption(address=normalise_address("12 Ashfield Road, Leeds, LS6 1AA"))
    epc = _epc("100", "12 Ashfield Road, Leeds, LS6 1AA")
    index, by_key = build_epc_index([epc])

    resolved = resolve_to_uprn([exemption], index, by_key)
    assert resolved == {"100": exemption}


def test_resolve_to_uprn_skips_a_number_mismatch():
    """The exact scenario found against real data this session: an
    exemption at number 71 must not resolve against an EPC record at a
    different number on the same street, even though they share street
    and postcode - a number DISAGREE should score near zero regardless."""
    exemption = _exemption(address=normalise_address("71 Horton Road, Manchester, M14 7QB"))
    epc = _epc("100", "41 Horton Road, Manchester, M14 7QB")
    index, by_key = build_epc_index([epc])

    assert resolve_to_uprn([exemption], index, by_key) == {}


def test_resolve_to_uprn_skips_an_epc_record_with_no_uprn():
    exemption = _exemption(address=normalise_address("12 Ashfield Road, Leeds, LS6 1AA"))
    epc = _epc(None, "12 Ashfield Road, Leeds, LS6 1AA")
    index, by_key = build_epc_index([epc])

    assert resolve_to_uprn([exemption], index, by_key) == {}


def test_resolve_to_uprn_handles_no_exemptions():
    index, by_key = build_epc_index([_epc("100", "12 Ashfield Road, Leeds, LS6 1AA")])
    assert resolve_to_uprn([], index, by_key) == {}
