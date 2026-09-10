"""Tests for the PropertyData national-hmo-register stub.

Parsing tests use hand-built inline JSON (invariant 7: synthetic fixtures,
no network). The fetch tests monkeypatch urllib so no real HTTP call is
made; the one real network probe (confirming the API's error-response
shape) was done manually against the live endpoint and is not repeated
here - see propertydata.py's module docstring.
"""

from __future__ import annotations

import datetime as dt
import io
import json

import pytest

from landlord_radar.propertydata import (
    PropertyDataError,
    PropertyDataSchemaError,
    fetch_national_hmo_register_raw,
    parse_national_hmo_register,
)

SNAPSHOT = dt.date(2026, 9, 7)


def test_parse_maps_known_field_candidates():
    raw = {
        "status": "success",
        "hmos": [
            {
                "address": "12 Example Road, Leeds, LS6 1AA",
                "postcode": "LS6 1AA",
                "licence_number": "HMO/2024/001",
                "licence_type": "Mandatory",
                "max_occupants": 6,
                "max_households": 2,
                "start_date": "2024-01-01",
                "expiry_date": "2029-01-01",
                "licence_holder": "A Landlord",
            }
        ],
    }
    licences = parse_national_hmo_register(raw, snapshot_date=SNAPSHOT)
    assert len(licences) == 1
    lic = licences[0]
    assert lic.licence_id == "HMO/2024/001"
    assert lic.address.primary_number == 12
    assert lic.max_persons == 6
    assert lic.max_households == 2
    assert lic.issued == dt.date(2024, 1, 1)
    assert lic.expires == dt.date(2029, 1, 1)
    assert lic.licence_holder == "A Landlord"


def test_parse_falls_back_to_synthetic_id_when_no_reference_present():
    raw = {"results": [{"address": "1 Other Road, Leeds, LS6 1AA"}]}
    licences = parse_national_hmo_register(raw, snapshot_date=SNAPSHOT, default_council="Leeds")
    assert licences[0].licence_id == "propertydata-0"
    assert licences[0].council == "Leeds"


def test_parse_raises_when_no_result_container_found():
    with pytest.raises(PropertyDataSchemaError, match="No result list"):
        parse_national_hmo_register({"status": "success", "something_else": []}, snapshot_date=SNAPSHOT)


def test_parse_raises_when_record_has_no_address():
    raw = {"hmos": [{"licence_number": "HMO/2024/001"}]}
    with pytest.raises(PropertyDataSchemaError, match="no field matching"):
        parse_national_hmo_register(raw, snapshot_date=SNAPSHOT)


class _FakeResponse:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_fetch_raises_propertydata_error_on_api_error_response(monkeypatch):
    # Exact shape confirmed against the live endpoint on 2026-09-07.
    error_payload = {"status": "error", "code": "X02", "message": "Missing input: key"}

    def fake_urlopen(url, timeout=None):
        return _FakeResponse(error_payload)

    monkeypatch.setattr("landlord_radar.propertydata.urllib.request.urlopen", fake_urlopen)
    with pytest.raises(PropertyDataError, match="X02"):
        fetch_national_hmo_register_raw(api_key="bad", postcode="LS6 1AA")


def test_fetch_requires_exactly_one_location_parameter():
    with pytest.raises(ValueError):
        fetch_national_hmo_register_raw(api_key="k")
    with pytest.raises(ValueError):
        fetch_national_hmo_register_raw(api_key="k", postcode="LS6 1AA", location="53.8,-1.5")


def test_fetch_returns_raw_json_on_success(monkeypatch):
    payload = {"status": "success", "hmos": []}

    captured_url = {}

    def fake_urlopen(url, timeout=None):
        captured_url["url"] = url
        return _FakeResponse(payload)

    monkeypatch.setattr("landlord_radar.propertydata.urllib.request.urlopen", fake_urlopen)
    raw = fetch_national_hmo_register_raw(api_key="k", postcode="LS6 1AA", results=20)
    assert raw == payload
    assert "postcode=LS6" in captured_url["url"] or "postcode=LS6+1AA" in captured_url["url"]
    assert "key=k" in captured_url["url"]
