"""Identity is capped at what each kind of finding has measured, and nothing combines or
floors its way above the evidence (identity_fit, calibration)."""

from __future__ import annotations

import pytest

import landlord_radar.identity_fit as idf
from landlord_radar.calibration import (
    PUBLISHED_TIERS,
    recalibrate_property,
    sanitise_public_payload,
)
from test_calibration import _base_prop

FIT = {"routes": {"licence": {"lo": 0.8}, "house": {"lo": 0.2}, "confirmed": {"lo": 0.6}}}


@pytest.fixture
def fitted(monkeypatch):
    monkeypatch.setattr(idf, "load_fit", lambda path=None: FIT)


def _flag(res, kind):
    return next(f for f in res["calibrated_flags"] if f["kind"] == kind)


def test_licence_finding_is_capped_at_the_measured_licence_rate(fitted):
    res = recalibrate_property(_base_prop(), "2026-11-17")
    f = _flag(res, "no_licence_mandatory")
    assert f["p_identity"] == 0.8 and "cap this house-match estimate at 80%" in f["identity_note"]


def test_a_confirmed_unlicensed_door_rises_only_to_the_confirmed_rate(monkeypatch):
    sv = {"status": "confirmed_match", "has_exterior_photo": True, "door_licensed": False}
    monkeypatch.setattr(idf, "load_fit", lambda path=None: {"routes": {
        "licence": {"lo": 0.5}, "house": {"lo": 0.2}, "confirmed": {"lo": 0.7}}})
    f = _flag(recalibrate_property(_base_prop(sv_verification=sv), "2026-11-17"), "no_licence_mandatory")
    assert f["p_identity"] == 0.7


def test_a_house_record_finding_is_capped_at_the_house_rate_and_dropped_when_refuted(fitted):
    door = dict(flag_kinds=["mees_breach"], street_alternative_status="neutral", street_alternative_note=None,
                reasons_parsed=[{"kind": "mees_breach", "qualifier": "", "score": 0.85}],
                flag_probs={"mees_breach": {"p_identity": 0.95, "p_breach": 0.9,
                                            "evidence": ["Exemptions register checked."]}})
    f = _flag(recalibrate_property(_base_prop(**door), "2026-11-17"), "mees_breach")
    assert f["p_identity"] == 0.2
    refuted = recalibrate_property(
        _base_prop(**door, sv_verification={"status": "refuted_wrong_uprn", "has_exterior_photo": True}),
        "2026-11-17")
    assert all(fl["kind"] != "mees_breach" or fl["p_joint"] == 0 for fl in refuted["calibrated_flags"])


def test_findings_are_not_combined_above_the_strongest():
    prop = _base_prop(
        flag_kinds=["no_licence_mandatory", "no_licence_additional"],
        reasons_parsed=[{"kind": "no_licence_mandatory", "qualifier": "street-level", "score": 0.6},
                        {"kind": "no_licence_additional", "qualifier": "street-level", "score": 0.6}],
        flag_probs={"no_licence_mandatory": {"p_identity": 1.0, "p_breach": 0.6},
                    "no_licence_additional": {"p_identity": 1.0, "p_breach": 0.6}},
    )
    res = recalibrate_property(prop, "2026-11-17")
    best = max(f["p_joint"] for f in res["calibrated_flags"] if f["category"] == "statutory")
    assert res["p_statutory"] == best


def test_the_two_top_tiers_are_published_and_unknown_kinds_are_notes():
    assert PUBLISHED_TIERS == ("likely_illegal", "high_priority")
    prop = _base_prop(flag_kinds=["no_licence_mandatory", "excessive_deposit"],
                      reasons_parsed=[{"kind": "no_licence_mandatory", "qualifier": "street-level", "score": 0.92},
                                      {"kind": "excessive_deposit", "qualifier": "", "score": 0.9}])
    res = recalibrate_property(prop, "2026-11-17")
    dep = next(f for f in res["calibrated_flags"] + res.get("advisory_flags", [])
               if f["kind"] == "excessive_deposit")
    assert dep["category"] == "advisory" and dep["p_joint"] == 0
    low = {**res, "listing_id": "openrent-2", "verdict_tier": "needs_review"}
    pub = sanitise_public_payload({"properties": [res, low], "registers": [], "landlords": [], "clusters": [],
                                   "stats": {}})
    assert [p["listing_id"] for p in pub["properties"]] == [res["listing_id"]]


def test_high_priority_starts_above_the_national_prior():
    from landlord_radar.calibration import _verdict_tier_for_property
    from landlord_radar.constants import NATIONAL_UNLICENSED_SHARE as S

    flag = {"status": "active", "p_joint": 0.3, "kind": "no_licence_mandatory", "category": "statutory",
            "scope": "licence", "freshness_factor": 1.0, "p_identity": 0.5}
    kw = dict(p_indicative=0.0, p_calibrated=0.3, active_flags=[flag], street_alt="weaker_match", p_id_top_active=0.5)
    assert _verdict_tier_for_property(p_statutory=S, **kw) != "high_priority"
    assert _verdict_tier_for_property(p_statutory=S + 0.01, **kw) == "high_priority"


def test_a_confirmed_door_with_a_selective_licence_is_not_published_as_unlicensed():
    sv = {"status": "confirmed_match", "has_exterior_photo": True, "door_licensed": False,
          "door_any_licence": True, "inferred_door_number": 14, "match_source": "door_number"}
    res = recalibrate_property(_base_prop(sv_verification=sv), "2026-11-17")
    assert res["verdict_tier"] not in PUBLISHED_TIERS
    assert all(f["kind"] != "no_licence_mandatory" or f["p_joint"] == 0
               for f in res["calibrated_flags"] + res.get("advisory_flags", []))
