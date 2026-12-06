"""Unit tests for Bayesian street identity, survival freshness, and SV refutation fixes."""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path

import pytest

from landlord_radar.calibration import (
    FRESHNESS_LAMBDA_PER_DAY,
    TOTAL_EW_HOUSING_AUTHORITIES,
    anonymise_landlord_name,
    bayesian_street_identity_posterior,
    recalibrate_payload,
    recalibrate_property,
    register_freshness_survival,
    sanitise_public_payload,
)


def _base_prop(**overrides):
    prop = {
        "listing_id": "openrent-9999999",
        "address": "Oakfield Road, L6",
        "determined_address": "12 Oakfield Road",
        "determined_postcode": "L6 1AA",
        "determined_postcode_type": "exact_door",
        "postcode_outward": "L6",
        "council": "Liverpool",
        "register_snapshot_date": "2026-11-17T00:00:00",
        "register_age_days": 0,
        "bedrooms": 6,
        "rent_pcm": 500.0,
        "agent_name": "Test Landlord",
        "max_p_joint": 0.92,
        "top_p_identity": 1.0,
        "top_p_breach": 0.92,
        "severity": "strong",
        "flag_kinds": ["no_licence_mandatory"],
        "street_alternative_status": "stronger_match",
        "street_alternative_note": "Checked all 120 building(s) on oakfield rd. 0 buildings satisfy.",
        "reasons_parsed": [{"kind": "no_licence_mandatory", "qualifier": "street-level", "score": 0.92}],
        "has_closer_non_epc_uprn": False,
        "sv_verification": None,
        "refuted_flags": None,
    }
    prop.update(overrides)
    return prop


def test_exponential_survival_freshness_and_180_day_hard_gate():
    s0, st0 = register_freshness_survival("Liverpool", "2026-11-17", 0)
    assert s0 == 1.0 and st0 == "fresh"

    s30, st30 = register_freshness_survival("Liverpool", "2026-10-18", 30)
    assert st30 == "fresh" and abs(s30 - math.exp(-FRESHNESS_LAMBDA_PER_DAY * 30)) < 1e-3

    s90, st90 = register_freshness_survival("Manchester", "2026-08-19", 90)
    assert st90 == "aging" and 0.84 < s90 < 0.86

    s180, st180 = register_freshness_survival("Lambeth", "2026-05-21", 180)
    assert st180 == "old" and 0.71 < s180 < 0.74

    assert register_freshness_survival("Stockport", "2026-04-10", 221) == (0.0, "stale")
    assert register_freshness_survival("Unresolved", None, None) == (0.0, "missing")


def test_bayesian_street_identity_posterior_bounds_and_monotonicity():
    # N=0 vacuous sweep must not promote
    p_vac, st_vac = bayesian_street_identity_posterior(0.55, 0, 0)
    assert p_vac == 0.55 and st_vac == "neutral"

    # K=0: the house doesn't matter, only the street; confidence doesn't grow with N
    p_small, st_s = bayesian_street_identity_posterior(0.50, 3, 0)
    p_large, st_l = bayesian_street_identity_posterior(0.50, 120, 0)
    assert st_s == "stronger_match" and st_l == "stronger_match"
    assert p_small == p_large == 0.50  # the street's own confidence, no hand-set floor

    # Staleness is priced once, in calibration, not by a flat cut here.
    p_prov, _ = bayesian_street_identity_posterior(0.60, 50, 0, is_provisional=True)
    assert p_prov == 0.60

    # K>=1 shrinks monotonically as compliant alternatives increase
    p_k1, st1 = bayesian_street_identity_posterior(0.80, 5, 1, scope="licence", r=8)
    p_k4, st4 = bayesian_street_identity_posterior(0.80, 5, 4, scope="licence", r=8)
    assert st1 == "weaker_match" and st4 == "weaker_match"
    assert p_k4 < p_k1 < 0.80


def test_raycast_only_sv_refutation_clears_door_flag_and_reverts_address():
    # Reproduces bug where has_exterior_photo=False caused SV refutation to be ignored
    prop = _base_prop(
        listing_id="openrent-2992050",
        address="Spring Bank House, LS6",
        determined_address="Flat 1, 53 Headingley Lane",
        council="Leeds",
        register_snapshot_date=None,
        register_age_days=None,
        max_p_joint=0.644,
        top_p_identity=0.92,
        top_p_breach=0.70,
        flag_kinds=["room_count_inflation"],
        reasons_parsed=[{"kind": "room_count_inflation", "qualifier": "geo", "score": 0.64}],
        sv_verification={
            "status": "refuted_wrong_uprn",
            "has_exterior_photo": False,
            "sv_reverse_address": "Flat 1, 53 Headingley Lane",
            "p_identity_before": 0.50,
            "p_identity_after": 0.225,
        },
    )
    res = recalibrate_property(prop, "2026-11-17")
    assert res["verdict_tier"] == "downgraded"
    assert res["sv_refutation_fixed"] is True
    assert res["determined_address"] == "Spring Bank House, LS6"
    assert res["determined_postcode_type"] == "street_district"
    assert res["flag_kinds"] == []
    assert len(res["refuted_flags"]) == 1


def test_sv_refuted_preserves_street_wide_mandatory_licence_impossibility():
    prop = _base_prop(
        listing_id="openrent-3049097",
        address="Hunters Lane, L15",
        determined_address="127 Hunters Ln",
        flag_kinds=["no_licence_mandatory", "room_count_inflation"],
        reasons_parsed=[
            {"kind": "no_licence_mandatory", "qualifier": "street-level", "score": 0.92},
            {"kind": "room_count_inflation", "qualifier": "geo", "score": 0.60},
        ],
        sv_verification={
            "status": "refuted_wrong_uprn",
            "has_exterior_photo": True,
            "sv_reverse_address": "127 Hunters Ln",
        },
    )
    res = recalibrate_property(prop, "2026-11-17")
    assert res["verdict_tier"] == "likely_illegal"
    assert res["flag_kinds"] == ["no_licence_mandatory"]
    assert res["determined_address"] == "Hunters Lane, L15"
    assert len(res["refuted_flags"]) == 1
    assert res["refuted_flags"][0]["kind"] == "room_count_inflation"


def test_grouped_noisy_or_prevents_double_counting_overlapping_licence_schemes():
    prop = _base_prop(
        top_p_identity=1.0,
        top_p_breach=0.60,
        max_p_joint=0.60,
        flag_kinds=["no_licence_mandatory", "no_licence_additional", "no_licence_selective"],
        reasons_parsed=[
            {"kind": "no_licence_mandatory", "qualifier": "street-level", "score": 0.60},
            {"kind": "no_licence_additional", "qualifier": "street-level", "score": 0.60},
            {"kind": "no_licence_selective", "qualifier": "street-level", "score": 0.60},
        ],
    )
    res = recalibrate_property(prop, "2026-11-17")
    # Same legal family ('licence') should take max (~0.60), NOT 1 - 0.4^3 = 0.936
    assert res["p_statutory"] < 0.65


def test_recalibrate_real_docs_snapshot_invariants():
    raw_path = Path(__file__).resolve().parents[1] / "docs" / "data.json"
    if not raw_path.exists():
        return
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    if any("calibrated_flags" in p for p in raw.get("properties") or []):
        pytest.skip("docs/data.json predates the raw export; rebuild it with scripts/rebuild_site.py")
    out = recalibrate_payload(raw)
    assert out["stats"]["flagged_properties"] == len(out["properties"])
    assert sum(out["stats"]["tier_counts"].values()) == len(out["properties"])
    assert out["stats"]["sv_stats"]["exterior_compared"] == out["stats"]["sv_verified_count"]
    # openrent-2858828 left this list when the calibrated Street View rules (blind test)
    # stopped treating a -0.007 photo margin as a mismatch; it is now a look-alike terrace.
    # They must not be published; no longer being flagged at all also satisfies that.
    for lid in ("openrent-2992050", "openrent-2890649", "openrent-3024615"):
        match = next((p for p in out["properties"] if p["listing_id"] == lid), None)
        assert match is None or match["verdict_tier"] in ("needs_review", "downgraded"), lid


def test_sanitise_public_payload_anonymises_removes_foi_and_filters_tiers():
    p_illegal_1 = _base_prop(listing_id="openrent-1", agent_name="Jane Doe", cluster_id="agent:Jane Doe")
    p_illegal_2 = _base_prop(listing_id="openrent-2", agent_name="Jane Doe", address="Smithdown Rd, L15")
    p_review = _base_prop(
        listing_id="openrent-3",
        agent_name="Review Landlord",
        top_p_identity=0.40,
        top_p_breach=0.60,
        max_p_joint=0.24,
        street_alternative_status="weaker_match",
        street_alternative_note="Checked all 10 building(s) on elm st. 2 address(es) on this street satisfy.",
    )
    p_refuted = _base_prop(
        listing_id="openrent-4",
        agent_name="Refuted Landlord",
        council="Leeds",
        register_snapshot_date=None,
        register_age_days=None,
        flag_kinds=["room_count_inflation"],
        reasons_parsed=[{"kind": "room_count_inflation", "qualifier": "geo", "score": 0.65}],
        sv_verification={"status": "refuted_wrong_uprn", "has_exterior_photo": False, "sv_reverse_address": "10 Elm St",
                         "openrent_img_rel": "sv_assets/openrent-4/openrent_exterior.jpg"},
    )
    raw = {
        "generated_at": "2026-11-17T00:00:00",
        "properties": [p_illegal_1, p_illegal_2, p_review, p_refuted],
        "landlords": [{"agent_name": "Jane Doe", "n_properties": 2}],
        "clusters": [{"cluster_id": "listing:1", "canonical_name": "Jane Doe", "member_names": "Jane Doe, J. Doe",
                      "n_flagged_listings": 9, "councils": "Liverpool, Leeds"}],
        "stats": {"landlord_benchmarks": {"total_portfolio_properties": 40, "cohort_median_rent_per_bed": 117.0}},
        "registers": [
            {"council": "Liverpool", "snapshot_date": "2026-11-17", "n_licences": 2831},
            {"council": "Stockport", "snapshot_date": "2026-04-10", "n_licences": 134},
        ],
        "foi_requests": [{"council": "Leeds", "wdtk_request_slug": "test", "url": "https://www.whatdotheyknow.com/request/test"}],
    }
    cal = recalibrate_payload(raw)
    pub = sanitise_public_payload(cal)

    assert "foi_requests" not in pub
    assert [p["listing_id"] for p in pub["properties"]] == ["openrent-1", "openrent-2"]
    alias_1 = pub["properties"][0]["agent_name"]
    alias_2 = pub["properties"][1]["agent_name"]
    assert alias_1 == alias_2
    assert alias_1 != "Jane Doe" and "Jane" not in alias_1
    assert pub["properties"][0]["cluster_id"] == f"alias:{alias_1}"
    assert re.match(r"^[A-Za-z]+(?:-[A-Za-z]+)+$", alias_1), f"Expected uidgen format, got {alias_1!r}"
    assert not any(ch.isdigit() for ch in alias_1)
    # Different landlords map to distinct uidgen aliases
    other_alias = anonymise_landlord_name("John Smith", {}, set())
    assert other_alias != alias_1 and re.match(r"^[A-Za-z]+(?:-[A-Za-z]+)+$", other_alias)
    assert anonymise_landlord_name("Unattributed Agent", {}, set()) == "Unattributed Agent"

    serialised = json.dumps(pub)
    for forbidden in ("Jane Doe", "J. Doe", "Review Landlord", "Refuted Landlord", "whatdotheyknow"):
        assert forbidden not in serialised

    # Flagged but not alerts: listed lean, pseudonymised, with why they were held back.
    held = {h["listing_id"]: h for h in pub["held_back"]}
    assert set(held) == {"openrent-3", "openrent-4"}
    assert held["openrent-4"]["reason"] == "refuted"
    assert held["openrent-4"]["findings"] == ["room_count_inflation"]
    assert held["openrent-3"]["reason"] == "low_confidence"
    for h in held.values():
        assert re.match(r"^[A-Za-z]+(?:-[A-Za-z]+)+$", h["agent_name"])
        assert not {"evidence", "epc_address", "register_extract"} & set(h)
        assert not any(k.endswith("_img_rel") for k in (h.get("sv_verification") or {}))
    assert pub["stats"]["excluded_low_or_refuted"] == len(pub["held_back"])
    # Enough to show how the address and the finding were worked out, but no photos; a
    # ruled-out check doesn't name the house it ruled out.
    assert held["openrent-4"]["sv_verification"]["sv_reverse_address"] == "the suggested house"
    assert held["openrent-3"]["calibrated_flags"] and "street_alternative_status" in held["openrent-3"]
    assert "10 Elm St" not in json.dumps(pub["held_back"])


    assert len(pub["landlords"]) == 1
    assert pub["landlords"][0]["agent_name"] == alias_1
    # Aggregates count published alerts only, not held-back adverts.
    (cl,) = pub["clusters"]
    assert cl["n_flagged_listings"] == 2 and cl["councils"] == "Liverpool"
    bench = pub["stats"]["landlord_benchmarks"]
    assert "cohort_median_rent_per_bed" not in bench
    assert bench["total_portfolio_properties"] == sum(l["n_properties"] for l in pub["landlords"])
    cov = pub["stats"]["authority_coverage"]
    assert cov["total_ew_authorities"] == TOTAL_EW_HOUSING_AUTHORITIES
    assert cov["indexed_councils"] == 2
    assert cov["active_councils"] == 1
    assert cov["stale_councils"] == 1
    assert cov["unindexed_councils_in_audit"] == ["Leeds"]
    assert cov["england_expected_hmos"] == 458855
    assert cov["wales_expected_hmos"] == 18490
    assert cov["total_ew_expected_hmos"] == 477345
    assert cov["active_expected_hmos"] == 16494  # Liverpool active
    assert cov["stale_expected_hmos"] == 149     # Stockport stale
    assert cov["indexed_expected_hmos"] == 16494 + 149
    assert cov["hmo_coverage_pct"] == round(((16494 + 149) / 477345) * 100.0, 1)
    assert cov["active_hmo_coverage_pct"] == round((16494 / 477345) * 100.0, 1)
    assert cov["stale_hmo_coverage_pct"] == round((149 / 477345) * 100.0, 1)
    by_reg = {r["council"]: r for r in pub["registers"]}
    assert by_reg["Liverpool"]["expected_hmos"] == 16494
    assert by_reg["Stockport"]["expected_hmos"] == 149


def test_sanitise_public_payload_emits_strict_json_for_missing_floats():
    prop = _base_prop(listing_id="openrent-1", agent_name="Jane Doe")
    prop["floor_area_check"] = {"advert_sqm": None, "matched_epc_sqm": float("nan"), "area_per_bedroom_sqm": float("inf")}
    raw = {"generated_at": "2026-11-17T00:00:00", "properties": [prop], "landlords": [], "registers": []}
    pub = sanitise_public_payload(recalibrate_payload(raw))
    fa = pub["properties"][0]["floor_area_check"]
    assert fa["matched_epc_sqm"] is None and fa["area_per_bedroom_sqm"] is None
    json.dumps(pub, allow_nan=False)  # raises if any NaN/inf survived


def test_landlord_correlation_prior_boosts_cross_street_only_and_preserves_identity():
    p_street_a = _base_prop(
        listing_id="openrent-a1",
        address="Street A, L15",
        street_key="street a",
        postcode_outward="L15",
        agent_name="Multi Owner",
        cluster_id="cluster-mo",
        top_p_identity=0.95,
        top_p_breach=0.90,
        max_p_joint=0.855,
    )
    p_street_b = _base_prop(
        listing_id="openrent-b1",
        address="Street B, L15",
        street_key="street b",
        postcode_outward="L15",
        agent_name="Multi Owner",
        cluster_id="cluster-mo",
        top_p_identity=0.88,
        top_p_breach=0.60,
        max_p_joint=0.528,
        reasons_parsed=[{"kind": "no_licence_mandatory", "qualifier": "street-level", "score": 0.528}],
    )
    # Same-street duplicate ad must NOT boost itself (n_other == 0 distinct streets)
    p_single_same_street = _base_prop(
        listing_id="openrent-c1",
        address="Street C, L15",
        street_key="street c",
        postcode_outward="L15",
        agent_name="Solo Owner",
    )
    p_single_same_street_dup = _base_prop(
        listing_id="openrent-c2",
        address="Street C, L15",
        street_key="street c",
        postcode_outward="L15",
        agent_name="Solo Owner",
    )
    out = recalibrate_payload({
        "generated_at": "2026-11-17T00:00:00",
        "properties": [p_street_a, p_street_b, p_single_same_street, p_single_same_street_dup],
        "registers": [],
    })
    b_res = next(p for p in out["properties"] if p["listing_id"] == "openrent-b1")
    c_res = next(p for p in out["properties"] if p["listing_id"] == "openrent-c1")

    # The landlord's record on other streets never raises a finding's confidence.
    assert b_res["landlord_prior"]["boosted"] is False
    assert b_res["landlord_prior"]["bayes_factor"] <= 1.0
    assert b_res["p_calibrated"] <= b_res["landlord_prior"]["p_calibrated_before"]
    # p_identity must remain untouched by landlord correlation (the street's own 0.88,
    # with no hand-set floor raising it)
    assert b_res["calibrated_flags"][0]["p_identity"] == 0.88
    assert "landlord_prior" not in c_res


def test_statutory_exemption_and_sv_mismatch_cap(monkeypatch):
    from landlord_radar.text_rules import detect_hmo_statutory_exemption

    code_fam, reason_fam = detect_hmo_statutory_exemption(
        title="5 bed family home", description="Ideal for a family, no sharers."
    )
    assert code_fam == "single_family_only" and reason_fam

    code_pbsa, _ = detect_hmo_statutory_exemption(
        title="Student studio block", agent_name="Unite Students Ltd"
    )
    assert code_pbsa == "pbsa_or_social_landlord"

    # Exemption invalidates mandatory/additional licence flags
    exempt_prop = _base_prop(
        hmo_exemption_code="single_family_only",
        hmo_exemption_reason=reason_fam,
    )
    res_ex = recalibrate_property(exempt_prop, "2026-11-17")
    assert res_ex["flag_kinds"] == []
    assert res_ex["verdict_tier"] == "downgraded"
    assert len(res_ex["refuted_flags"]) == 1

    # A licence finding's identity is capped at the measured rate for licence findings
    # (identity_fit), whatever Street View made of the suggested house.
    import landlord_radar.identity_fit as idf
    monkeypatch.setattr(idf, "load_fit", lambda path=None: {"routes": {
        "licence": {"lo": 0.85}, "house": {"lo": 0.3}, "confirmed": {"lo": 0.6}}})
    sv_miss_prop = _base_prop(
        sv_verification={"status": "refuted_wrong_uprn", "has_exterior_photo": True, "sv_reverse_address": "12 Oakfield"}
    )
    res_miss = recalibrate_property(sv_miss_prop, "2026-11-17")
    assert res_miss["location_basis"] == "street_wide_zero_licences"
    assert res_miss["calibrated_flags"][0]["p_identity"] == 0.85


def test_needs_streetview_check_only_for_unsettled_unchecked_address_findings():
    from landlord_radar.calibration import needs_streetview_check

    base = {
        "street_alternative_status": "weaker_match",
        "calibrated_flags": [{"kind": "no_licence_mandatory", "status": "active"}],
        "sv_verification": None,
    }
    assert needs_streetview_check(base)
    assert needs_streetview_check({**base, "street_alternative_status": "neutral"})
    # Already checked (any outcome), address irrelevant, or advert-only finding: not pending.
    assert not needs_streetview_check({**base, "sv_verification": {"status": "ambiguous_terrace"}})
    assert not needs_streetview_check({**base, "street_alternative_status": "stronger_match"})
    assert not needs_streetview_check({**base, "calibrated_flags": [{"kind": "discriminatory_terms", "status": "active"}]})
    assert not needs_streetview_check({**base, "calibrated_flags": [{"kind": "no_licence_mandatory", "status": "paused"}]})


def _shadow_reason(score: int = 85) -> dict:
    return {"kind": "shadow_hmo_indicator", "qualifier": f"{score}/100 High Risk", "score": round(0.40 + score / 200.0, 2)}


def test_shadow_signature_is_not_counted_when_other_evidence_decides():
    prop = _base_prop(
        flag_kinds=["no_licence_mandatory", "shadow_hmo_indicator"],
        reasons_parsed=[
            {"kind": "no_licence_mandatory", "qualifier": "street-level", "score": 0.92},
            _shadow_reason(),
        ],
        evasion_score=85,
        shadow_model_prob=0.9,
        shadow_model_threshold=0.7,
    )
    res = recalibrate_property(prop, "2026-11-17")
    assert res["verdict_tier"] == "likely_illegal"
    assert res["shadow_hmo_role"] == "not_counted"
    assert "shadow_hmo_indicator" not in res["flag_kinds"]


def test_shadow_signature_never_corroborates_a_second_flag():
    # A strong room-count warning plus the shadow signature used to make two flags,
    # which published the property. The signature must not be the second flag.
    prop = _base_prop(
        flag_kinds=["room_count_inflation", "shadow_hmo_indicator"],
        reasons_parsed=[
            {"kind": "room_count_inflation", "qualifier": "geo", "score": 0.70},
            _shadow_reason(),
        ],
        max_p_joint=0.70,
        top_p_breach=0.70,
        street_alternative_status="neutral",
        street_alternative_note=None,
        evasion_score=85,
    )
    res = recalibrate_property(prop, "2026-11-17")
    assert res["verdict_tier"] == "needs_review"
    assert res["shadow_hmo_role"] == "indicative"


def test_shadow_model_lead_only_where_usual_checks_got_stuck():
    stuck = _base_prop(
        flag_kinds=["shadow_hmo_indicator"],
        reasons_parsed=[_shadow_reason()],
        max_p_joint=0.82,
        street_alternative_status="weaker_match",
        street_alternative_note=None,
        sv_verification={"status": "refuted_wrong_uprn", "has_exterior_photo": True},
        evasion_score=85,
        shadow_model_prob=0.80,
        shadow_model_threshold=0.70,
    )
    res = recalibrate_property(stuck, "2026-11-17")
    assert res["shadow_hmo_role"] == "lead"
    assert res["shadow_lead_reasons"] == ["address"]
    # A model score alone is a lead for a person, never a published finding.
    assert res["verdict_tier"] == "needs_review"
    assert res["p_calibrated"] == 0.80  # the model's own score, nothing multiplied in

    below = recalibrate_property({**stuck, "shadow_model_prob": 0.55}, "2026-11-17")
    assert below["shadow_hmo_role"] == "indicative"
    # The signature alone never scores: not even the review queue.
    assert below["verdict_tier"] == "downgraded"

    # House confirmed by Street View, current register, advert shows 6 bedrooms and no
    # licence finding: the usual checks concluded, so the model can't put it on the list.
    settled = recalibrate_property(
        {
            **stuck,
            "street_alternative_status": "exempt_sv_confirmed",
            "sv_verification": {"status": "confirmed_match", "has_exterior_photo": True},
        },
        "2026-11-17",
    )
    assert settled["shadow_hmo_role"] == "indicative"
    assert settled["shadow_lead_reasons"] == []
    assert settled["verdict_tier"] == "downgraded"


def test_sanitise_never_publishes_a_model_lead_on_its_own():
    lead = recalibrate_property(
        _base_prop(
            flag_kinds=["shadow_hmo_indicator"],
            reasons_parsed=[_shadow_reason()],
            street_alternative_status="weaker_match",
            street_alternative_note=None,
            sv_verification={"status": "refuted_wrong_uprn", "has_exterior_photo": True},
            evasion_score=85,
            shadow_model_prob=0.80,
            shadow_model_threshold=0.70,
        ),
        "2026-11-17",
    )
    pub = sanitise_public_payload({"properties": [lead], "registers": [], "landlords": [], "clusters": [], "stats": {}})
    assert pub["properties"] == []


def test_street_view_matched_door_facts_override_carried_findings():
    sv_licensed = {"status": "confirmed_match", "has_exterior_photo": True, "target_similarity": 0.85,
                   "sv_reverse_address": "14 Oakfield Road", "door_licensed": True, "match_source": "pin_target"}
    res = recalibrate_property(
        _base_prop(street_alternative_status="exempt_sv_confirmed", sv_verification=sv_licensed), "2026-11-17"
    )
    assert "no_licence_mandatory" not in res["flag_kinds"]
    assert any("holds a council licence" in rf["reason"] for rf in res["refuted_flags"])

    # A street-sweep match is a different house from the one whose EPC produced the
    # room-count finding, so that finding is dropped; the licence finding stays.
    sv_sweep = {**sv_licensed, "door_licensed": False, "match_source": "street_sweep"}
    res2 = recalibrate_property(
        _base_prop(
            street_alternative_status="exempt_sv_confirmed",
            sv_verification=sv_sweep,
            flag_kinds=["no_licence_mandatory", "room_count_inflation"],
            reasons_parsed=[
                {"kind": "no_licence_mandatory", "qualifier": "street-level", "score": 0.92},
                {"kind": "room_count_inflation", "qualifier": "geo", "score": 0.40},
            ],
        ),
        "2026-11-17",
    )
    assert "no_licence_mandatory" in res2["flag_kinds"]
    assert "room_count_inflation" not in res2["flag_kinds"]


def test_epc_based_refutation_keeps_licence_finding_unless_door_is_licensed():
    """Street View pointing at a door with a passing EPC rules out the EPC finding,
    not the licence finding; that falls only if the door it points at is licensed."""
    ev = "Target building door: '20 Long Down Avenue' (door 20) | REFUTED MEES BREACH: Exact SV door is EPC Band B."
    sv = {"status": "refuted_wrong_uprn", "has_exterior_photo": False, "sv_reverse_address": "20 Long Down Avenue",
          "inferred_door_number": 20, "door_licensed": False, "p_identity_after": 0.4, "evidence_summary": ev}
    flags = dict(
        street_alternative_status="neutral",
        flag_kinds=["no_licence_selective", "mees_breach"],
        reasons_parsed=[
            {"kind": "no_licence_selective", "qualifier": "street-level", "score": 0.90},
            {"kind": "mees_breach", "qualifier": "geo", "score": 0.60},
        ],
    )
    res = recalibrate_property(_base_prop(sv_verification=sv, **flags), "2026-11-17")
    assert "no_licence_selective" in res["flag_kinds"]
    assert "mees_breach" not in res["flag_kinds"]

    res_lic = recalibrate_property(_base_prop(sv_verification={**sv, "door_licensed": True}, **flags), "2026-11-17")
    assert "no_licence_selective" not in res_lic["flag_kinds"]
    assert any("holds a council licence" in rf["reason"] for rf in res_lic["refuted_flags"])

    # A photo that doesn't match the house is different evidence and still weakens it.
    sv_photo = {**sv, "evidence_summary": "FRONTAGE MISMATCH: OpenRent exterior photo does not match"}
    res_photo = recalibrate_property(_base_prop(sv_verification=sv_photo, **flags), "2026-11-17")
    lic = [f for f in res_photo.get("calibrated_flags", []) if f["kind"] == "no_licence_selective"]
    assert not lic or lic[0]["p_identity"] <= 0.4
    kept = next(f for f in res["calibrated_flags"] if f["kind"] == "no_licence_selective")
    assert kept["p_identity"] > 0.4


def test_authority_coverage_splits_partial_register_shortfall_from_active():
    from landlord_radar.calibration import _compute_authority_coverage

    cov = _compute_authority_coverage(
        registers=[
            {
                "council": "Birmingham",
                "snapshot_date": "2026-10-26",
                "n_licences": 1293,
                "n_hmo_licences": 1293,
                "expected_hmos": 11933,
                "completeness": {"mandatory": 0.5},
            }
        ],
        all_properties=[],
        audit_date="2026-11-30",
    )
    assert cov["active_effective_hmos"] == 5966
    assert cov["partial_gap_hmos"] == 5967
    assert cov["stale_effective_hmos"] == 0
    assert cov["hmo_licences_indexed"] == 1293


def test_resolve_council_register_url_covers_metastreet_tascomi_and_verified_portals():
    from landlord_radar.calibration import resolve_council_register_url

    assert resolve_council_register_url("Barking and Dagenham") == "https://lbbd.metastreet.co.uk/public-register"
    assert resolve_council_register_url("Southwark") == "https://southwark.metastreet.co.uk/public-register"
    assert resolve_council_register_url("Liverpool") == "https://lar.liverpool.gov.uk/registers/index.html?fa=licence_register"
    assert resolve_council_register_url("Bristol, City of") == "https://maps.bristol.gov.uk/pinpoint/"
    assert resolve_council_register_url("Nottingham") == (
        "https://www.nottinghamcity.gov.uk/information-for-residents/housing/"
        "private-rented-accommodation/information-for-landlords/licensing-for-landlords/"
        "mandatory-licensing-for-hmos"
    )
    assert resolve_council_register_url("Leicester") == "https://data.leicester.gov.uk/explore/assets/public-register-of-licenced-hmos/view/"
    assert resolve_council_register_url("Sheffield") == "https://www.sheffield.gov.uk/housing/houses-multiple-occupation/hmo"
    assert resolve_council_register_url("Camden") == "https://opendata.camden.gov.uk/Housing/HMO-Licensing-Register/x43g-c2rf/data_preview"
    assert resolve_council_register_url("Unresolved") is None


def test_discriminatory_terms_never_adjusts_probabilities_and_only_mentioned_on_high_priority_plus():
    # 1. Below High Priority: discriminatory_terms must not change p_calibrated/tier and must not be listed
    low_base = _base_prop(
        flag_kinds=["no_licence_mandatory"],
        reasons_parsed=[{"kind": "no_licence_mandatory", "qualifier": "street-level", "score": 0.25}],
        flag_probs={"no_licence_mandatory": {"p_identity": 0.40, "p_breach": 0.6333}},
        max_p_joint=0.25,
        top_p_identity=0.40,
        top_p_breach=0.6333,
        street_alternative_status="neutral",
        street_alternative_note=None,
    )
    low_with_dss = _base_prop(
        flag_kinds=["no_licence_mandatory", "discriminatory_terms"],
        reasons_parsed=[
            {"kind": "no_licence_mandatory", "qualifier": "street-level", "score": 0.25},
            {"kind": "discriminatory_terms", "qualifier": "strong", "score": 0.80},
        ],
        flag_probs={
            "no_licence_mandatory": {"p_identity": 0.40, "p_breach": 0.6333},
            "discriminatory_terms": {"p_identity": 1.0, "p_breach": 0.80},
        },
        max_p_joint=0.25,
        top_p_identity=0.40,
        top_p_breach=0.6333,
        street_alternative_status="neutral",
        street_alternative_note=None,
    )
    res_low_base = recalibrate_property(low_base, "2026-11-17")
    res_low_dss = recalibrate_property(low_with_dss, "2026-11-17")
    assert res_low_base["verdict_tier"] == "needs_review"
    assert res_low_dss["verdict_tier"] == "needs_review"
    assert res_low_dss["p_calibrated"] == res_low_base["p_calibrated"]
    assert res_low_dss["p_statutory"] == res_low_base["p_statutory"]
    assert "discriminatory_terms" not in res_low_dss["flag_kinds"]
    assert all(f["kind"] != "discriminatory_terms" for f in res_low_dss["calibrated_flags"])

    # 2. Already High Priority / Likely Illegal: scores stay identical AND Blanket Benefit Ban is mentioned
    high_base = _base_prop(
        flag_kinds=["no_licence_mandatory"],
        reasons_parsed=[{"kind": "no_licence_mandatory", "qualifier": "street-level", "score": 0.85}],
        flag_probs={"no_licence_mandatory": {"p_identity": 0.92, "p_breach": 0.9239}},
        max_p_joint=0.85,
        top_p_identity=0.92,
        top_p_breach=0.9239,
    )
    high_with_dss = _base_prop(
        flag_kinds=["no_licence_mandatory", "discriminatory_terms"],
        reasons_parsed=[
            {"kind": "no_licence_mandatory", "qualifier": "street-level", "score": 0.85},
            {"kind": "discriminatory_terms", "qualifier": "strong", "score": 0.80},
        ],
        flag_probs={
            "no_licence_mandatory": {"p_identity": 0.92, "p_breach": 0.9239},
            "discriminatory_terms": {"p_identity": 1.0, "p_breach": 0.80},
        },
        max_p_joint=0.85,
        top_p_identity=0.92,
        top_p_breach=0.9239,
    )
    res_high_base = recalibrate_property(high_base, "2026-11-17")
    res_high_dss = recalibrate_property(high_with_dss, "2026-11-17")
    assert res_high_base["verdict_tier"] in ("high_priority", "likely_illegal")
    assert res_high_dss["verdict_tier"] == res_high_base["verdict_tier"]
    assert res_high_dss["p_statutory"] == res_high_base["p_statutory"]
    assert res_high_dss["p_calibrated"] == res_high_base["p_calibrated"]
    assert res_high_dss["top_p_identity"] == res_high_base["top_p_identity"]
    assert res_high_dss["top_p_breach"] == res_high_base["top_p_breach"]
    assert "discriminatory_terms" in res_high_dss["flag_kinds"]
    dss_flag = next(f for f in res_high_dss["calibrated_flags"] if f["kind"] == "discriminatory_terms")
    assert dss_flag["advisory_only"] is True
    assert dss_flag["category"] == "advisory"
    assert dss_flag["p_joint"] == 0.0


def test_unname_doors_replaces_door_addresses():
    from landlord_radar.calibration import _unname_doors
    assert _unname_doors("Street View points at 137 Dacy Road, which holds a licence.") == \
        "Street View points at the suggested house, which holds a licence."
    assert _unname_doors("the matched EPC (44, Luckwell Road) is another door") == \
        "the matched EPC the suggested house is another door"


def test_held_back_street_view_match_keeps_its_photos():
    from landlord_radar.calibration import held_back_summary

    sv = {"status": "confirmed_match", "has_exterior_photo": True, "target_similarity": 0.9,
          "sv_reverse_address": "12 Elm Street", "contrast_address": "14 Elm Street",
          "openrent_img_rel": "sv_assets/openrent-9/openrent_exterior.jpg",
          "sv_target_img_rel": "sv_assets/openrent-9/target_sv.jpg",
          "sv_contrast_img_rel": "sv_assets/openrent-9/contrast_sv.jpg",
          "evidence_summary": "internal log"}
    h = held_back_summary(_base_prop(listing_id="openrent-9", sv_verification=sv), "low_confidence", {}, set())
    out = h["sv_verification"]
    assert out["sv_target_img_rel"] == "sv_assets/openrent-9/target_sv.jpg"
    assert out["sv_reverse_address"] == "12 Elm Street"
    assert "evidence_summary" not in out


def test_held_back_duplicate_names_the_advert_it_is_published_under():
    from landlord_radar.calibration import held_back_summary

    prop = _base_prop(listing_id="openrent-9", duplicate_of="openrent-7")
    assert held_back_summary(prop, "duplicate", {}, set())["duplicate_of"] == "openrent-7"
    assert held_back_summary(prop, "low_confidence", {}, set())["duplicate_of"] is None


def test_drop_unpublished_images_keeps_only_published_listings():
    from landlord_radar.sv_assets import drop_unpublished_images

    raw = {"properties": [
        {"listing_id": "a", "sv_verification": {"status": "x", "openrent_img_rel": "sv_assets/a/o.jpg"}},
        {"listing_id": "b", "sv_verification": {"status": "x", "openrent_img_rel": "sv_assets/b/o.jpg",
                                                "run_img_rels": {"1": "sv_assets/b/r1.jpg"},
                                                "door_run": {"houses": [{"door": 1, "img_rel": "sv_assets/b/r1.jpg"}]}}},
    ]}
    assert drop_unpublished_images(raw, {"a"}) == 3
    assert raw["properties"][0]["sv_verification"]["openrent_img_rel"] == "sv_assets/a/o.jpg"
    b = raw["properties"][1]["sv_verification"]
    assert b == {"status": "x", "run_img_rels": {}, "door_run": {"houses": [{"door": 1}]}}


def _flag_of(res, kind):
    return next(f for f in res["calibrated_flags"] if f["kind"] == kind)


def test_staleness_is_priced_from_the_councils_grant_rate_not_a_flat_discount(monkeypatch):
    """A provisional finding's identity isn't cut by a flat x0.85: the chance the licence
    is still missing when the advert appeared comes from the council's export date and
    grant rate (register_staleness), and falls the later the advert was first seen."""
    import landlord_radar.register_staleness as rs

    fit = {"councils": {"Leeds": {"effective_date": "2026-06-01", "hazard_per_month": 0.05}}}
    monkeypatch.setattr(rs, "load_fit", lambda path=None: fit)

    def flag(first_seen):
        prop = _base_prop(
            council="Leeds", register_snapshot_date="2026-07-01", register_age_days=100,
            advert_first_seen=first_seen,
            street_alternative_status="stronger_match",
            reasons_parsed=[{"kind": "no_licence_mandatory", "qualifier": "provisional", "score": 0.92}],
            flag_probs={"no_licence_mandatory": {"p_identity": 0.9, "p_breach": 0.92}},
            street_sweep={"p_street": 0.9, "n_buildings": 10, "n_compliant": 0, "scope": "licence"},
        )
        return _flag_of(recalibrate_property(prop, "2026-11-17"), "no_licence_mandatory")

    early, late = flag("2026-05-20"), flag("2026-12-01")
    assert abs(early["p_identity"] - 0.9) < 2e-3  # no flat provisional cut on identity
    assert early["freshness_factor"] == 1.0  # seen before the copy's effective date
    months = (dt.date(2026, 12, 1) - dt.date(2026, 6, 1)).days / 30.44
    assert abs(late["freshness_factor"] - math.exp(-0.05 * months)) < 2e-3
    assert late["p_joint"] < early["p_joint"] and "still unlicensed" in late["staleness_note"]


def test_a_let_starting_months_ahead_is_priced_to_its_start(monkeypatch):
    import landlord_radar.register_staleness as rs

    fit = {"councils": {"Leeds": {"effective_date": "2026-06-01", "hazard_per_month": 0.05}}}
    monkeypatch.setattr(rs, "load_fit", lambda path=None: fit)

    def flag(start):
        prop = _base_prop(
            council="Leeds", register_snapshot_date="2026-07-01", register_age_days=100,
            advert_first_seen="2026-11-20", advert_available_from=start,
            street_alternative_status="stronger_match",
            reasons_parsed=[{"kind": "no_licence_mandatory", "qualifier": "", "score": 0.92}],
            flag_probs={"no_licence_mandatory": {"p_identity": 0.9, "p_breach": 0.92}},
            street_sweep={"p_street": 0.9, "n_buildings": 10, "n_compliant": 0, "scope": "licence"},
        )
        return _flag_of(recalibrate_property(prop, "2026-11-21"), "no_licence_mandatory")

    now, july = flag("2026-11-20"), flag("2027-07-01")
    months = (dt.date(2027, 7, 1) - dt.date(2026, 6, 1)).days / 30.44
    assert abs(july["freshness_factor"] - math.exp(-0.05 * months)) < 2e-3
    assert july["p_joint"] < now["p_joint"]
    assert "starts on 1 July 2027" in july["staleness_note"]
    assert "starts on" not in now["staleness_note"]


def test_register_staleness_fit_finds_the_export_lag():
    """Issuing that collapses in the copy's last months means the export is behind its
    date: the effective date moves back to the last month that issued normally."""
    from landlord_radar.register_staleness import fit_council

    snap = dt.date(2026, 10, 15)
    issued = []
    for k in range(5, 60):  # 20 a month, stopping 5 months before the copy
        m = (snap.year * 12 + snap.month - 1) - k
        issued += [dt.date(m // 12, m % 12 + 1, 10)] * 20
    f = fit_council(issued, snap, n_licences=1000)
    assert f["export_lag_months"] == 5 and f["effective_date"] < "2026-06-01"
    assert abs(f["grants_per_month"] - 20) < 0.01
    assert abs(f["hazard_per_month"] - 20 / (1000 * 0.28 / 0.72)) < 1e-4


def test_epc_refutation_keeps_the_identity_from_before_street_view():
    """Street View ruling out the EPC record (not the licence finding) leaves the licence
    identity at the street's own, not at Street View's 'after' value."""
    prop = _base_prop(
        street_alternative_status=None,
        flag_probs={"no_licence_mandatory": {"p_identity": 0.88, "p_breach": 0.92}},
        street_sweep={"p_street": 0.88, "scope": "licence"},
        sv_verification={"status": "refuted_wrong_uprn", "p_identity_after": 0.15,
                         "evidence_summary": "REFUTED EPC IMPUTATION: door 14", "door_licensed": False},
    )
    f = _flag_of(recalibrate_property(prop, "2026-11-17"), "no_licence_mandatory")
    assert f["p_identity"] > 0.5


def test_each_finding_starts_from_its_own_identity():
    """A room-count finding doesn't inherit a licence finding's street-wide identity."""
    prop = _base_prop(
        street_alternative_status=None,
        flag_kinds=["no_licence_mandatory", "room_count_inflation"],
        top_p_identity=0.95,
        reasons_parsed=[{"kind": "no_licence_mandatory", "qualifier": "", "score": 0.9},
                        {"kind": "room_count_inflation", "qualifier": "", "score": 0.4}],
        flag_probs={"no_licence_mandatory": {"p_identity": 0.95, "p_breach": 0.92},
                    "room_count_inflation": {"p_identity": 0.4, "p_breach": 0.8}},
    )
    res = recalibrate_property(prop, "2026-11-17")
    kinds = {f["kind"]: f for f in res["calibrated_flags"]}
    if "room_count_inflation" in kinds:
        assert kinds["room_count_inflation"]["p_identity"] <= 0.4 + 1e-6


def test_mees_pause_reads_the_flags_own_evidence_case_insensitively():
    prop = _base_prop(
        flag_kinds=["mees_breach"], street_alternative_status=None,
        reasons_parsed=[{"kind": "mees_breach", "qualifier": "", "score": 0.8}],
        flag_probs={"mees_breach": {"p_identity": 0.9, "p_breach": 0.9,
                                    "evidence": ["PRS Exemptions Register not checked for this property"]}},
        evidence=[],
    )
    f = _flag_of(recalibrate_property(prop, "2026-11-17"), "mees_breach")
    assert f["status"] == "paused"


def test_epc_refutation_keeps_the_sweep_on_a_street_with_legal_options():
    """Street View ruling out the EPC record leaves the licence identity where the street
    sweep put it, not at the street's confidence before the sweep."""
    prop = _base_prop(
        street_alternative_status="weaker_match",
        street_alternative_note="6 address(es) on this street could clear it. Checked all 33 building(s).",
        flag_probs={"no_licence_mandatory": {"p_identity": 0.95, "p_breach": 0.92}},
        street_sweep={"p_street": 0.95, "n_buildings": 33, "n_plausible": 33, "n_compliant": 6,
                      "scope": "licence", "r": 4.26},
        sv_verification={"status": "refuted_wrong_uprn", "p_identity_after": 0.15,
                         "evidence_summary": "REFUTED EPC IMPUTATION: door 14", "door_licensed": False},
    )
    f = _flag_of(recalibrate_property(prop, "2026-11-17"), "no_licence_mandatory")
    assert f["p_identity"] < 0.7


def test_resident_landlord_with_up_to_two_others_is_not_an_hmo():
    """Sch 14 para 6: an owner's household plus no more than two others is not an HMO.
    Only words saying the landlord lives there count; tenants seeking a housemate don't."""
    from landlord_radar.text_rules import detect_hmo_statutory_exemption as ex

    assert ex(description="A single female professional to join our friendly family household.")[0] == "resident_landlord"
    assert ex(description="Double room, shared bathroom. Live-in landlord.")[0] == "resident_landlord"
    assert ex(description="We're looking for a lodger for this large double room.")[0] == "resident_landlord"
    # Housemates recruiting is an HMO, not an exemption.
    assert ex(description="Looking for new house mates to join our wonderful home!")[0] is None
    assert ex(description="We are looking for 2 people to live with us!")[0] is None
    # More than two others makes it an HMO even with the landlord in.
    assert ex(description="Live-in landlord, 3 rooms available for professionals.")[0] is None


def test_a_resident_landlord_is_outside_selective_licensing():
    prop = _base_prop(
        hmo_exemption_code="resident_landlord", hmo_exemption_reason="Live-in landlord.",
        flag_kinds=["no_licence_selective"],
        reasons_parsed=[{"kind": "no_licence_selective", "qualifier": "", "score": 0.8}],
        flag_probs={"no_licence_selective": {"p_identity": 0.9, "p_breach": 0.9}},
    )
    out = recalibrate_property(prop, "2026-11-17")
    sel = [f for f in out["calibrated_flags"] + (out.get("refuted_flags") or [])
           if f["kind"] == "no_licence_selective"]
    assert sel and all(f.get("p_joint", 0) == 0 for f in sel)
    assert any("s.79(2)(b)" in json.dumps(f) for f in sel)


def test_the_owners_own_family_size_is_not_lodgers():
    from landlord_radar.text_rules import detect_hmo_statutory_exemption as ex

    assert ex(description="Join our family household. We are a family of four people.")[0] == "resident_landlord"


def test_no_licence_holder_name_reaches_the_public_payload():
    from landlord_radar.calibration import _strip_holder_names

    sv = {"evidence_summary": "Exact SV Door Licence Lookup: Licensed on council register (Jane Q Holder) | ok",
          "nested": ["licensed on the council register (Jane Q Holder)",
                     "Exact SV door is EPC Band C and holds a council HMO licence (MR JANE Q HOLDER)."]}
    out = _strip_holder_names(sv)
    assert "jane q holder" not in json.dumps(out).lower()
    assert out["evidence_summary"].startswith("Exact SV Door Licence Lookup: Licensed on council register |")

    prop = recalibrate_property(_base_prop(sv_verification={"status": "none", "evidence_summary": sv["evidence_summary"]}),
                                "2026-11-17")
    pub = sanitise_public_payload({"properties": [prop], "registers": [], "landlords": [], "clusters": [], "stats": {}})
    assert pub["properties"], "fixture should publish"
    assert "Jane Q Holder" not in json.dumps(pub)


def test_a_complete_register_still_allows_for_address_matching_misses(tmp_path, monkeypatch):
    """A copy holding every licence is not certainty: a licensed home's address can fail
    to find its licence (measured by the licensed-address placebo), so the finding keeps
    that much doubt. Rates come from the latest audit, shrunk towards the pooled rate."""
    import landlord_radar.calibration as cal

    audit = {"licensed_address_placebo": {
        "n": 1000, "false_strong_rate": 0.002, "hard_false_strong_rate": 0.02, "share_licences_uprn_linked": 0.9,
        "by_council": [{"council": "Liverpool", "n": 400, "false_strong": 0, "n_licences": 500, "n_uprn_linked": 450}]}}
    (tmp_path / "audit-2026-12-05.json").write_text(json.dumps(audit))
    rates = cal.load_address_miss_rates(tmp_path)
    assert abs(rates["pooled"] - (0.9 * 0.002 + 0.1 * 0.02)) < 1e-6
    own = (0 + 200 * 0.002) / 600
    assert abs(rates["by_council"]["Liverpool"] - (0.9 * own + 0.1 * 0.02)) < 1e-6

    monkeypatch.setattr(cal, "_MISS_RATES_CACHE", rates)
    regs = {"Liverpool": {"snapshot_date": "2026-11-17", "completeness": {"mandatory": 1.0, "other": 1.0},
                          "schemes": ["mandatory"], "scheme_counts": {"mandatory": 10}}}
    f = _flag_of(recalibrate_property(_base_prop(), "2026-11-17", registers=regs), "no_licence_mandatory")
    assert f["p_breach"] < 0.92 and "address-matching misses" in (f["identity_note"] or "")


def test_street_view_weighs_only_the_measured_chance_the_home_was_among_those_viewed(monkeypatch):
    """Street View views a handful of houses. That the street is right (0.95) is not the
    chance the home is one of them: that is measured from adverts whose photos show their
    door, and the end of its interval that favours the landlord is used."""
    import landlord_radar.calibration as cal

    monkeypatch.setattr(cal, "fitted_view_set", lambda: (0.6, 0.8, 0.9))
    sv = {"candidate_cluster": {"candidates": [
        {"door": d, "posterior": 0.2, "licensed": False, "epc_band": "D"} for d in (1, 3, 5, 7, 9)]}}
    p, _ = cal._view_set_posterior(sv, p_old=0.32, p_known=0.95, requirement="unlicensed")
    assert abs(p - (0.95 * 0.6 * 1.0 + (1 - 0.6) * 0.32)) < 1e-3  # exact Law of Total Probability: lower end
    lic = {"candidate_cluster": {"candidates": [
        {"door": d, "posterior": 0.2, "licensed": True, "epc_band": "D"} for d in (1, 3, 5, 7, 9)]}}
    p2, _ = cal._view_set_posterior(lic, p_old=0.32, p_known=0.95, requirement="unlicensed")
    assert abs(p2 - (1 - 0.9) * 0.32) < 1e-3  # upper end: viewed houses all licensed


def _lic_flag(p=0.6):
    return {"kind": "no_licence_mandatory", "label": "Unlicensed Large HMO (5+ Sharers)", "category": "statutory",
            "scope": "licence", "status": "active", "p_joint": p}


def test_likely_illegal_detail_names_the_street_route():
    from landlord_radar.calibration import tier_detail

    note = "Checked all 158 building(s) on Capworth St. 0 buildings could clear any of the flagged criteria."
    t = tier_detail("likely_illegal", p_statutory=0.5048, active_flags=[_lic_flag(0.5048)], sv_status="refuted_wrong_uprn",
                    street_alt="stronger_match", street_note=note,
                    register_snapshot_date="2026-08-05", seen_date="2026-12-06")
    assert t.startswith("We estimate a 50% likelihood")
    assert "5 August 2026 (123 days before this check)" in t
    assert "checked all 158 buildings on Capworth St, and none holds a matching licence" in t
    assert "Street View" not in t and "75%" not in t


def test_likely_illegal_detail_names_the_street_view_route():
    from landlord_radar.calibration import tier_detail

    door = {"kind": "mees_breach", "label": "EPC band F/G", "category": "statutory", "scope": "door",
            "status": "active", "p_joint": 0.8}
    t = tier_detail("likely_illegal", p_statutory=0.8, active_flags=[door], sv_status="confirmed_match",
                    street_alt="exempt_sv_confirmed", street_note=None)
    assert "Google Street View matched the advert photo to this building." in t
    assert "from official records matched to this specific property" in t and "No building on" not in t


def test_high_priority_detail_says_why_it_is_not_likely_illegal():
    from landlord_radar.calibration import tier_detail

    low = tier_detail("high_priority", p_statutory=0.35, active_flags=[_lic_flag(0.35)], sv_status=None,
                      street_alt="stronger_match", street_note="Checked all 12 building(s) on Elm Rd. 0 ...")
    assert "above the 28% national baseline" in low and "below the 50% threshold required for Likely Illegal" in low
    open_street = tier_detail("high_priority", p_statutory=0.6, active_flags=[_lic_flag(0.6)], sv_status=None,
                              street_alt="weaker_match", street_note=None)
    assert "Some houses on the street hold licences, and Street View has not yet confirmed the exact house." in open_street


def test_tier_detail_falls_back_without_a_statutory_finding():
    from landlord_radar.calibration import TIER_META, tier_detail

    assert tier_detail("high_priority", p_statutory=0.0, active_flags=[], sv_status=None, street_alt=None,
                       street_note=None) == TIER_META["high_priority"]["detail"]


def test_a_cleared_home_is_not_listed_as_flagged():
    def prop(lid, sv_status, refuted):
        return {"listing_id": lid, "address": "Oakfield Road, L6", "council": "Liverpool", "postcode_outward": "L6",
                "agent_name": "Unattributed Agent", "calibrated_flags": [], "sv_verification": {"status": sv_status},
                "refuted_flags": refuted, "verdict_tier": "downgraded"}
    licensed = prop("openrent-1", "confirmed_match", [{"kind": "no_licence_mandatory",
                                                       "reason": "Street View matched the advert to the suggested house, which holds a council licence."}])
    nothing_left = prop("openrent-2", None, [])
    wrong_house = prop("openrent-3", "refuted_wrong_uprn", [{"kind": "no_licence_mandatory", "reason": "not this house"}])
    pub = sanitise_public_payload({"properties": [licensed, nothing_left, wrong_house], "registers": [],
                                   "landlords": [], "clusters": [], "stats": {}})
    assert not pub["properties"]
    assert [(h["listing_id"], h["reason"]) for h in pub["held_back"]] == [("openrent-3", "refuted")]
