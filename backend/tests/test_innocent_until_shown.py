"""Safeguards against publishing an innocent landlord (from the Nov 2026 logic audit)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_calibration import _base_prop  # noqa: E402
from test_pipeline import _listing  # noqa: E402

from landlord_radar.calibration import recalibrate_payload, recalibrate_property  # noqa: E402
from landlord_radar.licensing import infer_households  # noqa: E402
from landlord_radar.schema import Tenure  # noqa: E402

REGS = {
    "Liverpool": {"council": "Liverpool", "snapshot_date": "2026-11-17", "age_days": 0, "schemes": ["mandatory"]},
}


def _flag(res, kind):
    return next(f for f in res["calibrated_flags"] if f["kind"] == kind)


def test_selective_finding_needs_a_register_that_lists_selective_licences():
    prop = _base_prop(flag_kinds=["no_licence_selective"],
                      reasons_parsed=[{"kind": "no_licence_selective", "qualifier": "street-level", "score": 0.9}])
    res = recalibrate_property(prop, "2026-11-17", REGS)
    assert _flag(res, "no_licence_selective")["status"] == "paused"
    assert res["verdict_tier"] not in ("likely_illegal", "high_priority")


def test_listing_outside_the_registers_council_isnt_checked_against_it():
    prop = _base_prop(council="Broxtowe")
    res = recalibrate_property(prop, "2026-11-17", {"Nottingham": {**REGS["Liverpool"], "council": "Nottingham"}})
    assert _flag(res, "no_licence_mandatory")["status"] == "paused"


def test_each_flag_keeps_its_own_breach_probability():
    prop = _base_prop(
        flag_kinds=["no_licence_mandatory", "no_licence_selective"],
        reasons_parsed=[{"kind": "no_licence_mandatory", "qualifier": "street-level", "score": 0.92},
                        {"kind": "no_licence_selective", "qualifier": "street-level", "score": 0.91}],
        flag_probs={"no_licence_selective": {"p_identity": 0.9, "p_breach": 0.60}},
    )
    res = recalibrate_property(prop, "2026-11-17")
    assert _flag(res, "no_licence_selective")["p_breach"] == 0.60


def test_soft_wording_isnt_lifted_to_a_finding():
    prop = _base_prop(flag_kinds=["discriminatory_terms"],
                      reasons_parsed=[{"kind": "discriminatory_terms", "qualifier": "arguable", "score": 0.20}])
    res = recalibrate_property(prop, "2026-11-17")
    assert res["advisory_flags"][0]["p_breach"] <= 0.20
    assert res["p_calibrated"] == 0.0
    assert res["verdict_tier"] == "downgraded"
    assert "discriminatory_terms" not in res["flag_kinds"]


def test_landlords_other_homes_never_raise_a_finding():
    a = _base_prop(listing_id="a", address="Street A, L15", street_key="street a", agent_name="M", cluster_id="m")
    b = _base_prop(listing_id="b", address="Street B, L15", street_key="street b", agent_name="M", cluster_id="m",
                   top_p_identity=0.8, top_p_breach=0.6, max_p_joint=0.48,
                   reasons_parsed=[{"kind": "no_licence_mandatory", "qualifier": "street-level", "score": 0.48}])
    out = recalibrate_payload({"generated_at": "2026-11-17T00:00:00", "properties": [a, b], "registers": []})
    rb = next(p for p in out["properties"] if p["listing_id"] == "b")
    assert rb["p_calibrated"] <= rb["landlord_prior"]["p_calibrated_before"]


def test_household_inference_ignores_negations_and_bills():
    hh, conf = infer_households(_listing(bedrooms=5, tenure=Tenure.WHOLE_PROPERTY,
                                         description="Spacious 5-bedroom house, all bills included! No students."))
    assert hh is None and conf < 0.5
    hh, conf = infer_households(_listing(bedrooms=5, tenure=Tenure.WHOLE_PROPERTY,
                                         description="Professional sharers welcome, rent per room."))
    assert conf < 0.85  # two kinds of evidence aren't enough for a whole-house let
    hh, conf = infer_households(_listing(bedrooms=5, description="Student house share, pppw"))
    assert conf >= 0.85


def test_mees_waits_for_the_exemptions_check_and_doubts_a_band_mismatch():
    base = dict(flag_kinds=["mees_breach"], street_alternative_status="neutral",
                reasons_parsed=[{"kind": "mees_breach", "qualifier": "", "score": 0.65}],
                flag_probs={"mees_breach": {"p_identity": 1.0, "p_breach": 0.65}})
    unchecked = recalibrate_property(_base_prop(**base, evidence=[
        "Advertised EPC band F.", "Exemptions register NOT checked - a valid registered exemption would defeat this flag."]),
        "2026-11-17")
    assert _flag(unchecked, "mees_breach")["status"] == "paused"
    mismatch = recalibrate_property(_base_prop(**base, evidence=[
        "CAVEAT: advert's own stated EPC band (D) does NOT match the matched record's band (G)"]), "2026-11-17")
    assert _flag(mismatch, "mees_breach")["p_identity"] <= 0.5


def test_advert_wording_alone_never_reaches_likely_illegal():
    prop = _base_prop(flag_kinds=["discriminatory_terms"],
                      reasons_parsed=[{"kind": "discriminatory_terms", "qualifier": "", "score": 0.80}],
                      flag_probs={"discriminatory_terms": {"p_identity": 1.0, "p_breach": 0.80}})
    res = recalibrate_property(prop, "2026-11-17")
    assert res["verdict_tier"] not in ("likely_illegal", "high_priority")
    assert res["p_calibrated"] == 0.0
    assert "discriminatory_terms" not in res["flag_kinds"]


def test_incomplete_register_scales_down_a_missing_mandatory_licence():
    regs = {"Birmingham": {"council": "Birmingham", "snapshot_date": "2026-11-17", "age_days": 0,
                           "schemes": ["unknown"], "scheme_counts": {"unknown": 1293}}}
    prop = _base_prop(council="Birmingham", flag_probs={"no_licence_mandatory": {"p_identity": 0.99, "p_breach": 0.92}})
    res = recalibrate_property(prop, "2026-11-17", regs)
    f = _flag(res, "no_licence_mandatory")
    # Bayes, not a straight multiply: a licensed home is missing from a copy holding c
    # of the licences with probability 1 - c; an unlicensed one always is.
    from landlord_radar.constants import p_unlicensed_given_not_found
    c = round(1293 / 2437, 4)
    assert abs(f["p_breach"] - round(0.92 * p_unlicensed_given_not_found(c), 4)) < 1e-3
    assert f["p_breach"] < 0.92 * c  # stricter than the old straight scaling at this completeness
    assert res["verdict_tier"] != "likely_illegal"


def test_completeness_is_counted_once():
    """The street lookup's identity no longer carries a flat 0.97 for register omissions;
    calibration applies the measured completeness once."""
    from landlord_radar.constants import p_unlicensed_given_not_found
    from landlord_radar.linkage import LicenceIndex, absence_posterior
    from landlord_radar.normalise import normalise_address
    from landlord_radar.street_identity import P_STREET_KNOWN

    idx = LicenceIndex()
    idx.add("X", normalise_address("4 Other Road, Liverpool L7 1AA"))
    numbered = absence_posterior(normalise_address("12 Empress Road, Liverpool L7 2BB"), idx, street_known=True)
    assert numbered.licences_on_street == 0 and numbered.p_unlicensed == 1.0
    street = absence_posterior(normalise_address("Empress Road, Liverpool L7"), idx, street_known=True)
    assert street.p_unlicensed == P_STREET_KNOWN
    assert p_unlicensed_given_not_found(1.0) == 1.0
    assert 0.92 < p_unlicensed_given_not_found(0.97) < 0.94


def test_building_named_advert_sees_the_blocks_licences():
    """'Key House, SE11' (advert) against '16, Key House Bowling Green Street' (register)."""
    from landlord_radar.linkage import LicenceIndex, absence_posterior
    from landlord_radar.normalise import normalise_address

    idx = LicenceIndex()
    idx.add("K16", normalise_address("16, Key House Bowling Green Street, London, SE11 5TT"))
    advert = normalise_address("Key House, SE11")
    assert idx.on_street(advert) == ["K16"]
    ev = absence_posterior(advert, idx)
    assert ev.licences_on_street == 1 and ev.is_street_level_only  # not "no licence on the street"
    # A licence in another district never counts.
    assert idx.on_street(normalise_address("Key House, SE1")) == []


def test_no_licence_under_a_name_that_isnt_a_street_proves_nothing():
    """'Clifton, BS8' names a district: zero licences keyed 'clifton' is not evidence."""
    from landlord_radar.linkage import LicenceIndex, absence_posterior
    from landlord_radar.normalise import normalise_address

    idx = LicenceIndex()
    idx.add("X", normalise_address("4 Whiteladies Road, Bristol BS8 2PH"))
    advert = normalise_address("Clifton, BS8")
    unknown = absence_posterior(advert, idx, street_known=False)
    assert unknown.is_street_level_only and unknown.p_unlicensed < 0.5
    known = absence_posterior(advert, idx, street_known=True)
    assert known.licences_on_street == 0 and not known.is_street_level_only  # the old strong claim


def test_street_advert_sees_licences_filed_under_a_building_or_a_postcode():
    from landlord_radar.linkage import LicenceIndex
    from landlord_radar.normalise import normalise_address

    idx = LicenceIndex()
    idx.add("V", normalise_address("3, Vaughan House Nelson Square, London, SE1 0QA"))
    idx.add("C", normalise_address("12 Ixworth Place, London SW3 3QH"))
    assert idx.on_street(normalise_address("Nelson Square, SE1")) == ["V"]
    crompton = normalise_address("Crompton Court, SW3")
    assert idx.on_street(crompton) == []
    assert idx.on_street(crompton, {("SW3", "3QH")}) == ["C"]  # EPC homes in Crompton Court share SW3 3QH


def test_unmeasured_register_is_not_assumed_complete():
    from landlord_radar.calibration import default_completeness

    regs = {
        "Liverpool": {"council": "Liverpool", "snapshot_date": "2026-11-17", "schemes": ["mandatory"],
                      "scheme_counts": {"mandatory": 2393}},
        "Birmingham": {"council": "Birmingham", "snapshot_date": "2026-11-17", "schemes": ["unknown"],
                       "scheme_counts": {"unknown": 1218}},
        "Bristol, City of": {"council": "Bristol, City of", "snapshot_date": "2026-11-17", "schemes": ["mandatory"],
                             "scheme_counts": {"mandatory": 900}},
    }
    assert default_completeness(regs) == round((1.0 + 1218 / 2437) / 2, 4)
    prop = _base_prop(council="Bristol, City of", postcode_outward="BS5")
    full = recalibrate_property(prop, "2026-11-17", {"Bristol, City of": regs["Bristol, City of"]})
    scaled = recalibrate_property(_base_prop(council="Bristol, City of", postcode_outward="BS5"), "2026-11-17", regs)
    f0 = next(f for f in full["calibrated_flags"] if f["kind"] == "no_licence_mandatory")
    f1 = next(f for f in scaled["calibrated_flags"] if f["kind"] == "no_licence_mandatory")
    assert f1["p_breach"] < f0["p_breach"] and "median where we can measure it" in f1["identity_note"]
