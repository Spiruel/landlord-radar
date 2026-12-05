"""The About page's audit cards (audits.public_summary) and the new confounder checks."""

from __future__ import annotations

import json

import pandas as pd

from landlord_radar import audits as A


def _df():
    rows = []
    for c, comp_hits in (("Alpha", 0), ("Beta", 6)):
        for i in range(30):
            rows.append({"listing_id": f"{c}-{i}", "council": c, "bedrooms": 6, "max_tenants": None,
                         "licence_strong": i < comp_hits})
    return pd.DataFrame(rows)


def test_completeness_confounder_counts_strong_and_published():
    regs = [{"council": "Alpha", "completeness": {"mandatory": 0.98}},
            {"council": "Beta", "completeness": {"mandatory": 0.5}}]
    out = A.completeness_confounder(_df(), regs, {"Beta-0"})
    beta = next(r for r in out["councils"] if r["council"] == "Beta")
    assert beta["strong"] == 6 and beta["published"] == 1
    assert out["ok"]  # too few councils to judge a link


def test_public_summary_is_plain_and_carries_no_listing_ids():
    report = {
        "generated": "2026-12-05T00:00:00", "n_adverts": 100, "failures": [],
        "negative_controls": {"mandatory_on_1_2_bed": {"n": 50, "hits": 0, "rate": 0.0, "examples": [], "ok": True}},
        "register_signal_placebo": {"ok": True, "groups": {
            "large_lets": {"n": 40, "observed": 0.7, "placebo_mean": 0.35, "placebo_95": [0.3, 0.4], "lift": 2.0, "p_upper": 0.005},
            "small_lets_1_2_bed": {"n": 40, "observed": 0.5, "placebo_mean": 0.33, "placebo_95": [0.3, 0.4], "lift": 1.5, "p_upper": 0.005}}},
        "completeness_confounder": {"ok": True, "spearman": -0.2, "councils": [
            {"council": "Beta", "n": 30, "completeness": 0.5, "strong": 6, "strong_rate": 0.2, "published": 0}]},
    }
    s = A.public_summary(report)
    ids = {c["id"] for c in s["cards"]}
    assert {"negative_controls", "register_signal", "completeness"} <= ids
    for c in s["cards"]:
        assert c["question"] and c["how"] and c["result"] and c["rule"]
        assert c["status"] in ("pass", "watch", "fail")
    assert "Beta-0" not in json.dumps(s)
    sig = next(c for c in s["cards"] if c["id"] == "register_signal")
    assert sig["gate"] and sig["status"] == "pass" and "2.0× chance" in sig["result"]


def test_reliability_bins_identity_and_counts_breach_values():
    from landlord_radar.audits import public_summary, reliability

    def prop(lid, before, matched, pb):
        return {"listing_id": lid,
                "sv_verification": {"status": "confirmed_match" if matched else "refuted_wrong_uprn",
                                    "has_exterior_photo": True, "p_identity_before": before},
                "calibrated_flags": [{"kind": "mees_breach", "scope": "door", "status": "active",
                                      "p_identity": 0.5, "p_breach": pb, "p_joint": 0.5 * pb}]}

    props = [prop(f"a{i}", 0.4, i < 1, 0.92) for i in range(10)] + [prop(f"b{i}", 0.9, i < 8, 0.66) for i in range(10)]
    # No outside photo: not a label.
    props.append({"listing_id": "c", "sv_verification": {"status": "refuted_wrong_uprn", "p_identity_before": 0.9}})
    rel = reliability({"properties": props[:5], "held_back": props[5:]},
                      outcomes=[{"listing_id": "a0", "outcome": "breach"}, {"listing_id": "b0", "outcome": "no_breach"}])
    idr = rel["identity"]
    assert idr["n"] == 20 and idr["n_matched"] == 9
    assert [(b["n"], b["observed"]) for b in idr["bins"]] == [(10, 0.1), (10, 0.8)]
    assert idr["rise_low_to_high_band"] == 0.7
    br = rel["breach"]
    assert br["n_distinct_values"] == 2 and br["n_findings"] == 20 and br["n_outcomes"] == 2
    card = next(c for c in public_summary({"reliability": rel})["cards"] if c["id"] == "reliability")
    assert "rises with how sure" in card["result"] and len(card["bars"]) == 2


def test_reliability_ignores_thin_bands_and_reports_a_flat_trend():
    from landlord_radar.audits import public_summary, reliability

    def prop(lid, before, matched):
        return {"listing_id": lid, "sv_verification": {
            "status": "confirmed_match" if matched else "refuted_wrong_uprn",
            "has_exterior_photo": True, "p_identity_before": before}}

    props = [prop("t0", 0.1, True), prop("t1", 0.1, True)]  # a band of two: not read
    props += [prop(f"a{i}", 0.4, i < 1) for i in range(10)] + [prop(f"b{i}", 0.95, i < 1) for i in range(10)]
    rel = reliability({"properties": props})
    assert rel["identity"]["rise_low_to_high_band"] == 0.0
    card = next(c for c in public_summary({"reliability": rel})["cards"] if c["id"] == "reliability")
    assert "barely rises" in card["result"] and card["status"] == "watch"
