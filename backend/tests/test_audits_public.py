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
