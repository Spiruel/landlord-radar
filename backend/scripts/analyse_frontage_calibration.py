#!/usr/bin/env python3
"""Report on the blind frontage-matching trials and calibrate the decision rules.

    uv run python scripts/analyse_frontage_calibration.py

Reads data/vision_calibration/trials.jsonl (from calibrate_frontage_vision.py) and
writes report.md and summary.json alongside it.

Three situations are replayed with known answers:
1. Right house suggested: the label view is the suggested house; the comparison house
   is chosen the way the pipeline chooses it (least like the suggested house).
2. Wrong house suggested: the nearest neighbour is the suggested house; the true house
   is not among the comparisons (the pipeline never knows where it is).
3. Street sweep: the query is compared with the target and all neighbours, and a
   winner must clear the margin over every other image.
"""

from __future__ import annotations

import json
import math
import pathlib

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parent.parent
DIR = ROOT / "data" / "vision_calibration"
COMPONENTS = ["deep_embedding_similarity", "lab_pyramid_similarity", "fenestration_hog_similarity", "orb_ransac_similarity"]


def wilson_upper(k: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 1.0
    p = k / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    adj = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (centre + adj) / den)


def confirm(sim: float, margin: float | None, inliers: int, thr: float = 0.78, mthr: float = 0.20) -> bool:
    """Current production rule (streetview.is_confirmed_frontage_match), thresholds overridable."""
    return (sim >= thr and (margin is None or margin >= mthr)) or (
        sim >= thr - 0.06 and inliers >= 20 and (margin is None or margin >= mthr - 0.05)
    )


def mismatch(sim: float, margin: float | None) -> bool:
    """Current production refutation rule (classify_frontage_comparison)."""
    return sim < 0.55 or (margin is not None and margin < -0.02)


def load() -> list[dict]:
    path = DIR / "trials.jsonl"
    trials = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return [t for t in trials if t.get("status") == "ok"]


def score_fn(weights: np.ndarray | None, bias: float = 0.0):
    if weights is None:
        return lambda b: b["total_similarity"]

    def f(b):
        x = np.array([b.get(c) if b.get(c) is not None else 0.0 for c in COMPONENTS])
        return float(1 / (1 + math.exp(-(x @ weights + bias))))
    return f


def replay(trials: list[dict], score, thr: float, mthr: float) -> dict:
    n = len(trials)
    top1 = right_confirm = right_refute = wrong_confirm = wrong_refute = sweep_right = sweep_wrong = 0
    for t in trials:
        pos = score(t["positive"])
        negs = t["negatives"]
        neg_scores = [score(x) for x in negs]
        top1 += pos > max(neg_scores)
        # 1. Right house suggested; pipeline's comparison = neighbour least like the suggested house.
        comp = min(range(len(negs)), key=lambda i: negs[i]["sim_to_label"])
        m = pos - neg_scores[comp]
        right_confirm += confirm(pos, m, t["positive"]["orb_inliers"], thr, mthr)
        right_refute += mismatch(pos, m)
        # 2. Wrong house suggested: nearest door plays the suggested house.
        w = min(range(len(negs)), key=lambda i: (negs[i]["door_gap"], negs[i]["dist_m"]))
        others = [i for i in range(len(negs)) if i != w]
        if others:
            comp_w = min(others, key=lambda i: negs[i]["sim_to_label"])
            mw = neg_scores[w] - neg_scores[comp_w]
        else:
            mw = None
        wrong_confirm += confirm(neg_scores[w], mw, negs[w]["orb_inliers"], thr, mthr)
        wrong_refute += mismatch(neg_scores[w], mw)
        # 3. Street sweep over target + neighbours.
        allv = [(pos, t["positive"]["orb_inliers"], True)] + [(s, x["orb_inliers"], False) for s, x in zip(neg_scores, negs)]
        allv.sort(key=lambda v: -v[0])
        best, second = allv[0], allv[1]
        if confirm(best[0], best[0] - second[0], best[1], thr, mthr):
            sweep_right += best[2]
            sweep_wrong += not best[2]
    pct = lambda k: round(100 * k / n, 1) if n else 0.0
    return {
        "n": n, "top1_recovery_pct": pct(top1),
        "right_house_confirmed_pct": pct(right_confirm), "right_house_wrongly_ruled_out_pct": pct(right_refute),
        "wrong_house_confirmed_pct": pct(wrong_confirm), "wrong_house_confirmed_upper95_pct": round(100 * wilson_upper(wrong_confirm, n), 1),
        "wrong_house_ruled_out_pct": pct(wrong_refute),
        "sweep_right_pct": pct(sweep_right), "sweep_wrong_pct": pct(sweep_wrong),
        "sweep_wrong_upper95_pct": round(100 * wilson_upper(sweep_wrong, n), 1),
    }


def pairs(trials: list[dict]):
    X, y, g = [], [], []
    for gi, t in enumerate(trials):
        for b, lab in [(t["positive"], 1)] + [(x, 0) for x in t["negatives"]]:
            X.append([b.get(c) if b.get(c) is not None else 0.0 for c in COMPONENTS])
            y.append(lab)
            g.append(gi)
    return np.array(X), np.array(y), np.array(g)


def main() -> int:
    trials = load()
    if len(trials) < 10:
        print(f"Only {len(trials)} completed trials; run more first.")
        return 1
    X, y, g = pairs(trials)
    totals = []
    for t in trials:
        totals += [t["positive"]["total_similarity"]] + [x["total_similarity"] for x in t["negatives"]]
    auc_current = roc_auc_score(y, totals)
    comp_auc = {c: round(roc_auc_score(y, X[:, i]), 3) for i, c in enumerate(COMPONENTS)}

    # Leave-one-street-out logistic reweighting of the components.
    oof = np.zeros(len(y))
    for gi in np.unique(g):
        tr, te = g != gi, g == gi
        lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(X[tr], y[tr])
        oof[te] = lr.predict_proba(X[te])[:, 1]
    auc_lr = roc_auc_score(y, oof)
    top1_lr = 0
    idx = 0
    for t in trials:
        k = 1 + len(t["negatives"])
        top1_lr += oof[idx] > oof[idx + 1: idx + k].max()
        idx += k
    lr_full = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(X, y)

    current = replay(trials, score_fn(None), 0.78, 0.20)

    # Threshold grid on the current total: most right-house confirmations with no
    # wrong-house or wrong sweep confirmation in the sample.
    grid = []
    for thr in np.arange(0.50, 0.96, 0.02):
        for mthr in np.arange(0.0, 0.31, 0.02):
            r = replay(trials, score_fn(None), float(thr), float(mthr))
            grid.append({"thr": round(float(thr), 2), "margin": round(float(mthr), 2), **r})
    safe = [r for r in grid if r["wrong_house_confirmed_pct"] == 0 and r["sweep_wrong_pct"] == 0]
    best = max(safe, key=lambda r: (r["right_house_confirmed_pct"] + r["sweep_right_pct"], r["thr"])) if safe else None

    # Refutation rule calibration: how low must the score be before "ruled out" is safe?
    pos_scores = np.array([t["positive"]["total_similarity"] for t in trials])
    refute_floor = {f"{q}th_pct_of_true_matches": round(float(np.percentile(pos_scores, q)), 3) for q in (1, 5, 10, 25, 50)}

    summary = {
        "n_trials": len(trials), "n_pairs": int(len(y)),
        "auc_current_total": round(auc_current, 3), "auc_by_component": comp_auc,
        "auc_reweighted_loso": round(auc_lr, 3), "top1_reweighted_loso_pct": round(100 * top1_lr / len(trials), 1),
        "reweighted_coefficients": dict(zip(COMPONENTS, [round(float(w), 3) for w in lr_full.coef_[0]])),
        "reweighted_intercept": round(float(lr_full.intercept_[0]), 3),
        "current_rules": current, "best_safe_thresholds": best, "true_match_score_percentiles": refute_floor,
        "median_positive": round(float(np.median(pos_scores)), 3),
        "median_hardest_negative": round(float(np.median([max(x["total_similarity"] for x in t["negatives"]) for t in trials])), 3),
    }
    (DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    (DIR / "grid.json").write_text(json.dumps(grid))

    c = current
    lines = [
        "# Blind Street View frontage test",
        "",
        f"{len(trials)} random houses, each with {np.mean([len(t['negatives']) for t in trials]):.1f} same-side neighbours on average.",
        "The query image (standing in for the advert photo) is the target house from a different panorama with random heading, pitch and zoom offsets.",
        "",
        "## How often the matcher finds the right house",
        f"- Ranks the true house above every neighbour: **{c['top1_recovery_pct']}%**",
        f"- Median score, true house: {summary['median_positive']}; best-scoring neighbour: {summary['median_hardest_negative']}",
        f"- Separation of true house vs neighbours (AUC): {summary['auc_current_total']} overall; by component {comp_auc}",
        f"- Reweighted components (leave-one-street-out): AUC {summary['auc_reweighted_loso']}, ranks true house first {summary['top1_reweighted_loso_pct']}%",
        "",
        "## Current decision rules (confirm ≥0.78 with +0.20 margin; rule out <0.55 or margin < −0.02)",
        f"- Right house suggested: confirmed {c['right_house_confirmed_pct']}%, **wrongly ruled out {c['right_house_wrongly_ruled_out_pct']}%**",
        f"- Wrong (neighbouring) house suggested: confirmed {c['wrong_house_confirmed_pct']}% (95% upper bound {c['wrong_house_confirmed_upper95_pct']}%), ruled out {c['wrong_house_ruled_out_pct']}%",
        f"- Street sweep: picks the right house {c['sweep_right_pct']}%, a wrong house {c['sweep_wrong_pct']}% (95% upper bound {c['sweep_wrong_upper95_pct']}%)",
        "",
        "## Score of the true house (to set a safe rule-out floor)",
        f"- {refute_floor}",
    ]
    if best:
        lines += ["", "## Best thresholds with no wrong confirmation in this sample",
                  f"- confirm at ≥{best['thr']} with margin ≥{best['margin']}: right house confirmed {best['right_house_confirmed_pct']}%, "
                  f"sweep right {best['sweep_right_pct']}%, wrong-house upper bound {best['wrong_house_confirmed_upper95_pct']}%"]
    (DIR / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
