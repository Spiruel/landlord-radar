#!/usr/bin/env python3
"""Fit the trained frontage matcher's decision rules on its held-out scores.

    uv run python scripts/calibrate_frontage_model.py data/vision_model/cv_<tag>.json

Input: the cross-validated scores from finetune_frontage_backbone.py --cv (every
trial scored by a model that never saw its street). The rules are in probability
terms, so they don't depend on the score's scale:

* posterior: softmax of the scores over the houses compared, with a temperature
  fitted by maximum likelihood;
* confirm a house: it scores highest and its posterior is at least `p_confirm`;
* rule out the suggested house: its posterior times the number of houses compared
  (1.0 = an even share) is at most `refute_ratio`.

The same is fitted for the combination the pipeline uses: a weighted sum of the
current matcher's total and the trained score (weights by maximum likelihood,
temperature 1), as `combined_*`.

Replayed as the old rules were (scripts/analyse_frontage_calibration.py), on the
target plus same-side neighbours up to 3 houses away:
  right house suggested - the target; wrong house suggested - the nearest neighbour;
  sweep - the best-scoring house.
`p_confirm` is the lowest value at which no wrong house is confirmed in either the
wrong-house or the sweep replay; `refute_ratio` the highest at which at most 10% of
right houses are ruled out. Writes the result next to the weights
(models/frontage_matcher.calibration.json, or --out).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from landlord_radar.frontage_model import DEFAULT_WEIGHTS

WINDOW_GAP = 6
MAX_RIGHT_RULED_OUT = 0.10


def wilson_upper(k: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 1.0
    p = k / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    adj = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (centre + adj) / den)


def softmax(xs: list[float], tau: float) -> list[float]:
    m = max(xs)
    w = [math.exp((x - m) / tau) for x in xs]
    z = sum(w)
    return [v / z for v in w]


def window_sets(rows: list[dict], combine: tuple[float, float] | None = None) -> list[dict]:
    """Per trial: scores of the target (index 0) and neighbours within the window, with door gaps.

    With `combine` = (old weight, new weight) the score is the weighted sum of the current
    matcher's and the trained model's scores."""
    out = []
    for r in rows:
        if r["gaps"] is None or (combine and r.get("old_negs") is None):
            continue
        idx = [i for i, g in enumerate(r["gaps"]) if g <= WINDOW_GAP]
        if not idx:
            continue
        if combine:
            wo, wn = combine
            old = [r["old_target"]] + [r["old_negs"][i] for i in idx]
            ok = [x for x in old if x == x]
            old = [x if x == x else (min(ok) if ok else 0.0) for x in old]  # NaN: failed comparison
            new = [r["target"]] + [r["negs"][i] for i in idx]
            sc = [wo * o + wn * n for o, n in zip(old, new)]
        else:
            sc = [r["target"]] + [r["negs"][i] for i in idx]
        out.append({"scores": sc, "gaps": [0] + [r["gaps"][i] for i in idx]})
    return out


def fit_combination(rows: list[dict]) -> tuple[float, float]:
    """Weights for the current and trained scores (temperature 1) by maximum likelihood."""
    grid = [(a / 2, b / 2) for a in range(0, 17) for b in range(0, 17) if (a, b) != (0, 0)]

    def ll(w: tuple[float, float]) -> float:
        return sum(math.log(softmax(s["scores"], 1.0)[0]) for s in window_sets(rows, w))

    return max(grid, key=ll)


def thresholds(sets: list[dict], tau: float) -> tuple[float | None, float, dict]:
    grid = [round(0.30 + 0.01 * i, 2) for i in range(70)]
    p_confirm = next((p for p in grid
                      if (lambda r: r["wrong_confirmed"] == 0 and r["sweep_wrong"] == 0)(replay(sets, tau, p, 0.0))), None)
    ratios = [round(0.02 * i, 2) for i in range(1, 50)]
    ok = [r for r in ratios if replay(sets, tau, 1.01, r)["right_ruled_out"] <= 100 * MAX_RIGHT_RULED_OUT]
    refute_ratio = max(ok) if ok else 0.0
    return p_confirm, refute_ratio, replay(sets, tau, p_confirm if p_confirm is not None else 1.01, refute_ratio)


def fit_temperature(sets: list[dict]) -> float:
    def ll(tau: float) -> float:
        return sum(math.log(softmax(s["scores"], tau)[0]) for s in sets)

    taus = [0.005 * 1.1 ** k for k in range(60)]
    return max(taus, key=ll)


def replay(sets: list[dict], tau: float, p_confirm: float, refute_ratio: float) -> dict:
    n = len(sets)
    c = dict(right_confirmed=0, right_ruled_out=0, wrong_confirmed=0, wrong_ruled_out=0, sweep_right=0, sweep_wrong=0,
             top1=0)
    for s in sets:
        post = softmax(s["scores"], tau)
        k = len(post)
        top = max(range(k), key=lambda i: post[i])
        c["top1"] += top == 0
        c["right_confirmed"] += top == 0 and post[0] >= p_confirm
        c["right_ruled_out"] += post[0] * k <= refute_ratio
        w = min(range(1, k), key=lambda i: s["gaps"][i])  # the nearest neighbour plays the suggested house
        c["wrong_confirmed"] += top == w and post[w] >= p_confirm
        c["wrong_ruled_out"] += post[w] * k <= refute_ratio
        if post[top] >= p_confirm:
            c["sweep_right" if top == 0 else "sweep_wrong"] += 1
    pct = {k2: round(100 * v / n, 1) for k2, v in c.items()}
    pct["wrong_confirmed_upper95"] = round(100 * wilson_upper(c["wrong_confirmed"] + c["sweep_wrong"], n), 1)
    return {"n": n, **pct}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cv_file", type=Path)
    ap.add_argument("--out", type=Path, default=DEFAULT_WEIGHTS.with_suffix(".calibration.json"))
    args = ap.parse_args()
    cv = json.loads(args.cv_file.read_text())
    sets = window_sets(cv["rows"])
    tau = fit_temperature(sets)

    p_confirm, refute_ratio, res = thresholds(sets, tau)
    wo, wn = fit_combination(cv["rows"])
    csets = window_sets(cv["rows"], (wo, wn))
    c_confirm, c_refute, c_res = thresholds(csets, 1.0)
    # Reliability of the posterior itself, for the record.
    bins: dict[str, list[int]] = {}
    for s in sets:
        post = softmax(s["scores"], tau)
        top = max(range(len(post)), key=lambda i: post[i])
        b = f"{min(int(post[top] * 10), 9) / 10:.1f}"
        bins.setdefault(b, [0, 0])
        bins[b][0] += 1
        bins[b][1] += top == 0
    out = {
        "model": cv.get("tag"), "n_trials": len(sets), "window_gap": WINDOW_GAP,
        "temperature": round(tau, 5),
        "p_confirm": p_confirm,  # None: no threshold confirms only right houses on this data
        "refute_ratio": refute_ratio,
        "replay": res,
        # Deployed: the weighted sum of the current matcher's total and the trained score,
        # softmaxed at temperature 1. On real advert photos with hand-checked answers it put
        # the right house first more often than either alone (evaluate_real_adverts.py).
        "combine_old_weight": wo, "combine_new_weight": wn,
        "combined_p_confirm": c_confirm, "combined_refute_ratio": c_refute, "combined_replay": c_res,
        "top_house_reliability": {k: {"n": v[0], "right": round(v[1] / v[0], 3)} for k, v in sorted(bins.items())},
        "source": str(args.cv_file),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
