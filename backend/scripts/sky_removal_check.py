#!/usr/bin/env python3
"""Does cutting the sky off both photos change how well the frontage matcher works?

    uv run python scripts/sky_removal_check.py [--max-trials N]

Scores the same pairs with the hand-weighted matcher (LocalFrontageVisionModel) twice,
as is and with remove_sky=True (landlord_radar.sky), on:

  synthetic - the blind test (trials.jsonl): a Street View crop of a house from another
              panorama against that house and its same-side neighbours;
  adverts   - real advert photos with the right house picked by eye;
  numbers   - real advert photos whose house number was read by OCR.

Reports top-1, the softmax temperature fitted by likelihood (VISION_TEMPERATURE was
fitted this way, within 3 doors), and the decision rules' errors at the current
thresholds: wrong houses confirmed (similarity >= 0.82 and 0.20 clear of the best other
house), right houses ruled out (similarity < 0.55 or > 0.15 behind the best other) and
wrong houses ruled out. Writes data/vision_model/sky_removal_check.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_frontage_matcher as T  # noqa: E402
from compare_backbones import real_report, real_sets  # noqa: E402
from landlord_radar.streetview import (  # noqa: E402
    CONFIRM_MIN_MARGIN,
    CONFIRM_MIN_SIMILARITY,
    REFUTE_MARGIN,
    REFUTE_MAX_SIMILARITY,
    LocalFrontageVisionModel,
)

OUT = Path(__file__).resolve().parent.parent / "data" / "vision_model" / "sky_removal_check.json"


def _clean(xs: list[float]) -> list[float]:
    ok = [x for x in xs if x == x]
    return [x if x == x else min(ok, default=0.0) for x in xs]


def rule_errors(rows: list[tuple[float, list[float]]]) -> dict:
    """Confirm/refute outcomes, treating each candidate in turn as the house under test."""
    wrong_conf = right_conf = right_out = wrong_out = n_wrong = 0
    for pos, negs in rows:
        allv = [pos] + negs
        top = max(range(len(allv)), key=lambda i: allv[i])
        second = max(v for i, v in enumerate(allv) if i != top)
        if allv[top] >= CONFIRM_MIN_SIMILARITY and allv[top] - second >= CONFIRM_MIN_MARGIN:
            right_conf += top == 0
            wrong_conf += top != 0
        for i, v in enumerate(allv):
            best_other = max(x for j, x in enumerate(allv) if j != i)
            out = v < REFUTE_MAX_SIMILARITY or v - best_other < REFUTE_MARGIN
            if i == 0:
                right_out += out
            else:
                n_wrong += 1
                wrong_out += out
    n = len(rows)
    return {"right_confirmed": right_conf, "wrong_confirmed": wrong_conf,
            "right_ruled_out_pct": round(100 * right_out / n, 1),
            "wrong_ruled_out_pct": round(100 * wrong_out / max(n_wrong, 1), 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-trials", type=int, default=0)
    args = ap.parse_args()
    trials = [t for t in T.load_trials() if t["_gaps"]]
    if args.max_trials:
        trials = trials[: args.max_trials]
    reals = real_sets()
    models = {"as_is": LocalFrontageVisionModel(), "sky_removed": LocalFrontageVisionModel(remove_sky=True)}
    report: dict[str, dict] = {}
    for name, model in models.items():
        syn = []
        for k, t in enumerate(trials, 1):
            q = Image.open(t["_dir"] / "query.jpg").convert("RGB")
            cands = [Image.open(t["_dir"] / "label.jpg").convert("RGB")] + [Image.open(p).convert("RGB") for p in t["_negs"]]
            s = _clean([model.compare_frontages(q, c).total_similarity for c in cands])
            syn.append((s[0], s[1:], t["_gaps"]))
            if k % 50 == 0:
                print(f"  {name}: {k}/{len(trials)} trials", flush=True)
        res = {f"synthetic_window{w}": T.evaluate(syn, window=w) for w in (2, 3)}
        res["synthetic_all"] = T.evaluate(syn, window=None)
        rows3 = [(p, [x for x, g in zip(n, gs) if g <= 3]) for p, n, gs in syn]
        res["rules_window3"] = rule_errors([r for r in rows3 if r[1]])
        for rname, rows in reals.items():
            sc = []
            for adv, paths, right in rows:
                a = Image.open(adv).convert("RGB")
                sc.append((_clean([model.compare_frontages(a, Image.open(p).convert("RGB")).total_similarity for p in paths]), right))
            res[rname] = real_report(sc)
        report[name] = res
        print(name, json.dumps(res), flush=True)
        OUT.write_text(json.dumps(report, indent=1))
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
