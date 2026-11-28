#!/usr/bin/env python3
"""Score the frontage matchers on real advert photos with hand-checked answers.

    uv run python scripts/evaluate_real_adverts.py                     # the installed model
    uv run python scripts/evaluate_real_adverts.py path/to/model.pt    # a candidate (needs .calibration.json beside it)

data/vision_calibration/real_advert_labels.jsonl holds, per listing, the candidate
houses the Street View check viewed and a visual verdict on which of them (if any) is
the advert's building: "match" (with the tiles that show it), "ambiguous" (several
look-alikes fit), "none" (none of them is it) or "unsure". The verdicts were made by
eye from the advert photo and the candidate tiles, without any matcher's scores.

Both matchers score the advert's exterior photo against each candidate's saved view
(data/streetview_cache/<listing>/sweep_house_<uprn>.jpg):
  current  - the hand-weighted LocalFrontageVisionModel.compare_frontages total;
  trained  - the fine-tuned model in models/frontage_matcher.pt;
  combined - their weighted sum, weights fitted on the synthetic trials (calibration file).
Probabilities use each model's fitted temperature, and the confirm rule its own
calibration (the current matcher's: similarity >= 0.82 and 0.20 clear of the next;
the trained one's: posterior >= p_confirm). Reported: on "match" listings, how often
the top house is one of the right tiles and the probability given to them; on "none"
listings, how often a house is wrongly confirmed. Writes data/vision_model/real_adverts.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image

from landlord_radar.frontage_model import load_frontage_scorer
from landlord_radar.streetview import (
    VISION_TEMPERATURE,
    LocalFrontageVisionModel,
    is_confirmed_frontage_match,
)

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "data" / "vision_calibration" / "real_advert_labels.jsonl"
CACHE = ROOT / "data" / "streetview_cache"


def softmax(xs: list[float], tau: float) -> list[float]:
    m = max(xs)
    w = [math.exp((x - m) / tau) for x in xs]
    z = sum(w)
    return [v / z for v in w]


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="?", type=Path, help="a candidate model to compare; default: installed")
    ap.add_argument("--labels", type=Path, default=LABELS)
    args = ap.parse_args()
    weights = args.weights
    labels = [json.loads(line) for line in args.labels.read_text().splitlines() if line.strip()]
    old_model = LocalFrontageVisionModel()
    scorer = load_frontage_scorer(weights)
    if scorer is None:
        raise SystemExit("No trained model (models/frontage_matcher.pt + .calibration.json)")
    cal = scorer.calibration
    stats = {name: {"match_n": 0, "top1": 0, "mass": 0.0, "uniform_mass": 0.0, "confirmed_right": 0,
                    "confirmed_wrong": 0, "none_n": 0, "none_confirmed": 0, "top1_high": 0, "match_high_n": 0}
             for name in ("current", "trained", "combined")}
    per_listing = []
    for lab in labels:
        if lab["verdict"] not in ("match", "none"):
            continue
        d = CACHE / lab["listing_id"]
        adv = d / lab.get("advert_photo", "openrent_exterior.jpg")
        prefix = lab.get("view_prefix", "sweep_house_")
        # One candidate per distinct view: duplicated tiles are the same building.
        cands, seen = [], set()
        for c in lab["candidates"]:
            f = d / f"{prefix}{c['uprn']}.jpg"
            if not f.exists():
                continue
            key = f.read_bytes()[:4096]
            if key in seen:
                if c["uprn"] in lab["label_uprns"]:
                    for k in cands:
                        if k["key"] == key:
                            k["right"] = True
                continue
            seen.add(key)
            cands.append({**c, "path": f, "key": key, "right": c["uprn"] in lab["label_uprns"]})
        if len(cands) < 2 or not adv.exists():
            continue
        a = Image.open(adv).convert("RGB")
        views = [Image.open(c["path"]).convert("RGB") for c in cands]
        old = [old_model.compare_frontages(a, v).total_similarity for v in views]
        old = [x if x == x else min((y for y in old if y == y), default=0.0) for x in old]  # NaN: failed comparison
        new = scorer.similarities(a, views)
        wo, wn = float(cal.get("combine_old_weight", 1.0)), float(cal.get("combine_new_weight", 3.0))
        scores = {"current": old, "trained": new, "combined": [wo * x + wn * y for x, y in zip(old, new)]}
        row = {"listing_id": lab["listing_id"], "verdict": lab["verdict"], "n": len(cands)}
        for name, sc in scores.items():
            tau = {"current": VISION_TEMPERATURE, "trained": float(cal["temperature"]), "combined": 1.0}[name]
            post = softmax(sc, tau)
            top = max(range(len(sc)), key=lambda i: sc[i])
            second = max((sc[i] for i in range(len(sc)) if i != top), default=None)
            if name == "current":
                confirmed = is_confirmed_frontage_match(sc[top], None if second is None else sc[top] - second)
            else:
                key = "p_confirm" if name == "trained" else "combined_p_confirm"
                confirmed = cal.get(key) is not None and post[top] >= float(cal[key])
            s = stats[name]
            if lab["verdict"] == "match":
                s["match_n"] += 1
                s["top1"] += cands[top]["right"]
                s["mass"] += sum(p for p, c in zip(post, cands) if c["right"])
                s["uniform_mass"] += sum(c["right"] for c in cands) / len(cands)
                if lab["confidence"] == "high":
                    s["match_high_n"] += 1
                    s["top1_high"] += cands[top]["right"]
                if confirmed:
                    s["confirmed_right" if cands[top]["right"] else "confirmed_wrong"] += 1
            else:
                s["none_n"] += 1
                s["none_confirmed"] += confirmed
            row[name] = {"top_door": cands[top]["door"], "top_right": cands[top]["right"], "p_top": round(post[top], 3),
                         "confirmed": confirmed}
        per_listing.append(row)
    report = {}
    for name, s in stats.items():
        n = max(s["match_n"], 1)
        report[name] = {
            "match_listings": s["match_n"],
            "top_house_right_pct": round(100 * s["top1"] / n, 1),
            "top_house_right_pct_high_confidence_labels": round(100 * s["top1_high"] / max(s["match_high_n"], 1), 1),
            "mean_probability_on_right_house": round(s["mass"] / n, 3),
            "mean_even_share": round(s["uniform_mass"] / n, 3),
            "confirmed_right": s["confirmed_right"], "confirmed_wrong": s["confirmed_wrong"],
            "none_listings": s["none_n"], "none_wrongly_confirmed": s["none_confirmed"],
        }
    out = {"labels": str(LABELS), "report": report, "listings": per_listing}
    (ROOT / "data" / "vision_model").mkdir(parents=True, exist_ok=True)
    name = f"real_adverts_{args.labels.stem}_{weights.stem if weights else 'installed'}.json"
    (ROOT / "data" / "vision_model" / name).write_text(json.dumps(out, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
