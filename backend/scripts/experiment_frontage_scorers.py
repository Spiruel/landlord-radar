#!/usr/bin/env python3
"""Compare candidate frontage scorers on the cached blind-test images (no new downloads).

    uv run python scripts/experiment_frontage_scorers.py

For every completed trial in data/vision_calibration/trials.jsonl it re-scores the
query against the label (true house) and each neighbour with several scorers, then
reports how often each ranks the true house first and how well it separates true
from false houses. Writes data/vision_calibration/scorer_experiment.json.
"""

from __future__ import annotations

import json
import pathlib

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

from landlord_radar.streetview import LocalFrontageVisionModel, compute_huggingface_dinov2_embedding

ROOT = pathlib.Path(__file__).resolve().parent.parent
DIR = ROOT / "data" / "vision_calibration"
SIFT = cv2.SIFT_create(nfeatures=3000)


def centre_crop(img: Image.Image, frac: float) -> Image.Image:
    w, h = img.size
    cw = int(w * frac)
    return img.crop(((w - cw) // 2, int(h * 0.08), (w + cw) // 2, int(h * 0.92)))


def sift_inliers(a: Image.Image, b: Image.Image) -> int:
    ga = cv2.cvtColor(np.asarray(a), cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(np.asarray(b), cv2.COLOR_RGB2GRAY)
    ka, da = SIFT.detectAndCompute(ga, None)
    kb, db = SIFT.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 8:
        return 0
    pa = np.float32([ka[g.queryIdx].pt for g in good])
    pb = np.float32([kb[g.trainIdx].pt for g in good])
    try:
        _, mask = cv2.findFundamentalMat(pa, pb, cv2.USAC_MAGSAC, 1.5, 0.999)
    except cv2.error:
        try:
            _, mask = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 1.5, 0.999)
        except cv2.error:
            return 0
    return int(mask.sum()) if mask is not None else 0


def cos(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    a, b = np.asarray(a, dtype=np.float32).ravel(), np.asarray(b, dtype=np.float32).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def main() -> int:
    trials = [json.loads(l) for l in (DIR / "trials.jsonl").read_text().splitlines() if l.strip()]
    trials = [t for t in trials if t.get("status") == "ok"]
    model = LocalFrontageVisionModel()
    scorers = ["current_total", "sift_full", "sift_centre60", "sift_centre40", "dino_centre50", "orb_centre60"]
    rows = []
    for t in trials:
        d = DIR / "images" / t["uprn"]
        try:
            q = Image.open(d / "query.jpg").convert("RGB")
            cands = [("label", Image.open(d / "label.jpg").convert("RGB"), 1, t["positive"]["total_similarity"])]
            for i, n in enumerate(t["negatives"]):
                p = d / f"neg_{i}.jpg"
                if p.exists():
                    cands.append((f"neg_{i}", Image.open(p).convert("RGB"), 0, n["total_similarity"]))
        except FileNotFoundError:
            continue
        q60, q40, q50 = centre_crop(q, 0.6), centre_crop(q, 0.4), centre_crop(q, 0.5)
        qe = compute_huggingface_dinov2_embedding(q50)
        trial_rows = []
        for name, img, y, cur in cands:
            c60, c40, c50 = centre_crop(img, 0.6), centre_crop(img, 0.4), centre_crop(img, 0.5)
            trial_rows.append({
                "y": y, "current_total": cur,
                "sift_full": sift_inliers(q, img),
                "sift_centre60": sift_inliers(q60, c60),
                "sift_centre40": sift_inliers(q40, c40),
                "dino_centre50": cos(qe, compute_huggingface_dinov2_embedding(c50)),
                "orb_centre60": model.compare_frontages(q60, c60).orb_inliers,
            })
        rows.append(trial_rows)
        print(f"{len(rows)}/{len(trials)}", flush=True)

    out = {"n_trials": len(rows)}
    for s in scorers:
        y = [r["y"] for tr in rows for r in tr]
        v = [r[s] for tr in rows for r in tr]
        top1 = sum(1 for tr in rows if tr[0][s] > max(r[s] for r in tr[1:])) / len(rows)
        # margin of the winner over the runner-up, split by whether the winner is the true house
        win_true, win_false = [], []
        for tr in rows:
            order = sorted(tr, key=lambda r: -r[s])
            m = order[0][s] - order[1][s]
            (win_true if order[0]["y"] == 1 else win_false).append(m)
        out[s] = {
            "auc": round(roc_auc_score(y, v), 3), "top1_pct": round(100 * top1, 1),
            "winner_margin_when_right": [round(float(np.percentile(win_true, q)), 3) for q in (10, 50, 90)] if win_true else None,
            "winner_margin_when_wrong_max": round(float(max(win_false)), 3) if win_false else None,
            "winner_margin_when_wrong_p90": round(float(np.percentile(win_false, 90)), 3) if win_false else None,
        }
    (DIR / "scorer_experiment.json").write_text(json.dumps({"summary": out, "rows": rows}, indent=1))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
