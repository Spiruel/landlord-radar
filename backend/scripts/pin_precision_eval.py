#!/usr/bin/env python3
"""How precisely does an OpenRent map pin mark the advertised house? Measured without pin bias.

    uv run python scripts/pin_precision_eval.py [--workers 4]

Ground truth: house numbers read (OCR) in the advert's own cached photos. An advert
counts only when exactly one confidently read number is a door on the advert's street,
anywhere along the street; the pin plays no part in choosing it. A stray number that
happens to match a door makes the pin look worse than it is, so any bias is towards
under-stating its precision.

Fits a discrete-choice model over the houses on the street:

    P(house i | pin) = pi * K(d_i) / sum_j K(d_j) + (1 - pi) / n,   K(d) = exp(-d^2 / (2 sigma^2))

pi is the share of pins placed on the house itself (the rest tell us only the street),
sigma the spread of those that are. Writes data/audits/pin_precision.json. For
information only: the pin isn't used to decide anything (it only directs the search).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "streetview_cache"
OUT = ROOT / "data" / "audits" / "pin_precision.json"
MIN_CONF = 0.9


def _ocr(lid: str) -> tuple[str, list[dict]]:
    from landlord_radar.door_numbers import read_numbers

    photos = sorted((CACHE / lid).glob("openrent_photo_*.jpg"))
    try:
        return lid, read_numbers(photos)
    except Exception:
        return lid, []


def _dist(lat1, lng1, lat2, lng2):
    return math.hypot((lat2 - lat1) * 110574.0, (lng2 - lng1) * 111320.0 * math.cos(math.radians(lat1)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--db", default=str(ROOT / "data" / "landlord_radar.duckdb"))
    args = ap.parse_args()
    conn = duckdb.connect(args.db, read_only=True)
    ads = conn.execute("""
        SELECT listing_id, street_key, postcode_outward, lat, lng FROM listings
        WHERE lat IS NOT NULL AND street_key IS NOT NULL
        QUALIFY row_number() OVER (PARTITION BY listing_id ORDER BY seen DESC) = 1""").fetchall()
    ads = {a[0]: a for a in ads if (CACHE / a[0]).is_dir() and any((CACHE / a[0]).glob("openrent_photo_*.jpg"))}
    print(f"{len(ads)} adverts with cached photos", flush=True)
    cache_file = OUT.parent / "pin_ocr_cache.json"
    readings = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    todo = sorted(set(ads) - set(readings))
    with ProcessPoolExecutor(args.workers) as ex:
        for k, (lid, r) in enumerate(ex.map(_ocr, todo, chunksize=4), 1):
            readings[lid] = r
            if k % 100 == 0:
                print(f"  OCR {k}/{len(todo)}", flush=True)
                cache_file.write_text(json.dumps(readings))
    cache_file.write_text(json.dumps(readings))
    readings = {k: v for k, v in readings.items() if k in ads}

    cases = []
    for lid, r in readings.items():
        _, sk, ow, la, ln = ads[lid]
        houses = conn.execute("""
            SELECT e.primary_number, avg(u.lat), avg(u.lng) FROM epc_records e JOIN uprn_points u USING (uprn)
            WHERE e.street_key = ? AND e.postcode_outward = ? AND e.primary_number IS NOT NULL GROUP BY 1""",
                              [sk, ow]).fetchall()
        if len(houses) < 5:
            continue
        doors = {int(d): (a, b) for d, a, b in houses}
        hits = {x["number"] for x in r if x["conf"] >= MIN_CONF and not x["suffix"] and x["number"] in doors}
        if len(hits) != 1:
            continue
        true = hits.pop()
        d = {n: _dist(la, ln, a, b) for n, (a, b) in doors.items()}
        order = sorted(d, key=d.get)
        cases.append({"listing_id": lid, "door": true, "n_houses": len(d), "rank": order.index(true) + 1,
                      "dist_m": round(d[true], 1), "dists": [round(d[n], 1) for n in order], "true_idx": order.index(true)})
    print(f"{len(cases)} adverts with exactly one house number that is a door on their street", flush=True)
    if not cases:
        return 1

    def loglik(pi, sigma):
        ll = 0.0
        for c in cases:
            ds = np.asarray(c["dists"])
            k = np.exp(-(ds ** 2) / (2 * sigma ** 2))
            k = k / k.sum() if k.sum() > 0 else np.full(len(ds), 1 / len(ds))
            p = pi * k[c["true_idx"]] + (1 - pi) / len(ds)
            ll += math.log(max(p, 1e-12))
        return ll

    grid = [(pi, s) for pi in np.linspace(0.0, 0.98, 25) for s in (5, 10, 15, 25, 40, 80)]
    best = max(grid, key=lambda g: loglik(*g))
    ll0 = loglik(0.0, 10)
    ranks = np.array([c["rank"] for c in cases])
    n = np.array([c["n_houses"] for c in cases])
    # Bootstrap interval for pi.
    rng = np.random.default_rng(0)
    pis = []
    all_cases = list(cases)
    for _ in range(50):
        cases = [all_cases[i] for i in rng.integers(len(all_cases), size=len(all_cases))]
        pis.append(max(grid, key=lambda g: loglik(*g))[0])
    cases = all_cases
    report = {
        "n_adverts": len(cases), "pi": round(float(best[0]), 3), "sigma_m": best[1],
        "pi_95": [round(float(np.percentile(pis, 2.5)), 3), round(float(np.percentile(pis, 97.5)), 3)],
        "loglik_gain_vs_street_only": round(loglik(*best) - ll0, 2),
        "true_house_nearest_share": round(float((ranks == 1).mean()), 3),
        "true_house_top3_share": round(float((ranks <= 3).mean()), 3),
        "chance_nearest_share": round(float((1 / n).mean()), 3),
        "median_dist_m": float(np.median([c["dist_m"] for c in cases])),
        "cases": [{k: v for k, v in c.items() if k not in ("dists", "true_idx")} for c in cases],
    }
    OUT.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
