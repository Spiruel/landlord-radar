#!/usr/bin/env python3
"""Test bench for the per-house probability (rejected: see house_posterior_rejected.py) on streets that hold a licence.

    uv run python scripts/house_posterior_eval.py [--streets 600]

Mixed streets (10+ homes, at least one licence, in a district with a loaded register):
  licensed    the advert is a licensed house on the street. Right answer: not flagged.
  unlicensed  the advert is an unlicensed house of HMO size (5+ habitable rooms) on the
              same street. Right answer: flagged.
Advertised bedrooms are drawn from the measured EPC-rooms-minus-licensed-rooms spread,
(the map pin isn't used). A home is flagged when a licence finding would reach High
Priority: identity x 0.92 >= 0.5, i.e. identity >= 0.543.

Scored by today's rule (street-alternative shrinkage) and by the house probability
with size only, tenure only, and both.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import house_posterior_rejected as H  # noqa: E402
from landlord_radar.calibration import bayesian_street_identity_posterior

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "audits" / "house_posterior_eval.json"
THRESH = 0.5 / 0.92
P_STREET = 0.97  # the street is the advert's street (pin agrees)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--streets", type=int, default=600)
    args = ap.parse_args()
    rnd = random.Random(0)
    conn = duckdb.connect(str(ROOT / "data" / "landlord_radar.duckdb"), read_only=True)
    streets = conn.execute("""
        WITH own AS (SELECT DISTINCT postcode_outward FROM licences),
        s AS (SELECT street_key, postcode_outward, count(DISTINCT primary_number) n FROM epc_records
              WHERE primary_number IS NOT NULL AND postcode_outward IN (SELECT * FROM own) GROUP BY 1, 2 HAVING n >= 10)
        SELECT s.street_key, s.postcode_outward FROM s
        WHERE EXISTS (SELECT 1 FROM licences l WHERE l.street_key = s.street_key AND l.postcode_outward = s.postcode_outward
                      AND l.primary_number IS NOT NULL)
        ORDER BY hash(s.street_key || s.postcode_outward) LIMIT ?""", [args.streets]).fetchall()
    diffs = [d for d, c in H.SIZE_DIFF.items() for _ in range(c)]
    print(f"{len(streets)} mixed streets", flush=True)

    cases = []
    for sk, ow in streets:
        houses, unplaced = H.street_houses(conn, sk, ow)
        if len(houses) < 10:
            continue
        lic = [h for h in houses if h["licensed"]]
        unl = [h for h in houses if not h["licensed"] and (h["habitable_rooms"] or 0) >= 5]
        if not lic or not unl:
            continue
        for label, pool in (("licensed", lic), ("unlicensed", unl)):
            if label == "unlicensed":  # lets lean to private rentals: sample by tenure likelihood
                weights = [H.tenure_lr(h["tenure"]) for h in pool]
                target = rnd.choices(pool, weights=weights)[0]
            else:
                target = rnd.choice(pool)
            hr = target["habitable_rooms"]
            beds = max(3, hr - rnd.choice(diffs)) if hr else rnd.choice([5, 6, 7])
            k = sum(1 for h in houses if h["licensed"]) + unplaced
            base, _ = bayesian_street_identity_posterior(0.45, len(houses), k, scope="licence", is_provisional=False)
            scores = {"today": base}
            post = H.posterior(houses, bedrooms=beds, n_unplaced_licences=unplaced)
            scores["size_tenure"] = min(H.P_MAX, P_STREET * post["q_unlicensed"]) if post else 0.0
            post_t = H.posterior([{**h, "habitable_rooms": None} for h in houses], bedrooms=beds, n_unplaced_licences=unplaced)
            scores["tenure_only"] = min(H.P_MAX, P_STREET * post_t["q_unlicensed"]) if post_t else 0.0
            post_s = H.posterior([{**h, "tenure": "owner"} for h in houses], bedrooms=beds, n_unplaced_licences=unplaced)
            scores["size_only"] = min(H.P_MAX, P_STREET * post_s["q_unlicensed"]) if post_s else 0.0
            cases.append((label, scores))

    report = {"n": {l: sum(c[0] == l for c in cases) for l in ("licensed", "unlicensed")},
              "methods": {}}
    for m in ("today", "size_only", "tenure_only", "size_tenure"):
        fp = [c[1][m] >= THRESH for c in cases if c[0] == "licensed"]
        tp = [c[1][m] >= THRESH for c in cases if c[0] == "unlicensed"]
        report["methods"][m] = {
            "licensed_flagged": round(sum(fp) / max(len(fp), 1), 4),
            "unlicensed_flagged": round(sum(tp) / max(len(tp), 1), 4),
            "mean_identity_licensed": round(sum(c[1][m] for c in cases if c[0] == "licensed") / max(len(fp), 1), 3),
            "mean_identity_unlicensed": round(sum(c[1][m] for c in cases if c[0] == "unlicensed") / max(len(tp), 1), 3),
        }
    # Calibration on the bench mix: among cases scored in each band, the share truly unlicensed.
    bands = [(0, .3), (.3, .5), (.5, .7), (.7, .8), (.8, .91)]
    report["reliability_all"] = [
        {"band": f"{a:.1f}-{b:.2f}", "n": len(sel), "unlicensed_share": round(sum(sel) / len(sel), 3) if sel else None}
        for a, b in bands for sel in [[c[0] == "unlicensed" for c in cases if a <= c[1]["size_tenure"] < b]]]
    OUT.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
