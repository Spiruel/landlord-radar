"""Fit the address-match weights (linkage.WEIGHTS) and prior odds from public data.

    uv run python scripts/fit_linkage_weights.py [--licences 4000] [--per-block 40]

Labelled pairs without a reviewer: a council licence that carries a UPRN, against the
EPC records on its own street (the blocked population, invariant 2). The EPC record with
the licence's UPRN is a match; every other home on that street is not. m and u are
then estimated per field and level with linkage.calibrate (Laplace-smoothed), and the
prior odds are the matches per non-match across whole blocks.

Writes data/linkage_weights_fit.json; linkage.fitted_weights() uses it. The pinned
invariant-2 case (a different number on the same street must not match) is checked on
the fitted weights before they are written, and the fit is refused if it fails.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from landlord_radar.linkage import WEIGHTS_FIT_PATH, calibrate, score_pair  # noqa: E402
from landlord_radar.normalise import normalise_address  # noqa: E402


def _addr(raw: str, outward: str | None, inward: str | None):
    hint = f"{outward} {inward}" if outward and inward else None
    return normalise_address(raw, postcode_hint=hint)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--licences", type=int, default=4000)
    ap.add_argument("--per-block", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    conn = duckdb.connect(str(ROOT / "data" / "landlord_radar.duckdb"), read_only=True)
    lic = conn.execute(
        """SELECT l.address_raw, l.postcode_outward, l.postcode_inward, l.street_key, l.uprn
           FROM licences l
           WHERE l.uprn IS NOT NULL AND l.street_key IS NOT NULL AND l.address_raw IS NOT NULL
             AND EXISTS (SELECT 1 FROM epc_records e WHERE e.uprn = l.uprn
                         AND e.street_key = l.street_key AND e.postcode_outward = l.postcode_outward)
           USING SAMPLE reservoir(%d ROWS) REPEATABLE (7)""" % int(args.licences)).fetchall()

    pairs = []
    n_match_blocks = n_cands_blocks = 0
    for raw, ow, iw, sk, uprn in lic:
        homes = conn.execute(
            """SELECT uprn, any_value(address_raw), any_value(postcode_outward), any_value(postcode_inward)
               FROM epc_records WHERE street_key = ? AND postcode_outward = ? AND uprn IS NOT NULL
               GROUP BY uprn""", [sk, ow]).fetchall()
        if not homes:
            continue
        n_match_blocks += sum(1 for h in homes if h[0] == uprn)
        n_cands_blocks += len(homes)
        a = _addr(raw, ow, iw)
        match = [h for h in homes if h[0] == uprn]
        others = [h for h in homes if h[0] != uprn]
        rng.shuffle(others)
        for h in match + others[: args.per_block]:
            pairs.append((a, _addr(h[1], h[2], h[3]), h[0] == uprn))
    conn.close()

    n_pos = sum(1 for p in pairs if p[2])
    fitted = calibrate(pairs)
    prior_odds = n_match_blocks / max(1, n_cands_blocks - n_match_blocks)

    # Invariant 2: two different houses on one street must not match.
    a = normalise_address("12 Example Road, Leeds, LS6 1AA")
    b = normalise_address("14 Example Road, Leeds, LS6 1AA")
    p_diff, _, _ = score_pair(a, b, prior_odds=prior_odds, weights=fitted)
    same, _, _ = score_pair(a, normalise_address("12 Example Rd, Leeds LS6 1AA"), prior_odds=prior_odds, weights=fitted)
    print(f"pairs {len(pairs)} ({n_pos} matches), prior odds {prior_odds:.4f}; "
          f"different number same street -> {p_diff:.3f}, same house spelt differently -> {same:.3f}")
    if p_diff >= 0.5 or same < 0.5:
        print("Refused: the fitted weights break invariant 2 or miss an obvious match.")
        return 1
    out = {
        "fitted_at": dt.date.today().isoformat(),
        "n_pairs": len(pairs), "n_matches": n_pos, "prior_odds": round(prior_odds, 6),
        "check": {"different_number_same_street": round(p_diff, 4), "same_house_respelt": round(same, 4)},
        "weights": {f: {lvl.value: [round(m, 6), round(u, 6)] for lvl, (m, u) in levels.items()}
                    for f, levels in fitted.items()},
    }
    WEIGHTS_FIT_PATH.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["weights"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
