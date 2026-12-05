#!/usr/bin/env python3
"""Fit r for street_identity: how much likelier a licensed home is to be the advertised one.

    uv run python scripts/fit_street_identity.py

Uses only adverts whose house is known, never a guess:
  * door numbers read from the advert's own photos (data/audits/pin_precision.json);
  * Street View matches that name a door (streetview_verifications, confirmed_match).
For each on a mixed street (in its own district: at least one home with an HMO licence
and at least one without), the known house is either licensed or not. With U unlicensed
and K licensed homes on the street, the chance the advert is a given licensed home is
r / (U + r K), and a given unlicensed one 1 / (U + r K). r is fitted by maximum
likelihood, with a 95% profile-likelihood interval. street_identity uses the interval's
upper end (r_used): when unsure, the larger r is the one that favours the landlord.

Writes data/street_identity_fit.json. Too few cases leaves the default in place.
LR_DB names another store (read only). The known houses are adverts that showed a door
number or matched Street View, which may not be typical of every advert.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from landlord_radar.street_identity import FIT_PATH, R_LICENSED_DEFAULT  # noqa: E402

MIN_CASES = 15
GRID = [round(math.exp(x / 20.0), 4) for x in range(-60, 121)]  # r from 0.05 to ~400


def known_houses(conn) -> list[tuple[str, str]]:
    out: dict[str, str] = {}
    pin = ROOT / "data" / "audits" / "pin_precision.json"
    if pin.exists():
        for c in json.loads(pin.read_text()).get("cases") or []:
            if c.get("door") is not None:
                out[str(c["listing_id"])] = str(c["door"])
    try:
        cols = {r[0] for r in conn.execute("DESCRIBE streetview_verifications").fetchall()}
        door_col = next((c for c in ("door_number_read", "inferred_door_number") if c in cols), None)
        if door_col:
            for lid, door in conn.execute(
                f"SELECT listing_id, {door_col} FROM streetview_verifications "
                f"WHERE status = 'confirmed_match' AND {door_col} IS NOT NULL"
            ).fetchall():
                out.setdefault(str(lid), str(door).strip())
    except duckdb.Error:
        pass
    return sorted(out.items())


def street_homes(conn, lid: str):
    row = conn.execute(
        "SELECT max_by(street_key, seen), max_by(postcode_outward, seen) FROM listings WHERE listing_id = ?", [lid]
    ).fetchone()
    if not row or not row[0] or not row[1]:
        return None
    sk, pco = row
    epc = {str(r[0]) for r in conn.execute(
        "SELECT DISTINCT cast(primary_number AS varchar) FROM epc_records "
        "WHERE street_key = ? AND postcode_outward = ? AND primary_number IS NOT NULL", [sk, pco]).fetchall()}
    lic = {str(r[0]) for r in conn.execute(
        "SELECT DISTINCT cast(primary_number AS varchar) FROM licences WHERE street_key = ? AND postcode_outward = ? "
        "AND primary_number IS NOT NULL AND lower(coalesce(scheme, '')) != 'selective'", [sk, pco]).fetchall()}
    return epc | lic, lic


def loglik(r: float, cases: list[tuple[int, int, bool]]) -> float:
    return sum((math.log(r) if y else 0.0) - math.log(u + r * k) for u, k, y in cases)


def main() -> int:
    conn = duckdb.connect(str(Path(os.environ.get("LR_DB", ROOT / "data" / "landlord_radar.duckdb"))), read_only=True)
    cases, skipped = [], 0
    for lid, door in known_houses(conn):
        homes = street_homes(conn, lid)
        if homes is None:
            skipped += 1
            continue
        allh, lic = homes
        if door not in allh:
            allh = allh | {door}
        k, u = len(lic & allh), len(allh - lic)
        if k == 0 or u == 0:
            skipped += 1  # not a mixed street: says nothing about r
            continue
        cases.append((u, k, door in lic))
    report: dict = {"fitted_at": dt.date.today().isoformat(), "n_known_houses": len(cases) + skipped,
                    "n_mixed_street_cases": len(cases), "n_licensed_hits": sum(1 for c in cases if c[2]),
                    "r_default": R_LICENSED_DEFAULT}
    if len(cases) >= MIN_CASES:
        lls = [(r, loglik(r, cases)) for r in GRID]
        r_hat, ll_hat = max(lls, key=lambda t: t[1])
        inside = [r for r, ll in lls if ll >= ll_hat - 1.92]
        lo, hi = min(inside), max(inside)
        report.update({"r_mle": r_hat, "r_ci95": [lo, hi],
                       # The interval's upper end: within what the data allow, favour the landlord.
                       "r_used": round(hi, 3)})
        # Chance-level check: under r = 1 the expected number of licensed hits.
        report["expected_hits_if_r_1"] = round(sum(k / (u + k) for u, k, _ in cases), 2)
    else:
        report["note"] = f"Fewer than {MIN_CASES} known houses on mixed streets: the default r stays."
    FIT_PATH.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
