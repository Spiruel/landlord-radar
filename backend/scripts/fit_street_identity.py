#!/usr/bin/env python3
"""Fit r for street_identity: how much likelier a licensed home is to be the advertised one.

    uv run python scripts/fit_street_identity.py

Uses only adverts whose house is known, never a guess, and only the homes the model
itself weighs (street_identity.plausible: big enough for the advert, or licensed):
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
from landlord_radar.street_identity import FIT_PATH, R_LICENSED_DEFAULT, plausible, wilson  # noqa: E402

MIN_CASES = 15
GRID = [round(math.exp(x / 20.0), 4) for x in range(-60, 121)]  # r from 0.05 to ~400


def known_houses(conn) -> list[tuple[str, str, str]]:
    """(listing id, door, source): "photo" for a number read in the advert's photos,
    "street_view" for a Street View match."""
    out: dict[str, tuple[str, str]] = {}
    pin = ROOT / "data" / "audits" / "pin_precision.json"
    if pin.exists():
        for c in json.loads(pin.read_text()).get("cases") or []:
            if c.get("door") is not None:
                out[str(c["listing_id"])] = (str(c["door"]), "photo")
    try:
        cols = {r[0] for r in conn.execute("DESCRIBE streetview_verifications").fetchall()}
        door_col = next((c for c in ("door_number_read", "inferred_door_number") if c in cols), None)
        if door_col:
            for lid, door in conn.execute(
                f"SELECT listing_id, {door_col} FROM streetview_verifications "
                f"WHERE status = 'confirmed_match' AND {door_col} IS NOT NULL"
            ).fetchall():
                out.setdefault(str(lid), (str(door).strip(), "street_view"))
    except duckdb.Error:
        pass
    return sorted((lid, d, src) for lid, (d, src) in out.items())


def street_homes(conn, lid: str):
    row = conn.execute(
        "SELECT max_by(street_key, seen), max_by(postcode_outward, seen), max_by(bedrooms, seen) "
        "FROM listings WHERE listing_id = ?", [lid]
    ).fetchone()
    if not row or not row[0] or not row[1]:
        return None
    sk, pco, beds = row
    # The same homes the model weighs (street_identity.plausible): a home whose EPC can't
    # hold this many bedrooms is left out, unless it is licensed (added below).
    epc = {str(n) for n, hr in conn.execute(
        "SELECT cast(primary_number AS varchar), max(habitable_rooms) FROM epc_records "
        "WHERE street_key = ? AND postcode_outward = ? AND primary_number IS NOT NULL GROUP BY 1",
        [sk, pco]).fetchall() if plausible(hr, beds)}
    lic = {str(r[0]) for r in conn.execute(
        "SELECT DISTINCT cast(primary_number AS varchar) FROM licences WHERE street_key = ? AND postcode_outward = ? "
        "AND primary_number IS NOT NULL AND lower(coalesce(scheme, '')) != 'selective'", [sk, pco]).fetchall()}
    return epc | lic, lic


def loglik(r: float, cases: list[tuple[int, int, bool]]) -> float:
    return sum((math.log(r) if y else 0.0) - math.log(u + r * k) for u, k, y in cases)


def fit(cases: list[tuple[int, int, bool]]) -> dict:
    lls = [(r, loglik(r, cases)) for r in GRID]
    r_hat, ll_hat = max(lls, key=lambda t: t[1])
    inside = [r for r, ll in lls if ll >= ll_hat - 1.92]
    return {"r_mle": r_hat, "r_ci95": [min(inside), max(inside)]}


def view_set(conn) -> dict:
    """How often the advert's house is among the houses Street View viewed (its
    candidate_cluster), from house numbers read in the advert's own photos only: a Street
    View match would be judged by the set it came from."""
    pin = ROOT / "data" / "audits" / "pin_precision.json"
    if not pin.exists():
        return {}
    door = {str(c["listing_id"]): str(c["door"]) for c in json.loads(pin.read_text()).get("cases") or []
            if c.get("door") is not None}
    n = k = 0
    try:
        rows = conn.execute("SELECT listing_id, candidate_cluster FROM streetview_verifications "
                            "WHERE candidate_cluster IS NOT NULL").fetchall()
    except duckdb.Error:
        return {}
    for lid, cc in rows:
        if str(lid) not in door:
            continue
        cc = json.loads(cc) if isinstance(cc, str) else cc
        doors = {str(x.get("door")) for x in (cc or {}).get("candidates") or []}
        n += 1
        k += door[str(lid)] in doors
    if n < MIN_CASES:
        return {"n": n, "in_set": k, "note": f"fewer than {MIN_CASES} cases: the default stays"}
    lo, hi = wilson(k, n)
    return {"n": n, "in_set": k, "estimate": round(k / n, 4), "ci95": [round(lo, 4), round(hi, 4)]}


def main() -> int:
    conn = duckdb.connect(str(Path(os.environ.get("LR_DB", ROOT / "data" / "landlord_radar.duckdb"))), read_only=True)
    cases, sources, skipped = [], [], 0
    for lid, door, src in known_houses(conn):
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
        sources.append(src)
    report: dict = {"fitted_at": dt.date.today().isoformat(), "n_known_houses": len(cases) + skipped,
                    "n_mixed_street_cases": len(cases), "n_licensed_hits": sum(1 for c in cases if c[2]),
                    "r_default": R_LICENSED_DEFAULT}
    if len(cases) >= MIN_CASES:
        f = fit(cases)
        report.update({**f,
                       # The interval's upper end: within what the data allow, favour the landlord.
                       "r_used": round(f["r_ci95"][1], 3)})
        # Street View matches may favour some houses (a sweep looks hardest at licensed
        # ones), so r is also reported from the photo house numbers alone.
        photo = [c for c, s in zip(cases, sources) if s == "photo"]
        report["n_cases_without_street_view"] = len(photo)
        if len(photo) >= MIN_CASES:
            fp = fit(photo)
            report["r_without_street_view"] = fp["r_mle"]
            report["r_ci95_without_street_view"] = fp["r_ci95"]
        # Chance-level check: under r = 1 the expected number of licensed hits.
        report["expected_hits_if_r_1"] = round(sum(k / (u + k) for u, k, _ in cases), 2)
    else:
        report["note"] = f"Fewer than {MIN_CASES} known houses on mixed streets: the default r stays."
    report["view_set"] = view_set(conn)
    FIT_PATH.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
