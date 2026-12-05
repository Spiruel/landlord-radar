#!/usr/bin/env python3
"""Fit each council's register export lag and licence grant hazard (register_staleness).

    uv run python scripts/fit_register_staleness.py

Reads the licences table (HMO licences: mandatory, additional or unknown scheme) and
writes data/register_staleness_fit.json. Checks the fit against any council whose
register we hold two copies of (LR_DB_OLD names the older store, default the 27 Nov
backup): homes newly licensed between the copies per month, against hazard x stock.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import statistics
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from landlord_radar.register_staleness import FIT_PATH, fit_council  # noqa: E402

HMO = "lower(coalesce(scheme, '')) != 'selective'"


def _key(a: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(a).lower()).split()[:4])


def main() -> int:
    conn = duckdb.connect(str(Path(os.environ.get("LR_DB", ROOT / "data" / "landlord_radar.duckdb"))), read_only=True)
    out: dict = {"fitted_at": dt.date.today().isoformat(), "councils": {}}
    for council, snap, n in conn.execute(
            f"SELECT council, max(snapshot_date)::date, count(*) FROM licences WHERE {HMO} GROUP BY 1").fetchall():
        issued = [r[0] for r in conn.execute(
            f"SELECT issued::date FROM licences WHERE council = ? AND {HMO} AND issued IS NOT NULL", [council]).fetchall()]
        f = fit_council(issued, snap, n)
        out["councils"][council] = f or {"note": "no usable issue dates: the median hazard applies",
                                         "effective_date": snap.isoformat()}
    hs = [c["hazard_per_month"] for c in out["councils"].values() if c.get("hazard_per_month")]
    out["median_hazard_per_month"] = round(statistics.median(hs), 5) if hs else None

    # Validation: councils held in two copies.
    old_path = Path(os.environ.get("LR_DB_OLD", ROOT / "data" / "landlord_radar.duckdb.bak-20261127-mac-rebuild"))
    checks = []
    if old_path.exists():
        old = duckdb.connect(str(old_path), read_only=True)
        q = f"SELECT licence_id, address_raw, issued::date, snapshot_date::date FROM licences WHERE council = ? AND {HMO}"
        for council, c in out["councils"].items():
            o = old.execute(q, [council]).fetchall()
            n = conn.execute(q, [council]).fetchall()
            if not o or not n or not c.get("hazard_per_month"):
                continue
            so, sn = max(r[3] for r in o), max(r[3] for r in n)
            if sn <= so:
                continue
            ids, keys = {str(r[0]) for r in o}, {_key(r[1]) for r in o}
            new_homes = [r for r in n if str(r[0]) not in ids and _key(r[1]) not in keys and r[2] and r[2] > so]
            months = (sn - so).days / 30.44
            if not ids & {str(r[0]) for r in n}:
                continue  # licence numbers changed format between copies: can't tell new from old
            checks.append({"council": council, "from": so.isoformat(), "to": sn.isoformat(),
                           "new_homes_per_month_observed": round(len(new_homes) / months, 2),
                           "grants_per_month_fitted": c["grants_per_month"]})
    out["validation"] = checks
    FIT_PATH.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
