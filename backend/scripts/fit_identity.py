"""Fit how often each kind of finding names the right house (identity_fit).

    uv run python scripts/fit_identity.py

Writes data/identity_fit.json with, per route, k right out of n checked and the 95%
interval; calibration caps p_identity at the lower end.

- licence: every licence finding of the latest run with a Street View photo check, right
  when the house Street View lands on is not on the register (as audits.identity_label);
- confirmed: adverts whose house is known (real_advert_labels.jsonl, verdict "match")
  and which Street View confirmed: right when the confirmed door is a labelled one;
- house: a finding read off one home's records. No valid measurement exists: no labelled
  advert records which house the records came from, and refutations of real adverts
  (73% of checks) are far commoner than the blind test allows even if every match were
  wrong (31%), so they can't be turned into a rate. With nothing measured, n = 0 and the
  cap is 0: such a finding counts only once Street View confirms its house.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from landlord_radar import audits as A  # noqa: E402
from landlord_radar.identity_fit import FIT_PATH  # noqa: E402
from landlord_radar.street_identity import wilson  # noqa: E402

LABELS = ROOT / "data" / "vision_calibration" / "real_advert_labels.jsonl"


def route(k: int, n: int, note: str) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "lo": round(lo, 4) if n else 0.0,
            "hi": round(hi, 4) if n else None, "note": note}


def licence_route(conn) -> dict:
    """Every licence finding of the latest run whose advert Street View checked with an
    outside photo and whose house it landed on was looked up on the register. Read from
    the store, not the published payload, which is itself shaped by this fit."""
    run = A.latest_run_id(conn)
    k, n = conn.execute(
        """SELECT count(*) FILTER (WHERE NOT door_licensed), count(*)
           FROM streetview_verifications
           WHERE has_exterior_photo AND status IN ('confirmed_match', 'refuted_wrong_uprn')
             AND door_licensed IS NOT NULL
             AND listing_id IN (SELECT listing_id FROM flags
                                WHERE kind LIKE 'no_licence_%' AND (run_id = ? OR run_id LIKE ?))""",
        [run, f"{run}-%"]).fetchone()
    return route(int(k), int(n), "Street View photo checks of licence findings: the house it lands on is not licensed.")


def confirmed_route(conn) -> dict:
    labels = {}
    for line in LABELS.read_text().splitlines():
        r = json.loads(line)
        if r.get("verdict") == "match" and (r.get("label_doors") or r.get("label_uprns")):
            labels[r["listing_id"]] = r
    k = n = 0
    rows = conn.execute(
        "SELECT listing_id, inferred_door_number, ray_confirmed_uprn FROM streetview_verifications "
        "WHERE status = 'confirmed_match'").fetchall()
    for lid, door, uprn in rows:
        lab = labels.get(lid)
        if lab is None or (door is None and uprn is None):
            continue
        n += 1
        k += bool((door is not None and int(door) in lab.get("label_doors", []))
                  or (uprn is not None and str(uprn) in lab.get("label_uprns", [])))
    return route(k, n, "Street View confirmations of adverts whose house is known from labelled photos.")


def main() -> None:
    conn = duckdb.connect(str(ROOT / "data" / "landlord_radar.duckdb"), read_only=True)
    out = {
        "fitted_at": dt.date.today().isoformat(),
        "routes": {
            "licence": licence_route(conn),
            "confirmed": confirmed_route(conn),
            "house": route(0, 0, "Not measurable yet (see scripts/fit_identity.py): no credit until confirmed."),
        },
    }
    conn.close()
    FIT_PATH.write_text(json.dumps(out, indent=1))
    for name, r in out["routes"].items():
        print(f"{name:10s} {r['k']}/{r['n']}  lower bound {r['lo']}")


if __name__ == "__main__":
    main()
