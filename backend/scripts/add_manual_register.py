#!/usr/bin/env python3
"""Hand a register you obtained yourself (download, email, FOI reply, PDF)
to the pipeline.

    uv run python scripts/add_manual_register.py \
        --council "Liverpool" --file ~/Downloads/register.xlsx \
        --snapshot-date 2026-11-20 --source "Emailed by LCC housing team"

Several files for one council (e.g. Brighton's mandatory, additional and
selective spreadsheets) go in one call: --file a.xlsx b.xlsx c.xlsx

What it does:
1. Checks the council name matches the ONS local-authority name the pipeline
   gives listings (e.g. "Bristol, City of", "Bath and North East Somerset").
2. Parses the file exactly as the pipeline will (CSV, XLSX/XLS or PDF) and
   prints how many licences it found and which columns it used. Nothing is
   registered if no licences parse.
3. Writes everything it parsed to one canonical CSV in data/ (originals are
   kept alongside under data/manual_sources/) and records it in
   data/registers_manifest.yaml with its snapshot date. The snapshot date is the date the council's data
   was true (the export/"as at" date), not the day you downloaded it - it
   gates how long absence of a licence may be asserted (180 days).

Then load it into the store:
    uv run python scripts/sync_wdtk_registers.py --councils "<council>" --no-mcp
"""

from __future__ import annotations

import argparse
import datetime as dt
import pathlib
import re
import shutil
import sys

import pandas as pd

from landlord_radar.council_registers import CANONICAL_COLUMNS
from landlord_radar.ingest import load_register
from landlord_radar.manifest import update_manifest_file

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SUPPORTED = (".csv", ".xlsx", ".xls", ".pdf", ".xlsx.txt")
# Scheme labels that ingest's keyword parser maps back to the same scheme.
_SCHEME_LABEL = {"mandatory": "Mandatory", "additional": "Additional", "selective": "Selective",
                 "s257": "s.257", "unknown": "HMO"}


def _canonical_row(lic) -> dict[str, str]:
    a = lic.address
    pc = f"{a.postcode_outward or ''} {a.postcode_inward or ''}".strip()
    return {
        "Licence number": lic.licence_id,
        "Licence type": _SCHEME_LABEL.get(lic.scheme.value, "HMO"),
        "Licence status": lic.status or "",
        "Property address": a.raw,
        "Postcode": pc,
        "Licence holder": lic.licence_holder or "",
        "Managing agent": "",
        "Date issued": lic.issued.isoformat() if lic.issued else "",
        "Expiry date": lic.expires.isoformat() if lic.expires else "",
        "Maximum number of persons": str(lic.max_persons) if lic.max_persons else "",
        "Maximum number of households": str(lic.max_households) if lic.max_households else "",
    }


def _known_councils(store: pathlib.Path) -> set[str]:
    try:
        import duckdb

        con = duckdb.connect(str(store), read_only=True)
        try:
            return {r[0] for r in con.execute("SELECT DISTINCT council FROM postcode_areas").fetchall() if r[0]}
        finally:
            con.close()
    except Exception:
        return set()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--council", required=True, help='ONS local authority name, e.g. "Liverpool"')
    ap.add_argument("--file", required=True, type=pathlib.Path, nargs="+",
                    help="One or more register files for this council")
    ap.add_argument("--snapshot-date", required=True, type=dt.date.fromisoformat,
                    help="Date the register was true (YYYY-MM-DD)")
    ap.add_argument("--source", default="", help="Where it came from (URL or a short note)")
    ap.add_argument("--store", type=pathlib.Path, default=DATA_DIR / "landlord_radar.duckdb")
    ap.add_argument("--force-council", action="store_true",
                    help="Accept a council name not seen in the store's postcode lookups")
    args = ap.parse_args()

    srcs = [f.expanduser().resolve() for f in args.file]
    for src in srcs:
        if not src.is_file():
            sys.exit(f"No such file: {src}")
        if not src.name.lower().endswith(SUPPORTED):
            sys.exit(f"Unsupported file type {src.name!r}; use one of {', '.join(SUPPORTED)}")
    if args.snapshot_date > dt.date.today():
        sys.exit("Snapshot date is in the future")

    known = _known_councils(args.store)
    if known and args.council not in known and not args.force_council:
        close = sorted(c for c in known if args.council.lower().split(",")[0] in c.lower())
        sys.exit(f"{args.council!r} isn't a council name the pipeline uses."
                 + (f" Did you mean: {', '.join(close)}?" if close else "")
                 + " (Pass --force-council if you're sure.)")

    rows: list[dict[str, str]] = []
    for src in srcs:
        load = load_register(src, council=args.council, snapshot_date=args.snapshot_date)
        mapping = getattr(getattr(load, "mapping", None), "mapping", {})
        print(f"{src.name}: parsed {len(load.licences)} licences")
        print(f"  columns used: {mapping}")
        for lic in load.licences[:3]:
            print(f"  e.g. {lic.address.raw} | scheme={lic.scheme.value} | expires={lic.expires}")
        if not load.licences:
            sys.exit(f"No licences parsed from {src.name} - nothing registered. "
                     "Check it has an address column, or send it to Claude to add a parser.")
        rows += [_canonical_row(lic) for lic in load.licences]

    # Files for one council can overlap (e.g. a licence listed in two exports).
    rows = list({tuple(r.values()): r for r in rows}.values())

    slug = re.sub(r"[^a-z0-9]+", "_", args.council.lower()).strip("_")
    originals = DATA_DIR / "manual_sources" / f"{slug}_{args.snapshot_date.isoformat()}"
    originals.mkdir(parents=True, exist_ok=True)
    for src in srcs:
        shutil.copy2(src, originals / src.name)
    dest = DATA_DIR / f"{slug}_manual_{args.snapshot_date.isoformat()}.csv"
    pd.DataFrame(rows, columns=CANONICAL_COLUMNS).to_csv(dest, index=False)

    check = load_register(dest, council=args.council, snapshot_date=args.snapshot_date)
    if len(check.licences) < len(rows):
        sys.exit(f"Round-trip check failed: wrote {len(rows)} licences but re-read {len(check.licences)}; "
                 f"left {dest.name} in data/ for inspection and did NOT update the manifest.")
    update_manifest_file(DATA_DIR / "registers_manifest.yaml", {
        args.council: {"path": dest.name, "snapshot_date": args.snapshot_date.isoformat(), "wdtk_source": args.source},
    })
    print(f"Wrote {len(rows)} licences to data/{dest.name} (originals in data/manual_sources/) "
          "and recorded it in data/registers_manifest.yaml")
    print(f'Next: uv run python scripts/sync_wdtk_registers.py --councils "{args.council}" --no-mcp')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
