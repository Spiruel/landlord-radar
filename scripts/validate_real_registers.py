"""Sanity-check ingest.py against real council registers dropped in data/.

Not part of the test suite (CLAUDE.md invariant 7: fixtures stay synthetic and
inline), and not run in CI. This is a manual diagnostic for whoever drops a
newly obtained register into data/ and wants to see, before trusting it, what
load_register actually made of it: which columns it found, which it rejected
and why, and how many rows normalised cleanly.

Run: uv run python scripts/validate_real_registers.py
"""

from __future__ import annotations

import datetime as dt
import pathlib

from landlord_radar.ingest import load_register

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"

# (filename glob, council name, snapshot date the export was taken)
# Snapshot dates are read off the filename/sheet name where the council
# stated one; where they didn't, the file's mtime is the best available
# proxy and is noted as such.
REGISTERS = [
    ("HMO public register.xlsx", "Stockport", None),
    ("HMO Register 28.08.2025 redacted.xlsx", "Manchester", dt.date(2025, 8, 28)),
    ("HMO List.pdf", "Barking and Dagenham", None),
    ("HMO Public register August 2026.pdf", "Waltham Forest", dt.date(2026, 8, 5)),
    ("HMO Register IRN37500971.pdf", "Lambeth", None),
]


def main() -> None:
    for filename, council, snapshot in REGISTERS:
        path = DATA_DIR / filename
        if not path.exists():
            print(f"skip: {filename} not found in {DATA_DIR}")
            continue
        snap = snapshot or dt.date.fromtimestamp(path.stat().st_mtime)
        print("=" * 78)
        print(f"{filename}  (council={council})")
        load = load_register(path, council=council, snapshot_date=snap)
        print(load.report())
        print()


if __name__ == "__main__":
    main()
