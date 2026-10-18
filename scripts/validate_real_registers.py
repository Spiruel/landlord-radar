"""Sanity-check ingest.py against real council registers listed in data/registers_manifest.yaml.

Not part of the test suite (CLAUDE.md invariant 7: fixtures stay synthetic and
inline), and not run in CI. This is a manual diagnostic for whoever drops a
newly obtained register into data/ and wants to see, before trusting it, what
load_register actually made of it: which columns it found, which it rejected
and why, and how many rows normalised cleanly.

Run: uv run python scripts/validate_real_registers.py
"""

from __future__ import annotations

import pathlib

from landlord_radar.ingest import load_registers_from_manifest

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"
MANIFEST_PATH = DATA_DIR / "registers_manifest.yaml"


def main() -> None:
    entries = load_registers_from_manifest(MANIFEST_PATH, data_dir=DATA_DIR)
    for entry in entries:
        print("=" * 78)
        print(f"{entry.source_path.name}  (council={entry.council})")
        print(entry.load.report())
        print()


if __name__ == "__main__":
    main()
