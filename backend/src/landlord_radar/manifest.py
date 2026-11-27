"""Read/write ``data/registers_manifest.yaml``.

Kept free of heavy imports (only PyYAML) so register fetchers can run on the
Raspberry Pi without the full pipeline environment (torch, duckdb, ...).
"""

from __future__ import annotations

import pathlib
from typing import Any

import yaml


def update_manifest_file(
    manifest_path: pathlib.Path,
    updates: dict[str, dict[str, str]],
) -> None:
    """Update ``data/registers_manifest.yaml`` with newly acquired or verified
    register files and snapshot dates while preserving existing entries.
    """
    raw = yaml.safe_load(manifest_path.read_text()) if manifest_path.exists() else {}
    raw = raw or {}
    existing: list[dict[str, Any]] = list(raw.get("registers", []))
    by_council = {row["council"]: row for row in existing}

    for council, info in updates.items():
        if council in by_council:
            by_council[council]["path"] = info["path"]
            by_council[council]["snapshot_date"] = info["snapshot_date"]
            if info.get("wdtk_source"):
                by_council[council]["wdtk_source"] = info["wdtk_source"]
        else:
            entry: dict[str, Any] = {
                "path": info["path"],
                "council": council,
                "snapshot_date": info["snapshot_date"],
            }
            if info.get("wdtk_source"):
                entry["wdtk_source"] = info["wdtk_source"]
            existing.append(entry)
            by_council[council] = entry

    header = (
        "# Registers available in data/, with the council each belongs to and the\n"
        "# date the export/register was taken. snapshot_date is required by\n"
        "# load_register() - see CLAUDE.md invariant 5 and linkage.absence_posterior -\n"
        "# it's the hard gate on how far past the export date absence of a licence\n"
        "# can still be asserted. Updated via scripts/sync_wdtk_registers.py.\n"
    )
    body = yaml.safe_dump({"registers": existing}, sort_keys=False, allow_unicode=True)
    manifest_path.write_text(header + body)
