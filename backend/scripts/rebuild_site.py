#!/usr/bin/env python3
"""Rebuild the published data from the store.

    uv run python scripts/rebuild_site.py

Re-exports every listing from data/landlord_radar.duckdb (flags, registers, Street
View verdicts, Shadow HMO model), recalibrates, strips private fields and writes
frontend/data.json, copying any Street View images the public data refers to.
Publishing (commit and push) is a separate step.
"""

from __future__ import annotations

import collections
import json
import pathlib
import shutil

from landlord_radar.calibration import recalibrate_payload, sanitise_public_payload
from landlord_radar.webapp import export_static_site

BACKEND = pathlib.Path(__file__).resolve().parent.parent
FRONTEND = BACKEND.parent / "frontend"


def main() -> int:
    scraper_db = BACKEND / "openrent_hmo_scraper" / "hmo_properties.db"
    export_static_site(
        str(BACKEND / "data" / "landlord_radar.duckdb"), str(BACKEND / "docs"),
        streetview_cache_dir=str(BACKEND / "data" / "streetview_cache"),
        scraper_db=str(scraper_db) if scraper_db.exists() else None,
    )
    raw = json.loads((BACKEND / "docs" / "data.json").read_text(encoding="utf-8"))
    pub = sanitise_public_payload(recalibrate_payload(raw))

    copied = 0
    for p in pub["properties"]:
        sv = p.get("sv_verification") or {}
        for key in ("openrent_img_rel", "sv_target_img_rel", "sv_contrast_img_rel"):
            rel = sv.get(key)
            if not rel:
                continue
            src, dst = BACKEND / "docs" / rel, FRONTEND / rel
            if src.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied += 1
    (FRONTEND / "data.json").write_text(json.dumps(pub, separators=(",", ":"), allow_nan=False), encoding="utf-8")

    props = pub["properties"]
    print(f"public alerts: {len(props)} {dict(collections.Counter(p.get('verdict_tier') for p in props))}")
    print(f"Street View images copied: {copied}")
    regs = sorted(pub.get("registers") or [], key=lambda r: str(r.get("snapshot_date")))
    print("registers:", ", ".join(f"{r.get('council')} {r.get('snapshot_date')}" for r in regs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
