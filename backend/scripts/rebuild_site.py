#!/usr/bin/env python3
"""Rebuild the published data from the store.

    uv run python scripts/rebuild_site.py

Re-exports every listing from data/landlord_radar.duckdb (flags, registers, Street
View verdicts, Shadow HMO model), recalibrates, strips private fields and writes
the public payload to docs/public.json (not served) and the site's static API to
frontend/api/v1/, copying any Street View images the public data refers to.
Publishing (commit and push) is a separate step.
"""

from __future__ import annotations

import collections
import pathlib

from landlord_radar.webapp import publish_site_from_store

BACKEND = pathlib.Path(__file__).resolve().parent.parent
FRONTEND = BACKEND.parent / "frontend"


def main() -> int:
    scraper_db = BACKEND / "openrent_hmo_scraper" / "hmo_properties.db"
    pub = publish_site_from_store(
        BACKEND / "data" / "landlord_radar.duckdb", BACKEND / "docs", BACKEND / "docs" / "public.json",
        site_dir=FRONTEND,
        streetview_cache_dir=BACKEND / "data" / "streetview_cache",
        scraper_db=scraper_db if scraper_db.exists() else None,
    )

    props = pub["properties"]
    print(f"public alerts: {len(props)} {dict(collections.Counter(p.get('verdict_tier') for p in props))}")
    regs = sorted(pub.get("registers") or [], key=lambda r: str(r.get("snapshot_date")))
    print("registers:", ", ".join(f"{r.get('council')} {r.get('snapshot_date')}" for r in regs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
