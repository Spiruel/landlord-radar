#!/usr/bin/env python3
"""Fingerprint the photos of adverts that share a street with another advertiser.

    uv run python scripts/hash_advert_photos.py [--limit N]

Only adverts the street-lets count could involve are fetched: a licence finding on a
street where another name advertised too (from docs/data.json, the last export). Each
gallery photo's dHash goes to advert_photo_hashes (landlord_radar.advert_photos); an
advert fetched with no photos, or gone, gets one row with no hash so it isn't refetched.
The next export reads the table: two names whose photos overlap count as one home.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import duckdb
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from landlord_radar.advert_photos import TABLE_SQL, dhash  # noqa: E402
from landlord_radar.streetview import fetch_openrent_visual_profile  # noqa: E402

MAX_PHOTOS = 12
PAUSE_S = 2.0


def candidates(data: dict) -> list[str]:
    by_street: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for p in data.get("properties") or []:
        sw = p.get("street_sweep") or {}
        if sw.get("scope") == "licence" and p.get("street_key") and p.get("agent_name") not in (None, "", "Unattributed Agent"):
            by_street[(p["street_key"], str(p.get("postcode_outward") or "").upper())].append(p)
    out = []
    for props in by_street.values():
        if len({p["agent_name"] for p in props}) >= 2:
            out += [str(p["listing_id"]) for p in props]
    return sorted(set(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    data = json.loads((ROOT / "docs" / "data.json").read_text())
    conn = duckdb.connect(str(Path(os.environ.get("LR_DB", ROOT / "data" / "landlord_radar.duckdb"))))
    conn.execute(TABLE_SQL)
    done = {r[0] for r in conn.execute("SELECT DISTINCT listing_id FROM advert_photo_hashes").fetchall()}
    todo = [lid for lid in candidates(data) if lid not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} advert(s) to fingerprint ({len(done)} already done)")
    http = requests.Session()
    for n, lid in enumerate(todo, 1):
        now = dt.datetime.now()
        rows = []
        try:
            prof = fetch_openrent_visual_profile(lid, client=http)
            for i, url in enumerate(prof.photo_urls[:MAX_PHOTOS]):
                try:
                    r = http.get(url, timeout=20.0)
                    r.raise_for_status()
                    from PIL import Image
                    rows.append((lid, i, dhash(Image.open(io.BytesIO(r.content))), url, now))
                except Exception as exc:  # one bad photo doesn't lose the rest
                    print(f"  {lid} photo {i}: {exc}")
        except Exception as exc:
            print(f"  {lid}: {exc}")
        conn.executemany("INSERT INTO advert_photo_hashes VALUES (?, ?, ?, ?, ?)",
                         rows or [(lid, -1, None, None, now)])
        print(f"[{n}/{len(todo)}] {lid}: {len(rows)} photo(s)")
        time.sleep(PAUSE_S)
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
