#!/usr/bin/env python3
"""Find house numbers shown in advert photos and match them to doors near the advert's pin.

    swiftc -O -sdk <macOS SDK> tools/ocr_text.swift -o data/bin/ocr_text   # once (macOS)
    uv run python scripts/harvest_door_numbers.py [--limit N]

For every listing with saved gallery photos (data/streetview_cache/<listing>/openrent_photo_*.jpg):

1. photos that may show the outside (exterior classifier confidence >= 0.35, looser than
   the 0.52 used to pick a frontage, since a door plaque photo needn't show the facade);
2. Apple's on-device OCR on the whole photo and on nine overlapping tiles enlarged 2.5x
   (door numbers are small);
3. readings that are a bare house number ("97", "12a"), at OCR confidence >= 0.5;
4. doors with that number in the EPC register (with a located UPRN) within 150 m of the
   advert's pin.

Writes data/vision_calibration/door_number_hits.jsonl: one line per listing with every
number read and the doors it could be. A number matching exactly one door near the pin
is a candidate label (advert photo -> house); it still needs checking, because a photo
can show a neighbour's door or a number that isn't a door at all.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
from PIL import Image

from landlord_radar.door_numbers import OCR_BIN, doors_near, ocr_available, read_numbers
from landlord_radar.streetview import LocalFrontageVisionModel

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "streetview_cache"
OUT = ROOT / "data" / "vision_calibration" / "door_number_hits.jsonl"


def pins(conn: duckdb.DuckDBPyConnection) -> dict[str, tuple[float, float]]:
    df = conn.execute(
        """
        SELECT l.listing_id, coalesce(any_value(sv.openrent_sv_lat), max_by(l.lat, l.seen)) AS lat,
               coalesce(any_value(sv.openrent_sv_lng), max_by(l.lng, l.seen)) AS lng
        FROM listings l LEFT JOIN streetview_verifications sv USING (listing_id)
        GROUP BY l.listing_id
        """
    ).fetchdf()
    return {r.listing_id: (float(r.lat), float(r.lng)) for r in df.itertuples() if r.lat == r.lat and r.lng == r.lng}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-exterior", type=float, default=0.35)
    args = ap.parse_args()
    if not ocr_available():
        raise SystemExit(f"Build the OCR tool first: swiftc -O tools/ocr_text.swift -o {OCR_BIN}")
    conn = duckdb.connect(str(ROOT / "data" / "landlord_radar.duckdb"), read_only=True)
    pin = pins(conn)
    model = LocalFrontageVisionModel()
    listings = sorted(p.name for p in CACHE.iterdir() if p.is_dir() and any(p.glob("openrent_photo_*.jpg")))
    if args.limit:
        listings = listings[:args.limit]
    done = set()
    if OUT.exists():
        done = {json.loads(line)["listing_id"] for line in OUT.read_text().splitlines() if line.strip()}
    n_hits = 0
    with OUT.open("a") as fh:
        for k, lid in enumerate(listings, 1):
            if lid in done or lid not in pin:
                continue
            photos = []
            for ph in sorted((CACHE / lid).glob("openrent_photo_*.jpg")):
                try:
                    if model.classify_exterior_photo(Image.open(ph).convert("RGB")).confidence >= args.min_exterior:
                        photos.append(ph)
                except Exception:
                    continue
            readings = read_numbers(photos)
            lat, lng = pin[lid]
            nums = []
            for r in readings:
                cands = doors_near(conn, lat, lng, r["number"])
                nums.append({**r, "doors": cands})
            hit = [n for n in nums if len(n["doors"]) == 1]
            n_hits += bool(hit)
            fh.write(json.dumps({"listing_id": lid, "pin": [lat, lng], "n_photos_read": len(photos),
                                 "numbers": nums}) + "\n")
            fh.flush()
            if k % 25 == 0:
                print(f"  {k}/{len(listings)} listings, {n_hits} with a number matching one door", flush=True)
    print(f"Done: {n_hits} listings with a number matching exactly one door near the pin -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
