#!/usr/bin/env python3
"""Turn house numbers read from advert photos into labelled matching examples.

    uv run python scripts/door_number_labels.py

Reads data/vision_calibration/door_number_hits.jsonl (harvest_door_numbers.py) and
keeps a listing when exactly one number read from its photos fits a door that is

* on the listing's own street (same street key), or the only door with that number
  within 150 m when the listing gives only a locality, and
* within 40 m of the advert's pin.

Several qualifying numbers in one advert (a photo showing neighbours' doors too) is
too ambiguous and is skipped. For each kept listing the door and up to three houses
either side on the same side of the street are viewed on Street View, scored with the
hand-weighted matcher, and saved, so the example can be checked by eye and used to
test or train matchers. Writes data/vision_calibration/door_number_labels.jsonl in
the same shape as real_advert_labels.jsonl (verdict "match", label = the door read),
with the photo the number was read in as the advert photo.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import duckdb
import requests
from PIL import Image

from landlord_radar.door_numbers import pick_door
from landlord_radar.streetview import (
    CandidateSeed,
    LocalFrontageVisionModel,
    StreetViewPanoGraph,
    fetch_streetview_pano_graph,
    seeded_candidate_houses,
    sweep_street_houses,
)

ROOT = Path(__file__).resolve().parent.parent
HITS = ROOT / "data" / "vision_calibration" / "door_number_hits.jsonl"
OUT = ROOT / "data" / "vision_calibration" / "door_number_labels.jsonl"
CACHE = ROOT / "data" / "streetview_cache"


def pick(row: dict, street_key: str | None) -> tuple[dict, dict] | None:
    """The single (number reading, door) the advert supports (door_numbers.pick_door)."""
    return pick_door(row["numbers"], {n["number"]: n["doors"] for n in row["numbers"]}, street_key)


def main() -> int:
    conn = duckdb.connect(str(ROOT / "data" / "landlord_radar.duckdb"), read_only=True)
    street = {r[0]: r[1] for r in conn.execute(
        "SELECT listing_id, max_by(street_key, seen) FROM listings GROUP BY 1").fetchall()}
    model = LocalFrontageVisionModel()
    http = requests.Session()
    http.headers.update({"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Chrome/128.0.0.0 Safari/537.36"})
    out = []
    for line in HITS.read_text().splitlines():
        row = json.loads(line)
        got = pick(row, street.get(row["listing_id"]))
        if got is None:
            continue
        n, door = got
        lid = row["listing_id"]
        d = CACHE / lid
        photo = d / n["photos"][0]
        lat, lng = float(door["lat"]), float(door["lng"])
        g = fetch_streetview_pano_graph(lat, lng, client=http)
        if g is None:
            print(f"  {lid}: no Street View near {door['address']}")
            continue
        number = int(n["number"])
        seed = CandidateSeed("door_number", door["street_key"], door["outward"], number, str(door["uprn"]))
        houses = seeded_candidate_houses(conn, [seed], pin_lat=lat, pin_lng=lng)
        cache = d / "door_number"
        cache.mkdir(exist_ok=True)
        img = Image.open(photo).convert("RGB")
        views = sweep_street_houses(g, houses, openrent_exterior_image=img, pitch_deg=0.0, vision_model=model,
                                    cache_dir=cache, client=http)
        label = [v for v in views if v.door == number]
        if len(views) < 2 or not label:
            print(f"  {lid}: only {len(views)} houses viewed around {door['address']}")
            continue
        # Same layout as the sweep's files, so evaluate_real_adverts.py can read it.
        for v in views:
            shutil.copy(v.image_path, d / f"door_number_house_{v.uprn}.jpg")
        out.append({
            "listing_id": lid, "verdict": "match", "confidence": "high",
            "reason": f"Advert photo {photo.name} shows the number {n['number']}{n['suffix']} (OCR); "
                      f"{door['address']} is {door['dist_m']} m from the pin on the listing's street.",
            "advert_photo": photo.name, "view_prefix": "door_number_house_",
            "label_uprns": [v.uprn for v in label], "label_doors": [number],
            "candidates": [{"letter": chr(65 + i), "uprn": v.uprn, "door": v.door, "address": v.address}
                           for i, v in enumerate(sorted(views, key=lambda v: v.door or 0))],
            "labelled_by": "house number read from the advert's own photo (Apple Vision OCR), matched to the EPC "
                           "door on the listing's street nearest the pin, 2026-11-28",
        })
        print(f"  {lid}: {door['address']} with {len(views)} houses viewed", flush=True)
    OUT.write_text("".join(json.dumps(x) + "\n" for x in out))
    print(f"{len(out)} labelled listings -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
