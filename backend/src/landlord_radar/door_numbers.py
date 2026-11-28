"""House numbers shown in advert photos, matched to doors near the advert's pin.

A landlord's photo often shows the house number: on the door, a plaque, a gate post or
the wheelie bins. Apple's on-device OCR (tools/ocr_text.swift, macOS only) reads text
in the photo and in enlarged tiles of it; a bare number ("97", "12a") that fits a door
on the listing's street close to the pin is strong evidence of which house is let.

Checked by eye on the first 14 adverts this found (data/vision_calibration/
door_number_labels.jsonl): none contradicted the Street View of the door, and seven
were unmistakable matches; the rest had Street View blocked or badly aimed.

Where the OCR tool isn't built (any non-macOS machine), nothing is read and callers
carry on without this evidence.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import duckdb
from PIL import Image

OCR_BIN = Path(__file__).resolve().parents[2] / "data" / "bin" / "ocr_text"
NUMBER_RE = re.compile(r"^\s*(\d{1,4})\s*([A-Za-z])?\s*$")
SEARCH_RADIUS_M = 150.0
MAX_DIST_M = 40.0
MIN_OCR_CONF = 0.5


def _haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    import math

    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def ocr_available() -> bool:
    return OCR_BIN.exists()


def _tiles(img: Image.Image, tmp: Path, stem: str) -> list[Path]:
    out = [tmp / f"{stem}_full.jpg"]
    img.save(out[0], quality=92)
    w, h = img.size
    tw, th = int(w * 0.4), int(h * 0.4)
    for i in range(3):
        for j in range(3):
            x0, y0 = int(i * w * 0.3), int(j * h * 0.3)
            crop = img.crop((x0, y0, min(w, x0 + tw), min(h, y0 + th)))
            crop = crop.resize((int(crop.width * 2.5), int(crop.height * 2.5)), Image.LANCZOS)
            p = tmp / f"{stem}_t{i}{j}.jpg"
            crop.save(p, quality=92)
            out.append(p)
    return out


def read_numbers(photos: list[Path]) -> list[dict[str, Any]]:
    """Bare house numbers read in `photos` (and enlarged tiles of them), strongest first.

    Each: {"number", "suffix", "conf", "photos", "tiles"}. Empty without the OCR tool.
    """
    if not photos or not ocr_available():
        return []
    readings: dict[tuple[int, str], dict[str, Any]] = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        owner: dict[str, Path] = {}
        for ph in photos:
            try:
                img = Image.open(ph).convert("RGB")
            except Exception:
                continue
            for t in _tiles(img, tmp, ph.stem):
                owner[str(t)] = ph
        if not owner:
            return []
        res = subprocess.run([str(OCR_BIN)], input="\n".join(owner), capture_output=True, text=True, timeout=600)
        for line in res.stdout.splitlines():
            d = json.loads(line)
            ph = owner.get(d["path"])
            for t in d.get("texts", []):
                m = NUMBER_RE.match(t["text"])
                if not m or float(t["conf"]) < MIN_OCR_CONF or int(m.group(1)) == 0:
                    continue
                key = (int(m.group(1)), (m.group(2) or "").lower())
                r = readings.setdefault(key, {"number": key[0], "suffix": key[1], "conf": 0.0, "photos": [], "tiles": 0})
                r["conf"] = max(r["conf"], float(t["conf"]))
                r["tiles"] += 1
                if ph is not None and ph.name not in r["photos"]:
                    r["photos"].append(ph.name)
    return sorted(readings.values(), key=lambda r: (-r["conf"], -r["tiles"]))


def doors_near(conn: duckdb.DuckDBPyConnection, lat: float, lng: float, number: int,
               radius_m: float = SEARCH_RADIUS_M) -> list[dict[str, Any]]:
    """Located EPC doors with this number within `radius_m` of the pin, nearest first, one per building."""
    d = 0.0025
    df = conn.execute(
        """
        SELECT e.uprn, any_value(e.street_key) AS street_key, any_value(e.postcode_outward) AS outward,
               max_by(e.address_raw, coalesce(e.lodgement_date, DATE '1970-01-01')) AS address,
               any_value(coalesce(e.number_suffix, '')) AS suffix, any_value(u.lat) AS lat, any_value(u.lng) AS lng
        FROM epc_records e JOIN uprn_points u USING (uprn)
        WHERE e.primary_number = ? AND u.lat BETWEEN ? AND ? AND u.lng BETWEEN ? AND ?
        GROUP BY e.uprn
        """,
        [number, lat - d, lat + d, lng - 2 * d, lng + 2 * d],
    ).fetchdf()
    out = []
    for r in df.to_dict("records"):
        dist = _haversine_m(lat, lng, float(r["lat"]), float(r["lng"]))
        if dist <= radius_m:
            out.append({**r, "dist_m": round(dist, 1)})
    seen, uniq = set(), []
    for r in sorted(out, key=lambda r: r["dist_m"]):
        key = (r["street_key"], str(r["suffix"]).lower())
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    return uniq


def pick_door(readings: list[dict[str, Any]], doors_by_number: dict[int, list[dict[str, Any]]],
              street_key: str | None) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """The single (reading, door) the advert supports, or None.

    A door qualifies when it is within MAX_DIST_M of the pin and on the listing's street,
    or is the only door with that number in the search radius (listings that give only
    a locality). Two different numbers qualifying (a photo showing a neighbour's door
    too) is ambiguous: None.
    """
    choices = []
    for r in readings:
        doors = doors_by_number.get(r["number"]) or []
        close = [d for d in doors if d["dist_m"] <= MAX_DIST_M]
        same = [d for d in close if street_key and d["street_key"] == street_key]
        if same:
            choices.append((r, same[0]))
        elif len(doors) == 1 and close:
            choices.append((r, close[0]))
    if len({r["number"] for r, _ in choices}) != 1:
        return None
    return min(choices, key=lambda c: c[1]["dist_m"])
