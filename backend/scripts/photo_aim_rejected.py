"""REJECTED (4 Dec 2026), kept as the record of a negative result: not used in the pipeline.

Idea: re-aim the camera ray at the part of the advert's own Street View panorama that the
advert photo matches, instead of OpenRent's stored heading. Prompted by 52 Toppham Drive
(openrent-3062509), where the stored heading pointed at the semi next door (54).

Method: three 90-degree views of the advert's panorama (heading -90, 0, +90), SIFT
keypoints matched to the advert's exterior photo (ratio 0.75), RANSAC homography; the
advert photo's centre is projected into the best view (most inliers) to give a heading,
and raycast_uprn_candidates names the building on that heading.

Result on the 39 labelled adverts with a known house (real_advert_labels.jsonl):

    ray lands on the right house          of 39
    stored verdict (full pipeline+sweep)   20
    ray on OpenRent's stored heading       12
    ray re-aimed by the photo match         9

Toppham and a few others were fixed, but more that the plain heading got right were
lost, some with very strong matches (172 and 287 inliers). Restricting to strong matches
doesn't rescue it (in a first run, >=30 inliers: 4 right against 7). An advert framed on a house isn't
centred on it, the homography of a 3D street is only rough, and a few degrees moves the
ray a whole terraced house; small aim errors matter more than the stored heading's.
Toppham itself still wouldn't confirm: 52 scores 0.64 against 54's 0.63 from the 2026
panorama. Under invariant 9 the ray only directs the search anyway, and the sweep
already views 52.

    uv run python scripts/photo_aim_rejected.py   # network: Street View; ~4 min
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image

from landlord_radar.store import connect
from landlord_radar.streetview import (
    fetch_streetview_pano_graph,
    fetch_streetview_perspective,
    raycast_uprn_candidates,
)

LABELS = Path("data/vision_calibration/real_advert_labels.jsonl")
CACHE = Path("data/streetview_cache")


def photo_aim_heading(advert: Image.Image, panoid: str, heading: float, cache: Path,
                      http: requests.Session) -> tuple[int, float] | None:
    """(inliers, heading) of the advert photo's centre in its own panorama, or None."""
    sift = cv2.SIFT_create(4000)
    kpa, da = sift.detectAndCompute(np.asarray(advert.convert("L")), None)
    if da is None:
        return None
    best: tuple[int, float] | None = None
    for off in (-90, 0, 90):
        h0 = (heading + off) % 360
        im = fetch_streetview_perspective(panoid, heading_deg=h0, fov_deg=90.0, width=1024, height=768,
                                          save_path=cache / f"photo_aim_{panoid}_{off}.jpg", client=http)
        if im is None:
            continue
        w = im.size[0]  # the size Google returns, not the size asked for
        kpb, db = sift.detectAndCompute(np.asarray(im.convert("L")), None)
        if db is None:
            continue
        pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        if len(good) < 8:
            continue
        pa = np.float32([kpa[m.queryIdx].pt for m in good])
        pb = np.float32([kpb[m.trainIdx].pt for m in good])
        hom, mask = cv2.findHomography(pa, pb, cv2.RANSAC, 8.0)
        if hom is None:
            continue
        x = cv2.perspectiveTransform(np.float32([[[advert.width / 2, advert.height / 2]]]), hom)[0][0][0]
        if not 0 <= x <= w:
            continue
        focal = (w / 2) / math.tan(math.radians(45.0))
        aimed = (h0 + math.degrees(math.atan((x - w / 2) / focal))) % 360
        if best is None or int(mask.sum()) > best[0]:
            best = (int(mask.sum()), aimed)
    return best


def main() -> int:
    conn = connect(Path("data/landlord_radar.duckdb"))
    http = requests.Session()
    labels = [json.loads(line) for line in LABELS.open()]
    counts = {"stored": 0, "plain": 0, "aimed": 0, "n": 0}
    for lab in labels:
        if lab.get("verdict") != "match" or not lab.get("label_uprns"):
            continue
        lid, truth = lab["listing_id"], set(lab["label_uprns"])
        row = conn.execute(
            "SELECT openrent_sv_lat, openrent_sv_lng, openrent_sv_heading, ray_confirmed_uprn "
            "FROM streetview_verifications WHERE listing_id = ?", [lid]).fetchone()
        ext = CACHE / lid / "openrent_exterior.jpg"
        if not row or row[2] is None or not ext.exists():
            continue
        lat, lng, heading, stored = row
        graph = fetch_streetview_pano_graph(lat, lng, client=http)
        if graph is None:
            continue

        def hit(h: float) -> str | None:
            rays = raycast_uprn_candidates(conn, sv_lat=graph.lat, sv_lng=graph.lng, sv_heading_deg=h,
                                           pin_lat=lat, pin_lng=lng)
            return rays[0].uprn if rays else None

        aim = photo_aim_heading(Image.open(ext).convert("RGB"), graph.panoid, heading, CACHE / lid, http)
        counts["n"] += 1
        counts["stored"] += stored in truth
        counts["plain"] += hit(heading) in truth
        counts["aimed"] += aim is not None and hit(aim[1]) in truth
        print(lid, aim, flush=True)
    print(counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
