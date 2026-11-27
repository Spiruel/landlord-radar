#!/usr/bin/env python3
"""Blind, self-supervised test of the Street View frontage matcher.

For each trial a random house (an EPC record with a UPRN point and a door number)
is the hidden target:

* label image  - Street View of the target from the nearest panorama, aimed at it;
* query image  - the stand-in for the advert photo: the same house from a
                 *different* panorama a few metres along the street, with random
                 heading, pitch and field-of-view offsets;
* negatives    - other houses on the same street and side (same postcode district
                 and street key, different door), each aimed at from its nearest
                 panorama; the nearest doors are the hardest look-alikes.

The matcher only sees the query and the candidate images. We record whether it
ranks the target first, and every component score, so thresholds and weights can
be calibrated against known answers. A wrong-house trial is simulated too: the
nearest negative plays the "suggested house" and the remaining negatives the
comparison houses, so false confirmations can be counted.

    uv run python scripts/calibrate_frontage_vision.py --trials 80 --seed 7

Writes data/vision_calibration/trials.jsonl (one line per trial, appended).
Run analyse_frontage_calibration.py afterwards for the report.

Caveat: query and label come from Street View, often the same capture run, so
lighting and season match more often than with a landlord's own photo. Treat the
results as an upper bound on real-world recovery; false-confirmation rates on
look-alike neighbours are the more transferable number.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import random
import time

import duckdb
import requests

from landlord_radar.streetview import (
    LocalFrontageVisionModel,
    _compass_bearing_deg,
    _haversine_m,
    fetch_streetview_pano_graph,
    fetch_streetview_perspective,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "vision_calibration"


def sample_targets(conn: duckdb.DuckDBPyConnection, n: int, seed: int) -> list[dict]:
    """Random numbered houses that have at least 4 numbered same-side neighbours within 80 m."""
    rows = conn.execute(
        """
        WITH houses AS (
            SELECT e.uprn, e.street_key, e.postcode_outward, e.primary_number,
                   max_by(e.address_raw, e.lodgement_date) AS address, any_value(u.lat) AS lat, any_value(u.lng) AS lng
            FROM epc_records e JOIN uprn_points u USING (uprn)
            WHERE e.primary_number IS NOT NULL AND e.street_key IS NOT NULL AND e.street_key <> ''
              AND (e.sub_building IS NULL OR e.sub_building = '')
              AND lower(coalesce(e.property_type, '')) IN ('house', 'bungalow', 'maisonette')
            GROUP BY ALL
        )
        SELECT * FROM houses USING SAMPLE reservoir(4000 ROWS) REPEATABLE (%d)
        """ % seed
    ).fetchdf().to_dict("records")
    rng = random.Random(seed)
    rng.shuffle(rows)
    picked: list[dict] = []
    seen_streets: set[tuple[str, str]] = set()
    for r in rows:
        key = (r["street_key"], r["postcode_outward"])
        if key in seen_streets:
            continue
        nbrs = conn.execute(
            """
            SELECT e.uprn, e.primary_number, max_by(e.address_raw, e.lodgement_date) AS address,
                   any_value(u.lat) AS lat, any_value(u.lng) AS lng
            FROM epc_records e JOIN uprn_points u USING (uprn)
            WHERE e.street_key = ? AND e.postcode_outward = ? AND e.primary_number IS NOT NULL
              AND e.primary_number <> ? AND e.primary_number % 2 = ? % 2
              AND (e.sub_building IS NULL OR e.sub_building = '')
            GROUP BY e.uprn, e.primary_number
            """,
            [r["street_key"], r["postcode_outward"], int(r["primary_number"]), int(r["primary_number"])],
        ).fetchdf().to_dict("records")
        nbrs = [x for x in nbrs if 8.0 <= _haversine_m(r["lat"], r["lng"], x["lat"], x["lng"]) <= 80.0]
        if len(nbrs) < 4:
            continue
        nbrs.sort(key=lambda x: abs(int(x["primary_number"]) - int(r["primary_number"])))
        r["neighbours"] = nbrs[:6]
        picked.append(r)
        seen_streets.add(key)
        if len(picked) >= n:
            break
    return picked


def breakdown_dict(b) -> dict:
    return dataclasses.asdict(b)


def run_trial(t: dict, *, model: LocalFrontageVisionModel, http: requests.Session, rng: random.Random, cache: pathlib.Path) -> dict | None:
    g0 = fetch_streetview_pano_graph(t["lat"], t["lng"], client=http)
    if g0 is None or not g0.neighbors:
        return {"status": "no_pano_graph"}
    d0 = _haversine_m(g0.lat, g0.lng, t["lat"], t["lng"])
    if d0 > 35.0:
        return {"status": "pano_too_far", "pano_dist_m": round(d0, 1)}
    tdir = cache / t["uprn"]
    tdir.mkdir(parents=True, exist_ok=True)

    label = fetch_streetview_perspective(
        g0.panoid, heading_deg=_compass_bearing_deg(g0.lat, g0.lng, t["lat"], t["lng"]) + rng.uniform(-4, 4),
        pitch_deg=rng.uniform(0, 5), save_path=tdir / "label.jpg", client=http,
    )
    q_panos = [n for n in g0.neighbors if 5.0 <= n.distance_m <= 22.0]
    if label is None or not q_panos:
        return {"status": "no_label_or_query_pano"}
    qp = rng.choice(q_panos)
    q_fov = rng.uniform(55, 85)
    query = fetch_streetview_perspective(
        qp.panoid, heading_deg=_compass_bearing_deg(qp.lat, qp.lng, t["lat"], t["lng"]) + rng.uniform(-10, 10),
        pitch_deg=rng.uniform(-2, 8), fov_deg=q_fov, save_path=tdir / "query.jpg", client=http,
    )
    if query is None:
        return {"status": "no_query_image"}

    negs = []
    for i, nb in enumerate(t["neighbours"]):
        ng = fetch_streetview_pano_graph(nb["lat"], nb["lng"], radius_m=25.0, client=http)
        if ng is None:
            continue
        img = fetch_streetview_perspective(
            ng.panoid, heading_deg=_compass_bearing_deg(ng.lat, ng.lng, nb["lat"], nb["lng"]) + rng.uniform(-4, 4),
            pitch_deg=rng.uniform(0, 5), save_path=tdir / f"neg_{i}.jpg", client=http,
        )
        if img is None:
            continue
        b = model.compare_frontages(query, img)
        # The pipeline picks its comparison house by how *different* it looks from the
        # suggested house, so keep that score too to replay the pipeline's choice.
        sim_to_label = model.compare_frontages(label, img).total_similarity
        negs.append({
            "sim_to_label": sim_to_label,
            "door": int(nb["primary_number"]), "door_gap": abs(int(nb["primary_number"]) - int(t["primary_number"])),
            "dist_m": round(_haversine_m(t["lat"], t["lng"], nb["lat"], nb["lng"]), 1),
            "same_pano_as_label": ng.panoid == g0.panoid, **breakdown_dict(b),
        })
    if len(negs) < 2:
        return {"status": "too_few_negatives"}
    pos = breakdown_dict(model.compare_frontages(query, label))
    return {
        "status": "ok", "uprn": t["uprn"], "address": t["address"], "street_key": t["street_key"],
        "postcode_outward": t["postcode_outward"], "door": int(t["primary_number"]),
        "label_pano_dist_m": round(d0, 1), "query_pano_offset_m": round(qp.distance_m, 1), "query_fov": round(q_fov, 1),
        "positive": pos, "negatives": negs,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=pathlib.Path, default=ROOT / "data" / "landlord_radar.duckdb")
    ap.add_argument("--trials", type=int, default=80)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--delay", type=float, default=0.3)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "images"
    conn = duckdb.connect(str(args.store), read_only=True)
    try:
        targets = sample_targets(conn, args.trials * 2, args.seed)  # spare targets for ones without coverage
    finally:
        conn.close()
    print(f"Sampled {len(targets)} candidate target houses", flush=True)

    model = LocalFrontageVisionModel()
    rng = random.Random(args.seed)
    http = requests.Session()
    http.headers.update({"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/128.0.0.0 Safari/537.36"})
    ok = 0
    t0 = time.perf_counter()
    with (OUT / "trials.jsonl").open("a", encoding="utf-8") as fh:
        for i, t in enumerate(targets, 1):
            if ok >= args.trials:
                break
            try:
                res = run_trial(t, model=model, http=http, rng=rng, cache=cache)
            except Exception as exc:  # one bad street shouldn't end the run
                res = {"status": f"error: {exc}"}
            res = {"seed": args.seed, **(res or {})}
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            if res.get("status") == "ok":
                ok += 1
                best_neg = max(n["total_similarity"] for n in res["negatives"])
                verdict = "RECOVERED" if res["positive"]["total_similarity"] > best_neg else "missed"
                print(f"[{ok}/{args.trials}] {res['address']}: target S={res['positive']['total_similarity']:.3f} "
                      f"vs best neighbour {best_neg:.3f} -> {verdict} | {time.perf_counter() - t0:.0f}s", flush=True)
            else:
                print(f"  skip {t.get('address')}: {res.get('status')}", flush=True)
            time.sleep(args.delay)
    http.close()
    print(f"Done: {ok} completed trials -> {OUT / 'trials.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
