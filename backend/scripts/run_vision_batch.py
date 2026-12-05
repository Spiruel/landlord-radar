#!/usr/bin/env python3
"""Run LocalFrontageVisionModel (CLIP + DINOv2 + OpenCV ORB/RANSAC) + Google Street View
verification across ALL high-priority & likely-illegal alerts with live ETA.

Targets are chosen from the payload as built from the store, each verdict is written to
the store as it lands, and the run ends by re-exporting the site from the store
(webapp.publish_site_from_store, the same path as scripts/rebuild_site.py), so the
public data never depends on an earlier docs/data.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
import sys
import time
from typing import Any

import pandas as pd
import requests

from landlord_radar.calibration import needs_streetview_check, recalibrate_payload
from landlord_radar.store import connect, upsert_streetview_verifications
from landlord_radar.streetview import (
    LocalFrontageVisionModel,
    verify_listing_via_streetview,
)
from landlord_radar.webapp import build_site_payload, publish_site_from_store


def _fmt_secs(secs: float) -> str:
    s = max(0, int(round(secs)))
    m, rem = divmod(s, 60)
    return f"{m}m{rem:02d}s"


def _ensure_listing_in_db(conn: Any, prop: dict[str, Any]) -> None:
    lid = str(prop["listing_id"])
    row = conn.execute("SELECT COUNT(*) FROM listings WHERE listing_id = ?", [lid]).fetchone()
    if row and row[0] > 0:
        return
    conn.execute(
        """
        INSERT INTO listings (
            listing_id, url, address_raw, street_key, postcode_outward,
            bedrooms, rent_pcm, agent_name, lat, lng, seen
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            lid,
            prop.get("url") or f"https://www.openrent.co.uk/{lid.replace('openrent-', '')}",
            prop.get("address") or prop.get("determined_address") or "",
            prop.get("street_key") or "",
            prop.get("postcode_outward") or "",
            prop.get("bedrooms"),
            prop.get("rent_pcm"),
            prop.get("agent_name"),
            prop.get("lat"),
            prop.get("lng"),
            dt.datetime.now(dt.timezone.utc),
        ],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"),
                        help="Where the re-export writes the raw payload (data.json) and its photos")
    parser.add_argument("--output-public", type=Path, default=Path("docs/public.json"),
                        help="The whole public payload in one file, for audits and scripts (not served)")
    parser.add_argument("--site-dir", type=Path, default=Path("../frontend"),
                        help="The site: gets the static API in api/v1/ and the photos it refers to")
    parser.add_argument("--db", type=Path, default=Path("data/landlord_radar.duckdb"))
    parser.add_argument("--scraper-db", type=Path, default=Path("openrent_hmo_scraper/hmo_properties.db"),
                        help="OpenRent scraper DB for the Shadow HMO model scores (skipped if missing)")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/streetview_cache"))
    parser.add_argument("--delay", type=float, default=0.35)
    parser.add_argument("--limit", type=int, default=0, help="0 = process all high-priority & likely-illegal")
    parser.add_argument("--refresh-all", action="store_true", help="Re-run even if already verified with assets")
    parser.add_argument("--unsettled-addresses", action="store_true",
                        help="Target every listing (any tier) with an address-dependent finding whose address isn't "
                             "settled (street has compliant alternatives, or only a map pin) and that has never had "
                             "a Street View check. A confirmed match locks the address; a compliant door clears it.")
    parser.add_argument("--refine-unsettled", action="store_true",
                        help="Target listings (any tier) whose address still matters and whose earlier Street View "
                             "check found no match (ruled out, look-alike, or no outside photo). Re-runs them with "
                             "the whole advert gallery and a sweep along the street.")
    parser.add_argument("--rerun-exterior", action="store_true",
                        help="Re-run every listing (any tier) whose earlier check had an outside photo, so its "
                             "verdict uses the current calibrated rules.")
    parser.add_argument("--street-sweep", action="store_true",
                        help="If the advert photo doesn't match the first suggested house, compare it with every "
                             "frontage along the street and accept a clear winner that has a door number.")
    parser.add_argument("--max-gallery-photos", type=int, default=20,
                        help="Exterior shots are often last in the gallery")
    parser.add_argument("--only-unverified", action="store_true",
                        help="Only listings with no Street View verification at all (ignore missing-asset re-runs)")
    parser.add_argument("--all-flagged", action="store_true",
                        help="Target every flagged property (any tier, published or held back) that has never "
                             "had a Street View check.")
    parser.add_argument("--ids", nargs="+", default=None,
                        help="Re-run exactly these listing ids (any tier), replacing earlier verdicts")
    args = parser.parse_args()
    if args.ids:
        args.refresh_all = True

    scraper_db = args.scraper_db if args.scraper_db.exists() else None
    raw_data = build_site_payload(args.db, scraper_db=scraper_db)
    calibrated = recalibrate_payload(raw_data)

    def publish() -> dict[str, Any]:
        return publish_site_from_store(
            args.db, args.docs_dir, args.output_public, site_dir=args.site_dir,
            streetview_cache_dir=args.cache_dir, scraper_db=scraper_db,
        )

    raw_by_id = {str(p["listing_id"]): p for p in raw_data.get("properties") or []}
    targets: list[dict[str, Any]] = []
    catalog = calibrated.get("rule_catalog") or {}
    for p in calibrated.get("properties") or []:
        if args.ids:
            if str(p["listing_id"]) in args.ids:
                targets.append(p)
            continue
        if args.all_flagged:
            if p.get("calibrated_flags") and not (p.get("sv_verification") or {}).get("status"):
                targets.append(p)
            continue
        if args.rerun_exterior:
            if (p.get("sv_verification") or {}).get("has_exterior_photo"):
                targets.append(p)
            continue
        if args.refine_unsettled:
            sv = p.get("sv_verification") or {}
            address_matters = p.get("street_alternative_status") not in ("stronger_match", "exempt_sv_confirmed")
            has_address_finding = any(
                f.get("status") != "paused" and (catalog.get(f.get("kind")) or {}).get("scope") in ("licence", "door")
                for f in p.get("calibrated_flags") or []
            )
            if address_matters and has_address_finding and sv.get("status") in (
                "refuted_wrong_uprn", "ambiguous_terrace", "ray_confirmed_no_exterior_photo"
            ):
                targets.append(p)
            continue
        if args.unsettled_addresses:
            if needs_streetview_check(p):
                targets.append(p)
            continue
        if p.get("verdict_tier") not in ("definitely_illegal", "likely_illegal", "high_priority"):
            continue
        lid = str(p["listing_id"])
        sv = p.get("sv_verification") or {}
        has_img_on_disk = (args.cache_dir / lid / "target_sv.jpg").exists()
        # Re-verify if unverified OR if target image missing from the cache for non-missing-coverage items
        needs_run = (not sv or not sv.get("status")) if args.only_unverified else (
            args.refresh_all
            or not sv
            or not sv.get("status")
            or (sv.get("status") != "no_streetview_coverage" and not has_img_on_disk)
        )
        if needs_run:
            targets.append(p)

    # Highest-confidence alerts first, so --limit N means "the top N".
    targets.sort(key=lambda p: -(p.get("p_calibrated") or 0.0))
    if args.limit and args.limit > 0:
        targets = targets[: args.limit]

    n_total = len(targets)
    if n_total == 0:
        print("All high-priority and likely-illegal properties already have Street View verifications.")
        publish()
        return 0

    est_per_item = 5.5
    print(
        f"Running Street View + LocalFrontageVisionModel (CLIP + DINOv2 + ORB) on {n_total} listings\n"
        f"Initial estimate: ~{est_per_item:.1f}s/listing -> ETA {_fmt_secs(n_total * est_per_item)}",
        flush=True,
    )

    conn = connect(args.db)
    print("Loading LocalFrontageVisionModel weights (CLIP + DINOv2)...", flush=True)
    vision_model = LocalFrontageVisionModel()

    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        )
    })

    t_start = time.perf_counter()
    durations: list[float] = []
    status_counts: dict[str, int] = {}

    try:
        for idx, cal_p in enumerate(targets, 1):
            lid = str(cal_p["listing_id"])
            raw_p = raw_by_id.get(lid, cal_p)
            t_item = time.perf_counter()
            try:
                _ensure_listing_in_db(conn, raw_p)
                res = verify_listing_via_streetview(
                    conn,
                    listing_id=lid,
                    p_identity_before=float(cal_p.get("top_p_identity") or 0.55),
                    cache_root=args.cache_dir,
                    vision_model=vision_model,
                    client=session,
                    force_refresh=args.refresh_all,
                    max_gallery_photos=args.max_gallery_photos,
                    street_sweep=args.street_sweep,
                )
                # The store is the record: the closing re-export publishes this verdict,
                # its photos (from the cache) and its Street View link.
                upsert_streetview_verifications(conn, [res.to_store_row()])

                st = res.status
                status_counts[st] = status_counts.get(st, 0) + 1
                s_str = f"{res.target_similarity:.2f}" if res.target_similarity is not None else "n/a"
                m_str = f"{res.contrast_margin:+.2f}" if res.contrast_margin is not None else "n/a"
                summary_line = f"{st} (ext={res.has_exterior_photo}, S={s_str}, margin={m_str})"
            except Exception as exc:
                status_counts["error"] = status_counts.get("error", 0) + 1
                summary_line = f"ERROR: {exc}"

            dt_item = time.perf_counter() - t_item
            durations.append(dt_item)
            elapsed = time.perf_counter() - t_start
            avg = elapsed / len(durations)
            eta = max(0.0, (n_total - idx) * avg)
            print(
                f"[{idx}/{n_total}] {lid} -> {summary_line} | "
                f"elapsed {_fmt_secs(elapsed)} | avg {avg:.1f}s/item | ETA {_fmt_secs(eta)}",
                flush=True,
            )

            if args.delay > 0 and idx < n_total:
                time.sleep(args.delay)
    finally:
        session.close()
        conn.close()

    pub_final = publish()

    total_elapsed = time.perf_counter() - t_start
    print(f"\nCompleted {len(durations)} listing(s) in {_fmt_secs(total_elapsed)} (avg {total_elapsed / max(1, len(durations)):.2f}s/item).")
    print("Status breakdown:", status_counts)
    print(f"Re-exported from {args.db} -> {args.docs_dir} and public -> {args.output_public} ({len(pub_final['properties'])} public alerts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
