#!/usr/bin/env python3
"""Run LocalFrontageVisionModel (CLIP + DINOv2 + OpenCV ORB/RANSAC) + Google Street View
verification across ALL high-priority & likely-illegal alerts in `docs/data.json` with live ETA.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any
import urllib.parse

import pandas as pd
import requests

from landlord_radar.calibration import needs_streetview_check, recalibrate_payload, sanitise_public_payload
from landlord_radar.sv_assets import copy_published_assets, publish_evidence_assets
from landlord_radar.store import connect, upsert_streetview_verifications
from landlord_radar.streetview import (
    LocalFrontageVisionModel,
    verify_listing_via_streetview,
)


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


def _copy_asset(src: Path, *dst_dirs: Path, filename: str) -> str | None:
    if not src.exists() or src.stat().st_size < 256:
        return None
    for d in dst_dirs:
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, d / filename)
    return f"sv_assets/{src.parent.name}/{filename}"


def _build_streetview_url(lat: float | None, lng: float | None, heading: float | None, pitch: float | None) -> str | None:
    if lat is None or lng is None:
        return None
    params = {
        "api": "1",
        "map_action": "pano",
        "viewpoint": f"{lat},{lng}",
    }
    if heading is not None:
        params["heading"] = f"{heading:.2f}"
    if pitch is not None:
        params["pitch"] = f"{pitch:.2f}"
    return f"https://www.google.com/maps/@?{urllib.parse.urlencode(params)}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("docs/data.json"))
    parser.add_argument("--output-public", type=Path, default=Path("../frontend/data.json"))
    parser.add_argument("--db", type=Path, default=Path("data/landlord_radar.duckdb"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/streetview_cache"))
    parser.add_argument("--backend-assets", type=Path, default=Path("docs/sv_assets"))
    parser.add_argument("--frontend-assets", type=Path, default=Path("../frontend/sv_assets"))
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
    parser.add_argument("--ids", nargs="+", default=None,
                        help="Re-run exactly these listing ids (any tier), replacing earlier verdicts")
    args = parser.parse_args()
    if args.ids:
        args.refresh_all = True

    raw_data = json.loads(args.input.read_text(encoding="utf-8"))
    calibrated = recalibrate_payload(raw_data)

    raw_by_id = {str(p["listing_id"]): p for p in raw_data.get("properties") or []}
    targets: list[dict[str, Any]] = []
    catalog = calibrated.get("rule_catalog") or {}
    for p in calibrated.get("properties") or []:
        if args.ids:
            if str(p["listing_id"]) in args.ids:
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
        has_img_on_disk = (args.frontend_assets / lid / "target_sv.jpg").exists()
        # Re-verify if unverified OR if target image missing on disk for non-missing-coverage items
        needs_run = (not sv or not sv.get("status")) if args.only_unverified else (
            args.refresh_all
            or not sv
            or not sv.get("status")
            or (sv.get("status") != "no_streetview_coverage" and not has_img_on_disk)
        )
        if needs_run:
            targets.append(p)
        else:
            # Ensure existing cached assets are copied to both backend and frontend if present in cache
            cache_sub = args.cache_dir / lid
            if cache_sub.exists():
                b_dir = args.backend_assets / lid
                f_dir = args.frontend_assets / lid
                raw_p = raw_by_id.get(lid)
                if raw_p and raw_p.get("sv_verification"):
                    for key, fname in (
                        ("openrent_img_rel", "openrent_exterior.jpg"),
                        ("sv_target_img_rel", "target_sv.jpg"),
                        ("sv_contrast_img_rel", "contrast_sv.jpg"),
                    ):
                        rel = _copy_asset(cache_sub / fname, b_dir, f_dir, filename=fname)
                        if rel:
                            raw_p["sv_verification"][key] = rel
                    publish_evidence_assets(raw_p["sv_verification"], lid, args.cache_dir, args.backend_assets)

    # Highest-confidence alerts first, so --limit N means "the top N".
    targets.sort(key=lambda p: -(p.get("p_calibrated") or 0.0))
    if args.limit and args.limit > 0:
        targets = targets[: args.limit]

    n_total = len(targets)
    if n_total == 0:
        print("All high-priority and likely-illegal properties already have Street View verifications.")
        cal_final = recalibrate_payload(raw_data)
        pub_final = sanitise_public_payload(cal_final)
        args.output_public.write_text(json.dumps(pub_final, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        copy_published_assets(pub_final, args.backend_assets.parent, args.frontend_assets.parent)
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
                upsert_streetview_verifications(conn, [res.to_store_row()])

                cache_sub = args.cache_dir / lid
                b_dir = args.backend_assets / lid
                f_dir = args.frontend_assets / lid
                openrent_rel = _copy_asset(cache_sub / "openrent_exterior.jpg", b_dir, f_dir, filename="openrent_exterior.jpg")
                target_rel = _copy_asset(cache_sub / "target_sv.jpg", b_dir, f_dir, filename="target_sv.jpg")
                contrast_rel = _copy_asset(cache_sub / "contrast_sv.jpg", b_dir, f_dir, filename="contrast_sv.jpg")

                sv_dict = res.to_store_row()
                sv_dict["verified_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
                sv_dict["sv_lat"] = res.openrent_sv_lat
                sv_dict["sv_lng"] = res.openrent_sv_lng
                sv_dict["sv_heading"] = res.openrent_sv_heading
                sv_dict["openrent_img_rel"] = openrent_rel
                sv_dict["sv_target_img_rel"] = target_rel
                sv_dict["sv_contrast_img_rel"] = contrast_rel
                publish_evidence_assets(sv_dict, lid, args.cache_dir, args.backend_assets)

                raw_p["sv_verification"] = sv_dict
                sv_url = _build_streetview_url(res.openrent_sv_lat, res.openrent_sv_lng, res.openrent_sv_heading, res.openrent_sv_pitch)
                if sv_url:
                    raw_p["streetview_url"] = sv_url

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

            if idx % 10 == 0:
                args.input.write_text(json.dumps(raw_data, separators=(",", ":")), encoding="utf-8")

            if args.delay > 0 and idx < n_total:
                time.sleep(args.delay)
    finally:
        session.close()
        conn.close()

    args.input.write_text(json.dumps(raw_data, separators=(",", ":")), encoding="utf-8")
    corpus_counts = None
    cal_final = recalibrate_payload(raw_data, corpus_counts_by_agent=corpus_counts)
    pub_final = sanitise_public_payload(cal_final)
    args.output_public.write_text(json.dumps(pub_final, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    copy_published_assets(pub_final, args.backend_assets.parent, args.frontend_assets.parent)

    total_elapsed = time.perf_counter() - t_start
    print(f"\nCompleted {len(durations)} listing(s) in {_fmt_secs(total_elapsed)} (avg {total_elapsed / max(1, len(durations)):.2f}s/item).")
    print("Status breakdown:", status_counts)
    print(f"Updated backend -> {args.input} and public -> {args.output_public} ({len(pub_final['properties'])} public alerts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
