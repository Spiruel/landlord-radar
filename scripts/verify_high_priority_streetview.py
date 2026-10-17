#!/usr/bin/env python3
"""Run on-demand Street View & OpenRent frontage verification on high-priority
flagged properties (or a specific `--listing-id` list) and persist results to
`data/landlord_radar.duckdb`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from landlord_radar.store import connect, upsert_streetview_verifications
from landlord_radar.streetview import (
    LocalFrontageVisionModel,
    verify_high_priority_candidates,
    verify_listing_via_streetview,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/landlord_radar.duckdb"),
        help="Path to DuckDB store (default: data/landlord_radar.duckdb)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=12,
        help="Maximum number of high-priority listings to verify (default: 12)",
    )
    parser.add_argument(
        "--min-p-joint",
        type=float,
        default=0.45,
        help="Minimum p_joint threshold for high-priority gating (default: 0.45)",
    )
    parser.add_argument(
        "--listing-id",
        action="append",
        default=[],
        help="Specific listing_id(s) to verify explicitly (can be repeated)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/streetview_cache"),
        help="Directory to cache Street View & OpenRent images (default: data/streetview_cache)",
    )
    args = parser.parse_args()

    conn = connect(args.db)
    try:
        if args.listing_id:
            vision_model = LocalFrontageVisionModel()
            results = []
            for lid in args.listing_id:
                res = verify_listing_via_streetview(
                    conn,
                    listing_id=lid,
                    cache_root=args.cache_dir,
                    vision_model=vision_model,
                )
                results.append(res)
            upsert_streetview_verifications(conn, [r.to_store_row() for r in results])
        else:
            results = verify_high_priority_candidates(
                conn,
                limit=args.limit,
                min_p_joint=args.min_p_joint,
                cache_root=args.cache_dir,
                persist=True,
            )

        print(f"Verified {len(results)} high-priority listing(s) via Street View + LocalVision:\n")
        for r in results:
            print(
                f"  [{r.listing_id}] status={r.status} | "
                f"sv_addr='{r.sv_reverse_address or '—'}' (door={r.inferred_door_number}) | "
                f"ray_uprn={r.ray_confirmed_uprn} (lat_off={r.ray_lateral_offset_m}m, fwd={r.ray_forward_dist_m}m) | "
                f"ext_photo={r.has_exterior_photo} (S_target={r.target_similarity}, "
                f"S_contrast={r.contrast_similarity}, margin={r.contrast_margin}) | "
                f"p_id: {r.p_identity_before:.2f} -> {r.p_identity_after:.2f}"
            )
            print(f"      {r.evidence_summary}\n")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
