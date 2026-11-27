#!/usr/bin/env python3
"""Reprocess existing Street View sightlines with the updated road-perpendicular
camera heading algorithm, and run Street View + LocalVision verification for all
high-priority flagged properties that need extra building identity confirmation.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
import re
import shutil
import subprocess
import sys

import duckdb
import pandas as pd
import requests

from landlord_radar.store import (
    connect,
    list_pipeline_runs,
    property_rollup,
    upsert_streetview_verifications,
)
from landlord_radar.streetview import (
    LocalFrontageVisionModel,
    needs_streetview_confirmation,
    verify_listing_via_streetview,
)
from landlord_radar.webapp import export_static_site


_CLOSER_UPRN_EVIDENCE_RE = re.compile(
    r"closer than EPC-matched UPRN|nearest overall UPRN is ([0-9.]+)m",
    re.IGNORECASE,
)


def gather_target_listings(conn: duckdb.DuckDBPyConnection, *, max_total: int = 40) -> list[str]:
    """Gather listings to verify:
    1. Any existing rows in `streetview_verifications` verified before today
       (to reprocess sights with the perpendicular look-away-from-road algorithm).
    2. All strong-severity flagged properties that need Street View confirmation.
    3. Top review-severity properties with high p_joint that need Street View confirmation.
    """
    # 1. Existing rows in streetview_verifications to reprocess with perpendicular headings
    existing_df = conn.execute(
        "SELECT listing_id, verified_at FROM streetview_verifications"
    ).fetchdf()
    reprocess_lids = [
        str(r["listing_id"])
        for r in existing_df.to_dict("records")
    ]

    # 2. Strong and high review properties from the latest pipeline run
    runs_df = list_pipeline_runs(conn)
    if runs_df.empty:
        return reprocess_lids

    base_run = str(runs_df.iloc[0]["base_run_id"])
    run_ids_df = conn.execute(
        "SELECT DISTINCT run_id FROM flags WHERE run_id = ? OR run_id LIKE ?",
        [base_run, f"{base_run}-%"],
    ).fetchdf()
    run_ids = [str(r) for r in run_ids_df["run_id"].tolist()] or [base_run]

    rollup = property_rollup(
        conn,
        run_ids=run_ids,
        min_score=0.45,
        top_n=500,
        min_severity="review",
    )

    pnum_df = conn.execute(
        "SELECT listing_id, max_by(primary_number, seen) AS primary_number FROM listings GROUP BY listing_id"
    ).fetchdf()
    pnum_by_id = {
        str(r["listing_id"]): (int(r["primary_number"]) if pd.notna(r["primary_number"]) else None)
        for r in pnum_df.to_dict("records")
    }

    strong_candidates: list[tuple[str, float]] = []
    review_candidates: list[tuple[str, float]] = []

    for row in rollup.to_dict("records"):
        lid = str(row["listing_id"])
        reasons_str = str(row.get("reasons") or "")
        has_building_flag = any(
            k in reasons_str
            for k in (
                "mees_breach",
                "room_count_inflation",
                "no_licence_mandatory",
                "no_licence_additional",
                "no_licence_selective",
            )
        )
        if not has_building_flag:
            continue

        p_jt = float(row.get("max_p_joint") or 0.0)
        p_id = float(row.get("top_p_identity") or 0.55) if pd.notna(row.get("top_p_identity")) else 0.55
        sev = str(row.get("top_severity") or "review")
        ev_str = str(row.get("top_evidence") or "")
        has_closer = _CLOSER_UPRN_EVIDENCE_RE.search(ev_str) is not None
        p_num = pnum_by_id.get(lid)

        if needs_streetview_confirmation(
            p_joint=p_jt,
            p_identity=p_id,
            severity=sev,
            primary_number=p_num,
            has_closer_non_epc_uprn=has_closer,
            min_p_joint=0.45,
        ):
            if sev == "strong":
                strong_candidates.append((lid, p_jt))
            else:
                review_candidates.append((lid, p_jt))

    strong_candidates.sort(key=lambda x: -x[1])
    review_candidates.sort(key=lambda x: -x[1])

    # Ordered set of targets
    targets: list[str] = []
    for lid in reprocess_lids:
        if lid not in targets:
            targets.append(lid)
    for lid, _ in strong_candidates:
        if lid not in targets:
            targets.append(lid)
    for lid, _ in review_candidates:
        if lid not in targets:
            targets.append(lid)

    return targets[:max_total]


def push_to_github_pages(docs_dir: Path, repo_dir: Path = Path("/tmp/spiruel.github.io")) -> bool:
    """Sync static dashboard assets to spiruel.github.io repository and push to GitHub."""
    target_dir = repo_dir / "landlord-radar"
    if not repo_dir.exists():
        print(f"Cloning Spiruel/spiruel.github.io into {repo_dir}...")
        res = subprocess.run(["gh", "repo", "clone", "Spiruel/spiruel.github.io", str(repo_dir)], check=False)
        if res.returncode != 0:
            print("Failed to clone spiruel.github.io repo", file=sys.stderr)
            return False

    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Copying {docs_dir} -> {target_dir}...")
    for item in docs_dir.iterdir():
        dest = target_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dest)

    print("Staging and committing to spiruel.github.io...")
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "Spiruel"], check=False)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "3259632+Spiruel@users.noreply.github.com"], check=False)
    subprocess.run(["git", "-C", str(repo_dir), "add", "-A", "landlord-radar"], check=True)
    status_proc = subprocess.run(
        ["git", "-C", str(repo_dir), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    )
    if not status_proc.stdout.strip():
        print("No changes in spiruel.github.io to commit.")
        return True

    now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    commit_msg = f"chore(data): update landlord-radar Street View verifications & static payload ({now_iso})"
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-m", commit_msg], check=True)
    print("Pushing to origin master...")
    push_res = subprocess.run(["git", "-C", str(repo_dir), "push", "origin", "master"], check=False)
    if push_res.returncode == 0:
        print("Successfully pushed latest data to spiruel.github.io/landlord-radar!")
        return True
    else:
        print("Failed to push to GitHub Pages.", file=sys.stderr)
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-total",
        type=int,
        default=500,
        help="Maximum number of listings to verify (default: 500, covers all required properties)",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        default=True,
        help="Push static site payload to spiruel.github.io after completion (default: True)",
    )
    parser.add_argument(
        "--no-push",
        dest="push",
        action="store_false",
        help="Skip pushing to spiruel.github.io",
    )
    args = parser.parse_args()

    db_path = Path("data/landlord_radar.duckdb")
    cache_root = Path("data/streetview_cache")
    docs_dir = Path("docs")

    conn = connect(db_path)
    try:
        targets = gather_target_listings(conn, max_total=args.max_total)
        print(f"Selected {len(targets)} required property listing(s) for Street View + LocalVision verification:")
        for i, lid in enumerate(targets, 1):
            print(f"  {i:2d}. {lid}")
        print()
        sys.stdout.flush()

        print("Initializing LocalFrontageVisionModel (CPU)...")
        vision_model = LocalFrontageVisionModel()
        sys.stdout.flush()

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
            )
        }

        results = []
        with requests.Session() as client:
            client.headers.update(headers)
            for idx, lid in enumerate(targets, 1):
                print(f"[{idx}/{len(targets)}] Verifying {lid}...")
                sys.stdout.flush()
                try:
                    res = verify_listing_via_streetview(
                        conn,
                        listing_id=lid,
                        cache_root=cache_root,
                        vision_model=vision_model,
                        client=client,
                        force_refresh=True,
                    )
                    upsert_streetview_verifications(conn, [res.to_store_row()])
                    results.append(res)
                    print(
                        f"   -> status={res.status} | sv_addr='{res.sv_reverse_address or '—'}' (door={res.inferred_door_number}) | "
                        f"heading={res.openrent_sv_heading} deg | ray_uprn={res.ray_confirmed_uprn} (fwd={res.ray_forward_dist_m}m, lat={res.ray_lateral_offset_m}m) | "
                        f"ext_photo={res.has_exterior_photo} (margin={res.contrast_margin}) | "
                        f"p_id: {res.p_identity_before:.2f} -> {res.p_identity_after:.2f}"
                    )
                    if res.evidence_summary:
                        print(f"      ev: {res.evidence_summary[:160]}")
                except Exception as exc:
                    print(f"   -> ERROR verifying {lid}: {exc}", file=sys.stderr)
                sys.stdout.flush()

        print(f"\n=======================================================")
        print(f"Completed Street View verification for {len(results)} properties.")
        print(f"=======================================================")
        statuses = pd.Series([r.status for r in results]).value_counts().to_dict()
        print(f"\nStatus breakdown:")
        for st, count in statuses.items():
            print(f"  - {st}: {count}")

        # Compute empirical verification impact
        confirmed_count = sum(1 for r in results if r.status in ("confirmed_match", "ray_confirmed_no_exterior_photo"))
        refuted_count = sum(1 for r in results if r.status == "refuted_wrong_uprn")
        ambiguous_count = sum(1 for r in results if r.status == "ambiguous_terrace")
        no_sv_count = sum(1 for r in results if r.status == "no_streetview_coverage")
        p_id_boosted = sum(1 for r in results if r.p_identity_after > r.p_identity_before)
        p_id_suppressed = sum(1 for r in results if r.p_identity_after < r.p_identity_before)

        print(f"\nVerification Impact Summary:")
        print(f"  • Confirmed specific door/UPRN: {confirmed_count} (boosted address confidence)")
        print(f"  • Refuted wrong UPRN / false door: {refuted_count} (cleared false positive matches)")
        print(f"  • Ambiguous terrace/corridor: {ambiguous_count}")
        print(f"  • No Street View coverage: {no_sv_count}")
        print(f"  • Identity confidence boosted (p_identity increased): {p_id_boosted}")
        print(f"  • Identity confidence suppressed (p_identity reduced): {p_id_suppressed}")

        # Re-export static bundle
        print(f"\nRe-exporting static site bundle to {docs_dir}...")
        export_static_site(db_path, docs_dir, streetview_cache_dir=cache_root)
        print("Static site re-exported successfully.")
        sys.stdout.flush()

        if args.push:
            print("\nPushing updated dataset and dashboard to GitHub Pages...")
            push_to_github_pages(docs_dir)

    finally:
        conn.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
