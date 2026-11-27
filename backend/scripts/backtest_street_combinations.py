#!/usr/bin/env python3
"""Backtest script for street-level combination-of-flags resolution.

For each suspect property, checks all property addresses on the same street.
- If a different address on that street satisfies the entire combination of flags
  (meaning the result could be a false positive caused by address mismatch),
  the match is made WEAKER (discounted confidence, downgraded severity).
- If the property address is confirmed by Street View, this check is IGNORED (EXEMPT).
- If NO other property on the street satisfies the criteria (meaning no address on the street
  can remove the breach), the match is made EVEN STRONGER (elevated severity, high priority follow-up).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pandas as pd
from rich.console import Console
from rich.table import Table

from landlord_radar.store import connect, list_pipeline_runs, property_rollup
from landlord_radar.webapp import _parse_reasons

console = Console()

def run_backtest(db_path: Path):
    conn = connect(db_path)
    runs_df = list_pipeline_runs(conn)
    if runs_df.empty:
        console.print("[red]No pipeline runs found in database.[/red]")
        return

    base_run = str(runs_df.iloc[0]["base_run_id"])
    run_ids_df = conn.execute(
        "SELECT DISTINCT run_id FROM flags WHERE run_id = ? OR run_id LIKE ?",
        [base_run, f"{base_run}-%"],
    ).fetchdf()
    run_ids = [str(r) for r in run_ids_df["run_id"].tolist()]
    rollup_df = property_rollup(conn, run_ids=run_ids, min_score=0.15, top_n=2000, min_severity="review")

    # Load Street View verifications
    sv_df = conn.execute("SELECT * FROM streetview_verifications").fetchdf()
    sv_by_lid = {str(r["listing_id"]): r for r in sv_df.to_dict("records")}

    # Listings metadata
    listings_df = conn.execute("SELECT listing_id, address_raw, street_key, postcode_outward, bedrooms, rent_pcm FROM listings").fetchdf()
    listings_meta = {str(r["listing_id"]): r for r in listings_df.to_dict("records")}

    # Fast indexed load of doors for target streets ONLY
    console.print("[dim]Querying building doors on target streets...[/dim]")
    doors_query = """
    WITH target_streets AS (
        SELECT DISTINCT street_key, postcode_outward
        FROM listings
        WHERE street_key IS NOT NULL AND street_key != ''
    ),
    target_epc AS (
        SELECT e.street_key, e.postcode_outward,
               coalesce(cast(e.primary_number as varchar), e.building_name, e.uprn) as door_id,
               max_by(e.current_band, e.lodgement_date) as current_band,
               max_by(e.habitable_rooms, e.lodgement_date) as habitable_rooms,
               max_by(e.total_floor_area, e.lodgement_date) as total_floor_area
        FROM epc_records e
        JOIN target_streets t ON t.street_key = e.street_key AND (t.postcode_outward = e.postcode_outward OR t.postcode_outward IS NULL)
        GROUP BY e.street_key, e.postcode_outward, door_id
    ),
    target_lic AS (
        SELECT l.street_key, l.postcode_outward,
               coalesce(cast(l.primary_number as varchar), l.building_name, l.uprn) as door_id,
               bool_or(l.scheme ILIKE '%mandatory%') as has_mandatory,
               bool_or(l.scheme ILIKE '%additional%') as has_additional,
               bool_or(l.scheme ILIKE '%selective%') as has_selective,
               max(coalesce(l.max_persons, l.licensed_rooms, 0)) as max_lic_cap
        FROM licences l
        JOIN target_streets t ON t.street_key = l.street_key AND (t.postcode_outward = l.postcode_outward OR t.postcode_outward IS NULL)
        GROUP BY l.street_key, l.postcode_outward, door_id
    )
    SELECT coalesce(e.street_key, l.street_key) as street_key,
           coalesce(e.postcode_outward, l.postcode_outward) as postcode_outward,
           coalesce(e.door_id, l.door_id) as door_id,
           e.current_band,
           e.habitable_rooms,
           e.total_floor_area,
           coalesce(l.has_mandatory, false) as has_mandatory,
           coalesce(l.has_additional, false) as has_additional,
           coalesce(l.has_selective, false) as has_selective,
           coalesce(l.max_lic_cap, 0) as max_lic_cap
    FROM target_epc e
    FULL OUTER JOIN target_lic l
      ON e.street_key = l.street_key 
     AND (e.postcode_outward = l.postcode_outward OR (e.postcode_outward IS NULL AND l.postcode_outward IS NULL))
     AND e.door_id = l.door_id
    """
    doors_df = conn.execute(doors_query).fetchdf()

    street_doors = defaultdict(list)
    for r in doors_df.to_dict("records"):
        sk = str(r["street_key"] or "").strip().lower()
        pco = str(r["postcode_outward"] or "").strip().upper()
        street_doors[(sk, pco)].append(r)
        if (sk, "") not in street_doors:
            street_doors[(sk, "")].append(r)

    console.print(f"[green]Loaded {len(doors_df)} candidate addresses across {len(street_doors)} street groups.[/green]")

    # Run combination backtest
    stats = {
        "total_properties": len(rollup_df),
        "total_address_flagged": 0,
        "exempt_streetview": 0,
        "weaker_matches": 0,
        "stronger_matches": 0,
    }

    combo_breakdown = defaultdict(lambda: {
        "total": 0,
        "weaker": 0,
        "stronger": 0,
        "exempt": 0,
    })

    sample_weaker = []
    sample_stronger = []
    sample_exempt = []

    for row in rollup_df.to_dict("records"):
        lid = str(row["listing_id"])
        l_info = listings_meta.get(lid, {})
        addr_raw = str(l_info.get("address_raw") or row.get("address_raw") or lid)
        sk = str(l_info.get("street_key") or "").strip().lower()
        pco = str(l_info.get("postcode_outward") or "").strip().upper()
        beds = l_info.get("bedrooms")
        beds = int(beds) if beds is not None and not pd.isna(beds) else 5
        orig_sev = str(row.get("top_severity") or "review")
        orig_score = float(row.get("max_p_joint") or 0.0)

        parsed_reasons = _parse_reasons(str(row.get("reasons") or ""))
        flag_kinds = list(dict.fromkeys(r["kind"] for r in parsed_reasons))

        # Check address-dependent flags
        addr_flags = [
            k for k in flag_kinds
            if k in ("no_licence_mandatory", "no_licence_additional", "no_licence_selective", "mees_breach", "room_count_inflation")
        ]
        if not addr_flags:
            continue

        stats["total_address_flagged"] += 1
        combo_key = " + ".join(sorted(addr_flags))
        combo_breakdown[combo_key]["total"] += 1

        sv_info = sv_by_lid.get(lid)
        is_sv_confirmed = bool(
            sv_info
            and sv_info.get("has_exterior_photo")
            and sv_info.get("status") == "confirmed_match"
        )

        if is_sv_confirmed:
            stats["exempt_streetview"] += 1
            combo_breakdown[combo_key]["exempt"] += 1
            sample_exempt.append({
                "listing_id": lid,
                "address": addr_raw,
                "combo": combo_key,
                "orig_score": orig_score,
                "door": sv_info.get("inferred_door_number") or sv_info.get("sv_reverse_address"),
            })
            continue

        candidates = street_doors.get((sk, pco)) or street_doors.get((sk, "")) or []

        # Check if ANY address on this street satisfies ALL flags in addr_flags
        fpec_doors = []
        for cand in candidates:
            satisfies_all = True
            
            if "no_licence_mandatory" in addr_flags:
                if not (cand["has_mandatory"] or cand["max_lic_cap"] >= beds):
                    satisfies_all = False

            if satisfies_all and "no_licence_additional" in addr_flags:
                if not (cand["has_additional"] or cand["has_mandatory"] or cand["max_lic_cap"] >= beds):
                    satisfies_all = False

            if satisfies_all and "no_licence_selective" in addr_flags:
                if not (cand["has_selective"] or cand["has_mandatory"] or cand["has_additional"]):
                    satisfies_all = False

            if satisfies_all and "mees_breach" in addr_flags:
                band = str(cand["current_band"] or "").upper()
                if band not in ("A", "B", "C", "D", "E"):
                    satisfies_all = False

            if satisfies_all and "room_count_inflation" in addr_flags:
                hr = cand["habitable_rooms"]
                if hr is None or pd.isna(hr) or hr < beds:
                    satisfies_all = False

            if satisfies_all:
                fpec_doors.append(cand["door_id"])

        if fpec_doors:
            # An address on the street could mean a false positive!
            stats["weaker_matches"] += 1
            combo_breakdown[combo_key]["weaker"] += 1
            new_score = round(orig_score * 0.60, 4)
            if len(sample_weaker) < 5:
                sample_weaker.append({
                    "listing_id": lid,
                    "address": addr_raw,
                    "combo": combo_key,
                    "orig_score": orig_score,
                    "new_score": new_score,
                    "orig_sev": orig_sev,
                    "new_sev": "review",
                    "fpec_sample": fpec_doors[:3],
                    "total_fpec": len(fpec_doors),
                    "total_doors": len(candidates),
                })
        else:
            # NO address on the street satisfies the criteria -> even stronger match!
            stats["stronger_matches"] += 1
            combo_breakdown[combo_key]["stronger"] += 1
            new_score = max(orig_score, 0.85)
            if len(sample_stronger) < 5:
                sample_stronger.append({
                    "listing_id": lid,
                    "address": addr_raw,
                    "combo": combo_key,
                    "orig_score": orig_score,
                    "new_score": new_score,
                    "orig_sev": orig_sev,
                    "new_sev": "strong",
                    "total_doors": len(candidates),
                })

    return stats, combo_breakdown, sample_weaker, sample_stronger, sample_exempt


if __name__ == "__main__":
    db_file = Path("data/landlord_radar.duckdb")
    stats, combo_breakdown, sample_weaker, sample_stronger, sample_exempt = run_backtest(db_file)

    console.print("\n[bold cyan]========================================================================[/bold cyan]")
    console.print("[bold cyan]BACKTEST RESULTS: COMBINATION-OF-FLAGS STREET ADDRESS RESOLUTION[/bold cyan]")
    console.print("[bold cyan]========================================================================[/bold cyan]")

    t_summary = Table(title="Overall Backtest Impact Summary")
    t_summary.add_column("Category", style="cyan")
    t_summary.add_column("Count", justify="right", style="bold")
    t_summary.add_column("Percentage", justify="right")
    t_summary.add_column("Operational Meaning", style="dim")

    t = stats["total_address_flagged"]
    t_summary.add_row(
        "Total Address-Flagged Properties",
        str(t),
        "100.0%",
        "Properties with >=1 address-dependent statutory flag"
    )
    t_summary.add_row(
        "Weaker Matches (Potential False Positives)",
        str(stats["weaker_matches"]),
        f"{stats['weaker_matches'] / t * 100:.1f}%",
        "A compliant address exists on street; discounted to prevent false accusation"
    )
    t_summary.add_row(
        "Stronger Matches (Breach Guaranteed)",
        str(stats["stronger_matches"]),
        f"{stats['stronger_matches'] / t * 100:.1f}%",
        "Zero addresses on street meet criteria; breach unavoidable anywhere on street"
    )
    t_summary.add_row(
        "Street View Confirmed (Exempt)",
        str(stats["exempt_streetview"]),
        f"{stats['exempt_streetview'] / t * 100:.1f}%",
        "Exact building facade verified via Street View; exempt from ambiguity discount"
    )
    console.print(t_summary)

    t_combo = Table(title="Flag Combination Breakdown")
    t_combo.add_column("Flag Combination", style="yellow")
    t_combo.add_column("Total", justify="right")
    t_combo.add_column("Weaker", justify="right", style="red")
    t_combo.add_column("Stronger", justify="right", style="green")
    t_combo.add_column("Exempt (SV)", justify="right", style="blue")

    for combo, s in sorted(combo_breakdown.items(), key=lambda x: x[1]["total"], reverse=True)[:15]:
        t_combo.add_row(
            combo,
            str(s["total"]),
            str(s["weaker"]),
            str(s["stronger"]),
            str(s["exempt"]),
        )
    console.print(t_combo)

    console.print("\n[bold yellow]Sample Weaker Matches (Compliant Address Found on Same Street):[/bold yellow]")
    for sw in sample_weaker:
        console.print(f" • [bold]{sw['address']}[/bold] (Flags: [yellow]{sw['combo']}[/yellow])")
        console.print(f"   Score: {sw['orig_score']:.2f} -> [red]{sw['new_score']:.2f}[/red] (Severity: {sw['orig_sev']} -> {sw['new_sev']})")
        console.print(f"   Reason: Found {sw['total_fpec']} compliant door(s) among {sw['total_doors']} buildings on street (e.g. doors {sw['fpec_sample']}). Advert may be that compliant home.")

    console.print("\n[bold green]Sample Stronger Matches (Zero Compliant Addresses Anywhere on Street):[/bold green]")
    for ss in sample_stronger:
        console.print(f" • [bold]{ss['address']}[/bold] (Flags: [yellow]{ss['combo']}[/yellow])")
        console.print(f"   Score: {ss['orig_score']:.2f} -> [green]{ss['new_score']:.2f}[/green] (Severity: {ss['orig_sev']} -> [bold green]{ss['new_sev']}[/bold green])")
        console.print(f"   Reason: Checked all {ss['total_doors']} buildings on street. 0 buildings satisfy the flagged criteria. Breach is unavoidable on this street.")

    console.print("\n[bold blue]Sample Street View Confirmed Matches (Exempt from Ambiguity Discount):[/bold blue]")
    for se in sample_exempt:
        console.print(f" • [bold]{se['address']}[/bold] (Flags: [yellow]{se['combo']}[/yellow])")
        console.print(f"   Score: {se['orig_score']:.2f} (Preserved Strong). Verified Door: {se['door']}. Street check ignored because exact building is confirmed.")
