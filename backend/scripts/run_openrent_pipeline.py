#!/usr/bin/env python3
"""Operational run: real council registers + real OpenRent listings -> DuckDB
store -> review queue.

This script never scrapes anything itself. It reads:
  - the registers listed in data/registers_manifest.yaml (already-obtained
    FOI exports), and
  - openrent_hmo_scraper/hmo_properties.db, read-only - the output of that
    scraper, which you must run yourself, separately, if you want to use it.
    See openrent_hmo_scraper/README.md.

Everything loaded is upserted into a DuckDB store (default:
data/landlord_radar.duckdb) so repeated runs accumulate observation history
rather than starting from zero each time - see store.py's module docstring
for the schema and why DuckDB.

Run: uv run python scripts/run_openrent_pipeline.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
from collections import defaultdict
from types import SimpleNamespace
import pandas as pd

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich import box

from landlord_radar.epc import (
    best_match,
    index_by_uprn,
    load_epc_csv,
    load_epc_directory,
    street_level_epc_context,
)
from landlord_radar.councils import fetch_outcode_areas, fetch_postcode_areas, normalise_postcode_key
from landlord_radar.epc_register import (
    guess_town_from_address,
    match_live_epc,
    search_epc_by_postcode,
    search_epc_by_street,
)
from landlord_radar.exemptions import fetch_exemptions, resolve_to_uprn
from landlord_radar.ingest import load_registers_from_manifest
from landlord_radar.licensing import load_designations
from landlord_radar.openrent import load_openrent_listings
from landlord_radar.schema import EpcRecord, FlagKind
from landlord_radar.text_rules import MEES_FLOOR_BANDS
from landlord_radar.webapp import _CouncilResolver
from landlord_radar.store import (
    connect,
    detect_relistings,
    flag_kind_breakdown,
    flag_severity_breakdown,
    flagged_landlord_concentration,
    insert_flags,
    lapsed_licences,
    list_pipeline_runs,
    exemptions_needing_fetch,
    live_epc_needing_fetch,
    load_epc_index,
    load_exemptions,
    load_licence_index,
    load_live_epc_results,
    load_postcode_areas,
    load_uprn_index,
    portfolio_concentration,
    postcode_areas_needing_fetch,
    property_rollup,
    record_exemption_fetches,
    record_live_epc_fetches,
    record_postcode_area_fetches,
    review_queue,
    upsert_epc_records,
    upsert_exemptions,
    upsert_listings,
    upsert_live_epc_results,
    upsert_postcode_areas,
    upsert_register,
    upsert_uprn_points,
)
from landlord_radar.triage import (
    TriageResult,
    build_home_sharing_evidence,
    check_advertised_room_count_inconsistency,
    check_cheap_room_outlier,
    second_pass_stale_flags,
    street_level_discrepancy_flags,
    triage_listing,
)
from landlord_radar.uprn import geo_match_epc, grid_cells, load_uprn_csv

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

SEVERITY_STYLE = {"strong": "bold red", "review": "yellow", "info": "dim"}


def resolve_area(listing, postcode_areas, council_resolver):
    """Council (and ward, when known) for a listing. A full postcode's cached area first;
    then the export's own resolver (EPC certificates' council labels: full postcode, a
    district one council holds 97%+ of, or the advert's street), before the outward-code
    cache: a split district such as RM8 (Barking and Dagenham and Redbridge) must not take
    one council's designation and register for the other's homes. Never the map pin."""
    addr = listing.address
    # A full postcode only: CanonAddress.postcode falls back to the outward code alone.
    if addr.postcode_outward and addr.postcode_inward:
        area = postcode_areas.get(normalise_postcode_key(addr.postcode))
        if area is not None:
            return area
    c = council_resolver.resolve(addr.postcode_outward, addr.postcode_inward, addr.street_key)
    if c:
        return SimpleNamespace(council=c, ward=None)
    if addr.postcode_outward:
        return postcode_areas.get(addr.postcode_outward.upper())
    return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--openrent-db", type=pathlib.Path, default=ROOT / "openrent_hmo_scraper" / "hmo_properties.db",
                    help="Path to the scraper's DuckDB output (read-only).")
    p.add_argument("--store", type=pathlib.Path, default=DATA_DIR / "landlord_radar.duckdb",
                    help="Path to this pipeline's own DuckDB store.")
    p.add_argument("--manifest", type=pathlib.Path, default=DATA_DIR / "registers_manifest.yaml")
    p.add_argument("--schemes", type=pathlib.Path, default=DATA_DIR / "schemes.yaml")
    p.add_argument("--min-score", type=float, default=0.3, help="Review-queue threshold on p_joint.")
    p.add_argument("--queue-limit", type=int, default=25)
    p.add_argument("--plausible-dwellings", type=int, default=None,
                    help="Used only for street-level base-rate absence reasoning; see linkage.absence_posterior.")
    p.add_argument("--second-pass", action=argparse.BooleanOptionalAction, default=True,
                    help="Also run triage.second_pass_stale_flags over anything the first pass's "
                         "snapshot-staleness gate suppressed - caveated, discounted-confidence flags, "
                         "reported separately from the main review queue. On by default; --no-second-pass "
                         "to get only the first pass's (gated, more conservative) output.")
    p.add_argument("--second-pass-min-score", type=float, default=0.15,
                    help="Separate, lower threshold for the provisional table: second-pass p_identity "
                         "is already discounted by staleness_discount, so reusing --min-score would hide "
                         "everything a heavily-stale (e.g. >180 day) register produces.")
    p.add_argument("--epc-csv", type=pathlib.Path, default=None,
                    help="Path to an EPC bulk CSV export (see epc.py) - optional, and only needed to "
                         "(re)ingest: every load from here is cached into --store's epc_records table "
                         "(store.upsert_epc_records), so a run without --epc-csv still uses whatever was "
                         "cached by an earlier one (store.load_epc_index) - no CSV re-parse needed. Loaded "
                         "via DuckDB with a postcode pre-filter derived from the listings actually being "
                         "triaged, so this is safe to point at the full national dataset.")
    p.add_argument("--epc-match-min-score", type=float, default=0.5,
                    help="Minimum posterior for trusting an EPC-to-listing address match - see "
                         "epc.best_match. Same evidentiary bar as a confident licence match elsewhere "
                         "in this pipeline.")
    p.add_argument("--uprn-csv", type=pathlib.Path, default=None,
                    help="Path to the OS Open UPRN bulk CSV (see uprn.py) - optional, and only needed "
                         "to (re)ingest: cached into --store's uprn_points table (store.upsert_uprn_"
                         "points) the same way --epc-csv caches into epc_records, so a run without "
                         "--uprn-csv still uses whatever was cached by an earlier one (store.load_uprn_"
                         "index). Resolves each listing's map pin (lat/lng) to the EPC record for its "
                         "nearest OS Open UPRN point - a second, independent identity route alongside "
                         "text-address matching (see uprn.py's module docstring), skipped entirely for "
                         "a listing with no lat/lng or when no UPRN data is cached.")
    p.add_argument("--fetch-exemptions", action="store_true",
                    help="Fetch the PRS Exemptions Register (view-energy-efficiency-exemptions.service."
                         "gov.uk - see exemptions.py) for every postcode area these listings touch, and "
                         "cache it into --store's exemptions table (store.upsert_exemptions). The one "
                         "live network call this pipeline makes outside the acquisition-is-separable "
                         "file-based sources (registers/EPC/UPRN); off by default - a run without this "
                         "flag still uses whatever an earlier run cached (store.load_exemptions). Needs "
                         "EPC data loaded too (an exemption record carries no UPRN of its own - resolved "
                         "via the EPC address index, see exemptions.resolve_to_uprn); does nothing "
                         "without it beyond caching the raw fetch. Only postcode areas not already "
                         "fetched recently enough (--exemptions-max-age-days) actually hit the live API - "
                         "see store.exemptions_needing_fetch.")
    p.add_argument("--exemptions-max-age-days", type=int, default=30,
                    help="How long a postcode area's exemptions fetch stays 'recent enough' to skip "
                         "re-fetching on a later --fetch-exemptions run (store.exemptions_needing_fetch). "
                         "The PRS Exemptions Register self-certifies and is never revoked once registered "
                         "(per GOV.UK's own landlord guidance) - a re-fetch can only ever surface a brand "
                         "new registration made since, never a correction - so this defaults to a fairly "
                         "generous 30 days rather than re-checking every run. Pass 0 to always re-fetch, "
                         "or a large number (there is no literal 'never' value - see exemptions_needing_"
                         "fetch's own max_age_days=None for that, not exposed here) to fetch an area "
                         "essentially once.")
    p.add_argument("--resolve-councils", action="store_true",
                    help="Resolve every listing's postcode to its local authority and electoral ward via "
                         "the live postcodes.io lookup (see councils.py - backlog item 3: postcode-to-"
                         "council/ward resolution via ONS NSPL) and cache it into --store's postcode_areas "
                         "table. Off by default, same reasoning as --fetch-exemptions; a run without this "
                         "flag still uses whatever an earlier run cached (store.load_postcode_areas), and "
                         "falls back to the coarser 'which council's own licences share this postcode-"
                         "outward code' proxy for the council (snapshot) column where nothing is cached. "
                         "Also lets ward-only entries in --schemes (data/schemes.yaml's Designation.wards) "
                         "match for the first time - previously always inert, see licensing.Designation."
                         "covers. Only postcodes never resolved before actually hit the API - see store."
                         "postcode_areas_needing_fetch (no staleness re-check: council/ward boundaries "
                         "only change in scheduled boundary reviews).")
    p.add_argument("--live-epc-check", action="store_true",
                    help="Cross-check every NO_EPC flag this run produces against a LIVE find-energy-"
                         "certificate.service.gov.uk search (see epc_register.py), catching a certificate "
                         "lodged after --epc-csv's snapshot was taken - which otherwise looks identical, "
                         "locally, to one that was never registered. Off by default: this endpoint's own "
                         "robots.txt disallows automated access for generic crawlers, unlike the PRS "
                         "Exemptions Register - see epc_register.py's module docstring for the explicit "
                         "trade-off this flag opts into (already-flagged listings only, deduped to one "
                         "search per street, cached, and capped by --live-epc-check-limit). A flag with a "
                         "live match found is suppressed as a false positive; one with none found is kept "
                         "and marked '[live-confirmed]'.")
    p.add_argument("--live-epc-max-age-days", type=int, default=30,
                    help="How long a street/postcode's live EPC check stays 'recent enough' to skip "
                         "re-checking on a later --live-epc-check run (store.live_epc_needing_fetch). "
                         "Unlike --exemptions-max-age-days, a live EPC search CAN newly find something "
                         "(a certificate lodged since), so this is a real staleness window, not a "
                         "'never revoked' one.")
    p.add_argument("--live-epc-check-limit", type=int, default=40,
                    help="Maximum number of distinct streets/postcodes to check live in one run - keeps "
                         "--live-epc-check's traffic against a robots.txt-disallowed endpoint low-volume "
                         "regardless of how many NO_EPC flags this run produces. Streets beyond the cap "
                         "are picked up on a later run (store.live_epc_needing_fetch persists across runs).")
    p.add_argument("--detail", action="store_true",
                    help="Also print the per-check-type breakdown tables (provisional, street-count, "
                         "room-count, cheap-room) that the Overview and Top-level ranked results "
                         "sections already summarise - useful for auditing exactly which check "
                         "produced a given number, not needed for routine review.")
    p.add_argument("--min-severity", choices=("info", "review", "strong"), default=None,
                    help="Drop flags below this severity everywhere (Overview, breakdowns, top-level "
                         "results) - not just hiding low-severity rows while letting them still "
                         "inflate a property's max_p_joint/reasons; a property with only INFO-tier "
                         "evidence disappears entirely under --min-severity review. Unset by default "
                         "(nothing dropped, matching every run so far this session).")
    p.add_argument("--group-by-agent", action="store_true",
                    help="Sort the Top-level ranked results by agent name first (nulls last), then by "
                         "strength within each agent, instead of strongest-evidence-first - for "
                         "reviewing one landlord's properties contiguously rather than scattered "
                         "across the p_joint ranking.")
    p.add_argument("--csv-out", type=pathlib.Path, default=None,
                    help="Directory to write this run's results as CSV for analysis outside the "
                         "terminal - properties.csv (the full, unlimited property_rollup - every "
                         "flagged listing above --second-pass-min-score, not just the displayed top "
                         "--queue-limit) and landlords.csv (flagged_landlord_concentration, with "
                         "URLs). Created if it doesn't exist. Not written if omitted.")
    p.add_argument("--sync-wdtk", action="store_true",
                    help="Check register freshness, acquire newer registers from WhatDoTheyKnow MCP, "
                         "and frame FOI requests for stale/missing councils before running triage.")
    p.add_argument("--link-licence-uprns", action="store_true",
                    help="Link loaded council register licences to epc_records.uprn via uk_address_matcher.")
    p.add_argument("--cluster-landlords", action="store_true",
                    help="Run Splink 4 probabilistic landlord entity resolution across licence holders "
                         "and OpenRent agents/phones (store.landlord_clusters).")
    p.add_argument("--reuse-registers", action="store_true",
                    help="Reuse council registers already loaded in --store instead of re-parsing "
                         "every file in --manifest (speeds up routine runs when registers are unchanged).")
    p.add_argument("--force-epc-reload", action="store_true",
                    help="Force re-scanning --epc-csv for all listing postcodes even if already cached "
                         "in --store's epc_records table.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    console = Console()
    run_id = dt.datetime.now(dt.timezone.utc).strftime("run-%Y%m%dT%H%M%SZ")

    console.rule("[bold]landlord-radar[/bold] operational run")
    console.print(f"run id: [cyan]{run_id}[/cyan]  store: [cyan]{args.store}[/cyan]")

    conn = connect(args.store)

    if args.sync_wdtk:
        from sync_wdtk_registers import sync_wdtk_registers

        sync_wdtk_registers(
            conn,
            manifest_path=args.manifest,
            data_dir=args.manifest.parent,
            link_uprns=args.link_licence_uprns,
            console=console,
        )

    # --- 1. Registers -----------------------------------------------------
    console.print("\n[bold]Registers[/bold]")
    reg_table = Table(box=box.SIMPLE_HEAVY)
    for col in ("Council", "Snapshot date", "Licences", "Source"):
        reg_table.add_column(col)
    cached_reg_rows = (
        conn.execute("SELECT council, snapshot_date, n_licences, source_path FROM registers ORDER BY council").fetchall()
        if args.reuse_registers
        else []
    )
    if args.reuse_registers and cached_reg_rows and not args.sync_wdtk:
        for r_c, r_snap, r_n, r_src in cached_reg_rows:
            reg_table.add_row(str(r_c), str(r_snap)[:10], str(r_n), pathlib.Path(str(r_src)).name)
        real_councils = {str(r[0]) for r in cached_reg_rows}
        console.print(reg_table)
        console.print("[dim]Reused cached registers from the store (--reuse-registers).[/dim]")
    else:
        # Paths inside the manifest are resolved relative to the manifest's own
        # directory, not the default DATA_DIR - so --manifest pointing anywhere
        # else (a test fixture directory, another project layout) works
        # correctly rather than silently resolving register paths against the
        # real project's data/ folder regardless of --manifest.
        entries = load_registers_from_manifest(args.manifest, data_dir=args.manifest.parent)
        for entry in entries:
            upsert_register(conn, entry.load, council=entry.council, source_path=entry.source_path)
            reg_table.add_row(
                entry.council, entry.load.snapshot_date.isoformat(),
                str(len(entry.load.licences)), entry.source_path.name,
            )
        real_councils = {e.council for e in entries}
        console.print(reg_table)

        if args.link_licence_uprns and not args.sync_wdtk:
            from landlord_radar.ukam_linkage import link_licences_to_uprn

            matched_uprns = link_licences_to_uprn(conn)
            console.print(
                f"Linked [green]{len(matched_uprns)}[/green] licence(s) to EPC UPRNs via uk_address_matcher"
            )

    from landlord_radar.ukam_linkage import clear_cross_district_uprns

    n_bad = clear_cross_district_uprns(conn)
    if n_bad:
        console.print(f"Cleared [yellow]{n_bad}[/yellow] licence UPRN(s) that point outside the licence's district")

    # --- 2. Designation coverage check -------------------------------------
    designations = load_designations(args.schemes)
    covered = {d.council for d in designations} & real_councils
    if not covered:
        console.print(Panel(
            "data/schemes.yaml has no verified designation for any loaded council - "
            "it's still the placeholder file (every entry reads PLACEHOLDER-COUNCIL). "
            "Additional/selective licensing absence checks will not fire for these "
            "councils as a result. Only mandatory HMO licensing (a fixed national "
            "threshold, no geography needed) and condition checks against a matched "
            "address are live until real designations are added.",
            title="[yellow]Designation coverage[/yellow]", border_style="yellow",
        ))

    # --- 3. Listings ---------------------------------------------------------
    console.print("\n[bold]OpenRent listings[/bold]")
    if not args.openrent_db.exists():
        console.print(Panel(
            f"No scraper database at {args.openrent_db}.\n"
            "This script never runs the scraper itself. Run it yourself first - "
            "see openrent_hmo_scraper/README.md - or pass --openrent-db to point "
            "at an existing one.",
            title="[red]No listings source[/red]", border_style="red",
        ))
        sys.exit(1)
    try:
        listings = load_openrent_listings(args.openrent_db, seen_date=dt.date.today())
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(1)
    # One advert can sit under several web addresses (OpenRent changes the address when
    # the headline is edited), so count both.
    n_adverts = len({l.listing_id for l in listings})
    console.print(f"Loaded {len(listings):,} web address(es), {n_adverts:,} advert(s), "
                  f"from {args.openrent_db.name}")
    # Double-check each advert's street against its map pin (address_checks): repair a
    # misspelt street to the real one near the pin, and record how far the pin is from
    # the named street so a street-wide claim needs the two to agree.
    from landlord_radar.address_checks import check_listings

    listings, addr_stats = check_listings(conn, listings)
    console.print(
        f"Address checks: {addr_stats['checked']} streets checked against the pin, "
        f"{addr_stats['repaired']} misspellings repaired, {addr_stats['pin_far_from_street']} pins far from their street"
    )
    upsert_listings(conn, listings)
    first_seen_by_id: dict[str, dt.date] = {
        str(lid): (d.date() if hasattr(d, "date") else d)
        for lid, d in conn.execute("SELECT listing_id, min(seen) FROM listings GROUP BY 1").fetchall()
        if d is not None
    }
    sibling_sharing_by_id = build_home_sharing_evidence(listings, first_seen_by_id)

    if not listings:
        console.print("[yellow]No listings to triage - exiting.[/yellow]")
        conn.close()
        return

    # --- 3b. EPC matching (optional) ---------------------------------------
    # Precompute-store design: --epc-csv is an *ingest* source, not the read
    # path. Every load from it is cached into the store's epc_records table
    # (store.upsert_epc_records), and the index actually used for matching
    # always comes back out of the store (store.load_epc_index) - which
    # rebuilds CanonAddress from flattened columns, no normalise_address
    # re-run, no CSV re-scan. A run with no --epc-csv still benefits from
    # whatever an earlier run cached, as long as it covers these listings'
    # postcodes.
    console.print("\n[bold]EPC data[/bold]")
    listing_postcodes = {l.address.postcode_outward for l in listings if l.address.postcode_outward}
    if args.epc_csv:
        if args.force_epc_reload:
            cached_pcs: set[str] = set()
        else:
            cached_pcs = {
                r[0]
                for r in conn.execute(
                    "SELECT DISTINCT postcode_outward FROM epc_records WHERE postcode_outward IS NOT NULL "
                    "UNION "
                    "SELECT postcode_outward FROM epc_scanned_outwards WHERE postcode_outward IS NOT NULL"
                ).fetchall()
                if r[0]
            }
        missing_pcs = listing_postcodes - cached_pcs
        if missing_pcs:
            console.print(
                f"Ingesting {args.epc_csv.name} for {len(missing_pcs)} uncached postcode area(s) "
                f"({len(listing_postcodes) - len(missing_pcs)} already cached)..."
            )
            if args.epc_csv.is_dir():
                epc_load = load_epc_directory(args.epc_csv, postcode_outward=missing_pcs, show_progress=True)
            else:
                epc_load = load_epc_csv(args.epc_csv, postcode_outward=missing_pcs, show_progress=True)
            n_cached = upsert_epc_records(conn, epc_load.records)
            counts_by_pc: dict[str, int] = {pc: 0 for pc in missing_pcs}
            for rec in epc_load.records:
                if rec.address.postcode_outward in counts_by_pc:
                    counts_by_pc[rec.address.postcode_outward] += 1
            conn.executemany(
                "INSERT OR REPLACE INTO epc_scanned_outwards (postcode_outward, n_records) VALUES (?, ?)",
                sorted(counts_by_pc.items()),
            )
            console.print(
                f"Parsed {len(epc_load.records)} EPC record(s) "
                f"(pre-filtered to {len(missing_pcs)} missing postcode area(s)); "
                f"cached {n_cached} into the store for future runs"
            )
        else:
            console.print(
                f"[dim]All {len(listing_postcodes)} postcode area(s) already cached in store — skipping {args.epc_csv.name} scan.[/dim]"
            )
    epc_index, epc_by_key = load_epc_index(conn, postcode_outward=listing_postcodes)
    if len(epc_index):
        console.print(
            f"EPC index ready: {len(epc_index)} record(s) from the store "
            f"(pass --epc-csv to ingest more)"
        )
    else:
        epc_index = epc_by_key = None
        console.print("[dim]No EPC data cached for these postcode area(s) - pass --epc-csv to ingest some.[/dim]")

    # --- 3c. UPRN/geo matching (optional) -----------------------------------
    # Same precompute-store design as EPC above: --uprn-csv is an ingest
    # source, not the read path - every load from it is cached into the
    # store's uprn_points table (store.upsert_uprn_points), and the index
    # actually used for matching always comes back out of the store
    # (store.load_uprn_index). Resolves a listing's map pin to the EPC
    # record for its nearest OS Open UPRN point (uprn.geo_match_epc) - a
    # second, independent identity route alongside the text-address one
    # above, never blended with it (see uprn.py's module docstring and
    # CLAUDE.md invariant 1).
    console.print("\n[bold]UPRN/geo data[/bold]")
    listings_with_latlng = [l for l in listings if l.lat is not None and l.lng is not None]
    uprn_index = None
    epc_by_uprn: dict = {}
    if listings_with_latlng:
        # A grid-cell key set, joined against - not a bounding box, and not
        # even a union of many small boxes. Real OpenRent listings scatter
        # nationally (Leeds, London, Manchester, Nottingham, ... in the
        # same run): a single min/max bbox covers most of the country even
        # though the points within it are sparse islands (verified this
        # session: 23.2 million of OS Open UPRN's 41.6 million points
        # pulled in that way), and a union of small per-cluster boxes OR'd
        # together in one WHERE clause fixes the volume but not the
        # runtime - verified against the real file with a realistic ~425
        # box count, that filter had not finished after several minutes,
        # because each additional OR'd range condition costs roughly
        # constant work per row. An equality hash join on grid-cell keys
        # (uprn.grid_cells) fixes both: same real data, under 4 seconds.
        cells = grid_cells([(l.lat, l.lng) for l in listings_with_latlng])
        if args.uprn_csv:
            console.print(f"Ingesting {args.uprn_csv.name} (this can take a while against the full national file)...")
            uprn_load = load_uprn_csv(args.uprn_csv, cells=cells)
            n_cached = upsert_uprn_points(conn, uprn_load.points)
            console.print(
                f"Parsed and cached {n_cached} UPRN point(s) across {len(cells)} grid cell(s) "
                "covering these listings"
            )
        uprn_index = load_uprn_index(conn, cells=cells)
        if len(uprn_index) == 0:
            console.print("[dim]No UPRN data cached for this area - pass --uprn-csv to ingest some.[/dim]")
            uprn_index = None
        elif not epc_by_key:
            console.print(
                "[dim]UPRN data available but no EPC data loaded - geo-matching needs both "
                "(pass --epc-csv too).[/dim]"
            )
            uprn_index = None
        else:
            epc_by_uprn = index_by_uprn(list(epc_by_key.values()))
            console.print(
                f"UPRN index ready: {len(uprn_index)} point(s) from the store, "
                f"{len(epc_by_uprn)} with a matched EPC record (pass --uprn-csv to ingest more)"
            )
    else:
        console.print("[dim]No listings carry a lat/lng - skipping geo-matching this run.[/dim]")

    # --- 3d. PRS Exemptions Register (optional) -----------------------------
    # Same precompute-store shape as EPC/UPRN above, but --fetch-exemptions
    # is a live network call, not a local file - see exemptions.py's module
    # docstring for what was verified about that public, unauthenticated
    # API this session, and the CLI help text above for why this is kept
    # explicit and off by default rather than automatic. Resolution to a
    # UPRN happens fresh every run (exemptions.resolve_to_uprn against
    # whichever EPC data is loaded), never cached - see store.load_
    # exemptions' own docstring for why.
    console.print("\n[bold]PRS Exemptions Register[/bold]")
    exempt_uprns: dict = {}
    if args.fetch_exemptions:
        if not epc_by_key:
            console.print(
                "[dim]--fetch-exemptions needs EPC data loaded too (pass --epc-csv) - an exemption "
                "record carries no UPRN of its own, resolved via the EPC address index. Skipping.[/dim]"
            )
        else:
            # Only postcode areas not already fetched (or fetched too long
            # ago) actually hit the live API - see store.exemptions_
            # needing_fetch's own docstring: this register self-certifies
            # and is never revoked once registered, so re-fetching an
            # already-checked area can only ever surface a brand new
            # registration, never a correction - not worth the network
            # cost (~0.2s/call, but 243 areas is still real time) on every
            # single run once an area's already been checked.
            to_fetch = exemptions_needing_fetch(conn, listing_postcodes, max_age_days=args.exemptions_max_age_days)
            n_skipped = len(listing_postcodes) - len(to_fetch)
            if n_skipped:
                console.print(
                    f"{n_skipped}/{len(listing_postcodes)} postcode area(s) already fetched "
                    f"recently enough (--exemptions-max-age-days {args.exemptions_max_age_days}) - skipping those."
                )
            if to_fetch:
                console.print(f"Fetching live from view-energy-efficiency-exemptions.service.gov.uk for {len(to_fetch)} postcode area(s)...")
                fetched = fetch_exemptions(to_fetch)
                n_cached = upsert_exemptions(conn, fetched)
                record_exemption_fetches(conn, to_fetch)
                console.print(f"Fetched and cached {n_cached} exemption record(s)")
            else:
                console.print("[dim]Nothing new to fetch.[/dim]")
    if epc_by_key:
        cached_exemptions = load_exemptions(conn, postcode_outward=listing_postcodes)
        if cached_exemptions:
            resolved = resolve_to_uprn(cached_exemptions, epc_index, epc_by_key)
            today = dt.date.today()
            exempt_uprns = {uprn: ex for uprn, ex in resolved.items() if ex.is_presumed_current(today)}
            console.print(
                f"Exemptions cached: {len(cached_exemptions)}; resolved to a specific EPC-linked "
                f"property: {len(resolved)}; presumed still current: {len(exempt_uprns)} "
                "(pass --fetch-exemptions to fetch more)"
            )
        else:
            console.print("[dim]No exemption data cached for these postcode area(s) - pass --fetch-exemptions.[/dim]")

    # --- 3e. Council/ward resolution (optional) -----------------------------
    # Same precompute-store shape as exemptions above: --resolve-councils is
    # a live network call (postcodes.io - see councils.py's module docstring,
    # backlog item 3), off by default, cached so a later run without the
    # flag still benefits (store.load_postcode_areas). Two tiers, most
    # precise first: a FULL postcode (outward + inward) resolves both
    # council and ward exactly, but real OpenRent listings essentially
    # never carry an inward code (verified this session: 0/4019) - see
    # councils.py's module docstring, limitation 3 - so listing_postcodes
    # (the outward-only set already built above for EPC/exemptions
    # pre-filtering) is also resolved via the outcode-level fallback, which
    # gives a council (when the outward code doesn't straddle two
    # authorities) but never a ward.
    console.print("\n[bold]Council/ward resolution[/bold]")
    listing_full_postcodes = {
        l.address.postcode for l in listings
        if l.address.postcode_outward and l.address.postcode_inward
    }
    if args.resolve_councils:
        if listing_full_postcodes:
            to_fetch = postcode_areas_needing_fetch(conn, listing_full_postcodes)
            if to_fetch:
                console.print(f"Resolving {len(to_fetch)} full postcode(s) via postcodes.io...")
                n_cached = upsert_postcode_areas(conn, fetch_postcode_areas(to_fetch))
                record_postcode_area_fetches(conn, to_fetch)
                console.print(f"Resolved and cached {n_cached} full postcode(s) (council + ward)")
        if listing_postcodes:
            to_fetch_ow = postcode_areas_needing_fetch(conn, listing_postcodes)
            if to_fetch_ow:
                console.print(f"Resolving {len(to_fetch_ow)} outward code(s) via postcodes.io/outcodes (council only)...")
                n_cached_ow = upsert_postcode_areas(conn, fetch_outcode_areas(to_fetch_ow))
                record_postcode_area_fetches(conn, to_fetch_ow)
                console.print(f"Resolved and cached {n_cached_ow} outward code(s)")
        if not (listing_full_postcodes or listing_postcodes):
            console.print("[dim]No listing carries a postcode at all - nothing to resolve.[/dim]")

    postcode_areas = load_postcode_areas(conn, postcodes=listing_full_postcodes | listing_postcodes)
    if postcode_areas:
        n_full = sum(1 for k in postcode_areas if len(k) > 4)  # a full-postcode key is always longer than any outward code
        n_wards = sum(1 for a in postcode_areas.values() if a.ward)
        console.print(
            f"{len(postcode_areas)} postcode(s)/outward code(s) resolved to a council ({n_full} at full-postcode "
            f"precision, {n_wards} with a ward too) - feeds the council (snapshot) column and ward-only "
            "designations in --schemes"
        )
    else:
        console.print("[dim]No council/ward resolution cached for these listings - pass --resolve-councils.[/dim]")

    # A free gazetteer (see linkage.AddressIndex.known_street_keys): lets
    # check_no_epc/check_advertised_room_count_inconsistency/street_level_
    # discrepancy_flags all stop asserting anything about a "street" that's
    # actually a locality name OpenRent's location field returned with no
    # real street at all - only available when EPC data was loaded, since
    # that's the only real-address corpus large enough to serve as one.
    street_gazetteer = epc_index.known_street_keys if epc_index is not None else None

    # Built once, reused everywhere a listing needs to be looked up by id -
    # every consumer below (street-count, room-count, cheap-room) shares
    # this same, unchanging `listings` list for the rest of the run.
    listing_by_id = {l.listing_id: l for l in listings}

    council_resolver = _CouncilResolver(conn)

    def _resolve_area(listing):
        return resolve_area(listing, postcode_areas, council_resolver)

    # --- 4. Triage -------------------------------------------------------
    console.print("\n[bold]Triaging[/bold]")
    index, licences_by_key = load_licence_index(conn, postcode_outward=listing_postcodes)
    if index.snapshot_date:
        oldest_age = (dt.date.today() - index.snapshot_date).days
        console.print(f"Index snapshot floor: {index.snapshot_date.isoformat()} ({oldest_age} days old)")

    n_epc_matched = 0
    n_epc_street = 0
    n_geo_matched = 0
    n_geo_street = 0
    results = []
    # Which specific EpcRecord (if any) evidences a MEES_BREACH for this
    # listing - captured here, at the one point in the pipeline both the
    # direct and geo-matched EPC candidates are in hand, so the live cross-
    # check below never has to re-derive "which building" from a Flag
    # object alone (Flag carries no address/uprn - see its own docstring).
    # Only ever the single-building route (check_mees_epc); check_mees_
    # street_level's aggregate route has no one address to re-check live,
    # the same asymmetry that route already has with exempt_uprns.
    mees_epc_by_listing_id: dict[str, EpcRecord] = {}
    for listing in listings:
        epc_record = epc_street = None
        if epc_index is not None:
            epc_record = best_match(epc_index, epc_by_key, listing.address, min_posterior=args.epc_match_min_score)
            if epc_record is not None:
                n_epc_matched += 1
            else:
                # No confident single-building match (the common case - see
                # epc.EpcStreetMatch's docstring) but the street might still
                # have EPC coverage worth a hedged, aggregate comparison.
                epc_street = street_level_epc_context(epc_index, epc_by_key, listing.address)
                if epc_street is not None:
                    n_epc_street += 1

        geo_epc_match = None
        if uprn_index is not None and listing.lat is not None and listing.lng is not None:
            # listing.epc_band: the advert's own self-reported EPC rating
            # (openrent_hmo_scraper's Features table - real gap closed
            # this session, previously always None) re-weights candidate
            # scoring towards whichever nearby building's OWN band agrees
            # with it - see geo_match_epc's own docstring for why this can
            # correct a confident match landing on the wrong (but nearer)
            # building when the map pin itself is off, the exact Ferndale
            # Avenue failure mode found earlier this session.
            geo_epc_match = geo_match_epc(
                listing.lat, listing.lng, uprn_index, epc_by_uprn, listing_epc_band=listing.epc_band,
            )
            if geo_epc_match.matched is not None:
                n_geo_matched += 1
            elif geo_epc_match.street_match is not None:
                n_geo_street += 1

        # Direct match preferred over geo when both happen to be band F/G
        # for the same listing (rare - the two routes fire independently,
        # see triage_listing's own docstring) - either is a legitimate
        # single address to live-recheck, so picking one is a scope
        # simplification, not a correctness gap.
        for candidate in (epc_record,):  # not the pin's nearest building: the pin doesn't decide
            if candidate is not None and (candidate.current_band or "").strip().upper()[:1] in MEES_FLOOR_BANDS:
                mees_epc_by_listing_id[listing.listing_id] = candidate
                break

        # Resolved via --resolve-councils (councils.py) when cached, else
        # both fall back to None - required_licences/Designation.covers
        # already treat that as "match on postcode_outward geography alone",
        # exactly the previous unconditional behaviour.
        area = _resolve_area(listing)
        results.append(
            triage_listing(
                listing, index, licences_by_key, designations,
                epc=epc_record,
                epc_street=epc_street,
                epc_index=epc_index,
                # The map pin only directs the search (Street View starts near it); it
                # never decides which building a finding is about, because it isn't
                # necessarily where the home is. So the pin -> nearest building route
                # produces no findings.
                geo_epc_match=None,
                exempt_uprns=exempt_uprns,
                council=area.council if area else None,
                ward=area.ward if area else None,
                plausible_dwellings=args.plausible_dwellings,
                first_seen=first_seen_by_id.get(listing.listing_id),
                sibling_sharing=sibling_sharing_by_id.get(listing.listing_id),
            )
        )
    # --- 4a. Live EPC register cross-check (optional) -----------------------
    # Both checks below only ever fire from a point-in-time --epc-csv
    # snapshot (check_no_epc: the WHOLE street has zero LOCAL EPC records;
    # check_mees_epc: the matched record's LOCAL band is F/G) - a
    # certificate lodged, or re-lodged with a better band, after that
    # snapshot was taken looks identical, locally, to "never registered"/
    # "still failing". A live find-energy-certificate.service.gov.uk
    # search answers "is that still true right now" for exactly the
    # listings already flagged on that basis - see epc_register.py's
    # module docstring for why this is used despite its robots.txt
    # disallowing generic crawlers (only already-flagged listings, heavily
    # deduped, cached, and capped - never speculative). Both targets share
    # ONE fetch budget (--live-epc-check-limit) since both hit the same
    # endpoint - a run doesn't get double the "low volume" allowance just
    # because it flagged both kinds.
    n_no_epc_before = sum(1 for r in results for f in r.flags if f.kind == FlagKind.NO_EPC)
    n_mees_before = sum(1 for r in results for f in r.flags if f.kind == FlagKind.MEES_BREACH)
    n_live_suppressed = n_live_confirmed = n_mees_suppressed = n_mees_confirmed = 0
    if args.live_epc_check and (n_no_epc_before or n_mees_before):
        console.print("\n[bold]Live EPC register cross-check[/bold]")

        no_epc_by_street: dict[tuple, list] = defaultdict(list)
        for r in results:
            if any(f.kind == FlagKind.NO_EPC for f in r.flags):
                no_epc_by_street[(r.listing.address.postcode_outward, r.listing.address.street_key)].append(r)

        # Keyed on the MATCHED EPC record's own address, not the listing's -
        # that record always carries a real, complete address (the listing's
        # own text is exactly what a MEES_BREACH match didn't need to rely
        # on). One (result, epc_record) pair per MEES-flagged listing.
        mees_by_street: dict[tuple, list] = defaultdict(list)
        for r in results:
            if not any(f.kind == FlagKind.MEES_BREACH for f in r.flags):
                continue
            epc_rec = mees_epc_by_listing_id.get(r.listing.listing_id)
            if epc_rec is not None:
                mees_by_street[(epc_rec.address.postcode_outward, epc_rec.address.street_key)].append((r, epc_rec))

        # Town guesses are keyed on postcode-outward, not per-street, so
        # this is computed once for the whole run rather than re-scanning
        # epc_by_key (potentially thousands of records) per street group -
        # only needed for no_epc_by_street (mees_by_street already has a
        # real address per group to guess its own town from).
        town_by_postcode_outward: dict[str, str] = {}
        if no_epc_by_street and epc_by_key:  # only no_epc's fallback needs this - skip the scan otherwise
            for rec in epc_by_key.values():
                po = rec.address.postcode_outward
                if po and po not in town_by_postcode_outward:
                    town = guess_town_from_address(rec.address.raw)
                    if town:
                        town_by_postcode_outward[po] = town

        # One search per distinct street, never per listing - a street with
        # 40 flagged listings costs exactly one live request. search_key_
        # by_no_epc_group/search_key_by_mees_group map back to whichever
        # group each search_key resolves - both draw from the same shared
        # search_spec_by_key/distinct_keys, so a street flagged under BOTH
        # checks (rare, but possible) is still only searched once.
        search_spec_by_key: dict[str, tuple] = {}
        search_key_by_no_epc_group: dict[tuple, str] = {}
        for group_key, group in no_epc_by_street.items():
            postcode_outward, street_key = group_key
            listing0 = group[0].listing
            full_postcode = listing0.address.postcode
            if full_postcode and listing0.address.postcode_inward:
                key = f"pc:{normalise_postcode_key(full_postcode)}"
                search_key_by_no_epc_group[group_key] = key
                search_spec_by_key[key] = ("postcode", full_postcode)
                continue
            # Fallback: street name (best-effort - the first comma segment
            # of the listing's own raw text, OpenRent's usual "Street,
            # District" shape) + town guessed from any EPC record sharing
            # this postcode-outward area (never from the listing's own
            # text - see epc_register.guess_town_from_address's docstring).
            if not street_key or postcode_outward not in town_by_postcode_outward:
                continue
            street_name = listing0.address.raw.split(",")[0].strip() if listing0.address.raw else None
            town = town_by_postcode_outward[postcode_outward]
            if street_name:
                key = f"st:{street_key}|{town.upper()}"
                search_key_by_no_epc_group[group_key] = key
                search_spec_by_key[key] = ("street", street_name, town)

        search_key_by_mees_group: dict[tuple, str] = {}
        for group_key, group in mees_by_street.items():
            postcode_outward, street_key = group_key
            _, epc_rec0 = group[0]
            if not street_key or not epc_rec0.address.raw:
                continue
            town = guess_town_from_address(epc_rec0.address.raw)
            street_name = epc_rec0.address.raw.split(",")[0].strip()
            if town and street_name:
                key = f"st:{street_key}|{town.upper()}"
                search_key_by_mees_group[group_key] = key
                search_spec_by_key.setdefault(key, ("street", street_name, town))

        distinct_keys = set(search_spec_by_key)
        to_fetch_all = live_epc_needing_fetch(conn, distinct_keys, max_age_days=args.live_epc_max_age_days)
        # Alphabetical is only for reproducibility, not priority - it does
        # not starve later-alphabet streets: once a street is checked,
        # record_live_epc_fetches marks it fresh, so live_epc_needing_fetch
        # excludes it from to_fetch_all on the NEXT run, letting other
        # streets rise to the top of this same cap. Coverage rotates across
        # repeated runs on its own; it does not rotate within one run.
        to_fetch = set(sorted(to_fetch_all)[: args.live_epc_check_limit])
        # Genuinely needed a live check but got capped out this run - NOT
        # the same as "checked live and found nothing". Real bug found and
        # fixed this session: the NO_EPC resolution below used to treat
        # "no cached rows for this search_key" as confirmed absence
        # unconditionally, which silently mislabelled a capped-out (never
        # actually searched) street as "[live-confirmed]" - see that
        # loop's own comment.
        capped_out_keys = to_fetch_all - to_fetch
        n_skipped_cap = len(capped_out_keys)
        if n_skipped_cap:
            console.print(
                f"[dim]{n_skipped_cap} street(s) skipped this run (--live-epc-check-limit "
                f"{args.live_epc_check_limit}) - will be picked up on a later run.[/dim]"
            )
        n_uncoverable = (
            (len(no_epc_by_street) - len(search_key_by_no_epc_group))
            + (len(mees_by_street) - len(search_key_by_mees_group))
        )
        if n_uncoverable > 0:
            console.print(f"[dim]{n_uncoverable} street(s) had no full postcode and no guessable town - skipped.[/dim]")
        for key in sorted(to_fetch):
            spec = search_spec_by_key[key]
            live_rows = (
                search_epc_by_postcode(spec[1]) if spec[0] == "postcode" else search_epc_by_street(spec[1], spec[2])
            )
            upsert_live_epc_results(conn, key, live_rows)
        if to_fetch:
            record_live_epc_fetches(conn, to_fetch)
            console.print(f"Checked {len(to_fetch)} street(s)/postcode(s) live")

        live_results = load_live_epc_results(conn, distinct_keys)

        # Precomputed once, not re-scanned per listing inside the no_epc
        # loop below (was an O(no_epc listings x cached exemptions) scan -
        # cached_exemptions can be large across a run's full postcode set).
        exempt_street_keys = {ex.address.street_key for ex in cached_exemptions} if cached_exemptions else set()

        # --- NO_EPC resolution: any live match at all defeats the flag ----
        for group_key, group in no_epc_by_street.items():
            key = search_key_by_no_epc_group.get(group_key)
            # A key that's genuinely capped out this run (needed a check,
            # never got one - see capped_out_keys' own comment above) must
            # NOT be treated as "checked, found nothing": load_live_epc_
            # results returns [] identically for "never searched" and for
            # "searched, zero results", and match_live_epc(..., []) is
            # None either way - checked_live disambiguates the two so a
            # merely-capped street is left untouched instead of wrongly
            # marked [live-confirmed].
            checked_live = key is not None and key not in capped_out_keys
            live_rows = live_results.get(key, []) if checked_live else []
            for r in group:
                match = match_live_epc(r.listing.address, live_rows) if live_rows else None
                if match is not None:
                    # A live certificate exists after all - our local
                    # snapshot was simply stale. Suppress rather than keep
                    # a flag we now know is a false positive.
                    r.flags = [f for f in r.flags if f.kind != FlagKind.NO_EPC]
                    n_live_suppressed += 1
                    status = "expired" if match.expired else "valid"
                    console.print(
                        f"[dim]Suppressed NO_EPC for {r.listing.listing_id}: live match found "
                        f"({match.rating}, {status}, {match.certificate_url})[/dim]"
                    )
                elif checked_live:
                    # Live search genuinely ran (this run or a fresh-enough
                    # earlier one) and found nothing matching - corroborates
                    # the local finding rather than just trusting it.
                    if r.listing.address.street_key in exempt_street_keys:
                        exemption_note = "; a PRS exemption is registered on this street (may not be this property)"
                    else:
                        exemption_note = "; no PRS exemption registered on this street either"
                    for f in r.flags:
                        if f.kind == FlagKind.NO_EPC:
                            # Append to the list - a real bug found and
                            # fixed this session: f"{f.evidence}; ..."
                            # stringifies the WHOLE LIST (e.g. "['a', 'b'];
                            # ...") and reassigning that to f.evidence
                            # silently replaces a list[str] with one
                            # mangled string, which store.insert_flags then
                            # json.dumps()'s as a JSON string rather than
                            # an array - anything reading it back as a list
                            # afterwards would iterate its characters.
                            f.evidence.append(
                                "Live find-energy-certificate.service.gov.uk search also found "
                                f"nothing{exemption_note} [live-confirmed]"
                            )
                    n_live_confirmed += 1

        # --- MEES_BREACH resolution: only an IMPROVED, VALID live band ----
        # defeats the flag - a live match still showing F/G, or an expired
        # one of any band (not legally sufficient proof of current
        # compliance - see epc_register.py's module docstring), leaves the
        # local finding standing, just corroborated rather than trusted
        # blind. Unlike NO_EPC, "no live match found" here is genuinely
        # inconclusive (not corroborating evidence - it says nothing about
        # the band either way, e.g. the live search's address-matching
        # simply missed it), so it is never mislabelled [live-confirmed] -
        # match_live_epc already requires an actual matched row for both
        # branches below, so a capped-out key (empty live_rows) can never
        # reach either one; n_mees_inconclusive makes that visible in the
        # run's own reporting instead of silently looking identical to
        # "not checked at all".
        n_mees_inconclusive = 0
        for group_key, group in mees_by_street.items():
            key = search_key_by_mees_group.get(group_key)
            checked_live = key is not None and key not in capped_out_keys
            live_rows = live_results.get(key, []) if checked_live else []
            for r, epc_rec in group:
                match = match_live_epc(epc_rec.address, live_rows) if live_rows else None
                improved = (
                    match is not None and not match.expired
                    and match.rating.strip().upper()[:1] not in MEES_FLOOR_BANDS
                )
                if improved:
                    r.flags = [f for f in r.flags if f.kind != FlagKind.MEES_BREACH]
                    n_mees_suppressed += 1
                    console.print(
                        f"[dim]Suppressed MEES_BREACH for {r.listing.listing_id}: live re-certification "
                        f"found (now band {match.rating}, valid, {match.certificate_url})[/dim]"
                    )
                elif match is not None:
                    for f in r.flags:
                        if f.kind == FlagKind.MEES_BREACH:
                            status = "expired" if match.expired else "valid"
                            # append, not reassign - see the NO_EPC branch's
                            # own comment above on the bug this avoids.
                            f.evidence.append(
                                f"Live find-energy-certificate.service.gov.uk search found the same "
                                f"band ({match.rating}, {status}) [live-confirmed]"
                            )
                    n_mees_confirmed += 1
                elif checked_live:
                    n_mees_inconclusive += 1

        n_no_epc_after = sum(1 for r in results for f in r.flags if f.kind == FlagKind.NO_EPC)
        n_mees_after = sum(1 for r in results for f in r.flags if f.kind == FlagKind.MEES_BREACH)
        if n_no_epc_before:
            console.print(
                f"NO_EPC flags: {n_no_epc_before} before live check -> {n_no_epc_after} after "
                f"({n_live_suppressed} suppressed as false positives - a live certificate exists; "
                f"{n_live_confirmed} corroborated live - genuinely no certificate found)"
            )
        if n_mees_before:
            console.print(
                f"MEES_BREACH flags: {n_mees_before} before live check -> {n_mees_after} after "
                f"({n_mees_suppressed} suppressed - a live re-certification shows an improved, valid band; "
                f"{n_mees_confirmed} corroborated live - band F/G confirmed still current; "
                f"{n_mees_inconclusive} inconclusive - live search ran but didn't match this exact address)"
            )

    n_flags = insert_flags(conn, run_id, results)
    n_clean = sum(1 for r in results if not r.flags)
    console.print(f"{n_flags} flag(s) recorded across {len(listings)} listing(s) ({n_clean} clean)")
    if epc_index is not None:
        console.print(
            f"EPC matched: {n_epc_matched}/{len(listings)} listing(s) (min posterior {args.epc_match_min_score}); "
            f"street-level EPC context available for a further {n_epc_street}/{len(listings)}"
        )
    if uprn_index is not None:
        console.print(
            f"Geo-matched via UPRN: {n_geo_matched}/{len(listings)} listing(s) confidently (a second, "
            f"independent identity route - see uprn.py); geo-aggregate context for a further "
            f"{n_geo_street}/{len(listings)}"
        )

    # --- 4b. Second pass: stale-ground-truth flags, reported separately ----
    if args.second_pass:
        n_stale_listings = sum(1 for r in results if r.absence and r.absence.stale)
        second_pass_results = []
        for r in results:
            area = _resolve_area(r.listing)
            extra = second_pass_stale_flags(
                r, designations, council=area.council if area else None, ward=area.ward if area else None,
            )
            if extra:
                second_pass_results.append(TriageResult(
                    listing=r.listing, flags=extra, best_match=r.best_match, absence=r.absence
                ))
        n_second = insert_flags(conn, f"{run_id}-secondpass", second_pass_results) if second_pass_results else 0
        console.print(
            f"Second pass: {n_stale_listings} listing(s) had a stale-register absence gate; "
            f"{n_second} provisional flag(s) recorded (run {run_id}-secondpass)"
        )

    # --- 4c. Street-level discrepancy: pigeonhole count, no address match --
    # N structurally-licensable adverts on a street vs M licences the
    # register holds for it - independent of whether any individual advert
    # can be matched to a specific building. Also reported under
    # street_level_aggregate=True, in its own section. portfolio_holders is
    # computed here (not just in the Portfolio concentration section below)
    # so street_level_discrepancy_flags can note when a known large-scale
    # operator already holds licences on a shortfall street.
    portfolio_df = portfolio_concentration(conn, top_n=10)
    portfolio_holders = set(portfolio_df["licence_holder"]) if not portfolio_df.empty else set()

    def _record_standalone_flags(flags: list, suffix: str) -> int:
        """Group a flat flag list back into per-listing TriageResults and
        insert under its own run_id suffix - reuses the module-level
        listing_by_id built once above, not a fresh O(n) dict per call."""
        if not flags:
            return 0
        by_listing: dict[str, list] = defaultdict(list)
        for f in flags:
            by_listing[f.listing_id].append(f)
        results = [
            TriageResult(listing=listing_by_id[lid], flags=fs, best_match=None, absence=None)
            for lid, fs in by_listing.items() if lid in listing_by_id
        ]
        return insert_flags(conn, f"{run_id}-{suffix}", results) if results else 0

    street_flags = street_level_discrepancy_flags(
        listings, index, designations, council=None,
        licences=licences_by_key, portfolio_holders=portfolio_holders,
        street_gazetteer=street_gazetteer,
        epc_index=epc_index,
        first_seen_by_id=first_seen_by_id,
        sibling_sharing_by_id=sibling_sharing_by_id,
    )
    n_street = _record_standalone_flags(street_flags, "streetcount")
    console.print(f"Street-count discrepancy: {n_street} flag(s) recorded (run {run_id}-streetcount)")

    # --- 4d. Advertised room-count inconsistency: sibling room-ads vs -----
    # declared bedrooms (see check_advertised_room_count_inconsistency).
    room_count_flags = check_advertised_room_count_inconsistency(
        listings, street_gazetteer=street_gazetteer,
    )
    n_room_count = _record_standalone_flags(room_count_flags, "roomcount")
    console.print(f"Advertised room-count inconsistency: {n_room_count} flag(s) recorded (run {run_id}-roomcount)")

    # --- 4e. Cheap-room outlier: self-referential local rent plausibility -
    cheap_room_flags = check_cheap_room_outlier(listings)
    n_cheap_room = _record_standalone_flags(cheap_room_flags, "cheaproom")
    console.print(f"Cheap-room outliers: {n_cheap_room} flag(s) recorded (run {run_id}-cheaproom)")

    # Every run_id this invocation actually produced - shared by the
    # top-level rollup and the flagged-landlords section below, both of
    # which need this run's complete, live picture across every flag type
    # (see property_rollup/flagged_landlord_concentration's own docstrings
    # for why an unfiltered read over all historical runs is wrong).
    all_run_ids = [run_id]
    if args.second_pass:
        all_run_ids.append(f"{run_id}-secondpass")
    if street_flags:
        all_run_ids.append(f"{run_id}-streetcount")
    if room_count_flags:
        all_run_ids.append(f"{run_id}-roomcount")
    if cheap_room_flags:
        all_run_ids.append(f"{run_id}-cheaproom")

    # --- 5. Overview -----------------------------------------------------------
    # A quick-scan summary before any detailed table: how much was found,
    # at what severity, and which check types are actually contributing.
    # Computed once here (property_rollup with no top_n cap) and reused
    # below for the Top-level ranked results table, so the two never
    # disagree about totals due to two separate queries drifting apart.
    # Computed once and threaded through every property_rollup call below
    # (this one, "new since last run", and the CSV export re-derives from
    # `rollup` rather than re-querying) - detect_relistings does its own
    # O(n^2) pairwise scan per street group, so there is no reason to pay
    # for it more than once per pipeline run.
    relistings = detect_relistings(conn, max_gap_days=30)
    rollup = property_rollup(
        conn, run_ids=all_run_ids, min_score=args.second_pass_min_score,
        min_severity=args.min_severity, group_by_agent=args.group_by_agent, top_n=1_000_000,
        relistings=relistings,
    )
    sev_df = flag_severity_breakdown(
        conn, run_ids=all_run_ids, min_score=args.second_pass_min_score, min_severity=args.min_severity,
    )
    kind_df = flag_kind_breakdown(
        conn, run_ids=all_run_ids, min_score=args.second_pass_min_score, min_severity=args.min_severity,
    )

    # Listing counts, not raw flag counts, so this line is directly
    # comparable to "N flagged properties" above it - a listing with both
    # a STRONG and an INFO flag counts under both severities here (see
    # flag_severity_breakdown's own docstring), so these three numbers can
    # sum to more than N when properties carry mixed-severity evidence,
    # never to less.
    sev_counts = {row["severity"]: int(row["n_listings"]) for _, row in sev_df.iterrows()}
    sev_summary = " · ".join(
        f"[{SEVERITY_STYLE.get(s, '')}]{sev_counts.get(s, 0)} {s.upper()}[/{SEVERITY_STYLE.get(s, '')}]"
        if sev_counts.get(s, 0) else f"0 {s.upper()}"
        for s in ("strong", "review", "info")
    )
    min_sev_note = f" (--min-severity {args.min_severity}: lower tiers dropped, not just hidden)" if args.min_severity else ""
    console.print(Panel(
        f"[bold]{len(listings)}[/bold] listing(s) triaged\n"
        f"[bold]{len(rollup)}[/bold] flagged propert{'y' if len(rollup) == 1 else 'ies'} "
        f"(p_joint >= {args.second_pass_min_score}){min_sev_note}\n"
        f"Properties with a flag at each severity: {sev_summary}",
        title="[bold]Overview[/bold]", border_style="blue", expand=False,
    ))

    if not kind_df.empty:
        console.print("[bold]By flag kind[/bold] (breadth-ordered: distinct listings, not raw flag count)")
        k_table = Table(box=box.SIMPLE_HEAVY)
        for col in ("Kind", "Listings", "Flags", "Avg p_joint", "Max p_joint"):
            k_table.add_column(col)
        for _, row in kind_df.iterrows():
            k_table.add_row(
                row["kind"], str(row["n_listings"]), str(row["n_flags"]),
                f"{row['avg_p_joint']:.2f}", f"{row['max_p_joint']:.2f}",
                style=SEVERITY_STYLE.get(row["top_severity"], ""),
            )
        console.print(k_table)

    def _format_evidence(raw: object) -> str:
        """flags.evidence is stored as a JSON-encoded list (see
        store.insert_flags) - property_rollup's top_evidence/review_queue's
        evidence pass that JSON straight through unparsed, since store.py
        has no reason to know how a caller wants it displayed. Joined with
        " | " here rather than left as a JSON array literal, which is what
        actually made this worth adding: the reasoning behind a flag was
        already being computed by every check in triage.py and stored in
        full, just never rendered anywhere a reviewer would see it."""
        if raw is None or (isinstance(raw, float) and pd.isna(raw)):
            return ""
        try:
            lines = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            return str(raw)
        return " | ".join(str(line) for line in lines)

    def _format_snapshot_date(value: object) -> str:
        if value is None or pd.isna(value):
            return "-"
        return value.date().isoformat() if hasattr(value, "date") else str(value)

    def _url_cell(url: object) -> Text | str:
        """A Rich Text carrying an OSC 8 hyperlink to the FULL url, with
        the visible text still subject to the column's own no_wrap +
        overflow="ellipsis" (see _render_rollup_table's URL column). A
        plain truncated string is a dead end - "…" is not a valid URL, so
        cutting a ~90-char OpenRent link down to fit the column left no
        way to actually reach the listing from the table itself, only from
        --csv-out's CSV. Wrapping it in a link style keeps the row
        readable AND clickable in any terminal that renders OSC 8 links
        (iTerm2, Windows Terminal, VS Code, kitty, GNOME Terminal, ...):
        the escape sequence carries the untruncated URL regardless of how
        much of the visible text the column ends up showing. Terminals
        without OSC 8 support just show the (harmless) plain truncated
        text, exactly like before this existed."""
        s = str(url) if url and pd.notna(url) else ""
        return Text(s, style=f"link {s}") if s else ""

    def _confidence_cell(p_identity, p_breach, p_joint) -> str:
        """"identity x breach = joint", not a bare joint figure - see the
        standing legend printed above the Top-level ranked results table
        for why this split matters: severity (a separate column) is a
        fixed statement about the STATUTE once a check's own trigger
        condition is met, independent of confidence; these three numbers
        are the evidentiary confidence, and a low joint figure can come
        from either factor - showing both, not just the product, is the
        whole point (a STRONG-severity mees_breach can legitimately show
        p_identity=0.57, p_breach=0.65 (fixed once the band is confirmed),
        joint=0.37 - low confidence in THIS identification, not a claim
        the breach itself is minor)."""
        if pd.isna(p_identity) or pd.isna(p_breach):
            return f"{p_joint:.2f}"
        return f"{p_identity:.2f}×{p_breach:.2f}={p_joint:.2f}"

    def _render_rollup_table(df) -> Table:
        """Shared renderer for property_rollup output - used by both the
        Top-level ranked results table and the New-since-last-run table,
        so the two never drift apart in column layout."""
        t = Table(box=box.SIMPLE_HEAVY, show_lines=True)
        for col in ("identity×breach=joint", "sev (statute)", "#kinds", "#ads", "address", "agent", "rent pcm", "beds", "council (snapshot)", "reasons"):
            t.add_column(col)
        # no_wrap + ellipsis, not overflow="fold": folding a ~90-char URL
        # into this table's narrow remaining width wraps it one or two
        # characters per line, turning it into an unreadable, unselectable
        # vertical ladder rather than a URL a reviewer can read or copy.
        # Ellipsis-truncating keeps every row one line; the untruncated URL
        # is always available via --csv-out's properties.csv.
        t.add_column("URL", no_wrap=True, overflow="ellipsis", max_width=48)
        for _, row in df.iterrows():
            # escape() every free-text field: reasons deliberately contains
            # literal "[provisional]"/"[street-level]" tags (see property_
            # rollup's docstring), and address/agent come from scraped/
            # registry text neither of us controls - Rich's Table.add_row
            # otherwise parses "[...]" as console markup and silently
            # swallows anything it doesn't recognise as a style name.
            council = row.get("council") or "-"
            snapshot = _format_snapshot_date(row.get("register_snapshot_date"))
            n_ads = int(row["n_listing_ids"]) if pd.notna(row.get("n_listing_ids")) else 1
            reasons = str(row["reasons"])
            # detect_relistings' signal, joined in by property_rollup
            # (_add_relisting_signal) - context for the reviewer, never a
            # score input (see that function's own docstring on why).
            n_relisting = int(row["n_relisting_pairs"]) if pd.notna(row.get("n_relisting_pairs")) else 0
            if n_relisting:
                landlord_note = "same landlord" if row.get("relisting_same_landlord") else "landlord unconfirmed"
                reasons += f" [relisted after a gap x{n_relisting}, {landlord_note}]"
            t.add_row(
                _confidence_cell(row.get("top_p_identity"), row.get("top_p_breach"), row["max_p_joint"]),
                str(row["top_severity"]), str(row["n_distinct_flag_kinds"]),
                str(n_ads) if n_ads > 1 else "-",
                escape(str(row["address_raw"] or "")[:36]),
                escape(str(row["agent_name"] or "-")[:18]),
                f"{row['rent_pcm']:.0f}" if pd.notna(row.get("rent_pcm")) else "-",
                str(int(row["bedrooms"])) if pd.notna(row.get("bedrooms")) else "-",
                escape(f"{council} ({snapshot})"),
                escape(reasons), _url_cell(row["url"]),
                style=SEVERITY_STYLE.get(row["top_severity"], ""),
            )
        return t

    # --- 6. Top-level ranked results: one row per listing, every flag -----
    # kind that fired for it in one place - see property_rollup's own
    # docstring for why corroboration across flag kinds is shown as a
    # separate n_distinct_flag_kinds column rather than folded into a
    # fabricated combined probability. This is the primary table for
    # reviewing results; --detail unlocks the per-check-type breakdowns
    # the Overview above already summarises, for auditing a specific number.
    group_note = " grouped by agent" if args.group_by_agent else ""
    console.print(
        "\n[dim]sev (statute) is how serious the flagged kind is IF true - fixed per check type "
        "(e.g. a confirmed sub-floor EPC band is always STRONG), independent of confidence. "
        "identity×breach=joint is that confidence: identity = chance this is the right property; "
        "breach = chance the described issue is real given the identification is correct. A low "
        "joint score can come from either factor - shown separately so you can tell which. #ads is "
        "how many separate ad postings (room-ads for one shared house, or relistings months apart) "
        "were merged into this one property row - see property_rollup's docstring.[/dim]"
    )
    console.print(
        f"\n[bold magenta]Top-level ranked results[/bold magenta] (p_joint >= "
        f"{args.second_pass_min_score}, top {args.queue_limit} of {len(rollup)}){group_note} - ranked by "
        "strongest flag; severity/kind-count shown, never multiplied into one score (see docstring)"
    )
    if rollup.empty:
        console.print("[dim]None.[/dim]")
    else:
        console.print(_render_rollup_table(rollup.head(args.queue_limit)))
        if len(rollup) > args.queue_limit:
            console.print(f"[dim]... and {len(rollup) - args.queue_limit} more (see Overview totals above)[/dim]")

    # --- 6b. New since last run --------------------------------------------
    # Uses the store's full observation/flag history (already accumulated
    # across every invocation - see store.py's module docstring) to find
    # what changed since the last time this pipeline ran, cutting repeat-
    # review effort: a reviewer who cleared yesterday's queue doesn't want
    # to re-scan today's for the same properties.
    runs_df = list_pipeline_runs(conn)
    prior_runs = runs_df[runs_df["base_run_id"] != run_id]
    if prior_runs.empty:
        console.print(
            "\n[bold]New since last run[/bold] - [dim]no prior run recorded yet; "
            "everything above is this pipeline's first result.[/dim]"
        )
    else:
        previous_run_id = prior_runs.iloc[0]["base_run_id"]
        previous_run_ids = [
            previous_run_id, f"{previous_run_id}-secondpass", f"{previous_run_id}-streetcount",
            f"{previous_run_id}-roomcount", f"{previous_run_id}-cheaproom",
        ]
        previous_rollup = property_rollup(
            conn, run_ids=previous_run_ids, min_score=args.second_pass_min_score,
            min_severity=args.min_severity, top_n=1_000_000, relistings=relistings,
        )
        previously_flagged_ids = set(previous_rollup["listing_id"]) if not previous_rollup.empty else set()
        new_rollup = rollup[~rollup["listing_id"].isin(previously_flagged_ids)]
        console.print(
            f"\n[bold]New since last run[/bold] (vs {previous_run_id}): "
            f"[bold]{len(new_rollup)}[/bold] propert{'y' if len(new_rollup) == 1 else 'ies'} "
            "flagged now that weren't flagged last time"
        )
        if new_rollup.empty:
            console.print("[dim]None - nothing new.[/dim]")
        else:
            console.print(_render_rollup_table(new_rollup.head(args.queue_limit)))
            if len(new_rollup) > args.queue_limit:
                console.print(f"[dim]... and {len(new_rollup) - args.queue_limit} more[/dim]")

    # --- 7. Review queue (confirmed) -------------------------------------------
    # The one table always shown in full regardless of --detail: first-pass,
    # gate-respected flags need no register-staleness or street-aggregate
    # hedging, so they're the highest-precision evidence this pipeline
    # produces - never merged with the (hedged, --detail-only) tables below,
    # so a caveated flag can never visually masquerade as a confirmed one.
    def _queue_table(df) -> Table:
        t = Table(box=box.SIMPLE_HEAVY, show_lines=False)
        for col in ("identity×breach=joint", "kind", "sev (statute)", "address", "rent pcm", "beds", "statute", "council (snapshot)"):
            t.add_column(col)
        # See _render_rollup_table's URL column for why not overflow="fold".
        t.add_column("URL", no_wrap=True, overflow="ellipsis", max_width=48)
        for _, row in df.iterrows():
            council = row.get("council") or "-"
            snapshot = _format_snapshot_date(row.get("register_snapshot_date"))
            t.add_row(
                _confidence_cell(row.get("p_identity"), row.get("p_breach"), row["p_joint"]),
                row["kind"], row["severity"],
                escape(str(row["address_raw"] or "")[:48]),
                f"{row['rent_pcm']:.0f}" if pd.notna(row.get("rent_pcm")) else "-",
                str(int(row["bedrooms"])) if pd.notna(row.get("bedrooms")) else "-",
                escape(str(row["statute"] or "")[:40]),
                escape(f"{council} ({snapshot})"),
                _url_cell(row.get("url")),
                style=SEVERITY_STYLE.get(row["severity"], ""),
            )
        return t

    confirmed = review_queue(
        conn, min_score=args.min_score, limit=args.queue_limit,
        exclude_stale=True, exclude_street=True, run_id=run_id,
    )

    console.print(f"\n[bold]Review queue (confirmed)[/bold] (p_joint >= {args.min_score}, top {args.queue_limit})")
    if confirmed.empty:
        console.print("[dim]Nothing above threshold.[/dim]")
    else:
        console.print(_queue_table(confirmed))

    if not args.detail:
        console.print(
            "\n[dim]--detail not passed: skipping the per-check-type breakdown tables "
            "(provisional / street-count / room-count / cheap-room) already summarised above.[/dim]"
        )

    if args.detail and args.second_pass:
        # Its own, lower threshold: second-pass p_identity is already
        # discounted by staleness_discount, so reusing --min-score would
        # hide everything a heavily-stale register produces (see docstring
        # on --second-pass-min-score).
        provisional = review_queue(
            conn, min_score=args.second_pass_min_score, limit=args.queue_limit,
            only_stale=True, exclude_street=True, run_id=f"{run_id}-secondpass",
        )
        console.print(
            f"\n[bold yellow]Provisional flags[/bold yellow] (p_joint >= {args.second_pass_min_score}) "
            "- register snapshot known to be stale, absence ASSUMED not confirmed"
        )
        if provisional.empty:
            console.print("[dim]None.[/dim]")
        else:
            console.print(_queue_table(provisional))

    if args.detail:
        street_queue = review_queue(
            conn, min_score=args.second_pass_min_score, limit=args.queue_limit,
            only_street=True, run_id=f"{run_id}-streetcount",
        )
        console.print(
            f"\n[bold cyan]Street-count discrepancy flags[/bold cyan] (p_joint >= {args.second_pass_min_score}) "
            "- N likely HMOs advertised on a street vs M licences on record; no address match involved"
        )
        if street_queue.empty:
            console.print("[dim]None.[/dim]")
        else:
            console.print(_queue_table(street_queue))

        room_count_queue = review_queue(
            conn, min_score=args.second_pass_min_score, limit=args.queue_limit,
            only_street=True, run_id=f"{run_id}-roomcount",
        )
        console.print(
            f"\n[bold cyan]Advertised room-count inconsistency[/bold cyan] (p_joint >= {args.second_pass_min_score}) "
            "- more concurrently-advertised rooms than any single ad on the property admits to"
        )
        if room_count_queue.empty:
            console.print("[dim]None.[/dim]")
        else:
            console.print(_queue_table(room_count_queue))

        cheap_room_queue = review_queue(
            conn, min_score=0.0, limit=args.queue_limit, run_id=f"{run_id}-cheaproom",
        )
        console.print(
            "\n[bold cyan]Cheap-room outliers[/bold cyan] - priced well below the local median for "
            "room-only lets; a candidate for follow-up, not a conclusion"
        )
        if cheap_room_queue.empty:
            console.print("[dim]None.[/dim]")
        else:
            console.print(_queue_table(cheap_room_queue))

    # --- 8. Lapsed licences (register data alone, no listing needed) -------
    console.print("\n[bold]Lapsed licences[/bold] (per the register itself, as of today)")
    lapsed = lapsed_licences(conn, as_of=dt.date.today())
    console.print(f"{len(lapsed)} licence(s) past their expiry date across all loaded registers")
    if not lapsed.empty:
        l_table = Table(box=box.SIMPLE_HEAVY)
        for col in ("Council", "Expired", "Address"):
            l_table.add_column(col)
        for _, row in lapsed.head(10).iterrows():
            expires = row["expires"]
            expires_str = expires.date().isoformat() if hasattr(expires, "date") else str(expires)
            l_table.add_row(row["council"], expires_str, escape(str(row["address_raw"] or "")[:56]))
        console.print(l_table)
        if len(lapsed) > 10:
            console.print(f"[dim]... and {len(lapsed) - 10} more[/dim]")

    # --- 9. Portfolio concentration -----------------------------------------
    console.print("\n[bold]Portfolio concentration[/bold] (licence count, not an accusation)")
    if not portfolio_df.empty:
        p_table = Table(box=box.SIMPLE_HEAVY)
        for col in ("Holder", "Council", "Licences"):
            p_table.add_column(col)
        for _, row in portfolio_df.iterrows():
            p_table.add_row(escape(str(row["licence_holder"])), row["council"], str(row["n_licences"]))
        console.print(p_table)

    # --- 10. Relistings ------------------------------------------------------
    # Needs real longitudinal data to find anything - a store populated for
    # the first time today has every listing's first_seen == last_seen, so
    # this will typically be empty until the pipeline has been run on
    # multiple different days against the same scraper output history.
    console.print(
        "\n[bold]Candidate relistings[/bold] (same street/beds/type, disjoint observation windows)"
    )
    # Computed once, up in section 5 (Overview), and reused here - see that
    # computation's own comment.
    if relistings.empty:
        console.print(
            "[dim]None - needs the store to have been populated on more than one "
            "calendar day to find anything.[/dim]"
        )
    else:
        r_table = Table(box=box.SIMPLE_HEAVY)
        for col in ("street", "beds", "type", "earlier ad", "last seen", "later ad", "first seen", "gap (d)", "same landlord?"):
            r_table.add_column(col)
        for _, row in relistings.head(20).iterrows():
            r_table.add_row(
                f"{row['street_key']}, {row['postcode_outward'] or '-'}",
                str(row["bedrooms"]) if row["bedrooms"] is not None else "-",
                str(row["property_type"] or "-"),
                row["earlier_listing_id"], str(row["earlier_last_seen"]),
                row["later_listing_id"], str(row["later_first_seen"]),
                str(row["gap_days"]),
                "yes" if row["same_landlord"] else "unknown",
            )
        console.print(r_table)
        if len(relistings) > 20:
            console.print(f"[dim]... and {len(relistings) - 20} more[/dim]")

    # --- 11. Flagged-landlord clustering --------------------------------------
    # Backlog item 5 (landlord entity resolution) in miniature: no external
    # enrichment, just clustering this run's own flags by agent display name
    # (landlord_id turned out to be numerically identical to each listing's
    # own URL id on real data - see store.flagged_landlord_concentration's
    # docstring) - and scoped to this run's own run_ids rather than every
    # flag ever recorded (the same reasoning as review_queue's run_id filter).
    console.print(
        "\n[bold]Flagged landlords[/bold] (2+ distinct flagged listings under the same "
        "OpenRent agent display name - not a verified legal identity)"
    )
    landlords = flagged_landlord_concentration(
        conn, run_ids=all_run_ids, min_score=args.second_pass_min_score
    )
    if landlords.empty:
        console.print("[dim]None.[/dim]")
    else:
        l_table = Table(box=box.SIMPLE_HEAVY, show_lines=True)
        for col in ("Agent", "Flagged listings", "Distinct streets", "Flag kinds", "Max p_joint"):
            l_table.add_column(col)
        # store.flagged_landlord_concentration's "urls" is every flagged
        # listing's URL joined with "; " - up to 76 of them for one agent on
        # real data (see that function's own docstring). Rendering all of
        # them in one cell, even with overflow="fold", either produces a
        # column many hundreds of characters wide or (once Rich shrinks it
        # to fit the terminal) an unreadable one-or-two-character-per-line
        # ladder - the same "urls broken with newline breaks" failure as
        # the other tables, just worse here because the cell holds several
        # URLs, not one. Show only the first couple, no_wrap + ellipsis so
        # each still reads as a single line, and point at --csv-out for the
        # rest rather than trying to cram an unbounded list into a terminal
        # table at all.
        l_table.add_column("URLs (see landlords.csv for the full list)", no_wrap=True, overflow="ellipsis", max_width=64)
        for _, row in landlords.iterrows():
            urls = [u for u in str(row["urls"] or "").split("; ") if u]
            # The count goes first, not last: overflow="ellipsis" truncates
            # from the end, so a trailing "+N more" on a cell wider than
            # max_width would be silently cut off along with it - the exact
            # opposite of what a count-of-what's-hidden note is for.
            shown = f"{len(urls)} url(s) - first: {urls[0]}" if urls else ""
            # Linked to urls[0], not just displayed as text - see
            # _url_cell's own docstring for why a truncated plain string is
            # a dead end. Only reaches the FIRST url this way (the other
            # N-1 need --csv-out), but that beats a cell nothing in it can
            # click through to at all.
            cell = Text(shown, style=f"link {urls[0]}") if urls else ""
            l_table.add_row(
                escape(str(row["agent_name"])),
                str(row["n_flagged_listings"]), str(row["n_distinct_streets"]),
                str(row["flag_kinds"]), f"{row['max_p_joint']:.2f}",
                cell,
            )
        console.print(l_table)
        if not args.csv_out:
            console.print(
                "[dim]Pass --csv-out to get every flagged listing's URL per landlord "
                "(landlords.csv) - the table above truncates to the first 2.[/dim]"
            )

    # --- 11b. Splink probabilistic landlord entity resolution ----------------
    clusters_df = None
    if args.cluster_landlords:
        from landlord_radar.entity_resolution import cluster_landlord_entities

        console.print(
            "\n[bold]Splink landlord entity clusters[/bold] (probabilistic linkage across "
            "licence holders and OpenRent agents/phones)"
        )
        clusters_df = cluster_landlord_entities(conn, persist=True)
        flagged_clusters = clusters_df[clusters_df["n_flagged_listings"] >= 2].head(20)
        if flagged_clusters.empty:
            console.print("[dim]No multi-listing flagged clusters.[/dim]")
        else:
            c_table = Table(box=box.SIMPLE_HEAVY)
            for col in ("Cluster", "Canonical entity", "Member variants", "Councils", "Flagged", "Strong", "Licences", "Max p_joint"):
                c_table.add_column(col)
            for _, row in flagged_clusters.iterrows():
                c_table.add_row(
                    str(row["cluster_id"]),
                    escape(str(row["canonical_name"])[:32]),
                    escape(str(row["member_names"])[:48]),
                    escape(str(row["councils"] or "-")[:28]),
                    str(row["n_flagged_listings"]),
                    str(row["n_strong_flags"]),
                    str(row["n_licences"]),
                    f"{row['max_p_joint']:.2f}",
                )
            console.print(c_table)

    # --- 12. CSV export -------------------------------------------------------
    if args.csv_out:
        args.csv_out.mkdir(parents=True, exist_ok=True)
        properties_path = args.csv_out / "properties.csv"
        landlords_path = args.csv_out / "landlords.csv"
        # The full, unlimited rollup (top_n was already 1_000_000 above),
        # not just what --queue-limit displayed - the point of exporting is
        # to see everything, not the terminal's own truncation.
        rollup_out = rollup.copy()
        if "top_evidence" in rollup_out.columns:
            # top_evidence is JSON-encoded (see property_rollup's docstring
            # and _format_evidence above) - a CSV reader would otherwise
            # have to know to json.loads() every cell before it's readable.
            rollup_out["top_evidence"] = rollup_out["top_evidence"].map(_format_evidence)
        rollup_out.to_csv(properties_path, index=False)
        landlords.to_csv(landlords_path, index=False)
        extra_msg = ""
        if clusters_df is not None:
            clusters_path = args.csv_out / "landlord_clusters.csv"
            clusters_df.to_csv(clusters_path, index=False)
            extra_msg = f", landlord_clusters.csv ({len(clusters_df)} row(s))"
        console.print(
            f"\n[bold]CSV export[/bold] written to [cyan]{args.csv_out}[/cyan]: "
            f"properties.csv ({len(rollup)} row(s)), landlords.csv ({len(landlords)} row(s)){extra_msg}"
        )

    console.rule(f"[bold]done[/bold] - run {run_id}")
    conn.close()


if __name__ == "__main__":
    main()
