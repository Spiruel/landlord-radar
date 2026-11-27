#!/usr/bin/env python3
"""The review loop (CLAUDE.md backlog item 9): export pending flags for a
human to adjudicate, import their decisions back in, and see what those
decisions are worth so far.

This is a batch, CSV-round-trip tool, not an interactive one - the same
"local pipeline, no server, reviewer at the end" shape as the rest of this
project (see README). Three things it does, run separately:

  --export   Write every flag from the most recent run (or --run-id) that
             has no review decision yet to a CSV, with blank decision/
             reason_category/notes columns for a human to fill in by hand
             (in a spreadsheet, or any editor) alongside the evidence
             already in the row.
  --import   Read that CSV back in once filled out - only rows where
             decision is non-blank are recorded; a row left blank is
             treated as "not reviewed yet", not as an implicit accept.
  --report   Print rejection_reason_breakdown: how many rejected flags of
             each kind were rejected for each reason (stale register vs
             address-parse failure vs bad household inference vs register
             completeness gap) - the input this project's own precision
             work actually needs, not just an accept/reject count.
  --calibrate
             Build calibration_pairs from reviewed OVER_OCCUPANCY/
             LAPSED_LICENCE flags (the only kinds that carry a specific
             matched licence - see store.calibration_pairs' own docstring
             for why absence-based flags can't feed this) and run
             linkage.calibrate() against them, printing the result next to
             the current hand-set WEIGHTS. Never writes calibrate()'s
             output back into linkage.py automatically: CLAUDE.md invariant
             2 and calibrate()'s own docstring both say this needs enough
             adjudicated pairs (~300) before it beats the priors, and any
             retune must re-run test_different_number_same_street_does_not_match
             and the demo before being trusted - a human decides that, this
             script only informs it.

Run: uv run python scripts/review_flags.py --export pending.csv
     (fill in the decision/reason_category/notes columns)
     uv run python scripts/review_flags.py --import pending.csv --reviewer "you"
     uv run python scripts/review_flags.py --report
     uv run python scripts/review_flags.py --calibrate
"""

from __future__ import annotations

import argparse
import pathlib

import pandas as pd
from rich.console import Console
from rich.table import Table
from rich import box

from landlord_radar.linkage import WEIGHTS, calibrate
from landlord_radar.store import (
    REJECTION_REASON_CATEGORIES,
    REVIEW_DECISIONS,
    calibration_pairs,
    connect,
    list_pipeline_runs,
    pending_reviews,
    record_reviews,
    rejection_reason_breakdown,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

_RUN_SUFFIXES = ("", "-secondpass", "-streetcount", "-roomcount", "-cheaproom")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", type=pathlib.Path, default=DATA_DIR / "landlord_radar.duckdb")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export", type=pathlib.Path, help="Write pending flags to this CSV path.")
    mode.add_argument("--import-reviews", dest="import_reviews", type=pathlib.Path,
                       help="Read a filled-out review CSV back in.")
    mode.add_argument("--report", action="store_true", help="Print the rejection-reason breakdown.")
    mode.add_argument("--calibrate", action="store_true",
                       help="Re-estimate linkage WEIGHTS from reviewed identity-matched flags "
                            "and print them - never applied automatically, see module docstring.")
    p.add_argument("--run-id", action="append", dest="run_ids", default=None,
                    help="Restrict --export to this base run id (e.g. run-20260909T071154Z) plus its "
                         "known suffixes. Repeatable. Defaults to the most recent run recorded in the "
                         "store (see store.list_pipeline_runs) - never 'every run ever', for the same "
                         "reason review_queue/property_rollup's own run_id parameters aren't optional.")
    p.add_argument("--min-score", type=float, default=0.15, help="Only export flags at or above this p_joint.")
    p.add_argument("--limit", type=int, default=500, help="Maximum flags to export.")
    p.add_argument("--reviewer", default=None, help="Recorded against every row imported in this run.")
    return p.parse_args()


def _resolve_run_ids(conn, explicit: list[str] | None) -> list[str]:
    if explicit:
        return [f"{base}{suffix}" for base in explicit for suffix in _RUN_SUFFIXES]
    runs = list_pipeline_runs(conn)
    if runs.empty:
        return []
    latest = runs.iloc[0]["base_run_id"]
    return [f"{latest}{suffix}" for suffix in _RUN_SUFFIXES]


def _do_export(conn, console: Console, args: argparse.Namespace) -> None:
    run_ids = _resolve_run_ids(conn, args.run_ids)
    if not run_ids:
        console.print("[yellow]No runs recorded in this store yet - nothing to export.[/yellow]")
        return
    df = pending_reviews(conn, run_ids=run_ids, min_score=args.min_score, limit=args.limit)
    console.print(f"Exporting from run(s): {', '.join(run_ids)}")
    if df.empty:
        console.print("[dim]Nothing pending - every flag at or above --min-score already has a review.[/dim]")
        return
    for col in ("decision", "reason_category", "notes"):
        df[col] = ""
    args.export.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.export, index=False)
    console.print(
        f"[bold]{len(df)}[/bold] pending flag(s) written to [cyan]{args.export}[/cyan].\n"
        f"Fill in 'decision' ({' / '.join(REVIEW_DECISIONS)}) for each row you adjudicate - leave "
        "the rest blank to review later. 'reason_category' is required when decision is 'rejected': "
        f"{', '.join(REJECTION_REASON_CATEGORIES)}.\n"
        f"Then: uv run python scripts/review_flags.py --import-reviews {args.export}"
    )


def _do_import(conn, console: Console, args: argparse.Namespace) -> None:
    df = pd.read_csv(args.import_reviews, dtype=str, keep_default_na=False)
    filled = df[df["decision"].str.strip() != ""]
    console.print(f"{len(filled)}/{len(df)} row(s) have a decision filled in.")
    if filled.empty:
        return
    reviews = []
    for _, row in filled.iterrows():
        reviews.append({
            "listing_id": row["listing_id"],
            "kind": row["kind"],
            "matched_licence_id": row.get("matched_licence_id") or None,
            "decision": row["decision"].strip(),
            "reason_category": (row.get("reason_category") or "").strip() or None,
            "notes": (row.get("notes") or "").strip() or None,
            "reviewer": args.reviewer,
        })
    n = record_reviews(conn, reviews)
    console.print(f"[bold green]{n}[/bold green] review(s) recorded.")


def _do_report(conn, console: Console) -> None:
    df = rejection_reason_breakdown(conn)
    if df.empty:
        console.print("[dim]No rejected reviews recorded yet.[/dim]")
        return
    t = Table(box=box.SIMPLE_HEAVY)
    for col in ("Kind", "Reason", "Count"):
        t.add_column(col)
    for _, row in df.iterrows():
        t.add_row(row["kind"], row["reason_category"] or "-", str(row["n"]))
    console.print(t)


def _do_calibrate(conn, console: Console) -> None:
    pairs = calibration_pairs(conn)
    console.print(f"{len(pairs)} labelled identity-match pair(s) available for calibration.")
    if len(pairs) < 300:
        console.print(
            "[yellow]Below ~300 pairs, linkage.calibrate()'s own docstring says the hand-set "
            "priors are safer than a recalibration - Laplace smoothing dominates below that. "
            "Printing the result anyway for visibility, not as a recommendation to apply it.[/yellow]"
        )
    if not pairs:
        return
    recalibrated = calibrate(pairs)
    t = Table(box=box.SIMPLE_HEAVY, show_lines=True)
    for col in ("Field", "Level", "Current (m, u)", "Recalibrated (m, u)"):
        t.add_column(col)
    for field, levels in WEIGHTS.items():
        for level, (m, u) in levels.items():
            new_m, new_u = recalibrated.get(field, {}).get(level, (None, None))
            new_str = f"({new_m:.3f}, {new_u:.3f})" if new_m is not None else "-"
            t.add_row(field, level.value, f"({m:.3f}, {u:.3f})", new_str)
    console.print(t)
    console.print(
        "[yellow]Not applied.[/yellow] Per CLAUDE.md invariant 2: if you decide to retune "
        "linkage.WEIGHTS from this, re-run test_different_number_same_street_does_not_match "
        "and scripts/demo.py before believing the result, and note the change in the commit "
        "message."
    )


def main() -> None:
    args = parse_args()
    console = Console()
    conn = connect(args.store)
    try:
        if args.export:
            _do_export(conn, console, args)
        elif args.import_reviews:
            _do_import(conn, console, args)
        elif args.report:
            _do_report(conn, console)
        elif args.calibrate:
            _do_calibrate(conn, console)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
