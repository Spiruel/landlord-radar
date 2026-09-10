"""Aggregate plausibility check: licensed HMO count against estimated HMO
stock per council (CLAUDE.md backlog item 8) - "will reveal a precision
problem without adjudicating anything."

This is deliberately separate from scripts/run_openrent_pipeline.py: it
answers a register-level question ("does this register even look like a
plausible HMO register for this council") rather than a per-listing one,
and is meant to be run whenever a register is (re)loaded or a stock
estimate is (re)researched in data/hmo_stock_estimates.yaml - not on every
pipeline run.

Run: uv run python scripts/validate_plausibility.py [--store PATH]
"""

from __future__ import annotations

import argparse
import pathlib

from rich.console import Console
from rich.table import Table

from landlord_radar.store import connect, load_stock_estimates, plausibility_report

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", type=pathlib.Path, default=DATA_DIR / "landlord_radar.duckdb",
                    help="Path to the pipeline's DuckDB store (read-only for this diagnostic).")
    p.add_argument("--stock-estimates", type=pathlib.Path, default=DATA_DIR / "hmo_stock_estimates.yaml")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    console = Console()

    if not args.store.exists():
        console.print(f"[red]No store found at {args.store} - run scripts/run_openrent_pipeline.py first.[/red]")
        return

    conn = connect(args.store)
    estimates = load_stock_estimates(args.stock_estimates) if args.stock_estimates.exists() else {}
    df = plausibility_report(conn, stock_estimates=estimates)

    if df.empty:
        console.print("[dim]No licences loaded in this store yet.[/dim]")
        return

    t = Table(title="Register plausibility by council", show_lines=True)
    for col in ("council", "n_licences", "snapshot", "n_listings", "estimate", "coverage", "plausible?"):
        t.add_column(col)
    for _, row in df.iterrows():
        snapshot = row["snapshot_date"].date().isoformat() if row["snapshot_date"] is not None else "-"
        estimate = str(int(row["estimated_stock"])) if row["estimated_stock"] else "no estimate"
        coverage = f"{row['coverage_ratio']:.2f}" if row["coverage_ratio"] is not None else "-"
        plausible = "-" if row["plausible"] is None else ("yes" if row["plausible"] else "NO - investigate")
        style = "" if row["plausible"] in (None, True) else "bold red"
        t.add_row(
            row["council"], str(int(row["n_licences"])), snapshot, str(int(row["n_listings_resolved"])),
            estimate, coverage, plausible, style=style,
        )
    console.print(t)

    n_no_estimate = int(df["estimated_stock"].isna().sum())
    if n_no_estimate:
        console.print(
            f"\n[dim]{n_no_estimate} council(s) have no stock estimate on record - "
            f"see {args.stock_estimates.name} for what a real source would need to look like "
            "before adding one.[/dim]"
        )
    n_no_listings = int((df["n_listings_resolved"] == 0).sum())
    if n_no_listings:
        console.print(
            f"[dim]{n_no_listings} council(s) show 0 resolved listings - run scripts/run_openrent_pipeline.py "
            "--resolve-councils at least once to populate store.postcode_areas.[/dim]"
        )


if __name__ == "__main__":
    main()
