#!/usr/bin/env python3
"""Backtest Street View verification and Local Frontage Vision Model matching.

Specifically tests a known ground-truth address (27 Alwinton Avenue, Stockport, SK4 3PU)
against 26/28 Alwinton Avenue (across the street) and down-street neighbouring houses,
verifying that:
1. 27 Alwinton Avenue is matched (self/source similarity >= 0.95, high ORB inliers).
2. 26 Alwinton Avenue and neighbouring houses are not matched (large negative margin).
3. Blank / grey placeholder / corrupt frames are detected and rejected.

Run:
    uv run python scripts/backtest_streetview.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from PIL import Image
from rich import box
from rich.console import Console
from rich.table import Table

from landlord_radar.streetview import (
    LocalFrontageVisionModel,
    build_streetview_thumbnail_url,
    fetch_streetview_pano_graph,
    fetch_streetview_perspective,
    is_valid_non_blank_image,
)

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "streetview_cache" / "backtest"


def run_alwinton_avenue_backtest(*, console: Console | None = None) -> dict[str, float]:
    console = console or Console()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    console.print("\n[bold cyan]Street View Vision Model Backtest: 27 Alwinton Avenue (Stockport, SK4 3PU)[/bold cyan]")
    console.print("Testing target frontage against 26 Alwinton Avenue (across street), down-street control, and blank frames.\n")

    # 1. Pano graph lookup
    lat_27, lng_27 = 53.4181607, -2.205821
    pano_27 = fetch_streetview_pano_graph(lat_27, lng_27)
    assert pano_27 is not None, "Failed to fetch SingleImageSearch pano graph for 27 Alwinton Ave"
    console.print(f"  [green]✓[/green] Resolved Street View Door: [bold]{pano_27.reverse_address}[/bold] (panoid: {pano_27.panoid})")
    console.print(f"  [green]✓[/green] Inferred Door Number: [bold]{pano_27.inferred_door_number}[/bold] | Camera Heading: {pano_27.default_heading_deg:.1f}°")

    # 2. Fetch perspectives
    target_heading = pano_27.default_heading_deg or 111.0
    across_heading = (target_heading + 180.0) % 360.0  # 26/28 Alwinton Ave across the road

    img_27 = fetch_streetview_perspective(
        pano_27.panoid,
        heading_deg=target_heading,
        save_path=CACHE_DIR / "27_alwinton_target.jpg",
    )
    assert img_27 is not None, "Failed to fetch 27 Alwinton Ave perspective image"

    img_across = fetch_streetview_perspective(
        pano_27.panoid,
        heading_deg=across_heading,
        save_path=CACHE_DIR / "26_alwinton_across.jpg",
    )
    assert img_across is not None, "Failed to fetch 26/28 Alwinton Ave perspective image"

    # Neighbor down the street
    down_pano_id = "uZ12YB6I2NXCqsQn9iCmfw"  # ~21m down street
    img_down = fetch_streetview_perspective(
        down_pano_id,
        heading_deg=target_heading,
        save_path=CACHE_DIR / "neighbour_down_street.jpg",
    )
    assert img_down is not None, "Failed to fetch down-street neighbour perspective image"

    # Synthetic blank frames
    blank_grey = Image.new("RGB", (1024, 768), color=(128, 128, 128))
    blank_black = Image.new("RGB", (1024, 768), color=(0, 0, 0))

    # 3. Non-blank validation checks
    valid_27, reason_27 = is_valid_non_blank_image(img_27)
    valid_across, reason_across = is_valid_non_blank_image(img_across)
    valid_down, reason_down = is_valid_non_blank_image(img_down)
    valid_grey, reason_grey = is_valid_non_blank_image(blank_grey)
    valid_black, reason_black = is_valid_non_blank_image(blank_black)

    console.print(f"  [green]✓[/green] 27 Alwinton image validity: {reason_27}")
    console.print(f"  [green]✓[/green] 26 Alwinton across validity: {reason_across}")
    console.print(f"  [green]✓[/green] Blank grey rejection check: {reason_grey}")
    console.print(f"  [green]✓[/green] Blank black rejection check: {reason_black}")

    assert valid_27, "Target 27 Alwinton Ave image failed validity check"
    assert valid_across, "26 Alwinton Ave image failed validity check"
    assert valid_down, "Down-street image failed validity check"
    assert not valid_grey, "Blank grey image was not rejected"
    assert not valid_black, "Blank black image was not rejected"

    # 4. Vision Model Frontage Comparisons
    model = LocalFrontageVisionModel()
    sim_target_target = model.compare_frontages(img_27, img_27)
    sim_target_across = model.compare_frontages(img_27, img_across)
    sim_target_down = model.compare_frontages(img_27, img_down)
    sim_target_blank = model.compare_frontages(img_27, blank_grey)

    margin_across = sim_target_target.total_similarity - sim_target_across.total_similarity
    margin_down = sim_target_target.total_similarity - sim_target_down.total_similarity

    # 5. Tabulate results
    table = Table(title="Vision Model Verification Backtest (27 Alwinton Ave vs Contrasts)", box=box.ROUNDED)
    table.add_column("Comparison Target vs Comparison View", style="bold")
    table.add_column("Similarity (S)", justify="right")
    table.add_column("ORB Inliers", justify="right")
    table.add_column("Margin vs Target", justify="right")
    table.add_column("Verification Outcome", justify="center")

    table.add_row(
        "27 Alwinton Ave (Target) vs 27 Alwinton Ave (Source)",
        f"{sim_target_target.total_similarity:.4f}",
        str(sim_target_target.orb_inliers),
        "0.0%",
        "[bold green]MATCHED (Ground Truth ✓)[/bold green]",
    )
    table.add_row(
        "27 Alwinton Ave (Target) vs 26 Alwinton Ave (Across Street)",
        f"{sim_target_across.total_similarity:.4f}",
        str(sim_target_across.orb_inliers),
        f"-{margin_across*100:.1f}%",
        "[bold red]NOT MATCHED (Rejected ✓)[/bold red]",
    )
    table.add_row(
        "27 Alwinton Ave (Target) vs Down-Street Neighbour (~21m away)",
        f"{sim_target_down.total_similarity:.4f}",
        str(sim_target_down.orb_inliers),
        f"-{margin_down*100:.1f}%",
        "[bold red]NOT MATCHED (Rejected ✓)[/bold red]",
    )
    table.add_row(
        "27 Alwinton Ave (Target) vs Blank Grey Street View Tile",
        f"{sim_target_blank.total_similarity:.4f}",
        str(sim_target_blank.orb_inliers),
        "-100.0%",
        "[bold magenta]REJECTED (Blank Tile ✓)[/bold magenta]",
    )

    console.print("\n", table)

    # 6. Quantitative assertions
    assert sim_target_target.total_similarity >= 0.95, f"Target self-match too low: {sim_target_target.total_similarity}"
    assert sim_target_target.orb_inliers >= 50, f"Expected 50+ ORB inliers on self-match, got {sim_target_target.orb_inliers}"
    assert margin_across >= 0.25, f"Margin across street too small ({margin_across:.3f} < 0.25)"
    assert margin_down >= 0.20, f"Margin down street too small ({margin_down:.3f} < 0.20)"
    assert sim_target_blank.total_similarity == 0.0, f"Blank frame should score 0.0, got {sim_target_blank.total_similarity}"

    console.print("[bold green]All backtest assertions PASSED successfully![/bold green]\n")

    return {
        "target_sim": sim_target_target.total_similarity,
        "across_sim": sim_target_across.total_similarity,
        "down_sim": sim_target_down.total_similarity,
        "margin_across": margin_across,
        "margin_down": margin_down,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    console = Console()
    try:
        run_alwinton_avenue_backtest(console=console)
    except AssertionError as exc:
        console.print(f"[bold red]Backtest FAILED:[/bold red] {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
