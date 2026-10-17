#!/usr/bin/env python3
"""Serve the Landlord Radar FastHTML web application locally or export it as a
static bundle for GitHub Pages (`spiruel.github.io/landlord-radar/`).

Run locally:
    uv run python scripts/serve_frontend.py --serve --port 5001

Export static site:
    uv run python scripts/serve_frontend.py --export-dir docs
"""

from __future__ import annotations

import argparse
import pathlib

import uvicorn
from rich.console import Console

from landlord_radar.webapp import create_app, export_static_site

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", type=pathlib.Path, default=DATA_DIR / "landlord_radar.duckdb")
    p.add_argument("--sv-cache", type=pathlib.Path, default=DATA_DIR / "streetview_cache")
    p.add_argument("--export-dir", type=pathlib.Path, default=ROOT / "docs")
    p.add_argument("--serve", action="store_true", help="Start the live FastHTML Uvicorn server.")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=5001)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    console = Console()
    if args.export_dir:
        idx = export_static_site(
            args.store,
            args.export_dir,
            streetview_cache_dir=args.sv_cache,
        )
        console.print(
            f"[bold green]Exported FastHTML static bundle[/bold green] -> [cyan]{idx}[/cyan] "
            f"({idx.stat().st_size / 1024:.1f} KB)"
        )
    if args.serve:
        app = create_app(args.store)
        console.print(f"[bold]Starting FastHTML server[/bold] on http://{args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
