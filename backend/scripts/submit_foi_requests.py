#!/usr/bin/env python3
"""Submit or stage WhatDoTheyKnow FOI requests for councils whose HMO registers
in DuckDB are stale (>180 days) or missing, while skipping councils that already
have an unanswered in-flight WDTK request.

Run:
    uv run python scripts/submit_foi_requests.py
"""

from __future__ import annotations

import argparse
import pathlib
from typing import Any

from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from landlord_radar.store import (
    connect,
    load_foi_requests,
    registers_needing_refresh,
    upsert_foi_requests,
)
from landlord_radar.wdtk import (
    LIVE_FOI_STATUSES,
    WDTK_AUTHORITY_SLUGS,
    WdtkMcpClient,
    WdtkWebSubmitter,
    find_inflight_hmo_request,
    frame_foi_request,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

DEFAULT_TARGET_COUNCILS = [
    "Manchester",
    "Stockport",
    "Sheffield",
    "Southwark",
    "Lambeth",
    "Barking and Dagenham",
    "Waltham Forest",
    "Birmingham",
    "Leeds",
    "Liverpool",
    "Nottingham",
    "Redbridge",
    "Newham",
    "Salford",
]


def submit_stale_and_missing_foi_requests(
    conn,
    *,
    max_age_days: int = 180,
    max_inflight_days: int = 45,
    councils: list[str] | None = None,
    email: str | None = None,
    password: str | None = None,
    session_cookie: str | None = None,
    requester_name: str | None = None,
    use_mcp: bool = True,
    dry_run: bool = False,
    console: Console | None = None,
) -> list[dict[str, Any]]:
    console = console or Console()
    target_councils = councils or DEFAULT_TARGET_COUNCILS
    mcp_client = WdtkMcpClient() if use_mcp else None
    web_submitter = (
        None
        if dry_run
        else WdtkWebSubmitter(
            email=email,
            password=password,
            session_cookie=session_cookie,
        )
    )

    stale_df = registers_needing_refresh(
        conn, max_age_days=max_age_days, target_councils=target_councils
    )
    console.print(
        f"\n[bold]WDTK FOI Submission[/bold] — {len(stale_df)} council(s) stale (>{max_age_days}d) or missing"
    )

    existing_df = load_foi_requests(conn)
    existing_by_council = {
        str(r["council"]): r for r in existing_df.to_dict("records")
    }

    records: list[dict[str, Any]] = []
    tags = ["hmo", "hmo_register", "housing_act_2004", "s232"]

    for row in stale_df.to_dict("records"):
        council = str(row["council"])
        slug = WDTK_AUTHORITY_SLUGS.get(council)
        prev_snap = row["snapshot_date"]
        signer = requester_name or (web_submitter.authenticated_user if web_submitter else None)
        framed = frame_foi_request(
            council,
            authority_slug=slug,
            previous_snapshot_date=prev_snap,
            requester_name=signer,
            client=mcp_client,
        )

        prev_rec = existing_by_council.get(council)
        if (
            prev_rec is not None
            and prev_rec.get("status") in LIVE_FOI_STATUSES
            and prev_rec.get("wdtk_request_slug")
            and not str(prev_rec.get("wdtk_request_slug")).startswith("staged:")
        ):
            framed.status = str(prev_rec["status"])
            framed.wdtk_request_slug = str(prev_rec["wdtk_request_slug"])
            framed.prefilled_url = str(
                prev_rec.get("prefilled_url")
                or f"https://www.whatdotheyknow.com/request/{framed.wdtk_request_slug}"
            )
            console.print(
                f"  [green]{council}[/green]: already submitted -> "
                f"[bold]{framed.prefilled_url}[/bold]"
            )
            store_row = framed.to_store_row()
            store_row["reason"] = row["reason"]
            store_row["age_days"] = row["age_days"]
            records.append(store_row)
            continue

        inflight = None
        if mcp_client is not None and framed.authority_slug:
            try:
                inflight = find_inflight_hmo_request(
                    mcp_client,
                    framed.authority_slug,
                    max_inflight_days=max_inflight_days,
                )
            except Exception as exc:
                console.print(f"[dim]MCP in-flight check warning for {council}: {exc}[/dim]")

        if inflight is not None:
            framed.status = "watching_inflight"
            framed.wdtk_request_slug = inflight.get("wdtk_request_slug")
            if inflight.get("request_url"):
                framed.prefilled_url = str(inflight["request_url"])
            console.print(
                f"  [cyan]{council}[/cyan]: skipping duplicate submission — watching in-flight WDTK request "
                f"[bold]{framed.wdtk_request_slug or framed.prefilled_url}[/bold] "
                f"(sent {inflight['published_date'].isoformat()}, {inflight['age_days']}d ago)"
            )
        elif not dry_run and web_submitter is not None:
            try:
                sub = web_submitter.submit_request(
                    framed.authority_slug,
                    framed.request_title,
                    framed.request_body,
                    tags=tags,
                )
                framed.status = str(sub.get("status") or "drafted")
                framed.prefilled_url = str(sub.get("prefilled_url") or framed.prefilled_url)
                framed.wdtk_request_slug = sub.get("wdtk_request_slug")
                console.print(
                    f"  [green]{council}[/green] ({framed.authority_slug}): "
                    f"[bold]{framed.status}[/bold] -> {framed.wdtk_request_slug or framed.prefilled_url}"
                )
                import time
                time.sleep(10)
            except Exception as exc:
                console.print(f"  [yellow]{council}[/yellow] submission warning: {exc}")

        store_row = framed.to_store_row()
        store_row["reason"] = row["reason"]
        store_row["age_days"] = row["age_days"]
        records.append(store_row)

    upsert_foi_requests(conn, records)

    if records:
        table = Table(
            title=f"Submitted / Staged WhatDoTheyKnow FOI Requests (threshold > {max_age_days}d)",
            box=box.SIMPLE_HEAVY,
        )
        for col in ("Council", "Authority Slug", "Reason", "Prev Snapshot", "Status", "WDTK Slug / Token", "Action / Tracking Link"):
            table.add_column(col)
        for req in records:
            reason_str = (
                f"stale ({int(req['age_days'])}d)"
                if req["reason"] == "stale" and req.get("age_days") is not None
                else "missing"
            )
            prev_str = (
                req["previous_snapshot_date"].isoformat()
                if hasattr(req.get("previous_snapshot_date"), "isoformat")
                else "-"
            )
            slug_str = str(req.get("wdtk_request_slug") or "-")
            if len(slug_str) > 30:
                slug_str = slug_str[:27] + "..."
            label = (
                f"wdtk.com/request/{req['wdtk_request_slug']}"
                if req.get("wdtk_request_slug") and not str(req["wdtk_request_slug"]).startswith("staged:")
                else (
                    "wdtk.com/profile/sign_in?token=..."
                    if req["status"] == "staged"
                    else f"wdtk.com/new/{req['authority_slug']}"
                )
            )
            table.add_row(
                req["council"],
                req["authority_slug"],
                reason_str,
                prev_str,
                req["status"],
                slug_str,
                Text(label, style=f"link {req['prefilled_url']}"),
            )
        console.print(table)

    return records


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", type=pathlib.Path, default=DATA_DIR / "landlord_radar.duckdb")
    p.add_argument("--max-age-days", type=int, default=180)
    p.add_argument("--max-inflight-days", type=int, default=45)
    p.add_argument("--councils", nargs="*", default=None)
    p.add_argument("--email", type=str, default=None, help="WhatDoTheyKnow account email (or set WDTK_EMAIL).")
    p.add_argument("--password", type=str, default=None, help="WhatDoTheyKnow account password (or set WDTK_PASSWORD).")
    p.add_argument("--session-cookie", type=str, default=None, help="WhatDoTheyKnow _alaveteli_session cookie (or set WDTK_SESSION_COOKIE).")
    p.add_argument("--requester-name", type=str, default=None, help="Signature name for FOI letters (or set WDTK_REQUESTER_NAME).")
    p.add_argument("--no-mcp", action="store_true", help="Skip WDTK MCP in-flight check.")
    p.add_argument("--dry-run", action="store_true", help="Frame and check in-flight requests without posting to /new.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    console = Console()
    conn = connect(args.store)
    try:
        submit_stale_and_missing_foi_requests(
            conn,
            max_age_days=args.max_age_days,
            max_inflight_days=args.max_inflight_days,
            councils=args.councils,
            email=args.email,
            password=args.password,
            session_cookie=args.session_cookie,
            requester_name=args.requester_name,
            use_mcp=not args.no_mcp,
            dry_run=args.dry_run,
            console=console,
        )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
