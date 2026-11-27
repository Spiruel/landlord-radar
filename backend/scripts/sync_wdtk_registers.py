#!/usr/bin/env python3
"""Check council HMO register freshness in DuckDB, acquire newer register
exports via the WhatDoTheyKnow MCP server, link licences to UPRNs, and frame
new FOI requests for any council whose register remains stale or missing.

Run:
    uv run python scripts/sync_wdtk_registers.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import pathlib
from typing import Any

import yaml
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from landlord_radar.ingest import load_register, load_registers_from_manifest
from landlord_radar.store import (
    connect,
    load_foi_requests,
    registers_needing_refresh,
    upsert_foi_requests,
    upsert_register,
)
from landlord_radar.ukam_linkage import link_licences_to_uprn
from landlord_radar.wdtk import (
    LIVE_FOI_STATUSES,
    KNOWN_WDTK_REGISTER_RELEASES,
    WDTK_AUTHORITY_SLUGS,
    WdtkMcpClient,
    download_register_attachment,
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


def _update_manifest_file(
    manifest_path: pathlib.Path,
    updates: dict[str, dict[str, str]],
) -> None:
    """Update ``data/registers_manifest.yaml`` with newly acquired or verified
    register files and snapshot dates while preserving existing entries.
    """
    raw = yaml.safe_load(manifest_path.read_text()) if manifest_path.exists() else {}
    raw = raw or {}
    existing: list[dict[str, Any]] = list(raw.get("registers", []))
    by_council = {row["council"]: row for row in existing}

    for council, info in updates.items():
        if council in by_council:
            by_council[council]["path"] = info["path"]
            by_council[council]["snapshot_date"] = info["snapshot_date"]
            if info.get("wdtk_source"):
                by_council[council]["wdtk_source"] = info["wdtk_source"]
        else:
            entry: dict[str, Any] = {
                "path": info["path"],
                "council": council,
                "snapshot_date": info["snapshot_date"],
            }
            if info.get("wdtk_source"):
                entry["wdtk_source"] = info["wdtk_source"]
            existing.append(entry)
            by_council[council] = entry

    header = (
        "# Registers available in data/, with the council each belongs to and the\n"
        "# date the export/register was taken. snapshot_date is required by\n"
        "# load_register() - see CLAUDE.md invariant 5 and linkage.absence_posterior -\n"
        "# it's the hard gate on how far past the export date absence of a licence\n"
        "# can still be asserted. Updated via scripts/sync_wdtk_registers.py.\n"
    )
    body = yaml.safe_dump({"registers": existing}, sort_keys=False, allow_unicode=True)
    manifest_path.write_text(header + body)


def sync_wdtk_registers(
    conn,
    *,
    manifest_path: pathlib.Path = DATA_DIR / "registers_manifest.yaml",
    data_dir: pathlib.Path = DATA_DIR,
    max_age_days: int = 180,
    councils: list[str] | None = None,
    use_mcp: bool = True,
    submit_foi: bool = False,
    link_uprns: bool = True,
    console: Console | None = None,
) -> dict[str, Any]:
    """Acquire newer registers from WhatDoTheyKnow, ingest into DuckDB, link
    licences to UPRNs via ``uk_address_matcher``, and frame/record FOI requests
    for councils whose registers remain stale or missing.
    """
    console = console or Console()
    target_councils = councils or DEFAULT_TARGET_COUNCILS
    mcp_client = WdtkMcpClient() if use_mcp else None

    # 1. Check current store state before sync
    pre_stale = registers_needing_refresh(
        conn, max_age_days=max_age_days, target_councils=target_councils
    )
    console.print(
        f"\n[bold]WDTK Register Sync[/bold] — checking {len(target_councils)} target council(s) "
        f"(staleness threshold: {max_age_days} days)"
    )

    # Current snapshot dates per council in DuckDB
    cur_rows = conn.execute(
        "SELECT council, max(snapshot_date) AS snap FROM registers GROUP BY council"
    ).fetchall()
    current_snaps: dict[str, dt.date] = {str(r[0]): r[1] for r in cur_rows if r[1] is not None}

    manifest_raw = yaml.safe_load(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest_by_council = {
        r["council"]: r for r in (manifest_raw or {}).get("registers", [])
    }

    manifest_updates: dict[str, dict[str, str]] = {}
    acquired: list[dict[str, Any]] = []

    # 2. Acquire/verify releases for councils with known WDTK exports
    for council in target_councils:
        release = KNOWN_WDTK_REGISTER_RELEASES.get(council)
        if not release:
            continue

        rel_snap: dt.date = release["snapshot_date"]
        cur_snap = current_snaps.get(council)
        manifest_entry = manifest_by_council.get(council)

        # Optionally verify via live WDTK MCP get_request
        if mcp_client is not None:
            try:
                mcp_client.get_request(release["request_slug"])
            except Exception as exc:
                console.print(f"[dim]MCP metadata lookup warning for {council}: {exc}[/dim]")

        # For PDFs already on disk in data/ (Lambeth, Barking and Dagenham) whose
        # manifest had snapshot_date: null, reuse the local file and set the
        # verified WDTK snapshot date so we don't re-download multi-MB PDFs.
        if (
            manifest_entry
            and str(manifest_entry["path"]).lower().endswith(".pdf")
            and (data_dir / manifest_entry["path"]).exists()
        ):
            local_path = data_dir / manifest_entry["path"]
            if cur_snap is None or cur_snap < rel_snap or manifest_entry.get("snapshot_date") != rel_snap.isoformat():
                load = load_register(local_path, council=council, snapshot_date=rel_snap)
                upsert_register(conn, load, council=council, source_path=local_path)
                manifest_updates[council] = {
                    "path": manifest_entry["path"],
                    "snapshot_date": rel_snap.isoformat(),
                    "wdtk_source": f"https://www.whatdotheyknow.com/request/{release['request_slug']}#incoming-{release['incoming_id']}",
                }
                acquired.append({
                    "council": council,
                    "previous_snapshot": cur_snap.isoformat() if cur_snap else "none",
                    "new_snapshot": rel_snap.isoformat(),
                    "n_licences": len(load.licences),
                    "source": local_path.name,
                })
            continue

        # Spreadsheet releases (Manchester, Stockport, Sheffield, Southwark):
        # download if not already present or if newer than current snapshot.
        target_path = data_dir / release["target_filename"]
        needs_download = not target_path.exists() or (cur_snap is None or cur_snap < rel_snap)
        if needs_download:
            console.print(
                f"  Acquiring [cyan]{council}[/cyan] register ({rel_snap.isoformat()}) "
                f"from WDTK request [bold]{release['request_slug']}[/bold]..."
            )
            download_register_attachment(release["download_url"], target_path)

        if needs_download or council not in manifest_by_council or manifest_by_council[council]["path"] != release["target_filename"]:
            load = load_register(target_path, council=council, snapshot_date=rel_snap)
            upsert_register(conn, load, council=council, source_path=target_path)
            manifest_updates[council] = {
                "path": release["target_filename"],
                "snapshot_date": rel_snap.isoformat(),
                "wdtk_source": f"https://www.whatdotheyknow.com/request/{release['request_slug']}#incoming-{release['incoming_id']}",
            }
            acquired.append({
                "council": council,
                "previous_snapshot": cur_snap.isoformat() if cur_snap else "none",
                "new_snapshot": rel_snap.isoformat(),
                "n_licences": len(load.licences),
                "source": target_path.name,
            })

    if manifest_updates:
        _update_manifest_file(manifest_path, manifest_updates)

    # Ensure any untouched manifest entries not yet in the store are loaded
    manifest_after = yaml.safe_load(manifest_path.read_text()) if manifest_path.exists() else {}
    for row in (manifest_after or {}).get("registers", []):
        c = row["council"]
        if c in {a["council"] for a in acquired}:
            continue
        p = data_dir / row["path"]
        snap = (
            dt.date.fromisoformat(row["snapshot_date"])
            if row.get("snapshot_date")
            else dt.date.fromtimestamp(p.stat().st_mtime)
        )
        if current_snaps.get(c) != snap:
            load = load_register(p, council=c, snapshot_date=snap)
            upsert_register(conn, load, council=c, source_path=p)

    if acquired:
        acq_table = Table(title="Registers Acquired / Refreshed via WhatDoTheyKnow MCP", box=box.SIMPLE_HEAVY)
        for col in ("Council", "Previous Snapshot", "New Snapshot", "Licences", "File"):
            acq_table.add_column(col)
        for row in acquired:
            acq_table.add_row(
                row["council"],
                str(row["previous_snapshot"]),
                str(row["new_snapshot"]),
                str(row["n_licences"]),
                str(row["source"]),
            )
        console.print(acq_table)

    # 3. Link licences to EPC UPRNs via uk_address_matcher
    matched_uprns_df = None
    if link_uprns:
        console.print("\n[bold]Linking register addresses to UPRNs via uk_address_matcher...[/bold]")
        matched_uprns_df = link_licences_to_uprn(conn, only_missing=True)
        total_lic = conn.execute("SELECT count(*) FROM licences").fetchone()[0]
        with_uprn = conn.execute("SELECT count(*) FROM licences WHERE uprn IS NOT NULL").fetchone()[0]
        console.print(
            f"  Resolved [green]{len(matched_uprns_df)}[/green] new licence(s) this pass "
            f"([cyan]{with_uprn}/{total_lic}[/cyan] total licences in store carry an EPC UPRN)"
        )

    # 4. Re-check staleness and frame/submit FOI requests for any council still stale or missing
    from landlord_radar.wdtk import WdtkWebSubmitter, find_inflight_hmo_request

    post_stale = registers_needing_refresh(
        conn, max_age_days=max_age_days, target_councils=target_councils
    )
    existing_foi_df = load_foi_requests(conn)
    existing_foi_by_council = {
        str(r["council"]): r for r in existing_foi_df.to_dict("records")
    }
    web_submitter = WdtkWebSubmitter() if submit_foi else None
    framed_requests: list[dict[str, Any]] = []
    for row in post_stale.to_dict("records"):
        council = str(row["council"])
        slug = WDTK_AUTHORITY_SLUGS.get(council)
        prev_snap = row["snapshot_date"]
        framed = frame_foi_request(
            council,
            authority_slug=slug,
            previous_snapshot_date=prev_snap,
            requester_name=web_submitter.authenticated_user if web_submitter else None,
            client=mcp_client,
        )

        prev_rec = existing_foi_by_council.get(council)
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
            if prev_rec.get("request_body"):
                framed.request_body = str(prev_rec["request_body"])
            store_row = framed.to_store_row()
            store_row["reason"] = row["reason"]
            store_row["age_days"] = row["age_days"]
            framed_requests.append(store_row)
            continue

        inflight = None
        if mcp_client is not None and framed.authority_slug:
            try:
                inflight = find_inflight_hmo_request(mcp_client, framed.authority_slug)
            except Exception:
                inflight = None

        if inflight is not None:
            framed.status = "watching_inflight"
            framed.wdtk_request_slug = inflight.get("wdtk_request_slug")
            if inflight.get("request_url"):
                framed.prefilled_url = str(inflight["request_url"])
        elif submit_foi:
            tags = ["hmo", "hmo_register", "housing_act_2004", "s232"]
            sub = None
            if web_submitter is not None:
                try:
                    sub = web_submitter.submit_request(
                        framed.authority_slug,
                        framed.request_title,
                        framed.request_body,
                        tags=tags,
                    )
                except Exception as exc:
                    console.print(f"[yellow]Web submission warning for {council}: {exc}[/yellow]")
            if sub is None and mcp_client is not None:
                sub = mcp_client.submit_foi_request(
                    framed.authority_slug,
                    framed.request_title,
                    framed.request_body,
                    tags=tags,
                )
            if sub is not None:
                framed.status = str(sub.get("status") or "drafted")
                framed.prefilled_url = str(sub.get("prefilled_url") or framed.prefilled_url)
                framed.wdtk_request_slug = sub.get("wdtk_request_slug")
        elif prev_rec is not None and prev_rec.get("status") in {"staged", "watching_inflight"}:
            framed.status = str(prev_rec["status"])
            framed.wdtk_request_slug = prev_rec.get("wdtk_request_slug")
            if prev_rec.get("prefilled_url"):
                framed.prefilled_url = str(prev_rec["prefilled_url"])

        store_row = framed.to_store_row()
        store_row["reason"] = row["reason"]
        store_row["age_days"] = row["age_days"]
        framed_requests.append(store_row)

    upsert_foi_requests(conn, framed_requests)

    if framed_requests:
        foi_table = Table(
            title=f"WhatDoTheyKnow FOI Requests (stale > {max_age_days}d or missing)",
            box=box.SIMPLE_HEAVY,
        )
        for col in ("Council", "WDTK Authority", "Reason", "Prev Snapshot", "Status", "WDTK Slug / Token", "WDTK Link"):
            foi_table.add_column(col)
        for req in framed_requests:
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
            if len(slug_str) > 28:
                slug_str = slug_str[:25] + "..."
            label = (
                f"wdtk.com/request/{req['wdtk_request_slug']}"
                if req.get("wdtk_request_slug") and not str(req["wdtk_request_slug"]).startswith("staged:")
                else (
                    "wdtk.com/profile/sign_in?token=..."
                    if req["status"] == "staged"
                    else f"wdtk.com/new/{req['authority_slug']}"
                )
            )
            url_text = Text(label, style=f"link {req['prefilled_url']}")
            foi_table.add_row(
                req["council"],
                req["authority_slug"],
                reason_str,
                prev_str,
                req["status"],
                slug_str,
                url_text,
            )
        console.print(foi_table)

    return {
        "pre_stale": pre_stale,
        "acquired": acquired,
        "post_stale": post_stale,
        "framed_requests": framed_requests,
        "matched_uprns": matched_uprns_df,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", type=pathlib.Path, default=DATA_DIR / "landlord_radar.duckdb")
    p.add_argument("--manifest", type=pathlib.Path, default=DATA_DIR / "registers_manifest.yaml")
    p.add_argument("--max-age-days", type=int, default=180)
    p.add_argument("--councils", nargs="*", default=None)
    p.add_argument("--no-mcp", action="store_true", help="Skip live WDTK MCP tool calls and use local URL builder.")
    p.add_argument("--submit-foi", action="store_true", help="Submit FOI requests via WDTK_API_KEY when set.")
    p.add_argument("--no-link-uprns", action="store_true", help="Skip uk_address_matcher UPRN linkage step.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    console = Console()
    conn = connect(args.store)
    try:
        sync_wdtk_registers(
            conn,
            manifest_path=args.manifest,
            data_dir=args.manifest.parent,
            max_age_days=args.max_age_days,
            councils=args.councils,
            use_mcp=not args.no_mcp,
            submit_foi=args.submit_foi,
            link_uprns=not args.no_link_uprns,
            console=console,
        )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
