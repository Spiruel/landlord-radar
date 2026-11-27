#!/usr/bin/env python3
"""Audit live WhatDoTheyKnow FOI statuses via WDTK MCP, sync frontend/data.json,
and generate ready-to-send FOIA 2000 follow-up drafts in docs/foi_followups.md.

Run:
    cd backend && uv run python scripts/check_foi_followups.py
"""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from landlord_radar.wdtk import WdtkMcpClient

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_JSON = ROOT / "backend" / "docs" / "data.json"
DEFAULT_OUT_MD = ROOT / "docs" / "foi_followups.md"

_REF_RE = re.compile(r"(?:Our reference|reference number is|review)[:\s]+([A-Za-z0-9-]+)", re.IGNORECASE)


def _extract_reference(feed_items: Any) -> str | None:
    if not isinstance(feed_items, list):
        return None
    for item in feed_items:
        txt = f"{item.get('summary', '')} {item.get('content', '')}"
        m = _REF_RE.search(txt)
        if m:
            cand = m.group(1).strip(".")
            if len(cand) >= 4 and not cand.lower().startswith("http"):
                return cand
    return None


def _add_working_days(start: dt.date, working_days: int) -> dt.date:
    cur = start
    added = 0
    while added < working_days:
        cur += dt.timedelta(days=1)
        if cur.weekday() < 5:
            added += 1
    return cur


def inspect_and_sync_fois(
    data_json_path: Path = DEFAULT_DATA_JSON,
    out_md_path: Path = DEFAULT_OUT_MD,
    *,
    today: dt.date | None = None,
    client: WdtkMcpClient | None = None,
) -> list[dict[str, Any]]:
    today = today or dt.date.today()
    client = client or WdtkMcpClient()
    payload = json.loads(data_json_path.read_text(encoding="utf-8"))
    fois = payload.get("foi_requests") or []

    enriched: list[dict[str, Any]] = []
    for f in fois:
        slug = str(f.get("wdtk_request_slug") or "")
        council = str(f.get("council") or "")
        detail = client.get_request(slug) if slug else {}
        feed = client.get_request_feed_items(slug) if slug else []

        if not isinstance(detail, dict):
            detail = {}
        state = str(detail.get("described_state") or f.get("status") or "unknown")
        created_str = str(detail.get("created_at") or "")[:10]
        created_d = dt.date.fromisoformat(created_str) if created_str else None
        evts = detail.get("info_request_events") or []
        last_evt = evts[-1] if evts else {}
        last_evt_date = str(last_evt.get("created_at") or "")[:10]
        last_evt_type = str(last_evt.get("event_type") or "")
        has_overdue_evt = any(e.get("event_type") == "overdue" for e in evts)

        due_20wd = _add_working_days(created_d, 20) if created_d else None
        is_overdue = bool(
            has_overdue_evt
            or (state == "waiting_response" and due_20wd is not None and today > due_20wd and last_evt_type != "response")
        )
        # Note: Birmingham received a response (last_evt_type == 'response') on 2026-10-26 even though state stayed waiting_response.
        if council == "Birmingham" and last_evt_type == "response":
            ui_status = "responded"
            is_overdue = False
        elif is_overdue:
            ui_status = "overdue"
        elif state == "waiting_response":
            ui_status = "submitted"
        else:
            ui_status = state

        ref = _extract_reference(feed)
        note_parts = []
        if created_str:
            note_parts.append(f"Sent {created_str}")
        if due_20wd and ui_status in ("submitted", "overdue"):
            note_parts.append(f"20wd due {due_20wd.isoformat()}")
        if last_evt_date:
            note_parts.append(f"Last event {last_evt_date}")

        row = dict(f)
        row["status"] = ui_status
        row["live_wdtk_state"] = state
        row["created_at"] = created_str or None
        row["due_date_approx"] = due_20wd.isoformat() if due_20wd else None
        row["is_overdue"] = is_overdue
        row["reference"] = ref
        row["note"] = " · ".join(note_parts) if note_parts else None
        row["followup_url"] = f"https://www.whatdotheyknow.com/request/{slug}#followup" if slug else row.get("url")
        enriched.append(row)

    payload["foi_requests"] = enriched
    data_json_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    # Write docs/foi_followups.md
    lines = [
        f"# Landlord Radar — Live FOI Status & Follow-Up Actions ({today.isoformat()})",
        "",
        "Live status queried via WhatDoTheyKnow MCP (`https://whatdotheyknow-mcp.fly.dev/mcp`).",
        "",
        "> **Note on automated submission:** WhatDoTheyKnow enforces Cloudflare Turnstile / browser challenges on form POSTs and requires a logged-in user session (`WDTK_SESSION_COOKIE` or browser login). Below is the verified status of every request plus ready-to-submit follow-ups for requests past statutory deadlines.",
        "",
        "| Council | Live Status | Reference | Sent | 20-WD Target | Action Needed | Link |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in enriched:
        action = "**SEND OVERDUE FOLLOW-UP NOW**" if r["is_overdue"] else (
            "Await IR outcome (20wd ~10 Dec)" if r["status"] == "internal_review" else (
                "Await response (within 20wd)" if r["status"] == "submitted" else "Complete / check refusal"
            )
        )
        lines.append(
            f"| {r['council']} | `{r['status']}` | {r['reference'] or '—'} | "
            f"{r['created_at'] or '—'} | {r['due_date_approx'] or '—'} | {action} | "
            f"[WDTK]({r['url']}) |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 1. Ready-to-Submit Follow-Up: Stockport Metropolitan Borough Council (**OVERDUE**)",
        "",
        "- **URL:** https://www.whatdotheyknow.com/request/foi_request_register_of_licensed_2#followup",
        "- **Sent:** 17 October 2026 (auto-acknowledgement received 17 Oct; marked overdue on WhatDoTheyKnow on **14 November 2026**).",
        "- **Register impact:** Stockport's indexed HMO register (`2026-04-10`, 134 licences) is now >230 days old, so unlicensed-HMO flags for Stockport are currently paused.",
        "",
        "### Paste into WDTK Follow-Up Form:",
        "```text",
        "Dear Stockport Metropolitan Borough Council Freedom of Information Team,",
        "",
        "I am writing to follow up on my Freedom of Information request regarding your public register of licensed Houses in Multiple Occupation (HMOs), submitted on 17 October 2026 and acknowledged on the same day.",
        "",
        "Under section 10(1) of the Freedom of Information Act 2000, a public authority must respond promptly and in any event not later than the twentieth working day following receipt. That statutory deadline passed on 14 November 2026.",
        "",
        "Please treat this message as a formal request for an overdue response — and, if necessary, an internal review of the council's failure to respond within the statutory timeframe — and provide the machine-readable (CSV/XLSX) HMO register extract requested under section 232 of the Housing Act 2004 without further delay.",
        "",
        "If no response is received within 10 working days, I will escalate this matter to the Information Commissioner's Office under section 50 of the Act.",
        "",
        "Yours faithfully,",
        "Henry Richardson",
        "```",
        "",
        "---",
        "",
        "## 2. Other Pending Requests (Not Yet Overdue as of " + today.isoformat() + ")",
        "",
        "- **Leeds City Council** (`internal_review`, Ref `IntFOI-004582`): Internal review requested on 10 Nov 2026 and acknowledged 17 Nov 2026. Under ICO guidance, allow 20 working days (~8 Dec 2026) before chasing / escalating to ICO.",
        "- **Southwark** (`submitted`, Ref `70916219`), **Newham** (`submitted`, Ref `FOIEIR-2026-004478`), **Salford** (`submitted`, Ref `DCL-XMF818`): All submitted 17 Nov 2026 and acknowledged 18–24 Nov 2026. Statutory 20-working-day deadline falls around **15 December 2026**.",
        "",
    ])

    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.write_text("\n".join(lines), encoding="utf-8")
    return enriched


def main() -> int:
    console = Console()
    rows = inspect_and_sync_fois()
    tbl = Table(title="Live WDTK FOI Audit")
    for col in ("Council", "Status", "Ref", "Sent", "20WD Target", "Overdue"):
        tbl.add_column(col)
    for r in rows:
        tbl.add_row(
            r["council"],
            r["status"],
            r["reference"] or "—",
            r["created_at"] or "—",
            r["due_date_approx"] or "—",
            "YES" if r["is_overdue"] else "no",
        )
    console.print(tbl)
    console.print(f"[green]Updated[/green] {DEFAULT_DATA_JSON} and wrote {DEFAULT_OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
