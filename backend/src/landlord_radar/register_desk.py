"""The Register desk: one local place to refresh every council register by hand.

It is the back end for backend/scripts/register_desk.py (a small web server on
127.0.0.1) and the browser collector extension:

* the extension sends its progress after every results page; when a council's
  capture covers every district (and every site, for Croydon) the desk files it in
  data/inbox/<council>/ and loads it with scripts/ingest_inbox.py;
* any other council's register (a PDF, a spreadsheet, an emailed CSV) can be
  dropped onto the desk page and is loaded the same way;
* it tells the extension which council to open next, stalest register first;
* rebuild (scripts/rebuild_site.py) and publish (commit + push the data) are
  buttons, run only when pressed.

Every search on the councils' sites is still made by a person in their own
browser; the desk only receives what the collector saved.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .constants import REGISTER_MAX_AGE_DAYS
from landlord_radar.metastreet import (
    ALL_REGISTERS,
    CAPTURE_FORMAT,
    TascomiRegister,
    coverage_gaps,
    hosts_for_council,
    register_for_host,
    register_url,
)

UPLOAD_SUFFIXES = (".csv", ".xlsx", ".xls", ".pdf")
FRESH_DAYS = 30  # a register newer than this isn't offered as "next"
PAUSE_DAYS = REGISTER_MAX_AGE_DAYS


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


@dataclass
class Job:
    id: str
    name: str
    cmd: list[str]
    status: str = "queued"  # queued, running, ok, failed
    started_at: str | None = None
    finished_at: str | None = None
    output: str = ""

    def view(self, tail: int = 4000) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "status": self.status, "started_at": self.started_at,
                "finished_at": self.finished_at, "output": self.output[-tail:]}


@dataclass
class Desk:
    backend: Path
    python: str = sys.executable
    run_jobs: bool = True  # tests switch this off
    jobs: list[Job] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.data = self.backend / "data"
        self.captures = self.data / "register_captures"
        self.inbox = self.data / "inbox"
        self.store = self.data / "landlord_radar.duckdb"
        self.captures.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()  # one job at a time: they all write the store
        self._loaded_cache: dict[str, dict[str, Any]] = {}
        self._impact: tuple[float, dict[str, int]] = (0.0, {})

    def listing_counts(self) -> dict[str, int]:
        """Flagged listings per council in the last export: where a fresh register matters most."""
        path = self.backend / "docs" / "data.json"
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return {}
        if mtime != self._impact[0]:
            counts: dict[str, int] = {}
            try:
                for p in json.loads(path.read_text(encoding="utf-8")).get("properties") or []:
                    if p.get("council"):
                        counts[p["council"]] = counts.get(p["council"], 0) + 1
            except (OSError, ValueError):
                pass
            self._impact = (mtime, counts)
        return self._impact[1]

    # ------------------------------------------------------------- store
    def loaded_registers(self) -> dict[str, dict[str, Any]]:
        """Latest snapshot per council from the store; the last good read if it's locked."""
        try:
            import duckdb

            con = duckdb.connect(str(self.store), read_only=True)
            try:
                rows = con.execute(
                    "SELECT council, max(snapshot_date), arg_max(n_licences, snapshot_date) FROM registers GROUP BY 1"
                ).fetchall()
            finally:
                con.close()
            self._loaded_cache = {c: {"snapshot_date": d.isoformat() if d else None, "n_licences": n} for c, d, n in rows}
        except Exception:
            pass
        return self._loaded_cache

    def known_councils(self) -> list[str]:
        names = {r.council for r in ALL_REGISTERS} | set(self.loaded_registers())
        try:
            import yaml

            man = yaml.safe_load((self.data / "registers_manifest.yaml").read_text()) or {}
            names.update(e["council"] for e in man.get("registers") or [] if e.get("council"))
        except Exception:
            pass
        return sorted(names)

    # ------------------------------------------------------------- captures
    def capture_path(self, host: str) -> Path:
        return self.captures / f"{re.sub(r'[^a-z0-9.-]', '_', host.lower())}.json"

    def read_capture(self, host: str) -> dict[str, Any] | None:
        p = self.capture_path(host)
        try:
            return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
        except (OSError, ValueError):
            return None

    def capture_summary(self, host: str) -> dict[str, Any] | None:
        cap = self.read_capture(host)
        if cap is None:
            return None
        ds = cap.get("districts") or {}
        gaps = coverage_gaps(cap)
        base = [k for k, d in ds.items() if not d.get("extra")]
        return {"records": len(cap.get("records") or []), "searches": len(base), "gaps": len(gaps),
                "complete": not gaps, "updated_at": cap.get("exported_at"), "gap_list": gaps[:12]}

    def council_complete(self, council: str) -> bool:
        hosts = hosts_for_council(council)
        return bool(hosts) and all((s := self.capture_summary(h)) and s["complete"] for h in hosts)

    def save_capture(self, cap: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(cap, dict) or cap.get("format") != CAPTURE_FORMAT:
            return {"ok": False, "error": "not a register-collector file"}
        reg = register_for_host(str(cap.get("host") or ""))
        if reg is None:
            return {"ok": False, "error": f"unknown register site {cap.get('host')!r}"}
        host = reg.host
        cap["host"] = host
        cap["council"] = reg.council
        tmp = self.capture_path(host).with_suffix(".tmp")
        tmp.write_text(json.dumps(cap), encoding="utf-8")
        tmp.replace(self.capture_path(host))
        gaps = coverage_gaps(cap)
        out: dict[str, Any] = {"ok": True, "complete": not gaps, "gaps": len(gaps), "council": reg.council}
        if not gaps:
            if self.council_complete(reg.council):
                folder = self.inbox / slugify(reg.council)
                folder.mkdir(parents=True, exist_ok=True)
                for h in hosts_for_council(reg.council):
                    (folder / f"register-collector-{h}.json").write_text(
                        self.capture_path(h).read_text(encoding="utf-8"), encoding="utf-8")
                job = self.ingest(reg.council)
                out["ingest"] = f"loading {reg.council}" if job else "saved to the inbox"
            else:
                others = [h for h in hosts_for_council(reg.council) if h != host]
                out["ingest"] = f"waiting for {', '.join(others)}"
        return out

    # ------------------------------------------------------------- uploads
    def save_upload(self, council: str, filename: str, data: bytes, snapshot: str | None) -> dict[str, Any]:
        if council not in self.known_councils():
            return {"ok": False, "error": f"unknown council {council!r}"}
        name = Path(filename).name
        if not name or Path(name).suffix.lower() not in UPLOAD_SUFFIXES:
            return {"ok": False, "error": f"use a CSV, Excel or PDF file (got {name!r})"}
        if not data:
            return {"ok": False, "error": "the file is empty"}
        if snapshot:
            try:
                d = dt.date.fromisoformat(snapshot)
            except ValueError:
                return {"ok": False, "error": "snapshot date must be YYYY-MM-DD"}
            if d > dt.date.today():
                return {"ok": False, "error": "snapshot date is in the future"}
        folder = self.inbox / slugify(council)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)
        if snapshot:
            (folder / "snapshot.txt").write_text(snapshot + "\n", encoding="utf-8")
        job = self.ingest(council)
        return {"ok": True, "saved": f"data/inbox/{folder.name}/{name}", "job": job.id if job else None}

    # ------------------------------------------------------------- next council
    def next_register(self, after_host: str | None = None) -> dict[str, Any] | None:
        loaded = self.loaded_registers()
        impact = self.listing_counts()
        after = register_for_host(after_host or "")
        today = dt.date.today()

        def age(council: str) -> int:
            snap = (loaded.get(council) or {}).get("snapshot_date")
            return 10**6 if not snap else (today - dt.date.fromisoformat(snap)).days

        cands = []
        for r in ALL_REGISTERS:
            if not r.available or (after is not None and r.host == after.host):
                continue
            s = self.capture_summary(r.host)
            if s and s["complete"]:
                continue
            if age(r.council) < FRESH_DAYS and not (s and not s["complete"]):
                continue
            same_council = after is not None and r.council == after.council
            # Croydon's second site straight after its first; then registers that are
            # missing or near the 180-day limit; then where most listings are flagged.
            cands.append((0 if same_council else 1, 0 if age(r.council) >= PAUSE_DAYS - 30 else 1,
                          -impact.get(r.council, 0), -age(r.council), r.council, r.host, r))
        if not cands:
            return None
        r = sorted(cands, key=lambda c: c[:6])[0][6]
        return {"council": r.council, "host": r.host, "url": register_url(r)}

    # ------------------------------------------------------------- listing
    def councils(self) -> list[dict[str, Any]]:
        from landlord_radar.register_quality import expected_hmos_for_council, load_expected_hmos

        loaded = self.loaded_registers()
        try:
            hmos_data = load_expected_hmos()
        except Exception:
            hmos_data = {}
        today = dt.date.today()
        out: dict[str, dict[str, Any]] = {}
        for name in self.known_councils():
            info = loaded.get(name) or {}
            snap = info.get("snapshot_date")
            left = None if not snap else PAUSE_DAYS - (today - dt.date.fromisoformat(snap)).days
            out[name] = {"council": name, "slug": slugify(name), "snapshot_date": snap, "n_licences": info.get("n_licences"),
                         "expected_hmos": expected_hmos_for_council(name, hmos_data),
                         "days_left": left, "sites": [], "method": "file", "flagged": self.listing_counts().get(name, 0)}
        for r in ALL_REGISTERS:
            c = out[r.council]
            c["method"] = "collector" if r.available or c["method"] == "collector" else c["method"]
            c["sites"].append({"host": r.host, "url": register_url(r), "available": r.available, "note": r.note,
                               "kind": "tascomi" if isinstance(r, TascomiRegister) else "metastreet",
                               "capture": self.capture_summary(r.host)})
        # Same order as "Start collecting": missing or nearly paused first, then by flagged listings.
        return sorted(out.values(), key=lambda c: (
            0 if c["days_left"] is None or c["days_left"] < 30 else 1, -c["flagged"],
            c["days_left"] if c["days_left"] is not None else -10**6, c["council"]))

    # ------------------------------------------------------------- jobs
    def _start(self, name: str, cmd: list[str], cwd: Path) -> Job | None:
        job = Job(id=uuid.uuid4().hex[:10], name=name, cmd=cmd)
        self.jobs.append(job)
        del self.jobs[:-30]
        if not self.run_jobs:
            return job

        def work() -> None:
            with self._lock:
                job.status, job.started_at = "running", dt.datetime.now().isoformat(timespec="seconds")
                try:
                    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        job.output += line
                    code = proc.wait()
                    job.status = "ok" if code == 0 else "failed"
                except Exception as exc:  # the desk must keep running
                    job.output += f"\n{exc}"
                    job.status = "failed"
                job.finished_at = dt.datetime.now().isoformat(timespec="seconds")

        threading.Thread(target=work, daemon=True).start()
        return job

    def ingest(self, council: str) -> Job | None:
        return self._start(f"Load {council}", [self.python, "scripts/ingest_inbox.py", "--no-input", "--only",
                                               slugify(council), "--downloads", str(self.data / "_no_downloads")],
                           self.backend)

    def rebuild(self) -> Job | None:
        return self._start("Rebuild site data", [self.python, "scripts/rebuild_site.py"], self.backend)

    def publish(self) -> Job | None:
        script = (
            "set -e; "
            "branch=$(git rev-parse --abbrev-ref HEAD); "
            "if [ \"$branch\" != \"master\" ]; then echo \"On branch '$branch'; switch to master before publishing.\" >&2; exit 1; fi; "
            "uv run python scripts/run_placebos.py --strict; "
            "uv run python scripts/run_audits.py --strict; "
            "uv run python scripts/check_public_hygiene.py; "
            "cd ..; "
            "git add frontend/api frontend/sv_assets frontend/audits.json backend/data/registers_manifest.yaml; "
            "if git diff --cached --quiet; then echo 'Nothing new to publish.'; exit 0; fi; "
            "git commit -q -m 'chore(data): rebuild with refreshed council registers'; "
            "git push origin master; git log --oneline -1"
        )
        return self._start("Publish", ["bash", "-c", script], self.backend)

    def job_views(self) -> list[dict[str, Any]]:
        return [j.view() for j in reversed(self.jobs)]


def wait_for(job: Job, timeout: float = 600) -> Job:
    end = time.time() + timeout
    while job.status in ("queued", "running") and time.time() < end:
        time.sleep(0.2)
    return job
