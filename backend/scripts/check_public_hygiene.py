#!/usr/bin/env python3
"""Public-site hygiene and PII gate for Landlord Radar.

Verifies before publishing or GitHub Pages deployment that:
1. Raw un-sanitised artefacts (`backend/docs/data.json`, `backend/docs/index.html`,
   `backend/docs/sv_assets/`) are never tracked in git.
2. Public API JSON payloads (`frontend/api/v1/alerts.json`, `index.json`) contain no
   raw agent/landlord PII fields, no filesystem paths, no unconfirmed or refuted
   door-level EPC details/full postcodes, and valid `evidence_sha256` hashes.
3. Every referenced `sv_assets/` path exists under `frontend/`.
4. `frontend/audits.json` exists and reports zero failing gates (`failures == 0`).

Zero third-party dependencies so `--deploy-check` can run safely inside the
lightweight GitHub Pages deploy workflow without installing backend dependencies.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_FORBIDDEN_PROP_KEYS = ("raw_agent_name", "raw_landlord_name", "landlord_phone", "agent_phone")
_DOOR_EPC_KEYS = ("epc_address", "epc_postcode", "epc_lmk_key", "full_postcode")


def _walk_strings(obj: Any):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _walk_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_strings(v)


def _check_git_tracked_raw_docs(repo_root: Path) -> list[str]:
    if not (repo_root / ".git").exists():
        return []
    res = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "backend/docs/"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return [f"git ls-files backend/docs/ failed: {res.stderr.strip()}"]
    bad = [
        line.strip()
        for line in res.stdout.splitlines()
        if line.strip() in {"backend/docs/data.json", "backend/docs/index.html"}
        or line.strip().startswith("backend/docs/sv_assets/")
    ]
    if bad:
        return [f"raw un-sanitised path tracked in git: {p}" for p in bad]
    return []


def check_repo_hygiene(repo_root: Path, *, deploy_check: bool = False) -> list[str]:
    """Return a list of hygiene violation strings (empty when clean)."""
    errors: list[str] = []
    if not deploy_check:
        errors.extend(_check_git_tracked_raw_docs(repo_root))

    frontend = repo_root / "frontend"
    alerts_path = frontend / "api" / "v1" / "alerts.json"
    index_path = frontend / "api" / "v1" / "index.json"
    audits_path = frontend / "audits.json"

    for req in (alerts_path, index_path, audits_path):
        if not req.exists():
            errors.append(f"missing required public file: {req.relative_to(repo_root)}")

    if errors and not alerts_path.exists():
        return errors

    if alerts_path.exists():
        try:
            alerts = json.loads(alerts_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"invalid JSON in frontend/api/v1/alerts.json: {exc}")
            alerts = {}

        props = alerts.get("properties")
        if not isinstance(props, list):
            errors.append("frontend/api/v1/alerts.json missing 'properties' list")
            props = []

        for idx, prop in enumerate(props):
            lid = str(prop.get("listing_id") or f"index-{idx}")
            for key in _FORBIDDEN_PROP_KEYS:
                if key in prop:
                    errors.append(f"{lid}: forbidden raw key '{key}' present in public alerts.json")

            for s in _walk_strings(prop):
                if "/Users/" in s or "/home/" in s:
                    errors.append(f"{lid}: local filesystem path leaked in string '{s[:80]}'")
                if s.startswith("sv_assets/") or "/sv_assets/" in s:
                    rel = s.lstrip("./")
                    if ".." in Path(rel).parts or not (frontend / rel).exists():
                        errors.append(f"{lid}: referenced sv_asset missing under frontend/: {s}")

            sv = prop.get("sv_verification") or {}
            confirmed_door = (
                prop.get("determined_postcode_type") == "exact_door"
                and sv.get("status") != "refuted_wrong_uprn"
            )
            if not confirmed_door:
                for key in _DOOR_EPC_KEYS:
                    if prop.get(key):
                        errors.append(f"{lid}: unconfirmed/refuted property leaks door field '{key}'")

            ev_sha = str(prop.get("evidence_sha256") or "")
            if not _SHA256_RE.match(ev_sha):
                errors.append(f"{lid}: missing or invalid 64-hex 'evidence_sha256'")

    if index_path.exists():
        try:
            idx_data = json.loads(index_path.read_text(encoding="utf-8"))
            raw_text = json.dumps(idx_data)
            for key in _FORBIDDEN_PROP_KEYS:
                if f'"{key}"' in raw_text:
                    errors.append(f"frontend/api/v1/index.json contains forbidden key '{key}'")
        except Exception as exc:
            errors.append(f"invalid JSON in frontend/api/v1/index.json: {exc}")

    if audits_path.exists():
        try:
            aud = json.loads(audits_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"invalid JSON in frontend/audits.json: {exc}")
            aud = {}
        failures = int(aud.get("failures", 1))
        if failures != 0:
            errors.append(f"frontend/audits.json reports {failures} failing gate(s)")
        cards = {c.get("id"): c for c in (aud.get("cards") or []) if isinstance(c, dict)}
        pl_card = cards.get("end_to_end_placebos")
        if pl_card is not None and pl_card.get("status") == "fail":
            errors.append("frontend/audits.json end_to_end_placebos card is failing")

    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check public Landlord Radar artefacts for PII or audit violations.")
    ap.add_argument(
        "--deploy-check",
        action="store_true",
        help="Skip git index check (for isolated CI/Pages deploy workspaces) and validate built frontend artefacts.",
    )
    ap.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parents[2]),
        help="Repository root directory.",
    )
    args = ap.parse_args(argv)
    root = Path(args.repo_root).resolve()
    violations = check_repo_hygiene(root, deploy_check=args.deploy_check)
    if violations:
        print(f"PUBLIC HYGIENE CHECK FAILED ({len(violations)} violation(s)):", file=sys.stderr)
        for v in violations[:50]:
            print(f"  - {v}", file=sys.stderr)
        if len(violations) > 50:
            print(f"  ... and {len(violations) - 50} more.", file=sys.stderr)
        return 1
    print("Public hygiene check passed: no PII leaks, no unconfirmed door EPC fields, all hashes and assets verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
