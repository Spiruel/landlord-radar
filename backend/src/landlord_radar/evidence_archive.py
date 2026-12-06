"""Cryptographic SHA-256 evidence snapshotting for audited rental alerts.

Generates deterministic canonical JSON receipts per flagged listing capturing the
advert metadata, council register snapshot hash, EPC match, Street View check,
and calibrated probabilities so removed listings remain auditably verifiable.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path
from typing import Any

_VALID_LISTING_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


def file_sha256(path: Path) -> str | None:
    """Compute hex SHA-256 of a file in chunks, returning ``None`` if absent."""
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def build_evidence_snapshot(
    prop: dict[str, Any],
    raw_listing: dict[str, Any] | None = None,
    register_sha256: str | None = None,
    *,
    archived_at: str | None = None,
) -> dict[str, Any]:
    """Create a public-safe canonical evidence bundle with a deterministic ``evidence_sha256``."""
    ts = archived_at or dt.datetime.now(dt.timezone.utc).isoformat()
    raw = raw_listing or {}
    sv = prop.get("sv_verification") or {}

    core = {
        "listing_id": prop.get("listing_id"),
        "verdict_tier": prop.get("verdict_tier"),
        "detected_at": prop.get("detected_at"),
        "council": prop.get("council"),
        "register_snapshot_date": prop.get("register_snapshot_date"),
        "register_sha256": register_sha256,
        "url": prop.get("url") or raw.get("url"),
        "determined_address": prop.get("determined_address") or prop.get("address"),
        "full_postcode": prop.get("full_postcode") or prop.get("determined_postcode"),
        "bedrooms": prop.get("bedrooms"),
        "rent_pcm": prop.get("rent_pcm"),
        "agent_alias": prop.get("agent_name"),
        "raw_title": raw.get("title") or prop.get("address"),
        "raw_description": raw.get("description") or "",
        "raw_features": raw.get("features") or "",
        "raw_last_seen": str(raw.get("last_seen") or ""),
        **({"raw_html_sha256": raw.get("raw_html_sha256") or prop.get("raw_html_sha256")}
           if (raw.get("raw_html_sha256") or prop.get("raw_html_sha256")) else {}),
        "epc_lmk_key": None if prop.get("sv_refutation_fixed") else prop.get("epc_lmk_key"),
        "epc_url": prop.get("epc_url"),
        "sv_status": sv.get("status"),
        "sv_panoid": sv.get("panoid"),
        "sv_target_similarity": sv.get("target_similarity"),
        "sv_contrast_margin": sv.get("contrast_margin"),
        "p_statutory": prop.get("p_statutory"),
        "p_calibrated": prop.get("p_calibrated"),
        "calibrated_flags": [
            {
                "kind": f.get("kind"),
                "statute": f.get("statute"),
                "p_identity": f.get("p_identity"),
                "p_breach": f.get("p_breach"),
                "freshness_factor": f.get("freshness_factor"),
                "p_joint": f.get("p_joint"),
                "status": f.get("status"),
            }
            for f in (prop.get("calibrated_flags") or [])
        ],
    }
    canonical = json.dumps(core, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {
        "schema_version": 1,
        "archived_at": ts,
        "evidence_sha256": digest,
        "payload": core,
    }


def archive_public_evidence(
    props: list[dict[str, Any]],
    *,
    raw_by_id: dict[str, dict[str, Any]] | None = None,
    register_hashes: dict[str, str] | None = None,
    out_dir: Path,
    archived_at: str | None = None,
) -> dict[str, Any]:
    """Write canonical JSON snapshots, append-only history, and ``manifest.json`` to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_dir = out_dir / "history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    prev_manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            prev_manifest = {}

    ts = archived_at or dt.datetime.now(dt.timezone.utc).isoformat()
    raw_lookup = raw_by_id or {}
    reg_lookup = register_hashes or {}
    manifest_entries: dict[str, dict[str, Any]] = dict(prev_manifest.get("entries") or {})
    history: list[dict[str, Any]] = list(prev_manifest.get("history") or [])
    last_digest_by_id: dict[str, str] = {}
    for item in history:
        if item.get("listing_id") and item.get("evidence_sha256"):
            last_digest_by_id[str(item["listing_id"])] = str(item["evidence_sha256"])

    for prop in props:
        lid = str(prop.get("listing_id") or "")
        if not lid:
            continue
        if not _VALID_LISTING_ID_RE.match(lid):
            raise ValueError(f"Invalid listing_id for archive path: {lid!r}")
        council = str(prop.get("council") or "")
        reg_hash = reg_lookup.get(council)
        snap = build_evidence_snapshot(
            prop,
            raw_listing=raw_lookup.get(lid),
            register_sha256=reg_hash,
            archived_at=ts,
        )
        digest = snap["evidence_sha256"]
        snap_path = out_dir / f"{lid}.json"
        snap_path.write_text(json.dumps(snap, sort_keys=True, ensure_ascii=False, indent=2), encoding="utf-8")
        hist_path = hist_dir / f"{lid}_{digest[:12]}.json"
        if not hist_path.exists():
            hist_path.write_text(json.dumps(snap, sort_keys=True, ensure_ascii=False, indent=2), encoding="utf-8")
        prop["evidence_sha256"] = digest
        prop["evidence_archived_at"] = ts
        entry = {
            "evidence_sha256": digest,
            "archived_at": ts,
            "register_sha256": reg_hash,
            "verdict_tier": prop.get("verdict_tier"),
        }
        manifest_entries[lid] = entry
        if last_digest_by_id.get(lid) != digest:
            history.append({"listing_id": lid, **entry})
            last_digest_by_id[lid] = digest

    manifest = {
        "generated_at": ts,
        "count": len(manifest_entries),
        "entries": manifest_entries,
        "history": history,
    }
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
