"""Offline unit tests for deterministic SHA-256 evidence snapshotting."""

from __future__ import annotations

import json
from pathlib import Path

from landlord_radar.evidence_archive import archive_public_evidence, build_evidence_snapshot


def test_build_and_archive_deterministic_sha256(tmp_path: Path) -> None:
    prop = {
        "listing_id": "openrent-42",
        "verdict_tier": "likely_illegal",
        "detected_at": "2026-11-27",
        "council": "Liverpool",
        "register_snapshot_date": "2026-11-17",
        "address": "Elm Rd, L6",
        "full_postcode": "L6 1AA",
        "bedrooms": 6,
        "rent_pcm": 2400.0,
        "agent_name": "bold-otter-3",
        "p_statutory": 0.91,
        "p_calibrated": 0.91,
        "calibrated_flags": [
            {"kind": "no_licence_mandatory", "statute": "Housing Act 2004", "p_identity": 0.99, "p_breach": 0.92, "freshness_factor": 0.98, "p_joint": 0.90, "status": "active"}
        ],
    }
    snap1 = build_evidence_snapshot(prop, register_sha256="abc123", archived_at="2026-11-27T12:00:00Z")
    snap2 = build_evidence_snapshot(prop, register_sha256="abc123", archived_at="2026-11-27T12:00:01Z")
    # Digest covers immutable content payload regardless of archive timestamp
    assert snap1["evidence_sha256"] == snap2["evidence_sha256"]
    assert len(snap1["evidence_sha256"]) == 64

    manifest = archive_public_evidence(
        [prop],
        register_hashes={"Liverpool": "abc123"},
        out_dir=tmp_path / "snaps",
        archived_at="2026-11-27T12:00:00Z",
    )
    assert manifest["count"] == 1
    assert prop["evidence_sha256"] == snap1["evidence_sha256"]
    saved = json.loads((tmp_path / "snaps" / "openrent-42.json").read_text())
    assert saved["evidence_sha256"] == snap1["evidence_sha256"]
