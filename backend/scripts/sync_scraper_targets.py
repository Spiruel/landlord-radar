#!/usr/bin/env python3
"""Generate backend/openrent_hmo_scraper/targets.json from register quality & metadata.

Combines:
- backend/data/registers_manifest.yaml (indexed councils + fallback snapshot_date)
- landlord_radar.register_quality.register_quality() (measured completeness & currency_date)
- landlord_radar.calibration.register_freshness_survival() (freshness decay & 180-day gate)
- landlord_radar.register_quality.load_expected_hmos() (official HMO population scale)
- backend/data/landlord_radar.duckdb licences table (observed high-density outward districts)
- frontend/tools/register-collector/registers.js (fallback/secondary outward districts)

Tier order:
1. high_confidence (freshness > 0, completeness >= 0.75, confidence_ceiling >= 0.65)
2. partial_indexed (freshness > 0, below high_confidence bar)
3. stale_indexed   (freshness_survival <= 0, i.e. > 180 days by currency_date / snapshot_date)
4. secondary       (unindexed target councils, ordered by expected_hmos descending)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import duckdb
import yaml

from landlord_radar.calibration import register_freshness_survival
from landlord_radar.register_quality import (
    _key,
    expected_hmos_for_council,
    load_expected_hmos,
    register_quality,
)


BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
DEFAULT_MANIFEST = BACKEND_DIR / "data" / "registers_manifest.yaml"
DEFAULT_DB = BACKEND_DIR / "data" / "landlord_radar.duckdb"
DEFAULT_REGISTERS_JS = REPO_ROOT / "frontend" / "tools" / "register-collector" / "registers.js"
DEFAULT_OUT = BACKEND_DIR / "openrent_hmo_scraper" / "targets.json"

STALE_AFTER_DAYS = 180
MIN_LICENCES_PER_OUTWARD = 3
DEFAULT_SECONDARY_SEARCHES = [
    ("Leeds", 6500),
    ("Cardiff", 4500),
    ("Salford", 3000),
    ("Newham", 8000),
]

SEARCH_TERM_OVERRIDES = {
    "Bristol, City of": "Bristol",
    "Bath and North East Somerset": "Bath",
    "Kensington and Chelsea": "Kensington and Chelsea",
    "Kingston upon Thames": "Kingston",
    "Newcastle upon Tyne": "Newcastle",
}

_OUTWARD_RE = re.compile(r"^[A-Z]{1,2}[0-9][0-9A-Z]?$")


def clean_search_name(council: str) -> str:
    if council in SEARCH_TERM_OVERRIDES:
        return SEARCH_TERM_OVERRIDES[council]
    return re.sub(r",\s*City of$", "", council).strip()


def load_collector_districts(registers_js: Path) -> tuple[dict[str, list[str]], list[tuple[str, int, list[str]]]]:
    """Return ({norm_council: [districts]}, [(council, expected_hmos, districts)]) from registers.js."""
    if not registers_js.exists():
        return {}, []
    raw = registers_js.read_text(encoding="utf-8")
    match = re.search(r"MSC_REGISTERS\s*=\s*(\{.*\})\s*;?", raw, re.DOTALL)
    if not match:
        return {}, []
    payload = json.loads(match.group(1))
    by_norm: dict[str, list[str]] = defaultdict(list)
    all_councils: dict[str, tuple[str, int, list[str]]] = {}
    for entry in payload.values():
        council = str(entry.get("council") or "").strip()
        if not council:
            continue
        norm = _key(council)
        districts = [
            str(d).strip().upper()
            for d in (entry.get("districts") or [])
            if _OUTWARD_RE.match(str(d).strip().upper())
        ]
        for d in districts:
            if d not in by_norm[norm]:
                by_norm[norm].append(d)
        exp = int(entry.get("expected_hmos") or 0)
        if norm not in all_councils:
            all_councils[norm] = (council, exp, list(by_norm[norm]))
        else:
            prev_council, prev_exp, _ = all_councils[norm]
            all_councils[norm] = (prev_council, max(prev_exp, exp), list(by_norm[norm]))
    return dict(by_norm), list(all_councils.values())


def load_duckdb_districts(db_path: Path) -> dict[str, list[tuple[str, int]]]:
    """Extract observed (postcode_outward, licence_count) per council from DuckDB licences."""
    if not db_path.exists():
        return {}
    by_norm: dict[str, list[tuple[str, int]]] = defaultdict(list)
    with duckdb.connect(str(db_path), read_only=True) as conn:
        try:
            rows = conn.execute(
                """
                SELECT council, UPPER(TRIM(postcode_outward)) AS outward, COUNT(*) AS n
                FROM licences
                WHERE council IS NOT NULL AND postcode_outward IS NOT NULL AND TRIM(postcode_outward) != ''
                GROUP BY 1, 2
                ORDER BY 1, n DESC, 2
                """
            ).fetchall()
        except (duckdb.BinderException, duckdb.CatalogException):
            return {}

    grouped: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for council, outward, n in rows:
        if _OUTWARD_RE.match(outward):
            grouped[_key(council)].append((outward, int(n)))
    for norm, items in grouped.items():
        filtered = [(outward, n) for outward, n in items if n >= MIN_LICENCES_PER_OUTWARD]
        if not filtered:
            filtered = items[:15]
        by_norm[norm] = filtered
    return dict(by_norm)


def load_duckdb_register_quality(db_path: Path) -> tuple[dict[str, dict], bool]:
    """Run register_quality(conn) against db_path, handling minimal test schemas cleanly."""
    if not db_path.exists():
        return {}, False
    with duckdb.connect(str(db_path), read_only=True) as conn:
        try:
            rq = register_quality(conn)
        except (duckdb.BinderException, duckdb.CatalogException):
            return {}, False
    return {_key(council): info for council, info in rq.items()}, True


def build_targets(
    *,
    manifest_path: Path = DEFAULT_MANIFEST,
    db_path: Path = DEFAULT_DB,
    registers_js: Path = DEFAULT_REGISTERS_JS,
    today: dt.date | None = None,
) -> dict:
    ref_day = today or dt.date.today()
    manifest_raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    manifest_rows = manifest_raw.get("registers") or []

    expected_data = load_expected_hmos()
    msc_by_norm, msc_councils = load_collector_districts(registers_js)
    db_by_norm = load_duckdb_districts(db_path)
    rq_by_norm, rq_available = load_duckdb_register_quality(db_path)

    indexed_by_norm: dict[str, dict] = {}
    for row in manifest_rows:
        council = str(row.get("council") or "").strip()
        if not council:
            continue
        norm = _key(council)
        snap_str = str(row.get("snapshot_date") or "")[:10]
        rq_info = rq_by_norm.get(norm)
        cur_raw = (rq_info or {}).get("currency_date")
        cur_iso = str(cur_raw)[:10] if cur_raw else None

        # Match calibration.py & frontend: 180-day freshness gate uses snapshot_date,
        # while register_quality mandatory completeness already reflects issue-date gaps.
        if snap_str:
            try:
                snap_date = dt.date.fromisoformat(snap_str)
                age_days = max(0, (ref_day - snap_date).days)
                snap_iso = snap_date.isoformat()
            except ValueError:
                age_days = 9999
                snap_iso = None
        else:
            age_days = 9999
            snap_iso = None

        freshness_survival, _ = register_freshness_survival(council, snap_iso, age_days)

        measured_comp = None
        if rq_info is not None:
            measured_comp = rq_info.get("mandatory")
            if measured_comp is None:
                measured_comp = rq_info.get("official")
            if measured_comp is None:
                measured_comp = rq_info.get("other")

        if measured_comp is not None:
            comp_eff = float(measured_comp)
            reported_comp = round(float(measured_comp), 4)
        elif not rq_available:
            # Minimal test DB fallback without issued/scheme columns: use snapshot age and default 1.0
            comp_eff = 1.0
            reported_comp = 1.0
        else:
            comp_eff = 0.5
            reported_comp = None

        exp = int(expected_hmos_for_council(council, expected_data) or 0)
        confidence_ceiling = round(comp_eff * freshness_survival, 4)
        priority_score = round((confidence_ceiling ** 2) * math.log1p(exp), 4)

        if freshness_survival <= 0:
            tier = "stale_indexed"
        elif comp_eff >= 0.75 and confidence_ceiling >= 0.65:
            tier = "high_confidence"
        else:
            tier = "partial_indexed"

        record = {
            "council": council,
            "norm": norm,
            "tier": tier,
            "snapshot_date": snap_str or None,
            "currency_date": cur_iso,
            "age_days": age_days,
            "expected_hmos": exp,
            "register_completeness": reported_comp,
            "freshness_survival": freshness_survival,
            "confidence_ceiling": confidence_ceiling,
            "priority_score": priority_score,
        }
        if norm not in indexed_by_norm or age_days < indexed_by_norm[norm]["age_days"]:
            indexed_by_norm[norm] = record

    def _collect_districts(norm: str) -> list[tuple[str, int | None]]:
        # When DuckDB has observed active districts, use ONLY those high-density districts
        # sorted by licence count DESC so peripheral zero-licence postcodes don't dilute runs.
        observed = db_by_norm.get(norm)
        if observed:
            return [(code, count) for code, count in observed]
        return [(code, None) for code in msc_by_norm.get(norm, [])]

    targets: list[dict] = []
    seen_locations: set[str] = set()

    def _add_location(
        location: str,
        tier: str,
        council: str,
        *,
        expected_hmos: int | None,
        register_completeness: float | None,
        freshness_survival: float | None,
        confidence_ceiling: float | None,
        priority_score: float,
        currency_date: str | None,
        district_licences: int | None,
    ) -> None:
        loc = location.strip()
        if not loc or loc in seen_locations:
            return
        seen_locations.add(loc)
        targets.append({
            "location": loc,
            "tier": tier,
            "council": council,
            "expected_hmos": expected_hmos,
            "register_completeness": register_completeness,
            "freshness_survival": freshness_survival,
            "confidence_ceiling": confidence_ceiling,
            "priority_score": priority_score,
            "currency_date": currency_date,
            "district_licences": district_licences,
        })

    # Indexed tiers: high_confidence -> partial_indexed -> stale_indexed
    for tier_name in ("high_confidence", "partial_indexed", "stale_indexed"):
        councils = [c for c in indexed_by_norm.values() if c["tier"] == tier_name]
        councils.sort(key=lambda c: (-c["priority_score"], -c["confidence_ceiling"], -c["expected_hmos"], c["council"]))
        for c in councils:
            search_name = clean_search_name(c["council"])
            _add_location(
                search_name,
                tier_name,
                c["council"],
                expected_hmos=c["expected_hmos"],
                register_completeness=c["register_completeness"],
                freshness_survival=c["freshness_survival"],
                confidence_ceiling=c["confidence_ceiling"],
                priority_score=c["priority_score"],
                currency_date=c["currency_date"],
                district_licences=None,
            )
            for district, count in _collect_districts(c["norm"]):
                _add_location(
                    district,
                    tier_name,
                    c["council"],
                    expected_hmos=c["expected_hmos"],
                    register_completeness=c["register_completeness"],
                    freshness_survival=c["freshness_survival"],
                    confidence_ceiling=c["confidence_ceiling"],
                    priority_score=c["priority_score"],
                    currency_date=c["currency_date"],
                    district_licences=count,
                )

    # Secondary unindexed councils ordered by expected_hmos DESC
    secondary_pool: dict[str, tuple[str, int, list[str]]] = {}
    for council, exp, districts in msc_councils:
        norm = _key(council)
        if norm in indexed_by_norm:
            continue
        official_exp = expected_hmos_for_council(council, expected_data)
        secondary_pool[norm] = (council, int(official_exp or exp or 0), districts)

    for council, fallback_exp in DEFAULT_SECONDARY_SEARCHES:
        norm = _key(council)
        if norm in indexed_by_norm or norm in secondary_pool:
            continue
        official_exp = expected_hmos_for_council(council, expected_data)
        secondary_pool[norm] = (council, int(official_exp or fallback_exp), msc_by_norm.get(norm, []))

    secondary_sorted = sorted(secondary_pool.values(), key=lambda x: (-x[1], x[0]))
    for council, exp, districts in secondary_sorted:
        search_name = clean_search_name(council)
        _add_location(
            search_name,
            "secondary",
            council,
            expected_hmos=exp,
            register_completeness=None,
            freshness_survival=0.0,
            confidence_ceiling=0.0,
            priority_score=0.0,
            currency_date=None,
            district_licences=None,
        )
        for district in districts:
            _add_location(
                district,
                "secondary",
                council,
                expected_hmos=exp,
                register_completeness=None,
                freshness_survival=0.0,
                confidence_ceiling=0.0,
                priority_score=0.0,
                currency_date=None,
                district_licences=None,
            )

    tier_counts = defaultdict(int)
    for item in targets:
        tier_counts[item["tier"]] += 1

    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "stale_after_days": STALE_AFTER_DAYS,
        "summary": {
            "total_locations": len(targets),
            "tier_counts": dict(tier_counts),
            "indexed_councils": len(indexed_by_norm),
        },
        "targets": targets,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate openrent_hmo_scraper/targets.json")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--registers-js", type=Path, default=DEFAULT_REGISTERS_JS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    payload = build_targets(
        manifest_path=args.manifest,
        db_path=args.db,
        registers_js=args.registers_js,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary = payload["summary"]
    print(
        f"Wrote {summary['total_locations']} targets across "
        f"{summary['indexed_councils']} indexed councils -> {args.out} "
        f"({summary['tier_counts']})"
    )


if __name__ == "__main__":
    main()
