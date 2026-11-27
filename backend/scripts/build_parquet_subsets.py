#!/usr/bin/env python3
"""Build compact ZSTD Parquet subsets for OS Open UPRN, EPC certificates, and GOV.UK FTT RRO decisions.

Rather than keeping ~28 GB of raw national CSV exports on disk, this script
filters OS Open UPRN (to ±1.2 km bounding boxes around scraped OpenRent listings)
and EPC records into compact Parquet files under ``data/parquet/`` and loads
them directly into ``data/landlord_radar.duckdb``.
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import re
import time
import zipfile
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import requests

from landlord_radar.calibration import extract_full_postcode
from landlord_radar.ftt_validation import fetch_ftt_rro_decisions
from landlord_radar.normalise import normalise_address
from landlord_radar.store import connect
from landlord_radar.uprn import wgs84_to_osgb36

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PARQUET_DIR = DATA_DIR / "parquet"
PI_DB = ROOT / "openrent_hmo_scraper" / "hmo_properties.db"
MAIN_DB = DATA_DIR / "landlord_radar.duckdb"
DOCS_JSON = ROOT / "docs" / "data.json"
FE_JSON = ROOT.parent / "frontend" / "data.json"

OS_UPRN_CSV_REDIRECT = "https://api.os.uk/downloads/v1/products/OpenUPRN/downloads?area=GB&format=CSV&redirect"


def build_uprn_parquet(
    *,
    pi_db_path: pathlib.Path = PI_DB,
    out_parquet: pathlib.Path = PARQUET_DIR / "uprn_subset.parquet",
    main_db_path: pathlib.Path = MAIN_DB,
    pad_m: float = 1200.0,
) -> dict[str, Any]:
    """Download OS Open UPRN CSV zip to `/tmp`, filter to active listing bounding boxes,
    write compact ZSTD Parquet, load into DuckDB ``uprn_points``, and delete `/tmp` archive.
    """
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    pi_conn = duckdb.connect(str(pi_db_path), read_only=True)
    try:
        cells = pi_conn.execute(
            """
            SELECT DISTINCT round(lat, 2) AS rlat, round(lng, 2) AS rlng
            FROM properties
            WHERE lat IS NOT NULL AND lng IS NOT NULL
            """
        ).fetchall()
    finally:
        pi_conn.close()

    lats = np.array([float(r[0]) for r in cells])
    lngs = np.array([float(r[1]) for r in cells])
    e_arr, n_arr = wgs84_to_osgb36(lats, lngs)
    bboxes_df = pd.DataFrame({
        "e_min": e_arr - pad_m,
        "e_max": e_arr + pad_m,
        "n_min": n_arr - pad_m,
        "n_max": n_arr + pad_m,
    })

    tmp_zip = pathlib.Path("/tmp/osopenuprn_csv.zip")
    tmp_csv = pathlib.Path("/tmp/osopenuprn_extracted.csv")
    t0 = time.monotonic()
    print(f"Downloading OS Open UPRN CSV zip ({len(bboxes_df)} spatial tiles, ±{pad_m:.0f}m)...", flush=True)
    with requests.get(OS_UPRN_CSV_REDIRECT, stream=True, timeout=180) as r:
        r.raise_for_status()
        with tmp_zip.open("wb") as fh:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
    print(f"Downloaded {tmp_zip.stat().st_size / 1e6:.1f} MB in {time.monotonic() - t0:.1f}s", flush=True)

    try:
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv") and "uprn" in n.lower()]
            if not csv_names:
                csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            target_member = max(csv_names, key=lambda n: zf.getinfo(n).file_size)
            with zf.open(target_member) as src, tmp_csv.open("wb") as dst:
                while buf := src.read(4 * 1024 * 1024):
                    dst.write(buf)

        con = duckdb.connect(":memory:")
        try:
            con.register("bboxes", bboxes_df)
            con.execute(
                f"""
                COPY (
                    SELECT DISTINCT
                           cast(u.UPRN AS VARCHAR) AS uprn,
                           cast(u.X_COORDINATE AS DOUBLE) AS easting,
                           cast(u.Y_COORDINATE AS DOUBLE) AS northing,
                           cast(u.LATITUDE AS DOUBLE) AS lat,
                           cast(u.LONGITUDE AS DOUBLE) AS lng
                    FROM read_csv('{tmp_csv}', header=true, auto_detect=true) u
                    WHERE EXISTS (
                        SELECT 1 FROM bboxes b
                        WHERE u.X_COORDINATE BETWEEN b.e_min AND b.e_max
                          AND u.Y_COORDINATE BETWEEN b.n_min AND b.n_max
                    )
                ) TO '{out_parquet}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            n_rows = con.execute(f"SELECT count(*) FROM read_parquet('{out_parquet}')").fetchone()[0]
        finally:
            con.close()
    finally:
        tmp_zip.unlink(missing_ok=True)
        tmp_csv.unlink(missing_ok=True)

    size_mb = round(out_parquet.stat().st_size / 1e6, 2)
    print(f"Wrote {out_parquet} ({n_rows:,} UPRNs, {size_mb} MB)", flush=True)

    db = connect(main_db_path)
    try:
        db.execute("DELETE FROM uprn_points")
        db.execute(
            f"INSERT INTO uprn_points (uprn, easting, northing, lat, lng) SELECT uprn, easting, northing, lat, lng FROM read_parquet('{out_parquet}')"
        )
    finally:
        db.close()

    return {"rows": int(n_rows), "size_mb": size_mb, "path": str(out_parquet)}


_CERT_BAND_RE = re.compile(r'class="epc-rating-result[^"]*"[^>]*>\s*([A-G])\s*<', re.I)
_CERT_AREA_RE = re.compile(r"Total floor area.*?<dd[^>]*>\s*([\d.]+)\s*square\s*metres", re.S | re.I)
_CERT_PTYPE_RE = re.compile(r"Property type.*?<dd[^>]*>\s*([^<\n]+)", re.S | re.I)
_CERT_ADDR_RE = re.compile(r'<p class="govuk-body epc-address"[^>]*>(.*?)</p>', re.S | re.I)


def build_epc_parquet(
    *,
    docs_json_path: pathlib.Path = DOCS_JSON,
    fe_json_path: pathlib.Path = FE_JSON,
    out_parquet: pathlib.Path = PARQUET_DIR / "epc_subset.parquet",
    main_db_path: pathlib.Path = MAIN_DB,
    fetch_live_details: bool = True,
) -> dict[str, Any]:
    """Assemble EPC records from docs/frontend payloads plus live certificate floor-area metadata."""
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    by_lmk: dict[str, dict[str, Any]] = {}

    for src_path in (docs_json_path, fe_json_path):
        if not src_path.exists():
            continue
        payload = json.loads(src_path.read_text())
        for p in payload.get("properties", []):
            lmk = str(p.get("epc_lmk_key") or "").strip()
            if not lmk or p.get("sv_refutation_fixed"):
                continue
            addr = str(p.get("epc_address") or p.get("determined_address") or "").strip()
            pc = extract_full_postcode(p.get("epc_postcode"), p.get("full_postcode"), p.get("determined_postcode")) or ""
            p_out = pc.split()[0] if pc else str(p.get("postcode_outward") or "").upper()
            p_in = pc.split()[1] if " " in pc else ""
            norm = normalise_address(f"{addr}, {pc}".strip(", "))
            existing = by_lmk.get(lmk, {})
            by_lmk[lmk] = {
                "lmk_key": lmk,
                "uprn": existing.get("uprn") or p.get("uprn"),
                "address_raw": addr or existing.get("address_raw") or lmk,
                "street_key": norm.street_key or str(p.get("street_key") or "").lower(),
                "primary_number": norm.primary_number,
                "postcode_outward": p_out,
                "postcode_inward": p_in,
                "current_band": str(p.get("epc_current_band") or existing.get("current_band") or "").upper()[:1] or None,
                "habitable_rooms": existing.get("habitable_rooms"),
                "total_floor_area": existing.get("total_floor_area"),
                "property_type": existing.get("property_type"),
                "lodgement_date": existing.get("lodgement_date"),
            }

    if fetch_live_details and fe_json_path.exists():
        fe_lmks = {
            str(p.get("epc_lmk_key") or "").strip()
            for p in json.loads(fe_json_path.read_text()).get("properties", [])
            if p.get("epc_lmk_key") and not p.get("sv_refutation_fixed")
        }
        sess = requests.Session()
        sess.headers.update({"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"})
        fetched = 0
        try:
            for lmk in sorted(fe_lmks):
                row = by_lmk.get(lmk)
                if not row or row.get("total_floor_area") is not None:
                    continue
                try:
                    resp = sess.get(f"https://find-energy-certificate.service.gov.uk/energy-certificate/{lmk}", timeout=12)
                    if resp.status_code == 200:
                        m_area = _CERT_AREA_RE.search(resp.text)
                        m_ptype = _CERT_PTYPE_RE.search(resp.text)
                        if m_area:
                            row["total_floor_area"] = float(m_area.group(1))
                        if m_ptype:
                            row["property_type"] = " ".join(m_ptype.group(1).split())
                        fetched += 1
                    time.sleep(0.08)
                except Exception:
                    continue
        finally:
            sess.close()
        print(f"Fetched live EPC floor area/property type for {fetched}/{len(fe_lmks)} flagged certificates", flush=True)

    df = pd.DataFrame(list(by_lmk.values()))
    if df.empty:
        df = pd.DataFrame(columns=[
            "lmk_key", "uprn", "address_raw", "street_key", "primary_number",
            "postcode_outward", "postcode_inward", "current_band", "habitable_rooms",
            "total_floor_area", "property_type", "lodgement_date",
        ])

    con = duckdb.connect(":memory:")
    try:
        con.register("epc_df", df)
        con.execute(f"COPY epc_df TO '{out_parquet}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    finally:
        con.close()

    size_kb = round(out_parquet.stat().st_size / 1024.0, 1)
    db = connect(main_db_path)
    try:
        db.execute("DELETE FROM epc_records")
        if not df.empty:
            db.register("epc_sub", df)
            db.execute(
                """
                INSERT INTO epc_records (
                    lmk_key, uprn, address_raw, street_key, primary_number,
                    postcode_outward, postcode_inward, current_band,
                    habitable_rooms, total_floor_area, property_type, lodgement_date
                )
                SELECT lmk_key, uprn, address_raw, street_key, primary_number,
                       postcode_outward, postcode_inward, current_band,
                       habitable_rooms, total_floor_area, property_type,
                       TRY_CAST(lodgement_date AS DATE)
                FROM epc_sub
                """
            )
    finally:
        db.close()

    print(f"Wrote {out_parquet} ({len(df)} EPC rows, {size_kb} KB)", flush=True)
    return {"rows": int(len(df)), "size_kb": size_kb, "path": str(out_parquet)}


def build_ftt_parquet(
    *,
    out_parquet: pathlib.Path = PARQUET_DIR / "ftt_rro_decisions.parquet",
    max_records: int = 1200,
) -> dict[str, Any]:
    """Fetch GOV.UK FTT Rent Repayment Order decisions and persist to Parquet."""
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    df = fetch_ftt_rro_decisions(max_records=max_records)
    con = duckdb.connect(":memory:")
    try:
        con.register("ftt_df", df)
        con.execute(f"COPY ftt_df TO '{out_parquet}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    finally:
        con.close()
    print(f"Wrote {out_parquet} ({len(df)} FTT RRO decisions)", flush=True)
    return {"rows": int(len(df)), "path": str(out_parquet)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build compact UPRN, EPC, and FTT Parquet subsets.")
    parser.add_argument("--skip-uprn", action="store_true")
    parser.add_argument("--skip-epc", action="store_true")
    parser.add_argument("--skip-ftt", action="store_true")
    args = parser.parse_args()

    summary: dict[str, Any] = {}
    if not args.skip_uprn:
        summary["uprn"] = build_uprn_parquet()
    if not args.skip_epc:
        summary["epc"] = build_epc_parquet()
    if not args.skip_ftt:
        summary["ftt"] = build_ftt_parquet()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
