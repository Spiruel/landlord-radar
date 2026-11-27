#!/usr/bin/env python3
"""Acquire HMO registers published directly by councils (not via WDTK),
write canonical CSV snapshots to data/, and record them in
data/registers_manifest.yaml.

Run:
    uv run python scripts/acquire_council_registers.py nottingham
    uv run python scripts/acquire_council_registers.py liverpool   # several hours (HMO + selective)
    uv run python scripts/acquire_council_registers.py camden leicester sheffield bathnes

See ``landlord_radar.council_registers`` for why each source looks the way it
does. This only acquires and writes snapshots; load them into the store with
``scripts/sync_wdtk_registers.py`` (which ingests any manifest entry whose
snapshot is newer than the store's).
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import pathlib

import pandas as pd
from curl_cffi import requests as cffi_requests

from landlord_radar.council_registers import (
    CAMDEN_CSV_URL,
    CAMDEN_META_URL,
    LEICESTER_CSV_URL,
    LEICESTER_META_URL,
    SHEFFIELD_HMO_PAGE,
    camden_snapshot_date,
    bristol_placeholder_rows,
    fetch_bristol_licences,
    normalise_bristol_register,
    fetch_bathnes_register,
    find_sheffield_register_link,
    leicester_snapshot_date,
    normalise_bathnes_register,
    normalise_camden_register,
    normalise_leicester_register,
    normalise_sheffield_register,
    sheffield_snapshot_date,
    NOTTINGHAM_LICENSING_PAGE,
    NOTTINGHAM_ARCGIS_LAYER,
    NOTTINGHAM_SELECTIVE_LAYER,
    fetch_arcgis_layer,
    fetch_lar_register,
    normalise_nottingham_selective,
    find_nottingham_register_link,
    normalise_lar_register,
    normalise_nottingham_register,
    nottingham_snapshot_date,
)

from landlord_radar.manifest import update_manifest_file

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def acquire_nottingham(session) -> dict[str, str]:
    """HMO licences (with occupancy caps) from the monthly .xls, plus selective
    licences from the council's map service, written as one register.
    """
    page = session.get(NOTTINGHAM_LICENSING_PAGE, timeout=60)
    page.raise_for_status()
    url = find_nottingham_register_link(page.text)
    if not url:
        raise RuntimeError("No 'HMO Public Register' link on Nottingham licensing page")
    resp = session.get(url, timeout=120)
    resp.raise_for_status()
    (DATA_DIR / "nottingham_hmo_register.xls").write_bytes(resp.content)

    raw = pd.read_excel(io.BytesIO(resp.content), header=None, dtype=str)
    snap = nottingham_snapshot_date(raw)
    if snap is None:
        raise RuntimeError("Could not read extract date from Nottingham register preamble")
    hmo = normalise_nottingham_register(raw)

    layer_url = NOTTINGHAM_ARCGIS_LAYER.format(layer=NOTTINGHAM_SELECTIVE_LAYER)
    selective = normalise_nottingham_selective(fetch_arcgis_layer(session, layer_url))

    out = pd.concat([hmo, selective], ignore_index=True)
    out_path = DATA_DIR / "nottingham_licence_register.csv"
    out.to_csv(out_path, index=False)
    # The map service has no export date of its own, so the combined
    # register takes the .xls date: the older of the two, which keeps the
    # absence gate (invariant 5) conservative for the selective rows too.
    print(f"Nottingham: {len(hmo)} HMO rows ({url}) + {len(selective)} selective rows "
          f"({layer_url}), snapshot {snap}")
    return {"path": out_path.name, "snapshot_date": snap.isoformat(), "wdtk_source": url}


def acquire_liverpool(session, *, snap: dt.date | None = None) -> dict[str, str]:
    """HMO and selective licences from the LAR portal. The portal is a live
    view of the register, so the snapshot date is the day the crawl started
    (pass ``snap`` to resume an earlier crawl from its cache).
    """
    snap = snap or dt.date.today()
    frames = []
    for licence_type in ("hmo", "selective"):
        def progress(district, frame, _t=licence_type):
            msg = "timed out, splitting" if frame is None else f"{len(frame)} rows"
            print(f"  {_t:>9} {district.strip():>6}: {msg}", flush=True)

        cache_dir = DATA_DIR / "liverpool_lar_cache" / snap.isoformat() / licence_type
        frames += fetch_lar_register(
            session, licence_type=licence_type, cache_dir=cache_dir, on_district=progress
        )
    out = normalise_lar_register(frames)
    out_path = DATA_DIR / "liverpool_licence_register.csv"
    out.to_csv(out_path, index=False)
    print(f"Liverpool: {len(out)} licences in force "
          f"({out['Licence type'].value_counts().to_dict()}), snapshot {snap}")
    return {
        "path": out_path.name,
        "snapshot_date": snap.isoformat(),
        "wdtk_source": "https://lar.liverpool.gov.uk/registers/index.html?fa=licence_register",
    }


def _write(out: pd.DataFrame, name: str) -> pathlib.Path:
    if out.empty:
        raise RuntimeError(f"{name}: no licence rows parsed - refusing to overwrite the snapshot")
    path = DATA_DIR / name
    out.to_csv(path, index=False)
    return path


def acquire_camden(session) -> dict[str, str]:
    """Weekly Socrata export; snapshot is the dataset's own last-update date."""
    meta = session.get(CAMDEN_META_URL, timeout=60)
    meta.raise_for_status()
    snap = camden_snapshot_date(meta.json())
    if snap is None:
        raise RuntimeError("Camden metadata has no rowsUpdatedAt")
    resp = session.get(CAMDEN_CSV_URL, timeout=180)
    resp.raise_for_status()
    out = normalise_camden_register(pd.read_csv(io.BytesIO(resp.content), dtype=str))
    path = _write(out, "camden_licence_register.csv")
    print(f"Camden: {len(out)} licences ({out['Licence type'].value_counts().to_dict()}), snapshot {snap}")
    return {"path": path.name, "snapshot_date": snap.isoformat(), "wdtk_source": CAMDEN_CSV_URL}


def acquire_leicester(session) -> dict[str, str]:
    meta = session.get(LEICESTER_META_URL, timeout=60)
    meta.raise_for_status()
    snap = leicester_snapshot_date(meta.json())
    if snap is None:
        raise RuntimeError("Leicester metadata has no modified date")
    resp = session.get(LEICESTER_CSV_URL, timeout=180)
    resp.raise_for_status()
    out = normalise_leicester_register(pd.read_csv(io.BytesIO(resp.content), sep=";", dtype=str))
    path = _write(out, "leicester_licence_register.csv")
    print(f"Leicester: {len(out)} licences, snapshot {snap}")
    return {"path": path.name, "snapshot_date": snap.isoformat(), "wdtk_source": LEICESTER_CSV_URL}


def acquire_sheffield(session) -> dict[str, str]:
    """Replaces the FOI copy: the council now links a dated .xlsx itself."""
    page = session.get(SHEFFIELD_HMO_PAGE, timeout=60)
    page.raise_for_status()
    url = find_sheffield_register_link(page.text)
    if not url:
        raise RuntimeError("No HMO licences .xlsx link on Sheffield's HMO page")
    snap = sheffield_snapshot_date(url)
    if snap is None:
        raise RuntimeError(f"Could not read the extract date from {url}")
    resp = session.get(url, timeout=180)
    resp.raise_for_status()
    out = normalise_sheffield_register(pd.read_excel(io.BytesIO(resp.content), header=None, dtype=str))
    path = _write(out, "sheffield_licence_register.csv")
    print(f"Sheffield: {len(out)} licences ({url}), snapshot {snap}")
    return {"path": path.name, "snapshot_date": snap.isoformat(), "wdtk_source": url}


def acquire_bathnes(session) -> dict[str, str]:
    """Live API, so the snapshot is the day it was fetched."""
    snap = dt.date.today()
    out = normalise_bathnes_register(fetch_bathnes_register(session))
    path = _write(out, "bathnes_licence_register.csv")
    print(f"Bath and North East Somerset: {len(out)} licences, snapshot {snap}")
    return {
        "path": path.name,
        "snapshot_date": snap.isoformat(),
        "wdtk_source": "https://api.bathnes.gov.uk/WebAPI/api/GeoDataAPI/v2/hmodata/search/",
    }


def _epc_address_by_uprn(store: pathlib.Path) -> dict[str, tuple[str, str]]:
    """UPRN -> (address, postcode) from the most recent EPC certificate per
    UPRN in the store. Imported lazily: duckdb isn't in the Pi's light env,
    and Bristol (which needs this) runs on the main machine only.
    """
    import duckdb

    con = duckdb.connect(str(store), read_only=True)
    try:
        rows = con.execute(
            """
            SELECT uprn, address_raw, postcode_outward, postcode_inward
            FROM (
                SELECT *, row_number() OVER (
                    PARTITION BY uprn ORDER BY lodgement_date DESC NULLS LAST, lmk_key DESC
                ) AS rn
                FROM epc_records
                WHERE uprn IS NOT NULL AND trim(uprn) != '' AND address_raw IS NOT NULL
            ) WHERE rn = 1
            """
        ).fetchall()
    finally:
        con.close()
    out: dict[str, tuple[str, str]] = {}
    for uprn, addr, pco, pci in rows:
        pc = f"{pco} {pci}".strip() if pco and pci else ""
        out[str(uprn).lstrip("0") or "0"] = (", ".join(x for x in (addr, "Bristol", pc) if x), pc)
    return out


def _national_epc_address_by_uprn(uprns: set[str]) -> dict[str, tuple[str, str]]:
    """UPRN -> (address, postcode) from the full national EPC files in
    data/epc/ (latest certificate per UPRN), for UPRNs the store's EPC subset
    misses. Empty if the national files aren't present."""
    files = sorted((DATA_DIR / "epc").glob("certificates-*.csv"))
    if not files or not uprns:
        return {}
    import duckdb

    con = duckdb.connect()
    try:
        con.execute("CREATE TEMP TABLE want(u VARCHAR)")
        con.executemany("INSERT INTO want VALUES (?)", [(u,) for u in sorted(uprns)])
        rows = con.execute(
            """
            SELECT u, address, postcode FROM (
                SELECT ltrim(uprn, '0') AS u, address, postcode,
                       row_number() OVER (PARTITION BY ltrim(uprn, '0') ORDER BY lodgement_date DESC) AS rn
                FROM read_csv(?, header=true, all_varchar=true, ignore_errors=true)
                WHERE ltrim(uprn, '0') IN (SELECT u FROM want) AND address IS NOT NULL
            ) WHERE rn = 1
            """,
            [[str(f) for f in files]],
        ).fetchall()
    finally:
        con.close()
    return {u: (", ".join(x for x in (addr, "Bristol", pc) if x), pc or "") for u, addr, pc in rows}


def _streets_near_points(
    store: pathlib.Path, points: list[tuple[str, float, float]], radii_m: tuple[float, ...]
) -> dict[str, list[tuple[str, str]]]:
    """UPRN -> [(street_key, full postcode)] of known Bristol addresses near
    each (uprn, easting, northing) point. Tries each radius in turn and only
    widens for points that found nothing closer.

    Uses the national EPC files plus OS Open UPRN coordinates when present
    (complete for Bristol); otherwise the store's EPC records and
    uprn_points (only the scraped districts). Street keys come from the same
    normaliser the pipeline uses.
    """
    if not points:
        return {}
    import duckdb

    from landlord_radar.normalise import normalise_address

    epc_files = sorted((DATA_DIR / "epc").glob("certificates-*.csv"))
    uprn_csv = next(iter(sorted(DATA_DIR.glob("osopenuprn_*/osopenuprn_*.csv"))), None)
    con = duckdb.connect()
    try:
        if epc_files and uprn_csv:
            con.execute(
                """
                CREATE TEMP TABLE addr AS
                WITH e AS (
                    SELECT DISTINCT ltrim(uprn, '0') AS u, address, postcode
                    FROM read_csv(?, header=true, all_varchar=true, ignore_errors=true)
                    WHERE postcode LIKE 'BS%' AND uprn IS NOT NULL AND trim(uprn) != '' AND address IS NOT NULL
                ), xy AS (
                    SELECT cast(UPRN AS VARCHAR) AS u, X_COORDINATE AS x, Y_COORDINATE AS y
                    FROM read_csv(?, header=true)
                    WHERE X_COORDINATE BETWEEN 340000 AND 375000 AND Y_COORDINATE BETWEEN 160000 AND 190000
                )
                SELECT e.address, e.postcode, xy.x, xy.y FROM e JOIN xy USING (u)
                """,
                [[str(f) for f in epc_files], str(uprn_csv)],
            )
        else:
            con.execute(f"ATTACH '{store}' AS st (READ_ONLY)")
            con.execute(
                """
                CREATE TEMP TABLE addr AS
                SELECT DISTINCT e.address_raw AS address, e.postcode_outward || ' ' || e.postcode_inward AS postcode,
                       u.easting AS x, u.northing AS y
                FROM st.epc_records e JOIN st.uprn_points u ON ltrim(u.uprn, '0') = ltrim(e.uprn, '0')
                WHERE e.postcode_outward LIKE 'BS%' AND e.postcode_inward IS NOT NULL AND u.easting IS NOT NULL
                """
            )
        found: dict[str, set[tuple[str, str]]] = {}
        remaining = list(points)
        for radius in radii_m:
            if not remaining:
                break
            con.execute("CREATE OR REPLACE TEMP TABLE pts(uprn VARCHAR, x DOUBLE, y DOUBLE)")
            con.executemany("INSERT INTO pts VALUES (?, ?, ?)", remaining)
            rows = con.execute(
                """
                SELECT DISTINCT p.uprn, a.address, a.postcode
                FROM pts p JOIN addr a
                  ON a.x BETWEEN p.x - ? AND p.x + ? AND a.y BETWEEN p.y - ? AND p.y + ?
                 AND (a.x - p.x) * (a.x - p.x) + (a.y - p.y) * (a.y - p.y) <= ? * ?
                """,
                [radius] * 6,
            ).fetchall()
            for uprn, address, postcode in rows:
                sk = normalise_address(f"{address}, Bristol, {postcode}").street_key
                pc = " ".join(str(postcode).split()).upper()
                if sk:
                    found.setdefault(uprn, set()).add((sk, pc))
            remaining = [pt for pt in remaining if pt[0] not in found]
    finally:
        con.close()
    return {u: sorted(v) for u, v in found.items()}


def acquire_bristol(
    session, *, store: pathlib.Path, min_coverage: float,
    placeholder_radii_m: tuple[float, ...] = (40.0, 150.0, 300.0, 1000.0),
) -> dict[str, str] | None:
    """Bristol's live licence layers give UPRNs, not addresses. Addresses come
    from EPC certificates by UPRN (the store first, then the national EPC
    files). A licence still without an address is entered as a placeholder on
    every street near its map point (widening through ``placeholder_radii_m``
    only when nothing closer is found) (see
    council_registers.bristol_placeholder_rows), so its street can never be
    called licence-free. Only licences that can't even be placed count
    against coverage; below ``min_coverage`` the register is NOT added to the
    manifest, because a missing licence would make a licensed home look
    unlicensed.
    """
    snap = dt.date.today()
    rows = fetch_bristol_licences(session)
    for r in rows:  # EPC UPRNs are stored without leading zeros
        if r.get("UPRN") is not None:
            r["UPRN"] = str(r["UPRN"]).lstrip("0") or "0"
    lookup = _epc_address_by_uprn(store)
    out, unresolved = normalise_bristol_register(rows, lookup)
    national = _national_epc_address_by_uprn({str(r["UPRN"]) for r in unresolved if r.get("UPRN")})
    if national:
        out2, unresolved = normalise_bristol_register(unresolved, national)
        out = pd.concat([out, out2], ignore_index=True)
    points = [(str(r["UPRN"]), float(r["X"]), float(r["Y"])) for r in unresolved
              if r.get("UPRN") and r.get("X") is not None and r.get("Y") is not None]
    near = _streets_near_points(store, points, placeholder_radii_m)
    placed, unplaced = bristol_placeholder_rows(unresolved, near)
    n_placed = len(unresolved) - len(unplaced)
    coverage = (len(out) + n_placed) / len(rows) if rows else 0.0
    pd.DataFrame(unresolved).to_csv(DATA_DIR / "bristol_unresolved_uprns.csv", index=False)
    print(f"Bristol: {len(rows)} licences; {len(out)} with an EPC address; {n_placed} without an address "
          f"placed as {len(placed)} nearby-street placeholder(s); "
          f"{len(unplaced)} unplaced. Coverage {coverage:.1%}.")
    if out.empty:
        print("Bristol NOT added: no licence resolved to an address (is the full EPC register loaded?).")
        return None
    path = _write(pd.concat([out, placed], ignore_index=True), "bristol_licence_register.csv")
    if coverage < min_coverage:
        print(f"Bristol NOT added to the manifest: coverage {coverage:.1%} < required {min_coverage:.0%}. "
              "Review data/bristol_unresolved_uprns.csv.")
        return None
    return {"path": path.name, "snapshot_date": snap.isoformat(), "wdtk_source": BRISTOL_SOURCE}


BRISTOL_SOURCE = "https://maps2.bristol.gov.uk/server2/rest/services/ext/ll_housing_and_property/MapServer"

ONS_SERVICES = "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services"

# Liverpool's 2022 selective designation names 16 wards as drawn before the
# May 2023 boundary review; the December 2020 ONS ward set is that geography.
LIVERPOOL_SELECTIVE_2022_WARDS = {
    "E05000887": "Anfield", "E05000889": "Central", "E05000893": "County",
    "E05000896": "Everton", "E05000897": "Fazakerley", "E05000898": "Greenbank",
    "E05000899": "Kensington and Fairfield", "E05000900": "Kirkdale",
    "E05000904": "Old Swan", "E05000905": "Picton", "E05000906": "Princes Park",
    "E05000907": "Riverside", "E05000908": "St Michael's",
    "E05000910": "Tuebrook and Stoneycroft", "E05000911": "Warbreck",
    "E05000912": "Wavertree",
}


def _arcgis_geojson(session, layer_url: str, where: str) -> dict:
    resp = session.get(
        f"{layer_url}/query",
        params={"where": where, "outFields": "*", "returnGeometry": "true", "outSR": 4326, "f": "geojson"},
        timeout=120,
    )
    resp.raise_for_status()
    gj = resp.json()
    if not gj.get("features") or any(f.get("geometry") is None for f in gj["features"]):
        raise RuntimeError(f"No geometry returned from {layer_url} for {where!r}")
    return gj


def acquire_boundaries(session) -> None:
    """Designation boundaries referenced by data/schemes.yaml ``boundary``."""
    out_dir = DATA_DIR / "boundaries"
    out_dir.mkdir(exist_ok=True)
    jobs = {
        # Nottingham's additional HMO designation covers the whole administrative area.
        "nottingham_city_lad.geojson": (
            f"{ONS_SERVICES}/Local_Authority_Districts_DEC_2025_Boundaries_UK_BGC/FeatureServer/0",
            "LAD25CD='E06000018'",
        ),
        # Annex A map of the 2023 selective designation, as the council publishes it.
        "nottingham_selective_2023.geojson": (
            NOTTINGHAM_ARCGIS_LAYER.format(layer=29), "1=1",
        ),
        "liverpool_selective_2022.geojson": (
            f"{ONS_SERVICES}/Wards_Dec_2020_UK_BGC_2022/FeatureServer/0",
            "WD20CD IN (" + ",".join(f"'{c}'" for c in LIVERPOOL_SELECTIVE_2022_WARDS) + ")",
        ),
    }
    for name, (url, where) in jobs.items():
        gj = _arcgis_geojson(session, url, where)
        (out_dir / name).write_text(json.dumps(gj))
        print(f"{name}: {len(gj['features'])} feature(s) from {url}")
    n_lpool = len(json.loads((out_dir / "liverpool_selective_2022.geojson").read_text())["features"])
    if n_lpool != len(LIVERPOOL_SELECTIVE_2022_WARDS):
        raise RuntimeError(f"Expected {len(LIVERPOOL_SELECTIVE_2022_WARDS)} Liverpool wards, got {n_lpool}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "councils", nargs="+",
        choices=["nottingham", "liverpool", "camden", "leicester", "sheffield", "bathnes", "bristol", "boundaries"],
    )
    ap.add_argument("--store", type=pathlib.Path, default=DATA_DIR / "landlord_radar.duckdb",
                    help="DuckDB store whose EPC records resolve Bristol UPRNs to addresses.")
    ap.add_argument("--bristol-min-coverage", type=float, default=1.0,
                    help="Share of Bristol licences that must resolve to an address before it is added to the manifest.")
    ap.add_argument("--liverpool-snapshot", type=dt.date.fromisoformat, default=None,
                    help="Resume a Liverpool crawl started on this date (reuses its cache).")
    args = ap.parse_args()

    session = cffi_requests.Session(impersonate="safari17_0")
    updates: dict[str, dict[str, str]] = {}
    for c in args.councils:
        if c == "nottingham":
            updates["Nottingham"] = acquire_nottingham(session)
        elif c == "boundaries":
            acquire_boundaries(session)
        elif c == "liverpool":
            updates["Liverpool"] = acquire_liverpool(session, snap=args.liverpool_snapshot)
        elif c == "camden":
            updates["Camden"] = acquire_camden(session)
        elif c == "leicester":
            updates["Leicester"] = acquire_leicester(session)
        elif c == "sheffield":
            updates["Sheffield"] = acquire_sheffield(session)
        elif c == "bathnes":
            updates["Bath and North East Somerset"] = acquire_bathnes(session)
        elif c == "bristol":
            entry = acquire_bristol(session, store=args.store, min_coverage=args.bristol_min_coverage)
            if entry:
                updates["Bristol, City of"] = entry
    if updates:
        update_manifest_file(DATA_DIR / "registers_manifest.yaml", updates)


if __name__ == "__main__":
    main()
