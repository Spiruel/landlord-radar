"""Acquire HMO registers that councils publish themselves rather than release
through WhatDoTheyKnow.

Two councils refused the November 2026 FOI requests on the grounds that the
register is already reasonably accessible (FOIA s.21), pointing instead at
their own publications:

* **Nottingham** publishes a monthly ``.xls`` extract of the s.232 register on
  its mandatory/additional licensing pages. It has a two-row preamble before
  the header and splits the address over ``address1``..``address5``, where
  ``address1`` is a sub-unit prefix ("Flat A") that is blank in most rows. It
  carries occupancy caps but no licence holder or licence reference.
* **Liverpool** exposes its register through the LAR licensing portal
  (``lar.liverpool.gov.uk``), searchable by postcode and licence type. Each
  search returns an HTML table with licence number, status, licensee, agent,
  address and dates, but no occupancy caps.

Same split as ``exemptions.py`` and ``councils.py`` (invariant 7): the
``fetch_*`` functions are the only network-touching code, and the
``parse_*``/``normalise_*`` functions take already-fetched bytes or frames so
the tests run on inline fixtures. Both normalisers emit the same canonical
headers, chosen to hit ``ingest.HEADER_HINTS`` directly, so the snapshot
written to ``data/`` loads through the ordinary ``ingest.load_register`` path.
"""

from __future__ import annotations

import datetime as dt
import re
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup

CANONICAL_COLUMNS = [
    "Licence number",
    "Licence type",
    "Licence status",
    "Property address",
    "Postcode",
    "Licence holder",
    "Managing agent",
    "Date issued",
    "Expiry date",
    "Maximum number of persons",
    "Maximum number of households",
]

_POSTCODE_RE = re.compile(r"\b([A-Z]{1,2}\d[A-Z\d]?)\s*(\d[A-Z]{2})\b", re.IGNORECASE)


def _iso(value: Any, *, dayfirst: bool) -> str:
    ts = pd.to_datetime(value, errors="coerce", dayfirst=dayfirst)
    return "" if pd.isna(ts) else ts.date().isoformat()


def _clean(value: Any) -> str:
    s = "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)
    return re.sub(r"\s+", " ", s).strip()


# --------------------------------------------------------------------------
# Nottingham
# --------------------------------------------------------------------------

NOTTINGHAM_LICENSING_PAGE = (
    "https://www.nottinghamcity.gov.uk/information-for-residents/housing/"
    "private-rented-accommodation/information-for-landlords/licensing-for-landlords/"
    "mandatory-licensing-for-hmos"
)


def find_nottingham_register_link(html: str) -> str | None:
    """Return the absolute URL of the "HMO Public Register" download on the
    council's licensing page. The filename carries the extract date
    (``hmo-public-register-02-11-26.xls``) and changes monthly, so it is
    discovered rather than hardcoded.
    """
    soup = BeautifulSoup(html, "html.parser")
    for a in soup.select("a[href]"):
        if "public register" in a.get_text(" ", strip=True).lower():
            href = str(a["href"])
            if href.startswith("/"):
                href = "https://www.nottinghamcity.gov.uk" + href
            return href
    return None


def nottingham_snapshot_date(raw: pd.DataFrame) -> dt.date | None:
    """Read the extract date from the preamble ("HMO Register Of Licences",
    "2 November 2026") rather than trusting the filename or download time.
    """
    for _, row in raw.head(5).iterrows():
        cells = [_clean(c) for c in row.tolist()]
        if any("register" in c.lower() for c in cells):
            for c in cells:
                ts = pd.to_datetime(c, errors="coerce", dayfirst=True)
                if not pd.isna(ts) and re.search(r"\d{4}", c):
                    return ts.date()
    return None


def normalise_nottingham_register(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn the headerless frame of Nottingham's ``.xls`` (``header=None``)
    into canonical columns.

    The header row is located by content rather than position. Address parts
    are joined with commas so ``normalise_address`` sees the same shape as a
    single-column register, and the sub-unit prefix in ``address1`` is kept
    rather than dropped, because "Flat 3, 190 Mansfield Road" and "190
    Mansfield Road" are different licensable units.
    """
    header_idx = None
    for i, row in raw.head(15).iterrows():
        cells = {_clean(c).lower() for c in row.tolist()}
        if "address2" in cells and any("occupants" in c for c in cells):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("Nottingham register: header row with address2/maximum-occupants not found")

    df = raw.iloc[header_idx + 1 :].copy()
    df.columns = [_clean(c).lower() for c in raw.iloc[header_idx].tolist()]
    df = df.fillna("")

    addr_cols = sorted(c for c in df.columns if re.fullmatch(r"address\d+", c))
    out_rows: list[dict[str, str]] = []
    for _, r in df.iterrows():
        parts = [_clean(r[c]) for c in addr_cols]
        parts = [p for p in parts if p]
        if not parts:
            continue
        postcode = ""
        m = _POSTCODE_RE.search(" ".join(parts))
        if m:
            postcode = f"{m.group(1)} {m.group(2)}".upper()
        kind = _clean(r.get("additional/mandatory", ""))
        scheme = "Mandatory" if "mandatory" in kind.lower() else (
            "Additional" if "additional" in kind.lower() else ""
        )
        out_rows.append({
            "Licence number": "",
            "Licence type": scheme,
            # Kept verbatim ("Lic app rec", "Renewal app rec"): it is the
            # council's own workflow label and is not used for matching.
            "Licence status": kind,
            "Property address": ", ".join(parts),
            "Postcode": postcode,
            "Licence holder": "",
            "Managing agent": "",
            "Date issued": _iso(r.get("date-of-issue"), dayfirst=False),
            "Expiry date": _iso(r.get("renewal-date"), dayfirst=False),
            "Maximum number of persons": _clean(r.get("maximum-occupants")),
            "Maximum number of households": _clean(r.get("maximum-households")),
        })
    return pd.DataFrame(out_rows, columns=CANONICAL_COLUMNS)


NOTTINGHAM_ARCGIS_LAYER = (
    "https://maps164.nottinghamcity.gov.uk/server/rest/services/Core_services/"
    "Housing_and_Property/MapServer/{layer}"
)
# Layer ids on the council's "Housing and Property" map service. The HMO
# layers duplicate the .xls (minus occupancy caps), so only selective is
# taken from here.
NOTTINGHAM_SELECTIVE_LAYER = 16


def fetch_arcgis_layer(session: Any, layer_url: str, *, page_size: int = 2000) -> list[dict[str, Any]]:
    """Page through an ArcGIS MapServer layer's attributes (no geometry)."""
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        resp = session.get(
            f"{layer_url}/query",
            params={
                "where": "1=1",
                "outFields": "*",
                "returnGeometry": "false",
                "orderByFields": "OBJECTID",
                "resultOffset": offset,
                "resultRecordCount": page_size,
                "f": "json",
            },
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        if "error" in data:
            raise RuntimeError(f"ArcGIS error from {layer_url}: {data['error']}")
        feats = data.get("features", [])
        rows.extend(f["attributes"] for f in feats)
        if not feats or not data.get("exceededTransferLimit"):
            return rows
        offset += len(feats)


def _epoch_ms_iso(value: Any) -> str:
    if value in (None, ""):
        return ""
    return dt.datetime.fromtimestamp(int(value) / 1000, tz=dt.timezone.utc).date().isoformat()


def normalise_nottingham_selective(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Canonical rows from the selective licences layer. Addresses there are
    single comma-separated strings with the postcode inline."""
    out_rows: list[dict[str, str]] = []
    for r in rows:
        address = _clean(r.get("ADDRESS"))
        if not address:
            continue
        m = _POSTCODE_RE.search(address)
        out_rows.append({
            "Licence number": _clean(r.get("REF")),
            "Licence type": "Selective",
            "Licence status": "",
            "Property address": address,
            "Postcode": f"{m.group(1)} {m.group(2)}".upper() if m else "",
            "Licence holder": "",
            "Managing agent": "",
            "Date issued": _epoch_ms_iso(r.get("DATE_ISSUED")),
            "Expiry date": _epoch_ms_iso(r.get("EXPIRY_DATE")),
            "Maximum number of persons": "",
            "Maximum number of households": "",
        })
    df = pd.DataFrame(out_rows, columns=CANONICAL_COLUMNS)
    return df.drop_duplicates(subset=["Licence number", "Property address"])


# --------------------------------------------------------------------------
# Liverpool (LAR licensing portal)
# --------------------------------------------------------------------------

LAR_BASE_URL = "https://lar.liverpool.gov.uk/registers/index.html"
# Licence type label and id, as embedded in the portal's JS
# ('HMO Licence_LTID_67', 'Selective Licensing_LTID_69').
LAR_LICENCE_TYPES: dict[str, tuple[str, str]] = {
    "hmo": ("HMO Licence", "67"),
    "selective": ("Selective Licensing", "69"),
}
# Letters that can follow the sector digit in a UK inward code.
_INWARD_UNIT_LETTERS = "ABDEFGHJLNPQRSTUWXYZ"

# Postcode districts wholly or partly inside Liverpool City Council. Districts
# that straddle Knowsley/Sefton are kept and filtered on the portal's own
# "Council Area" column instead.
LIVERPOOL_POSTCODE_DISTRICTS: tuple[str, ...] = tuple(
    [f"L{n} " for n in range(1, 10)] + [f"L{n}" for n in range(10, 38)]
)


def parse_lar_register_html(html: str) -> pd.DataFrame:
    """Parse one LAR ``licence_register_street_search`` response into rows
    keyed by the portal's own headers. The portal repeats the header set for
    a hidden detail table and emits empty spacer rows, both of which are
    dropped here.
    """
    soup = BeautifulSoup(html, "html.parser")
    table = soup.select_one("table")
    if table is None:
        return pd.DataFrame()
    headers = [th.get_text(" ", strip=True) for th in table.select("thead th")]
    rows: list[dict[str, str]] = []
    for tr in table.select("tbody tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.select("td")]
        if not cells or not any(cells):
            continue
        row: dict[str, str] = {}
        for h, c in zip(headers, cells):
            row.setdefault(h, c)
        rows.append(row)
    return pd.DataFrame(rows)


def normalise_lar_register(frames: Iterable[pd.DataFrame], *, council_area: str = "LIVERPOOL") -> pd.DataFrame:
    """Combine per-district LAR results into canonical columns, keeping licences
    in force or applied for inside ``council_area`` and de-duplicating on licence
    number (district prefixes overlap, e.g. a search for ``L1`` also hits
    ``L10``-``L19``).
    """
    non_empty = [f for f in frames if not f.empty]
    df = pd.concat(non_empty, ignore_index=True) if non_empty else pd.DataFrame()
    if df.empty:
        return pd.DataFrame(columns=CANONICAL_COLUMNS)
    if "Council Area" in df.columns:
        df = df[df["Council Area"].str.upper().str.strip() == council_area.upper()]
    if "Licence Status" in df.columns:
        # In force, or applied for: a duly made application is a defence to operating
        # without a licence, so a pending one must count as licensed here.
        st = df["Licence Status"].fillna("")
        keep = st.str.contains("In Force", case=False) | (
            st.str.contains(r"appli|pending|received|under consideration|renewal", case=False)
            & ~st.str.contains(r"refused|revoked|withdrawn|expired|rejected", case=False)
        )
        df = df[keep]
    df = df.drop_duplicates(subset=["Licence Number"])

    out_rows: list[dict[str, str]] = []
    for _, r in df.iterrows():
        address = _clean(r.get("Licence Address"))
        m = _POSTCODE_RE.search(address)
        postcode = f"{m.group(1)} {m.group(2)}".upper() if m else ""
        lic_type = _clean(r.get("Licence Type"))
        out_rows.append({
            "Licence number": _clean(r.get("Licence Number")),
            # The portal only distinguishes "HMO Licence" from "Selective
            # Licensing"; Liverpool has no additional HMO scheme, so an HMO
            # licence here is mandatory.
            "Licence type": (
                "Mandatory" if lic_type.lower().startswith("hmo")
                else "Selective" if "selective" in lic_type.lower()
                else lic_type
            ),
            "Licence status": _clean(r.get("Licence Status")),
            "Property address": address,
            "Postcode": postcode,
            "Licence holder": _clean(r.get("Licensee")),
            "Managing agent": _clean(r.get("Agent")),
            "Date issued": _iso(r.get("Start Date") or r.get("Issue Date"), dayfirst=True),
            "Expiry date": _iso(r.get("Expiry Date"), dayfirst=True),
            "Maximum number of persons": "",
            "Maximum number of households": "",
        })
    return pd.DataFrame(out_rows, columns=CANONICAL_COLUMNS)


def fetch_lar_district(
    session: Any, postcode_prefix: str, *, licence_type: str = "hmo", timeout: int = 300
) -> str:
    """POST one postcode search for one licence type to the LAR portal. Each
    call takes about a minute server-side, so callers should run sequentially.
    """
    type_label, type_id = LAR_LICENCE_TYPES[licence_type]
    resp = session.post(
        LAR_BASE_URL,
        data={
            "fa": "licence_register_street_search",
            "search_type": "licence_register",
            "street": "",
            "postcode": postcode_prefix,
            "house_name_or_number": "",
            "no_location": "f",
            "licence_number": "",
            "application_number": "",
            "licence_reference": "",
            "licence_type": type_label,
            "licence_type_id": type_id,
            "licensee_name": "",
            "licensee_contact_id": "",
        },
        headers={"X-Requested-With": "XMLHttpRequest", "Referer": f"{LAR_BASE_URL}?fa=licence_register"},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.text


def _split_postcode_prefix(prefix: str) -> list[str]:
    """Next-finer search prefixes: district -> its ten sectors, sector ->
    sector plus each possible unit letter. Empty when already at unit level.
    """
    p = prefix.strip()
    if " " not in p:
        return [f"{p} {n}" for n in range(10)]
    outward, inward = p.split(" ", 1)
    if len(inward) == 1:
        return [f"{p}{c}" for c in _INWARD_UNIT_LETTERS]
    return []


def fetch_lar_register(
    session: Any,
    districts: Iterable[str] = LIVERPOOL_POSTCODE_DISTRICTS,
    *,
    licence_type: str = "hmo",
    cache_dir: Path | None = None,
    pause_s: float = 2.0,
    on_district: Any = None,
) -> list[pd.DataFrame]:
    """Fetch every district sequentially. A prefix too large for the
    portal's gateway (it returns 504 after ~60s) is retried at the next
    finer level - district to sectors (``L1 0``..``L1 9``), sector to unit
    letters (``L15 1A``..). Raw responses are cached under ``cache_dir`` so an
    interrupted crawl resumes rather than restarting.
    """
    frames: list[pd.DataFrame] = []
    queue = [d for d in districts]
    while queue:
        d = queue.pop(0)
        cached = cache_dir / f"{d.strip().replace(' ', '_')}.html" if cache_dir else None
        if cached is not None and cached.exists():
            html = cached.read_text()
        else:
            try:
                html = fetch_lar_district(session, d, licence_type=licence_type)
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                finer = _split_postcode_prefix(d)
                if status in {502, 503, 504} and finer:
                    queue[:0] = finer
                    if on_district is not None:
                        on_district(d, None)
                    time.sleep(pause_s)
                    continue
                raise
            if cached is not None:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_text(html)
            time.sleep(pause_s)
        frame = parse_lar_register_html(html)
        frames.append(frame)
        if on_district is not None:
            on_district(d, frame)
    return frames


# --------------------------------------------------------------------------
# Camden (Socrata open data, refreshed weekly)
# --------------------------------------------------------------------------

CAMDEN_CSV_URL = "https://opendata.camden.gov.uk/api/v3/views/x43g-c2rf/export.csv?accessType=DOWNLOAD"
CAMDEN_META_URL = "https://opendata.camden.gov.uk/api/views/x43g-c2rf.json"


def camden_snapshot_date(meta: dict[str, Any]) -> dt.date | None:
    """The dataset's own last-update time (``rowsUpdatedAt``, epoch seconds)."""
    ts = meta.get("rowsUpdatedAt")
    if not ts:
        return None
    return dt.datetime.fromtimestamp(int(ts), tz=dt.timezone.utc).date()


def normalise_camden_register(raw: pd.DataFrame) -> pd.DataFrame:
    """Camden lists mandatory and additional HMO licences. Rows whose renewal
    is pending ("Licence renewal applied for") are kept: a duly made
    application is a defence (Housing Act 2004 s.72(4)(b)), so treating the
    property as unlicensed would be a false accusation. A pending renewal
    has no permitted-persons figure yet (the source gives 0), so that is left
    blank rather than read as a cap.
    """
    out_rows: list[dict[str, str]] = []
    for _, r in raw.iterrows():
        address = _clean(r.get("Property Address"))
        if not address:
            continue
        m = _POSTCODE_RE.search(address)
        persons = _clean(r.get("Maximum Number Of Persons"))
        out_rows.append({
            "Licence number": _clean(r.get("Licence Number")),
            "Licence type": _clean(r.get("Type Of Licence")),
            "Licence status": _clean(r.get("Status")),
            "Property address": address,
            "Postcode": f"{m.group(1)} {m.group(2)}".upper() if m else "",
            "Licence holder": _clean(r.get("Name Of Licence Holder")),
            "Managing agent": _clean(r.get("Name Of Person Managing")),
            "Date issued": _iso(r.get("Commencement Date"), dayfirst=True),
            "Expiry date": _iso(r.get("End Date"), dayfirst=True),
            "Maximum number of persons": "" if persons in ("", "0") else persons,
            "Maximum number of households": "",
        })
    return pd.DataFrame(out_rows, columns=CANONICAL_COLUMNS)


# --------------------------------------------------------------------------
# Leicester (Opendatasoft open data)
# --------------------------------------------------------------------------

LEICESTER_CSV_URL = (
    "https://data.leicester.gov.uk/api/explore/v2.1/catalog/datasets/"
    "public-register-of-licenced-hmos/exports/csv?use_labels=true"
)
LEICESTER_META_URL = (
    "https://data.leicester.gov.uk/api/explore/v2.1/catalog/datasets/public-register-of-licenced-hmos"
)


def leicester_snapshot_date(meta: dict[str, Any]) -> dt.date | None:
    """The dataset's ``modified`` timestamp from the catalogue metadata."""
    modified = ((meta.get("metas") or {}).get("default") or {}).get("modified")
    ts = pd.to_datetime(modified, errors="coerce", utc=True)
    return None if pd.isna(ts) else ts.date()


def normalise_leicester_register(raw: pd.DataFrame) -> pd.DataFrame:
    """Semicolon CSV; headers carry a BOM and source typos ("Date Issed",
    "0ccupiers"), matched loosely so a later fix upstream doesn't break us.
    The register doesn't say which scheme a licence is under, so the type is
    left as plain "HMO" (ingest reads that as scheme unknown) rather than
    guessed.
    """
    cols = {re.sub(r"[^a-z]", "", str(c).lower().replace("0", "o")): c for c in raw.columns}

    def col(*names: str) -> str | None:
        return next((cols[n] for n in names if n in cols), None)

    c_no, c_iss, c_exp = col("licencenumber"), col("dateissed", "dateissued"), col("licenceexpirydate")
    c_num, c_street, c_pc = col("propertynumber"), col("streetname"), col("postcode")
    c_occ, c_hh = col("occupiers"), col("households")
    c_last, c_first = col("landlordlastname"), col("landlordfirstname")

    out_rows: list[dict[str, str]] = []
    for _, r in raw.iterrows():
        street = _clean(r.get(c_street)) if c_street else ""
        postcode = _clean(r.get(c_pc)).upper() if c_pc else ""
        if not street:
            continue
        number = _clean(r.get(c_num)) if c_num else ""
        holder = " ".join(x for x in (_clean(r.get(c_first)) if c_first else "", _clean(r.get(c_last)) if c_last else "") if x)
        out_rows.append({
            "Licence number": _clean(r.get(c_no)) if c_no else "",
            "Licence type": "HMO",
            "Licence status": "",
            "Property address": ", ".join(x for x in (f"{number} {street}".strip(), "Leicester", postcode) if x),
            "Postcode": postcode,
            "Licence holder": holder,
            "Managing agent": "",
            "Date issued": _iso(r.get(c_iss), dayfirst=False) if c_iss else "",
            "Expiry date": _iso(r.get(c_exp), dayfirst=False) if c_exp else "",
            "Maximum number of persons": _clean(r.get(c_occ)) if c_occ else "",
            "Maximum number of households": _clean(r.get(c_hh)) if c_hh else "",
        })
    return pd.DataFrame(out_rows, columns=CANONICAL_COLUMNS)


# --------------------------------------------------------------------------
# Sheffield (dated .xlsx linked from the council's HMO page)
# --------------------------------------------------------------------------

SHEFFIELD_HMO_PAGE = "https://www.sheffield.gov.uk/hmo"
_SHEFFIELD_DATE_RE = re.compile(r"(\d{1,2})-([a-z]+)-(\d{4})\.xlsx?$", re.IGNORECASE)


def find_sheffield_register_link(html: str) -> str | None:
    """The filename carries the extract date
    (``hmo-licences-2-november-2026.xlsx``) and changes with each release, so
    it is discovered from the page rather than hardcoded.
    """
    soup = BeautifulSoup(html, "html.parser")
    for a in soup.select("a[href]"):
        href = str(a["href"])
        if re.search(r"hmo-licences.*\.xlsx?$", href, re.IGNORECASE):
            return "https://www.sheffield.gov.uk" + href if href.startswith("/") else href
    return None


def sheffield_snapshot_date(url: str) -> dt.date | None:
    m = _SHEFFIELD_DATE_RE.search(url)
    if not m:
        return None
    try:
        return dt.datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%d %B %Y").date()
    except ValueError:
        return None


def normalise_sheffield_register(raw: pd.DataFrame) -> pd.DataFrame:
    """Header-less read of the sheet. The header row has "Full Address" over
    the house number; the address spans three columns (sub-unit such as
    "Flat 1b", number, street) and the sub-unit column has no header. No
    licence holder is published; the type is left as plain "HMO".
    """
    header_idx = next(
        (i for i, row in raw.iterrows() if any(_clean(v).lower() == "postcode" for v in row.values)),
        None,
    )
    if header_idx is None:
        return pd.DataFrame(columns=CANONICAL_COLUMNS)
    header = [_clean(v).lower() for v in raw.iloc[header_idx].values]

    def idx(name: str) -> int | None:
        return header.index(name) if name in header else None

    i_pc, i_occ = idx("postcode"), idx("permitted occupants")
    i_iss, i_exp, i_no = idx("licence issue date"), idx("licence expiry date"), idx("licence number")
    i_addr = idx("full address")
    out_rows: list[dict[str, str]] = []
    for _, r in raw.iloc[header_idx + 1:].iterrows():
        vals = list(r.values)
        postcode = _clean(vals[i_pc]).upper() if i_pc is not None else ""
        # Address parts: everything before the postcode column.
        parts = [_clean(v) for v in vals[: i_pc if i_pc is not None else (i_addr or 0) + 2]]
        parts = [p for p in parts if p]
        if not parts:
            continue
        sub_unit = parts[0] if i_addr is not None and _clean(vals[0]) and i_addr > 0 else ""
        rest = parts[1:] if sub_unit else parts
        line = " ".join(rest)
        address = ", ".join(x for x in (sub_unit, line, "Sheffield", postcode) if x)
        out_rows.append({
            "Licence number": _clean(vals[i_no]) if i_no is not None else "",
            "Licence type": "HMO",
            "Licence status": "",
            "Property address": address,
            "Postcode": postcode,
            "Licence holder": "",
            "Managing agent": "",
            "Date issued": _iso(vals[i_iss], dayfirst=False) if i_iss is not None else "",
            "Expiry date": _iso(vals[i_exp], dayfirst=False) if i_exp is not None else "",
            "Maximum number of persons": _clean(vals[i_occ]) if i_occ is not None else "",
            "Maximum number of households": "",
        })
    return pd.DataFrame(out_rows, columns=CANONICAL_COLUMNS)


# --------------------------------------------------------------------------
# Bath and North East Somerset (public JSON API, live)
# --------------------------------------------------------------------------

BATHNES_API = "https://api.bathnes.gov.uk/WebAPI/api/GeoDataAPI/v2/hmodata"


def fetch_bathnes_register(session: Any, *, pause_s: float = 0.5) -> list[dict[str, Any]]:
    """One search per ward (from the API's own dropdown list), de-duplicated
    on the licence reference. Per-ward queries keep each response under the
    API's result cap ("ToManyResults").
    """
    wards = session.get(f"{BATHNES_API}/get_search_dropdowns", timeout=60).json()["wards"]
    by_ref: dict[str, dict[str, Any]] = {}
    for ward in wards:
        resp = session.post(f"{BATHNES_API}/search/", json={"ward": ward}, timeout=120)
        resp.raise_for_status()
        rows = resp.json()
        if not isinstance(rows, list):
            raise RuntimeError(f"B&NES API returned {str(rows)[:120]!r} for ward {ward!r}")
        for row in rows:
            by_ref[str(row.get("refval"))] = row
        time.sleep(pause_s)
    return list(by_ref.values())


def normalise_bathnes_register(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """``hmoaddress`` is carriage-return separated with the postcode on the
    last line. B&NES runs mandatory HMO licensing only (its additional scheme
    ended in 2023), which the API's own licence type confirms.
    """
    out_rows: list[dict[str, str]] = []
    for r in rows:
        lines = [_clean(x) for x in str(r.get("hmoaddress") or "").replace("\n", "\r").split("\r")]
        lines = [x for x in lines if x]
        if not lines:
            continue
        address = ", ".join(lines)
        m = _POSTCODE_RE.search(address)
        out_rows.append({
            "Licence number": _clean(r.get("refval")),
            "Licence type": _clean(r.get("licntype_text_dd")),
            "Licence status": "",
            "Property address": address,
            "Postcode": f"{m.group(1)} {m.group(2)}".upper() if m else "",
            "Licence holder": "",
            "Managing agent": _clean(r.get("agentname")),
            "Date issued": _iso(r.get("commend"), dayfirst=False),
            "Expiry date": _iso(r.get("expiryd"), dayfirst=False),
            "Maximum number of persons": "",
            "Maximum number of households": "",
        })
    return pd.DataFrame(out_rows, columns=CANONICAL_COLUMNS)


# --------------------------------------------------------------------------
# Bristol (ArcGIS MapServer: UPRN + coordinates, no address)
# --------------------------------------------------------------------------

BRISTOL_MAPSERVER = (
    "https://maps2.bristol.gov.uk/server2/rest/services/ext/ll_housing_and_property/MapServer"
)
# Layer id -> (scheme label ingest understands, occupants field, households field)
BRISTOL_LAYERS: dict[int, tuple[str, str | None, str | None]] = {
    0: ("Mandatory HMO licence", "Permitted_Occupants_Mand_Lic", "Permitted_Households_Mand_Lic"),
    7: ("Additional HMO licence", "Permitted_Occupants_Add_Lic", "Permitted_Households_Add_Lic"),
    6: ("Selective licence", None, None),
}


def fetch_bristol_licences(session: Any) -> list[dict[str, Any]]:
    """All rows from Bristol's mandatory, additional and selective licence
    layers (paged with the shared ArcGIS helper), tagged with their layer id.
    """
    rows: list[dict[str, Any]] = []
    for layer_id in BRISTOL_LAYERS:
        for attrs in fetch_arcgis_layer(session, f"{BRISTOL_MAPSERVER}/{layer_id}"):
            rows.append({**attrs, "_layer": layer_id})
    return rows


def normalise_bristol_register(
    rows: list[dict[str, Any]], address_by_uprn: dict[str, tuple[str, str]]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Bristol publishes each licence as a UPRN with coordinates but no
    address. ``address_by_uprn`` maps UPRN -> (address, postcode), taken from
    EPC certificates (which carry both). Rows whose UPRN has no known address
    are returned separately, not dropped silently and not given a guessed
    address: losing a licence would make a licensed home look unlicensed.

    No licence number is published, so the id is the UPRN plus scheme, which
    is unique per layer and traceable back to the source.
    """
    out_rows: list[dict[str, str]] = []
    unresolved: list[dict[str, Any]] = []
    for r in rows:
        layer = int(r.get("_layer", -1))
        if layer not in BRISTOL_LAYERS:
            continue
        label, occ_f, hh_f = BRISTOL_LAYERS[layer]
        uprn = _clean(r.get("UPRN"))
        hit = address_by_uprn.get(uprn) if uprn else None
        if not hit:
            unresolved.append(r)
            continue
        address, postcode = hit
        out_rows.append({
            "Licence number": f"uprn:{uprn}:{label.split()[0].lower()}",
            "Licence type": label,
            "Licence status": "",
            "Property address": address,
            "Postcode": postcode,
            "Licence holder": "",
            "Managing agent": "",
            "Date issued": _epoch_ms_iso(r.get("Licence_start_date")),
            "Expiry date": _epoch_ms_iso(r.get("Licence_end_date")),
            "Maximum number of persons": _clean(r.get(occ_f)) if occ_f else "",
            "Maximum number of households": _clean(r.get(hh_f)) if hh_f else "",
        })
    return pd.DataFrame(out_rows, columns=CANONICAL_COLUMNS), unresolved


def bristol_placeholder_rows(
    unresolved: list[dict[str, Any]], streets_near: dict[str, list[tuple[str, str]]]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Keep Bristol licences whose UPRN has no known address from vanishing.

    Each such licence still has map coordinates. ``streets_near`` maps its
    UPRN to every (street_key, full postcode) with a known address close to
    that point. The licence is entered once per nearby street, with no house
    number and no occupancy or dates, so the street counts as possibly
    containing a licensed building. That only ever weakens a finding there:
    nothing about these rows can create a flag. Licences with no nearby
    street are returned as unplaced, so the caller can refuse the register.
    """
    out_rows: list[dict[str, str]] = []
    unplaced: list[dict[str, Any]] = []
    for r in unresolved:
        layer = int(r.get("_layer", -1))
        if layer not in BRISTOL_LAYERS:
            continue
        label = BRISTOL_LAYERS[layer][0]
        uprn = _clean(r.get("UPRN"))
        streets = streets_near.get(uprn) if uprn else None
        if not streets:
            unplaced.append(r)
            continue
        for i, (street_key, postcode) in enumerate(sorted(set(streets))):
            out_rows.append({
                "Licence number": f"uprn:{uprn}:{label.split()[0].lower()}:near{i}",
                "Licence type": label,
                "Licence status": "Address unpublished - placed on nearby street",
                "Property address": f"{street_key}, Bristol, {postcode}",
                "Postcode": postcode,
                "Licence holder": "",
                "Managing agent": "",
                "Date issued": "",
                "Expiry date": "",
                "Maximum number of persons": "",
                "Maximum number of households": "",
            })
    return pd.DataFrame(out_rows, columns=CANONICAL_COLUMNS), unplaced
