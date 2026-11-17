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
    """Combine per-district LAR results into canonical columns, keeping only
    licences in force inside ``council_area`` and de-duplicating on licence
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
        df = df[df["Licence Status"].str.contains("In Force", case=False, na=False)]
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
