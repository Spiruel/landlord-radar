"""Councils whose public licence register runs on Metastreet (or on a Tascomi
licensing portal), and the files the browser collector
(frontend/tools/register-collector) saves from them.

The register search needs a reCAPTCHA token for every search and every page of
results, so it can't be fetched by a script. The collector runs in the user's own
browser: the user presses Search / Next for each page, and the collector saves
what the page shows, fills in the next postcode district and tracks which
districts are done. This module turns a saved file into the canonical register
CSV and refuses a file that doesn't cover every district, because a partial
register would make every listing in a missing district look unlicensed.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from typing import Any

import pandas as pd

from landlord_radar.council_registers import CANONICAL_COLUMNS

CAPTURE_FORMAT = "register-collector/1"


@dataclass(frozen=True)
class MetastreetRegister:
    council: str  # ONS local-authority name, as the pipeline uses
    host: str  # where /public-register lives (after redirects)
    aliases: tuple[str, ...] = ()  # other hostnames that redirect there
    available: bool = True  # False when the council has switched the search off
    note: str = ""


# Checked 28 Nov 2026 by loading each /public-register page (robots.txt allows all).
REGISTERS: tuple[MetastreetRegister, ...] = (
    MetastreetRegister("Barking and Dagenham", "lbbd.metastreet.co.uk"),
    MetastreetRegister("Birmingham", "birmingham.metastreet.co.uk"),
    MetastreetRegister("Charnwood", "charnwood.metastreet.co.uk"),
    MetastreetRegister("County Durham", "propertylicensing.durham.gov.uk", ("durham.metastreet.co.uk",)),
    MetastreetRegister("Croydon", "landlordlicensing.croydon.gov.uk", ("croydon.metastreet.co.uk",),
                       note="Croydon has two Metastreet sites; collect both."),
    MetastreetRegister("Croydon", "propertylicensing.croydon.gov.uk", ("lbcroydon.metastreet.co.uk",),
                       note="Croydon has two Metastreet sites; collect both."),
    MetastreetRegister("Ealing", "ealing.metastreet.co.uk"),
    MetastreetRegister("Enfield", "enfield.metastreet.co.uk"),
    MetastreetRegister("Gateshead", "gateshead.metastreet.co.uk"),
    MetastreetRegister("Greenwich", "greenwich.metastreet.co.uk"),
    MetastreetRegister("Hackney", "propertylicensing.hackney.gov.uk", ("hackney.metastreet.co.uk",)),
    MetastreetRegister("Haringey", "propertylicensing.haringey.gov.uk", ("haringey.metastreet.co.uk",)),
    MetastreetRegister("Havering", "housingpropertylicence.havering.gov.uk", ("havering.metastreet.co.uk",)),
    MetastreetRegister("Islington", "propertylicensing.islington.gov.uk", ("islington.metastreet.co.uk",)),
    MetastreetRegister("Kensington and Chelsea", "rbkc.metastreet.co.uk"),
    MetastreetRegister("Lambeth", "hmolicensing.lambeth.gov.uk", ("lambeth.metastreet.co.uk",)),
    MetastreetRegister("Lewisham", "lewisham.metastreet.co.uk"),
    MetastreetRegister("Luton", "propertylicensing.luton.gov.uk", ("luton.metastreet.co.uk",)),
    MetastreetRegister("Medway", "medway.metastreet.co.uk"),
    MetastreetRegister("Northumberland", "northumberland.metastreet.co.uk"),
    MetastreetRegister("Oxford", "oxford.metastreet.co.uk"),
    MetastreetRegister("Portsmouth", "hmolicensing.portsmouth.gov.uk", ("portsmouth.metastreet.co.uk",)),
    MetastreetRegister("Reading", "hmolicensing.reading.gov.uk", ("reading.metastreet.co.uk",)),
    MetastreetRegister("Redbridge", "redbridge.metastreet.co.uk"),
    MetastreetRegister("Slough", "slough.metastreet.co.uk"),
    MetastreetRegister("Southend-on-Sea", "propertylicensing.southend.gov.uk", ("southend.metastreet.co.uk",)),
    MetastreetRegister("Southwark", "southwark.metastreet.co.uk"),
    MetastreetRegister("Thurrock", "thurrock.metastreet.co.uk"),
    MetastreetRegister("Waltham Forest", "propertylicensing.walthamforest.gov.uk", ("walthamforest.metastreet.co.uk",)),
    MetastreetRegister("Westminster", "westminster.metastreet.co.uk"),
    MetastreetRegister("Newcastle upon Tyne", "newcastle.metastreet.co.uk", available=False,
                       note="The page says the public register is currently unavailable (still so on 4 Dec 2026)."),
    MetastreetRegister("Oldham", "oldham.metastreet.co.uk", available=False,
                       note="The page says the public register is currently unavailable (still so on 4 Dec 2026)."),
    MetastreetRegister("Wolverhampton", "wolverhampton.metastreet.co.uk", available=False,
                       note="The site returns 503 Service Unavailable."),
)


@dataclass(frozen=True)
class TascomiRegister:
    """A Tascomi licensing portal ("registers/index.html?fa=licence_register").

    The search runs in the page (no reload) behind an AWS WAF bot check, takes up to
    a minute per postcode district and times out on large ones, so the collector
    searches district by district and licence type by licence type.
    """

    council: str
    host: str
    types: tuple[str, ...] = ()  # licence types to search; empty = every type the page offers
    council_area: str | None = None  # the portal's "Council Area" value to keep (shared portals)
    aliases: tuple[str, ...] = ()
    available: bool = True
    note: str = ""
    path: str = "/registers/index.html?fa=licence_register"


TASCOMI: tuple[TascomiRegister, ...] = (
    TascomiRegister("Liverpool", "lar.liverpool.gov.uk", types=("HMO Licence", "Selective Licensing"),
                    council_area="LIVERPOOL"),
    TascomiRegister("Coventry", "planandregulatory.coventry.gov.uk"),
    TascomiRegister("Brent", "portal.brent.gov.uk"),
    # From the agenthmo.co.uk council index (4 Dec 2026): Wirral's HMO and selective
    # registers are both on this portal. Not yet collected, so its settings are untested.
    TascomiRegister("Wirral", "online.wirral.gov.uk"),
)

ALL_REGISTERS: tuple[MetastreetRegister | TascomiRegister, ...] = REGISTERS + TASCOMI


def register_url(r: MetastreetRegister | TascomiRegister) -> str:
    return f"https://{r.host}{r.path}" if isinstance(r, TascomiRegister) else f"https://{r.host}/public-register"


def register_for_host(host: str) -> MetastreetRegister | TascomiRegister | None:
    h = host.lower().strip()
    for r in ALL_REGISTERS:
        if h == r.host or h in r.aliases:
            return r
    return None


def hosts_for_council(council: str, *, available_only: bool = True) -> list[str]:
    return [r.host for r in ALL_REGISTERS if r.council == council and (r.available or not available_only)]


# --------------------------------------------------------------------------- coverage

_INWARD_UNIT_LETTERS = "ABDEFGHJLNPQRSTUWXYZ"


def _child_prefixes(prefix: str) -> list[str]:
    p = re.sub(r"\s+", " ", prefix.strip().upper())
    if re.fullmatch(r"[A-Z]{1,2}\d[A-Z\d]?", p):
        return [f"{p} {i}" for i in range(10)]
    if re.fullmatch(r"[A-Z]{1,2}\d[A-Z\d]?\s+\d", p) or re.fullmatch(r"[A-Z]{1,2}\d[A-Z\d]?\s+\d[A-Z]", p):
        return [f"{p}{ch}" for ch in _INWARD_UNIT_LETTERS]
    return []


def coverage_gaps(capture: dict[str, Any]) -> list[str]:
    """Districts the capture doesn't fully cover. Empty means complete.

    A district is covered when its search reached the last page, or when the search
    was cut short (too many results) and every narrower prefix under it (sectors like
    "SE1 7", and if those are still capped, unit prefixes like "SE1 7A".."SE1 7Z")
    was searched to completion. Searches the user made outside the list don't count.
    """
    ds: dict[str, dict] = capture.get("districts") or {}
    if not any(not d.get("extra") for d in ds.values()):
        return ["nothing has been searched yet"]
    gaps: list[str] = []

    def split(k: str) -> tuple[str, str]:  # "L1 0 · HMO Licence" -> ("L1 0", "HMO Licence")
        prefix, _, kind = k.partition(" · ")
        return prefix.strip(), kind

    def direct_children(key: str) -> list[str]:
        pre, kind = split(key)
        subs: list[str] = []
        seen: set[str] = set()
        for cp in _child_prefixes(pre):
            sk = f"{cp} · {kind}" if kind else cp
            if ds.get(sk, {}).get("extra") == "sector" and sk not in seen:
                seen.add(sk)
                subs.append(sk)
        for sk, v in ds.items():
            if v.get("parent") == key and sk not in seen:
                seen.add(sk)
                subs.append(sk)
        return subs

    def pending_leaves(key: str, seen: set[str]) -> list[str]:
        if key in seen or key not in ds:
            return []
        seen.add(key)
        status = ds[key].get("status")
        if status == "done":
            return []
        if status == "capped":
            subs = direct_children(key)
            if not subs:
                return [f"{key} (needs narrower prefixes)"]
            out: list[str] = []
            for sk in subs:
                out.extend(pending_leaves(sk, seen))
            return out
        return [key]

    for key, d in ds.items():
        if d.get("extra"):  # free searches and sectors are judged through their district
            continue
        status = d.get("status")
        if status == "done":
            continue
        if status == "capped":
            subs = direct_children(key)
            if not subs:
                gaps.append(f"{key} (too many results; still to do: its sectors)")
                continue
            pending: list[str] = []
            seen: set[str] = {key}
            for sk in subs:
                pending.extend(pending_leaves(sk, seen))
            if not pending:
                continue
            more = f" and {len(pending) - 12} more" if len(pending) > 12 else ""
            gaps.append(f"{key} (too many results; still to do: {', '.join(pending[:12])}{more})")
            continue
        gaps.append(f"{key} ({status or 'not searched'})")
    return gaps


def capture_snapshot_date(capture: dict[str, Any]) -> dt.date | None:
    """The day the register was true: the earliest day any page was saved."""
    days = []
    for r in capture.get("records") or []:
        ts = r.get("captured_at")
        if ts:
            try:
                days.append(dt.date.fromisoformat(str(ts)[:10]))
            except ValueError:
                continue
    for d in (capture.get("districts") or {}).values():
        ts = d.get("searched_at")
        if ts:
            try:
                days.append(dt.date.fromisoformat(str(ts)[:10]))
            except ValueError:
                continue
    return min(days) if days else None


# --------------------------------------------------------------------------- parsing

_POSTCODE_RE = re.compile(r"\b([A-Z]{1,2}\d[A-Z\d]?)\s*(\d[A-Z]{2})\b", re.IGNORECASE)

# (canonical column, label pattern). Order matters: the first label that matches wins.
_FIELD_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Licence number", re.compile(r"licen[cs]e\s*(no\b|num|ref|id\b)|reference|^ref\b|^licen[cs]e$|application\s*(no|num|ref)", re.I)),
    ("Licence type", re.compile(r"licen[cs]e\s*type|scheme|^type$|category|licen[cs]e\s*category", re.I)),
    ("Licence status", re.compile(r"status", re.I)),
    ("Postcode", re.compile(r"post\s*code", re.I)),
    ("Property address", re.compile(r"(property|premises|licensed|licen[cs]e|site)\s*address|^address$|^property$|^location$|^premises$", re.I)),
    ("Licence holder", re.compile(r"holder|licensee|name\s*of\s*licen", re.I)),
    ("Managing agent", re.compile(r"manag|agent", re.I)),
    ("Date issued", re.compile(r"start|issued|issue\s*date|grant|commenc|valid\s*from|^from$|date\s*of\s*licen", re.I)),
    ("Expiry date", re.compile(r"expir|end\s*date|until|valid\s*to|^to$", re.I)),
    ("Maximum number of households", re.compile(r"household", re.I)),
    ("Maximum number of persons", re.compile(r"person|people|occupants|occupiers|max(imum)?\s*(no|number)?\s*of\s*(occ|ten)", re.I)),
]
# Addresses of people rather than the property.
_PERSON_ADDRESS = re.compile(r"address", re.I)
_PERSON_WORDS = re.compile(r"holder|licensee|manag|agent|correspond|owner|applicant", re.I)


def _clean(v: Any) -> str:
    return re.sub(r"\s+", " ", str(v or "")).strip()


def _date(v: str) -> str:
    v = _clean(v)
    if not v:
        return ""
    iso = re.match(r"^(\d{4})-(\d{2})-(\d{2})", v)
    ts = pd.to_datetime(iso.group(0) if iso else v, dayfirst=not iso, errors="coerce")
    return "" if pd.isna(ts) else ts.date().isoformat()


def _int(v: str) -> str:
    m = re.search(r"\d+", _clean(v))
    return m.group(0) if m else ""


def record_to_row(rec: dict[str, Any]) -> dict[str, str] | None:
    """One saved result -> one canonical register row (None if it has no address)."""
    pairs = {(_clean(k).rstrip(":")): _clean(v) for k, v in (rec.get("pairs") or {}).items() if _clean(k)}
    row = {c: "" for c in CANONICAL_COLUMNS}
    for label, value in pairs.items():
        if not value:
            continue
        if _PERSON_ADDRESS.search(label) and _PERSON_WORDS.search(label):
            continue
        for col, pat in _FIELD_PATTERNS:
            if pat.search(label):
                if not row[col]:
                    row[col] = value
                break

    text = str(rec.get("text") or "")
    if not row["Property address"]:
        # The address is usually the result's heading, else its first line with a postcode.
        title = _clean(rec.get("title"))
        if title and _POSTCODE_RE.search(title):
            row["Property address"] = title
        else:
            for line in text.splitlines():
                line = _clean(line)
                if _POSTCODE_RE.search(line) and not _PERSON_WORDS.search(line.split(":")[0]):
                    row["Property address"] = line.split(":", 1)[-1].strip() if ":" in line[:40] else line
                    break
    if not row["Property address"]:
        return None
    if not row["Postcode"]:
        m = _POSTCODE_RE.search(row["Property address"])
        if m:
            row["Postcode"] = f"{m.group(1).upper()} {m.group(2).upper()}"
    for col in ("Date issued", "Expiry date"):
        row[col] = _date(row[col])
    for col in ("Maximum number of persons", "Maximum number of households"):
        row[col] = _int(row[col])
    return row


def _keep(rec: dict[str, Any], reg: MetastreetRegister | TascomiRegister | None) -> bool:
    """Shared Tascomi portals list other councils' licences and lapsed ones too."""
    if not isinstance(reg, TascomiRegister):
        return True
    pairs = {str(k).strip().lower(): str(v) for k, v in (rec.get("pairs") or {}).items()}
    area = pairs.get("council area")
    if reg.council_area and area and area.strip().upper() != reg.council_area.upper():
        return False
    status = pairs.get("licence status") or pairs.get("status")
    if status and "in force" not in status.lower():
        return False
    return True


def capture_to_frame(capture: dict[str, Any]) -> pd.DataFrame:
    reg = register_for_host(str(capture.get("host") or ""))
    rows, seen = [], set()
    for rec in capture.get("records") or []:
        if not _keep(rec, reg):
            continue
        row = record_to_row(rec)
        if row is None:
            continue
        key = (row["Licence number"], row["Property address"].upper())
        if key in seen:
            continue
        seen.add(key)
        rows.append(row)
    return pd.DataFrame(rows, columns=CANONICAL_COLUMNS)
