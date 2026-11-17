"""Ingest for heterogeneous council register exports.

Every council publishes a different shape. Across a large set of registers the
column names for "maximum permitted occupants" alone include at least: Max
Occupants, Maximum number of persons, Total Persons Permitted, Occupancy,
No. of Persons, Max persons permitted, and Permitted Occupation. Hard-coding a
mapping per council does not scale past a handful, so this module infers the
mapping by scoring column headers and then *validates the inference against the
data*, which is the part that catches the cases where the header lies.

The inferred mapping is always returned alongside the parsed rows so it can be
checked by eye before a run is trusted.
"""

from __future__ import annotations

import datetime as dt
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml
from rapidfuzz import fuzz, process

from .normalise import (
    CanonAddress,
    NormalisationStats,
    expand_unit_ranges,
    normalise_address,
)
from .pdf_tables import extract_table
from .schema import Licence, SchemeType

# Candidate header phrasings per canonical field, drawn from real exports.
HEADER_HINTS: dict[str, list[str]] = {
    "address": [
        "address", "property address", "premises address", "full address",
        "site address", "hmo address", "location", "property",
    ],
    "postcode": ["postcode", "post code", "pc", "property postcode"],
    "licence_id": [
        "licence number", "license number", "licence ref", "reference",
        "case reference", "licence no", "application number", "ref no", "id",
    ],
    "max_persons": [
        "maximum number of persons", "max persons", "max occupants",
        "total persons permitted", "number of persons", "occupancy",
        "permitted occupation", "max number of occupants", "persons permitted",
        "maximum occupancy", "no of persons",
    ],
    "max_households": [
        "maximum number of households", "max households", "number of households",
        "households permitted", "no of households",
    ],
    "licensed_rooms": [
        "number of lettable rooms", "lettable rooms", "number of rooms",
        "bedrooms", "number of bedrooms", "sleeping rooms", "habitable rooms",
        "no of rooms",
    ],
    "issued": [
        "licence issued", "date issued", "start date", "issue date",
        "date of issue", "effective from", "licence start",
    ],
    "expires": [
        "licence expiry", "expiry date", "date expires", "end date",
        "expiry", "valid until", "licence end", "expiration date",
    ],
    "licence_holder": [
        "licence holder", "licensee", "name of licence holder", "holder",
        "landlord", "licence holder name",
    ],
    "status": ["status", "licence status", "current status"],
    "scheme": ["licence type", "scheme", "type of licence", "licence category"],
}

_NUMERIC_FIELDS = {"max_persons", "max_households", "licensed_rooms"}
_DATE_FIELDS = {"issued", "expires"}
_ID_FIELDS = {"licence_id"}

# Fuzzy header scoring alone confuses fields whose phrasing is near-identical
# but whose meaning is not: "number of households" scores 86 against "number of
# lettable rooms" under WRatio, which is high enough to pass any sane threshold
# and would silently put a room count into the households field. Each field
# therefore also requires at least one of its distinctive tokens to be present.
REQUIRED_TOKENS: dict[str, tuple[str, ...]] = {
    "max_persons": ("person", "persons", "occupant", "occupants", "occupancy", "people"),
    "max_households": ("household", "households"),
    "licensed_rooms": ("room", "rooms", "bedroom", "bedrooms", "lettable"),
    "issued": ("issue", "issued", "start", "from", "effective", "granted"),
    "expires": ("expiry", "expires", "expiration", "end", "until", "valid"),
    "postcode": ("postcode", "post", "pc"),
    "licence_holder": ("holder", "licensee", "landlord", "name"),
    # Without these, a free-text column such as "Description of Shared
    # Amenities" or "Commencement date of licence & duration of licence" can
    # out-score the real scheme/status column on WRatio alone, because it
    # happens to share several tokens with the hint phrases.
    "scheme": ("scheme", "type", "category"),
    "status": ("status",),
}

# licence_id has no REQUIRED_TOKENS entry above because real reference-column
# headers vary too much to require a common token ("Licence Ref.", "Case
# Reference", "id", and - genuinely, one council's export - "Licence: Licence
# Name"). But a register that has no reference column at all leaves nothing
# to positively require, and licence_id's uniqueness check (_id_plausible)
# alone is not a safe enough net: a person's name or a date is *also* mostly
# unique across rows, so both a "Licence holder name" column and a "Licence
# start date" column have been observed to win the licence_id slot by
# elimination once nothing scored higher - stealing a column a different
# field actually needed. These tokens are an unambiguous "this is a
# different field" signal and veto candidacy outright, regardless of score.
# Deliberately excludes "name" alone: the one real register seen so far whose
# reference column doesn't contain "ref"/"number" instead calls it "Licence:
# Licence Name", and a "name" veto would wrongly disqualify it too.
EXCLUDED_TOKENS: dict[str, tuple[str, ...]] = {
    "licence_id": (
        "holder", "licensee", "landlord", "address", "postcode",
        "date", "start", "end", "issued", "expiry", "expires", "expiration",
        "person", "persons", "people", "occupant", "occupants",
        "household", "households", "room", "rooms", "commencement", "duration",
    ),
    # Real registers that redact the landlord's identity under FOIA s.38/s.40(2)
    # (e.g. Manchester's 2026-08-11 WDTK release) drop the licence-holder column
    # entirely while keeping "Ward Name". Because "name" is in REQUIRED_TOKENS
    # for licence_holder ("Name of licence holder"), "Ward Name" scores 86 on
    # WRatio and falsely steals the licence_holder slot unless location/property
    # nouns are vetoed.
    "licence_holder": (
        "ward", "street", "road", "property", "premises", "site", "location",
        "building", "scheme", "type", "status", "council", "authority",
    ),
}


@dataclass(slots=True)
class ColumnMapping:
    mapping: dict[str, str] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    rejected: dict[str, str] = field(default_factory=dict)
    unmapped_columns: list[str] = field(default_factory=list)
    # The canonical-field vocabulary actually used to build this mapping -
    # defaults to the register vocabulary (HEADER_HINTS) for callers that
    # never pass their own (e.g. epc.py), report()'s "unmapped fields" list
    # must be computed against *this*, not always the register one, or
    # every non-register caller's report falsely lists register-only
    # fields (licence_id, scheme, ...) as "missing".
    known_fields: dict[str, list[str]] | None = None

    def report(self) -> str:
        lines = ["Inferred column mapping:"]
        for canon, col in sorted(self.mapping.items()):
            lines.append(f"  {canon:<16} <- {col!r}  (header score {self.scores.get(canon, 0):.0f})")
        for canon, why in sorted(self.rejected.items()):
            lines.append(f"  {canon:<16} REJECTED: {why}")
        vocabulary = self.known_fields if self.known_fields is not None else HEADER_HINTS
        missing = [k for k in vocabulary if k not in self.mapping]
        if missing:
            lines.append(f"  unmapped fields: {', '.join(sorted(missing))}")
        return "\n".join(lines)


def _clean_header(h: str) -> str:
    h = str(h).lower().strip()
    h = re.sub(r"[^a-z0-9\s]", " ", h)
    return re.sub(r"\s+", " ", h)


def _numeric_plausible(series: pd.Series, lo: int, hi: int) -> tuple[bool, str]:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if len(vals) < max(3, 0.2 * len(series)):
        return False, "fewer than 20% of values parse as numbers"
    frac_in_range = ((vals >= lo) & (vals <= hi)).mean()
    if frac_in_range < 0.8:
        return False, f"only {frac_in_range:.0%} of values fall in [{lo},{hi}]"
    return True, ""


_DATE_TYPO_FIXES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bday\s+of\s+", re.IGNORECASE), ""),
    (re.compile(r"\bjanurary\b", re.IGNORECASE), "January"),
    (re.compile(r"\bfeburary\b", re.IGNORECASE), "February"),
)


def _clean_date_text(value: object) -> object:
    if isinstance(value, str):
        s = value.strip()
        for pat, repl in _DATE_TYPO_FIXES:
            s = pat.sub(repl, s)
        return s
    return value


def _to_datetime_dayfirst(value):
    """pd.to_datetime(..., dayfirst=True) - UK council registers overwhelm-
    ingly write dates DD/MM/YYYY, and dayfirst is the only way to read
    "03/04/2026" as 3 April rather than March 4th. Real register exports
    (verified against several) also mix in unambiguous ISO-shaped
    "%Y-%m-%d %H:%M:%S" timestamps (an Excel date cell exported with a
    midnight time component) in the very same column - dayfirst has no
    effect on those, since there's no day/month ambiguity to resolve, but
    pandas still emits a UserWarning suggesting dayfirst=False for them.
    That warning is a false alarm for this codebase's actual mixed-format
    input, not a sign dayfirst=True is wrong here - suppressing it locally
    beats either living with per-run noise or dropping dayfirst and
    silently misreading every genuinely ambiguous DD/MM/YYYY date instead.

    Also repairs Excel's 1930 two-digit year pivot: Sheffield's 3 September
    2026 XLSX export stores 5-year licences expiring in 2030/2031 as
    ``1930-06-10`` because two-digit years ``30``..``39`` were pivoted into
    the 20th century by Excel on entry. No Housing Act 2004 HMO licence was
    issued or expired in the 1930s, so years in [1930, 1939] are shifted
    forward by 100 years.
    """
    if isinstance(value, pd.Series):
        cleaned = value.map(_clean_date_text)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, message="Parsing dates in.*dayfirst")
            parsed = pd.to_datetime(cleaned, errors="coerce", dayfirst=True, format="mixed")
        mask = parsed.notna() & (parsed.dt.year >= 1930) & (parsed.dt.year <= 1939)
        if mask.any():
            parsed = parsed.copy()
            parsed.loc[mask] = parsed.loc[mask].apply(
                lambda ts: ts.replace(year=ts.year + 100)
            )
        return parsed
    cleaned = _clean_date_text(value)
    is_iso = isinstance(cleaned, str) and bool(re.match(r"^\d{4}-\d{2}-\d{2}", cleaned))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message="Parsing dates in.*dayfirst")
        parsed = pd.to_datetime(cleaned, errors="coerce", dayfirst=not is_iso)
    if not pd.isna(parsed) and 1930 <= parsed.year <= 1939:
        return parsed.replace(year=parsed.year + 100)
    return parsed


def _date_plausible(series: pd.Series) -> tuple[bool, str]:
    parsed = _to_datetime_dayfirst(series)
    ok = parsed.notna().mean()
    if ok < 0.5:
        return False, f"only {ok:.0%} of values parse as dates"
    years = parsed.dt.year.dropna()
    if len(years) and not ((years >= 2004) & (years <= 2100)).mean() > 0.9:
        return False, "dates outside plausible licensing era"
    return True, ""


def _id_plausible(series: pd.Series) -> tuple[bool, str]:
    """An identifier column should mostly hold distinct values.

    Real registers have occasionally handed us a column literally named
    "Licence" that scores well against the licence-id hints on header text
    alone but holds a constant category label ("HMO Licence") repeated on
    every row, while the true reference number sits in a column named
    "Licence: Licence Name". Header score cannot tell these apart; uniqueness
    can.
    """
    vals = series.dropna().astype(str).str.strip()
    vals = vals[vals != ""]
    if len(vals) < max(3, 0.5 * len(series)):
        return False, "fewer than half the rows have a value"
    uniqueness = vals.nunique() / len(vals)
    if uniqueness < 0.5:
        return False, f"only {uniqueness:.0%} unique values, too repetitive for an identifier"
    return True, ""


def infer_columns(
    df: pd.DataFrame,
    *,
    min_score: float = 78.0,
    header_hints: dict[str, list[str]] | None = None,
    required_tokens: dict[str, tuple[str, ...]] | None = None,
    excluded_tokens: dict[str, tuple[str, ...]] | None = None,
    numeric_fields: dict[str, tuple[int, int]] | None = None,
    date_fields: set[str] | None = None,
    id_fields: set[str] | None = None,
) -> ColumnMapping:
    """Map canonical fields to actual columns, validating against the data.

    Header matching alone is not enough. A column headed "Rooms" that holds
    dates, or "Occupancy" that holds the strings "Licensed"/"Revoked", will
    match on the header and then silently poison every downstream flag. Each
    candidate is therefore checked for type plausibility before it is
    accepted - and if the best-scoring header fails that check, the next-best
    scoring candidate is tried rather than giving up on the field entirely,
    since a lying header is usually not the *only* header that mentions the
    field.

    The keyword arguments all default to this module's own council-register
    vocabulary (HEADER_HINTS etc.) for backward compatibility, but exist so
    other tabular sources with a different schema - see epc.py - can reuse
    this same inference-plus-plausibility engine rather than duplicating it.
    ``numeric_fields`` maps a canonical field to its own plausible
    ``(lo, hi)`` range (a register's max_persons and an EPC's total floor
    area in square metres have nothing in common numerically).
    """
    header_hints = HEADER_HINTS if header_hints is None else header_hints
    required_tokens = REQUIRED_TOKENS if required_tokens is None else required_tokens
    excluded_tokens = EXCLUDED_TOKENS if excluded_tokens is None else excluded_tokens
    numeric_fields = (
        {f: (1, 60) for f in _NUMERIC_FIELDS} if numeric_fields is None else numeric_fields
    )
    date_fields = _DATE_FIELDS if date_fields is None else date_fields
    id_fields = _ID_FIELDS if id_fields is None else id_fields

    cleaned = {c: _clean_header(c) for c in df.columns}
    out = ColumnMapping(unmapped_columns=list(df.columns), known_fields=header_hints)
    used: set[str] = set()

    for canon, hints in header_hints.items():
        required = required_tokens.get(canon, ())
        excluded = excluded_tokens.get(canon, ())
        candidates: list[tuple[float, str]] = []
        for col, ch in cleaned.items():
            if col in used:
                continue
            tokens = ch.split()
            if required and not any(tok in tokens for tok in required):
                continue
            if excluded and any(tok in tokens for tok in excluded):
                continue
            match = process.extractOne(ch, hints, scorer=fuzz.WRatio)
            if match and match[1] >= min_score:
                candidates.append((match[1], col))
        candidates.sort(key=lambda t: t[0], reverse=True)

        if not candidates:
            if required:
                out.rejected.setdefault(
                    canon,
                    "no column header contained any of "
                    f"{', '.join(required)} at score >= {min_score:.0f}",
                )
            continue

        chosen: tuple[float, str] | None = None
        reason = ""
        for score, col in candidates:
            if canon in numeric_fields:
                lo, hi = numeric_fields[canon]
                ok, reason = _numeric_plausible(df[col], lo, hi)
            elif canon in date_fields:
                ok, reason = _date_plausible(df[col])
            elif canon in id_fields:
                ok, reason = _id_plausible(df[col])
            else:
                ok, reason = True, ""
            if ok:
                chosen = (score, col)
                break
            reason = f"{col!r} - {reason}"

        if chosen is None:
            out.rejected[canon] = reason
            continue

        score, col = chosen
        out.mapping[canon] = col
        out.scores[canon] = score
        used.add(col)

    out.unmapped_columns = [c for c in df.columns if c not in used]
    return out


_SCHEME_WORDS = {
    "mandatory": SchemeType.MANDATORY,
    "additional": SchemeType.ADDITIONAL,
    "selective": SchemeType.SELECTIVE,
    "257": SchemeType.S257,
    "s.257": SchemeType.S257,
}


def _parse_scheme(value: object) -> SchemeType:
    s = str(value or "").lower()
    for word, scheme in _SCHEME_WORDS.items():
        if word in s:
            return scheme
    return SchemeType.UNKNOWN


def _parse_int(value: object) -> int | None:
    try:
        n = pd.to_numeric(value, errors="coerce")
        if pd.isna(n):
            return None
        n = int(n)
        return n if 1 <= n <= 200 else None
    except (TypeError, ValueError):
        return None


def _parse_date(value: object) -> dt.date | None:
    ts = _to_datetime_dayfirst(value)
    if pd.isna(ts):
        return None
    return ts.date()


@dataclass(slots=True)
class RegisterLoad:
    licences: list[Licence]
    mapping: ColumnMapping
    stats: NormalisationStats
    snapshot_date: dt.date

    def report(self) -> str:
        return (
            f"{self.mapping.report()}\n"
            f"Parsed {len(self.licences)} licence records.\n"
            f"Normalisation: {self.stats.summary()}\n"
            f"Snapshot date: {self.snapshot_date.isoformat()}"
        )


_COMBINED_PERSONS_RE = re.compile(
    r"(\d+)\s*(?:people|persons?|occupants?)|^\s*(\d+)\s*$", re.IGNORECASE
)
_COMBINED_HOUSEHOLDS_RE = re.compile(r"(\d+)\s*households?", re.IGNORECASE)
_COMBINED_DATE_SPLIT_RE = re.compile(r"\s+(?:[-–—]|to)\s+", re.IGNORECASE)


def _expand_combined_register_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Split combined multi-field columns emitted by some council exports
    (e.g. Stockport's SI 2006/373 register, which packs start + expiry into
    ``'Commencement date of licence & duration of licence'`` as
    ``'14th November 2024 - 13th November 2029 - 5 years'`` and packs
    persons + households into ``'Max no of persons or households permitted
    to occupy HMO'`` as ``'5 People, 5 Households'``).

    Appends synthetic columns only when the combined column actually yields
    plausible values, leaving ``infer_columns`` to validate and score them
    through the normal pipeline.
    """
    extra: dict[str, pd.Series] = {}
    for col in df.columns:
        ch = _clean_header(col)
        tokens = set(ch.split())
        # Combined occupancy column: mentions both persons/people and households.
        if (
            tokens & {"person", "persons", "people", "occupant", "occupants"}
            and tokens & {"household", "households"}
        ):
            s = df[col].astype(str)
            persons = s.str.extract(_COMBINED_PERSONS_RE)
            persons_col = persons[0].fillna(persons[1]).fillna("")
            households_col = s.str.extract(_COMBINED_HOUSEHOLDS_RE)[0].fillna("")
            if (persons_col != "").sum() >= max(3, int(0.2 * len(df))):
                extra["Maximum number of persons"] = persons_col
            if (households_col != "").sum() >= max(3, int(0.2 * len(df))):
                extra["Maximum number of households"] = households_col

        # Combined date-range column: mentions commencement/start/date & duration/expiry.
        if (
            tokens & {"commencement", "start", "date", "issued", "effective"}
            and tokens & {"duration", "term", "expiry", "end", "period"}
        ):
            parts = df[col].astype(str).str.split(_COMBINED_DATE_SPLIT_RE, n=2, expand=True)
            if parts.shape[1] >= 2:
                issued_col = parts[0].fillna("").str.strip()
                expires_col = parts[1].fillna("").str.strip()
                if _date_plausible(issued_col)[0]:
                    extra["Licence start date"] = issued_col
                if _date_plausible(expires_col)[0]:
                    extra["Licence expiry date"] = expires_col

    if not extra:
        return df
    out = df.copy()
    for k, v in extra.items():
        if k not in out.columns:
            out[k] = v
    return out


def _detect_register_format(path: Path) -> str:
    """Detect whether ``path`` is a PDF, Excel workbook, or CSV.

    WhatDoTheyKnow occasionally appends ``.txt`` to binary Excel attachments
    (e.g. Stockport's ``HMO Public Register April 2026 redacted.xlsx.txt``
    starts with ``PK\\x03\\x04``). Checking the magic bytes first avoids feeding
    a ZIP container to ``pd.read_csv``.
    """
    try:
        with path.open("rb") as fh:
            magic = fh.read(4)
    except OSError:
        magic = b""
    if magic.startswith(b"%PDF"):
        return "pdf"
    if magic.startswith((b"PK\x03\x04", b"\xd0\xcf\x11\xe0")):
        return "excel"
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return "pdf"
    if suffix in {".xlsx", ".xls"}:
        return "excel"
    return "csv"


def load_register(
    path: str | Path,
    council: str,
    snapshot_date: dt.date,
    *,
    expand_units: bool = True,
    default_scheme: SchemeType = SchemeType.UNKNOWN,
) -> RegisterLoad:
    """Load one council register CSV/XLSX/PDF into canonical licences.

    ``snapshot_date`` is the date this export was taken from the council, not
    the date of any row within it. It is required rather than defaulted
    because it is the thing that lets downstream code refuse to assert
    absence of a licence for a listing seen after the register was pulled -
    see :func:`landlord_radar.linkage.absence_posterior`.
    """
    path = Path(path)
    fmt = _detect_register_format(path)
    if fmt == "pdf":
        # A PDF has no schema to fall back on, so column inference and its
        # plausibility checks below are doing more work than usual - see
        # pdf_tables.py for how the table is reconstructed from word
        # positions in the first place.
        df = extract_table(path).frame
    elif fmt == "excel":
        # keep_default_na=False matters as much here as for the CSV branch:
        # without it, a blank cell becomes float NaN, and str(NaN) == "nan" -
        # a non-empty string that survives every `.strip() or None` guard
        # below and ends up stored as the literal text "nan".
        # Pass an open binary handle when the filename does not end in .xlsx/.xls
        # (e.g. WDTK's .xlsx.txt attachments) so openpyxl does not reject the suffix.
        if path.suffix.lower() in {".xlsx", ".xls"}:
            df = pd.read_excel(path, dtype=str, keep_default_na=False)
        else:
            with path.open("rb") as fh:
                df = pd.read_excel(fh, dtype=str, keep_default_na=False)
    else:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding_errors="replace")
    df.columns = [str(c).strip() for c in df.columns]
    df = _expand_combined_register_columns(df)

    mapping = infer_columns(df)
    if "address" not in mapping.mapping:
        raise ValueError(
            f"No address column identified in {path.name}. Columns: {list(df.columns)}"
        )

    m = mapping.mapping
    stats = NormalisationStats()
    licences: list[Licence] = []

    # Block licences reuse one reference across every flat they cover (e.g.
    # Nottingham's "BL01" for a whole building). The store keys on
    # (council, licence_id), so without a per-row suffix all but one flat
    # silently collapsed into a single row.
    repeated_ids: set[str] = set()
    if "licence_id" in m:
        id_counts = df[m["licence_id"]].astype(str).str.strip().value_counts()
        repeated_ids = set(id_counts[(id_counts > 1) & (id_counts.index != "")].index)

    for i, row in df.iterrows():
        raw_addr = str(row[m["address"]] or "").strip()
        if not raw_addr:
            continue
        pc_hint = str(row[m["postcode"]]) if "postcode" in m else None
        addr = normalise_address(raw_addr, postcode_hint=pc_hint)
        stats.observe(addr)

        lid = (
            str(row[m["licence_id"]]).strip()
            if "licence_id" in m and str(row[m["licence_id"]]).strip()
            else f"{council}-{i}"
        )
        if lid in repeated_ids:
            lid = f"{lid}@{i}"
        scheme = _parse_scheme(row[m["scheme"]]) if "scheme" in m else default_scheme
        if scheme is SchemeType.UNKNOWN:
            scheme = default_scheme

        addrs = expand_unit_ranges(addr) if expand_units else [addr]
        if len(addrs) > 1:
            stats.expanded_units += len(addrs)

        for j, a in enumerate(addrs):
            licences.append(
                Licence(
                    licence_id=lid if len(addrs) == 1 else f"{lid}#{j + 1}",
                    council=council,
                    address=a,
                    scheme=scheme,
                    max_persons=_parse_int(row[m["max_persons"]]) if "max_persons" in m else None,
                    max_households=_parse_int(row[m["max_households"]]) if "max_households" in m else None,
                    licensed_rooms=_parse_int(row[m["licensed_rooms"]]) if "licensed_rooms" in m else None,
                    issued=_parse_date(row[m["issued"]]) if "issued" in m else None,
                    expires=_parse_date(row[m["expires"]]) if "expires" in m else None,
                    licence_holder=str(row[m["licence_holder"]]).strip() or None
                    if "licence_holder" in m
                    else None,
                    status=str(row[m["status"]]).strip() or None if "status" in m else None,
                    source_row={},
                )
            )

    return RegisterLoad(
        licences=licences, mapping=mapping, stats=stats, snapshot_date=snapshot_date
    )


@dataclass(slots=True)
class ManifestEntry:
    council: str
    source_path: Path
    load: RegisterLoad


def load_registers_from_manifest(
    manifest_path: str | Path, *, data_dir: str | Path | None = None
) -> list[ManifestEntry]:
    """Load every register named in a registers_manifest.yaml (see
    data/registers_manifest.yaml). Kept out of individual scripts so the
    council/snapshot-date list has one home instead of being copied between
    scripts/validate_real_registers.py and scripts/run_openrent_pipeline.py.
    """
    manifest_path = Path(manifest_path)
    base = Path(data_dir) if data_dir is not None else manifest_path.parent
    raw = yaml.safe_load(manifest_path.read_text()) or {}

    out: list[ManifestEntry] = []
    for row in raw.get("registers", []):
        path = base / row["path"]
        snapshot = (
            dt.date.fromisoformat(row["snapshot_date"])
            if row.get("snapshot_date")
            else dt.date.fromtimestamp(path.stat().st_mtime)
        )
        load = load_register(path, council=row["council"], snapshot_date=snapshot)
        out.append(ManifestEntry(council=row["council"], source_path=path, load=load))
    return out
