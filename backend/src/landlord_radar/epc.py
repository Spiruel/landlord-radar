"""Load Energy Performance Certificate (EPC) bulk CSV exports into EpcRecord.

Feeds triage.check_room_count_inflation, which is otherwise dormant on real
data - it needs an EpcRecord.habitable_rooms to compare against a listing's
advertised bedroom count, and nothing in this codebase supplies one yet.

STATUS: the fetch side is unverified and deliberately not built here - see
below. The parse side reuses ingest.infer_columns (the same column-
inference-plus-plausibility engine council registers already go through)
against header hints that are informed but NOT verified against a real
downloaded file this session. Correct HEADER_HINTS below against a real
EPC bulk CSV before trusting output from this module - the plausibility
checks are what make that safe to attempt rather than something that
silently mismaps: infer_columns only accepts a candidate column if its
actual values look right for the field, not just if the header text
matches, and self-diagnoses a rejection reason when nothing does.

Why bulk CSV rather than the live API, and why nothing here fetches
anything: the EPC API migrated wholesale from epc.opendatacommunities.org
to api.get-energy-performance-data.communities.gov.uk during 2026 (the old
domain now 301s everywhere). Researched 2026-09-07 against that new
service's own documentation: confirmed response fields on its domestic
search endpoint are certificateNumber, uprn, addressLine1-4, postTown,
postcode, currentEnergyEfficiencyBand and registrationDate (camelCase,
Bearer-token authenticated, 6000 req/5min rate limit) - but total floor
area, property type, built form, habitable room count and tenure, the
fields this module actually needs, were NOT confirmed: the full response-
fields/OpenAPI schema page required an authenticated developer account to
reach. Per this project's own rule (silence beats a guess - see
schemes.yaml, propertydata.py), no code here assumes those fields exist
under any particular name on that API, and no live call is made.

The bulk CSV download (also served from get-energy-performance-data.
communities.gov.uk, per local authority area) uses EPC's long-standing
classic column convention (SCREAMING_SNAKE_CASE headers: LMK_KEY, UPRN,
TOTAL_FLOOR_AREA, NUMBER_HABITABLE_ROOMS, BUILT_FORM, PROPERTY_TYPE,
TENURE, CURRENT_ENERGY_RATING, LODGEMENT_DATE, ADDRESS1-3, POSTCODE) that
has been publicly documented for years - but that convention was an
informed assumption, not independently re-verified against a real
downloaded file this session either, since none was obtained. Download one
yourself (get-energy-performance-data.communities.gov.uk's homepage links
bulk downloads by local authority) and pass its path to load_epc_csv;
this module never fetches one for you.
"""

from __future__ import annotations

import contextlib
import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from .ingest import ColumnMapping, _clean_header, infer_columns
from .normalise import NormalisationStats, normalise_address
from .schema import EpcRecord

# Same outward-code pattern normalise.parse_postcode uses
# ([A-Z]{1,2}[0-9][A-Z0-9]?), applied here via DuckDB's regexp_extract
# instead of per-row Python - see load_epc_csv's postcode_outward docstring
# for why. The trailing ([0-9][A-Z]{2})$ anchors the inward code so the
# engine finds the correct outward/inward split on a no-space postcode
# ("LS61AA") instead of greedily over-consuming the inward code's leading
# digit into the outward group's optional trailing character (verified:
# without this anchor, "LS6 1AA" concatenated to "LS61AA" wrongly extracts
# "LS61", not "LS6").
_OUTWARD_SQL_PATTERN = r"^([A-Z]{1,2}[0-9][A-Z0-9]?)([0-9][A-Z]{2})$"

HEADER_HINTS: dict[str, list[str]] = {
    "lmk_key": [
        "lmk key", "certificate reference", "certificate number",
        "unique certificate identifier", "epc reference",
    ],
    "uprn": ["uprn", "unique property reference number"],
    # "address1" deliberately left out: the real EPC bulk CSV (verified
    # 2026-09-07 against a real download) has both a combined "address"
    # column and separate address1/2/3 ones, and address1 alone is a much
    # weaker match string ("Flat 29" vs "Flat 29, Pavilion Lodge, 10
    # Edgbaston Drive"). Both "address1" and a hint literally named
    # "address1" would score a tied 100 against WRatio, and the tie-break
    # (stable sort over column order) picked address1 first, which is the
    # wrong way round - keeping only "address"/"full address" here means
    # the real "address" column wins outright on files that have both, and
    # "address1" still matches these hints well enough (via fuzzy overlap)
    # to be picked on a file that only has that.
    "address": ["address", "full address"],
    "postcode": ["postcode", "post code"],
    "current_band": [
        "current energy rating", "current energy efficiency band",
        "current energy band", "energy rating",
    ],
    "habitable_rooms": [
        "number habitable rooms", "habitable rooms", "number of habitable rooms",
    ],
    "total_floor_area": ["total floor area", "floor area"],
    "property_type": ["property type"],
    "built_form": ["built form"],
    # "inspection date"/"registration date" deliberately left out: the real
    # EPC bulk CSV (verified 2026-09-07) has a separate, genuinely
    # different "inspection_date" column alongside "lodgement_date" - both
    # tied at 100 against the old hint list, and the wrong one won on the
    # same stable-sort tie-break as "address" above. "lodgement date" alone
    # still fuzzy-matches an "inspection_date"-only file's column well
    # enough to be picked there, same reasoning as "address" above.
    "lodgement_date": ["lodgement date", "date lodged"],
    "tenure": ["tenure"],
}

REQUIRED_TOKENS: dict[str, tuple[str, ...]] = {
    "lmk_key": ("lmk", "certificate", "reference", "epc"),
    "uprn": ("uprn",),
    "habitable_rooms": ("habitable", "rooms"),
    "total_floor_area": ("floor", "area"),
    "built_form": ("built", "form"),
    "postcode": ("postcode", "post"),
    "current_band": ("energy", "rating", "band"),
    "lodgement_date": ("lodgement", "inspection", "registration", "date"),
    "tenure": ("tenure",),
    "property_type": ("property", "type"),
}

_NUMERIC_FIELDS = {
    "habitable_rooms": (1, 20),
    "total_floor_area": (10, 2000),
}
_DATE_FIELDS = {"lodgement_date"}
_ID_FIELDS = {"lmk_key"}


@dataclass(slots=True)
class EpcLoad:
    records: list[EpcRecord]
    mapping: ColumnMapping
    stats: NormalisationStats

    def report(self) -> str:
        return (
            f"{self.mapping.report()}\n"
            f"Parsed {len(self.records)} EPC record(s).\n"
            f"Normalisation: {self.stats.summary()}"
        )


def _parse_int(value: object, lo: int, hi: int) -> int | None:
    if pd.isna(value):
        return None
    try:
        n = int(float(value))
        return n if lo <= n <= hi else None
    except (TypeError, ValueError):
        return None


def _parse_float(value: object) -> float | None:
    if pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_date(value: object) -> dt.date | None:
    if pd.isna(value):
        return None
    if isinstance(value, dt.date):
        return value
    s = str(value).strip()
    if not s:
        return None
    if len(s) >= 10 and s[4] == '-' and s[7] == '-':
        try:
            return dt.date.fromisoformat(s[:10])
        except ValueError:
            pass
    ts = pd.to_datetime(s, errors="coerce", dayfirst=True)
    return None if pd.isna(ts) else ts.date()


def _str_or_none(value: object) -> str | None:
    """`str(value).strip() or None` looks right but isn't: a blank cell
    read via DuckDB's read_csv, once passed through .df() to pandas,
    comes back as float NaN (not None) on at least this pandas/DuckDB
    combination - verified against a real blank CSV field, not assumed -
    and str(nan) == "nan", a non-empty string that survives every
    `.strip() or None` guard. Same failure mode hit (and fixed) in
    openrent.py and store.py; pd.isna() catches it regardless of dtype."""
    if pd.isna(value):
        return None
    s = str(value).strip()
    return s or None


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _find_column_by_tokens(columns: list[str], tokens: tuple[str, ...]) -> str | None:
    for col in columns:
        if any(tok in _clean_header(col).split() for tok in tokens):
            return col
    return None


def load_epc_csv(
    path: str | Path,
    *,
    min_score: float = 70.0,
    postcode_outward: set[str] | None = None,
    show_progress: bool = False,
) -> EpcLoad:
    """Load an EPC bulk CSV export into EpcRecord.

    ``min_score`` defaults lower than ingest.load_register's (78): the
    header hints here are unverified (see module docstring), and a
    stricter threshold would silently drop a field whose real header text
    turns out to differ slightly from the guess. It's the plausibility
    checks below, not the score threshold, that keep a wrong guess from
    being accepted - call load(...).report() and read it before trusting
    the output, the same as ingest.load_register's own docstring advises.

    ``postcode_outward``, if given, filters at the DuckDB CSV-scan level
    before a single row is materialized into pandas or Python - this is
    what makes loading practical against the full national domestic EPC
    dataset (tens of millions of rows) rather than one local authority's
    export: a given pipeline run only ever needs the few hundred postcode
    areas its loaded registers or listings actually touch. If no column
    looks like a postcode, or postcode_outward is None, the whole file is
    read - correct either way, just slower. The filter is a fast, cheap
    net, not the source of truth for which rows are relevant: a
    postcode-shaped column that fails the plausibility check further down
    is still rejected exactly as before, this only decides what gets
    handed to pandas in the first place.

    Raises ValueError if no identifier or address column is found at all -
    without those nothing downstream is usable regardless of what else
    parsed.
    """
    path = Path(path)
    conn = duckdb.connect(":memory:")

    # Same streaming, sample-then-fetchmany design as load_epc_directory
    # (see its own docstring) - DuckDB filters and infer_columns' plausibility
    # checks run against a query, not a fully materialized pandas DataFrame,
    # so a run against the full national dataset (tens of millions of rows)
    # never has to hold more than one 100k-row chunk in memory at a time.
    pc_col = None
    if postcode_outward:
        cols_rel = conn.query(f"SELECT * FROM read_csv('{path}', all_varchar=True) LIMIT 0")
        pc_col = _find_column_by_tokens(list(cols_rel.columns), ("postcode", "post"))

    query = f"SELECT * FROM read_csv('{path}', all_varchar=True)"
    where_clause = ""
    if postcode_outward and pc_col is not None:
        quoted = _quote_ident(pc_col)
        expr = f"regexp_extract(upper(replace({quoted}, ' ', '')), '{_OUTWARD_SQL_PATTERN}', 1)"
        placeholders = ", ".join(f"'{code.upper()}'" for code in postcode_outward)
        where_clause = f" WHERE {expr} IN ({placeholders})"

    filtered_query = f"SELECT * FROM ({query}) {where_clause}"
    return _build_epc_load_from_duckdb(
        conn, filtered_query, min_score=min_score, source_label=path.name, show_progress=show_progress,
        unfiltered_query=query if where_clause else None,
    )


def _epc_load_progress(source_label: str) -> Progress:
    """A rich progress bar with a real percentage and ETA - see
    _build_epc_load_from_duckdb's own comment on why counting rows first
    is affordable (a native DuckDB aggregate, not another pass through the
    expensive per-row Python loop). Replaces the old fixed "every 500,000
    rows" print - a plain count with no denominator can't say how much is
    left or when it'll finish, which is the whole point of a progress bar
    against a run that can take several minutes on the full national
    dataset.
    """
    return Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TextColumn("ETA"),
        TimeRemainingColumn(),
    )


def _build_epc_load_from_duckdb(
    conn: duckdb.DuckDBPyConnection,
    query: str,
    *,
    min_score: float,
    source_label: str,
    show_progress: bool = False,
    unfiltered_query: str | None = None,
) -> EpcLoad:
    sample_df = conn.query(f"SELECT * FROM ({query}) LIMIT 1000").df()
    sample_df.columns = [str(c).strip() for c in sample_df.columns]
    empty_filtered = sample_df.empty and unfiltered_query is not None
    if empty_filtered:
        sample_df = conn.query(f"SELECT * FROM ({unfiltered_query}) LIMIT 200").df()
        sample_df.columns = [str(c).strip() for c in sample_df.columns]

    mapping = infer_columns(
        sample_df,
        min_score=min_score,
        header_hints=HEADER_HINTS,
        required_tokens=REQUIRED_TOKENS,
        numeric_fields=_NUMERIC_FIELDS,
        date_fields=_DATE_FIELDS,
        id_fields=_ID_FIELDS,
    )
    if "lmk_key" not in mapping.mapping:
        raise ValueError(f"No certificate identifier column found in {source_label}:\n{mapping.report()}")
    if "address" not in mapping.mapping:
        raise ValueError(f"No address column found in {source_label}:\n{mapping.report()}")
    if empty_filtered:
        return EpcLoad(records=[], mapping=mapping, stats=NormalisationStats())

    m = mapping.mapping
    stats = NormalisationStats()
    records: list[EpcRecord] = []

    # State for streaming UPRN deduplication
    seen_uprns: dict[str, tuple[int, dt.date | None]] = {}

    rel = conn.query(query)
    col_names = [str(c).strip() for c in rel.columns]
    col_idx = {k: col_names.index(v) for k, v in m.items()}

    # A real percentage/ETA needs a real total, not a guess - and DuckDB
    # can count matching rows fast (a native, vectorized aggregate; the
    # per-row cost that actually dominates this function's wall-clock time
    # is the Python loop below - normalise_address, EpcRecord construction
    # - not the SQL scan itself, so counting first adds only a few seconds
    # even against the full national dataset, not a second full pass at
    # this function's own cost). Skipped entirely when show_progress is
    # False, so the default (library, non-interactive) path never pays it.
    progress_cm = _epc_load_progress(source_label) if show_progress else contextlib.nullcontext(None)
    with progress_cm as progress:
        task_id = None
        if progress is not None:
            total = conn.execute(f"SELECT count(*) FROM ({query})").fetchone()[0]
            task_id = progress.add_task(f"Parsing {source_label}", total=total)

        n_processed = 0
        while True:
            chunk = rel.fetchmany(100000)
            if not chunk:
                break
            for row in chunk:
                n_processed += 1

                raw_addr_val = row[col_idx["address"]]
                raw_addr = _str_or_none(raw_addr_val)
                if not raw_addr:
                    continue

                uprn = _str_or_none(row[col_idx["uprn"]]) if "uprn" in col_idx else None
                lodgement_date = _parse_date(row[col_idx["lodgement_date"]]) if "lodgement_date" in col_idx else None

                pc_hint = None
                if "postcode" in col_idx:
                    pc_hint = _str_or_none(row[col_idx["postcode"]])

                addr = normalise_address(raw_addr, postcode_hint=pc_hint)

                rec = EpcRecord(
                    lmk_key=str(row[col_idx["lmk_key"]]).strip(),
                    uprn=uprn,
                    address=addr,
                    current_band=(
                        _str_or_none(row[col_idx["current_band"]]).upper()
                        if "current_band" in col_idx and _str_or_none(row[col_idx["current_band"]])
                        else None
                    ),
                    habitable_rooms=(
                        _parse_int(row[col_idx["habitable_rooms"]], 1, 20) if "habitable_rooms" in col_idx else None
                    ),
                    total_floor_area=(
                        _parse_float(row[col_idx["total_floor_area"]]) if "total_floor_area" in col_idx else None
                    ),
                    property_type=_str_or_none(row[col_idx["property_type"]]) if "property_type" in col_idx else None,
                    built_form=_str_or_none(row[col_idx["built_form"]]) if "built_form" in col_idx else None,
                    lodgement_date=lodgement_date,
                    tenure=_str_or_none(row[col_idx["tenure"]]) if "tenure" in col_idx else None,
                )

                if uprn:
                    if uprn in seen_uprns:
                        old_idx, old_date = seen_uprns[uprn]
                        if lodgement_date and (not old_date or lodgement_date > old_date):
                            seen_uprns[uprn] = (old_idx, lodgement_date)
                            records[old_idx] = rec
                        continue
                    else:
                        seen_uprns[uprn] = (len(records), lodgement_date)

                stats.observe(addr)
                records.append(rec)

            if task_id is not None:
                progress.update(task_id, completed=n_processed)

    return EpcLoad(records=records, mapping=mapping, stats=stats)


def load_epc_directory(
    dir_path: str | Path,
    *,
    pattern: str = "certificates-*.csv",
    min_score: float = 70.0,
    postcode_outward: set[str] | None = None,
    show_progress: bool = False,
) -> EpcLoad:
    """Load every yearly EPC bulk CSV in a directory (the real download -
    verified 2026-09-07 - splits into one certificates-YYYY.csv per year,
    2008 to the current year, rather than one combined file) via a single
    streaming DuckDB query (glob + union_by_name), never materializing a
    full pandas DataFrame - see _build_epc_load_from_duckdb.

    The same physical property gets re-certified over the years; deduped
    by UPRN, most-recently-lodged wins (see _build_epc_load_from_duckdb's
    streaming dedup) - real national data has ~19 years of history for
    whatever few dozen postcode areas a typical run touches, so this is
    where most of the wall-clock time goes.
    """
    dir_path = Path(dir_path)
    paths = sorted(dir_path.glob(pattern), reverse=True)
    if not paths:
        raise ValueError(f"No files matching {pattern!r} found in {dir_path}")

    conn = duckdb.connect(":memory:")
    glob_pattern = str(dir_path / pattern)

    cols_rel = conn.query(f"SELECT * FROM read_csv('{paths[0]}', all_varchar=True) LIMIT 0")
    columns = list(cols_rel.columns)

    pc_col = _find_column_by_tokens(columns, ("postcode", "post"))

    query = f"SELECT * FROM read_csv('{glob_pattern}', all_varchar=True, union_by_name=True)"
    
    where_clause = ""
    if postcode_outward and pc_col is not None:
        quoted_pc = _quote_ident(pc_col)
        expr = f"regexp_extract(upper(replace({quoted_pc}, ' ', '')), '{_OUTWARD_SQL_PATTERN}', 1)"
        placeholders = ", ".join(f"'{code.upper()}'" for code in postcode_outward)
        where_clause = f" WHERE {expr} IN ({placeholders})"

    filtered_query = f"SELECT * FROM ({query}) {where_clause}"

    return _build_epc_load_from_duckdb(
        conn, filtered_query, min_score=min_score, source_label=f"{len(paths)} file(s) in {dir_path}",
        show_progress=show_progress,
        unfiltered_query=query if where_clause else None,
    )


def index_by_uprn(records: list[EpcRecord]) -> dict[str, EpcRecord]:
    """UPRN is the only join key EPC address data can legally be republished
    against (see EpcRecord's own docstring) - use this, not address text
    matching, wherever a real UPRN is available on both sides.

    A property is re-certified roughly every 10 years, and the local cache
    (store.upsert_epc_records) keys on lmk_key, not uprn, so it accumulates
    every certificate a UPRN has ever had rather than replacing old ones -
    verified this session against real data: UPRN 32145495 (80 Sycamore
    Road, B66) carries both a dateless band-F certificate and a band-E one
    lodged 2024-11-20. A plain {r.uprn: r for r in records} silently picks
    whichever happens to come last in ``records``' own (unordered, DB-fetch-
    dependent) iteration order - non-deterministic, and verified to have
    actually flagged the stale F-band certificate in a real triage run
    despite the better, newer E-band one being in the very same local
    cache the whole time. Sorting by lodgement_date first (None sorts as
    "oldest possible" via the datetime.min fallback, so a dateless record
    only wins when it's the only one for that UPRN) makes "most recently
    lodged wins" deterministic and correct, independent of DB fetch order.
    """
    by_uprn: dict[str, EpcRecord] = {}
    for record in sorted(records, key=lambda r: r.lodgement_date or dt.date.min):
        if record.uprn:
            by_uprn[record.uprn] = record
    return by_uprn


def build_epc_index(records: list[EpcRecord]) -> tuple[AddressIndex, dict[str, EpcRecord]]:
    """Build an address-matchable index over EPC records, for matching a
    Listing (whose address is free text, not a UPRN - OpenRent doesn't
    expose one) to the EPC record for the same property.

    Uses AddressIndex - the same blocking-and-scoring core LicenceIndex is
    built on (see linkage.py) - rather than duplicating it, since matching
    a listing's address against a set of (id, CanonAddress) pairs is
    exactly the same problem whether the id is a licence_id or an
    lmk_key. Returns the index plus an lmk_key -> EpcRecord lookup, since
    AddressIndex.match() only returns scored keys, not the records
    themselves - mirrors how ingest/triage look up a matched licence_id
    against a separate `licences: dict[str, Licence]`.
    """
    from .linkage import AddressIndex

    index = AddressIndex()
    by_key: dict[str, EpcRecord] = {}
    for record in records:
        index.add(record.lmk_key, record.address)
        by_key[record.lmk_key] = record
    return index, by_key


def best_match(
    index: AddressIndex, by_key: dict[str, EpcRecord], addr, *, min_posterior: float = 0.5
) -> EpcRecord | None:
    """The single best-matching EPC record for an address, or None if
    nothing clears ``min_posterior`` - the same "confident match" threshold
    used elsewhere in this codebase (e.g. triage_listing's licensed_match
    check), so an EPC match is held to the same evidentiary bar as a
    licence match before it's trusted enough to feed
    check_room_count_inflation.
    """
    matches = index.match(addr, min_posterior=min_posterior)
    if not matches or matches[0].posterior < min_posterior:
        return None
    return by_key.get(matches[0].licence_id)


@dataclass(slots=True)
class EpcStreetMatch:
    """Aggregate EPC context for a listing whose address can't be pinned to
    a single building - the same situation absence_posterior's
    is_street_level_only branch and triage.street_level_discrepancy_flags
    handle for licence data (see AddressIndex.street_records), applied to
    EPC data instead. Real motivation: 0/1088 real OpenRent listings this
    session carried a house number at all, so best_match() (which needs a
    confident single-building posterior) returns None for essentially
    every one of them - this is what's still usable when it does.

    Never a substitute for best_match(): every field here is a fact about
    the street's certified housing stock as a whole, not a claim about
    which candidate (if any) is this listing's actual building.
    """

    candidate_count: int
    habitable_rooms: list[int]  # only candidates with a known room count, ascending
    max_habitable_rooms: int | None
    current_bands: list[str]  # only candidates with a known band, no particular order
    reasoning: str

    @property
    def all_bands_meet_mees_floor(self) -> bool:
        """True only when every candidate with a known band is F or G - the
        one MEES claim that holds regardless of which candidate the listing
        actually is (mirrors max_habitable_rooms's "exceeds every
        candidate" reasoning for room-count inflation). False whenever
        there's no band data at all, deliberately: an aggregate claim needs
        something to aggregate over, not just an absence of counter-
        evidence - see triage.check_mees_street_level.
        """
        if not self.current_bands:
            return False
        return all(b[:1].upper() in {"F", "G"} for b in self.current_bands)


def street_level_epc_context(
    index: AddressIndex, by_key: dict[str, EpcRecord], addr,
) -> EpcStreetMatch | None:
    """EPC records on the same street as ``addr``, with no address-number
    resolution attempted - a distribution across candidates, not a match.

    Returns None when the street has no EPC-indexed record at all, which is
    itself meaningful (distinguishing "checked, nothing here" from "never
    checked" is the caller's job, the same as LicenceIndex.covered_postcode_
    outward does for licences - see index.covered_postcode_outward if the
    caller needs that distinction).
    """
    keys = index.street_records(addr)
    if not keys:
        return None
    records = [by_key[k] for k in keys if k in by_key]
    if not records:
        return None
    rooms = sorted(r.habitable_rooms for r in records if r.habitable_rooms is not None)
    bands = [r.current_band for r in records if r.current_band]
    n = len(records)
    return EpcStreetMatch(
        candidate_count=n,
        habitable_rooms=rooms,
        max_habitable_rooms=rooms[-1] if rooms else None,
        current_bands=bands,
        reasoning=(
            f"{n} EPC-certified propert{'y' if n == 1 else 'ies'} found on this "
            "street; no house number on the listing to identify which one (if "
            "any) it is, so this is a distribution across all of them, not a "
            "specific-property match."
        ),
    )
