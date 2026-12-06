"""DuckDB-backed persistence for registers, listings, and triage flags.

Why DuckDB and not a plain in-memory run: this pipeline is single-process,
single-machine, batch-oriented and analytical (README's own cost
constraint - "the whole pipeline runs on a laptop") - exactly DuckDB's
sweet spot. It gives real SQL over a local file with no server to run,
reads/writes the same pandas DataFrames ingest.py already produces, and is
fast at the aggregate queries this module exists to answer ("which
licences have lapsed", "who holds the most licences", "what's in the
review queue"). It would be the wrong tool for concurrent multi-writer
access or row-level OLTP updates from several processes at once - this
project has neither.

Five tables:

- ``registers``: one row per register load (council, snapshot_date,
  source path) - provenance, and the source of truth for
  landlord_radar.linkage.absence_posterior's staleness gate.
- ``licences``: current licences, keyed on (council, licence_id). A
  re-load of the same register upserts rather than duplicates.
- ``listings``: an append-only *observation history*, keyed on
  (listing_id, seen) - the same listing scraped on different dates is
  multiple rows on purpose (backlog item 4: "the history is also evidence
  in its own right"), not overwritten.
- ``flags``: an append-only log of every triage_listing() run's output,
  timestamped per run rather than upserted, so a flag's confidence
  changing between runs is visible rather than silently overwritten.
- ``epc_records``: a precomputed cache of epc.py's EpcRecord, keyed on
  lmk_key. CanonAddress is flattened to columns here too, so a later read
  (load_epc_index) never re-runs normalise_address on the same address
  text - that per-row Python call, not the DuckDB CSV scan, is where the
  real national EPC dataset's wall-clock time actually goes (see epc.py's
  load_epc_directory docstring). Populate it once with upsert_epc_records
  (typically via --epc-csv on scripts/run_openrent_pipeline.py) and every
  later run reads straight from here, no CSV re-parse needed.

CanonAddress and Tenure/SchemeType are flattened to plain columns rather
than stored as nested/enum types, so the common filters (postcode, street,
council) are ordinary SQL rather than needing DuckDB's struct syntax.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import duckdb
import pandas as pd
import yaml

from .ingest import RegisterLoad
from .linkage import AddressIndex, LicenceIndex
from .normalise import CanonAddress
from .schema import EpcRecord, Licence, Listing
from .triage import TriageResult

_SCHEMA = """
CREATE TABLE IF NOT EXISTS registers (
    council TEXT NOT NULL,
    snapshot_date DATE NOT NULL,
    source_path TEXT,
    n_licences INTEGER,
    loaded_at TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (council, snapshot_date)
);

CREATE TABLE IF NOT EXISTS licences (
    council TEXT NOT NULL,
    licence_id TEXT NOT NULL,
    street_key TEXT,
    primary_number INTEGER,
    number_suffix TEXT,
    sub_building TEXT,
    postcode_outward TEXT,
    postcode_inward TEXT,
    building_name TEXT,
    address_raw TEXT,
    scheme TEXT,
    max_persons INTEGER,
    max_households INTEGER,
    licensed_rooms INTEGER,
    issued DATE,
    expires DATE,
    licence_holder TEXT,
    status TEXT,
    uprn TEXT,
    snapshot_date DATE NOT NULL,
    loaded_at TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (council, licence_id)
);

CREATE TABLE IF NOT EXISTS listings (
    listing_id TEXT NOT NULL,
    seen DATE NOT NULL,
    source TEXT,
    street_key TEXT,
    primary_number INTEGER,
    number_suffix TEXT,
    sub_building TEXT,
    postcode_outward TEXT,
    postcode_inward TEXT,
    building_name TEXT,
    address_raw TEXT,
    bedrooms INTEGER,
    max_tenants INTEGER,
    tenure TEXT,
    rent_pcm DOUBLE,
    deposit DOUBLE,
    property_type TEXT,
    epc_band TEXT,
    description TEXT,
    agent TEXT,
    agent_phone TEXT,
    url TEXT,
    landlord_id TEXT,
    lat DOUBLE,
    lng DOUBLE,
    raw_html_sha256 TEXT,
    loaded_at TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (listing_id, seen)
);

CREATE TABLE IF NOT EXISTS epc_records (
    lmk_key TEXT PRIMARY KEY,
    uprn TEXT,
    street_key TEXT,
    primary_number INTEGER,
    number_suffix TEXT,
    sub_building TEXT,
    postcode_outward TEXT,
    postcode_inward TEXT,
    building_name TEXT,
    address_raw TEXT,
    current_band TEXT,
    habitable_rooms INTEGER,
    total_floor_area DOUBLE,
    property_type TEXT,
    built_form TEXT,
    lodgement_date DATE,
    tenure TEXT,
    loaded_at TIMESTAMP DEFAULT current_timestamp
);

CREATE TABLE IF NOT EXISTS epc_scanned_outwards (
    postcode_outward TEXT PRIMARY KEY,
    n_records INTEGER,
    scanned_at TIMESTAMP DEFAULT current_timestamp
);

-- OS Open UPRN points (uprn.load_uprn_csv's output), cached the same way
-- epc_records caches epc.load_epc_csv's - reference data with a natural
-- key, so a run only ever re-scans the real ~41.6M-row/~2.3GB national CSV
-- when --uprn-csv is actually passed (see run_openrent_pipeline.py); every
-- later run reads this table instead. See store.load_uprn_index for the
-- read side and uprn.UprnIndex for what it's used for.
CREATE TABLE IF NOT EXISTS uprn_points (
    uprn TEXT PRIMARY KEY,
    easting DOUBLE,
    northing DOUBLE,
    lat DOUBLE,
    lng DOUBLE,
    loaded_at TIMESTAMP DEFAULT current_timestamp
);

-- PRS Exemptions Register records (exemptions.fetch_exemptions's output),
-- cached the same way epc_records/uprn_points are - raw, address-text
-- only (the register carries no UPRN of its own - see exemptions.py's
-- module docstring), so a run only re-fetches from the live API when
-- --fetch-exemptions is actually passed. Resolution to a UPRN (exemptions.
-- resolve_to_uprn) is NOT cached here - it depends on whichever EPC data
-- happens to be loaded in a given run, so it's recomputed fresh each time
-- rather than risking a stale join.
CREATE TABLE IF NOT EXISTS exemptions (
    exemption_id TEXT PRIMARY KEY,
    reference TEXT,
    street_key TEXT,
    primary_number INTEGER,
    number_suffix TEXT,
    sub_building TEXT,
    postcode_outward TEXT,
    postcode_inward TEXT,
    building_name TEXT,
    address_raw TEXT,
    landlord_name TEXT,
    registered_date DATE,
    loaded_at TIMESTAMP DEFAULT current_timestamp
);

-- Which postcode-outward areas have already been fetched from the live
-- PRS Exemptions Register API, and when - so --fetch-exemptions doesn't
-- re-hit the live API for the same ~243 areas on every single run once
-- they're already cached. One row per area, not per exemption: an area
-- with zero registered exemptions still needs to be recorded as "checked,
-- found nothing" (see store.exemptions_needing_fetch's own docstring for
-- why - without this, a genuinely exemption-free postcode looks
-- indistinguishable from "never checked" and gets re-fetched forever).
CREATE TABLE IF NOT EXISTS exemption_fetches (
    postcode_outward TEXT PRIMARY KEY,
    fetched_at TIMESTAMP DEFAULT current_timestamp
);

-- councils.fetch_postcode_areas's output, cached the same way exemptions
-- is: a full postcode's resolved local authority and electoral ward (see
-- councils.py's module docstring - backlog item 3). Keyed on the FULL
-- postcode (not postcode_outward like exemptions/EPC pre-filtering),
-- because ward boundaries are finer-grained than an outward code - two
-- postcodes sharing an outward code can sit in different wards.
CREATE TABLE IF NOT EXISTS postcode_areas (
    postcode TEXT PRIMARY KEY,
    council TEXT NOT NULL,
    council_code TEXT,
    ward TEXT,
    ward_code TEXT,
    easting DOUBLE,
    northing DOUBLE,
    loaded_at TIMESTAMP DEFAULT current_timestamp
);

-- Which full postcodes have already been resolved via the live postcodes.io
-- lookup - so --resolve-councils doesn't re-hit the API for a postcode
-- that's already cached. Unlike exemption_fetches, there is no max-age
-- staleness window here (see postcode_areas_needing_fetch's docstring):
-- council/ward boundaries change only in rare, scheduled boundary reviews,
-- not the kind of thing worth re-checking every run the way a
-- self-certifying exemptions register is.
CREATE TABLE IF NOT EXISTS postcode_area_fetches (
    postcode TEXT PRIMARY KEY,
    fetched_at TIMESTAMP DEFAULT current_timestamp
);

-- epc_register.py's live find-energy-certificate.service.gov.uk search
-- results, cached per search (a full postcode, "pc:<postcode>", or a
-- street+town pair, "st:<street>|<town>" - see scripts/run_openrent_
-- pipeline.py's own search-key construction). One row per certificate
-- returned for that search - a street search can return many. Re-running
-- the same search_key (upsert_live_epc_results) replaces its whole row set
-- rather than accumulating, since a certificate that no longer appears
-- (superseded by a re-lodgement under a new reference) should stop being
-- cached, not linger as a false positive forever.
CREATE TABLE IF NOT EXISTS live_epc_results (
    search_key TEXT NOT NULL,
    certificate_url TEXT NOT NULL,
    address_raw TEXT,
    rating TEXT,
    valid_until DATE,
    expired BOOLEAN,
    checked_at TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (search_key, certificate_url)
);

-- Which search_keys have already been checked live, and when - so
-- --live-epc-check doesn't re-hit the live service (robots.txt-disallowed,
-- used only by explicit opt-in - see epc_register.py's module docstring)
-- for the same street/postcode on every run. Unlike postcode_areas (which
-- never expires), an EPC CAN newly appear for a street between runs, so
-- this keeps exemption_fetches' max-age-window shape rather than exemption_
-- fetches' actual bespoke reasoning.
CREATE TABLE IF NOT EXISTS live_epc_fetches (
    search_key TEXT PRIMARY KEY,
    fetched_at TIMESTAMP DEFAULT current_timestamp
);

CREATE SEQUENCE IF NOT EXISTS flags_id_seq START 1;
CREATE TABLE IF NOT EXISTS flags (
    id BIGINT PRIMARY KEY DEFAULT nextval('flags_id_seq'),
    run_id TEXT NOT NULL,
    run_at TIMESTAMP DEFAULT current_timestamp,
    listing_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    p_identity DOUBLE,
    p_breach DOUBLE,
    p_joint DOUBLE,
    severity TEXT,
    statute TEXT,
    evidence TEXT,
    matched_licence_id TEXT,
    needs_human BOOLEAN,
    stale_ground_truth BOOLEAN DEFAULT false,
    street_level_aggregate BOOLEAN DEFAULT false,
    geo_matched BOOLEAN DEFAULT false
);

-- Backlog item 9 (CLAUDE.md): a human reviewer's accept/reject decision on
-- one flag, plus WHY when rejected - not just accept/reject - so false
-- positives can be attributed to a stale register vs an address-parse
-- failure vs a bad household inference, rather than lumped into one
-- undifferentiated "wrong" count. Keyed on (listing_id, kind,
-- matched_licence_id), the same identity review_queue's own QUALIFY dedup
-- uses for "which flag is this", not on flags.id - a flag re-triaged in a
-- later run gets a new id every time even when nothing about it changed,
-- which would make every review orphan itself the moment the pipeline
-- re-runs. One listing/kind/licence combination can be reviewed more than
-- once (re-reviewed after a register update, corrected, etc) - see
-- store.review_outcomes for how repeat reviews of the same flag are
-- resolved (latest wins).
CREATE SEQUENCE IF NOT EXISTS reviews_id_seq START 1;
CREATE TABLE IF NOT EXISTS reviews (
    id BIGINT PRIMARY KEY DEFAULT nextval('reviews_id_seq'),
    listing_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    matched_licence_id TEXT,
    decision TEXT NOT NULL,
    reason_category TEXT,
    notes TEXT,
    reviewer TEXT,
    reviewed_at TIMESTAMP DEFAULT current_timestamp
);

-- WhatDoTheyKnow FOI request tracking (wdtk.py): records framed or submitted
-- Housing Act 2004 s.232 / SI 2006/373 reg 11 HMO register requests for
-- councils whose register is missing or older than the staleness threshold.
CREATE TABLE IF NOT EXISTS foi_requests (
    council TEXT PRIMARY KEY,
    authority_slug TEXT NOT NULL,
    request_title TEXT NOT NULL,
    request_body TEXT NOT NULL,
    prefilled_url TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'drafted',
    wdtk_request_slug TEXT,
    previous_snapshot_date DATE,
    created_at TIMESTAMP DEFAULT current_timestamp,
    updated_at TIMESTAMP DEFAULT current_timestamp
);

-- Backlog item 1 (CLAUDE.md): Splink probabilistic entity resolution clusters
-- across licence holders and OpenRent landlord/agent profiles (entity_resolution.py).
CREATE TABLE IF NOT EXISTS landlord_clusters (
    unique_id TEXT PRIMARY KEY,
    cluster_id TEXT NOT NULL,
    source_table TEXT NOT NULL,
    council TEXT,
    raw_name TEXT,
    clean_name TEXT,
    phone_digits TEXT,
    postcode_outward TEXT,
    n_properties INTEGER,
    updated_at TIMESTAMP DEFAULT current_timestamp
);

-- On-demand Street View & OpenRent frontage verification cache (streetview.py):
-- stores the scraped OpenRent Street View camera pose, Google Street View
-- panorama metadata + reverse-geocoded door number, ray-cast UPRN disambiguation,
-- and local vision model contrastive frontage similarity metrics.
CREATE TABLE IF NOT EXISTS streetview_verifications (
    listing_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    openrent_sv_lat DOUBLE,
    openrent_sv_lng DOUBLE,
    openrent_sv_heading DOUBLE,
    openrent_sv_pitch DOUBLE,
    panoid TEXT,
    sv_reverse_address TEXT,
    inferred_door_number INTEGER,
    ray_confirmed_uprn TEXT,
    ray_lateral_offset_m DOUBLE,
    ray_forward_dist_m DOUBLE,
    has_exterior_photo BOOLEAN,
    exterior_photo_url TEXT,
    exterior_confidence DOUBLE,
    target_similarity DOUBLE,
    contrast_panoid TEXT,
    contrast_address TEXT,
    contrast_similarity DOUBLE,
    contrast_margin DOUBLE,
    p_identity_before DOUBLE,
    p_identity_after DOUBLE,
    evidence_summary TEXT,
    verified_at TIMESTAMP DEFAULT current_timestamp
);
"""

# Controlled vocabulary for reviews.reason_category - deliberately closed
# rather than free text, so rejection_reason_breakdown can actually answer
# "how many false positives came from X" instead of fragmenting across
# however many ways a reviewer phrases the same underlying cause. Directly
# lifted from CLAUDE.md backlog item 9's own wording ("stale register
# versus address parse versus household inference").
REVIEW_DECISIONS = ("confirmed", "rejected")
REJECTION_REASON_CATEGORIES = (
    "stale_register",           # absence claim made past/near the snapshot date
    "address_parse_failure",    # street/number normalisation picked the wrong candidate
    "household_inference_wrong",  # infer_households guessed sharers where there were none, or vice versa
    "register_completeness_gap",  # the licence exists but this register export omitted it
    "other",
)


def _str_or_none(value: object) -> str | None:
    """`row["field"] or None` looks right but isn't: a NULL column comes
    back from fetchdf() as float NaN, and float('nan') is truthy in
    Python, so `nan or None` evaluates to nan - the exact same failure
    mode as openrent.py's, just via `or None` here instead of `.get()`.
    pd.isna() catches it regardless of column dtype; plain empty-string
    columns still fall through to None via the second check."""
    if value is None or pd.isna(value):
        return None
    return str(value) or None


def _to_date(value: object) -> dt.date | None:
    """DuckDB's fetchdf() returns DATE columns as pandas Timestamp (or NaT
    for NULL), not datetime.date - and Timestamp doesn't compare or min()
    against a plain date, which is exactly what LicenceIndex.snapshot_date
    and Licence.issued/expires need. fetchone() (used for scalar queries)
    already returns plain datetime.date and passes through unchanged."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, dt.date) and not isinstance(value, pd.Timestamp):
        return value
    return pd.Timestamp(value).date()


def _prep_for_itertuples(df: pd.DataFrame) -> pd.DataFrame:
    """One vectorized NaN -> None pass over the whole frame, not a
    pd.isna() call per field per row inside the loop - verified this
    session on the real store's 4.43M-row epc_records table: rebuilding
    that many rows via .iterrows() plus full pydantic validation on every
    EpcRecord/CanonAddress took ~104us/row (~7.7 minutes, and in practice
    longer - it never finished inside several minutes' worth of real
    attempts). Switching every read-back loop in this module to
    .itertuples() over a frame already NaN-cleaned once here, plus
    <Model>.model_construct() instead of the validating constructor (see
    load_epc_index/load_licence_index), measured at ~11us/row on the same
    real data - about 9x faster, with AddressIndex.add() itself (not
    object construction) as the new dominant cost.

    Skipping validation here is safe specifically because every value in
    this store's own tables was already validated once, when it was first
    constructed as a real EpcRecord/Licence/Exemption object and written
    by this same module's own upsert_* functions - re-validating on every
    read-back is redundant work against trusted output, not a safety net
    against untrusted input (which is what pydantic validation is actually
    for, and still runs in full on every genuinely external source -
    ingest.py's register parsing, openrent.py, epc.py's CSV loaders, none
    of which this change touches).
    """
    return df.astype(object).where(pd.notna(df), None)


# Additive schema changes for stores created before they existed.
# CREATE TABLE IF NOT EXISTS in _SCHEMA is a no-op against an already-created
# table, so a column added there is invisible to an existing .duckdb file
# without this. Each entry must be safe to re-run (IF NOT EXISTS) since it
# runs on every connect() regardless of whether it's already applied.
_MIGRATIONS = [
    "ALTER TABLE flags ADD COLUMN IF NOT EXISTS stale_ground_truth BOOLEAN DEFAULT false",
    "ALTER TABLE flags ADD COLUMN IF NOT EXISTS street_level_aggregate BOOLEAN DEFAULT false",
    "ALTER TABLE flags ADD COLUMN IF NOT EXISTS geo_matched BOOLEAN DEFAULT false",
    "ALTER TABLE listings ADD COLUMN IF NOT EXISTS landlord_id TEXT",
    "ALTER TABLE listings ADD COLUMN IF NOT EXISTS lat DOUBLE",
    "ALTER TABLE listings ADD COLUMN IF NOT EXISTS lng DOUBLE",
    "ALTER TABLE listings ADD COLUMN IF NOT EXISTS street_pin_m DOUBLE",
    "ALTER TABLE listings ADD COLUMN IF NOT EXISTS street_repaired_from TEXT",
    "ALTER TABLE listings ADD COLUMN IF NOT EXISTS raw_html_sha256 TEXT",
    "ALTER TABLE licences ADD COLUMN IF NOT EXISTS uprn TEXT",
    # Which Street View image matched ('pin_target' or 'street_sweep'), and what the
    # council register and EPC records say about the matched door.
    "ALTER TABLE streetview_verifications ADD COLUMN IF NOT EXISTS match_source TEXT",
    "ALTER TABLE streetview_verifications ADD COLUMN IF NOT EXISTS door_licensed BOOLEAN",
    "ALTER TABLE streetview_verifications ADD COLUMN IF NOT EXISTS door_epc_bands TEXT",
    # Vision probabilities over the candidate houses and the best run of next-door
    # houses (JSON, see streetview.candidate_cluster_summary).
    "ALTER TABLE streetview_verifications ADD COLUMN IF NOT EXISTS candidate_cluster TEXT",
]


def connect(path: str | Path = ":memory:") -> duckdb.DuckDBPyConnection:
    """Open (creating if needed) the store and ensure its schema exists."""
    conn = duckdb.connect(str(path))
    conn.execute(_SCHEMA)
    for migration in _MIGRATIONS:
        conn.execute(migration)
    return conn


def _address_row(addr: CanonAddress) -> dict:
    return {
        "street_key": addr.street_key,
        "primary_number": addr.primary_number,
        "number_suffix": addr.number_suffix,
        "sub_building": addr.sub_building,
        "postcode_outward": addr.postcode_outward,
        "postcode_inward": addr.postcode_inward,
        "building_name": addr.building_name,
        "address_raw": addr.raw,
    }


def _licence_row(lic: Licence, snapshot_date: dt.date) -> dict:
    return {
        "council": lic.council,
        "licence_id": lic.licence_id,
        **_address_row(lic.address),
        "scheme": lic.scheme.value,
        "max_persons": lic.max_persons,
        "max_households": lic.max_households,
        "licensed_rooms": lic.licensed_rooms,
        "issued": lic.issued,
        "expires": lic.expires,
        "licence_holder": lic.licence_holder,
        "status": lic.status,
        "snapshot_date": snapshot_date,
    }


def _listing_row(listing: Listing) -> dict:
    return {
        "listing_id": listing.listing_id,
        "seen": listing.seen,
        "source": listing.source,
        **_address_row(listing.address),
        "bedrooms": listing.bedrooms,
        "max_tenants": listing.max_tenants,
        "tenure": listing.tenure.value,
        "rent_pcm": listing.rent_pcm,
        "deposit": listing.deposit,
        "property_type": listing.property_type,
        "epc_band": listing.epc_band,
        "description": listing.description,
        "agent": listing.agent,
        "agent_phone": listing.agent_phone,
        "url": listing.url,
        "landlord_id": listing.landlord_id,
        "lat": listing.lat,
        "lng": listing.lng,
        "street_pin_m": listing.street_pin_m,
        "street_repaired_from": listing.street_repaired_from,
        "raw_html_sha256": listing.raw_html_sha256,
    }


_LICENCE_UPDATE_COLS = [
    c for c in (
        "street_key", "primary_number", "number_suffix", "sub_building",
        "postcode_outward", "postcode_inward", "building_name", "address_raw",
        "scheme", "max_persons", "max_households", "licensed_rooms",
        "issued", "expires", "licence_holder", "status", "snapshot_date",
    )
]


def upsert_register(
    conn: duckdb.DuckDBPyConnection, load: RegisterLoad, *, council: str, source_path: str | Path
) -> None:
    """Store one register load: its provenance row, and its licences.

    Upserts on (council, licence_id): re-loading the same register (at the
    same snapshot_date) replaces each licence's fields in place rather than
    duplicating rows. When a strictly newer snapshot (`load.snapshot_date`
    > existing `snapshot_date` for `council`) is loaded, superseded rows
    from the older snapshot for that council are pruned first so synthetic
    row-index IDs (`{council}-{i}` when a register omits reference numbers)
    or revoked licences do not keep the council's staleness floor pinned to
    the superseded snapshot date.
    """
    rows = [_licence_row(lic, load.snapshot_date) for lic in load.licences]
    conn.execute(
        "DELETE FROM registers WHERE council = ? AND snapshot_date != ?",
        [council, load.snapshot_date],
    )
    conn.execute(
        "DELETE FROM licences WHERE council = ? AND snapshot_date != ?",
        [council, load.snapshot_date],
    )
    conn.execute(
        "INSERT INTO registers (council, snapshot_date, source_path, n_licences) "
        "VALUES (?, ?, ?, ?) "
        "ON CONFLICT (council, snapshot_date) DO UPDATE SET "
        "source_path = excluded.source_path, n_licences = excluded.n_licences, "
        "loaded_at = now()",
        [council, load.snapshot_date, str(source_path), len(rows)],
    )
    if not rows:
        return
    df = pd.DataFrame(rows)
    conn.register("_licence_rows", df)
    cols = ", ".join(rows[0].keys())
    set_clause = ", ".join(f"{c} = excluded.{c}" for c in _LICENCE_UPDATE_COLS)
    conn.execute(
        f"INSERT INTO licences ({cols}) SELECT * FROM _licence_rows "
        f"ON CONFLICT (council, licence_id) DO UPDATE SET {set_clause}, loaded_at = now()"
    )
    conn.unregister("_licence_rows")


_LISTING_UPDATE_COLS = [
    "source", "street_key", "primary_number", "number_suffix", "sub_building",
    "postcode_outward", "postcode_inward", "building_name", "address_raw",
    "bedrooms", "max_tenants", "tenure", "rent_pcm", "deposit",
    "property_type", "epc_band", "description", "agent", "agent_phone", "url",
    "landlord_id", "lat", "lng", "street_pin_m", "street_repaired_from", "raw_html_sha256",
]


def upsert_listings(conn: duckdb.DuckDBPyConnection, listings: list[Listing]) -> None:
    """Record one observation per listing per day seen. Re-running the
    pipeline on the same day's export is idempotent; scraping the same
    listing again on a later date adds a new row, building the
    observation history rather than overwriting the earlier one."""
    if not listings:
        return
    rows = [_listing_row(l) for l in listings]
    df = pd.DataFrame(rows)
    conn.register("_listing_rows", df)
    cols = ", ".join(rows[0].keys())
    set_clause = ", ".join(f"{c} = excluded.{c}" for c in _LISTING_UPDATE_COLS)
    conn.execute(
        f"INSERT INTO listings ({cols}) SELECT * FROM _listing_rows "
        f"ON CONFLICT (listing_id, seen) DO UPDATE SET {set_clause}, loaded_at = now()"
    )
    conn.unregister("_listing_rows")


def insert_flags(conn: duckdb.DuckDBPyConnection, run_id: str, results: list[TriageResult]) -> int:
    """Append every flag from a triage run. Not upserted - see module
    docstring: a flag's confidence changing between runs should be
    visible, not silently overwritten."""
    rows = [
        {
            "run_id": run_id,
            "listing_id": r.listing.listing_id,
            "kind": f.kind.value,
            "p_identity": f.p_identity,
            "p_breach": f.p_breach,
            "p_joint": f.p_joint,
            "severity": f.severity.value,
            "statute": f.statute,
            "evidence": json.dumps(f.evidence),
            "matched_licence_id": f.matched_licence_id,
            "needs_human": f.needs_human,
            "stale_ground_truth": f.stale_ground_truth,
            "street_level_aggregate": f.street_level_aggregate,
            "geo_matched": f.geo_matched,
        }
        for r in results
        for f in r.flags
    ]
    if not rows:
        return 0
    df = pd.DataFrame(rows)
    conn.register("_flag_rows", df)
    conn.execute(
        "INSERT INTO flags (run_id, listing_id, kind, p_identity, p_breach, p_joint, "
        "severity, statute, evidence, matched_licence_id, needs_human, stale_ground_truth, "
        "street_level_aggregate, geo_matched) "
        "SELECT run_id, listing_id, kind, p_identity, p_breach, p_joint, severity, "
        "statute, evidence, matched_licence_id, needs_human, stale_ground_truth, "
        "street_level_aggregate, geo_matched FROM _flag_rows"
    )
    conn.unregister("_flag_rows")
    return len(rows)


def load_licence_index(
    conn: duckdb.DuckDBPyConnection,
    *,
    postcode_outward: set[str] | None = None,
    include_selective: bool = False,
) -> tuple[LicenceIndex, dict[str, Licence]]:
    """Rebuild a LicenceIndex and licence-id lookup from everything
    currently stored, so triage can run against accumulated state across
    every register ever loaded into this store, not just the most recent
    load_register() call. The index's snapshot_date is the *oldest*
    register folded in, matching LicenceIndex's own conservative
    semantics (see linkage.py) - the whole index is only as fresh as its
    stalest source.

    ``postcode_outward``, if given, filters at the SQL level before a
    single row reaches pandas - mirrors load_epc_index's own filter, added
    for the same reason: an unfiltered ``SELECT * FROM licences`` was the
    exact bottleneck load_epc_index was already fixed for once this
    session (a store accumulating registers across many postcode areas
    should not rebuild the whole index just to triage one small batch of
    listings) - this was simply the one place that fix hadn't been
    mirrored to yet. ``oldest`` (the snapshot floor) still comes from the
    UNFILTERED ``registers`` table regardless: LicenceIndex.snapshot_date
    is a global "how stale is the worst register we've loaded" statement
    (see its own docstring), not scoped to whichever postcodes this call
    happens to be interested in - narrowing that alongside the licence
    rows would silently make the index look fresher than the store
    actually is.

    ``index.covered_postcode_outward`` is likewise topped up from a cheap,
    UNFILTERED ``SELECT DISTINCT postcode_outward`` - not left to whatever
    the filtered load happened to add - for a real bug found and fixed the
    same session this filter was added: a batch of listings that all sit
    OUTSIDE every loaded register's area (a real end-to-end test case -
    Bristol listings against a Leeds-only register) filters the licence
    rows down to zero, which would otherwise leave covered_postcode_outward
    EMPTY. absence_posterior's no_coverage gate treats an empty
    covered_postcode_outward as "unknown, don't gate" (its bool(...) guard)
    rather than "definitely uncovered" - correct for a genuinely empty
    store, wrong here, since the store plainly has Leeds licences, just
    none of them relevant to this filtered batch. Filtering the expensive
    per-row reconstruction while keeping coverage genuinely global is the
    fix: cheap enough that it costs nothing to always run, and it keeps
    covered_postcode_outward answering "does ANY loaded register cover
    this postcode" rather than "did this particular filtered call happen
    to touch it".
    """
    from .schema import SchemeType  # local import: avoid a cycle at module load

    oldest = conn.execute("SELECT min(snapshot_date) FROM registers").fetchone()[0]
    index = LicenceIndex(snapshot_date=_to_date(oldest))
    licences: dict[str, Licence] = {}

    where_clauses: list[str] = []
    params: list[object] = []
    if not include_selective:
        where_clauses.append("lower(coalesce(scheme, '')) != 'selective'")
    if postcode_outward:
        placeholders = ", ".join("?" for _ in postcode_outward)
        where_clauses.append(f"postcode_outward IN ({placeholders})")
        params = [code.upper() for code in postcode_outward]

    query = "SELECT * FROM licences"
    if where_clauses:
        query += " WHERE " + " AND ".join(where_clauses)

    rows = _prep_for_itertuples(conn.execute(query, params).fetchdf())
    for row in rows.itertuples(index=False):
        addr = CanonAddress(
            street_key=row.street_key,
            primary_number=int(row.primary_number) if row.primary_number is not None else None,
            number_suffix=row.number_suffix,
            sub_building=row.sub_building,
            postcode_outward=row.postcode_outward,
            postcode_inward=row.postcode_inward,
            building_name=row.building_name,
            raw=row.address_raw or "",
        )
        # model_construct, not the validating constructor - see
        # _prep_for_itertuples' own docstring for why that's safe here
        # (this store's own upsert_register already validated every value
        # once, when it first built these as real Licence objects).
        lic = Licence.model_construct(
            licence_id=row.licence_id,
            council=row.council,
            address=addr,
            scheme=SchemeType(row.scheme) if row.scheme else SchemeType.UNKNOWN,
            max_persons=int(row.max_persons) if row.max_persons is not None else None,
            max_households=int(row.max_households) if row.max_households is not None else None,
            licensed_rooms=int(row.licensed_rooms) if row.licensed_rooms is not None else None,
            issued=_to_date(row.issued),
            expires=_to_date(row.expires),
            licence_holder=row.licence_holder,
            status=row.status,
            source_row={},
        )
        # licence_id alone isn't guaranteed unique once licences from more
        # than one council share an index (unlike the single-register case
        # in demo.py/ingest.py), so the index and Flag.matched_licence_id
        # both key on "council:licence_id" here. lic.licence_id and
        # lic.council keep the untouched originals for display.
        key = f"{lic.council}:{lic.licence_id}"
        licences[key] = lic
        index.add(key, addr, snapshot_date=_to_date(row.snapshot_date))

    # See docstring: always the FULL, unfiltered coverage universe and true
    # per-outcode snapshot floor, even when selective rows are excluded or a
    # postcode filter narrows the indexed rows.
    for ow, snap in conn.execute(
        "SELECT postcode_outward, min(snapshot_date) "
        "FROM licences WHERE postcode_outward IS NOT NULL GROUP BY 1"
    ).fetchall():
        ow_str = str(ow)
        index.covered_postcode_outward.add(ow_str)
        snap_date = _to_date(snap)
        if snap_date is not None:
            prev = index.snapshot_by_postcode_outward.get(ow_str)
            index.snapshot_by_postcode_outward[ow_str] = (
                snap_date if prev is None else min(prev, snap_date)
            )

    return index, licences


def _epc_row(rec: EpcRecord) -> dict:
    return {
        "lmk_key": rec.lmk_key,
        "uprn": rec.uprn,
        **_address_row(rec.address),
        "current_band": rec.current_band,
        "habitable_rooms": rec.habitable_rooms,
        "total_floor_area": rec.total_floor_area,
        "property_type": rec.property_type,
        "built_form": rec.built_form,
        "lodgement_date": rec.lodgement_date,
        "tenure": rec.tenure,
    }


_EPC_UPDATE_COLS = [
    "uprn", "street_key", "primary_number", "number_suffix", "sub_building",
    "postcode_outward", "postcode_inward", "building_name", "address_raw",
    "current_band", "habitable_rooms", "total_floor_area", "property_type",
    "built_form", "lodgement_date", "tenure",
]


def upsert_epc_records(conn: duckdb.DuckDBPyConnection, records: list[EpcRecord]) -> int:
    """Cache EPC records (epc.load_epc_csv/load_epc_directory's output) into
    the store, keyed on lmk_key. Upserts rather than appends - EPC data is
    reference data with a natural key, not an observation history like
    ``listings``, so re-ingesting the same certificate (e.g. a later run
    covering an overlapping postcode set) replaces its row rather than
    duplicating it. See load_epc_index for the read side.
    """
    if not records:
        return 0
    rows = [_epc_row(r) for r in records]
    df = pd.DataFrame(rows)
    conn.register("_epc_rows", df)
    cols = ", ".join(rows[0].keys())
    set_clause = ", ".join(f"{c} = excluded.{c}" for c in _EPC_UPDATE_COLS)
    conn.execute(
        f"INSERT INTO epc_records ({cols}) SELECT * FROM _epc_rows "
        f"ON CONFLICT (lmk_key) DO UPDATE SET {set_clause}, loaded_at = now()"
    )
    conn.unregister("_epc_rows")
    return len(rows)


def load_epc_index(
    conn: duckdb.DuckDBPyConnection, *, postcode_outward: set[str] | None = None
) -> tuple[AddressIndex, dict[str, EpcRecord]]:
    """Rebuild an EPC AddressIndex straight from the precomputed cache -
    no CSV re-read and, crucially, no re-run of normalise_address, since
    CanonAddress's fields were already flattened to columns by
    upsert_epc_records. This is the fast path epc.load_epc_csv/
    load_epc_directory exist to feed, not a replacement for them: nothing
    here can populate ``epc_records`` in the first place.

    ``postcode_outward``, if given, filters at the SQL level before a
    single row reaches pandas - the same reasoning as load_epc_csv's own
    postcode_outward filter, and just as important here: a store that has
    accumulated EPC data for many postcode areas across several runs
    should not rebuild an index over all of it just to triage one small
    batch of listings.

    ``index.covered_postcode_outward``/``known_street_keys`` are topped up
    from cheap, UNFILTERED ``SELECT DISTINCT`` queries regardless - the
    same real bug found and fixed for load_licence_index's own filter (see
    its docstring): a batch whose every listing sits outside every
    postcode this call's filter actually matches would otherwise leave
    both sets EMPTY, which check_no_epc's own coverage/plausible-street
    gates read as "unknown, don't gate" rather than "definitely not
    covered" - wrong whenever the wider store genuinely has EPC data
    elsewhere. known_street_keys is meant to be nationwide anyway (see
    AddressIndex's own docstring - "deliberately postcode-agnostic"), so
    this is a correctness fix for it, not just a defensive one.

    Builds via .itertuples() and EpcRecord.model_construct() (skip
    validation), not .iterrows() and the validating constructor - see
    _prep_for_itertuples' own docstring for the real numbers behind this:
    at 4.43M cached rows (a real store this session, 19 years of EPC data
    across 243 postcode areas), the validating .iterrows() version never
    finished inside several minutes of real attempts; this version
    completes in under two.
    """
    query = "SELECT * FROM epc_records"
    params: list[object] = []
    if postcode_outward:
        placeholders = ", ".join("?" for _ in postcode_outward)
        query += f" WHERE postcode_outward IN ({placeholders})"
        params = [code.upper() for code in postcode_outward]

    index = AddressIndex()
    by_key: dict[str, EpcRecord] = {}
    rows = _prep_for_itertuples(conn.execute(query, params).fetchdf())
    for row in rows.itertuples(index=False):
        addr = CanonAddress(
            street_key=row.street_key,
            primary_number=int(row.primary_number) if row.primary_number is not None else None,
            number_suffix=row.number_suffix,
            sub_building=row.sub_building,
            postcode_outward=row.postcode_outward,
            postcode_inward=row.postcode_inward,
            building_name=row.building_name,
            raw=row.address_raw or "",
        )
        rec = EpcRecord.model_construct(
            lmk_key=row.lmk_key,
            uprn=row.uprn,
            address=addr,
            current_band=row.current_band,
            habitable_rooms=int(row.habitable_rooms) if row.habitable_rooms is not None else None,
            total_floor_area=float(row.total_floor_area) if row.total_floor_area is not None else None,
            property_type=row.property_type,
            built_form=row.built_form,
            lodgement_date=_to_date(row.lodgement_date),
            tenure=row.tenure,
        )
        by_key[rec.lmk_key] = rec
        index.add(rec.lmk_key, addr)

    # See docstring: always the FULL, unfiltered universe, not just
    # whatever this filtered call happened to add above.
    all_covered = conn.execute(
        "SELECT DISTINCT postcode_outward FROM epc_records WHERE postcode_outward IS NOT NULL"
    ).fetchdf()["postcode_outward"]
    index.covered_postcode_outward.update(all_covered)
    all_streets = conn.execute(
        "SELECT DISTINCT street_key FROM epc_records WHERE street_key IS NOT NULL"
    ).fetchdf()["street_key"]
    index.known_street_keys.update(all_streets)

    return index, by_key


def upsert_uprn_points(conn: duckdb.DuckDBPyConnection, points: pd.DataFrame) -> int:
    """Cache OS Open UPRN points (uprn.load_uprn_csv's ``.points`` output),
    keyed on uprn - reference data with a natural key, like epc_records, so
    re-ingesting an overlapping bounding box (e.g. a later run whose
    listings span a wider area) replaces rows rather than duplicating
    them. ``points`` columns: uprn, easting, northing, lat, lng.
    """
    if points.empty:
        return 0
    conn.register("_uprn_rows", points)
    conn.execute(
        "INSERT INTO uprn_points (uprn, easting, northing, lat, lng) "
        "SELECT uprn, easting, northing, lat, lng FROM _uprn_rows "
        "ON CONFLICT (uprn) DO UPDATE SET "
        "easting = excluded.easting, northing = excluded.northing, "
        "lat = excluded.lat, lng = excluded.lng, loaded_at = now()"
    )
    conn.unregister("_uprn_rows")
    return len(points)


def load_uprn_index(
    conn: duckdb.DuckDBPyConnection,
    *,
    cells: set[tuple[int, int]] | None = None,
    cell_degrees: float | None = None,
) -> "UprnIndex":
    """Rebuild a uprn.UprnIndex straight from the cache - the fast path
    uprn.load_uprn_csv (typically via --uprn-csv on scripts/run_openrent_
    pipeline.py) exists to feed, the same relationship load_epc_index has
    to epc.load_epc_csv. ``cells`` (typically uprn.grid_cells' output over
    the listings actually being triaged), if given, filters via a hash
    join at the SQL level before a single row reaches pandas - a store
    that has accumulated UPRN points for many areas across several runs
    should not rebuild an index over all of them just to triage one small,
    scattered batch of listings.

    A hash join on grid-cell keys, not a WHERE clause over many bounding
    boxes: see uprn.grid_cells' own docstring for why - a first version of
    this filter used bounding boxes and, verified against real data with a
    realistic ~425-box count for a nationally-scattered set of listings,
    took several minutes even against this cache's much-smaller row count;
    reframed as an equality join, under a few seconds regardless of how
    many distinct areas the listings touch.
    """
    from .uprn import DEFAULT_CELL_DEGREES, UprnIndex, _join_on_grid_cells

    source = conn.table("uprn_points").project("uprn, easting, northing, lat, lng")
    if cells is not None:
        df = _join_on_grid_cells(
            conn, source, lat_col="lat", lng_col="lng",
            cells=cells, cell_degrees=cell_degrees or DEFAULT_CELL_DEGREES,
        )
    else:
        df = source.df()
    return UprnIndex(df)


def upsert_exemptions(conn: duckdb.DuckDBPyConnection, exemptions: list["Exemption"]) -> int:
    """Cache PRS Exemptions Register records (exemptions.fetch_exemptions's
    output), keyed on exemption_id - reference data with a natural key,
    like epc_records, so a later run without --fetch-exemptions still
    benefits from whatever an earlier one cached (see load_exemptions).
    """
    if not exemptions:
        return 0
    rows = [
        {
            "exemption_id": e.exemption_id,
            "reference": e.reference,
            **_address_row(e.address),
            "landlord_name": e.landlord_name,
            "registered_date": e.registered_date,
        }
        for e in exemptions
    ]
    df = pd.DataFrame(rows)
    conn.register("_exemption_rows", df)
    cols = ", ".join(rows[0].keys())
    update_cols = [c for c in rows[0].keys() if c != "exemption_id"]
    set_clause = ", ".join(f"{c} = excluded.{c}" for c in update_cols)
    conn.execute(
        f"INSERT INTO exemptions ({cols}) SELECT * FROM _exemption_rows "
        f"ON CONFLICT (exemption_id) DO UPDATE SET {set_clause}, loaded_at = now()"
    )
    conn.unregister("_exemption_rows")
    return len(rows)


def load_exemptions(
    conn: duckdb.DuckDBPyConnection, *, postcode_outward: set[str] | None = None
) -> list["Exemption"]:
    """Rebuild a list of exemptions.Exemption from the cache - the read
    side of upsert_exemptions, the same relationship load_epc_index has to
    upsert_epc_records. ``postcode_outward``, if given, filters at the SQL
    level first, the same reasoning as load_epc_index's own filter.
    """
    from .exemptions import Exemption

    query = "SELECT * FROM exemptions"
    params: list[object] = []
    if postcode_outward:
        placeholders = ", ".join("?" for _ in postcode_outward)
        query += f" WHERE postcode_outward IN ({placeholders})"
        params = [code.upper() for code in postcode_outward]

    rows = _prep_for_itertuples(conn.execute(query, params).fetchdf())
    out = []
    for row in rows.itertuples(index=False):
        addr = CanonAddress(
            street_key=row.street_key,
            primary_number=int(row.primary_number) if row.primary_number is not None else None,
            number_suffix=row.number_suffix,
            sub_building=row.sub_building,
            postcode_outward=row.postcode_outward,
            postcode_inward=row.postcode_inward,
            building_name=row.building_name,
            raw=row.address_raw or "",
        )
        out.append(
            Exemption(
                exemption_id=row.exemption_id,
                reference=row.reference or "",
                address=addr,
                landlord_name=row.landlord_name,
                registered_date=_to_date(row.registered_date),
            )
        )
    return out


def record_exemption_fetches(conn: duckdb.DuckDBPyConnection, postcode_outward: set[str]) -> None:
    """Mark these postcode areas as fetched from the live PRS Exemptions
    Register API, now - see exemption_fetches' own schema comment. Upserts
    ``fetched_at`` to the current time even for an area fetched before, so
    exemptions_needing_fetch's ``max_age_days`` window always measures from
    the MOST RECENT fetch, not the first one ever made.
    """
    if not postcode_outward:
        return
    df = pd.DataFrame({"postcode_outward": sorted(code.upper() for code in postcode_outward)})
    conn.register("_fetch_rows", df)
    conn.execute(
        "INSERT INTO exemption_fetches (postcode_outward) SELECT postcode_outward FROM _fetch_rows "
        "ON CONFLICT (postcode_outward) DO UPDATE SET fetched_at = now()"
    )
    conn.unregister("_fetch_rows")


def exemptions_needing_fetch(
    conn: duckdb.DuckDBPyConnection, postcode_outward: set[str], *, max_age_days: int | None = 30
) -> set[str]:
    """Which of ``postcode_outward`` genuinely need a live API call - never
    fetched before, or last fetched more than ``max_age_days`` ago (30 by
    default) - the set --fetch-exemptions should actually hit the API for.
    Everything else in ``postcode_outward`` is skipped: its exemptions are
    already cached (load_exemptions reads them regardless of this
    function), and re-fetching an already-checked area adds real network
    cost (~0.2s/call, verified this session, but 243 areas is still
    ~49s+) for a register that, per GOV.UK's own landlord guidance,
    self-certifies and is never revoked once registered - a re-fetch can
    only ever surface a BRAND NEW registration made since the last check,
    never a correction to anything already seen. An individual exemption's
    own validity still expires on its own timeline regardless (see
    exemptions.Exemption.is_presumed_current) - this only governs how
    often an AREA gets re-polled for newly-added ones, a different
    question.

    ``max_age_days=None`` means "never re-fetch an area once it's been
    checked at all, however long ago" - the most literal reading of
    "exemptions aren't revoked", for a caller who'd rather never pay the
    network cost again than catch a newly-registered exemption in an
    area already checked.
    """
    if not postcode_outward:
        return set()
    codes = {code.upper() for code in postcode_outward}
    if max_age_days is None:
        fetched = set(conn.execute("SELECT postcode_outward FROM exemption_fetches").fetchdf()["postcode_outward"])
    else:
        fetched = set(
            conn.execute(
                "SELECT postcode_outward FROM exemption_fetches "
                "WHERE fetched_at >= current_timestamp - INTERVAL (?) DAY",
                [max_age_days],
            ).fetchdf()["postcode_outward"]
        )
    return codes - fetched


def upsert_postcode_areas(conn: duckdb.DuckDBPyConnection, areas: list["PostcodeArea"]) -> int:
    """Cache councils.fetch_postcode_areas's output, keyed on the full
    postcode - reference data with a natural key, the same pattern as
    upsert_exemptions/upsert_epc_records."""
    if not areas:
        return 0
    rows = [
        {
            "postcode": a.postcode,
            "council": a.council,
            "council_code": a.council_code,
            "ward": a.ward,
            "ward_code": a.ward_code,
            "easting": a.easting,
            "northing": a.northing,
        }
        for a in areas
    ]
    df = pd.DataFrame(rows)
    conn.register("_postcode_area_rows", df)
    cols = ", ".join(rows[0].keys())
    update_cols = [c for c in rows[0].keys() if c != "postcode"]
    set_clause = ", ".join(f"{c} = excluded.{c}" for c in update_cols)
    conn.execute(
        f"INSERT INTO postcode_areas ({cols}) SELECT * FROM _postcode_area_rows "
        f"ON CONFLICT (postcode) DO UPDATE SET {set_clause}, loaded_at = now()"
    )
    conn.unregister("_postcode_area_rows")
    return len(rows)


def load_postcode_areas(
    conn: duckdb.DuckDBPyConnection, *, postcodes: set[str] | None = None
) -> dict[str, "PostcodeArea"]:
    """Rebuild {postcode: councils.PostcodeArea} from the cache - the read
    side of upsert_postcode_areas. ``postcodes``, if given, filters at the
    SQL level first (same reasoning as load_epc_index/load_exemptions'
    own filter); the returned keys are always in councils.normalise_
    postcode_key form regardless of how ``postcodes`` was cased/spaced.
    """
    from .councils import PostcodeArea, normalise_postcode_key

    query = "SELECT * FROM postcode_areas"
    params: list[object] = []
    if postcodes:
        placeholders = ", ".join("?" for _ in postcodes)
        query += f" WHERE postcode IN ({placeholders})"
        params = [normalise_postcode_key(p) for p in postcodes]

    rows = _prep_for_itertuples(conn.execute(query, params).fetchdf())
    out: dict[str, PostcodeArea] = {}
    for row in rows.itertuples(index=False):
        out[row.postcode] = PostcodeArea(
            postcode=row.postcode,
            council=row.council,
            council_code=row.council_code,
            ward=row.ward,
            ward_code=row.ward_code,
            easting=row.easting,
            northing=row.northing,
        )
    return out


def record_postcode_area_fetches(conn: duckdb.DuckDBPyConnection, postcodes: set[str]) -> None:
    """Mark these full postcodes as fetched from the live postcodes.io
    lookup, now - see postcode_area_fetches' own schema comment."""
    from .councils import normalise_postcode_key

    if not postcodes:
        return
    df = pd.DataFrame({"postcode": sorted(normalise_postcode_key(p) for p in postcodes)})
    conn.register("_postcode_fetch_rows", df)
    conn.execute(
        "INSERT INTO postcode_area_fetches (postcode) SELECT postcode FROM _postcode_fetch_rows "
        "ON CONFLICT (postcode) DO UPDATE SET fetched_at = now()"
    )
    conn.unregister("_postcode_fetch_rows")


def postcode_areas_needing_fetch(conn: duckdb.DuckDBPyConnection, postcodes: set[str]) -> set[str]:
    """Which of ``postcodes`` have never been resolved via the live
    postcodes.io lookup - the set --resolve-councils should actually fetch.
    No max-age window (unlike exemptions_needing_fetch): council/ward
    boundaries only change in scheduled boundary reviews, not something
    worth re-checking every run - see postcode_area_fetches' own schema
    comment. A postcode already cached (however long ago) is skipped.
    """
    from .councils import normalise_postcode_key

    if not postcodes:
        return set()
    keys = {normalise_postcode_key(p) for p in postcodes}
    fetched = set(conn.execute("SELECT postcode FROM postcode_area_fetches").fetchdf()["postcode"])
    return keys - fetched


def upsert_live_epc_results(conn: duckdb.DuckDBPyConnection, search_key: str, results: list["LiveEpcResult"]) -> int:
    """Cache one epc_register.py live search's results, replacing that
    search_key's entire previous row set (DELETE then INSERT, in one
    transaction-per-call) rather than upserting per certificate_url - see
    live_epc_results' own schema comment on why a certificate that stops
    appearing (superseded by a re-lodgement) must stop being cached too,
    unlike epc_records/exemptions' natural-key upserts where an old row
    simply being missing from a later load is expected and left alone."""
    conn.execute("DELETE FROM live_epc_results WHERE search_key = ?", [search_key])
    if not results:
        return 0
    rows = [
        {
            "search_key": search_key,
            "certificate_url": r.certificate_url,
            "address_raw": r.address_raw,
            "rating": r.rating,
            "valid_until": r.valid_until,
            "expired": r.expired,
        }
        for r in results
    ]
    df = pd.DataFrame(rows)
    conn.register("_live_epc_rows", df)
    conn.execute(
        "INSERT INTO live_epc_results (search_key, certificate_url, address_raw, rating, valid_until, expired) "
        "SELECT * FROM _live_epc_rows"
    )
    conn.unregister("_live_epc_rows")
    return len(rows)


def load_live_epc_results(conn: duckdb.DuckDBPyConnection, search_keys: set[str]) -> dict[str, list["LiveEpcResult"]]:
    """Rebuild {search_key: [epc_register.LiveEpcResult]} from the cache -
    the read side of upsert_live_epc_results. A search_key with zero cached
    rows (a genuine "no results" live search) is simply absent from the
    returned dict, not an error - callers distinguish "never checked" from
    "checked, found nothing" via live_epc_needing_fetch, the same shape as
    exemptions_needing_fetch/load_exemptions."""
    from .epc_register import LiveEpcResult

    if not search_keys:
        return {}
    placeholders = ", ".join("?" for _ in search_keys)
    rows = _prep_for_itertuples(
        conn.execute(
            f"SELECT * FROM live_epc_results WHERE search_key IN ({placeholders})", list(search_keys)
        ).fetchdf()
    )
    out: dict[str, list[LiveEpcResult]] = {}
    for row in rows.itertuples(index=False):
        out.setdefault(row.search_key, []).append(
            LiveEpcResult(
                certificate_url=row.certificate_url,
                address_raw=row.address_raw or "",
                rating=row.rating,
                valid_until=_to_date(row.valid_until),
                expired=bool(row.expired),
            )
        )
    return out


def record_live_epc_fetches(conn: duckdb.DuckDBPyConnection, search_keys: set[str]) -> None:
    """Mark these search keys as checked live, now - see live_epc_fetches'
    own schema comment."""
    if not search_keys:
        return
    df = pd.DataFrame({"search_key": sorted(search_keys)})
    conn.register("_live_epc_fetch_rows", df)
    conn.execute(
        "INSERT INTO live_epc_fetches (search_key) SELECT search_key FROM _live_epc_fetch_rows "
        "ON CONFLICT (search_key) DO UPDATE SET fetched_at = now()"
    )
    conn.unregister("_live_epc_fetch_rows")


def live_epc_needing_fetch(
    conn: duckdb.DuckDBPyConnection, search_keys: set[str], *, max_age_days: int | None = 30
) -> set[str]:
    """Which of ``search_keys`` genuinely need a live find-energy-
    certificate.service.gov.uk request - never checked before, or last
    checked more than ``max_age_days`` ago - the same shape as exemptions_
    needing_fetch, for the same reason: a live check made recently enough
    is trusted without re-hitting a robots.txt-disallowed, opt-in-only
    endpoint again (see epc_register.py's module docstring)."""
    if not search_keys:
        return set()
    if max_age_days is None:
        fetched = set(conn.execute("SELECT search_key FROM live_epc_fetches").fetchdf()["search_key"])
    else:
        fetched = set(
            conn.execute(
                "SELECT search_key FROM live_epc_fetches WHERE fetched_at >= current_timestamp - INTERVAL (?) DAY",
                [max_age_days],
            ).fetchdf()["search_key"]
        )
    return set(search_keys) - fetched


def lapsed_licences(conn: duckdb.DuckDBPyConnection, *, as_of: dt.date) -> pd.DataFrame:
    """Licences whose expiry date has passed, per the register itself -
    no listing/advert needed. Ordered soonest-lapsed first."""
    return conn.execute(
        "SELECT council, licence_id, address_raw, licence_holder, expires, snapshot_date "
        "FROM licences WHERE expires IS NOT NULL AND expires < ? "
        "ORDER BY expires DESC",
        [as_of],
    ).fetchdf()


def portfolio_concentration(conn: duckdb.DuckDBPyConnection, *, top_n: int = 10) -> pd.DataFrame:
    """Licence holders with the most licences. Concentration, not an
    accusation - see triage report's own framing."""
    return conn.execute(
        "SELECT licence_holder, council, count(*) AS n_licences "
        "FROM licences WHERE licence_holder IS NOT NULL AND licence_holder != '' "
        "GROUP BY licence_holder, council ORDER BY n_licences DESC LIMIT ?",
        [top_n],
    ).fetchdf()


def review_queue(
    conn: duckdb.DuckDBPyConnection,
    *,
    min_score: float = 0.5,
    limit: int = 50,
    exclude_stale: bool = False,
    exclude_street: bool = False,
    only_stale: bool = False,
    only_street: bool = False,
    run_id: str | None = None,
) -> pd.DataFrame:
    """Flags above min_score, ordered by joint posterior - the same
    ordering triage.review_queue uses, but read back from storage across
    accumulated runs, joined against each listing's most recent
    observation for address/rent context (QUALIFY picks the latest
    ``seen`` row per listing_id out of its observation history).

    ``run_id``, when given, restricts to flags inserted by that exact run.
    Without it, a listing that an older run flagged but that current triage
    logic no longer flags (a bug fix, a listing dropping out of a
    designation, a register update) keeps showing here forever: nothing
    ever inserts a "no longer flagged" row to supersede the old one, so the
    QUALIFY dedup below picks the stale row as if it were current simply
    because no fresher row exists. The accumulated history is still there
    for audit purposes; only the *default read* silently conflated
    "nothing newer" with "still true" - callers reporting a single run's
    live state (see scripts/run_openrent_pipeline.py) should always pass
    the run_id they just inserted.

    Ordered by p_joint DESC, then by ``n_distinct_kinds`` (how many
    independently-sourced flag KINDS this same listing carries among the
    rows this call's own filters admit - property_rollup's own
    n_distinct_flag_kinds, computed the same way, just returned here per-row
    instead of aggregated) - the same corroboration-as-tiebreak principle
    property_rollup's docstring already establishes, applied here because
    it turned out to matter more than expected: on real data, the dominant
    flag kind's p_identity/p_breach are both address-independent constants
    for every street-only, zero-licence-on-street listing sharing one
    register snapshot (register_completeness and a single staleness_
    discount value that's the same for every listing seen on the same day),
    so p_joint alone ties several hundred rows at IDENTICAL values with
    nothing to separate them - see linkage.absence_posterior's zero-licence
    branch and triage.second_pass_stale_flags. A plain ORDER BY p_joint DESC
    then breaks that tie in arbitrary storage order, which silently
    defeats "reviewer time is scarce, rank by strongest evidence first" for
    exactly the flag kind that produces the most rows. n_distinct_kinds is
    real, already-computed evidence (corroboration across independently-
    sourced checks), not a fabricated score - it never overrides p_joint,
    only orders within a tie.

    ``council`` and ``register_snapshot_date`` name which register(s) this
    flag was actually checked against and how stale they were, so a
    reviewer never has to go back to the store to answer "which council,
    which vintage" for a flag that's sitting in front of them.
    ``register_snapshot_date`` always comes from the ``covering`` CTE below
    (min(snapshot_date) over any licence sharing this listing's postcode-
    outward area) - that's a statement about register freshness, unrelated
    to which authority actually administers the address, so it keeps its
    own coarse-but-always-available proxy regardless of ``council``'s
    source.

    ``council`` itself now prefers ``postcode_areas`` (councils.py,
    backlog item 3: postcode-to-council resolution via ONS NSPL, done
    through postcodes.io) when a resolution has been cached for this
    listing - the authoritative local authority, not a proxy - at whichever
    precision is available: an exact full-postcode match (``pa``) first,
    then an outward-code-only match (``pa_ow`` - see councils.fetch_
    outcode_areas, needed because real listings essentially never carry an
    inward code), falling back to the CTE's "which council(s) hold ANY
    licence in this listing's postcode-outward area" only when neither
    resolution is cached (e.g. --resolve-councils was never run). Most flags here (every
    no_licence_* absence flag) never resolve to one specific matched
    licence - see Flag.matched_licence_id's own docstring - so there is no
    single licence row to join for provenance either way. The fallback CTE
    keeps two councils sharing one outward code at a boundary comma-joined
    rather than silently picking one - the same "under-assert rather than
    guess wrong" direction AddressIndex.covered_postcode_outward already
    takes. NULL only when neither source resolves anything for this
    postcode (should only happen for a flag kind that doesn't gate on
    register coverage, e.g. a pure text-rule flag, with council resolution
    also never run for it).

    ``property_candidate_id`` (triage.property_candidate_key, via store.
    _PROPERTY_CANDIDATE_KEY_SQL - CLAUDE.md backlog item 1) is added purely
    as context: this stays one row per FLAG, unlike property_rollup (which
    groups by this same id) - two rows here sharing a property_candidate_id
    are two flags on what's probably the same underlying property, without
    a reviewer having to cross-reference property_rollup separately to see
    that."""

    conditions = ["f.p_joint >= ?"]
    params: list[object] = [min_score]

    if run_id is not None:
        conditions.append("f.run_id = ?")
        params.append(run_id)
    if exclude_stale:
        conditions.append("f.stale_ground_truth = false")
    if exclude_street:
        conditions.append("f.street_level_aggregate = false")
    if only_stale:
        conditions.append("f.stale_ground_truth = true")
    if only_street:
        conditions.append("f.street_level_aggregate = true")

    where_clause = " AND ".join(conditions)

    return conn.execute(
        f"""
        WITH covering AS (
            SELECT postcode_outward,
                   string_agg(DISTINCT council, ', ' ORDER BY council) AS council,
                   min(snapshot_date) AS register_snapshot_date
            FROM licences
            WHERE postcode_outward IS NOT NULL
            GROUP BY postcode_outward
        )
        SELECT f.run_id, f.run_at, f.listing_id, f.kind, f.p_identity, f.p_breach,
               f.p_joint, f.severity, f.statute, f.evidence, f.matched_licence_id,
               f.stale_ground_truth, f.street_level_aggregate, f.geo_matched,
               count(DISTINCT f.kind) OVER (PARTITION BY f.listing_id) AS n_distinct_kinds,
               l.address_raw, l.rent_pcm, l.bedrooms, l.url,
               ({_PROPERTY_CANDIDATE_KEY_SQL}) AS property_candidate_id,
               COALESCE(pa.council, pa_ow.council, c.council) AS council, c.register_snapshot_date
        FROM flags f
        LEFT JOIN listings l ON l.listing_id = f.listing_id
        LEFT JOIN covering c ON c.postcode_outward = l.postcode_outward
        LEFT JOIN postcode_areas pa ON pa.postcode = upper(l.postcode_outward || l.postcode_inward)
        LEFT JOIN postcode_areas pa_ow ON pa_ow.postcode = l.postcode_outward
        WHERE {where_clause}
        QUALIFY row_number() OVER (
            PARTITION BY f.listing_id, f.kind, f.matched_licence_id
            ORDER BY f.run_at DESC, l.seen DESC
        ) = 1
        ORDER BY f.p_joint DESC, n_distinct_kinds DESC
        LIMIT ?
        """,
        params + [limit],
    ).fetchdf()


def pending_reviews(
    conn: duckdb.DuckDBPyConnection,
    *,
    run_ids: list[str],
    min_score: float = 0.0,
    limit: int = 200,
) -> pd.DataFrame:
    """Flags this run produced with no review decision recorded yet - the
    export side of the review loop (see scripts/review_flags.py --export):
    write this to a CSV, a human fills in decision/reason_category/notes
    by hand, then record_reviews reads it back in. Scoped to run_ids for
    the same reason as review_queue/property_rollup's own parameters.

    Anti-joined against ``reviews`` on (listing_id, kind, matched_licence_id)
    - the identity key record_reviews writes on - using DuckDB's
    ``IS NOT DISTINCT FROM`` rather than ``=`` because matched_licence_id
    is NULL on the large majority of real flags (every absence-based kind
    - see Flag.matched_licence_id's own docstring), and SQL's
    ``NULL = NULL`` evaluates to NULL, not true - a plain ``=`` join would
    never match a NULL-matched_licence_id flag against its own review row,
    so an already-reviewed flag would keep reappearing here forever.
    """
    placeholders = ", ".join("?" for _ in run_ids)
    return conn.execute(
        f"""
        SELECT f.run_id, f.listing_id, f.kind, f.p_identity, f.p_breach, f.p_joint,
               f.severity, f.statute, f.evidence, f.matched_licence_id,
               f.stale_ground_truth, f.street_level_aggregate, f.geo_matched,
               l.address_raw, l.rent_pcm, l.bedrooms, l.url
        FROM flags f
        LEFT JOIN listings l ON l.listing_id = f.listing_id
        LEFT JOIN reviews r
            ON r.listing_id = f.listing_id AND r.kind = f.kind
            AND r.matched_licence_id IS NOT DISTINCT FROM f.matched_licence_id
        WHERE f.run_id IN ({placeholders}) AND f.p_joint >= ? AND r.id IS NULL
        QUALIFY row_number() OVER (
            PARTITION BY f.listing_id, f.kind, f.matched_licence_id
            ORDER BY f.run_at DESC, l.seen DESC
        ) = 1
        ORDER BY f.p_joint DESC
        LIMIT ?
        """,
        [*run_ids, min_score, limit],
    ).fetchdf()


def record_reviews(conn: duckdb.DuckDBPyConnection, reviews: list[dict]) -> int:
    """Append one row per reviewer decision - append-only, like
    insert_flags, for the same reason: a flag re-reviewed later (a
    correction, or a re-review after a register update) should be visible
    as a new row, not silently overwrite the earlier verdict.

    Requires ``decision`` in REVIEW_DECISIONS and, whenever
    decision == "rejected", a ``reason_category`` in
    REJECTION_REASON_CATEGORIES - refuses to record an unexplained
    rejection rather than accept one silently, since an unexplained
    rejection is exactly the gap backlog item 9 exists to close (see
    CLAUDE.md: "capture rejection reasons, not just accept/reject").
    """
    if not reviews:
        return 0
    rows = []
    for r in reviews:
        decision = r["decision"]
        if decision not in REVIEW_DECISIONS:
            raise ValueError(f"decision must be one of {REVIEW_DECISIONS}, got {decision!r}")
        reason = r.get("reason_category") or None
        if decision == "rejected" and reason not in REJECTION_REASON_CATEGORIES:
            raise ValueError(
                f"a rejected review needs reason_category in {REJECTION_REASON_CATEGORIES}, got {reason!r}"
            )
        rows.append({
            "listing_id": r["listing_id"],
            "kind": r["kind"],
            "matched_licence_id": r.get("matched_licence_id") or None,
            "decision": decision,
            "reason_category": reason,
            "notes": r.get("notes") or None,
            "reviewer": r.get("reviewer") or None,
        })
    df = pd.DataFrame(rows)
    conn.register("_review_rows", df)
    conn.execute(
        "INSERT INTO reviews (listing_id, kind, matched_licence_id, decision, reason_category, notes, reviewer) "
        "SELECT listing_id, kind, matched_licence_id, decision, reason_category, notes, reviewer FROM _review_rows"
    )
    conn.unregister("_review_rows")
    return len(rows)


def rejection_reason_breakdown(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Backlog item 9's stated purpose, directly: how many rejected flags
    of each kind were rejected for each reason - the input needed to see
    whether a flag kind's false positives are dominated by stale
    registers, address-parse failures, bad household inference, or
    register gaps, which a raw accept/reject count cannot distinguish.

    Latest review per (listing_id, kind, matched_licence_id) only, the
    same "re-review supersedes, doesn't duplicate" reasoning review_queue's
    own run_id handling uses for flags.
    """
    return conn.execute(
        """
        WITH latest AS (
            SELECT *, row_number() OVER (
                PARTITION BY listing_id, kind, matched_licence_id
                ORDER BY reviewed_at DESC
            ) AS rn
            FROM reviews
        )
        SELECT kind, reason_category, count(*) AS n
        FROM latest
        WHERE rn = 1 AND decision = 'rejected'
        GROUP BY kind, reason_category
        ORDER BY n DESC
        """
    ).fetchdf()


def calibration_pairs(conn: duckdb.DuckDBPyConnection) -> list[tuple[CanonAddress, CanonAddress, bool]]:
    """Labelled (listing address, candidate licence address, is_match)
    pairs, ready for linkage.calibrate() - built from reviewed flags that
    carry a matched_licence_id. Only OVER_OCCUPANCY and LAPSED_LICENCE ever
    do (triage_listing produces them only when best.posterior >= 0.5 named
    one specific licence - see Flag.matched_licence_id's own docstring), so
    a reviewer confirming or rejecting one of THOSE flags is, by
    construction, confirming or rejecting the identity match itself - the
    exact label calibrate() needs. review_queue's plain accept/reject on an
    absence-based flag (no matched_licence_id at all) cannot supply this;
    that is a different kind of label (a breach-truth one), not a gap in
    this function.

    matched_licence_id is the licence's raw licence_id, not the
    council-prefixed composite key store.load_licence_index builds
    internally (see that function's own comment) - so licence_id alone
    cannot always identify one row in ``licences`` if two councils happen
    to reuse the same reference number. This joins on licence_id AND a
    matching postcode_outward as a practical disambiguator (the same
    coarse-geography reasoning used throughout this codebase - see
    licensing.Designation.covers) and drops a pair where that still
    doesn't resolve to exactly one licence, rather than guess which one a
    reviewer meant.

    LIMITATION, stated plainly: on real data this session, matched_licence_id
    was populated on close to none of the flags produced (0/4019 listings
    cleared the 0.5 address-match posterior needed to name one - a missing
    house number caps the posterior around 0.04 regardless of how well
    everything else agrees, see linkage.score_pair). This will return few
    or no pairs until that changes - not a bug in the review loop;
    calibrate()'s own docstring already says as much about needing ~300
    pairs before Laplace smoothing stops dominating the result.
    """
    latest = conn.execute(
        """
        WITH latest AS (
            SELECT *, row_number() OVER (
                PARTITION BY listing_id, kind, matched_licence_id
                ORDER BY reviewed_at DESC
            ) AS rn
            FROM reviews
            WHERE matched_licence_id IS NOT NULL
        )
        SELECT r.listing_id, r.matched_licence_id, r.decision,
               l.street_key, l.primary_number, l.number_suffix, l.sub_building,
               l.postcode_outward, l.postcode_inward, l.building_name, l.address_raw
        FROM latest r
        JOIN listings l ON l.listing_id = r.listing_id
        WHERE r.rn = 1
        """
    ).fetchdf()
    if latest.empty:
        return []

    pairs: list[tuple[CanonAddress, CanonAddress, bool]] = []
    for _, row in latest.iterrows():
        listing_addr = CanonAddress(
            street_key=_str_or_none(row["street_key"]),
            primary_number=int(row["primary_number"]) if pd.notna(row["primary_number"]) else None,
            number_suffix=_str_or_none(row["number_suffix"]),
            sub_building=_str_or_none(row["sub_building"]),
            postcode_outward=_str_or_none(row["postcode_outward"]),
            postcode_inward=_str_or_none(row["postcode_inward"]),
            building_name=_str_or_none(row["building_name"]),
            raw=_str_or_none(row["address_raw"]) or "",
        )
        candidates = conn.execute(
            "SELECT street_key, primary_number, number_suffix, sub_building, "
            "postcode_outward, postcode_inward, building_name, address_raw "
            "FROM licences WHERE licence_id = ? AND postcode_outward IS NOT DISTINCT FROM ?",
            [row["matched_licence_id"], row["postcode_outward"]],
        ).fetchdf()
        if len(candidates) != 1:
            continue  # ambiguous, or no longer in the register - skip rather than guess
        lic = candidates.iloc[0]
        licence_addr = CanonAddress(
            street_key=_str_or_none(lic["street_key"]),
            primary_number=int(lic["primary_number"]) if pd.notna(lic["primary_number"]) else None,
            number_suffix=_str_or_none(lic["number_suffix"]),
            sub_building=_str_or_none(lic["sub_building"]),
            postcode_outward=_str_or_none(lic["postcode_outward"]),
            postcode_inward=_str_or_none(lic["postcode_inward"]),
            building_name=_str_or_none(lic["building_name"]),
            raw=_str_or_none(lic["address_raw"]) or "",
        )
        pairs.append((listing_addr, licence_addr, row["decision"] == "confirmed"))
    return pairs


def list_pipeline_runs(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """One row per past pipeline invocation (the base run_id - e.g.
    "run-20260907T211536Z" - not its -secondpass/-streetcount/-roomcount/
    -cheaproom suffixes), with its earliest run_at, newest first. Lets a
    caller find "the previous run" to diff against (see scripts/
    run_openrent_pipeline.py's "new since last run" section).

    Groups by the timestamp extracted via regex, not by an exact run_id
    match, so a run is detected as long as ANY of its five sub-passes
    produced at least one flag - insert_flags no-ops on an empty result
    list (see its own docstring), so a run whose confirmed pass alone had
    zero flags would otherwise vanish from a naive "run_id with no
    suffix" query even though its secondpass/streetcount runs are very
    much on record. A run where literally none of the five passes
    produced anything is still invisible here - a known, accepted gap of
    reading this off the flags table rather than a dedicated run ledger.
    """
    return conn.execute(
        r"""
        SELECT regexp_extract(run_id, '^(run-\d{8}T\d{6}Z)', 1) AS base_run_id,
               min(run_at) AS run_at
        FROM flags
        GROUP BY base_run_id
        ORDER BY run_at DESC
        """
    ).fetchdf()


def flagged_landlord_concentration(
    conn: duckdb.DuckDBPyConnection,
    *,
    run_ids: list[str],
    min_score: float = 0.3,
    min_listings: int = 2,
    top_n: int = 10,
) -> pd.DataFrame:
    """Landlords/agents with more than one distinct flagged listing -
    backlog item 5 (landlord entity resolution) in miniature: no external
    enrichment (Companies House, Land Registry), just clustering on
    ``listings.agent`` (the display name scraped from OpenRent's "Meet the
    Landlord" card - see openrent_hmo_scraper/parser.py's
    _get_landlord_name), but that alone turns a per-listing view (a review
    queue) into a per-landlord one, which is what actually matters for
    enforcement (see backlog item 5's own framing: "the landlord is the
    unit of enforcement, not the property").

    Deliberately groups on ``agent`` (the display name), not
    ``landlord_id``: verified against real scraped data, landlord_id is
    numerically identical to the listing's own URL id on every row checked
    - OpenRent's "message the landlord" link is a
    /messagelandlord/<property-id> route, not a persistent per-landlord
    account id, so it is unique per listing by construction and clusters
    nothing. agent, despite being "only" a display name (collision-prone in
    principle - two different real landlords could share a common name),
    is what real data actually repeats on: one name appeared on 76 distinct
    flagged-eligible listings in this session's scrape, several others on
    20-40. Far weaker than a verified legal identity, but the only field
    the scraper currently exposes that clusters at all.

    ``run_ids`` is required, not optional, and deliberately not "every flag
    ever recorded": see review_queue's own run_id parameter docstring for
    why an unfiltered read over the whole accumulated flags table silently
    resurrects flags a since-fixed bug or updated register would no longer
    produce. Pass the current run's own run_id plus its -secondpass and
    -streetcount siblings (scripts/run_openrent_pipeline.py does) to get
    this run's complete, live picture - every listing this run touched is
    re-triaged from scratch each time, so that's already the full current
    state, not a partial delta.

    ``urls`` lists every flagged listing's URL for this agent (semicolon-
    separated) - lets a reviewer go straight from "this landlord looks
    like a problem" to the actual adverts, without a second lookup against
    property_rollup by listing_id.
    """
    placeholders = ", ".join("?" for _ in run_ids)
    return conn.execute(
        f"""
        SELECT l.agent AS agent_name,
               count(DISTINCT f.listing_id) AS n_flagged_listings,
               count(DISTINCT l.street_key) AS n_distinct_streets,
               string_agg(DISTINCT f.kind, ', ') AS flag_kinds,
               max(f.p_joint) AS max_p_joint,
               string_agg(DISTINCT l.url, '; ') AS urls
        FROM flags f
        JOIN listings l ON l.listing_id = f.listing_id
        WHERE f.run_id IN ({placeholders}) AND f.p_joint >= ?
              AND l.agent IS NOT NULL AND l.agent != ''
        GROUP BY l.agent
        HAVING count(DISTINCT f.listing_id) >= ?
        ORDER BY n_flagged_listings DESC, max_p_joint DESC
        LIMIT ?
        """,
        [*run_ids, min_score, min_listings, top_n],
    ).fetchdf()


_SEVERITY_RANK = {"info": 0, "review": 1, "strong": 2}


def _severity_rank_sql(column: str) -> str:
    return f"CASE {column} WHEN 'strong' THEN 2 WHEN 'review' THEN 1 ELSE 0 END"


# The SQL equivalent of triage.property_candidate_key, over a table alias
# ``l`` exposing the same flattened listings columns (street_key,
# postcode_outward, agent, agent_phone, bedrooms, property_type) - see that
# function's own docstring for the grouping reasoning, the phone-over-name
# advertiser preference, and the "why not landlord_id" real-data finding.
# MUST stay in sync with the Python definition; test_store.py's test_
# property_candidate_key_sql_matches_python_definition is the guard against
# the two drifting apart.
_PROPERTY_CANDIDATE_KEY_SQL = """
    CASE WHEN l.street_key IS NULL THEN 'listing:' || l.listing_id
         ELSE COALESCE(l.postcode_outward, '') || '|' || l.street_key || '|' ||
              COALESCE(NULLIF(l.agent_phone, ''), NULLIF(l.agent, ''), '') || '|' ||
              COALESCE(l.bedrooms::VARCHAR, '') || '|' || COALESCE(l.property_type, '')
    END
"""


def property_rollup(
    conn: duckdb.DuckDBPyConnection,
    *,
    run_ids: list[str],
    min_score: float = 0.15,
    min_severity: str | None = None,
    group_by_agent: bool = False,
    top_n: int = 25,
    relistings: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per PROPERTY CANDIDATE (see triage.property_candidate_key -
    CLAUDE.md backlog item 1: "without a property-candidate entity,
    precision@k is measuring one property counted many times"), not one
    row per listing_id - a shared house advertised via several room-ads,
    or the same ad relisted months later, is one property here, not
    several. ``n_listing_ids`` names how many distinct listing_ids
    contributed; ``urls`` is every one of them (';'-joined), while
    ``listing_id``/``address_raw``/``rent_pcm``/``bedrooms``/``url``/
    ``agent_name`` are the REPRESENTATIVE values from whichever single
    listing_id carries the flag that achieved ``max_p_joint`` - the same
    max_by(..., f.p_joint) convention ``top_severity``/``top_evidence``
    already use, so all of these describe the one flag that matters most,
    never an arbitrary pick. ``first_seen``/``last_seen`` span the FULL
    observation history across every merged listing_id (backlog item 1's
    other half - "the history is also evidence in its own right") - a
    long span or many listing_ids is itself worth a reviewer's attention
    (persistent relisting), though not asserted as evidence of wrongdoing
    by itself, the same caution store.detect_relistings' own docstring
    already states. For the common case (one property, one listing_id),
    every one of these columns is unchanged from before this grouping
    existed.

    Grouped across every flag kind that fired for it, with a ``reasons``
    column listing all of them - the "top-level" view: review_queue and
    its siblings each show one flag TYPE at a time (confirmed / provisional
    / street-count / room-count / cheap-room); this is what a reviewer
    actually wants first, one property with
    everything known about it in one row, not five separate tables to
    cross-reference by listing_id.

    Does corroboration across DIFFERENT flag kinds mean the property is
    genuinely more likely to be a problem? Directionally, yes - a listing
    hit by, say, both no_licence_selective AND undersized_room_indicator
    is showing two independently-sourced signals pointing the same way,
    which is real corroborating evidence a single flag alone doesn't carry.
    But this deliberately does NOT combine multiple flags' p_joint into
    one blended "super-probability" (e.g. by multiplying them together):
    - CLAUDE.md invariant 1 already draws this line for p_identity/
      p_breach within a single flag ("only multiply at the point of
      ranking... do not introduce a single blended confidence"), and
      multiplying ACROSS flag kinds would repeat the same mistake in a new
      place, manufacturing false precision from numbers that were never
      designed to compose that way.
    - Independence can't be assumed: several of these checks share root
      causes rather than being independent witnesses. no_epc, check_
      advertised_room_count_inconsistency and street_level_discrepancy_
      flags can all fire together purely because a listing's address is
      ambiguous (a locality name, a building-name-only address), not
      because three separate pieces of evidence all independently point
      to genuine non-compliance - multiplying would double (or triple)
      count one underlying weakness as if it were three.
    - Flag.street_level_aggregate's own docstring already warns p_identity
      means something different depending on which function produced it
      (a specific-match posterior vs. an aggregate share) - blending those
      into one number would hide exactly the distinction CLAUDE.md invariant
      1 exists to preserve.

    So instead: ``max_p_joint`` (the strongest single flag, preserving
    review_queue's own "reviewer time is scarce, rank by the best evidence
    first" principle) is the primary sort key, and ``n_distinct_flag_kinds``
    (how many independently-sourced flag TYPES fired, not just how many
    flag rows) is a visible, separately-reported tiebreaker/signal a
    reviewer can also sort by - corroboration is surfaced honestly, not
    smuggled into a fabricated combined score. ``top_severity`` is the
    severity of whichever single flag achieved ``max_p_joint`` (DuckDB's
    max_by), not some separately-computed "worst severity across all
    flags" - it always describes the same flag max_p_joint does, so the
    two columns are never contradictory.

    ``top_severity`` and ``max_p_joint`` answer two DIFFERENT questions,
    and a real-data example is worth stating plainly rather than leaving a
    reviewer to infer it: a mees_breach flag is always Severity.STRONG the
    moment a matched EPC record's band is F or G (see check_mees_epc) -
    that is a statement about the STATUTE (a confirmed sub-floor band is
    unconditionally a serious breach if the identification is right), set
    the same way regardless of whether the identification was 99% or 55%
    confident. ``max_p_joint`` is the evidentiary confidence IN that
    identification-and-breach claim together (p_identity x p_breach - see
    ``top_p_identity``/``top_p_breach`` below for the split CLAUDE.md
    invariant 1 exists to preserve). So a real STRONG-severity mees_breach
    flag can legitimately show a p_joint as low as 0.3-ish: p_breach is
    fixed at 0.65 once the band is confirmed (the residual 0.35 is
    entirely the unchecked-exemption caveat - see exemptions.py), and
    p_identity for a geo-derived match can be anywhere from ~0.5 (a
    plausible but contested nearest candidate) to ~0.999 (an
    unambiguous one) - low overall confidence in THIS specific
    identification, not a claim the underlying offence is minor. Severity
    tells a reviewer how much it matters if true; p_joint tells them how
    sure this pipeline is that it IS true (or, for identification,
    correctly attributed to this address) - conflating the two into one
    number is exactly what CLAUDE.md invariant 1 forbids.

    ``top_p_identity``/``top_p_breach`` are that split, for whichever
    single flag achieved ``max_p_joint`` (the same max_by(..., p_joint)
    convention ``top_severity``/``top_evidence`` already use) - added
    specifically so a reviewer doesn't have to open the CSV's raw flags
    table just to see whether a given p_joint is low because the
    IDENTIFICATION is shaky or because the BREACH itself is only
    partially established.

    ``agent_name`` is included because it's the cheapest way to spot a
    repeat advertiser directly in this table, without cross-referencing
    flagged_landlord_concentration separately.

    The same kind can legitimately appear twice in ``reasons`` with two
    different p_joints: e.g. a listing that itself didn't match any
    licence (second_pass_stale_flags, tagged ``[provisional]``) sitting on
    a street that separately shows a licence shortfall across all its
    adverts (street_level_discrepancy_flags, tagged ``[street-level]``) -
    two genuinely independent evidentiary routes reaching the same kind,
    not a duplicate to be collapsed (collapsing would silently drop
    whichever number happened to match another row's DISTINCT string).
    Untagged means the ordinary first-pass, address/text-matched case
    (triage_listing via check_room_count_inflation etc, or a plain
    confirmed absence flag) - see Flag.stale_ground_truth, Flag.
    street_level_aggregate and Flag.geo_matched for what each tag actually
    asserts. ``[geo]``/``[geo-street]`` mean the identity evidence came
    from resolving the listing's map pin to an OS Open UPRN (uprn.
    geo_match_epc) rather than from address text - ``[geo]`` a confident
    single-UPRN match, ``[geo-street]`` an aggregate across several
    plausible nearby candidates (geo_matched AND street_level_aggregate
    both true - the two booleans compose, they are not alternatives).

    ``run_ids`` is required for the same reason as review_queue's and
    flagged_landlord_concentration's own run_id/run_ids parameters: pass
    the current run's own run_id plus every suffix it produced
    (-secondpass, -streetcount, -roomcount, -cheaproom), not "every flag
    ever recorded" - see review_queue's docstring for why an unfiltered
    read silently resurrects flags a since-fixed bug would no longer
    produce.

    ``min_severity`` ("info", "review" or "strong"), when given, filters
    OUT flags below that level before aggregation - not just hiding
    low-severity rows while still letting them inflate max_p_joint/
    reasons/n_distinct_flag_kinds for a property that also has one, so a
    property whose only evidence is INFO-tier disappears entirely under
    min_severity="review", rather than lingering with a REVIEW-looking
    row built from flags that wouldn't individually qualify.

    ``group_by_agent``, when true, sorts by agent name first (nulls last)
    and by max_p_joint within each agent second, so everything on one
    landlord is contiguous - for reviewing landlord-by-landlord rather
    than strongest-evidence-first. Off by default (the ordinary "reviewer
    time is scarce" ranking described above still applies unless asked
    for otherwise).

    ``council``/``register_snapshot_date`` are the same postcode-district
    provenance review_queue's own docstring explains (see there for why
    this is a covering-council lookup, not a specific matched-licence join,
    and its boundary-proxy caveat) - added here too so the CSV export and
    the top-level table never require a separate review_queue lookup just
    to answer "which register, what vintage" for a property already open
    in front of a reviewer. ``top_evidence`` is the evidence trail (each
    line joined with " | ") from whichever single flag achieved
    ``max_p_joint`` - the same max_by(..., f.p_joint) convention
    ``top_severity`` already uses, so the two always describe the same
    flag. Every check in this codebase populates Flag.evidence with the
    reasoning that led to it (CLAUDE.md invariant 4's citation requirement
    plus the underlying reasoning, not just the citation), and until now
    that trail was computed, stored, and then discarded before reaching a
    human - visible only via a direct query against the flags table.
    """
    placeholders = ", ".join("?" for _ in run_ids)
    conditions = [f"f.run_id IN ({placeholders})", "f.p_joint >= ?"]
    params: list[object] = [*run_ids, min_score]
    if min_severity is not None:
        conditions.append(f"{_severity_rank_sql('f.severity')} >= ?")
        params.append(_SEVERITY_RANK[min_severity])
    order_clause = (
        "agent_name NULLS LAST, max_p_joint DESC"
        if group_by_agent
        else "max_p_joint DESC, n_distinct_flag_kinds DESC"
    )
    # Every representative column comes from the same flag: the strongest; on a tie, one
    # on an advert that has had a Street View check (so its verdict stays attached), then
    # on the most recently seen advert, then the latest recorded. A total order, so the
    # result never depends on DuckDB's scan order.
    top_key = "f.p_joint, sv.listing_id IS NOT NULL, lp.last_seen, f.id"
    top = f"({top_key})"
    council = "COALESCE(pa.council, pa_ow.council, c.council)"
    reason = (
        "f.kind || CASE WHEN f.stale_ground_truth THEN ' [provisional]'"
        " WHEN f.geo_matched AND f.street_level_aggregate THEN ' [geo-street]'"
        " WHEN f.geo_matched THEN ' [geo]'"
        " WHEN f.street_level_aggregate THEN ' [street-level]' ELSE '' END"
        " || ' (' || printf('%.2f', f.p_joint) || ')'"
    )
    df = conn.execute(
        f"""
        WITH latest_listing AS (
            SELECT * FROM listings
            QUALIFY row_number() OVER (PARTITION BY listing_id ORDER BY seen DESC) = 1
        ),
        listing_spans AS (
            -- Full observation history (backlog item 1's other half - "the
            -- history is also evidence in its own right"), NOT just the
            -- latest-per-listing_id snapshot latest_listing collapses to -
            -- a listing scraped on 5 different dates spans all 5, not just
            -- its most recent one.
            SELECT listing_id, min(seen) AS first_seen, max(seen) AS last_seen
            FROM listings
            GROUP BY listing_id
        ),
        listing_property AS (
            SELECT l.*, ls.first_seen, ls.last_seen,
                   ({_PROPERTY_CANDIDATE_KEY_SQL}) AS property_candidate_id
            FROM latest_listing l
            JOIN listing_spans ls ON ls.listing_id = l.listing_id
        ),
        covering AS (
            SELECT postcode_outward,
                   string_agg(DISTINCT council, ', ' ORDER BY council) AS council,
                   min(snapshot_date) AS register_snapshot_date
            FROM licences
            WHERE postcode_outward IS NOT NULL
            GROUP BY postcode_outward
        )
        SELECT lp.property_candidate_id,
               max_by(lp.listing_id, {top}) AS listing_id,
               max_by(lp.address_raw, {top}) AS address_raw,
               max_by(lp.rent_pcm, {top}) AS rent_pcm,
               max_by(lp.bedrooms, {top}) AS bedrooms,
               max_by(lp.url, {top}) AS url,
               max_by(lp.agent, {top}) AS agent_name,
               count(DISTINCT lp.listing_id) AS n_listing_ids,
               list(DISTINCT lp.listing_id ORDER BY lp.listing_id) AS listing_ids,
               string_agg(DISTINCT lp.url, '; ' ORDER BY lp.url) AS urls,
               min(lp.first_seen) AS first_seen,
               max(lp.last_seen) AS last_seen,
               max(f.p_joint) AS max_p_joint,
               max_by(f.p_identity, {top}) AS top_p_identity,
               max_by(f.p_breach, {top}) AS top_p_breach,
               max_by(f.severity, {top}) AS top_severity,
               max_by(f.evidence, {top}) AS top_evidence,
               count(DISTINCT f.kind) AS n_distinct_flag_kinds,
               max_by({council}, ({council} IS NOT NULL, {top_key})) AS council,
               any_value(c.register_snapshot_date) AS register_snapshot_date,
               string_agg(DISTINCT {reason}, '; ' ORDER BY {reason}) AS reasons
        FROM flags f
        JOIN listing_property lp ON lp.listing_id = f.listing_id
        LEFT JOIN covering c ON c.postcode_outward = lp.postcode_outward
        LEFT JOIN postcode_areas pa ON pa.postcode = upper(lp.postcode_outward || lp.postcode_inward)
        LEFT JOIN postcode_areas pa_ow ON pa_ow.postcode = lp.postcode_outward
        LEFT JOIN (SELECT DISTINCT listing_id FROM streetview_verifications) sv ON sv.listing_id = lp.listing_id
        WHERE {" AND ".join(conditions)}
        GROUP BY lp.property_candidate_id
        ORDER BY {order_clause}, lp.property_candidate_id
        LIMIT ?
        """,
        [*params, top_n],
    ).fetchdf()

    return _add_relisting_signal(df, relistings if relistings is not None else detect_relistings(conn))


def _add_relisting_signal(df: pd.DataFrame, relistings: pd.DataFrame) -> pd.DataFrame:
    """CLAUDE.md backlog item 1's other half, closed properly this time:
    detect_relistings computed a genuinely good corroborating signal
    (persistent relisting by the same advertiser after a gap) and it never
    reached a Flag or property_rollup - only its own standalone report
    table, which a reviewer had to notice and cross-reference by
    listing_id unprompted. This joins it in as CONTEXT, the same
    "portfolio_holders is a fact worth a reviewer's attention, not a
    scored input" pattern street_level_discrepancy_flags already
    established - it never touches p_joint/p_identity/p_breach (CLAUDE.md
    invariant 1 is about flags specifically, but the same "don't
    manufacture a blended number" spirit applies here too: a relisting
    gap is real evidence about ADVERTISING BEHAVIOUR, not directly about
    whether a specific flagged breach is true).

    Matched purely on listing_id SET membership - not on property_
    candidate_key's own grouping - because detect_relistings' pairing
    (street/postcode/bedrooms/property_type, excluding only a KNOWN agent
    mismatch) is looser than property_candidate_key's (which requires
    agent to match too, when both sides have one), so a genuine relisting
    pair can legitimately straddle what property_candidate_key treats as
    two different candidates. Checking whether the pair's two listing_ids
    both fall inside THIS row's own ``listing_ids`` sidesteps the mismatch
    entirely.

    ``n_relisting_pairs`` is 0 for the overwhelming majority of rows (see
    detect_relistings' own docstring: it needs the store to have been
    scraped on more than one calendar day to find anything at all).
    ``relisting_same_landlord`` is True only when at least one such pair
    shares an agent display name - see detect_relistings' own naming
    caveat: this is "same displayed name", not a verified identity match.
    """
    pairs = list(
        relistings[["earlier_listing_id", "later_listing_id", "same_landlord"]].itertuples(index=False, name=None)
    ) if not relistings.empty else []

    def _info(listing_ids) -> tuple[int, bool]:
        ids = set(listing_ids)
        matches = [(a, b, sl) for a, b, sl in pairs if a in ids and b in ids]
        return len(matches), any(sl for _, _, sl in matches)

    info = df["listing_ids"].map(_info)
    df["n_relisting_pairs"] = [n for n, _ in info]
    df["relisting_same_landlord"] = [sl for _, sl in info]
    return df


def flag_kind_breakdown(
    conn: duckdb.DuckDBPyConnection,
    *,
    run_ids: list[str],
    min_score: float = 0.0,
    min_severity: str | None = None,
) -> pd.DataFrame:
    """One row per flag kind: how many flags, how many distinct listings,
    the average/max p_joint, and top_severity (the severity of whichever
    flag of this kind achieved max_p_joint, same max_by convention as
    property_rollup's own top_severity) - the volume-and-strength summary
    an overview needs before drilling into any individual table. Ordered
    by distinct-listing count (breadth), not raw flag count, so a kind
    that fires twice on the same handful of listings doesn't outrank one
    spread across many different properties.

    Same run_ids reasoning as property_rollup/review_queue: pass this
    run's full set, not every flag ever recorded. ``min_severity`` filters
    out flags below that level before aggregating, same as property_rollup's.
    """
    placeholders = ", ".join("?" for _ in run_ids)
    conditions = [f"run_id IN ({placeholders})", "p_joint >= ?"]
    params: list[object] = [*run_ids, min_score]
    if min_severity is not None:
        conditions.append(f"{_severity_rank_sql('severity')} >= ?")
        params.append(_SEVERITY_RANK[min_severity])
    return conn.execute(
        f"""
        SELECT kind,
               count(*) AS n_flags,
               count(DISTINCT listing_id) AS n_listings,
               avg(p_joint) AS avg_p_joint,
               max(p_joint) AS max_p_joint,
               max_by(severity, p_joint) AS top_severity
        FROM flags
        WHERE {" AND ".join(conditions)}
        GROUP BY kind
        ORDER BY n_listings DESC, max_p_joint DESC
        """,
        params,
    ).fetchdf()


def flag_severity_breakdown(
    conn: duckdb.DuckDBPyConnection,
    *,
    run_ids: list[str],
    min_score: float = 0.0,
    min_severity: str | None = None,
) -> pd.DataFrame:
    """One row per severity level: how many flags and how many distinct
    listings carry at least one flag at that severity. A listing with
    both a STRONG and an INFO flag counts under both rows here (this
    answers "how much STRONG-severity evidence exists", not "how many
    listings' WORST flag is STRONG" - property_rollup's top_severity is
    the right place for the latter).

    ``min_severity``, when given, drops rows below that level entirely
    (e.g. min_severity="review" never shows an "info" row at all) - same
    filter as property_rollup/flag_kind_breakdown, for a report that's
    asked to ignore INFO-tier noise everywhere at once.
    """
    placeholders = ", ".join("?" for _ in run_ids)
    conditions = [f"run_id IN ({placeholders})", "p_joint >= ?"]
    params: list[object] = [*run_ids, min_score]
    if min_severity is not None:
        conditions.append(f"{_severity_rank_sql('severity')} >= ?")
        params.append(_SEVERITY_RANK[min_severity])
    return conn.execute(
        f"""
        SELECT severity,
               count(*) AS n_flags,
               count(DISTINCT listing_id) AS n_listings
        FROM flags
        WHERE {" AND ".join(conditions)}
        GROUP BY severity
        ORDER BY CASE severity WHEN 'strong' THEN 0 WHEN 'review' THEN 1 ELSE 2 END
        """,
        params,
    ).fetchdf()


# A register holding under half of a council's own estimated licensable
# stock looks stale or badly incomplete; one holding notably more than
# expected suggests the estimate is out of date or the register still
# carries lapsed/duplicate entries the loader hasn't filtered - either way,
# worth a human's attention before trusting absence claims for that
# council. Hand-set like this codebase's other calibration constants
# (e.g. linkage.DEFAULT_PRIOR_ODDS) - there is no adjudicated-outcome
# dataset yet to derive them from; see plausibility_report's own docstring.
PLAUSIBLE_COVERAGE_RATIO_MIN = 0.5
PLAUSIBLE_COVERAGE_RATIO_MAX = 1.3


def load_stock_estimates(path: str | Path) -> dict[str, dict]:
    """Load data/hmo_stock_estimates.yaml - the same "external, hand-
    researched, must cite a source" data file shape as licensing.load_
    designations/schemes.yaml, applied to plausibility_report's stock
    estimates instead of licensing designations. Returns {council:
    {estimated_licensable_hmo_stock, source, as_of, notes}} - a council
    with a null estimate is included (not skipped), the same "no positive
    claim beats an unverified one" convention schemes.yaml already uses,
    so plausibility_report can report "no estimate available" rather than
    silently treating an unresearched council as having zero expected
    stock.
    """
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return {row["council"]: row for row in raw.get("estimates", [])}


def plausibility_report(
    conn: duckdb.DuckDBPyConnection, *, stock_estimates: dict[str, dict] | None = None
) -> pd.DataFrame:
    """CLAUDE.md backlog item 8: "licensed HMO count against estimated HMO
    stock per council will reveal a precision problem without adjudicating
    anything." This is the aggregate, register-level half of that check -
    no listing, flag or run_id involved, just "does the register we loaded
    for this council look like a plausible HMO register at all."

    One row per council with at least one loaded licence: ``n_licences``
    (register.py's ingest counts everything the loader kept, lapsed or not
    - this is a raw register size, not a "currently valid" count),
    ``snapshot_date`` (the register's own staleness floor - same value
    LicenceIndex.snapshot_date reports, scoped per council here), and
    ``n_listings_resolved`` (how many distinct, currently-scraped listings
    resolve to this council via store.postcode_areas - 0 whenever --resolve
    -councils has never been run for this council's postcodes, a real
    "not yet checked" gap, not evidence of anything).

    ``stock_estimates`` (typically load_stock_estimates(data/hmo_stock_
    estimates.yaml)) adds ``estimated_stock``, ``stock_source`` and
    ``coverage_ratio`` (n_licences / estimated_stock) when a council has
    one on record; ``plausible`` is then True/False against PLAUSIBLE_
    COVERAGE_RATIO_MIN/MAX, or None when there's no estimate to compare
    against - a None here means "not yet checkable", never "passed".
    Deliberately a ratio against the council's OWN register size, not a
    judgement about triage.py's flags or precision - see backlog item 8's
    own wording: this "reveals a precision problem without adjudicating
    anything", i.e. a red flag worth investigating, not a verdict.
    """
    df = conn.execute(
        """
        WITH council_licences AS (
            SELECT council, count(*) AS n_licences, min(snapshot_date) AS snapshot_date
            FROM licences
            GROUP BY council
        ),
        latest_listing AS (
            SELECT * FROM listings
            QUALIFY row_number() OVER (PARTITION BY listing_id ORDER BY seen DESC) = 1
        ),
        listing_council AS (
            SELECT l.listing_id, COALESCE(pa.council, pa_ow.council) AS council
            FROM latest_listing l
            LEFT JOIN postcode_areas pa ON pa.postcode = upper(l.postcode_outward || l.postcode_inward)
            LEFT JOIN postcode_areas pa_ow ON pa_ow.postcode = l.postcode_outward
        ),
        council_listings AS (
            SELECT council, count(*) AS n_listings
            FROM listing_council
            WHERE council IS NOT NULL
            GROUP BY council
        )
        SELECT cl.council, cl.n_licences, cl.snapshot_date,
               COALESCE(col.n_listings, 0) AS n_listings_resolved
        FROM council_licences cl
        LEFT JOIN council_listings col ON col.council = cl.council
        ORDER BY cl.council
        """
    ).fetchdf()

    if df.empty:
        return df.assign(estimated_stock=[], stock_source=[], coverage_ratio=[], plausible=[])

    stock_estimates = stock_estimates or {}
    rows = []
    for row in df.to_dict("records"):
        est = stock_estimates.get(row["council"]) or {}
        estimated_stock = est.get("estimated_licensable_hmo_stock")
        coverage_ratio = round(row["n_licences"] / estimated_stock, 3) if estimated_stock else None
        plausible = (
            PLAUSIBLE_COVERAGE_RATIO_MIN <= coverage_ratio <= PLAUSIBLE_COVERAGE_RATIO_MAX
            if coverage_ratio is not None
            else None
        )
        rows.append({
            **row,
            "estimated_stock": estimated_stock,
            "stock_source": est.get("source"),
            "coverage_ratio": coverage_ratio,
            "plausible": plausible,
        })
    return pd.DataFrame(rows)


def detect_relistings(conn: duckdb.DuckDBPyConnection, *, max_gap_days: int = 30) -> pd.DataFrame:
    """Candidate same-property relistings: two different listing_ids on the
    same street with matching bedrooms/property_type (and agent, when both
    have one) whose observation windows are disjoint but close together in
    time - one's last-seen date, then a gap, then the other's first-seen
    date.

    Uses ``agent`` (the landlord/agent display name), not ``landlord_id``,
    for the same reason _dedup_same_property does (see its docstring for
    the full real-data finding): landlord_id is numerically identical to
    the listing's own URL id on every real row checked, so it never equals
    across two different listing_ids even when they're genuinely the same
    landlord's relisting - using it here made the exclusion filter below
    fire on almost every real pair, silently suppressing nearly all
    relisting detection. ``same_landlord`` (the output column) means "same
    agent display name", not a verified identity match - kept under its
    original name for the report script, but that's what it actually
    reflects.

    This is exactly the kind of thing the ``listings`` table's append-only
    observation history exists for (see module docstring / backlog item 4:
    "the history is also evidence in its own right") - but it needs real
    longitudinal data to find anything: a store queried on the same day it
    was first populated finds nothing, by construction, since every
    listing's first_seen and last_seen are the same date.

    A relisting is not evidence of wrongdoing by itself. Normal churn (a
    room fills, that ad closes, a different room in the same house gets
    advertised weeks later) looks identical to this signal. It's a
    prioritisation aid, not a conclusion: worth a reviewer's attention
    because persistent relisting is one way a landlord could stay
    advertised while looking, at any single glance, like a fresh listing
    rather than a long-unlicensed one - not proof that's what happened here.
    """
    windows = conn.execute(
        "SELECT listing_id, street_key, postcode_outward, bedrooms, property_type, "
        "agent, min(seen) AS first_seen, max(seen) AS last_seen "
        "FROM listings WHERE street_key IS NOT NULL "
        "GROUP BY listing_id, street_key, postcode_outward, bedrooms, property_type, agent"
    ).fetchdf()
    if windows.empty:
        return windows.assign(
            earlier_listing_id=[], earlier_last_seen=[], later_listing_id=[],
            later_first_seen=[], gap_days=[], same_landlord=[],
        )

    rows: list[dict] = []
    group_cols = ["street_key", "postcode_outward", "bedrooms", "property_type"]
    for _, group in windows.groupby(group_cols, dropna=False):
        candidates = group.to_dict("records")
        for i, a in enumerate(candidates):
            for b in candidates[i + 1:]:
                if a["listing_id"] == b["listing_id"]:
                    continue
                if a["agent"] and b["agent"] and a["agent"] != b["agent"]:
                    continue  # known to be different advertisers: not a relisting
                earlier, later = (a, b) if a["last_seen"] <= b["first_seen"] else (b, a)
                if earlier["last_seen"] > later["first_seen"]:
                    continue  # overlapping windows: concurrent listings, not sequential relisting
                gap = (later["first_seen"] - earlier["last_seen"]).days
                # gap == 0 means both were observed on the same day - that's
                # two concurrent adverts (e.g. two different rooms in the
                # same house, both seen once), not a sequential relisting.
                # A relisting requires actual elapsed time with neither
                # listing_id observed in between.
                if 1 <= gap <= max_gap_days:
                    rows.append({
                        "street_key": a["street_key"], "postcode_outward": a["postcode_outward"],
                        "bedrooms": a["bedrooms"], "property_type": a["property_type"],
                        "earlier_listing_id": earlier["listing_id"], "earlier_last_seen": earlier["last_seen"],
                        "later_listing_id": later["listing_id"], "later_first_seen": later["first_seen"],
                        "gap_days": gap,
                        "same_landlord": bool(
                            earlier["agent"] and later["agent"]
                            and earlier["agent"] == later["agent"]
                        ),
                    })
    if not rows:
        # Real gap found via property_rollup's new relisting cross-
        # reference (_add_relisting_signal): pd.DataFrame([]) has NO
        # columns at all, unlike the windows.empty branch above (which
        # explicitly assigns them) - any caller indexing into this
        # result's own columns when it's empty would KeyError.
        return pd.DataFrame(columns=[
            "street_key", "postcode_outward", "bedrooms", "property_type",
            "earlier_listing_id", "earlier_last_seen", "later_listing_id",
            "later_first_seen", "gap_days", "same_landlord",
        ])
    return pd.DataFrame(rows).sort_values("gap_days")


def registers_needing_refresh(
    conn: duckdb.DuckDBPyConnection,
    *,
    as_of: dt.date | None = None,
    max_age_days: int = 180,
    target_councils: list[str] | None = None,
) -> pd.DataFrame:
    """Identify councils whose HMO register in the store is missing or older
    than ``max_age_days`` relative to ``as_of`` (defaults to today).

    Returns a DataFrame with columns ``[council, snapshot_date, n_licences,
    age_days, reason]`` where ``reason`` is ``'missing'`` (in
    ``target_councils`` or ``postcode_areas`` with no loaded register) or
    ``'stale'`` (loaded register's ``max(snapshot_date)`` is older than
    ``max_age_days``).
    """
    as_of = as_of or dt.date.today()
    reg_df = conn.execute(
        """
        SELECT council,
               max(snapshot_date) AS snapshot_date,
               max_by(n_licences, snapshot_date) AS n_licences
        FROM registers
        GROUP BY council
        """
    ).fetchdf()

    by_council: dict[str, dict] = {}
    for row in reg_df.to_dict("records"):
        snap = _to_date(row["snapshot_date"])
        by_council[str(row["council"])] = {
            "snapshot_date": snap,
            "n_licences": int(row["n_licences"] or 0),
        }

    candidates = set(by_council.keys())
    if target_councils:
        candidates |= set(target_councils)

    rows: list[dict] = []
    for council in sorted(candidates):
        info = by_council.get(council)
        if info is None or info["snapshot_date"] is None:
            rows.append({
                "council": council,
                "snapshot_date": None,
                "n_licences": 0,
                "age_days": None,
                "reason": "missing",
            })
            continue
        age_days = (as_of - info["snapshot_date"]).days
        if age_days > max_age_days:
            rows.append({
                "council": council,
                "snapshot_date": info["snapshot_date"],
                "n_licences": info["n_licences"],
                "age_days": age_days,
                "reason": "stale",
            })

    if not rows:
        return pd.DataFrame(columns=[
            "council", "snapshot_date", "n_licences", "age_days", "reason",
        ])
    out = pd.DataFrame(rows)
    out["_sort_missing"] = out["reason"].map(lambda r: 0 if r == "missing" else 1)
    out["_sort_age"] = out["age_days"].fillna(999999)
    out = out.sort_values(
        by=["_sort_missing", "_sort_age", "council"],
        ascending=[True, False, True],
    ).drop(columns=["_sort_missing", "_sort_age"]).reset_index(drop=True)
    return out


def upsert_foi_requests(conn: duckdb.DuckDBPyConnection, rows: list[dict]) -> int:
    """Record framed or submitted WhatDoTheyKnow FOI requests in ``foi_requests``.

    Idempotent on ``council``: re-running ``sync_wdtk_registers.py`` updates
    the council's latest request metadata and timestamp in place.
    """
    if not rows:
        return 0
    normalised = [
        {
            "council": str(r["council"]),
            "authority_slug": str(r["authority_slug"]),
            "request_title": str(r["request_title"]),
            "request_body": str(r["request_body"]),
            "prefilled_url": str(r["prefilled_url"]),
            "status": str(r.get("status") or "drafted"),
            "wdtk_request_slug": r.get("wdtk_request_slug"),
            "previous_snapshot_date": r.get("previous_snapshot_date"),
        }
        for r in rows
    ]
    df = pd.DataFrame(normalised)
    conn.register("_foi_rows", df)
    conn.execute(
        """
        INSERT INTO foi_requests (
            council, authority_slug, request_title, request_body,
            prefilled_url, status, wdtk_request_slug, previous_snapshot_date
        )
        SELECT council, authority_slug, request_title, request_body,
               prefilled_url, status, wdtk_request_slug, previous_snapshot_date
        FROM _foi_rows
        ON CONFLICT (council) DO UPDATE SET
            authority_slug = excluded.authority_slug,
            request_title = excluded.request_title,
            request_body = excluded.request_body,
            prefilled_url = excluded.prefilled_url,
            status = excluded.status,
            wdtk_request_slug = COALESCE(excluded.wdtk_request_slug, foi_requests.wdtk_request_slug),
            previous_snapshot_date = excluded.previous_snapshot_date,
            updated_at = now()
        """
    )
    conn.unregister("_foi_rows")
    return len(normalised)


def load_foi_requests(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Return all tracked WhatDoTheyKnow FOI requests ordered by council."""
    return conn.execute(
        "SELECT council, authority_slug, request_title, request_body, "
        "prefilled_url, status, wdtk_request_slug, previous_snapshot_date, "
        "created_at, updated_at FROM foi_requests ORDER BY council"
    ).fetchdf()


def upsert_streetview_verifications(conn: duckdb.DuckDBPyConnection, rows: list[dict]) -> int:
    """Persist Street View & OpenRent frontage verification rows in
    ``streetview_verifications`` (idempotent on ``listing_id``).
    """
    if not rows:
        return 0
    cols = [
        "listing_id",
        "status",
        "openrent_sv_lat",
        "openrent_sv_lng",
        "openrent_sv_heading",
        "openrent_sv_pitch",
        "panoid",
        "sv_reverse_address",
        "inferred_door_number",
        "ray_confirmed_uprn",
        "ray_lateral_offset_m",
        "ray_forward_dist_m",
        "has_exterior_photo",
        "exterior_photo_url",
        "exterior_confidence",
        "target_similarity",
        "contrast_panoid",
        "contrast_address",
        "contrast_similarity",
        "contrast_margin",
        "p_identity_before",
        "p_identity_after",
        "evidence_summary",
        "match_source",
        "door_licensed",
        "door_epc_bands",
        "candidate_cluster",
    ]
    normalised = [{c: r.get(c) for c in cols} for r in rows]
    df = pd.DataFrame(normalised)
    conn.register("_sv_rows", df)
    col_csv = ", ".join(cols)
    update_set = ", ".join(f"{c} = excluded.{c}" for c in cols if c != "listing_id")
    conn.execute(
        f"""
        INSERT INTO streetview_verifications ({col_csv}, verified_at)
        SELECT {col_csv}, (now() AT TIME ZONE 'UTC') FROM _sv_rows
        ON CONFLICT (listing_id) DO UPDATE SET
            {update_set},
            verified_at = (now() AT TIME ZONE 'UTC')
        """
    )
    conn.unregister("_sv_rows")
    return len(normalised)


def load_streetview_verifications(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Return all persisted Street View frontage verification records."""
    return conn.execute(
        "SELECT * FROM streetview_verifications ORDER BY verified_at DESC, listing_id"
    ).fetchdf()

