"""Tests for the DuckDB store. All in-memory (":memory:") - no filesystem
side effects, no network, per invariant 7."""

from __future__ import annotations

import datetime as dt
import json

import pandas as pd
import pytest

from landlord_radar.ingest import ColumnMapping, RegisterLoad
from landlord_radar.normalise import NormalisationStats, normalise_address
from landlord_radar.schema import EpcRecord, Flag, FlagKind, Licence, Listing, SchemeType, Severity, Tenure
from landlord_radar.councils import PostcodeArea
from landlord_radar.epc_register import LiveEpcResult
from landlord_radar.store import (
    _PROPERTY_CANDIDATE_KEY_SQL,
    calibration_pairs,
    connect,
    detect_relistings,
    flagged_landlord_concentration,
    insert_flags,
    lapsed_licences,
    flag_kind_breakdown,
    flag_severity_breakdown,
    list_pipeline_runs,
    exemptions_needing_fetch,
    live_epc_needing_fetch,
    load_epc_index,
    load_exemptions,
    load_licence_index,
    load_live_epc_results,
    load_postcode_areas,
    load_stock_estimates,
    load_uprn_index,
    pending_reviews,
    plausibility_report,
    portfolio_concentration,
    postcode_areas_needing_fetch,
    property_rollup,
    record_exemption_fetches,
    record_live_epc_fetches,
    record_postcode_area_fetches,
    record_reviews,
    rejection_reason_breakdown,
    review_queue,
    upsert_epc_records,
    upsert_exemptions,
    upsert_listings,
    upsert_live_epc_results,
    upsert_postcode_areas,
    upsert_register,
    upsert_uprn_points,
)
from landlord_radar.triage import TriageResult

SNAPSHOT = dt.date(2026, 9, 1)


def _licence(licence_id: str, address: str, **kw) -> Licence:
    base = dict(licence_id=licence_id, council="Leeds", address=normalise_address(address))
    base.update(kw)
    return Licence(**base)


def _register_load(licences: list[Licence], snapshot_date: dt.date = SNAPSHOT) -> RegisterLoad:
    return RegisterLoad(
        licences=licences, mapping=ColumnMapping(), stats=NormalisationStats(), snapshot_date=snapshot_date
    )


def test_connect_creates_all_tables():
    conn = connect(":memory:")
    tables = {
        r[0] for r in conn.execute("SELECT table_name FROM information_schema.tables").fetchall()
    }
    assert {"registers", "licences", "listings", "flags"} <= tables


def test_upsert_register_inserts_licences_and_provenance():
    conn = connect(":memory:")
    load = _register_load([
        _licence("HMO/001", "12 Ashfield Road, Leeds, LS6 1AA", max_persons=5),
        _licence("HMO/002", "30 Ashfield Road, Leeds, LS6 1AA", max_persons=4),
    ])
    upsert_register(conn, load, council="Leeds", source_path="fixture.csv")

    n_lic = conn.execute("SELECT count(*) FROM licences").fetchone()[0]
    assert n_lic == 2
    reg = conn.execute("SELECT council, snapshot_date, n_licences FROM registers").fetchone()
    assert reg == ("Leeds", SNAPSHOT, 2)


def test_upsert_register_twice_updates_in_place_not_duplicates():
    conn = connect(":memory:")
    load1 = _register_load([_licence("HMO/001", "12 Ashfield Road, Leeds, LS6 1AA", max_persons=5)])
    upsert_register(conn, load1, council="Leeds", source_path="v1.csv")

    load2 = _register_load([_licence("HMO/001", "12 Ashfield Road, Leeds, LS6 1AA", max_persons=6)])
    upsert_register(conn, load2, council="Leeds", source_path="v2.csv")

    rows = conn.execute("SELECT max_persons FROM licences WHERE licence_id = 'HMO/001'").fetchall()
    assert rows == [(6,)]


def test_upsert_listings_builds_observation_history_across_dates():
    conn = connect(":memory:")
    listing = Listing(
        listing_id="OR-1", source="openrent", address=normalise_address("1 Example Road, Leeds LS6 1AA"),
        seen=dt.date(2026, 9, 1), bedrooms=6,
    )
    upsert_listings(conn, [listing])
    listing2 = listing.model_copy(update={"seen": dt.date(2026, 9, 5), "rent_pcm": 2500})
    upsert_listings(conn, [listing2])

    rows = conn.execute("SELECT seen, rent_pcm FROM listings WHERE listing_id = 'OR-1' ORDER BY seen").fetchall()
    assert rows == [(dt.date(2026, 9, 1), None), (dt.date(2026, 9, 5), 2500.0)]


def test_upsert_listings_same_day_rerun_is_idempotent():
    conn = connect(":memory:")
    listing = Listing(
        listing_id="OR-1", source="openrent", address=normalise_address("1 Example Road, Leeds LS6 1AA"),
        seen=dt.date(2026, 9, 1), bedrooms=6,
    )
    upsert_listings(conn, [listing])
    upsert_listings(conn, [listing.model_copy(update={"bedrooms": 7})])

    rows = conn.execute("SELECT bedrooms FROM listings WHERE listing_id = 'OR-1'").fetchall()
    assert rows == [(7,)]


def test_load_licence_index_reconstructs_a_matchable_index():
    conn = connect(":memory:")
    load = _register_load([_licence("HMO/001", "12 Ashfield Road, Leeds, LS6 1AA", max_persons=5)])
    upsert_register(conn, load, council="Leeds", source_path="fixture.csv")

    index, licences = load_licence_index(conn)
    assert index.snapshot_date == SNAPSHOT
    matches = index.match(normalise_address("12 Ashfield Rd, Leeds LS6 1AA"))
    assert matches and matches[0].posterior > 0.5
    matched = licences[matches[0].licence_id]
    assert matched.licence_id == "HMO/001"
    assert matched.council == "Leeds"


def test_load_licence_index_filters_by_postcode_outward():
    conn = connect(":memory:")
    load = _register_load([
        _licence("HMO/001", "12 Ashfield Road, Leeds, LS6 1AA"),
        _licence("HMO/002", "1 Other Road, Bristol, BS1 1AA"),
    ])
    upsert_register(conn, load, council="Leeds", source_path="fixture.csv")

    index, licences = load_licence_index(conn, postcode_outward={"LS6"})
    assert set(licences) == {"Leeds:HMO/001"}
    matches = index.match(normalise_address("12 Ashfield Rd, Leeds LS6 1AA"))
    assert matches and matches[0].posterior > 0.5


def test_load_licence_index_snapshot_date_unaffected_by_the_filter():
    """LicenceIndex.snapshot_date is a global staleness floor across every
    loaded register - see load_licence_index's own docstring on why
    filtering the licence rows must not also narrow which register's
    snapshot_date sets that floor, or a caller filtered to one postcode
    area would see the index look fresher than the store actually is."""
    conn = connect(":memory:")
    upsert_register(
        conn, _register_load([_licence("HMO/001", "12 Ashfield Road, Leeds, LS6 1AA")], snapshot_date=dt.date(2020, 1, 1)),
        council="Leeds", source_path="leeds.csv",
    )
    upsert_register(
        conn, _register_load([_licence("HMO/002", "1 Other Road, Bristol, BS1 1AA")], snapshot_date=dt.date(2026, 1, 1)),
        council="Bristol", source_path="bristol.csv",
    )
    index, _ = load_licence_index(conn, postcode_outward={"BS1"})
    assert index.snapshot_date == dt.date(2020, 1, 1)  # the OLDEST register overall, not just BS1's own


def test_load_licence_index_covered_postcode_outward_stays_global_even_when_the_filter_matches_nothing():
    """Real regression found and fixed this session: filtering to a
    postcode_outward set the register doesn't cover at all (e.g. every
    listing in this batch is Bristol, but only Leeds is registered) used
    to leave index.covered_postcode_outward EMPTY - which linkage.
    absence_posterior's no_coverage gate reads as "unknown, don't gate"
    rather than "definitely not covered", the opposite of what's true here
    and a real false-positive source (pinned end-to-end by test_run_
    openrent_pipeline.py::test_out_of_area_listing_produces_no_absence_
    flags). covered_postcode_outward must reflect the FULL store's
    coverage regardless of how narrow this particular filtered call is."""
    conn = connect(":memory:")
    upsert_register(
        conn, _register_load([_licence("HMO/001", "12 Ashfield Road, Leeds, LS6 1AA")]),
        council="Leeds", source_path="leeds.csv",
    )
    index, licences = load_licence_index(conn, postcode_outward={"BS1"})
    assert licences == {}  # the filtered load itself correctly finds nothing for BS1
    assert "LS6" in index.covered_postcode_outward  # but global coverage still reflects the real register
    assert "BS1" not in index.covered_postcode_outward


def test_lapsed_licences_filters_and_orders_by_expiry():
    conn = connect(":memory:")
    load = _register_load([
        _licence("HMO/A", "1 Example Road, Leeds, LS6 1AA", expires=dt.date(2025, 1, 1)),
        _licence("HMO/B", "2 Example Road, Leeds, LS6 1AA", expires=dt.date(2026, 12, 1)),
        _licence("HMO/C", "3 Example Road, Leeds, LS6 1AA", expires=dt.date(2025, 6, 1)),
    ])
    upsert_register(conn, load, council="Leeds", source_path="fixture.csv")

    df = lapsed_licences(conn, as_of=dt.date(2026, 9, 1))
    assert list(df["licence_id"]) == ["HMO/C", "HMO/A"]  # both lapsed, most-recently-lapsed first


def test_portfolio_concentration_counts_per_holder():
    conn = connect(":memory:")
    load = _register_load([
        _licence("HMO/A", "1 Example Road, Leeds, LS6 1AA", licence_holder="Big Landlord Ltd"),
        _licence("HMO/B", "2 Example Road, Leeds, LS6 1AA", licence_holder="Big Landlord Ltd"),
        _licence("HMO/C", "3 Example Road, Leeds, LS6 1AA", licence_holder="Small Landlord"),
    ])
    upsert_register(conn, load, council="Leeds", source_path="fixture.csv")

    df = portfolio_concentration(conn, top_n=5)
    top = df.iloc[0]
    assert top["licence_holder"] == "Big Landlord Ltd"
    assert top["n_licences"] == 2


def test_insert_flags_and_review_queue_roundtrip():
    conn = connect(":memory:")
    listing = Listing(
        listing_id="OR-1", source="openrent", address=normalise_address("1 Example Road, Leeds LS6 1AA"),
        seen=dt.date(2026, 9, 1), bedrooms=6, tenure=Tenure.ROOM_ONLY,
    )
    flag = Flag(
        listing_id="OR-1", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.9, p_breach=0.9,
        severity=Severity.STRONG, evidence=["no licence on street"], statute="Housing Act 2004 s.72(1)",
    )
    result = TriageResult(listing=listing, flags=[flag], best_match=None, absence=None)

    n = insert_flags(conn, "run-1", [result])
    assert n == 1

    df = review_queue(conn, min_score=0.5)
    assert len(df) == 1
    assert df.iloc[0]["listing_id"] == "OR-1"
    assert df.iloc[0]["p_joint"] == pytest.approx(0.81, rel=1e-3)
    assert bool(df.iloc[0]["stale_ground_truth"]) is False


def test_stale_ground_truth_flag_round_trips_through_the_store():
    conn = connect(":memory:")
    listing = Listing(
        listing_id="OR-3", source="openrent", address=normalise_address("3 Example Road, Leeds LS6 1AA"),
        seen=dt.date(2026, 9, 1),
    )
    flag = Flag(
        listing_id="OR-3", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.5, p_breach=0.9,
        severity=Severity.REVIEW, evidence=["PROVISIONAL: ..."], stale_ground_truth=True,
    )
    result = TriageResult(listing=listing, flags=[flag], best_match=None, absence=None)
    insert_flags(conn, "run-1", [result])

    df = review_queue(conn, min_score=0.1)
    assert bool(df.iloc[0]["stale_ground_truth"]) is True


def test_review_queue_run_id_filter_excludes_superseded_runs():
    """A listing flagged by an older run must not resurface in a later
    run's report just because nothing newer re-inserted a row for it - the
    bug this pins: querying without a run_id filter treats "no fresher row"
    as "still flagged", when a fixed bug or updated register may mean the
    current code would no longer flag it at all."""
    conn = connect(":memory:")
    listing = Listing(
        listing_id="OR-4", source="openrent", address=normalise_address("4 Example Road, Leeds LS6 1AA"),
        seen=dt.date(2026, 9, 1),
    )
    flag = Flag(
        listing_id="OR-4", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.9, p_breach=0.9,
        severity=Severity.STRONG, evidence=["from an older, since-corrected run"],
        statute="Housing Act 2004 s.72(1)",
    )
    result = TriageResult(listing=listing, flags=[flag], best_match=None, absence=None)
    insert_flags(conn, "run-old", [result])

    # A later run re-evaluates the same listing and produces nothing (e.g.
    # a coverage-gate fix now correctly suppresses it) - no new row for
    # OR-4/no_licence_mandatory is ever inserted.
    assert review_queue(conn, min_score=0.1).iloc[0]["listing_id"] == "OR-4"
    assert review_queue(conn, min_score=0.1, run_id="run-new").empty


def test_review_queue_includes_covering_council_and_snapshot_date():
    conn = connect(":memory:")
    upsert_register(
        conn,
        _register_load([_licence("HMO/001", "12 Ashfield Road, Leeds, LS6 1AA")]),
        council="Leeds", source_path="fixture.csv",
    )
    listing = Listing(
        listing_id="OR-7", source="openrent", address=normalise_address("7 Example Road, Leeds LS6 1AA"),
        seen=dt.date(2026, 9, 1),
    )
    flag = Flag(listing_id="OR-7", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.9, p_breach=0.9)
    upsert_listings(conn, [listing])
    insert_flags(conn, "run-1", [TriageResult(listing=listing, flags=[flag], best_match=None, absence=None)])

    row = review_queue(conn, min_score=0.1).iloc[0]
    assert row["council"] == "Leeds"
    # DuckDB's fetchdf() returns DATE columns as pandas Timestamp, not
    # datetime.date (same behaviour store._to_date exists to normalise
    # elsewhere) - review_queue/property_rollup return the raw column, so
    # callers compare via .date() rather than expecting a plain date back.
    assert row["register_snapshot_date"].date() == SNAPSHOT


def test_review_queue_property_candidate_id_matches_across_the_same_property():
    """review_queue stays one row per FLAG (unlike property_rollup, which
    groups by it) - property_candidate_id is added purely as context so a
    reviewer can see two flag rows belong to the same underlying property
    without cross-referencing property_rollup separately."""
    conn = connect(":memory:")
    a = _flagged_listing("A", "Aldwych Road", "Tom E.")
    b = _flagged_listing("B", "Aldwych Road", "Tom E.")
    c = _flagged_listing("C", "Beckett Road", "Tom E.")
    for listing in (a, b, c):
        flag = Flag(listing_id=listing.listing_id, kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.9, p_breach=0.9)
        _insert_flags(conn, "run-1", listing, [flag])

    df = review_queue(conn, min_score=0.1)
    by_id = df.set_index("listing_id")["property_candidate_id"]
    assert by_id["A"] == by_id["B"]
    assert by_id["A"] != by_id["C"]


def test_review_queue_prefers_resolved_council_over_the_covering_proxy():
    """A cached councils.py resolution (the authoritative local authority)
    must win over the covering CTE's coarser "which council's licences
    happen to share this postcode-outward code" proxy - see review_queue's
    own docstring on why. register_snapshot_date is unaffected: it's a
    register-freshness statement, not an authority lookup, so it keeps
    coming from the covering CTE regardless."""
    conn = connect(":memory:")
    upsert_register(
        conn,
        _register_load([_licence("HMO/001", "12 Ashfield Road, Leeds, LS6 1AA")]),
        council="Leeds", source_path="fixture.csv",
    )
    listing = Listing(
        listing_id="OR-7", source="openrent", address=normalise_address("7 Example Road, Leeds LS6 1AA"),
        seen=dt.date(2026, 9, 1),
    )
    flag = Flag(listing_id="OR-7", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.9, p_breach=0.9)
    upsert_listings(conn, [listing])
    insert_flags(conn, "run-1", [TriageResult(listing=listing, flags=[flag], best_match=None, absence=None)])
    upsert_postcode_areas(conn, [_postcode_area(postcode="LS61AA", council="Leeds City Council")])

    row = review_queue(conn, min_score=0.1).iloc[0]
    assert row["council"] == "Leeds City Council"
    assert row["register_snapshot_date"].date() == SNAPSHOT


def test_review_queue_falls_back_to_outward_only_resolution_when_no_full_postcode_cached():
    """The common real case (see councils.py's module docstring): a
    listing carries no inward code, so only the outward-only fallback
    (councils.fetch_outcode_areas) can ever be cached for it - must still
    beat the coarser covering-CTE proxy."""
    conn = connect(":memory:")
    upsert_register(
        conn,
        _register_load([_licence("HMO/001", "12 Ashfield Road, Leeds, LS6 1AA")]),
        council="Leeds", source_path="fixture.csv",
    )
    listing = Listing(
        listing_id="OR-7", source="openrent",
        address=normalise_address("7 Example Road, Leeds LS6"),  # no inward code
        seen=dt.date(2026, 9, 1),
    )
    flag = Flag(listing_id="OR-7", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.9, p_breach=0.9)
    upsert_listings(conn, [listing])
    insert_flags(conn, "run-1", [TriageResult(listing=listing, flags=[flag], best_match=None, absence=None)])
    upsert_postcode_areas(conn, [_postcode_area(postcode="LS6", council="Leeds City Council", ward=None, ward_code=None)])

    row = review_queue(conn, min_score=0.1).iloc[0]
    assert row["council"] == "Leeds City Council"


def test_review_queue_falls_back_to_covering_proxy_when_no_resolution_cached():
    conn = connect(":memory:")
    upsert_register(
        conn,
        _register_load([_licence("HMO/001", "12 Ashfield Road, Leeds, LS6 1AA")]),
        council="Leeds", source_path="fixture.csv",
    )
    listing = Listing(
        listing_id="OR-7", source="openrent", address=normalise_address("7 Example Road, Leeds LS6 1AA"),
        seen=dt.date(2026, 9, 1),
    )
    flag = Flag(listing_id="OR-7", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.9, p_breach=0.9)
    upsert_listings(conn, [listing])
    insert_flags(conn, "run-1", [TriageResult(listing=listing, flags=[flag], best_match=None, absence=None)])

    assert review_queue(conn, min_score=0.1).iloc[0]["council"] == "Leeds"


def test_review_queue_breaks_p_joint_ties_by_corroboration():
    """Two listings tied on p_joint - the common case for the dominant
    absence-based flag kind on real data, since p_identity/p_breach there
    are address-independent constants for every street-only, zero-licence
    listing sharing one register snapshot (see review_queue's own
    docstring) - must not fall back to arbitrary storage order. The one
    with a second, independently-sourced flag kind corroborating it should
    rank first."""
    conn = connect(":memory:")
    single = Listing(
        listing_id="OR-5", source="openrent", address=normalise_address("5 Example Road, Leeds LS6 1AA"),
        seen=dt.date(2026, 9, 1),
    )
    corroborated = Listing(
        listing_id="OR-6", source="openrent", address=normalise_address("6 Example Road, Leeds LS6 1AA"),
        seen=dt.date(2026, 9, 1),
    )
    tied_p_joint = dict(p_identity=0.5, p_breach=0.6, severity=Severity.REVIEW)
    insert_flags(conn, "run-1", [
        TriageResult(
            listing=single,
            flags=[Flag(listing_id="OR-5", kind=FlagKind.NO_LICENCE_MANDATORY, **tied_p_joint)],
            best_match=None, absence=None,
        ),
        TriageResult(
            listing=corroborated,
            flags=[
                Flag(listing_id="OR-6", kind=FlagKind.NO_LICENCE_MANDATORY, **tied_p_joint),
                Flag(listing_id="OR-6", kind=FlagKind.UNDERSIZED_ROOM_INDICATOR, p_identity=1.0, p_breach=0.3),
            ],
            best_match=None, absence=None,
        ),
    ])

    df = review_queue(conn, min_score=0.1)
    mandatory_rows = df[df["kind"] == "no_licence_mandatory"]
    assert mandatory_rows.iloc[0]["p_joint"] == mandatory_rows.iloc[1]["p_joint"]  # genuinely tied
    assert mandatory_rows.iloc[0]["listing_id"] == "OR-6"
    assert mandatory_rows.iloc[0]["n_distinct_kinds"] == 2
    assert mandatory_rows.iloc[1]["n_distinct_kinds"] == 1


def test_review_queue_respects_min_score():
    conn = connect(":memory:")
    listing = Listing(
        listing_id="OR-2", source="openrent", address=normalise_address("2 Example Road, Leeds LS6 1AA"),
        seen=dt.date(2026, 9, 1),
    )
    weak_flag = Flag(listing_id="OR-2", kind=FlagKind.MEES_BREACH, p_identity=1.0, p_breach=0.2)
    result = TriageResult(listing=listing, flags=[weak_flag], best_match=None, absence=None)
    insert_flags(conn, "run-1", [result])

    assert review_queue(conn, min_score=0.5).empty


def _listing_for_relisting(listing_id: str, seen: dt.date, *, agent: str | None = None) -> Listing:
    return Listing(
        listing_id=listing_id, source="openrent",
        address=normalise_address("Example Road, Leeds LS6"),
        seen=seen, bedrooms=6, property_type="House", agent=agent,
    )


def test_detect_relistings_finds_a_disjoint_close_pair():
    conn = connect(":memory:")
    upsert_listings(conn, [_listing_for_relisting("A", dt.date(2026, 1, 1))])
    upsert_listings(conn, [_listing_for_relisting("A", dt.date(2026, 1, 5))])  # A's window: 1-5 Jan
    upsert_listings(conn, [_listing_for_relisting("B", dt.date(2026, 1, 10))])  # B starts 5 days after A ends

    df = detect_relistings(conn, max_gap_days=30)
    assert len(df) == 1
    row = df.iloc[0]
    assert {row["earlier_listing_id"], row["later_listing_id"]} == {"A", "B"}
    assert row["gap_days"] == 5


def test_detect_relistings_ignores_same_day_pairs():
    """Two different listing_ids on the same street/beds/type, both only
    ever observed on the SAME day, are two concurrent room-ads (or a
    scraper artifact), not a relisting - a relisting needs actual elapsed
    time with neither ad visible in between. gap_days == 0 must not count."""
    conn = connect(":memory:")
    upsert_listings(conn, [
        _listing_for_relisting("A", dt.date(2026, 1, 1)),
        _listing_for_relisting("B", dt.date(2026, 1, 1)),
    ])
    assert detect_relistings(conn).empty


def test_detect_relistings_ignores_overlapping_windows():
    """Two listings both being observed at the same time are concurrent
    (e.g. two rooms in one house currently advertised together), not a
    sequential relisting."""
    conn = connect(":memory:")
    upsert_listings(conn, [_listing_for_relisting("A", dt.date(2026, 1, 1))])
    upsert_listings(conn, [_listing_for_relisting("A", dt.date(2026, 1, 10))])  # A: 1-10 Jan
    upsert_listings(conn, [_listing_for_relisting("B", dt.date(2026, 1, 5))])  # B starts inside A's window

    assert detect_relistings(conn).empty


def test_detect_relistings_respects_max_gap_days():
    conn = connect(":memory:")
    upsert_listings(conn, [_listing_for_relisting("A", dt.date(2026, 1, 1))])
    upsert_listings(conn, [_listing_for_relisting("B", dt.date(2026, 6, 1))])  # ~150 days later

    assert detect_relistings(conn, max_gap_days=30).empty
    assert not detect_relistings(conn, max_gap_days=200).empty


def test_detect_relistings_excludes_pairs_with_different_known_landlords():
    conn = connect(":memory:")
    upsert_listings(conn, [_listing_for_relisting("A", dt.date(2026, 1, 1), agent="Tom E.")])
    upsert_listings(conn, [_listing_for_relisting("B", dt.date(2026, 1, 10), agent="Sarah S.")])

    assert detect_relistings(conn).empty


def test_detect_relistings_flags_same_landlord_when_known():
    conn = connect(":memory:")
    upsert_listings(conn, [_listing_for_relisting("A", dt.date(2026, 1, 1), agent="Tom E.")])
    upsert_listings(conn, [_listing_for_relisting("B", dt.date(2026, 1, 10), agent="Tom E.")])

    df = detect_relistings(conn)
    assert len(df) == 1
    assert bool(df.iloc[0]["same_landlord"]) is True


def test_detect_relistings_not_defeated_by_a_per_listing_landlord_id():
    """Real-data regression: landlord_id must play no part in this
    exclusion filter - see detect_relistings' own docstring for the
    real-data finding it's always unique per listing, which would
    otherwise silently suppress almost every relisting detection."""
    conn = connect(":memory:")
    upsert_listings(conn, [Listing(
        listing_id="A", source="openrent", address=normalise_address("Example Road, Leeds LS6"),
        seen=dt.date(2026, 1, 1), bedrooms=6, property_type="House", landlord_id="3001", agent="Tom E.",
    )])
    upsert_listings(conn, [Listing(
        listing_id="B", source="openrent", address=normalise_address("Example Road, Leeds LS6"),
        seen=dt.date(2026, 1, 10), bedrooms=6, property_type="House", landlord_id="3002", agent="Tom E.",
    )])
    assert len(detect_relistings(conn)) == 1


def test_detect_relistings_empty_store_returns_empty_dataframe():
    conn = connect(":memory:")
    assert detect_relistings(conn).empty


def _epc(lmk_key: str, address: str, **kw) -> EpcRecord:
    base = dict(lmk_key=lmk_key, address=normalise_address(address))
    base.update(kw)
    return EpcRecord(**base)


def test_upsert_and_load_epc_index_roundtrip():
    """The precompute cache: an EpcRecord round-trips through the store
    with its CanonAddress fields intact, with no re-run of
    normalise_address on the read side (load_epc_index rebuilds
    CanonAddress straight from the stored columns)."""
    conn = connect(":memory:")
    records = [
        _epc("EPC1", "12 Example Road, Leeds, LS6 1AA", uprn="100", habitable_rooms=5,
             current_band="D", total_floor_area=85.4),
        _epc("EPC2", "1 Other Road, Bristol, BS1 1AA", uprn="200", habitable_rooms=3),
    ]
    n = upsert_epc_records(conn, records)
    assert n == 2

    index, by_key = load_epc_index(conn)
    assert len(index) == 2
    assert by_key["EPC1"].habitable_rooms == 5
    assert by_key["EPC1"].current_band == "D"
    assert by_key["EPC1"].address.street_key == "example rd"


def test_load_epc_index_filters_by_postcode_outward():
    conn = connect(":memory:")
    upsert_epc_records(conn, [
        _epc("EPC1", "12 Example Road, Leeds, LS6 1AA"),
        _epc("EPC2", "1 Other Road, Bristol, BS1 1AA"),
    ])
    index, by_key = load_epc_index(conn, postcode_outward={"LS6"})
    assert set(by_key) == {"EPC1"}
    assert len(index) == 1


def test_upsert_epc_records_upserts_on_lmk_key():
    conn = connect(":memory:")
    upsert_epc_records(conn, [_epc("EPC1", "12 Example Road, Leeds, LS6 1AA", current_band="D")])
    upsert_epc_records(conn, [_epc("EPC1", "12 Example Road, Leeds, LS6 1AA", current_band="B")])

    _, by_key = load_epc_index(conn)
    assert len(by_key) == 1
    assert by_key["EPC1"].current_band == "B"


def test_upsert_epc_records_empty_list_is_a_noop():
    conn = connect(":memory:")
    assert upsert_epc_records(conn, []) == 0


def test_upsert_and_load_uprn_index_roundtrip():
    conn = connect(":memory:")
    points = pd.DataFrame([
        {"uprn": "1", "easting": 358260.99, "northing": 172796.83, "lat": 51.4526038, "lng": -2.6020703},
        {"uprn": "26", "easting": 352967.00, "northing": 181077.00, "lat": 51.5266333, "lng": -2.6793612},
    ])
    n = upsert_uprn_points(conn, points)
    assert n == 2

    index = load_uprn_index(conn)
    assert len(index) == 2
    candidates = index.candidates_within(358260.99, 172796.83, radius_m=1.0)
    assert candidates[0][0] == "1"


def test_load_uprn_index_filters_by_grid_cells():
    conn = connect(":memory:")
    points = pd.DataFrame([
        {"uprn": "1", "easting": 358260.99, "northing": 172796.83, "lat": 51.4526038, "lng": -2.6020703},  # Bristol
        {"uprn": "131000016", "easting": 256243.00, "northing": 659751.00, "lat": 55.8095646, "lng": -4.2954352},  # Glasgow
    ])
    upsert_uprn_points(conn, points)
    from landlord_radar.uprn import grid_cells
    bristol_cells = grid_cells([(51.4526038, -2.6020703)])
    index = load_uprn_index(conn, cells=bristol_cells)
    assert len(index) == 1


def test_load_uprn_index_filters_by_multiple_grid_cells():
    """A single min/max bounding box over a scattered set of points covers
    most of the country - see uprn.grid_cells' own docstring for the real
    numbers behind why this module uses a grid-cell hash join instead.
    load_uprn_index must correctly filter against several distinct,
    widely-separated cells at once."""
    conn = connect(":memory:")
    points = pd.DataFrame([
        {"uprn": "1", "easting": 358260.99, "northing": 172796.83, "lat": 51.4526038, "lng": -2.6020703},  # Bristol
        {"uprn": "131000016", "easting": 256243.00, "northing": 659751.00, "lat": 55.8095646, "lng": -4.2954352},  # Glasgow
        {"uprn": "999", "easting": 530549.00, "northing": 180262.00, "lat": 51.5062203, "lng": -0.1203262},  # London
    ])
    upsert_uprn_points(conn, points)
    from landlord_radar.uprn import grid_cells
    cells = grid_cells([(51.4526038, -2.6020703), (55.8095646, -4.2954352)])  # Bristol + Glasgow, London excluded
    index = load_uprn_index(conn, cells=cells)
    assert len(index) == 2


def test_upsert_uprn_points_upserts_on_uprn():
    conn = connect(":memory:")
    upsert_uprn_points(conn, pd.DataFrame([
        {"uprn": "1", "easting": 100.0, "northing": 100.0, "lat": 51.0, "lng": -2.0},
    ]))
    upsert_uprn_points(conn, pd.DataFrame([
        {"uprn": "1", "easting": 200.0, "northing": 200.0, "lat": 51.0, "lng": -2.0},
    ]))
    index = load_uprn_index(conn)
    assert len(index) == 1
    candidates = index.candidates_within(200.0, 200.0, radius_m=1.0)
    assert candidates and candidates[0][0] == "1"


def test_upsert_uprn_points_empty_dataframe_is_a_noop():
    conn = connect(":memory:")
    empty = pd.DataFrame(columns=["uprn", "easting", "northing", "lat", "lng"])
    assert upsert_uprn_points(conn, empty) == 0


def _exemption(**kw):
    from landlord_radar.exemptions import Exemption
    base = dict(
        exemption_id="EX1", reference="0102532",
        address=normalise_address("12 Ashfield Road, Leeds, LS6 1AA"),
        landlord_name=None, registered_date=dt.date(2025, 11, 22),
    )
    base.update(kw)
    return Exemption(**base)


def test_upsert_and_load_exemptions_roundtrip():
    conn = connect(":memory:")
    n = upsert_exemptions(conn, [_exemption()])
    assert n == 1

    loaded = load_exemptions(conn)
    assert len(loaded) == 1
    rec = loaded[0]
    assert rec.exemption_id == "EX1"
    assert rec.reference == "0102532"
    assert rec.address.street_key == "ashfield rd"
    assert rec.address.primary_number == 12
    assert rec.registered_date == dt.date(2025, 11, 22)


def test_load_exemptions_filters_by_postcode_outward():
    conn = connect(":memory:")
    upsert_exemptions(conn, [
        _exemption(exemption_id="EX1", address=normalise_address("12 Ashfield Road, Leeds, LS6 1AA")),
        _exemption(exemption_id="EX2", address=normalise_address("1 Other Road, Bristol, BS1 1AA")),
    ])
    loaded = load_exemptions(conn, postcode_outward={"LS6"})
    assert {e.exemption_id for e in loaded} == {"EX1"}


def test_upsert_exemptions_upserts_on_exemption_id():
    conn = connect(":memory:")
    upsert_exemptions(conn, [_exemption(landlord_name="Old Name")])
    upsert_exemptions(conn, [_exemption(landlord_name="New Name")])

    loaded = load_exemptions(conn)
    assert len(loaded) == 1
    assert loaded[0].landlord_name == "New Name"


def test_upsert_exemptions_empty_list_is_a_noop():
    conn = connect(":memory:")
    assert upsert_exemptions(conn, []) == 0


def test_exemptions_needing_fetch_returns_never_fetched_areas():
    conn = connect(":memory:")
    assert exemptions_needing_fetch(conn, {"LS6", "M14"}) == {"LS6", "M14"}


def test_exemptions_needing_fetch_skips_a_recently_fetched_area():
    conn = connect(":memory:")
    record_exemption_fetches(conn, {"LS6"})
    assert exemptions_needing_fetch(conn, {"LS6", "M14"}, max_age_days=30) == {"M14"}


def test_exemptions_needing_fetch_refetches_a_stale_area():
    """A fetch older than max_age_days must be treated as needing a
    fresh check again - not "once fetched, forever done" by default."""
    conn = connect(":memory:")
    record_exemption_fetches(conn, {"LS6"})
    conn.execute("UPDATE exemption_fetches SET fetched_at = now() - INTERVAL 40 DAY")
    assert exemptions_needing_fetch(conn, {"LS6"}, max_age_days=30) == {"LS6"}


def test_exemptions_needing_fetch_max_age_none_never_refetches():
    """The literal 'exemptions are never revoked' reading: once an area
    has been checked at all, it's never re-fetched, however old."""
    conn = connect(":memory:")
    record_exemption_fetches(conn, {"LS6"})
    conn.execute("UPDATE exemption_fetches SET fetched_at = now() - INTERVAL 400 DAY")
    assert exemptions_needing_fetch(conn, {"LS6"}, max_age_days=None) == set()


def test_record_exemption_fetches_upserts_the_latest_timestamp():
    conn = connect(":memory:")
    record_exemption_fetches(conn, {"LS6"})
    conn.execute("UPDATE exemption_fetches SET fetched_at = now() - INTERVAL 40 DAY")
    assert exemptions_needing_fetch(conn, {"LS6"}, max_age_days=30) == {"LS6"}
    record_exemption_fetches(conn, {"LS6"})  # re-recorded just now
    assert exemptions_needing_fetch(conn, {"LS6"}, max_age_days=30) == set()


def test_record_exemption_fetches_empty_set_is_a_noop():
    conn = connect(":memory:")
    record_exemption_fetches(conn, set())  # must not raise
    assert exemptions_needing_fetch(conn, {"LS6"}) == {"LS6"}


def test_exemptions_needing_fetch_empty_input_returns_empty():
    conn = connect(":memory:")
    assert exemptions_needing_fetch(conn, set()) == set()


def _postcode_area(postcode: str = "SW1A1AA", **kw) -> PostcodeArea:
    base = dict(
        postcode=postcode, council="Westminster", council_code="E09000033",
        ward="St James's", ward_code="E05013806", easting=529090.0, northing=179645.0,
    )
    base.update(kw)
    return PostcodeArea(**base)


def test_upsert_and_load_postcode_areas_round_trips():
    conn = connect(":memory:")
    upsert_postcode_areas(conn, [_postcode_area()])
    loaded = load_postcode_areas(conn)
    assert loaded["SW1A1AA"].council == "Westminster"
    assert loaded["SW1A1AA"].ward == "St James's"


def test_load_postcode_areas_filters_by_postcode_and_normalises_the_lookup_key():
    conn = connect(":memory:")
    upsert_postcode_areas(conn, [_postcode_area(), _postcode_area(postcode="S174HY", council="Sheffield")])
    loaded = load_postcode_areas(conn, postcodes={"sw1a 1aa"})
    assert set(loaded) == {"SW1A1AA"}


def test_upsert_postcode_areas_upserts_on_postcode():
    conn = connect(":memory:")
    upsert_postcode_areas(conn, [_postcode_area(council="Old Council")])
    upsert_postcode_areas(conn, [_postcode_area(council="New Council")])
    loaded = load_postcode_areas(conn)
    assert len(loaded) == 1
    assert loaded["SW1A1AA"].council == "New Council"


def test_upsert_postcode_areas_empty_list_is_a_noop():
    conn = connect(":memory:")
    assert upsert_postcode_areas(conn, []) == 0


def test_postcode_areas_needing_fetch_returns_never_fetched_postcodes():
    conn = connect(":memory:")
    assert postcode_areas_needing_fetch(conn, {"SW1A 1AA", "S17 4HY"}) == {"SW1A1AA", "S174HY"}


def test_postcode_areas_needing_fetch_skips_an_already_fetched_postcode():
    conn = connect(":memory:")
    record_postcode_area_fetches(conn, {"SW1A 1AA"})
    assert postcode_areas_needing_fetch(conn, {"SW1A 1AA", "S17 4HY"}) == {"S174HY"}


def test_postcode_areas_needing_fetch_never_expires_a_cached_postcode():
    """Unlike exemptions_needing_fetch, there is no max-age window here -
    council/ward boundaries don't change on any schedule worth polling."""
    conn = connect(":memory:")
    record_postcode_area_fetches(conn, {"SW1A 1AA"})
    conn.execute("UPDATE postcode_area_fetches SET fetched_at = now() - INTERVAL 4000 DAY")
    assert postcode_areas_needing_fetch(conn, {"SW1A 1AA"}) == set()


def test_postcode_areas_needing_fetch_empty_input_returns_empty():
    conn = connect(":memory:")
    assert postcode_areas_needing_fetch(conn, set()) == set()


def test_record_postcode_area_fetches_empty_set_is_a_noop():
    conn = connect(":memory:")
    record_postcode_area_fetches(conn, set())  # must not raise
    assert postcode_areas_needing_fetch(conn, {"SW1A 1AA"}) == {"SW1A1AA"}


def _live_epc_result(url: str = "https://find-energy-certificate.service.gov.uk/energy-certificate/1", **kw) -> LiveEpcResult:
    base = dict(certificate_url=url, address_raw="12 Ashfield Road, Leeds, LS6 1AA", rating="D", valid_until=dt.date(2030, 1, 1), expired=False)
    base.update(kw)
    return LiveEpcResult(**base)


def test_upsert_and_load_live_epc_results_round_trips():
    conn = connect(":memory:")
    upsert_live_epc_results(conn, "pc:LS61AA", [_live_epc_result()])
    loaded = load_live_epc_results(conn, {"pc:LS61AA"})
    assert loaded["pc:LS61AA"][0].rating == "D"
    assert loaded["pc:LS61AA"][0].valid_until == dt.date(2030, 1, 1)


def test_load_live_epc_results_omits_a_search_key_with_no_cached_rows():
    conn = connect(":memory:")
    assert load_live_epc_results(conn, {"pc:LS61AA"}) == {}


def test_upsert_live_epc_results_replaces_the_whole_row_set_for_that_key():
    """A re-search must drop a certificate that no longer appears, not
    just add/update rows - see live_epc_results' own schema comment."""
    conn = connect(":memory:")
    upsert_live_epc_results(conn, "st:Ashfield Road|Leeds", [
        _live_epc_result(url=".../1"), _live_epc_result(url=".../2"),
    ])
    upsert_live_epc_results(conn, "st:Ashfield Road|Leeds", [_live_epc_result(url=".../1", rating="B")])
    loaded = load_live_epc_results(conn, {"st:Ashfield Road|Leeds"})
    assert len(loaded["st:Ashfield Road|Leeds"]) == 1
    assert loaded["st:Ashfield Road|Leeds"][0].rating == "B"


def test_upsert_live_epc_results_empty_list_still_clears_a_stale_row_set():
    conn = connect(":memory:")
    upsert_live_epc_results(conn, "pc:LS61AA", [_live_epc_result()])
    upsert_live_epc_results(conn, "pc:LS61AA", [])
    assert load_live_epc_results(conn, {"pc:LS61AA"}) == {}


def test_live_epc_needing_fetch_returns_never_fetched_keys():
    conn = connect(":memory:")
    assert live_epc_needing_fetch(conn, {"pc:LS61AA"}) == {"pc:LS61AA"}


def test_live_epc_needing_fetch_skips_a_recently_fetched_key():
    conn = connect(":memory:")
    record_live_epc_fetches(conn, {"pc:LS61AA"})
    assert live_epc_needing_fetch(conn, {"pc:LS61AA"}, max_age_days=30) == set()


def test_live_epc_needing_fetch_refetches_a_stale_key():
    conn = connect(":memory:")
    record_live_epc_fetches(conn, {"pc:LS61AA"})
    conn.execute("UPDATE live_epc_fetches SET fetched_at = now() - INTERVAL 40 DAY")
    assert live_epc_needing_fetch(conn, {"pc:LS61AA"}, max_age_days=30) == {"pc:LS61AA"}


def test_live_epc_needing_fetch_empty_input_returns_empty():
    conn = connect(":memory:")
    assert live_epc_needing_fetch(conn, set()) == set()


def test_record_live_epc_fetches_empty_set_is_a_noop():
    conn = connect(":memory:")
    record_live_epc_fetches(conn, set())  # must not raise
    assert live_epc_needing_fetch(conn, {"pc:LS61AA"}) == {"pc:LS61AA"}


def _flagged_listing(listing_id: str, street: str, agent: str | None) -> Listing:
    return Listing(
        listing_id=listing_id, source="openrent",
        address=normalise_address(f"{street}, Leeds LS6"),
        seen=SNAPSHOT, bedrooms=6, property_type="House", agent=agent,
    )


def _insert_flag(conn, run_id: str, listing: Listing, *, p_identity: float = 0.8) -> None:
    flag = Flag(
        listing_id=listing.listing_id, kind=FlagKind.NO_LICENCE_MANDATORY,
        p_identity=p_identity, p_breach=0.8, severity=Severity.STRONG,
        statute="Housing Act 2004 s.72(1)",
    )
    upsert_listings(conn, [listing])
    insert_flags(conn, run_id, [TriageResult(listing=listing, flags=[flag], best_match=None, absence=None)])


def test_flagged_landlord_concentration_clusters_by_agent():
    conn = connect(":memory:")
    _insert_flag(conn, "run-1", _flagged_listing("A", "Aldwych Road", "Tom E."))
    _insert_flag(conn, "run-1", _flagged_listing("B", "Beckett Road", "Tom E."))
    _insert_flag(conn, "run-1", _flagged_listing("C", "Carlton Road", "Sarah S."))  # only one - excluded

    df = flagged_landlord_concentration(conn, run_ids=["run-1"])
    assert len(df) == 1
    row = df.iloc[0]
    assert row["agent_name"] == "Tom E."
    assert row["n_flagged_listings"] == 2
    assert row["n_distinct_streets"] == 2


def test_flagged_landlord_concentration_ignores_listings_without_an_agent():
    conn = connect(":memory:")
    _insert_flag(conn, "run-1", _flagged_listing("A", "First Road", None))
    _insert_flag(conn, "run-1", _flagged_listing("B", "Second Road", None))
    assert flagged_landlord_concentration(conn, run_ids=["run-1"]).empty


def test_flagged_landlord_concentration_only_counts_the_given_run_ids():
    """Same reasoning as review_queue's run_id filter: an older run's flag
    for a listing current logic no longer flags must not inflate a
    landlord's count just because it's still sitting in the flags table."""
    conn = connect(":memory:")
    _insert_flag(conn, "run-old", _flagged_listing("A", "First Road", "Tom E."))
    _insert_flag(conn, "run-old", _flagged_listing("B", "Second Road", "Tom E."))
    _insert_flag(conn, "run-new", _flagged_listing("C", "Third Road", "Tom E."))

    df = flagged_landlord_concentration(conn, run_ids=["run-new"], min_listings=1)
    assert len(df) == 1
    assert df.iloc[0]["n_flagged_listings"] == 1


def test_flagged_landlord_concentration_empty_store_returns_empty_dataframe():
    conn = connect(":memory:")
    assert flagged_landlord_concentration(conn, run_ids=["run-1"]).empty


def _insert_flags(conn, run_id: str, listing: Listing, flags: list[Flag]) -> None:
    upsert_listings(conn, [listing])
    insert_flags(conn, run_id, [TriageResult(listing=listing, flags=flags, best_match=None, absence=None)])


def test_property_rollup_lists_every_distinct_flag_kind_for_one_listing():
    conn = connect(":memory:")
    listing = _flagged_listing("A", "Aldwych Road", "Tom E.")
    _insert_flags(conn, "run-1", listing, [
        Flag(listing_id="A", kind=FlagKind.NO_LICENCE_SELECTIVE, p_identity=0.8, p_breach=0.35,
             statute="Housing Act 2004 Part 3"),
        Flag(listing_id="A", kind=FlagKind.UNDERSIZED_ROOM_INDICATOR, p_identity=1.0, p_breach=0.30,
             statute="2018 Regulations, minimum room sizes"),
    ])
    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["listing_id"] == "A"
    assert row["n_distinct_flag_kinds"] == 2
    assert "no_licence_selective" in row["reasons"]
    assert "undersized_room_indicator" in row["reasons"]
    assert row["agent_name"] == "Tom E."


def test_property_rollup_top_severity_matches_the_max_p_joint_flag():
    """top_severity must describe whichever flag achieved max_p_joint, not
    some independently-computed 'worst severity across all flags' - a
    STRONG flag with a LOWER p_joint than a REVIEW flag must not surface
    as this listing's top_severity."""
    conn = connect(":memory:")
    listing = _flagged_listing("A", "Aldwych Road", "Tom E.")
    _insert_flags(conn, "run-1", listing, [
        Flag(listing_id="A", kind=FlagKind.LAPSED_LICENCE, p_identity=0.9, p_breach=0.1,
             severity=Severity.STRONG),  # p_joint 0.09 - low, despite STRONG severity
        Flag(listing_id="A", kind=FlagKind.DISCRIMINATORY_TERMS, p_identity=1.0, p_breach=0.75,
             severity=Severity.REVIEW),  # p_joint 0.75 - the real max
    ])
    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0)
    row = df.iloc[0]
    assert row["max_p_joint"] == pytest.approx(0.75)
    assert row["top_severity"] == "review"


def test_property_rollup_top_p_identity_and_p_breach_match_the_max_p_joint_flag():
    """The identity/breach split (CLAUDE.md invariant 1) for whichever
    flag achieved max_p_joint - the same max_by(..., p_joint) convention
    top_severity already uses. Real-data motivation: a STRONG-severity
    mees_breach flag can show a low p_joint (fixed p_breach=0.65 once a
    sub-floor band is confirmed, times a merely-plausible p_identity) -
    without this split a reviewer can't tell whether a low p_joint means
    shaky identification or a partially-established breach."""
    conn = connect(":memory:")
    listing = _flagged_listing("A", "Aldwych Road", "Tom E.")
    _insert_flags(conn, "run-1", listing, [
        Flag(listing_id="A", kind=FlagKind.LAPSED_LICENCE, p_identity=0.9, p_breach=0.1,
             severity=Severity.STRONG),  # p_joint 0.09 - low, must not win
        Flag(listing_id="A", kind=FlagKind.MEES_BREACH, p_identity=0.57, p_breach=0.65,
             severity=Severity.STRONG),  # p_joint 0.3705 - the real max
    ])
    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0)
    row = df.iloc[0]
    assert row["max_p_joint"] == pytest.approx(0.3705)
    assert row["top_p_identity"] == pytest.approx(0.57)
    assert row["top_p_breach"] == pytest.approx(0.65)


def test_property_rollup_merges_two_listing_ids_for_the_same_property_candidate():
    """CLAUDE.md backlog item 1: two room-ads for the same shared house
    (same street, agent, bedrooms, property_type) must roll up to ONE
    property row, not two - otherwise precision@k counts one property
    twice."""
    conn = connect(":memory:")
    a = _flagged_listing("A", "Aldwych Road", "Tom E.")
    a.url = "https://example.com/A"
    b = _flagged_listing("B", "Aldwych Road", "Tom E.")
    b.url = "https://example.com/B"
    _insert_flags(conn, "run-1", a, [
        Flag(listing_id="A", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.6, p_breach=0.8, severity=Severity.STRONG),
    ])
    _insert_flags(conn, "run-1", b, [
        Flag(listing_id="B", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.9, p_breach=0.8, severity=Severity.STRONG),
    ])
    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["n_listing_ids"] == 2
    assert set(row["urls"].split("; ")) == {"https://example.com/A", "https://example.com/B"}
    # Representative fields come from whichever listing carries the flag
    # that achieved max_p_joint (B: 0.9*0.8=0.72 beats A's 0.6*0.8=0.48) -
    # the same max_by(..., p_joint) convention top_severity/top_evidence
    # already use, not an arbitrary pick.
    assert row["listing_id"] == "B"
    assert row["url"] == "https://example.com/B"


def test_property_rollup_does_not_merge_listings_on_different_streets():
    conn = connect(":memory:")
    a = _flagged_listing("A", "Aldwych Road", "Tom E.")
    b = _flagged_listing("B", "Beckett Road", "Tom E.")
    _insert_flags(conn, "run-1", a, [
        Flag(listing_id="A", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.6, p_breach=0.8, severity=Severity.STRONG),
    ])
    _insert_flags(conn, "run-1", b, [
        Flag(listing_id="B", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.9, p_breach=0.8, severity=Severity.STRONG),
    ])
    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0)
    assert len(df) == 2


def test_property_rollup_does_not_merge_listings_with_different_agents():
    conn = connect(":memory:")
    a = _flagged_listing("A", "Aldwych Road", "Tom E.")
    b = _flagged_listing("B", "Aldwych Road", "Sarah S.")
    _insert_flags(conn, "run-1", a, [
        Flag(listing_id="A", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.6, p_breach=0.8, severity=Severity.STRONG),
    ])
    _insert_flags(conn, "run-1", b, [
        Flag(listing_id="B", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.9, p_breach=0.8, severity=Severity.STRONG),
    ])
    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0)
    assert len(df) == 2


def test_property_rollup_first_last_seen_spans_the_full_observation_history():
    """Backlog item 1's other half: 'the history is also evidence in its
    own right' - first_seen/last_seen must reflect every date a listing_id
    was EVER scraped, not just its most recent snapshot (which is all
    latest_listing's own per-listing_id collapse would give)."""
    conn = connect(":memory:")
    listing = _flagged_listing("A", "Aldwych Road", "Tom E.")
    listing.seen = dt.date(2026, 1, 1)
    upsert_listings(conn, [listing])
    listing.seen = dt.date(2026, 6, 1)
    upsert_listings(conn, [listing])
    insert_flags(conn, "run-1", [TriageResult(
        listing=listing, flags=[Flag(listing_id="A", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.9, p_breach=0.8, severity=Severity.STRONG)],
        best_match=None, absence=None,
    )])
    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0)
    row = df.iloc[0]
    assert row["first_seen"].date() == dt.date(2026, 1, 1)
    assert row["last_seen"].date() == dt.date(2026, 6, 1)


def test_property_rollup_single_listing_n_listing_ids_is_one():
    conn = connect(":memory:")
    listing = _flagged_listing("A", "Aldwych Road", "Tom E.")
    _insert_flags(conn, "run-1", listing, [
        Flag(listing_id="A", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.9, p_breach=0.8, severity=Severity.STRONG),
    ])
    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0)
    assert df.iloc[0]["n_listing_ids"] == 1
    assert df.iloc[0]["n_relisting_pairs"] == 0
    assert bool(df.iloc[0]["relisting_same_landlord"]) is False


def test_property_rollup_surfaces_a_detected_relisting():
    """CLAUDE.md backlog item 1's other half, closed: detect_relistings'
    output must reach property_rollup, not sit as a standalone table a
    reviewer has to notice and cross-reference by listing_id unprompted."""
    conn = connect(":memory:")
    a = _listing_for_relisting("A", dt.date(2026, 1, 1), agent="Tom E.")
    b = _listing_for_relisting("B", dt.date(2026, 1, 10), agent="Tom E.")  # relisted 5 days after A's window ends
    upsert_listings(conn, [a])
    upsert_listings(conn, [a.model_copy(update={"seen": dt.date(2026, 1, 5)})])  # A's own window: 1-5 Jan
    upsert_listings(conn, [b])
    insert_flags(conn, "run-1", [
        TriageResult(listing=a, flags=[Flag(listing_id="A", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.9, p_breach=0.8, severity=Severity.STRONG)], best_match=None, absence=None),
        TriageResult(listing=b, flags=[Flag(listing_id="B", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.9, p_breach=0.8, severity=Severity.STRONG)], best_match=None, absence=None),
    ])

    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0)
    assert len(df) == 1  # same street/agent/bedrooms/type - A and B are one property candidate already
    row = df.iloc[0]
    assert row["n_listing_ids"] == 2
    assert row["n_relisting_pairs"] == 1
    assert bool(row["relisting_same_landlord"]) is True


def test_property_rollup_relistings_param_avoids_recomputing_detect_relistings():
    """A caller running property_rollup more than once per pipeline run
    (main table, 'new since last run', CSV export) can compute detect_
    relistings ONCE and pass it in, rather than re-running its own O(n^2)
    pairwise scan on every call."""
    conn = connect(":memory:")
    listing = _flagged_listing("A", "Aldwych Road", "Tom E.")
    _insert_flags(conn, "run-1", listing, [
        Flag(listing_id="A", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.9, p_breach=0.8, severity=Severity.STRONG),
    ])
    precomputed = detect_relistings(conn)
    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0, relistings=precomputed)
    assert df.iloc[0]["n_relisting_pairs"] == 0


def test_property_candidate_key_sql_matches_python_definition():
    """store._PROPERTY_CANDIDATE_KEY_SQL must compute exactly the same key
    as triage.property_candidate_key - the two are independent
    implementations (one Python over Listing objects, one SQL over
    flattened listings columns) that must never silently drift apart."""
    from landlord_radar.triage import property_candidate_key

    conn = connect(":memory:")
    a = _flagged_listing("A", "Aldwych Road", "Tom E.")
    a.bedrooms = 6
    upsert_listings(conn, [a])
    sql_key = conn.execute(
        f"SELECT ({_PROPERTY_CANDIDATE_KEY_SQL}) FROM listings l WHERE listing_id = 'A'"
    ).fetchone()[0]
    assert sql_key == property_candidate_key(a)


def test_property_candidate_key_sql_matches_python_definition_with_no_street():
    from landlord_radar.triage import property_candidate_key

    conn = connect(":memory:")
    listing = Listing(
        listing_id="A", source="openrent", address=normalise_address(""), seen=SNAPSHOT,
    )
    upsert_listings(conn, [listing])
    sql_key = conn.execute(
        f"SELECT ({_PROPERTY_CANDIDATE_KEY_SQL}) FROM listings l WHERE listing_id = 'A'"
    ).fetchone()[0]
    assert sql_key == property_candidate_key(listing)


def test_property_candidate_key_sql_matches_python_definition_with_a_phone_number():
    """The phone-over-name advertiser preference (real precision gap
    closed this session) must match between the two implementations too -
    not just the no-phone fallback path the other two tests already pin."""
    from landlord_radar.triage import property_candidate_key

    conn = connect(":memory:")
    listing = Listing(
        listing_id="A", source="openrent", address=normalise_address("7 Example Road, Leeds LS6 1AA"),
        seen=SNAPSHOT, bedrooms=6, property_type="House", agent="Tom E.", agent_phone="07911111111",
    )
    upsert_listings(conn, [listing])
    sql_key = conn.execute(
        f"SELECT ({_PROPERTY_CANDIDATE_KEY_SQL}) FROM listings l WHERE listing_id = 'A'"
    ).fetchone()[0]
    assert sql_key == property_candidate_key(listing)
    assert "07911111111" in sql_key  # confirms phone actually won over agent name, not a no-op match


def test_property_rollup_includes_covering_council_and_snapshot_date():
    """A reviewer must be able to see which council's register (and how
    stale it was) backs a flag without a separate query - see property_
    rollup's own docstring on why this is a postcode-covering lookup, not a
    specific matched-licence join (most flags never resolve to one)."""
    conn = connect(":memory:")
    upsert_register(
        conn,
        _register_load([_licence("HMO/001", "12 Ashfield Road, Leeds, LS6 1AA")]),
        council="Leeds", source_path="fixture.csv",
    )
    listing = _flagged_listing("A", "Aldwych Road", "Tom E.")  # also LS6
    _insert_flags(conn, "run-1", listing, [
        Flag(listing_id="A", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.9, p_breach=0.9),
    ])
    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0)
    row = df.iloc[0]
    assert row["council"] == "Leeds"
    assert row["register_snapshot_date"].date() == SNAPSHOT


def test_property_rollup_prefers_resolved_council_over_the_covering_proxy():
    conn = connect(":memory:")
    upsert_register(
        conn,
        _register_load([_licence("HMO/001", "12 Ashfield Road, Leeds, LS6 1AA")]),
        council="Leeds", source_path="fixture.csv",
    )
    listing = Listing(
        listing_id="A", source="openrent", address=normalise_address("7 Example Road, Leeds LS6 1AA"),
        seen=SNAPSHOT, bedrooms=6, agent="Tom E.",
    )
    _insert_flags(conn, "run-1", listing, [
        Flag(listing_id="A", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.9, p_breach=0.9),
    ])
    upsert_postcode_areas(conn, [_postcode_area(postcode="LS61AA", council="Leeds City Council")])

    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0)
    row = df.iloc[0]
    assert row["council"] == "Leeds City Council"
    assert row["register_snapshot_date"].date() == SNAPSHOT


def test_property_rollup_council_is_null_outside_any_register_coverage():
    conn = connect(":memory:")
    listing = _flagged_listing("A", "Aldwych Road", "Tom E.")
    _insert_flags(conn, "run-1", listing, [
        Flag(listing_id="A", kind=FlagKind.DISCRIMINATORY_TERMS, p_identity=1.0, p_breach=0.75),
    ])
    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0)
    assert pd.isna(df.iloc[0]["council"])


def test_property_rollup_top_evidence_matches_the_max_p_joint_flag():
    """top_evidence must be the evidence list of whichever flag achieved
    max_p_joint - the same max_by(..., p_joint) convention top_severity
    already uses, not the evidence of some other flag on the same listing."""
    conn = connect(":memory:")
    listing = _flagged_listing("A", "Aldwych Road", "Tom E.")
    _insert_flags(conn, "run-1", listing, [
        Flag(listing_id="A", kind=FlagKind.LAPSED_LICENCE, p_identity=0.9, p_breach=0.1,
             evidence=["low p_joint flag - must not win"]),
        Flag(listing_id="A", kind=FlagKind.DISCRIMINATORY_TERMS, p_identity=1.0, p_breach=0.75,
             evidence=["blanket No DSS exclusion found"]),
    ])
    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0)
    evidence = json.loads(df.iloc[0]["top_evidence"])
    assert evidence == ["blanket No DSS exclusion found"]


def test_property_rollup_tags_same_kind_from_different_evidentiary_sources():
    """Real-data finding: the same kind can fire twice for one listing from
    two independent routes (a per-listing provisional absence flag, and a
    street-wide shortfall flag) - both are genuine, neither should be
    silently collapsed, but the reasons string must tag which is which so
    a reviewer isn't left wondering why a kind appears twice with two
    different numbers."""
    conn = connect(":memory:")
    listing = _flagged_listing("A", "Aldwych Road", "Tom E.")
    _insert_flags(conn, "run-1", listing, [
        Flag(listing_id="A", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.291, p_breach=0.92,
             stale_ground_truth=True),
        Flag(listing_id="A", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.36, p_breach=0.92,
             street_level_aggregate=True),
    ])
    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0)
    row = df.iloc[0]
    assert "no_licence_mandatory [provisional]" in row["reasons"]
    assert "no_licence_mandatory [street-level]" in row["reasons"]
    # n_distinct_flag_kinds counts the KIND, not the tagged variant - both
    # rows share kind="no_licence_mandatory", so this is still 1, not 2.
    assert row["n_distinct_flag_kinds"] == 1


def test_property_rollup_tags_a_confident_geo_match():
    conn = connect(":memory:")
    listing = _flagged_listing("A", "Aldwych Road", "Tom E.")
    _insert_flags(conn, "run-1", listing, [
        Flag(listing_id="A", kind=FlagKind.ROOM_COUNT_INFLATION, p_identity=0.8, p_breach=0.5,
             geo_matched=True),
    ])
    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0)
    assert "room_count_inflation [geo]" in df.iloc[0]["reasons"]


def test_property_rollup_tags_a_geo_street_level_aggregate():
    """geo_matched and street_level_aggregate compose - both true means a
    geo-sourced aggregate across several candidates, not a single-UPRN
    match, and must render as [geo-street], not [geo] or [street-level]
    alone."""
    conn = connect(":memory:")
    listing = _flagged_listing("A", "Aldwych Road", "Tom E.")
    _insert_flags(conn, "run-1", listing, [
        Flag(listing_id="A", kind=FlagKind.ROOM_COUNT_INFLATION, p_identity=0.4, p_breach=0.5,
             geo_matched=True, street_level_aggregate=True),
    ])
    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0)
    assert "room_count_inflation [geo-street]" in df.iloc[0]["reasons"]


def test_insert_flags_and_review_queue_round_trip_geo_matched():
    conn = connect(":memory:")
    listing = Listing(
        listing_id="OR-8", source="openrent", address=normalise_address("8 Example Road, Leeds LS6 1AA"),
        seen=dt.date(2026, 9, 1),
    )
    flag = Flag(listing_id="OR-8", kind=FlagKind.ROOM_COUNT_INFLATION, p_identity=0.8, p_breach=0.5,
                geo_matched=True)
    upsert_listings(conn, [listing])
    insert_flags(conn, "run-1", [TriageResult(listing=listing, flags=[flag], best_match=None, absence=None)])

    row = review_queue(conn, min_score=0.1).iloc[0]
    assert bool(row["geo_matched"]) is True


def test_property_rollup_ranks_by_max_p_joint_first():
    """A single strong flag outranks a property with several weak ones -
    reviewer time goes to the strongest evidence first, not just the
    property with the most flag kinds (see property_rollup's own docstring
    on why corroboration is a tiebreaker, not a multiplier)."""
    conn = connect(":memory:")
    strong = _flagged_listing("STRONG", "Aldwych Road", "Tom E.")
    _insert_flags(conn, "run-1", strong, [
        Flag(listing_id="STRONG", kind=FlagKind.DISCRIMINATORY_TERMS, p_identity=1.0, p_breach=0.75,
             statute="Equality Act 2010 s.19"),
    ])
    weak = _flagged_listing("WEAK", "Beckett Road", "Sarah S.")
    _insert_flags(conn, "run-1", weak, [
        Flag(listing_id="WEAK", kind=FlagKind.NO_EPC, p_identity=1.0, p_breach=0.20,
             statute="EPC reg 6"),
        Flag(listing_id="WEAK", kind=FlagKind.UNDERSIZED_ROOM_INDICATOR, p_identity=1.0, p_breach=0.15,
             statute="2018 Regulations"),
    ])
    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0)
    assert list(df["listing_id"]) == ["STRONG", "WEAK"]
    assert df.iloc[0]["n_distinct_flag_kinds"] == 1
    assert df.iloc[1]["n_distinct_flag_kinds"] == 2


def test_property_rollup_only_counts_the_given_run_ids():
    conn = connect(":memory:")
    listing = _flagged_listing("A", "Aldwych Road", "Tom E.")
    _insert_flags(conn, "run-old", listing, [
        Flag(listing_id="A", kind=FlagKind.NO_LICENCE_SELECTIVE, p_identity=0.8, p_breach=0.35),
    ])
    _insert_flags(conn, "run-new", listing, [
        Flag(listing_id="A", kind=FlagKind.NO_EPC, p_identity=1.0, p_breach=0.20),
    ])
    df = property_rollup(conn, run_ids=["run-new"], min_score=0.0)
    assert len(df) == 1
    assert df.iloc[0]["n_distinct_flag_kinds"] == 1
    assert "no_epc" in df.iloc[0]["reasons"]
    assert "no_licence_selective" not in df.iloc[0]["reasons"]


def test_property_rollup_respects_min_score():
    conn = connect(":memory:")
    listing = _flagged_listing("A", "Aldwych Road", "Tom E.")
    _insert_flags(conn, "run-1", listing, [
        Flag(listing_id="A", kind=FlagKind.NO_EPC, p_identity=1.0, p_breach=0.05),
    ])
    assert property_rollup(conn, run_ids=["run-1"], min_score=0.5).empty


def test_property_rollup_empty_store_returns_empty_dataframe():
    conn = connect(":memory:")
    assert property_rollup(conn, run_ids=["run-1"]).empty


def test_flag_kind_breakdown_counts_flags_and_distinct_listings():
    conn = connect(":memory:")
    _insert_flags(conn, "run-1", _flagged_listing("A", "Aldwych Road", "Tom E."), [
        Flag(listing_id="A", kind=FlagKind.NO_LICENCE_SELECTIVE, p_identity=0.8, p_breach=0.35),
    ])
    _insert_flags(conn, "run-1", _flagged_listing("B", "Beckett Road", "Sarah S."), [
        Flag(listing_id="B", kind=FlagKind.NO_LICENCE_SELECTIVE, p_identity=0.8, p_breach=0.20),
        Flag(listing_id="B", kind=FlagKind.NO_EPC, p_identity=1.0, p_breach=0.20),
    ])
    df = flag_kind_breakdown(conn, run_ids=["run-1"])
    by_kind = df.set_index("kind")
    assert by_kind.loc["no_licence_selective", "n_flags"] == 2
    assert by_kind.loc["no_licence_selective", "n_listings"] == 2
    assert by_kind.loc["no_epc", "n_listings"] == 1
    # Ordered by breadth (n_listings) first - no_licence_selective (2) before no_epc (1).
    assert list(df["kind"])[0] == "no_licence_selective"


def test_flag_kind_breakdown_only_counts_the_given_run_ids():
    conn = connect(":memory:")
    _insert_flags(conn, "run-old", _flagged_listing("A", "Aldwych Road", "Tom E."), [
        Flag(listing_id="A", kind=FlagKind.NO_EPC, p_identity=1.0, p_breach=0.20),
    ])
    assert flag_kind_breakdown(conn, run_ids=["run-new"]).empty


def test_flag_severity_breakdown_counts_by_severity():
    conn = connect(":memory:")
    _insert_flags(conn, "run-1", _flagged_listing("A", "Aldwych Road", "Tom E."), [
        Flag(listing_id="A", kind=FlagKind.LAPSED_LICENCE, p_identity=0.9, p_breach=0.8,
             severity=Severity.STRONG),
        Flag(listing_id="A", kind=FlagKind.NO_EPC, p_identity=1.0, p_breach=0.2,
             severity=Severity.INFO),
    ])
    _insert_flags(conn, "run-1", _flagged_listing("B", "Beckett Road", "Sarah S."), [
        Flag(listing_id="B", kind=FlagKind.NO_LICENCE_SELECTIVE, p_identity=0.8, p_breach=0.2,
             severity=Severity.INFO),
    ])
    df = flag_severity_breakdown(conn, run_ids=["run-1"])
    by_sev = df.set_index("severity")
    assert by_sev.loc["strong", "n_flags"] == 1
    assert by_sev.loc["info", "n_flags"] == 2
    assert by_sev.loc["info", "n_listings"] == 2
    # Ordered strong first regardless of count.
    assert list(df["severity"])[0] == "strong"


def test_flag_severity_breakdown_empty_store_returns_empty_dataframe():
    conn = connect(":memory:")
    assert flag_severity_breakdown(conn, run_ids=["run-1"]).empty


def test_flag_severity_breakdown_min_severity_drops_lower_rows_entirely():
    conn = connect(":memory:")
    _insert_flags(conn, "run-1", _flagged_listing("A", "Aldwych Road", "Tom E."), [
        Flag(listing_id="A", kind=FlagKind.NO_EPC, p_identity=1.0, p_breach=0.2, severity=Severity.INFO),
        Flag(listing_id="A", kind=FlagKind.NO_LICENCE_SELECTIVE, p_identity=0.8, p_breach=0.3,
             severity=Severity.REVIEW),
    ])
    df = flag_severity_breakdown(conn, run_ids=["run-1"], min_severity="review")
    assert set(df["severity"]) == {"review"}


def test_load_stock_estimates_reads_a_council_keyed_dict(tmp_path):
    path = tmp_path / "estimates.yaml"
    path.write_text(
        "estimates:\n"
        "  - council: Leeds\n"
        "    estimated_licensable_hmo_stock: 500\n"
        "    source: \"Leeds City Council annual licensing report 2025\"\n"
        "    as_of: \"2025-01-01\"\n"
        "    notes: \"example\"\n"
        "  - council: Unresearched Council\n"
        "    estimated_licensable_hmo_stock: null\n"
        "    source: null\n"
        "    as_of: null\n"
        "    notes: \"not yet researched\"\n"
    )
    estimates = load_stock_estimates(path)
    assert estimates["Leeds"]["estimated_licensable_hmo_stock"] == 500
    assert estimates["Unresearched Council"]["estimated_licensable_hmo_stock"] is None


def test_load_stock_estimates_empty_file_returns_empty_dict(tmp_path):
    path = tmp_path / "estimates.yaml"
    path.write_text("estimates: []\n")
    assert load_stock_estimates(path) == {}


def test_plausibility_report_computes_coverage_ratio_against_an_estimate():
    conn = connect(":memory:")
    upsert_register(
        conn,
        _register_load([_licence(f"HMO/{i}", "12 Ashfield Road, Leeds, LS6 1AA") for i in range(50)]),
        council="Leeds", source_path="fixture.csv",
    )
    df = plausibility_report(conn, stock_estimates={
        "Leeds": {"estimated_licensable_hmo_stock": 100, "source": "test fixture"},
    })
    row = df[df["council"] == "Leeds"].iloc[0]
    assert row["n_licences"] == 50
    assert row["coverage_ratio"] == pytest.approx(0.5)
    assert bool(row["plausible"]) is True
    assert row["stock_source"] == "test fixture"


def test_plausibility_report_flags_a_badly_under_covered_register_as_implausible():
    conn = connect(":memory:")
    upsert_register(
        conn,
        _register_load([_licence("HMO/1", "12 Ashfield Road, Leeds, LS6 1AA")]),
        council="Leeds", source_path="fixture.csv",
    )
    df = plausibility_report(conn, stock_estimates={
        "Leeds": {"estimated_licensable_hmo_stock": 100, "source": "test fixture"},
    })
    row = df[df["council"] == "Leeds"].iloc[0]
    assert row["coverage_ratio"] == pytest.approx(0.01)
    assert bool(row["plausible"]) is False


def test_plausibility_report_no_estimate_reports_none_not_a_verdict():
    conn = connect(":memory:")
    upsert_register(
        conn,
        _register_load([_licence("HMO/1", "12 Ashfield Road, Leeds, LS6 1AA")]),
        council="Leeds", source_path="fixture.csv",
    )
    df = plausibility_report(conn)  # no stock_estimates at all
    row = df[df["council"] == "Leeds"].iloc[0]
    assert row["coverage_ratio"] is None
    assert row["plausible"] is None
    assert row["estimated_stock"] is None


def test_plausibility_report_n_listings_resolved_uses_postcode_areas():
    conn = connect(":memory:")
    upsert_register(
        conn,
        _register_load([_licence("HMO/1", "12 Ashfield Road, Leeds, LS6 1AA")]),
        council="Leeds", source_path="fixture.csv",
    )
    listing = Listing(
        listing_id="OR-1", source="openrent", address=normalise_address("7 Example Road, Leeds LS6 1AA"),
        seen=SNAPSHOT,
    )
    upsert_listings(conn, [listing])
    upsert_postcode_areas(conn, [_postcode_area(postcode="LS61AA", council="Leeds")])

    df = plausibility_report(conn)
    assert df[df["council"] == "Leeds"].iloc[0]["n_listings_resolved"] == 1


def test_plausibility_report_n_listings_resolved_is_zero_without_any_resolution():
    conn = connect(":memory:")
    upsert_register(
        conn,
        _register_load([_licence("HMO/1", "12 Ashfield Road, Leeds, LS6 1AA")]),
        council="Leeds", source_path="fixture.csv",
    )
    assert plausibility_report(conn).iloc[0]["n_listings_resolved"] == 0


def test_plausibility_report_empty_store_returns_empty_dataframe():
    conn = connect(":memory:")
    df = plausibility_report(conn)
    assert df.empty
    assert "coverage_ratio" in df.columns


def test_flag_kind_breakdown_top_severity_matches_max_p_joint():
    conn = connect(":memory:")
    _insert_flags(conn, "run-1", _flagged_listing("A", "Aldwych Road", "Tom E."), [
        Flag(listing_id="A", kind=FlagKind.NO_EPC, p_identity=1.0, p_breach=0.05, severity=Severity.STRONG),
        Flag(listing_id="B", kind=FlagKind.NO_EPC, p_identity=1.0, p_breach=0.75, severity=Severity.REVIEW),
    ])
    df = flag_kind_breakdown(conn, run_ids=["run-1"])
    row = df[df["kind"] == "no_epc"].iloc[0]
    assert row["max_p_joint"] == pytest.approx(0.75)
    assert row["top_severity"] == "review"


def test_flag_kind_breakdown_min_severity_drops_low_severity_flags():
    conn = connect(":memory:")
    _insert_flags(conn, "run-1", _flagged_listing("A", "Aldwych Road", "Tom E."), [
        Flag(listing_id="A", kind=FlagKind.NO_EPC, p_identity=1.0, p_breach=0.2, severity=Severity.INFO),
    ])
    assert flag_kind_breakdown(conn, run_ids=["run-1"], min_severity="review").empty


def test_property_rollup_min_severity_drops_properties_below_it():
    """A property whose only evidence is INFO-tier must disappear
    entirely under min_severity='review', not linger with a REVIEW-
    looking row built from a flag that wouldn't itself qualify."""
    conn = connect(":memory:")
    _insert_flags(conn, "run-1", _flagged_listing("A", "Aldwych Road", "Tom E."), [
        Flag(listing_id="A", kind=FlagKind.NO_EPC, p_identity=1.0, p_breach=0.2, severity=Severity.INFO),
    ])
    _insert_flags(conn, "run-1", _flagged_listing("B", "Beckett Road", "Sarah S."), [
        Flag(listing_id="B", kind=FlagKind.NO_LICENCE_SELECTIVE, p_identity=0.8, p_breach=0.3,
             severity=Severity.REVIEW),
    ])
    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0, min_severity="review")
    assert list(df["listing_id"]) == ["B"]


def test_property_rollup_group_by_agent_sorts_by_agent_then_strength():
    conn = connect(":memory:")
    _insert_flags(conn, "run-1", _flagged_listing("A1", "Aldwych Road", "Zara Z."), [
        Flag(listing_id="A1", kind=FlagKind.NO_EPC, p_identity=1.0, p_breach=0.2),
    ])
    _insert_flags(conn, "run-1", _flagged_listing("B1", "Beckett Road", "Amy A."), [
        Flag(listing_id="B1", kind=FlagKind.NO_EPC, p_identity=1.0, p_breach=0.9),
    ])
    _insert_flags(conn, "run-1", _flagged_listing("B2", "Carlton Road", "Amy A."), [
        Flag(listing_id="B2", kind=FlagKind.NO_EPC, p_identity=1.0, p_breach=0.5),
    ])
    df = property_rollup(conn, run_ids=["run-1"], min_score=0.0, group_by_agent=True)
    # Amy A.'s two listings are contiguous (alphabetically before Zara Z.),
    # and within Amy A., the stronger one (0.9) comes before the weaker (0.5).
    assert list(df["listing_id"]) == ["B1", "B2", "A1"]


def test_flagged_landlord_concentration_includes_urls():
    conn = connect(":memory:")
    a = _flagged_listing("A", "Aldwych Road", "Tom E.")
    a.url = "https://www.openrent.co.uk/x/1"
    b = _flagged_listing("B", "Beckett Road", "Tom E.")
    b.url = "https://www.openrent.co.uk/x/2"
    _insert_flag(conn, "run-1", a)
    _insert_flag(conn, "run-1", b)
    df = flagged_landlord_concentration(conn, run_ids=["run-1"])
    urls = df.iloc[0]["urls"]
    assert "https://www.openrent.co.uk/x/1" in urls
    assert "https://www.openrent.co.uk/x/2" in urls


def test_list_pipeline_runs_groups_suffixed_run_ids_under_one_base():
    conn = connect(":memory:")
    _insert_flag(conn, "run-20260101T100000Z", _flagged_listing("A", "Aldwych Road", "Tom E."))
    _insert_flag(conn, "run-20260101T100000Z-secondpass", _flagged_listing("B", "Beckett Road", "Sarah S."))
    _insert_flag(conn, "run-20260102T100000Z", _flagged_listing("C", "Carlton Road", "Amy A."))
    df = list_pipeline_runs(conn)
    assert list(df["base_run_id"]) == ["run-20260102T100000Z", "run-20260101T100000Z"]


def test_list_pipeline_runs_detects_a_run_via_only_a_suffixed_pass():
    """A run whose confirmed pass produced zero flags (insert_flags no-ops
    on an empty list) must still be detected via its -secondpass row."""
    conn = connect(":memory:")
    _insert_flag(conn, "run-20260101T100000Z-secondpass", _flagged_listing("A", "Aldwych Road", "Tom E."))
    df = list_pipeline_runs(conn)
    assert list(df["base_run_id"]) == ["run-20260101T100000Z"]


def test_list_pipeline_runs_empty_store_returns_empty_dataframe():
    conn = connect(":memory:")
    assert list_pipeline_runs(conn).empty


# --------------------------------------------------------------------------
# Review loop (backlog item 9): reviewer decisions, rejection reasons,
# calibration pairs
# --------------------------------------------------------------------------

def test_pending_reviews_excludes_already_reviewed_flags():
    conn = connect(":memory:")
    _insert_flag(conn, "run-1", _flagged_listing("A", "Aldwych Road", "Tom E."))
    _insert_flag(conn, "run-1", _flagged_listing("B", "Beckett Road", "Sarah S."))

    before = pending_reviews(conn, run_ids=["run-1"])
    assert set(before["listing_id"]) == {"A", "B"}

    record_reviews(conn, [
        {"listing_id": "A", "kind": "no_licence_mandatory", "matched_licence_id": None,
         "decision": "confirmed"},
    ])
    after = pending_reviews(conn, run_ids=["run-1"])
    assert set(after["listing_id"]) == {"B"}


def test_record_reviews_rejects_unexplained_rejection():
    """CLAUDE.md backlog item 9: "capture rejection reasons, not just
    accept/reject" - an unexplained rejection must not be recordable."""
    conn = connect(":memory:")
    with pytest.raises(ValueError, match="reason_category"):
        record_reviews(conn, [
            {"listing_id": "A", "kind": "no_licence_mandatory", "decision": "rejected"},
        ])


def test_record_reviews_rejects_unknown_decision():
    conn = connect(":memory:")
    with pytest.raises(ValueError, match="decision"):
        record_reviews(conn, [
            {"listing_id": "A", "kind": "no_licence_mandatory", "decision": "maybe"},
        ])


def test_record_reviews_accepts_a_confirmed_decision_with_no_reason():
    conn = connect(":memory:")
    n = record_reviews(conn, [
        {"listing_id": "A", "kind": "no_licence_mandatory", "decision": "confirmed"},
    ])
    assert n == 1


def test_rejection_reason_breakdown_counts_by_kind_and_reason():
    conn = connect(":memory:")
    record_reviews(conn, [
        {"listing_id": "A", "kind": "no_licence_mandatory", "decision": "rejected",
         "reason_category": "stale_register"},
        {"listing_id": "B", "kind": "no_licence_mandatory", "decision": "rejected",
         "reason_category": "stale_register"},
        {"listing_id": "C", "kind": "undersized_room_indicator", "decision": "rejected",
         "reason_category": "address_parse_failure"},
        {"listing_id": "D", "kind": "no_licence_mandatory", "decision": "confirmed"},
    ])
    df = rejection_reason_breakdown(conn)
    row = df[(df["kind"] == "no_licence_mandatory") & (df["reason_category"] == "stale_register")]
    assert row.iloc[0]["n"] == 2
    # The confirmed decision must not appear as a "rejection" of anything.
    assert not ((df["kind"] == "no_licence_mandatory") & (df["n"] == 1) & (df["reason_category"].isna())).any()


def test_rejection_reason_breakdown_latest_review_wins_on_re_review():
    conn = connect(":memory:")
    record_reviews(conn, [
        {"listing_id": "A", "kind": "no_licence_mandatory", "decision": "rejected",
         "reason_category": "stale_register"},
    ])
    # Re-reviewed later (e.g. after a register update) and now confirmed -
    # must supersede the earlier rejection, not add to its count.
    record_reviews(conn, [
        {"listing_id": "A", "kind": "no_licence_mandatory", "decision": "confirmed"},
    ])
    df = rejection_reason_breakdown(conn)
    assert df.empty


def test_calibration_pairs_empty_without_any_matched_licence_reviews():
    """Confirmed/rejected reviews on absence-based flags (no
    matched_licence_id) carry a different kind of label calibrate() can't
    use - see calibration_pairs' own docstring."""
    conn = connect(":memory:")
    record_reviews(conn, [
        {"listing_id": "A", "kind": "no_licence_mandatory", "decision": "confirmed"},
    ])
    assert calibration_pairs(conn) == []


def test_calibration_pairs_builds_labelled_address_pairs():
    conn = connect(":memory:")
    upsert_register(
        conn,
        _register_load([_licence("HMO/001", "12 Ashfield Road, Leeds, LS6 1AA")]),
        council="Leeds", source_path="fixture.csv",
    )
    listing = Listing(
        listing_id="OR-9", source="openrent",
        address=normalise_address("12 Ashfield Road, Leeds LS6 1AA"),
        seen=dt.date(2026, 9, 1),
    )
    upsert_listings(conn, [listing])
    record_reviews(conn, [
        {"listing_id": "OR-9", "kind": "over_occupancy", "matched_licence_id": "HMO/001",
         "decision": "confirmed"},
    ])
    pairs = calibration_pairs(conn)
    assert len(pairs) == 1
    listing_addr, licence_addr, is_match = pairs[0]
    assert is_match is True
    assert listing_addr.street_key == licence_addr.street_key == "ashfield rd"


def test_calibration_pairs_skips_ambiguous_licence_id_across_councils():
    """Flag.matched_licence_id is the raw licence_id, not council-prefixed
    (see calibration_pairs' own docstring) - two councils reusing the same
    reference number under the same postcode-outward code must be skipped
    rather than silently paired against the wrong one."""
    conn = connect(":memory:")
    upsert_register(
        conn,
        RegisterLoad(
            licences=[_licence("HMO/001", "12 Ashfield Road, Leeds, LS6 1AA")],
            mapping=ColumnMapping(), stats=NormalisationStats(), snapshot_date=SNAPSHOT,
        ),
        council="Leeds", source_path="fixture-a.csv",
    )
    other_council_licence = Licence(
        licence_id="HMO/001", council="Other Council",
        address=normalise_address("99 Other Street, LS6 2ZZ"),
    )
    upsert_register(
        conn,
        RegisterLoad(
            licences=[other_council_licence], mapping=ColumnMapping(),
            stats=NormalisationStats(), snapshot_date=SNAPSHOT,
        ),
        council="Other Council", source_path="fixture-b.csv",
    )
    listing = Listing(
        listing_id="OR-10", source="openrent",
        address=normalise_address("12 Ashfield Road, Leeds LS6 1AA"),
        seen=dt.date(2026, 9, 1),
    )
    upsert_listings(conn, [listing])
    record_reviews(conn, [
        {"listing_id": "OR-10", "kind": "over_occupancy", "matched_licence_id": "HMO/001",
         "decision": "confirmed"},
    ])
    # Both licences share postcode_outward LS6 and licence_id HMO/001 -
    # ambiguous, so this must be skipped rather than paired against
    # whichever one the query happened to return first.
    assert calibration_pairs(conn) == []


def test_upsert_register_newer_snapshot_prunes_superseded_snapshot_rows():
    conn = connect(":memory:")
    old_load = _register_load(
        [_licence("Manchester-0", "10 Wilmslow Road, Manchester, M14 5TP", max_persons=5)],
        snapshot_date=dt.date(2025, 8, 28),
    )
    upsert_register(conn, old_load, council="Manchester", source_path="old.xlsx")

    new_load = _register_load(
        [
            _licence("Manchester-0", "12 Wilmslow Road, Manchester, M14 5TP", max_persons=6),
            _licence("Manchester-1", "14 Wilmslow Road, Manchester, M14 5TP", max_persons=5),
        ],
        snapshot_date=dt.date(2026, 8, 11),
    )
    upsert_register(conn, new_load, council="Manchester", source_path="new.xlsx")

    index, licences = load_licence_index(conn)
    assert index.snapshot_date == dt.date(2026, 8, 11)
    assert len(licences) == 2


def test_registers_needing_refresh_and_foi_requests_roundtrip():
    from landlord_radar.store import load_foi_requests, registers_needing_refresh, upsert_foi_requests

    conn = connect(":memory:")
    upsert_register(
        conn,
        _register_load(
            [_licence("STK-1", "1 Wellington Road North, Stockport, SK4 1AA")],
            snapshot_date=dt.date(2026, 4, 10),
        ),
        council="Stockport",
        source_path="stockport.xlsx",
    )
    upsert_register(
        conn,
        _register_load(
            [_licence("MCR-1", "10 Wilmslow Road, Manchester, M14 5TP")],
            snapshot_date=dt.date(2026, 8, 11),
        ),
        council="Manchester",
        source_path="manchester.xlsx",
    )

    df = registers_needing_refresh(
        conn,
        as_of=dt.date(2026, 10, 16),
        max_age_days=180,
        target_councils=["Stockport", "Manchester", "Birmingham"],
    )
    assert list(df["council"]) == ["Birmingham", "Stockport"]
    assert list(df["reason"]) == ["missing", "stale"]

    n = upsert_foi_requests(
        conn,
        [
            {
                "council": "Stockport",
                "authority_slug": "stockport_council",
                "request_title": "FOI: HMO Register - Stockport",
                "request_body": "Please provide register under s.232",
                "prefilled_url": "https://www.whatdotheyknow.com/new/stockport_council",
                "status": "drafted",
                "previous_snapshot_date": dt.date(2026, 4, 10),
            }
        ],
    )
    assert n == 1
    foi_df = load_foi_requests(conn)
    assert len(foi_df) == 1
    assert foi_df.iloc[0]["council"] == "Stockport"
    assert foi_df.iloc[0]["authority_slug"] == "stockport_council"


def test_load_licence_index_excludes_selective_while_preserving_coverage_and_snapshot():
    conn = connect(":memory:")
    sel_snap = dt.date(2026, 11, 2)
    upsert_register(
        conn,
        _register_load(
            [
                _licence("N-SEL-1", "10 Radford Road, Nottingham, NG7 5AA", council="Nottingham", scheme="selective"),
                _licence("N-HMO-1", "12 Radford Road, Nottingham, NG7 5AA", council="Nottingham", scheme="mandatory"),
            ],
            snapshot_date=sel_snap,
        ),
        council="Nottingham",
        source_path="notts.csv",
    )
    conn.execute(
        "INSERT INTO licences (council, licence_id, street_key, primary_number, postcode_outward, "
        "address_raw, scheme, snapshot_date) VALUES "
        "('Nottingham', 'N-SEL-ONLY', 'only selective st', 5, 'NG8', '5 Only Selective St, NG8 1AA', 'selective', ?)",
        [sel_snap],
    )

    hmo_idx, hmo_lics = load_licence_index(conn)
    assert list(hmo_lics.keys()) == ["Nottingham:N-HMO-1"]
    assert "NG7" in hmo_idx.covered_postcode_outward
    assert "NG8" in hmo_idx.covered_postcode_outward
    assert hmo_idx.snapshot_by_postcode_outward["NG8"] == sel_snap

    all_idx, all_lics = load_licence_index(conn, include_selective=True)
    assert len(all_lics) == 3
    assert "NG8" in all_idx.covered_postcode_outward

