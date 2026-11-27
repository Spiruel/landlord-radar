"""End-to-end tests for scripts/review_flags.py.

Deep behaviour (validation, dedup, calibration-pair construction) is
already unit-tested against store.py directly in test_store.py - this file
only exercises the script's own wiring: export writes what pending_reviews
returns plus the blank decision columns, import reads a filled CSV back
into the store, and report/calibrate run without crashing against
whatever's there. Fully synthetic, no network, per invariant 7.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from landlord_radar.normalise import normalise_address
from landlord_radar.schema import Flag, FlagKind, Listing
from landlord_radar.store import connect, insert_flags, upsert_listings
from landlord_radar.triage import TriageResult

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "review_flags.py"
RUN_ID = "run-20260909T071154Z"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("review_flags_under_test", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _seed_store(store_path: Path) -> None:
    conn = connect(store_path)
    listing = Listing(
        listing_id="OR-1", source="openrent",
        address=normalise_address("1 Example Road, Leeds LS6 1AA"),
        seen=dt.date(2026, 9, 1), bedrooms=6,
    )
    flag = Flag(listing_id="OR-1", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.9, p_breach=0.9)
    upsert_listings(conn, [listing])
    insert_flags(conn, RUN_ID, [TriageResult(listing=listing, flags=[flag], best_match=None, absence=None)])
    conn.close()


def _run(module, argv: list[str]) -> None:
    old_argv = sys.argv
    sys.argv = ["review_flags.py"] + argv
    try:
        module.main()
    finally:
        sys.argv = old_argv


def test_export_writes_pending_flags_with_blank_decision_columns(tmp_path):
    store_path = tmp_path / "store.duckdb"
    _seed_store(store_path)
    export_path = tmp_path / "pending.csv"
    module = _load_script_module()

    _run(module, ["--store", str(store_path), "--export", str(export_path), "--min-score", "0.0"])

    df = pd.read_csv(export_path, dtype=str, keep_default_na=False)
    assert list(df["listing_id"]) == ["OR-1"]
    assert {"decision", "reason_category", "notes"} <= set(df.columns)
    assert df.iloc[0]["decision"] == ""


def test_export_then_import_round_trips_a_decision(tmp_path):
    store_path = tmp_path / "store.duckdb"
    _seed_store(store_path)
    export_path = tmp_path / "pending.csv"
    module = _load_script_module()
    _run(module, ["--store", str(store_path), "--export", str(export_path), "--min-score", "0.0"])

    df = pd.read_csv(export_path, dtype=str, keep_default_na=False)
    df.loc[0, "decision"] = "confirmed"
    df.to_csv(export_path, index=False)

    _run(module, ["--store", str(store_path), "--import-reviews", str(export_path), "--reviewer", "tester"])

    conn = duckdb.connect(str(store_path), read_only=True)
    row = conn.execute("SELECT listing_id, decision, reviewer FROM reviews").fetchone()
    conn.close()
    assert row == ("OR-1", "confirmed", "tester")


def test_import_skips_blank_decision_rows(tmp_path):
    store_path = tmp_path / "store.duckdb"
    _seed_store(store_path)
    export_path = tmp_path / "pending.csv"
    module = _load_script_module()
    _run(module, ["--store", str(store_path), "--export", str(export_path), "--min-score", "0.0"])
    # Left entirely blank - not yet reviewed.
    _run(module, ["--store", str(store_path), "--import-reviews", str(export_path)])

    conn = duckdb.connect(str(store_path), read_only=True)
    n = conn.execute("SELECT count(*) FROM reviews").fetchone()[0]
    conn.close()
    assert n == 0


def test_import_rejects_unexplained_rejection(tmp_path):
    store_path = tmp_path / "store.duckdb"
    _seed_store(store_path)
    export_path = tmp_path / "pending.csv"
    module = _load_script_module()
    _run(module, ["--store", str(store_path), "--export", str(export_path), "--min-score", "0.0"])

    df = pd.read_csv(export_path, dtype=str, keep_default_na=False)
    df.loc[0, "decision"] = "rejected"  # no reason_category
    df.to_csv(export_path, index=False)

    with pytest.raises(ValueError, match="reason_category"):
        _run(module, ["--store", str(store_path), "--import-reviews", str(export_path)])


def test_report_and_calibrate_run_without_crashing_on_an_empty_review_history(tmp_path):
    store_path = tmp_path / "store.duckdb"
    _seed_store(store_path)
    module = _load_script_module()
    _run(module, ["--store", str(store_path), "--report"])
    _run(module, ["--store", str(store_path), "--calibrate"])


def test_export_with_no_runs_recorded_does_not_crash(tmp_path):
    store_path = tmp_path / "store.duckdb"
    connect(store_path).close()  # store exists, but nothing was ever triaged
    module = _load_script_module()
    _run(module, ["--store", str(store_path), "--export", str(tmp_path / "pending.csv")])
    assert not (tmp_path / "pending.csv").exists()
