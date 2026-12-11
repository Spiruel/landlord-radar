"""Unit tests covering the Batch 1 audit fixes across calibration, triage, text rules, and audits."""

import datetime as dt
import json
from pathlib import Path

from landlord_radar.audits import public_summary, scheme_expiry_check
from landlord_radar.calibration import (
    NATIONAL_UNLICENSED_SHARE,
    recalibrate_property,
    vision_posterior_identity,
)
from landlord_radar.linkage import AddressIndex
from landlord_radar.schema import FlagKind, Listing, Tenure
from landlord_radar.normalise import normalise_address
from landlord_radar.text_rules import check_prohibited_fees
from landlord_radar.triage import LicenceIndex, street_level_discrepancy_flags


def _cluster_sv(*, status="ambiguous_terrace", door_licensed=False, door_any_licence=False, cand_lic=(False, False, False, True, False)):
    cands = [
        {"door": 2 * i + 2, "posterior": 0.2, "licensed": bool(cand_lic[i]), "epc_band": "C"}
        for i in range(len(cand_lic))
    ]
    cluster = {
        "doors": [2, 4, 6],
        "addresses": ["2 Oak Road", "4 Oak Road", "6 Oak Road"],
        "street_key": "oak rd",
        "mass": 0.6,
        "any_licensed": any(cand_lic[:3]),
        "all_below_e": False,
    }
    return {
        "status": status,
        "has_exterior_photo": True,
        "door_licensed": door_licensed,
        "door_any_licence": door_any_licence,
        "evidence_summary": "",
        "candidate_cluster": json.dumps({"n_candidates": len(cands), "cluster": cluster, "candidates": cands}),
    }


def _prop(**over):
    base = {
        "listing_id": "openrent-audit-1",
        "address": "Oak Road, L6",
        "council": "Liverpool",
        "postcode_outward": "L6",
        "agent_name": "Test Agent",
        "detected_at": "2026-11-10",
        "register_snapshot_date": "2026-11-17",
        "register_age_days": 0,
        "bedrooms": 5,
        "tenure": "room_only",
        "street_alternative_status": "neutral",
        "top_p_identity": 0.5,
        "flag_kinds": ["no_licence_mandatory"],
        "reasons_parsed": [{"kind": "no_licence_mandatory", "qualifier": "street-level", "score": 0.45}],
    }
    base.update(over)
    return base


def test_vision_posterior_weights_licensed_prior_and_lowers_q():
    sv = _cluster_sv(cand_lic=(False, False, False, True, True))
    p_unweighted, _ = vision_posterior_identity(
        sv, p_old=0.4, p_in_set=0.8, requirement="unlicensed", licensed_prior_weight=1.0
    )
    p_weighted, _ = vision_posterior_identity(
        sv, p_old=0.4, p_in_set=0.8, requirement="unlicensed", licensed_prior_weight=4.0
    )
    assert p_weighted < p_unweighted


def test_refuted_wrong_uprn_and_door_any_licence_block_vision_resurrection():
    sv_ref = _cluster_sv(status="refuted_wrong_uprn")
    res_ref = recalibrate_property(_prop(sv_verification=sv_ref), "2026-11-17")
    lic_ref = next(f for f in res_ref["calibrated_flags"] if f["kind"] == "no_licence_mandatory")
    assert lic_ref["p_identity"] == 0.0
    assert lic_ref["p_joint"] == 0.0

    sv_lic = _cluster_sv(status="ambiguous_terrace", door_any_licence=True, cand_lic=(False, False, False, False, False))
    res_lic = recalibrate_property(_prop(sv_verification=sv_lic), "2026-11-17")
    lic_flag = next(f for f in res_lic["calibrated_flags"] if f["kind"] == "no_licence_mandatory")
    assert lic_flag["p_identity"] == 0.5  # stayed at street level, not lifted by candidate cluster


def test_weaker_match_vision_posterior_capped_at_national_unlicensed_share():
    sv = _cluster_sv(status="ambiguous_terrace", cand_lic=(False, False, False, False, False))
    res = recalibrate_property(
        _prop(street_alternative_status="weaker_match", sv_verification=sv),
        "2026-11-17",
    )
    f = next(fl for fl in res["calibrated_flags"] if fl["kind"] == "no_licence_mandatory")
    assert f["p_identity"] <= NATIONAL_UNLICENSED_SHARE


def test_identity_bounds_and_credible_intervals_emitted(monkeypatch):
    import landlord_radar.calibration as cal

    monkeypatch.setattr(cal, "identity_cap", lambda scope, confirmed=False: 0.70)
    monkeypatch.setattr(cal, "identity_bounds", lambda scope, confirmed=False: (0.70, 0.92))
    sv = _cluster_sv(status="confirmed_match", door_licensed=False, cand_lic=(False, False, False, False, False))
    res = recalibrate_property(
        _prop(street_alternative_status="neutral", sv_verification=sv),
        "2026-11-17",
    )
    f = next(fl for fl in res["calibrated_flags"] if fl["kind"] == "no_licence_mandatory")
    assert f["p_identity"] == 0.70
    assert "p_joint_ci95" in f and f["p_joint_ci95"][0] == f["p_joint"] <= f["p_joint_ci95"][1]
    assert res["p_calibrated_ci95"] == f["p_joint_ci95"]


def test_street_over_licence_applies_on_provisional_stronger_match():
    res = recalibrate_property(
        _prop(
            street_alternative_status="stronger_match",
            register_provisional=True,
            street_over_licence={"n": 1, "largest": 4, "basis": "persons", "p_breach": 0.71},
        ),
        "2026-11-17",
    )
    f = next(fl for fl in res["calibrated_flags"] if fl["kind"] == "no_licence_mandatory")
    assert f["p_breach"] <= 0.71
    assert "s.72(2)" in f["statute"]


def test_street_level_discrepancy_skips_missing_epc_street_and_disagreeing_pin():
    addr = normalise_address("Unknown Ghost St, Manchester M18")
    epc = AddressIndex()
    epc.add("k1", normalise_address("10 Real Rd, Manchester M18"))
    idx = LicenceIndex()
    a = Listing(listing_id="A", source="openrent", address=addr, bedrooms=5, tenure=Tenure.ROOM_ONLY, agent="Ag1", seen=dt.date(2026, 11, 1))
    b = Listing(listing_id="B", source="openrent", address=addr, bedrooms=5, tenure=Tenure.ROOM_ONLY, agent="Ag2", seen=dt.date(2026, 11, 2))
    assert street_level_discrepancy_flags([a, b], idx, [], epc_index=epc) == []

    real_addr = normalise_address("Real Rd, Manchester M18")
    bad_pin_a = Listing(listing_id="A2", source="openrent", address=real_addr, bedrooms=5, tenure=Tenure.ROOM_ONLY, agent="Ag1", seen=dt.date(2026, 11, 1), street_pin_m=800.0)
    bad_pin_b = Listing(listing_id="B2", source="openrent", address=real_addr, bedrooms=5, tenure=Tenure.ROOM_ONLY, agent="Ag2", seen=dt.date(2026, 11, 2), street_pin_m=800.0)
    assert street_level_discrepancy_flags([bad_pin_a, bad_pin_b], idx, [], epc_index=epc) == []


def test_prohibited_fees_clause_scoped_exclusions():
    listing = Listing(
        listing_id="F1",
        source="openrent",
        address=normalise_address("10 Oak Rd, Leeds LS6"),
        bedrooms=2,
        tenure=Tenure.WHOLE_PROPERTY,
        seen=dt.date(2026, 11, 1),
        description="Agency admin fee of £150 applies to every tenant. Permitted holding deposit is 1 week's rent.",
    )
    flags = check_prohibited_fees(listing)
    assert len(flags) == 1 and flags[0].kind is FlagKind.PROHIBITED_FEE


def test_scheme_expiry_check_and_public_summary_placebo_cards(tmp_path):
    schemes_yaml = tmp_path / "schemes.yaml"
    schemes_yaml.write_text(
        """
- council: TestExpired
  scheme: additional
  start: "2021-01-01"
  end: "2026-11-01"
- council: TestSoon
  scheme: selective
  start: "2022-01-01"
  end: "2026-12-10"
""",
        encoding="utf-8",
    )
    expiry = scheme_expiry_check(schemes_yaml, today=dt.date(2026, 12, 6), warn_days=14)
    assert not expiry["ok"]
    assert not scheme_expiry_check(schemes_yaml)["ok"]
    assert len(expiry["expired"]) == 1 and expiry["expired"][0]["council"] == "TestExpired"
    assert len(expiry["expiring_soon"]) == 1 and expiry["expiring_soon"][0]["council"] == "TestSoon"

    report = {
        "audit_date": "2026-12-06",
        "expected_rates": {
            "national_unlicensed_share": 0.28,
            "mandatory_strong": {"rate": 0.22},
            "published": {
                "rate": 0.10,
                "rate_of_all_large_lets": 0.08,
                "strong_of_need_rate": 0.35,
                "n_needing_licence": 100,
                "ok": True,
            },
            "by_council": [],
        },
        "scheme_expiry": expiry,
        "failures": [],
    }
    placebo_report = {
        "ok": True,
        "all_core_classes_tested": True,
        "separation_auc": {"numbered": 0.99, "street_only": 0.91},
        "classes": {
            "licensed_street_only": {
                "role": "placebo",
                "n": 40,
                "published": 0,
                "published_ci95": [0.0, 0.088],
            },
            "unlicensed_numbered": {
                "role": "power",
                "n": 40,
                "published": 36,
                "licence_finding_rate": 0.90,
            },
            "unlicensed_street_only": {
                "role": "power",
                "n": 40,
                "published": 24,
                "licence_finding_rate": 0.65,
            },
        },
    }
    summ = public_summary(report, placebo_report=placebo_report)
    cards = {c["id"]: c for c in summ["cards"]}
    assert "end_to_end_placebos" in cards and cards["end_to_end_placebos"]["status"] == "pass"
    assert "scheme_expiry" in cards and cards["scheme_expiry"]["status"] == "fail"
    assert cards["national_rate"]["bars"][1]["value"] == 0.35


def test_evidence_archive_append_only_history_and_hygiene_gate(tmp_path):
    from landlord_radar.evidence_archive import archive_public_evidence
    import importlib.util

    arch_dir = tmp_path / "archive"
    p1 = {"listing_id": "openrent-10", "council": "Liverpool", "verdict_tier": "likely_illegal", "calibrated_flags": []}
    m1 = archive_public_evidence([p1], register_hashes={"Liverpool": "a" * 64}, out_dir=arch_dir, archived_at="2026-12-06T10:00:00Z")
    d1 = p1["evidence_sha256"]
    assert (arch_dir / "history" / f"openrent-10_{d1[:12]}.json").exists()
    assert len(m1["history"]) == 1

    # Second run with changed payload appends a new immutable snapshot without deleting the first.
    p2 = {"listing_id": "openrent-10", "council": "Liverpool", "verdict_tier": "high_priority", "calibrated_flags": []}
    m2 = archive_public_evidence([p2], register_hashes={"Liverpool": "a" * 64}, out_dir=arch_dir, archived_at="2026-12-06T11:00:00Z")
    d2 = p2["evidence_sha256"]
    assert d2 != d1
    assert (arch_dir / "history" / f"openrent-10_{d1[:12]}.json").exists()
    assert (arch_dir / "history" / f"openrent-10_{d2[:12]}.json").exists()
    assert len(m2["history"]) == 2

    spec = importlib.util.spec_from_file_location(
        "check_public_hygiene",
        Path(__file__).resolve().parents[1] / "scripts" / "check_public_hygiene.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    repo = tmp_path / "repo"
    (repo / "frontend" / "api" / "v1").mkdir(parents=True)
    (repo / "frontend" / "sv_assets" / "openrent-1").mkdir(parents=True)
    (repo / "frontend" / "sv_assets" / "openrent-1" / "target.jpg").write_bytes(b"jpg")
    (repo / "frontend" / "api" / "v1" / "index.json").write_text(json.dumps({"stats": {}}), encoding="utf-8")
    (repo / "frontend" / "audits.json").write_text(json.dumps({"failures": 0, "cards": []}), encoding="utf-8")
    good_prop = {
        "listing_id": "openrent-1",
        "determined_postcode_type": "street_level",
        "evidence_sha256": d1,
        "sv_verification": {"sv_target_img_rel": "sv_assets/openrent-1/target.jpg"},
    }
    (repo / "frontend" / "api" / "v1" / "alerts.json").write_text(
        json.dumps({"properties": [good_prop]}), encoding="utf-8"
    )
    assert mod.check_repo_hygiene(repo, deploy_check=True) == []

    bad_prop = dict(good_prop, raw_agent_name="Real Name", full_postcode="L6 1AA")
    (repo / "frontend" / "api" / "v1" / "alerts.json").write_text(
        json.dumps({"properties": [bad_prop]}), encoding="utf-8"
    )
    errs = mod.check_repo_hygiene(repo, deploy_check=True)
    assert any("raw_agent_name" in e for e in errs)
    assert any("full_postcode" in e for e in errs)


def test_audits_re_audit_fixes():
    import math
    import duckdb
    import pandas as pd
    from landlord_radar.audits import (
        identity_label,
        load_listing_frame,
        register_lag_confounder,
        wilson,
    )
    from landlord_radar.store import connect

    lo, hi = wilson(0, 10)
    assert lo == 0.0 and math.copysign(1.0, lo) == 1.0 and 0.0 < hi < 0.5

    refuted_lic = {
        "sv_verification": {"status": "refuted_wrong_uprn", "has_exterior_photo": True, "p_identity_before": 0.9, "door_licensed": False},
        "flag_kinds": ["no_licence_mandatory"],
        "calibrated_flags": [{"kind": "no_licence_mandatory", "scope": "licence", "p_joint": 0.5}],
    }
    assert identity_label(refuted_lic) is None

    # Within-council demeaning removes a pure cross-council baseline shift in register_lag_confounder.
    conn = connect(":memory:")
    conn.execute("INSERT INTO registers VALUES ('A', '2026-06-01', 'a.csv', 10, current_timestamp)")
    conn.execute("INSERT INTO registers VALUES ('B', '2026-11-01', 'b.csv', 10, current_timestamp)")
    # Council A has high lag AND high no-licence baseline; Council B has low lag AND low baseline; zero within-council trend.
    rows = []
    for i in range(40):
        rows.append({"council": "A", "seen": dt.date(2026, 11, 2) + dt.timedelta(days=i % 4), "bedrooms": 5, "max_tenants": 5,
                     "street_dwellings": 10, "street_licences": 0 if i < 36 else 1})
    for i in range(40):
        rows.append({"council": "B", "seen": dt.date(2026, 11, 2) + dt.timedelta(days=i % 4), "bedrooms": 5, "max_tenants": 5,
                     "street_dwellings": 10, "street_licences": 0 if i < 4 else 1})
    res_lag = register_lag_confounder(conn, pd.DataFrame(rows), n_perm=100, seed=0)
    assert abs(res_lag["trend"]["corr_lag_with_strong"]) < 0.1

    # load_listing_frame includes -secondpass flags.
    conn.execute(
        "INSERT INTO listings (listing_id, seen, street_key, postcode_outward, bedrooms) "
        "VALUES ('openrent-sp1', '2026-12-01', 'oak rd', 'L6', 5)"
    )
    conn.execute(
        "INSERT INTO flags (run_id, listing_id, kind, p_identity, p_breach, p_joint, severity) "
        "VALUES ('run-1-secondpass', 'openrent-sp1', 'no_licence_mandatory', 0.9, 0.9, 0.7, 'strong')"
    )
    conn.execute(
        "INSERT INTO flags (run_id, listing_id, kind, p_identity, p_breach, p_joint, severity) "
        "VALUES ('run-1', 'openrent-sp1', 'mees_breach', 0.9, 0.8, 0.4, 'review')"
    )
    df = load_listing_frame(conn, run_id="run-1")
    row = df[df["listing_id"] == "openrent-sp1"].iloc[0]
    assert bool(row["mandatory_strong"]) is True and bool(row["mandatory_any"]) is True
    conn.close()

    # public_summary: real failed placebo count, n_linked, and clean scheme_expiry card.
    summ = public_summary(
        {
            "expected_rates": {},
            "licence_uprn_validity": [{"council": "Liverpool", "n_linked": 100, "in_own_district": 0.99, "ok": True}],
            "register_parse_quality": [{"council": "Liverpool", "reachable": 0.95, "measurable": True, "ok": True}],
            "scheme_expiry": {"expired": [{"council": "X", "scheme": "selective", "end": "2026-01-01"}], "expiring_soon": [], "ok": False},
        },
        placebo_report={
            "ok": False,
            "classes": {"small_let": {"role": "placebo", "n": 25, "published": 1, "published_ci95": [0.0, 0.2]}},
            "separation_auc": {},
        },
    )
    cards = {c["id"]: c for c in summ["cards"]}
    assert "1 accusations published" in cards["end_to_end_placebos"]["result"]
    assert "99%" in cards["register_integrity"]["result"]
    assert cards["scheme_expiry"]["gate"] is True and "`" not in cards["scheme_expiry"]["rule"]
    assert cards["scheme_expiry"]["items"][0]["display_only"] is True


def test_evidence_archive_rejects_traversal_and_persists_raw_html_sha256(tmp_path):
    import pytest
    from landlord_radar.evidence_archive import archive_public_evidence

    with pytest.raises(ValueError, match="Invalid listing_id"):
        archive_public_evidence([{"listing_id": "../bad", "calibrated_flags": []}], out_dir=tmp_path)

    raw_sha = "f" * 64
    prop = {"listing_id": "openrent-99", "verdict_tier": "likely_illegal", "calibrated_flags": []}
    archive_public_evidence([prop], raw_by_id={"openrent-99": {"raw_html_sha256": raw_sha}}, out_dir=tmp_path)
    saved = json.loads((tmp_path / "openrent-99.json").read_text())
    assert saved["payload"]["raw_html_sha256"] == raw_sha


def test_plain_english_calibration_prose_has_explicit_dates_and_no_semicolons(monkeypatch):
    import re
    import landlord_radar.register_staleness as rs
    from landlord_radar.calibration import tier_detail

    monkeypatch.setattr(rs, "load_fit", lambda path=None: {"councils": {"Leeds": {"effective_date": "2026-06-01", "hazard_per_month": 0.05}}})
    out = recalibrate_property(
        _prop(
            council="Leeds",
            register_snapshot_date="2026-07-01",
            advert_first_seen="2026-11-20",
            advert_available_from="2027-07-01",
            street_alternative_status="stronger_match",
            street_sweep={"p_street": 0.9, "n_buildings": 10, "n_compliant": 0, "scope": "licence"},
        ),
        "2026-11-21",
    )
    f = next(x for x in out["calibrated_flags"] if x["kind"] == "no_licence_mandatory")
    assert "1 June 2026" in f["staleness_note"] and "1 July 2027" in f["staleness_note"]
    assert not re.search(r"\d{4}-\d{2}-\d{2}", f["staleness_note"])
    assert ";" not in f["staleness_note"]

    td = tier_detail(
        "likely_illegal",
        p_statutory=0.65,
        active_flags=[{"kind": "no_licence_mandatory", "label": "Unlicensed Large Shared House", "category": "statutory", "scope": "licence", "status": "active", "p_joint": 0.65}],
        sv_status="confirmed_match",
        street_alt="exempt_sv_confirmed",
        street_note=None,
        register_snapshot_date="2026-08-05",
        seen_date="2026-12-06",
    )
    assert "5 August 2026" in td and ";" not in td and not re.search(r"\d{4}-\d{2}-\d{2}", td)


def test_available_from_matching_last_seen_does_not_trigger_starts_later(monkeypatch):
    import landlord_radar.register_staleness as rs

    monkeypatch.setattr(rs, "load_fit", lambda path=None: {"councils": {"Manchester": {"effective_date": "2026-08-11", "hazard_per_month": 0.03}}})
    same_as_last_seen = recalibrate_property(
        _prop(
            council="Manchester",
            register_snapshot_date="2026-08-11",
            advert_first_seen="2026-09-09",
            advert_last_seen="2026-09-29",
            advert_available_from="2026-09-29",
            street_alternative_status="stronger_match",
            street_sweep={"p_street": 0.9, "n_buildings": 10, "n_compliant": 0, "scope": "licence"},
        ),
        "2026-12-06",
    )
    assert same_as_last_seen["advert_starts_later"] is False
    assert "advert_start_date" not in same_as_last_seen
    f_now = next(x for x in same_as_last_seen["calibrated_flags"] if x["kind"] == "no_licence_mandatory")
    assert "recorded this advert" in f_now["staleness_note"]
    assert "starts on" not in f_now["staleness_note"]
    assert "register-age discount" in f_now["staleness_note"]

    future_start = recalibrate_property(
        _prop(
            council="Manchester",
            register_snapshot_date="2026-08-11",
            advert_first_seen="2026-09-09",
            advert_last_seen="2026-09-29",
            advert_available_from="2027-07-01",
            street_alternative_status="stronger_match",
            street_sweep={"p_street": 0.9, "n_buildings": 10, "n_compliant": 0, "scope": "licence"},
        ),
        "2026-12-06",
    )
    assert future_start["advert_starts_later"] is True
    assert future_start["advert_start_date"] == "2027-07-01"
    f_fut = next(x for x in future_start["calibrated_flags"] if x["kind"] == "no_licence_mandatory")
    assert "starts on 1 July 2027" in f_fut["staleness_note"]


def test_register_staleness_backtest_runs_and_summarises():
    from landlord_radar.audits import public_summary, register_staleness_backtest
    from landlord_radar.store import connect

    conn = connect(":memory:")
    conn.execute(
        "INSERT INTO licences (council, licence_id, street_key, postcode_outward, issued, snapshot_date) "
        "VALUES ('TestCouncil', 'L1', 'old st', 'T1', '2026-01-10', '2026-10-01'), "
        "('TestCouncil', 'L2', 'new st', 'T1', '2026-09-15', '2026-10-01')"
    )
    conn.execute(
        "INSERT INTO listings (listing_id, seen, street_key, postcode_outward, bedrooms) VALUES "
        "('a1', '2026-10-01', 'new st', 'T1', 5), "
        "('a2', '2026-10-01', 'quiet st', 'T1', 5)"
    )
    fit = {"councils": {"TestCouncil": {"effective_date": "2026-10-01", "hazard_per_month": 0.05}}}
    res = register_staleness_backtest(conn, fit=fit, horizons_months=(2,))
    conn.close()
    assert res["ok"] is True
    assert len(res["horizons"]) == 1
    h2 = res["horizons"][0]
    assert h2["n_adverts"] == 2 and h2["got_street_licence"] == 1
    assert h2["observed_still_unlicensed"] == 0.5
    summ = public_summary({"register_staleness_backtest": res})
    card = next(c for c in summ["cards"] if c["id"] == "register_staleness_backtest")
    assert "register-age" in card["title"].lower() and len(card["bars"]) == 2


def test_scheme_expiry_accepts_verified_lapse_only_after_end(tmp_path):
    from landlord_radar.licensing import load_designations

    schemes_yaml = tmp_path / "schemes.yaml"
    schemes_yaml.write_text(
        """
- council: TestLapsed
  scheme: additional
  start: "2021-01-01"
  end: "2026-11-01"
  lapse_verified: "2026-11-05"
- council: TestCheckedTooEarly
  scheme: additional
  start: "2021-01-01"
  end: "2026-11-01"
  lapse_verified: "2026-10-01"
""",
        encoding="utf-8",
    )
    expiry = scheme_expiry_check(schemes_yaml, today=dt.date(2026, 12, 6))
    assert [r["council"] for r in expiry["lapsed_verified"]] == ["TestLapsed"]
    assert [r["council"] for r in expiry["expired"]] == ["TestCheckedTooEarly"]
    assert not expiry["ok"]

    schemes_yaml.write_text(schemes_yaml.read_text().split("- council: TestCheckedTooEarly")[0], encoding="utf-8")
    assert scheme_expiry_check(schemes_yaml, today=dt.date(2026, 12, 6))["ok"]
    # The designation still stops applying after its end date.
    (d,) = load_designations(schemes_yaml)
    assert d.in_force_on(dt.date(2026, 10, 1)) and not d.in_force_on(dt.date(2026, 11, 2))
