"""Measured completeness and currency of a council's register (register_quality)."""

import datetime as dt

from landlord_radar.register_quality import (
    _months_back,
    date_quality,
    expected_hmos_for_council,
    load_expected_hmos,
    load_lahs,
)


def _monthly(rate, snapshot, missing_last=0, holes=()):
    months = _months_back(dt.date(snapshot.year, snapshot.month, 1), 59)
    return {m: (0 if i < missing_last or i in holes else rate) for i, m in enumerate(months)}


def test_a_steady_complete_register_measures_complete_and_current():
    q = date_quality(_monthly(20, dt.date(2026, 11, 20)), dt.date(2026, 11, 20))
    assert q["completeness"] == 1.0 and q["currency_date"] == "2026-10-31" and q["missing_recent"] == 0


def test_a_fresh_download_that_stops_months_early_is_measured_as_such():
    q = date_quality(_monthly(30, dt.date(2026, 11, 20), missing_last=3), dt.date(2026, 11, 20))
    assert q["currency_date"] == "2026-07-31" and q["missing_recent"] == 90
    assert abs(q["completeness"] - 56 * 30 / (56 * 30 + 90)) < 1e-3


def test_empty_months_count_as_missing_only_for_councils_that_issue_steadily():
    big = date_quality(_monthly(10, dt.date(2026, 11, 20), holes=(10, 11, 12)), dt.date(2026, 11, 20))
    assert big["missing_holes"] == 30 and big["completeness"] < 1.0
    small = date_quality(_monthly(2, dt.date(2026, 11, 20), holes=(10, 11, 12)), dt.date(2026, 11, 20))
    assert small["missing_holes"] == 0


def test_scoring_uses_the_measured_completeness_for_every_licence_finding():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from test_calibration import _base_prop

    from landlord_radar.calibration import recalibrate_property

    reg = {"council": "Bristol, City of", "snapshot_date": "2026-11-17", "schemes": ["mandatory", "selective"],
           "completeness": {"mandatory": 0.9, "other": 0.8}}
    flags = dict(flag_kinds=["no_licence_mandatory", "no_licence_selective"],
                 reasons_parsed=[{"kind": "no_licence_mandatory", "qualifier": "street-level", "score": 0.9},
                                 {"kind": "no_licence_selective", "qualifier": "street-level", "score": 0.9}],
                 flag_probs={"no_licence_mandatory": {"p_breach": 0.92}, "no_licence_selective": {"p_breach": 0.6}})
    res = recalibrate_property(_base_prop(council="Bristol, City of", **flags), "2026-11-17", {"Bristol, City of": reg})
    f = {x["kind"]: x for x in res["calibrated_flags"]}
    from landlord_radar.constants import p_unlicensed_given_not_found as f_c
    assert abs(f["no_licence_mandatory"]["p_breach"] - 0.92 * f_c(0.9)) < 1e-3
    assert abs(f["no_licence_selective"]["p_breach"] - 0.6 * f_c(0.8)) < 1e-3


def test_load_expected_hmos_combines_england_and_wales_totals():
    lahs = load_lahs()
    assert lahs["liverpool"]["estimated_hmos"] == 16494
    assert lahs["bristol"]["estimated_hmos"] == 13349
    hmos = load_expected_hmos()
    assert hmos["england_total_hmos"] == 458855
    assert hmos["wales_total_hmos"] == 18490
    assert hmos["total_ew_hmos"] == 477345
    assert expected_hmos_for_council("Bristol, City of", hmos) == 13349
    assert expected_hmos_for_council("Cardiff", hmos) == 7000
    assert expected_hmos_for_council("Swansea", hmos) == 2500
