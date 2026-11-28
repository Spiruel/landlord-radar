"""The trained matcher's decisions over the houses viewed, and its fallbacks."""

from pathlib import Path

import duckdb

from landlord_radar.frontage_model import load_frontage_scorer
from landlord_radar.streetview import SweepFrontage, _street_houses, candidate_posterior, trained_decision

CAL = {"combine_old_weight": 1.0, "combine_new_weight": 3.0, "combined_p_confirm": 0.82, "combined_refute_ratio": 0.6}


def _v(door: int, sim: float, combined: float | None) -> SweepFrontage:
    return SweepFrontage(panoid="p", lat=0, lng=0, heading_deg=0, similarity=sim, orb_inliers=0, image_path=None,
                         door=door, uprn=f"u{door}", combined=combined)


def test_posterior_uses_the_combined_score_when_every_view_has_one():
    views = [_v(1, 0.9, 1.0), _v(3, 0.1, 3.0)]
    post = candidate_posterior(views)
    assert post[1] > post[0]  # combined decides, not the hand-weighted similarity
    assert candidate_posterior([_v(1, 0.9, None), _v(3, 0.1, 3.0)])[0] > 0.5  # mixed: falls back


def test_confirms_only_a_clear_winner_and_rules_out_an_unlikely_target():
    views = [_v(1, 0.5, 6.0), _v(3, 0.5, 1.0), _v(5, 0.5, 1.0), _v(7, 0.5, 1.0)]
    d = trained_decision(views, target_uprn="u1", target_door=1, cal=CAL)
    assert d["confirmed"] == 0 == d["target"] and not d["target_ruled_out"]
    d2 = trained_decision(views, target_uprn="u3", target_door=3, cal=CAL)
    assert d2["confirmed"] == 0 and d2["target"] == 1 and d2["target_ruled_out"]
    close = [_v(1, 0.5, 2.0), _v(3, 0.5, 1.8), _v(5, 0.5, 1.0)]
    assert trained_decision(close, target_uprn="u1", target_door=1, cal=CAL)["confirmed"] is None


def test_missing_model_means_no_trained_scores(tmp_path: Path):
    assert load_frontage_scorer(tmp_path / "absent.pt") is None


def test_flats_in_one_building_are_one_candidate():
    c = duckdb.connect()
    c.execute("CREATE TABLE epc_records (uprn VARCHAR, street_key VARCHAR, primary_number INTEGER, number_suffix VARCHAR, "
              "postcode_outward VARCHAR, address_raw VARCHAR, current_band VARCHAR, lodgement_date DATE)")
    c.execute("CREATE TABLE uprn_points (uprn VARCHAR, lat DOUBLE, lng DOUBLE)")
    for uprn, door, suf, lat in [("a", 487, None, 52.0), ("b", 487, "a", 52.00002), ("c", 12, None, 52.001),
                                 ("d", 12, "a", 52.0015)]:
        c.execute("INSERT INTO epc_records VALUES (?, 'nuthall rd', ?, ?, 'NG8', 'x', 'D', DATE '2020-01-01')",
                  [uprn, door, suf])
        c.execute("INSERT INTO uprn_points VALUES (?, ?, -1.2)", [uprn, lat])
    got = sorted((h["door"], h["suffix"]) for h in _street_houses(c, "nuthall rd", "NG8"))
    assert got == [(12, ""), (12, "a"), (487, "")]  # 12a stands 55 m away: a separate house
