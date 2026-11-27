"""Street sweep: accept a frontage only when it clearly beats every other image."""

from landlord_radar.streetview import SweepFrontage, pick_sweep_match


def _f(sim: float, inliers: int = 0, pano: str = "p") -> SweepFrontage:
    return SweepFrontage(panoid=pano, lat=0.0, lng=0.0, heading_deg=0.0, similarity=sim, orb_inliers=inliers, image_path=None)


def test_clear_winner_along_the_street_is_accepted():
    winner, runner_up = pick_sweep_match([_f(0.86, pano="a"), _f(0.55, pano="b")], other_similarities=[0.48])
    assert winner is not None and winner.panoid == "a"
    assert runner_up == 0.55


def test_confirmation_thresholds_match_the_blind_test_calibration():
    from landlord_radar.streetview import is_confirmed_frontage_match

    assert is_confirmed_frontage_match(0.83, 0.21)
    assert not is_confirmed_frontage_match(0.80, 0.30)  # below the calibrated similarity floor
    assert not is_confirmed_frontage_match(0.90, 0.15)  # not clear enough of the most similar neighbour
    assert not is_confirmed_frontage_match(0.95, None)  # nothing to compare against


def test_look_alike_terrace_gives_no_winner():
    winner, _ = pick_sweep_match([_f(0.86, pano="a"), _f(0.80, pano="b")], other_similarities=[0.40])
    assert winner is None


def test_first_suggested_house_counts_as_competition():
    winner, _ = pick_sweep_match([_f(0.86)], other_similarities=[0.75])
    assert winner is None


def test_a_single_image_with_nothing_to_beat_is_not_a_match():
    winner, _ = pick_sweep_match([_f(0.95)], other_similarities=[])
    assert winner is None
