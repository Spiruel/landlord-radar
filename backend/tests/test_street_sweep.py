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


def test_expanded_street_candidates_returns_remaining_houses_nearest_pin_first():
    import duckdb
    from landlord_radar.streetview import expanded_street_candidates

    conn = duckdb.connect()
    try:
        conn.execute(
            "CREATE TABLE epc_records (uprn VARCHAR, street_key VARCHAR, primary_number INTEGER, "
            "number_suffix VARCHAR, postcode_outward VARCHAR, address_raw VARCHAR, current_band VARCHAR, lodgement_date DATE)"
        )
        conn.execute("CREATE TABLE uprn_points (uprn VARCHAR, lat DOUBLE, lng DOUBLE)")
        rows = [
            ("u1", 10, 51.4840, -2.5550),
            ("u2", 20, 51.4842, -2.5554),
            ("u3", 48, 51.4843, -2.5557),  # already checked
            ("u4", 5, 51.4846, -2.5565),
        ]
        for uid, door, lat, lng in rows:
            conn.execute(
                "INSERT INTO epc_records VALUES (?, 'barkleys hill', ?, NULL, 'BS16', ?, 'D', DATE '2022-01-01')",
                [uid, door, f"{door} Barkleys Hill"],
            )
            conn.execute("INSERT INTO uprn_points VALUES (?, ?, ?)", [uid, lat, lng])

        res = expanded_street_candidates(
            conn,
            street_key="barkleys hill",
            postcode_outward="BS16",
            pin_lat=51.48425,
            pin_lng=-2.5555,
            exclude_uprns={"u3"},
            limit=2,
        )
        assert [r["uprn"] for r in res] == ["u2", "u1"]
        assert "u3" not in [r["uprn"] for r in res]
    finally:
        conn.close()


def test_same_door_under_another_uprn_is_not_its_own_neighbour():
    """openrent-3095243: the ray hit UPRN 110284 (no EPC, door from Street View's label), the
    sweep viewed 17 Arlington Road as UPRN 110387. That view is the suggested house, not the
    most similar neighbour; with it excluded the real neighbour (39) gives margin 0.232."""
    from landlord_radar.streetview import is_confirmed_frontage_match, is_suggested_house

    def v(door, uprn, sim, street="arlington rd"):
        return SweepFrontage(panoid="p", lat=0.0, lng=0.0, heading_deg=0.0, similarity=sim, orb_inliers=0,
                             image_path=None, door=door, uprn=uprn, street_key=street)

    views = [v(17, "110387", 0.7165), v(39, "111190", 0.6735), v(11, "110205", 0.6677), v(17, "9", 0.99, "other rd")]
    kw = dict(target_uprn="110284", target_door=17, target_street="arlington rd")
    others = [x for x in views if not is_suggested_house(x, **kw)]
    assert [x.uprn for x in others] == ["111190", "110205", "9"]  # same door on another street stays a neighbour
    assert is_suggested_house(v(5, "110284", 0.5), **kw)  # same UPRN always counts
    others = [x for x in others if x.street_key == "arlington rd"]
    margin = 0.9053 - max(x.similarity for x in others)
    assert is_confirmed_frontage_match(0.9053, margin)
    assert not is_confirmed_frontage_match(0.9053, 0.9053 - 0.7165)  # the old, self-beaten margin
