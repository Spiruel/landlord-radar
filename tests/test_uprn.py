"""Tests for the OS Open UPRN loader, spatial index, and geo-to-EPC
identity matching.

Synthetic UPRN/EPC fixtures throughout (invariant 7: no network, no real
41.6M-row download in tests) - EXCEPT the coordinate-transform ground-truth
values in test_wgs84_to_osgb36_matches_real_uprn_points, which are literal
numbers copied from real rows in the actual OS Open UPRN download
(data/osopenuprn_202608_csv), spanning southern England to Glasgow. Copying
a handful of published numbers into a test file is not "using the dataset"
in any sense invariant 7 cares about (no file is read, no network call is
made) - it is the only way to pin a geodetic transform against reality at
all, and this codebase already accepts recorded outcomes from a real
session as fixture data (e.g. openrent.py's own docstring citing "50" as an
observed bad bedroom count).
"""

from __future__ import annotations

import pytest

from landlord_radar.epc import EpcStreetMatch
from landlord_radar.normalise import normalise_address
from landlord_radar.schema import EpcRecord
from landlord_radar.uprn import (
    GEO_NULL_DISTANCE_M,
    GEO_PIN_MATCH_PRIOR,
    GEO_PRECISE_MAX_DISTANCE_M,
    GEO_PRECISE_MIN_POSTERIOR,
    GEO_SIGMA_PRECISE_M,
    GeoEpcMatch,
    UprnIndex,
    _posterior_over_candidates,
    geo_match_epc,
    grid_cells,
    load_uprn_csv,
    wgs84_to_osgb36,
)

# (lat, lon, easting, northing) - real rows sampled from
# data/osopenuprn_202608_csv this session, spread from southern England to
# Glasgow, so the transform is validated across the whole country, not one
# corner of it.
REAL_UPRN_GROUND_TRUTH = [
    (51.4526038, -2.6020703, 358260.99, 172796.83),
    (51.5266333, -2.6793612, 352967.00, 181077.00),
    (51.3453729, 0.5420196, 577132.02, 163765.96),
    (51.4623224, -0.0275909, 537116.00, 175550.00),
    (51.5421823, -0.1744385, 526694.00, 184166.00),
    (52.2358476, -0.2429112, 520084.49, 261192.15),
    (55.8095646, -4.2954352, 256243.00, 659751.00),
    (51.5062203, -0.1203262, 530549.00, 180262.00),
]


def test_wgs84_to_osgb36_matches_real_uprn_points():
    """The transform (Helmert WGS84->Airy1830 + National Grid projection,
    no OSTN15 correction grid) is documented to be accurate to within
    about 5m across Great Britain - this pins it against real published
    points rather than trusting the constants were transcribed correctly."""
    for lat, lon, easting_true, northing_true in REAL_UPRN_GROUND_TRUTH:
        easting, northing = wgs84_to_osgb36(lat, lon)
        error_m = ((float(easting) - easting_true) ** 2 + (float(northing) - northing_true) ** 2) ** 0.5
        assert error_m < 5.0, f"({lat}, {lon}): {error_m:.2f}m error, expected < 5m"


def test_wgs84_to_osgb36_is_vectorised():
    lats = [p[0] for p in REAL_UPRN_GROUND_TRUTH]
    lons = [p[1] for p in REAL_UPRN_GROUND_TRUTH]
    eastings, northings = wgs84_to_osgb36(lats, lons)
    assert len(eastings) == len(REAL_UPRN_GROUND_TRUTH)
    for (easting, northing), (_, _, e_true, n_true) in zip(zip(eastings, northings), REAL_UPRN_GROUND_TRUTH):
        assert abs(float(easting) - e_true) < 5.0
        assert abs(float(northing) - n_true) < 5.0


# --------------------------------------------------------------------------
# load_uprn_csv
# --------------------------------------------------------------------------

UPRN_CSV_HEADER = "UPRN,X_COORDINATE,Y_COORDINATE,LATITUDE,LONGITUDE\n"


def _write_uprn_csv(tmp_path, rows: str):
    path = tmp_path / "osopenuprn_test.csv"
    path.write_text(UPRN_CSV_HEADER + rows)
    return path


def test_load_uprn_csv_parses_real_shaped_rows(tmp_path):
    path = _write_uprn_csv(tmp_path, (
        "1,358260.99,172796.83,51.4526038,-2.6020703\n"
        "26,352967.00,181077.00,51.5266333,-2.6793612\n"
    ))
    load = load_uprn_csv(path)
    assert len(load.points) == 2
    assert set(load.points["uprn"]) == {"1", "26"}
    row = load.points[load.points["uprn"] == "1"].iloc[0]
    assert row["easting"] == pytest.approx(358260.99)
    assert row["northing"] == pytest.approx(172796.83)


def test_grid_cells_collapses_nearby_points_into_shared_cells():
    points = [(51.500, -0.100), (51.501, -0.101)]  # ~100m apart, same 0.02-degree cell
    cells = grid_cells(points, cell_degrees=0.02)
    # Each point contributes its own cell plus 8 neighbours (see grid_cells'
    # own docstring); two points ~100m apart share almost all of that 3x3
    # block, so the union is nowhere near 18 distinct cells.
    assert len(cells) < 12


def test_grid_cells_covers_every_input_point():
    """Each point's own cell (round(lat/cell_degrees), round(lng/cell_degrees))
    must always be present, not just its neighbours."""
    points = [(51.5, -0.1), (53.8, -1.5), (55.8, -4.3)]  # London, Leeds, Glasgow
    cells = grid_cells(points, cell_degrees=0.02)
    for lat, lng in points:
        assert (round(lat / 0.02), round(lng / 0.02)) in cells


def test_grid_cells_widely_separated_points_stay_distinct():
    """The bug this pins, found against real data: a single min/max
    bounding box over a nationally-scattered set of listings (Leeds,
    London, Glasgow) covers most of the country even though the points are
    sparse islands within it - a grid-cell key set has no such blowup,
    since each point only ever contributes its own small 3x3 neighbourhood
    regardless of how far apart the points are."""
    points = [(51.5, -0.1), (53.8, -1.5), (55.8, -4.3)]  # London, Leeds, Glasgow
    cells = grid_cells(points, cell_degrees=0.02)
    # Three 3x3 neighbourhoods, none overlapping (the points are degrees
    # apart) - at most 27 cells, nowhere near a bounding box's row count.
    assert len(cells) <= 27


def test_load_uprn_csv_accepts_grid_cells(tmp_path):
    path = _write_uprn_csv(tmp_path, (
        "1,358260.99,172796.83,51.4526038,-2.6020703\n"   # Bristol area
        "131000016,256243.00,659751.00,55.8095646,-4.2954352\n"  # Glasgow area
        "999,530549.00,180262.00,51.5062203,-0.1203262\n"  # London area, excluded
    ))
    cells = grid_cells([(51.45, -2.60), (55.81, -4.30)], cell_degrees=0.02)  # Bristol + Glasgow only
    load = load_uprn_csv(path, cells=cells)
    assert set(load.points["uprn"]) == {"1", "131000016"}


def test_load_uprn_csv_grid_cells_filters_before_materializing(tmp_path):
    path = _write_uprn_csv(tmp_path, (
        "1,358260.99,172796.83,51.4526038,-2.6020703\n"   # Bristol area
        "131000016,256243.00,659751.00,55.8095646,-4.2954352\n"  # Glasgow area
    ))
    bristol_cells = grid_cells([(51.45, -2.60)], cell_degrees=0.02)
    load = load_uprn_csv(path, cells=bristol_cells)
    assert list(load.points["uprn"]) == ["1"]


def test_load_uprn_csv_empty_cells_matches_nothing(tmp_path):
    path = _write_uprn_csv(tmp_path, "1,358260.99,172796.83,51.4526038,-2.6020703\n")
    load = load_uprn_csv(path, cells=set())
    assert load.points.empty


def test_load_uprn_csv_drops_rows_with_no_coordinate(tmp_path):
    path = _write_uprn_csv(tmp_path, "1,,,51.45,-2.6\n2,358260.99,172796.83,51.4526038,-2.6020703\n")
    load = load_uprn_csv(path)
    assert list(load.points["uprn"]) == ["2"]


# --------------------------------------------------------------------------
# UprnIndex
# --------------------------------------------------------------------------


def _index_from(rows: list[tuple[str, float, float, float, float]]) -> UprnIndex:
    import pandas as pd
    df = pd.DataFrame(rows, columns=["uprn", "easting", "northing", "lat", "lng"])
    return UprnIndex(df)


def test_uprn_index_finds_candidates_within_radius_sorted_by_distance():
    index = _index_from([
        ("near", 1000.0, 1000.0, 51.0, -2.0),
        ("far", 1000.0, 1100.0, 51.0, -2.0),  # 100m away
        ("outside", 5000.0, 5000.0, 51.0, -2.0),
    ])
    candidates = index.candidates_within(1000.0, 1000.0, radius_m=150.0)
    assert [c[0] for c in candidates] == ["near", "far"]
    assert candidates[0][1] == pytest.approx(0.0)
    assert candidates[1][1] == pytest.approx(100.0)


def test_uprn_index_empty_when_nothing_in_radius():
    index = _index_from([("a", 0.0, 0.0, 51.0, -2.0)])
    assert index.candidates_within(10000.0, 10000.0, radius_m=50.0) == []


def test_uprn_index_handles_zero_points():
    index = _index_from([])
    assert len(index) == 0
    assert index.candidates_within(0.0, 0.0, radius_m=100.0) == []


# --------------------------------------------------------------------------
# _posterior_over_candidates
# --------------------------------------------------------------------------


def test_posterior_lone_close_candidate_gets_high_but_not_certain_confidence():
    """A single, very close candidate is strong evidence, but never
    treated as absolutely certain - there is always a live null hypothesis
    (the pin doesn't correspond to any known UPRN at all)."""
    p = _posterior_over_candidates([0.0], sigma_m=10.0, prior=0.5, null_distance_m=40.0)
    assert 0.9 < p[0] < 1.0


def test_posterior_lone_far_candidate_gets_low_confidence():
    """The single-candidate blind spot this model exists to avoid: a
    candidate near the edge of the search radius must not be treated as
    confident just because it has no competitors."""
    p = _posterior_over_candidates([70.0], sigma_m=10.0, prior=0.5, null_distance_m=40.0)
    assert p[0] < 0.1


def test_posterior_splits_between_near_equidistant_candidates():
    p = _posterior_over_candidates([5.0, 5.1], sigma_m=10.0, prior=0.5, null_distance_m=40.0)
    assert p[0] == pytest.approx(p[1], rel=0.05)
    assert p[0] < 0.6  # neither one should look confident alone


def test_posterior_closer_candidate_beats_further_one():
    p = _posterior_over_candidates([5.0, 30.0], sigma_m=10.0, prior=0.5, null_distance_m=40.0)
    assert p[0] > p[1]


def test_posterior_real_sycamore_road_distances_clear_the_precise_bar_at_the_retuned_sigma():
    """Pins the real-data calibration finding behind GEO_SIGMA_PRECISE_M's
    retune from 10.0 to 5.0 this session - see that constant's own
    docstring. Real candidate distance sets from two actual listings on
    the same real, densely-terraced street (Sycamore Road, B66): one
    already-known-correct match (2.3m, its nearest real competitor a full
    13.0m away - 61 total candidates within 75m), and one that was
    previously too-cautious (2.0m, nearest real competitor 4.8m away - 46
    candidates). At the OLD sigma both would have scored 0.57/0.32
    respectively (the second failing GEO_PRECISE_MIN_POSTERIOR entirely);
    at the retuned sigma both clear it, and the already-correct one
    strengthens rather than weakens - the two moved the same direction on
    real data, not just one."""
    already_correct = [2.3, 13.0, 18.1, 24.9, 27.3] + [30.0 + i for i in range(56)]  # 61 total, real-shaped tail
    previously_too_cautious = [2.0, 4.8, 12.3, 14.8, 18.5] + [30.0 + i for i in range(41)]  # 46 total
    for distances in (already_correct, previously_too_cautious):
        p_old = _posterior_over_candidates(distances, sigma_m=10.0, prior=GEO_PIN_MATCH_PRIOR, null_distance_m=GEO_NULL_DISTANCE_M)
        p_new = _posterior_over_candidates(distances, sigma_m=GEO_SIGMA_PRECISE_M, prior=GEO_PIN_MATCH_PRIOR, null_distance_m=GEO_NULL_DISTANCE_M)
        assert p_new[0] > p_old[0]
        assert p_new[0] >= GEO_PRECISE_MIN_POSTERIOR


def test_posterior_empty_input():
    assert _posterior_over_candidates([], sigma_m=10.0, prior=0.5, null_distance_m=40.0) == []


# --------------------------------------------------------------------------
# geo_match_epc: precise vs imprecise dispatch
# --------------------------------------------------------------------------


def _epc(lmk_key: str, uprn: str, habitable_rooms: int = 4, band: str = "D") -> EpcRecord:
    return EpcRecord(
        lmk_key=lmk_key, uprn=uprn, address=normalise_address(f"{lmk_key} Example Road, LS6 1AA"),
        habitable_rooms=habitable_rooms, current_band=band,
    )


def test_geo_match_epc_precise_when_one_close_unambiguous_candidate():
    index = _index_from([("100", 1000.0, 1000.0, 51.0, -2.0)])
    easting, northing = 1000.0, 1000.0
    # Reverse-engineer a lat/lng that maps back near (easting, northing):
    # simplest robust approach for a unit test is to patch the pin directly
    # at the UPRN's own coordinates via wgs84_to_osgb36's inverse being
    # unnecessary - just place the candidate at the SAME projected point
    # the test pin will convert to, using a real lat/lng and the matching
    # projected point for it (LS6 area, from REAL_UPRN_GROUND_TRUTH-style
    # values is unnecessary precision here; using the real transform both
    # ways keeps this internally consistent).
    lat, lng = 53.80, -1.55  # Leeds area
    e, n = wgs84_to_osgb36(lat, lng)
    index = _index_from([("100", float(e), float(n), lat, lng)])
    epc_by_uprn = {"100": _epc("EPC1", "100", habitable_rooms=6)}

    result = geo_match_epc(lat, lng, index, epc_by_uprn)
    assert isinstance(result, GeoEpcMatch)
    assert result.matched is not None
    assert result.matched.lmk_key == "EPC1"
    assert result.street_match is None
    assert result.p_identity >= 0.5


def test_geo_match_epc_imprecise_when_candidate_too_far_for_precise_tier():
    lat, lng = 53.80, -1.55
    e, n = wgs84_to_osgb36(lat, lng)
    # Offset the candidate well past GEO_PRECISE_MAX_DISTANCE_M but still
    # inside the wide search radius.
    offset = GEO_PRECISE_MAX_DISTANCE_M + 20.0
    index = _index_from([("100", float(e) + offset, float(n), lat, lng)])
    epc_by_uprn = {"100": _epc("EPC1", "100", habitable_rooms=6)}

    result = geo_match_epc(lat, lng, index, epc_by_uprn)
    assert result.matched is None
    assert isinstance(result.street_match, EpcStreetMatch)
    assert result.street_match.candidate_count == 1
    assert result.street_match.max_habitable_rooms == 6


def test_geo_match_epc_imprecise_when_multiple_close_competing_candidates():
    """Two near-equidistant candidates: neither individually clears the
    precise tier's posterior bar, so this falls back to the aggregate
    view describing both, not an arbitrary pick of one."""
    lat, lng = 53.80, -1.55
    e, n = wgs84_to_osgb36(lat, lng)
    index = _index_from([
        ("100", float(e) + 5.0, float(n), lat, lng),
        ("200", float(e) - 5.0, float(n), lat, lng),
    ])
    epc_by_uprn = {
        "100": _epc("EPC1", "100", habitable_rooms=4),
        "200": _epc("EPC2", "200", habitable_rooms=8),
    }
    result = geo_match_epc(lat, lng, index, epc_by_uprn)
    assert result.matched is None
    assert result.street_match is not None
    assert result.street_match.candidate_count == 2
    assert result.street_match.max_habitable_rooms == 8


def test_geo_match_epc_none_when_no_epc_linked_uprn_nearby():
    lat, lng = 53.80, -1.55
    e, n = wgs84_to_osgb36(lat, lng)
    index = _index_from([("100", float(e) + 500.0, float(n), lat, lng)])  # well outside wide radius
    epc_by_uprn = {"100": _epc("EPC1", "100")}
    result = geo_match_epc(lat, lng, index, epc_by_uprn)
    assert result.matched is None
    assert result.street_match is None
    assert result.p_identity is None


def test_geo_match_epc_ignores_uprns_with_no_epc_record():
    lat, lng = 53.80, -1.55
    e, n = wgs84_to_osgb36(lat, lng)
    index = _index_from([("no-epc", float(e), float(n), lat, lng)])
    result = geo_match_epc(lat, lng, index, epc_by_uprn={})
    assert result.matched is None
    assert result.street_match is None


def test_geo_match_epc_does_not_dilute_confidence_with_unlinked_neighbours():
    """Real over-correction found and reverted this session: scoring an
    EPC-linked candidate against EVERY nearby UPRN (linked or not) cut a
    real match's confidence from 0.57 to 0.23 on real data, because most
    unlinked neighbours are ordinary owner-occupied houses that have simply
    never triggered an EPC requirement - negative evidence against being
    the true match for a RENTAL listing, not neutral competition for it.
    Adding unlinked UPRNs near the true match must not change p_identity
    at all."""
    lat, lng = 53.80, -1.55
    e, n = wgs84_to_osgb36(lat, lng)
    epc_by_uprn = {"100": _epc("EPC1", "100", habitable_rooms=6)}
    without_neighbours = geo_match_epc(
        lat, lng, _index_from([("100", float(e), float(n), lat, lng)]), epc_by_uprn,
    )
    with_unlinked_neighbours = geo_match_epc(
        lat, lng,
        _index_from([
            ("100", float(e), float(n), lat, lng),
            ("no-epc-1", float(e) + 3.0, float(n), lat, lng),
            ("no-epc-2", float(e) + 6.0, float(n), lat, lng),
            ("no-epc-3", float(e) - 4.0, float(n), lat, lng),
        ]),
        epc_by_uprn,
    )
    assert with_unlinked_neighbours.p_identity == without_neighbours.p_identity


def test_geo_match_epc_surfaces_a_closer_unlinked_uprn_as_a_blind_spot():
    """A closer UPRN with no cached EPC record must be surfaced, not
    silently dropped (real limitation found this session: it could be a
    recently-lodged certificate not yet in this run's local cache) - but
    only as information, per the previous test, never as a confidence
    penalty."""
    lat, lng = 53.80, -1.55
    e, n = wgs84_to_osgb36(lat, lng)
    index = _index_from([
        ("100", float(e) + 10.0, float(n), lat, lng),
        ("closer-no-epc", float(e) + 2.0, float(n), lat, lng),
    ])
    epc_by_uprn = {"100": _epc("EPC1", "100", habitable_rooms=6)}
    result = geo_match_epc(lat, lng, index, epc_by_uprn)
    assert result.matched is not None
    assert result.blind_spot_distance_m == pytest.approx(2.0)
    assert "closer" in result.reasoning.lower()


def test_geo_match_epc_no_blind_spot_when_no_unlinked_uprn_is_closer():
    lat, lng = 53.80, -1.55
    e, n = wgs84_to_osgb36(lat, lng)
    index = _index_from([
        ("100", float(e), float(n), lat, lng),
        ("farther-no-epc", float(e) + 20.0, float(n), lat, lng),
    ])
    epc_by_uprn = {"100": _epc("EPC1", "100", habitable_rooms=6)}
    result = geo_match_epc(lat, lng, index, epc_by_uprn)
    assert result.matched is not None
    assert result.blind_spot_distance_m is None


# --------------------------------------------------------------------------
# geo_match_epc: listing_epc_band re-weighting (openrent_hmo_scraper's
# Features table - real gap closed this session, previously always None)
# --------------------------------------------------------------------------

def test_geo_match_epc_prefers_a_farther_candidate_whose_band_agrees():
    """The core scenario this feature exists for: a confident match
    landing on the NEAREST building, which is the wrong one, because the
    map pin itself is off (the real Ferndale Avenue failure mode found
    earlier this session) - a self-reported band that agrees with a
    farther candidate instead should be able to correct it."""
    lat, lng = 53.80, -1.55
    e, n = wgs84_to_osgb36(lat, lng)
    index = _index_from([
        ("near-wrong", float(e) + 3.0, float(n), lat, lng),
        ("far-right", float(e) + 12.0, float(n), lat, lng),
    ])
    epc_by_uprn = {
        "near-wrong": _epc("EPC1", "near-wrong", band="F"),
        "far-right": _epc("EPC2", "far-right", band="D"),
    }
    without_band = geo_match_epc(lat, lng, index, epc_by_uprn)
    assert without_band.matched is not None
    assert without_band.matched.lmk_key == "EPC1"  # nearest wins with no band evidence

    with_band = geo_match_epc(lat, lng, index, epc_by_uprn, listing_epc_band="D")
    assert with_band.matched is not None
    assert with_band.matched.lmk_key == "EPC2"  # band agreement flips the winner
    assert "not the nearest" in with_band.reasoning.lower()


def test_geo_match_epc_no_band_given_behaves_exactly_as_before():
    lat, lng = 53.80, -1.55
    e, n = wgs84_to_osgb36(lat, lng)
    index = _index_from([("100", float(e), float(n), lat, lng)])
    epc_by_uprn = {"100": _epc("EPC1", "100", band="F", habitable_rooms=6)}
    a = geo_match_epc(lat, lng, index, epc_by_uprn)
    b = geo_match_epc(lat, lng, index, epc_by_uprn, listing_epc_band=None)
    assert a.p_identity == b.p_identity == pytest.approx(a.p_identity)


def test_geo_match_epc_ignores_a_non_band_listing_epc_band():
    """Scraped 'Not Required'/'N/A'/blank-cell text must never become a
    nonsense 'band' that penalises every real candidate identically for
    no real reason - see _band_agreement_ratios' own docstring."""
    lat, lng = 53.80, -1.55
    e, n = wgs84_to_osgb36(lat, lng)
    index = _index_from([("100", float(e), float(n), lat, lng)])
    epc_by_uprn = {"100": _epc("EPC1", "100", band="F", habitable_rooms=6)}
    baseline = geo_match_epc(lat, lng, index, epc_by_uprn)
    garbage = geo_match_epc(lat, lng, index, epc_by_uprn, listing_epc_band="Not Required")
    assert garbage.p_identity == pytest.approx(baseline.p_identity)


def test_geo_match_epc_band_breaks_a_genuine_tie_between_equidistant_candidates():
    """Real property of the model worth pinning explicitly: with no band
    evidence, a lone candidate within the precise tier's own distance cap
    is essentially always confident regardless of band (the null
    hypothesis, fixed at GEO_NULL_DISTANCE_M, is comparatively negligible
    for any single in-range candidate) - band evidence changes the
    OUTCOME by shifting relative ranking AMONG real candidates, not by
    manufacturing doubt about a candidate with no competition. Two
    genuinely equidistant candidates (the existing imprecise-tier test's
    own fixture) is the clean case where that ranking effect is visible:
    neither wins on distance alone (falls to the aggregate tier - pinned
    below), but a self-reported band agreeing with one of them resolves
    the tie into a confident precise match."""
    lat, lng = 53.80, -1.55
    e, n = wgs84_to_osgb36(lat, lng)
    index = _index_from([
        ("100", float(e) + 5.0, float(n), lat, lng),
        ("200", float(e) - 5.0, float(n), lat, lng),
    ])
    epc_by_uprn = {
        "100": _epc("EPC1", "100", band="D", habitable_rooms=4),
        "200": _epc("EPC2", "200", band="F", habitable_rooms=8),
    }
    baseline = geo_match_epc(lat, lng, index, epc_by_uprn)
    assert baseline.matched is None  # genuine tie - imprecise tier, same as with no band at all

    with_band = geo_match_epc(lat, lng, index, epc_by_uprn, listing_epc_band="D")
    assert with_band.matched is not None
    assert with_band.matched.lmk_key == "EPC1"
    assert with_band.p_identity > 0.9
