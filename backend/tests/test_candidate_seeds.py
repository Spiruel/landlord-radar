"""Street View candidates are seeded from the evidence, with a few houses either side."""

import math

import duckdb

from landlord_radar.streetview import RaycastUprnCandidate, candidate_seeds, seeded_candidate_houses

LAT0, LNG0 = 51.5, -0.1
M_LAT = 1 / 111_320  # degrees per metre north


def _store(extra_street: bool = False) -> duckdb.DuckDBPyConnection:
    """Oak Rd SE1: odd doors 1-41 on the north side, even 2-42 on the south; 6 m per house."""
    c = duckdb.connect()
    c.execute("CREATE TABLE epc_records (uprn VARCHAR, street_key VARCHAR, primary_number INTEGER, number_suffix VARCHAR, "
              "postcode_outward VARCHAR, address_raw VARCHAR, current_band VARCHAR, lodgement_date DATE)")
    c.execute("CREATE TABLE uprn_points (uprn VARCHAR, lat DOUBLE, lng DOUBLE)")
    c.execute("CREATE TABLE licences (street_key VARCHAR, postcode_outward VARCHAR, primary_number INTEGER)")
    m_lng = 1 / (111_320 * math.cos(math.radians(LAT0)))
    for door in range(1, 43):
        x = ((door - 1) // 2) * 6.0
        y = 10.0 if door % 2 else -10.0
        band = {9: "G", 31: "C"}.get(door, "D")
        c.execute("INSERT INTO epc_records VALUES (?, 'oak rd', ?, NULL, 'SE1', ?, ?, DATE '2020-01-01')",
                  [f"u{door}", door, f"{door} Oak Rd, London SE1", band])
        c.execute("INSERT INTO uprn_points VALUES (?, ?, ?)", [f"u{door}", LAT0 + y * M_LAT, LNG0 + x * m_lng])
    c.execute("INSERT INTO licences VALUES ('oak rd', 'SE1', 35)")
    return c


def _ray(door: int, dist: float) -> RaycastUprnCandidate:
    return RaycastUprnCandidate(uprn=f"u{door}", lat=0, lng=0, easting=0, northing=0, dist_from_pin_m=dist,
                                forward_dist_m=10, lateral_offset_m=1, angle_diff_deg=2, has_epc=True,
                                epc_address=f"{door} Oak Rd", epc_primary_number=door)


def test_seeds_come_from_each_kind_of_evidence():
    c = _store()
    seeds = candidate_seeds(
        c, pin_lat=LAT0 + 10 * M_LAT, pin_lng=LNG0, listing_street="oak rd", listing_outward="SE1",
        advert_band="C", flag_kinds={"mees_breach"}, top_ray=_ray(3, 6.0), ray_candidates=[_ray(3, 6.0), _ray(1, 1.0)],
        reverse_door=5,
    )
    got = {(s.source, s.door) for s in seeds}
    assert ("pin_ray", 3) in got and ("pin_nearest", 1) in got and ("reverse_geocode", 5) in got
    assert ("advert_band", 31) in got  # the only band C certificate on the street
    assert ("epc_flag", 9) in got  # the G certificate within 60 m of the pin
    assert ("register", 35) in got
    assert seeds[0].source == "pin_ray"
    assert len({(s.street_key, s.door) for s in seeds}) == len(seeds)  # no duplicates


def test_window_takes_same_side_neighbours_and_skips_the_far_middle():
    c = _store()
    seeds = candidate_seeds(c, pin_lat=LAT0 + 10 * M_LAT, pin_lng=LNG0, listing_street="oak rd", listing_outward="SE1",
                            top_ray=_ray(3, 6.0), ray_candidates=[_ray(3, 6.0)])
    seeds = [s for s in seeds if s.source != "register"]
    houses = seeded_candidate_houses(c, seeds, pin_lat=LAT0 + 10 * M_LAT, pin_lng=LNG0)
    doors = {h["door"] for h in houses}
    assert doors == {1, 3, 5, 7, 9}  # door 3 and three odd doors either side (none below 1)
    assert houses[0]["door"] == 3 and houses[0]["seeds"] == ["pin_ray"]


def test_a_register_seed_away_from_the_pin_brings_its_own_window():
    c = _store()
    seeds = candidate_seeds(c, pin_lat=LAT0 + 10 * M_LAT, pin_lng=LNG0, listing_street="oak rd", listing_outward="SE1",
                            top_ray=_ray(3, 6.0), ray_candidates=[_ray(3, 6.0)])
    doors = {h["door"] for h in seeded_candidate_houses(c, seeds, pin_lat=LAT0 + 10 * M_LAT, pin_lng=LNG0)}
    assert {29, 31, 33, 35, 37, 39, 41} <= doors and 19 not in doors and not any(d % 2 == 0 for d in doors)


def test_seeds_too_far_from_the_pin_are_ignored():
    c = _store()
    seeds = candidate_seeds(c, pin_lat=LAT0 + 10 * M_LAT, pin_lng=LNG0, listing_street="oak rd", listing_outward="SE1",
                            max_dist_m=50.0)
    assert all(s.source != "register" for s in seeds)  # door 35 is ~100 m along the street


def test_consecutively_numbered_street_uses_the_next_doors():
    c = duckdb.connect()
    c.execute("CREATE TABLE epc_records (uprn VARCHAR, street_key VARCHAR, primary_number INTEGER, number_suffix VARCHAR, "
              "postcode_outward VARCHAR, address_raw VARCHAR, current_band VARCHAR, lodgement_date DATE)")
    c.execute("CREATE TABLE uprn_points (uprn VARCHAR, lat DOUBLE, lng DOUBLE)")
    m_lng = 1 / (111_320 * math.cos(math.radians(LAT0)))
    for door in range(1, 21):  # 1, 2, 3... side by side, 6 m apart
        c.execute("INSERT INTO epc_records VALUES (?, 'elm cl', ?, NULL, 'SE1', ?, 'D', DATE '2020-01-01')",
                  [f"e{door}", door, f"{door} Elm Cl"])
        c.execute("INSERT INTO uprn_points VALUES (?, ?, ?)", [f"e{door}", LAT0, LNG0 + door * 6.0 * m_lng])
    from landlord_radar.streetview import CandidateSeed
    houses = seeded_candidate_houses(c, [CandidateSeed("pin_ray", "elm cl", "SE1", 10)], pin_lat=LAT0, pin_lng=LNG0)
    assert {h["door"] for h in houses} == {7, 8, 9, 10, 11, 12, 13}
