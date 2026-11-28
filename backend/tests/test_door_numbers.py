"""House numbers read from advert photos pick a door only when the advert is unambiguous."""

from landlord_radar.door_numbers import NUMBER_RE, pick_door


def _door(street, dist, addr="x"):
    return {"street_key": street, "dist_m": dist, "address": addr, "uprn": addr, "outward": "L1", "suffix": ""}


def _r(n):
    return {"number": n, "suffix": "", "conf": 1.0, "photos": ["openrent_photo_1.jpg"], "tiles": 1}


def test_bare_numbers_only():
    assert NUMBER_RE.match("97") and NUMBER_RE.match("12a") and NUMBER_RE.match(" 609 ")
    assert not NUMBER_RE.match("£950") and not NUMBER_RE.match("07700 900123") and not NUMBER_RE.match("Flat 2")


def test_number_on_the_listing_street_near_the_pin_is_picked():
    got = pick_door([_r(97)], {97: [_door("ampthill rd", 12.0, "97 Ampthill Road"), _door("other rd", 30.0)]},
                    "ampthill rd")
    assert got is not None and got[1]["address"] == "97 Ampthill Road"


def test_far_or_off_street_numbers_are_not_picked():
    assert pick_door([_r(15)], {15: [_door("wellington rd", 62.0)]}, "wellington rd") is None  # > 40 m
    assert pick_door([_r(2)], {2: [_door("selwyn ave", 30.0), _door("holland pk ave", 35.0)]}, "ilford") is None


def test_locality_only_listing_takes_a_unique_door():
    got = pick_door([_r(609)], {609: [_door("filton ave", 21.8, "609 Filton Avenue")]}, "horfield")
    assert got is not None and got[1]["address"] == "609 Filton Avenue"


def test_two_numbers_on_the_street_is_ambiguous():
    doors = {18: [_door("gwendoline st", 13.8)], 8: [_door("gwendoline st", 25.5)]}
    assert pick_door([_r(18), _r(8)], doors, "gwendoline st") is None
