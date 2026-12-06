"""Which house on the street is the advert (street_identity): the scenarios in its docstring."""

from __future__ import annotations

import json

import pytest

from landlord_radar.street_identity import (
    fitted_r,
    holder_matches_advertiser,
    max_matching,
    plausible,
    street_identity,
    street_let_groups,
    windows_overlap,
)


def test_no_compliant_home_depends_on_the_street_not_its_length():
    # The street's own confidence, never raised to a hand-set floor.
    assert street_identity(0.6, 2, 0)[0] == street_identity(0.6, 80, 0)[0] == 0.6
    assert street_identity(0.99, 2, 0)[0] == 0.99
    assert street_identity(0.6, 2, 0, is_provisional=True)[0] == 0.6


def test_street_length_matters_up_to_the_national_unlicensed_share():
    from landlord_radar.constants import NATIONAL_UNLICENSED_SHARE as S

    short, _ = street_identity(0.96, 3, 1, r=8)
    long_, _ = street_identity(0.96, 60, 1, r=8)
    assert short == pytest.approx(0.96 * 2 / 10, abs=1e-3)  # 2 unlicensed homes against one licensed
    # 59 / (59 + 8) would be 0.85 of the street; with a licensed home that could be the
    # advert, no more than licensable HMOs are unlicensed nationally.
    assert long_ == pytest.approx(0.96 * S, abs=1e-3)


def test_a_licensed_houses_own_advert_on_a_long_street_is_never_more_than_the_prior():
    from landlord_radar.constants import NATIONAL_UNLICENSED_SHARE as S

    for n in (2, 10, 150, 1000):
        assert street_identity(0.99, n, 1, r=1)[0] <= 0.99 * S + 1e-4


def test_a_larger_r_favours_the_landlord():
    assert street_identity(0.96, 3, 1, r=20)[0] < street_identity(0.96, 3, 1, r=4)[0]


def test_door_scope_weighs_homes_evenly():
    assert street_identity(0.9, 10, 2, scope="door", r=50)[0] == pytest.approx(0.9 * 8 / 10, abs=1e-3)


def test_holder_match_lowers_identity():
    base, _ = street_identity(0.96, 3, 1, r=8)
    matched, _ = street_identity(0.96, 3, 1, r=8, holder_matches=1)
    assert matched < base / 2


def test_competing_lets_cap_the_chance_of_being_the_legal_one():
    alone, _ = street_identity(0.96, 3, 1, r=8)  # alone it is probably the licensed home
    two, _ = street_identity(0.96, 3, 1, r=8, competing_lets=2)
    from landlord_radar.constants import NATIONAL_UNLICENSED_SHARE as S

    # Two lets for one legal home: one is unlicensed (0.5 each), capped at the prior.
    assert alone < 0.2 and two == pytest.approx(0.96 * min(0.5, S), abs=1e-3)


def test_plausible_keeps_unknown_sizes_and_allows_a_shortfall():
    assert plausible(None, 6) and plausible(3, 6) and not plausible(2, 6) and plausible(2, None)


@pytest.mark.parametrize("holder,advertiser,expected", [
    ("Mr Giovanni Piccolo", "Giovanni P.", True),
    ("Giovanni Piccolo", "Giovanni P", True),
    ("Piccolo Giovanni", "Giovanni P.", False),
    ("Abc Lettings Ltd", "Giovanni P.", False),
    ("Jo Smith", "Jo S.", False),  # a first name this short is too common to match on
    ("Sarah Jones", "Sarah Jones", True),
    (None, "Sarah J.", False),
])
def test_holder_matches_advertiser(holder, advertiser, expected):
    assert holder_matches_advertiser(holder, advertiser) is expected


def test_max_matching_and_windows():
    assert max_matching({"a": {"d50"}, "b": {"d50"}}) == 1
    assert max_matching({"a": {"d1", "d2"}, "b": {"d1"}}) == 2
    assert windows_overlap(("2026-11-01", "2026-11-20"), ("2026-11-15", "2026-12-01"))
    assert not windows_overlap(("2026-09-01", "2026-09-20"), ("2026-11-15", "2026-12-01"))
    assert not windows_overlap((None, "2026-11-20"), ("2026-11-15", "2026-12-01"))


def _let(i, landlord, compliant, window=("2026-11-01", "2026-12-01"), holder_homes=()):
    return {"id": i, "landlord": landlord, "window": window, "compliant": set(compliant),
            "holder_homes": set(holder_homes), "bedrooms": 5}


def test_two_landlords_one_licence_means_one_must_be_unlicensed():
    g = street_let_groups([_let("a", "Ann B.", {"50"}), _let("b", "Carl D.", {"50"})])
    assert g["a"] == {"n_lets": 2, "n_legal_places": 1, "at_least_unlicensed": 1, "competing": 2, "places": 1,
                      "compliant": ["50"]}


def test_same_landlord_or_different_times_are_not_separate_lets():
    assert street_let_groups([_let("a", "Ann B.", {"50"}), _let("b", "Ann B.", {"50"})]) == {}
    assert street_let_groups([_let("a", "Ann B.", {"50"}, ("2026-06-01", "2026-06-10")),
                              _let("b", "Carl D.", {"50"})]) == {}
    assert street_let_groups([_let("a", None, {"50"}), _let("b", "Carl D.", {"50"})]) == {}


def test_a_holder_claims_their_licensed_home_from_the_other_lets():
    g = street_let_groups([_let("a", "Ann B.", {"50"}, holder_homes={"50"}), _let("b", "Carl D.", {"50"})])
    assert g["b"]["compliant"] == [] and g["a"]["compliant"] == ["50"]
    assert g["b"]["at_least_unlicensed"] == 1


def test_fitted_r_reads_the_fit_and_falls_back(tmp_path):
    f = tmp_path / "fit.json"
    f.write_text(json.dumps({"r_used": 12.5}))
    assert fitted_r(f) == 12.5
    assert fitted_r(tmp_path / "missing.json") == 8.0


def test_one_house_clearing_any_finding_is_an_alternative():
    """A finding needs only one house to clear it, so a home counts as an alternative
    when it would clear at least one of the advert's findings, not all of them (the old
    triage rule, removed, wanted all)."""
    from landlord_radar.street_identity import street_alternatives
    from landlord_radar.triage import StreetBuildingProfile

    unlicensed_c = StreetBuildingProfile(door_id="12", current_band="C")
    licensed_g = StreetBuildingProfile(door_id="14", current_band="G", has_mandatory=True,
                                       has_any_licence=True, n_licences=1)
    both = ["no_licence_mandatory", "mees_breach"]
    _, doors = street_alternatives([unlicensed_c, licensed_g], both, 5)
    assert doors == ["12", "14"]
    _, doors = street_alternatives([StreetBuildingProfile(door_id="20", current_band="G")], both, 5)
    assert doors == []


def test_unknown_band_or_rooms_count_for_the_landlord():
    from landlord_radar.street_identity import building_clears
    from landlord_radar.triage import StreetBuildingProfile

    b = StreetBuildingProfile(door_id="3")
    assert building_clears(b, "mees_breach", 5) and building_clears(b, "room_count_inflation", 5)
    assert not building_clears(b, "no_licence_mandatory", 5)


def test_a_door_with_several_licences_holds_that_many_lets():
    assert max_matching({"a": {"d50"}, "b": {"d50"}}, {"d50": 2}) == 2
    g = street_let_groups([dict(_let("a", "Ann B.", {"50"}), capacity={"50": 2}),
                           _let("b", "Carl D.", {"50"})])
    assert g["a"]["n_legal_places"] == 2 and g["a"]["at_least_unlicensed"] == 0
    assert g["a"]["places"] == 2


def test_two_names_are_one_home_only_if_names_or_photos_overlap():
    a = dict(_let("a", "Ann B.", {"50"}), photo_hashes=[0x0F0F0F0F0F0F0F0F])
    b = dict(_let("b", "Carl D.", {"50"}), photo_hashes=[0x123456789ABCDEF0])
    # Different names, different photos: two homes, so one must be unlicensed.
    assert street_let_groups([a, b])["a"]["at_least_unlicensed"] == 1
    # The same photo (a few bits off after resizing) under two names: possibly one home.
    assert street_let_groups([a, dict(b, photo_hashes=[0x0F0F0F0F0F0F0F0E])]) == {}
    # Overlapping names: an agent or second account for the same landlord.
    assert street_let_groups([a, dict(b, landlord="Ann Bell")]) == {}
    assert street_let_groups([dict(a, landlord="Smith Lettings Ltd"), dict(b, landlord="John Smith")]) == {}
    # Sizes that disagree are two homes whatever the overlap.
    assert street_let_groups([a, dict(b, landlord="Ann Bell", bedrooms=7)])["a"]["at_least_unlicensed"] == 1


def test_names_overlap():
    from landlord_radar.street_identity import names_overlap, photos_overlap
    assert names_overlap("Ann B.", "Ann Bell") and names_overlap("Bell Homes", "Ann Bell")
    assert not names_overlap("Ann B.", "Ann T.")
    assert not names_overlap("Carl D.", "Ann B.")
    assert not names_overlap("City Lettings", "Town Lettings")  # trade words don't count
    assert photos_overlap([1, 2], [3]) and not photos_overlap([0], [0xFF]) and not photos_overlap(None, [1])


def test_legal_places_widen_the_competing_cap():
    from landlord_radar.street_identity import street_identity
    capped, _ = street_identity(0.95, 10, 1, r=50.0, competing_lets=2)
    wider, _ = street_identity(0.95, 10, 1, r=50.0, competing_lets=2, legal_places=2)
    assert wider < capped  # two licences at the door: the cap no longer bites


def test_dhash_survives_resizing_and_tells_photos_apart():
    from PIL import Image, ImageDraw

    from landlord_radar.advert_photos import dhash
    from landlord_radar.street_identity import photos_overlap

    a = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(a).rectangle((50, 40, 250, 260), fill="black")
    b = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(b).ellipse((200, 20, 390, 120), fill="black")
    assert photos_overlap([dhash(a)], [dhash(a.resize((200, 150)))])
    assert not photos_overlap([dhash(a)], [dhash(b)])


def test_one_home_advertised_twice_is_published_once():
    from landlord_radar.street_identity import advert_text_hash, duplicate_homes

    text = "Large double room in a friendly shared house, bills included, close to the station and shops."
    h = advert_text_hash(text)
    assert h == advert_text_hash(text.upper().replace(",", "")) and advert_text_hash("Room.") is None

    def prop(i, landlord, beds=5, th=None, photos=None, p=0.6, street=("katherine rd", "E6")):
        return {"id": i, "street": street, "landlord": landlord, "bedrooms": beds,
                "text_hash": th, "photo_hashes": photos, "p": p}

    # Two accounts, word-for-word the same advert: one home, kept at the higher confidence.
    assert duplicate_homes([prop("a", "Ann B.", th=h, p=0.6), prop("b", "Carl D.", th=h, p=0.7)]) == {"b": ["a"]}
    # Same photo, different words.
    assert duplicate_homes([prop("a", "Ann B.", photos=[5]), prop("b", "Carl D.", photos=[4])]) != {}
    # Overlapping names of two accounts.
    assert duplicate_homes([prop("a", "Ann B."), prop("b", "Ann Bell")]) != {}
    # One landlord, two homes of one size on a street, nothing copied: two homes.
    assert duplicate_homes([prop("a", "Ann B."), prop("b", "Ann B.")]) == {}
    # Copies but different sizes, or different streets: not merged.
    assert duplicate_homes([prop("a", "Ann B.", th=h), prop("b", "Carl D.", beds=7, th=h)]) == {}
    assert duplicate_homes([prop("a", "Ann B.", th=h), prop("b", "Carl D.", th=h, street=("grange rd", "E13"))]) == {}
