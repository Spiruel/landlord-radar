"""A licence on the street only explains an advert that fits within it.

An unnumbered advert on a street with licensed houses could be one of them. It is
explained by a licence only if the advert's rooms fit that licence: a house licensed
for fewer people than the advert offers would be over its licence (s.72(2)) instead
of unlicensed (s.72(1)). An advert with fewer rooms than a licence allows fits.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_calibration import _base_prop  # noqa: E402
from test_pipeline import _listing  # noqa: E402

from landlord_radar.calibration import matched_licence_over_occupancy, recalibrate_property  # noqa: E402
from landlord_radar.schema import Flag, FlagKind, Severity  # noqa: E402
from landlord_radar.street_identity import street_alternatives  # noqa: E402
from landlord_radar.triage import (  # noqa: E402
    StreetBuildingProfile,
    licence_occupancy_test,
)


def test_occupancy_rule_gives_the_advert_the_benefit_of_the_doubt():
    # Fewer rooms than the licence allows: fits (a licensed HMO can be let below its limit).
    assert licence_occupancy_test(4, explicit_cap=False, max_persons=7, licensed_rooms=None)[0] is True
    # Bedrooms against persons need a margin of more than one.
    assert licence_occupancy_test(6, explicit_cap=False, max_persons=5, licensed_rooms=None)[0] is True
    assert licence_occupancy_test(7, explicit_cap=False, max_persons=5, licensed_rooms=None)[0] is False
    # Rooms against rooms compare directly.
    assert licence_occupancy_test(6, explicit_cap=False, max_persons=None, licensed_rooms=5)[0] is False
    # No size on the register, or none in the advert: nothing to say.
    assert licence_occupancy_test(9, explicit_cap=False, max_persons=None, licensed_rooms=None) is None
    assert licence_occupancy_test(None, explicit_cap=False, max_persons=3, licensed_rooms=None) is None


def test_building_profile_abstains_on_flats_and_missing_sizes():
    small = StreetBuildingProfile(door_id="4", has_any_licence=True, n_licences=1, lic_max_persons=4)
    assert small.advert_fits_licence(7) is False and small.advert_fits_licence(5) is True
    flats = StreetBuildingProfile(door_id="6", has_any_licence=True, n_licences=3, lic_max_persons=2)
    assert flats.advert_fits_licence(7) is None
    unsized = StreetBuildingProfile(door_id="8", has_any_licence=True, n_licences=1)
    assert unsized.advert_fits_licence(7) is None
    assert StreetBuildingProfile(door_id="10").advert_fits_licence(7) is None


def _no_licence_flag():
    return Flag(listing_id="L", kind=FlagKind.NO_LICENCE_MANDATORY, p_identity=0.5, p_breach=0.9,
                severity=Severity.REVIEW, evidence=["x"], statute="s.72(1)")


def test_smaller_licence_on_the_street_doesnt_explain_a_bigger_advert():
    listing = _listing(bedrooms=8)
    street = [StreetBuildingProfile(door_id="4", has_any_licence=True, has_mandatory=True, n_licences=1,
                                    lic_max_persons=5),
              StreetBuildingProfile(door_id="6")]
    assert street_alternatives(street, [_no_licence_flag().kind.value], listing.bedrooms)[1] == []


def test_larger_or_unsized_licence_on_the_street_explains_the_advert():
    listing = _listing(bedrooms=5)
    for b in (StreetBuildingProfile(door_id="4", has_any_licence=True, n_licences=1, lic_max_persons=8),
              StreetBuildingProfile(door_id="4", has_any_licence=True, n_licences=1)):
        doors = street_alternatives([b, StreetBuildingProfile(door_id="6")], [_no_licence_flag().kind.value],
                                    listing.bedrooms)[1]
        assert doors == ["4"]


MEASURED_CAPS = {"routes": {"licence": {"lo": 0.67}, "house": {"lo": 0.0}, "confirmed": {"lo": 0.38}}}


def test_street_of_smaller_licences_uses_the_weaker_of_the_two_offences(monkeypatch):
    import landlord_radar.identity_fit as idf
    monkeypatch.setattr(idf, "load_fit", lambda path=None: MEASURED_CAPS)
    sol = {"doors": ["4", "10"], "n": 2, "largest": 5, "basis": "permitted persons", "p_breach": 0.55}
    plain = recalibrate_property(_base_prop(), "2026-11-17")
    either = recalibrate_property(_base_prop(street_over_licence=sol), "2026-11-17")
    f0 = next(f for f in plain["calibrated_flags"] if f["kind"] == "no_licence_mandatory")
    f1 = next(f for f in either["calibrated_flags"] if f["kind"] == "no_licence_mandatory")
    assert f1["p_breach"] == 0.55 < f0["p_breach"]
    assert "s.72(2)" in f1["statute"] and "over its licence" in f1["identity_note"]
    assert either["verdict_tier"] != "likely_illegal"


def _confirmed(size, beds):
    sv = {"status": "confirmed_match", "has_exterior_photo": True, "door_licensed": True,
          "inferred_door_number": 12, "sv_reverse_address": "12 Oakfield Road", "match_source": "door_number",
          "door_licence_size": size}
    return _base_prop(bedrooms=beds, sv_verification=sv)


def test_confirmed_licensed_house_is_checked_against_its_licence_size(monkeypatch):
    import landlord_radar.identity_fit as idf
    monkeypatch.setattr(idf, "load_fit", lambda path=None: MEASURED_CAPS)
    res = recalibrate_property(_confirmed({"units": 1, "max_persons": 4, "licensed_rooms": None}, 7), "2026-11-17")
    kinds = {f["kind"]: f for f in res["calibrated_flags"]}
    assert "no_licence_mandatory" not in kinds  # it is licensed
    over = kinds["over_occupancy"]
    assert over["status"] == "active" and over["p_breach"] == 0.55 and "licensed for 4" in over["identity_note"]
    assert res["verdict_tier"] != "likely_illegal"


def test_confirmed_licensed_house_with_room_to_spare_or_flats_raises_nothing():
    for size, beds in (({"units": 1, "max_persons": 8, "licensed_rooms": None}, 5),
                       ({"units": 3, "max_persons": 2, "licensed_rooms": None}, 7),
                       ({"units": 1, "max_persons": None, "licensed_rooms": None}, 7)):
        p = _confirmed(size, beds)
        assert matched_licence_over_occupancy(p) is None
        res = recalibrate_property(p, "2026-11-17")
        assert not any(f["kind"] == "over_occupancy" for f in res["calibrated_flags"])


def _street_index(sizes):
    """A register with one licence per (door, max_persons) on Oak Road, LS6."""
    from landlord_radar.linkage import LicenceIndex
    from landlord_radar.normalise import normalise_address
    from landlord_radar.schema import Licence

    idx, lics = LicenceIndex(), {}
    for door, mp in sizes:
        lid = f"L{door}"
        lics[lid] = Licence(licence_id=lid, council="Leeds", address=normalise_address(f"{door} Oak Road, Leeds LS6 1AA"),
                            max_persons=mp)
        idx.add(lid, lics[lid].address)
    return idx, lics


def test_first_pass_counts_only_licences_the_advert_could_hold():
    from landlord_radar.linkage import absence_posterior
    from landlord_radar.normalise import normalise_address

    addr = normalise_address("Oak Road, Leeds LS6")
    assert addr.is_street_only
    idx, lics = _street_index([(4, 4), (10, 3)])
    small = absence_posterior(addr, idx, licences=lics, occupants=8)
    assert small.over_licence_only and small.licences_fitting == 0 and small.p_unlicensed in (1.0, 0.95)
    assert small.over_licence_p_breach == 0.55 and small.largest_too_small == 4
    # An advert with fewer rooms than a licence allows fits it: back to the street base rate.
    fits = absence_posterior(addr, idx, licences=lics, occupants=3)
    assert not fits.over_licence_only and fits.is_street_level_only and fits.licences_fitting == 2
    # A licence of unknown size counts in the landlord's favour.
    idx2, lics2 = _street_index([(4, 4), (10, None)])
    assert absence_posterior(addr, idx2, licences=lics2, occupants=8).licences_fitting == 1
    # Without sizes, every licence counts, as before.
    assert absence_posterior(addr, idx, occupants=8).is_street_level_only


def test_triage_flags_unlicensed_or_over_licence_at_the_weaker_breach():
    from landlord_radar.normalise import normalise_address
    from landlord_radar.triage import triage_listing

    idx, lics = _street_index([(4, 4), (10, 3)])
    listing = _listing(bedrooms=8, address=normalise_address("Oak Road, Leeds LS6"),
                       description="Student house share, rent per room")
    res = triage_listing(listing, idx, lics, [], council="Leeds")
    f = next(f for f in res.flags if f.kind is FlagKind.NO_LICENCE_MANDATORY)
    assert f.severity is Severity.STRONG and f.p_breach <= 0.55 and "s.72(2)" in f.statute


def test_too_small_licences_make_no_claim_on_a_street_we_cannot_trust():
    from landlord_radar.linkage import absence_posterior
    from landlord_radar.normalise import normalise_address

    idx, lics = _street_index([(4, 4), (10, 3)])
    addr = normalise_address("Oak Road, Leeds LS6")
    assert absence_posterior(addr, idx, licences=lics, occupants=8).over_licence_only
    held = absence_posterior(addr, idx, licences=lics, occupants=8, street_known=False)
    assert not held.over_licence_only and held.is_street_level_only
