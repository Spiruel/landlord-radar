"""Map-pin double-checks on an advert's street (address_checks)."""

import datetime as dt

from landlord_radar.address_checks import PIN_STREET_MAX_M, check_listings, pin_agrees
from landlord_radar.linkage import LicenceIndex, absence_posterior
from landlord_radar.normalise import normalise_address
from landlord_radar.schema import Listing
from landlord_radar.store import connect


def _store():
    conn = connect(":memory:")
    homes = [  # (uprn, street, lat, lng): Weardale Road runs east from (53.4, -2.9); Oak Road is 1 km north
        ("1", "Weardale Road", 53.40000, -2.90000), ("2", "Weardale Road", 53.40000, -2.89950),
        ("3", "Oak Road", 53.40900, -2.90000),
    ]
    for u, street, la, ln in homes:
        a = normalise_address(f"{u} {street}, L15 1AA")
        conn.execute("INSERT INTO epc_records (lmk_key, uprn, street_key, primary_number, postcode_outward, "
                     "postcode_inward, address_raw) VALUES (?, ?, ?, ?, 'L15', '1AA', ?)",
                     [f"k{u}", u, a.street_key, int(u), f"{u} {street}"])
        conn.execute("INSERT INTO uprn_points (uprn, easting, northing, lat, lng) VALUES (?, 0, 0, ?, ?)", [u, la, ln])
    return conn


def _advert(text, lat, lng):
    return Listing(listing_id="L", source="openrent", address=normalise_address(text), seen=dt.date(2026, 11, 1),
                   bedrooms=6, lat=lat, lng=lng)


def test_misspelt_street_is_repaired_to_the_real_one_by_the_pin():
    conn = _store()
    (l,), stats = check_listings(conn, [_advert("Wearedale Road, L15", 53.40002, -2.89970)])
    assert l.address.street_key == normalise_address("Weardale Road, L15").street_key
    assert l.street_repaired_from == normalise_address("Wearedale Road, L15").street_key
    assert l.street_pin_m is not None and l.street_pin_m < 30 and stats["repaired"] == 1


def test_repair_ignores_the_pin_and_needs_one_clear_spelling_in_the_district():
    conn = _store()
    # Oak Road is 1 km from the pin: the pin doesn't decide, so the spelling still repairs.
    (l,), _ = check_listings(conn, [_advert("Oaak Road, L15", 53.40000, -2.90000)])
    assert l.address.street_key == normalise_address("Oak Road, L15").street_key
    assert l.street_pin_m > PIN_STREET_MAX_M  # but the pin's distance still holds a street claim back
    # Two streets equally close in spelling: no repair.
    a = normalise_address("1 Oat Road, L15 1AA")
    conn.execute("INSERT INTO epc_records (lmk_key, uprn, street_key, primary_number, postcode_outward, postcode_inward, "
                 "address_raw) VALUES ('k9', '9', ?, 1, 'L15', '1AA', '1 Oat Road')", [a.street_key])
    conn.execute("INSERT INTO uprn_points (uprn, easting, northing, lat, lng) VALUES ('9', 0, 0, 53.4, -2.9)")
    (m,), _ = check_listings(conn, [_advert("Oag Road, L15", 53.40000, -2.90000)])
    assert m.street_repaired_from is None


def test_pin_far_from_the_named_street_blocks_a_street_wide_claim():
    conn = _store()
    (l,), stats = check_listings(conn, [_advert("Oak Road, L15", 53.40000, -2.90000)])
    assert l.street_pin_m > PIN_STREET_MAX_M and pin_agrees(l.street_pin_m) is False
    assert stats["pin_far_from_street"] == 1
    ev = absence_posterior(l.address, LicenceIndex(), street_known=False)
    assert ev.is_street_level_only  # no "no licence on this street" claim
    assert pin_agrees(None) is None and pin_agrees(10.0) is True


def test_triage_makes_no_street_claim_when_the_pin_disagrees():
    from landlord_radar.linkage import AddressIndex
    from landlord_radar.schema import FlagKind, Severity
    from landlord_radar.triage import triage_listing

    epc_index = AddressIndex()
    epc_index.add("k1", normalise_address("1 Oak Road, L15 1AA"))
    lic_idx = LicenceIndex()
    lic_idx.add("X", normalise_address("4 Elm Road, L15 1AB"))
    base = _advert("Oak Road, L15", 53.4, -2.9).model_copy(update={"description": "Student house share, rent per room"})

    def strong(listing):
        res = triage_listing(listing, lic_idx, {}, [], epc_index=epc_index, council="Liverpool")
        return any(f.kind is FlagKind.NO_LICENCE_MANDATORY and f.severity is Severity.STRONG for f in res.flags)

    assert strong(base.model_copy(update={"street_pin_m": 4.0}))
    assert not strong(base.model_copy(update={"street_pin_m": 900.0}))
