"""Renters' Rights Act 2025 advert rules, in force from 1 May 2026."""

import datetime as dt

from landlord_radar.normalise import normalise_address
from landlord_radar.schema import FlagKind, Listing
from landlord_radar.text_rules import check_discriminatory_terms, check_rent_in_advance, check_rental_bidding

AFTER, BEFORE = dt.date(2026, 6, 1), dt.date(2026, 3, 1)


def _ad(text: str, seen: dt.date = AFTER) -> Listing:
    return Listing(listing_id="X", source="t", address=normalise_address("1 Example Road, Leeds, LS6 1AA"),
                   seen=seen, description=text)


def test_rental_bidding_only_from_may_2026():
    assert check_rental_bidding(_ad("Offers over £1,200 pcm considered."))[0].kind is FlagKind.RENTAL_BIDDING
    assert check_rental_bidding(_ad("Best offer secures the room."))
    assert check_rental_bidding(_ad("Offers over £1,200 pcm considered.", BEFORE)) == []
    # "Offers" in other senses aren't bidding.
    assert check_rental_bidding(_ad("The house offers over 100 sq m of space and great transport.")) == []


def test_rent_in_advance_needs_two_months_or_more():
    f = check_rent_in_advance(_ad("Six months rent in advance required."))
    assert f and f[0].kind is FlagKind.RENT_IN_ADVANCE and "s.4B" in f[0].statute
    assert check_rent_in_advance(_ad("12 months' rent upfront for students without a guarantor."))
    assert check_rent_in_advance(_ad("Full year's rent in advance."))
    assert check_rent_in_advance(_ad("1 month rent in advance and five weeks deposit.")) == []
    assert check_rent_in_advance(_ad("Six months rent in advance required.", BEFORE)) == []


def test_benefit_and_children_bans_cite_the_act_from_may_2026():
    (f,) = check_discriminatory_terms(_ad("No DSS. No children."))
    assert "s.33" in f.statute and "s.34" in f.statute
    (g,) = check_discriminatory_terms(_ad("No DSS.", BEFORE))
    assert g.statute == "Equality Act 2010 s.19"
    # Children aren't a finding before the Act.
    assert check_discriminatory_terms(_ad("No children.", BEFORE)) == []
