from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from landlord_radar.ingest import infer_columns, load_register
from landlord_radar.licensing import Designation, infer_households, required_licences
from landlord_radar.linkage import (
    Agreement,
    LicenceIndex,
    MatchScore,
    absence_posterior,
    compare,
    score_pair,
    staleness_discount,
)
from landlord_radar.normalise import expand_unit_ranges, normalise_address, parse_postcode
from landlord_radar.schema import EpcRecord, Flag, FlagKind, Licence, Listing, SchemeType, Severity, Tenure
from landlord_radar.text_rules import (
    check_deposit_cap,
    check_holding_deposit,
    check_prohibited_fees,
    run_text_rules,
)
from landlord_radar.triage import (
    TriageResult,
    _annotate_mees_corroboration,
    _dedup_same_property,
    build_home_sharing_evidence,
    check_advertised_room_count_inconsistency,
    check_cheap_room_outlier,
    check_lapsed_licence,
    check_mees_epc,
    check_mees_street_level,
    check_no_epc,
    check_room_count_inflation,
    check_room_count_inflation_street_level,
    property_candidate_key,
    second_pass_stale_flags,
    street_level_discrepancy_flags,
    triage_listing,
)

SEEN = dt.date(2026, 9, 1)


# --------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw,street,number,sub",
    [
        ("23 Example Road, Leeds, LS6 1AA", "example rd", "23", None),
        ("Flat 3, 23 Example Rd, Leeds LS6 1AA", "example rd", "23", "flat 3"),
        ("23A Example Street, Leeds", "example st", "23a", None),
        ("Ground Floor Flat, 14 Beech Grove, M14 6XY", "beech gv", "14", "gf"),
        ("Example Road, Leeds", "example rd", None, None),
        ("Flat A, 46 Addison Street, Nottingham, NG1 4HA", "addison st", "46", "flat a"),
        ("Flat Over, 12 Alfreton Road, Nottingham", "alfreton rd", "12", "flat over"),
        ("Flat 7, Westbridge House, 1 Holland Street, Nottingham, NG7 5DS", "holland st", "1", "flat 7"),
        ("Flat B416, Radford Mill, 150 Ilkeston Road, Nottingham", "ilkeston rd", "150", "flat b416"),
        ("Apartment 19, St Marks Court, 12-14 St Marks Street, Nottingham", "st marks st", "12", "apartment 19"),
    ],
)
def test_normalise_basic(raw, street, number, sub):
    a = normalise_address(raw)
    assert a.street_key == street
    assert a.number_key == number
    assert a.sub_building == sub


def test_road_and_rd_collapse():
    assert (
        normalise_address("23 Example Road, LS6 1AA").street_key
        == normalise_address("23 Example Rd, LS6 1AA").street_key
    )


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("LS6 1AA", ("LS6", "1AA")),
        ("ls61aa", ("LS6", "1AA")),
        ("Leeds LS6", ("LS6", None)),
        ("no postcode here", (None, None)),
    ],
)
def test_parse_postcode(raw, expected):
    assert parse_postcode(raw) == expected


def test_expand_unit_ranges_counts_units():
    a = normalise_address("Flats 1-6, 23 Example Road, Leeds")
    assert a.unit_count_hint == 6
    units = expand_unit_ranges(a)
    assert len(units) == 6
    assert [u.sub_building for u in units] == [f"flat {n}" for n in range(1, 7)]
    assert all(u.primary_number == 23 for u in units)


def test_expand_refuses_absurd_ranges():
    """A parse error producing 'Flats 1-9999' must not explode the index."""
    a = normalise_address("Flats 1-9999, 23 Example Road")
    assert len(expand_unit_ranges(a)) == 1


def test_street_only_flag():
    assert normalise_address("Example Road, Leeds LS6").is_street_only
    assert not normalise_address("23 Example Road, Leeds LS6").is_street_only


# --------------------------------------------------------------------------
# Linkage
# --------------------------------------------------------------------------

def test_address_index_known_street_keys_is_postcode_agnostic():
    """The free gazetteer: a street_key is known once it's been added under
    ANY postcode, since the question it answers is "does this look like a
    real UK street", not "is this the street in this specific area"."""
    idx = LicenceIndex()
    idx.add("L1", normalise_address("1 Example Road, Leeds, LS6 1AA"))
    idx.add("L2", normalise_address("1 Other Road, Bristol, BS1 1AA"))
    assert idx.known_street_keys == {"example rd", "other rd"}
    assert "sharston" not in idx.known_street_keys


def test_same_named_street_in_another_district_is_not_this_street():
    """Edgehill Road LE4 (Leicester) has no licences; Edgehill Road CR4 (Mitcham) has
    some. The Leicester advert must not see Mitcham's licences (14 Dec 2026: loading
    Merton's register dropped a Leicester alert this way). Only an advert with no
    postcode at all may fall back to the street name alone."""
    idx = LicenceIndex()
    idx.add("M130", normalise_address("130 Edgehill Road, Mitcham, CR4 2HW"))
    leicester = normalise_address("Edgehill Road, LE4")
    assert idx.street_records(leicester) == []
    assert idx.on_street(leicester) == []
    ev = absence_posterior(leicester, idx, street_known=True)
    assert ev.licences_on_street == 0 and not ev.is_street_level_only
    no_postcode = normalise_address("Edgehill Road")
    assert no_postcode.postcode_outward is None
    assert idx.street_records(no_postcode) == ["M130"]


def test_same_address_different_formatting_matches():
    """Measured cost of comma-less input: the locality token contaminates the
    street key, dropping street agreement from EXACT to NEAR and the posterior
    from ~0.95 to ~0.94. Fixing this properly needs a locality gazetteer; until
    then the loss is small and documented rather than papered over."""
    a = normalise_address("23 Example Road, Leeds, LS6 1AA")
    b = normalise_address("23 example rd leeds ls6 1aa")
    p, _, feats = score_pair(a, b)
    assert feats["number"] is Agreement.EXACT
    assert p > 0.93


def test_different_number_same_street_does_not_match():
    a = normalise_address("23 Example Road, Leeds, LS6 1AA")
    b = normalise_address("25 Example Road, Leeds, LS6 1AA")
    p, _, feats = score_pair(a, b)
    assert feats["number"] is Agreement.DISAGREE
    assert p < 0.05, "house number disagreement must dominate postcode agreement"


def test_street_only_listing_cannot_identify_a_building():
    """The central uncertainty case: no number means no identification.

    The per-pair posterior should sit near the reciprocal of the candidate set
    size, i.e. it should abstain rather than guess. Street-only listings are
    handled by :func:`absence_posterior`, not by pairwise matching.
    """
    a = normalise_address("Example Road, Leeds LS6")
    b = normalise_address("23 Example Road, Leeds, LS6 1AA")
    p, _, feats = score_pair(a, b)
    assert feats["number"] is Agreement.MISSING
    assert p < 0.20, f"must not claim identification without a number, got {p}"


def test_locality_dragged_into_street_still_matches():
    a = normalise_address("88 victoria terr sheffield s10 2fq")
    b = normalise_address("88 Victoria Terrace, Sheffield, S10 2FQ")
    assert compare(a, b)["street"] in {Agreement.EXACT, Agreement.NEAR}
    assert score_pair(a, b)[0] > 0.9


def test_flat_vs_whole_building_is_partial():
    a = normalise_address("Flat 3, 23 Example Road, LS6 1AA")
    b = normalise_address("23 Example Road, LS6 1AA")
    assert compare(a, b)["sub_building"] is Agreement.MISSING


def _index(*addresses: str) -> LicenceIndex:
    idx = LicenceIndex()
    for i, raw in enumerate(addresses):
        idx.add(f"L{i}", normalise_address(raw))
    return idx


def test_absence_is_near_certain_when_street_has_no_licences():
    idx = _index("23 Other Road, Leeds, LS6 1AA")
    ev = absence_posterior(normalise_address("14 Example Road, Leeds LS6 1RP"), idx)
    assert ev.licences_on_street == 0
    assert ev.p_unlicensed > 0.9
    assert not ev.is_street_level_only


def test_absence_no_coverage_for_a_postcode_no_loaded_register_covers():
    """A postcode belonging to a council whose register was never loaded -
    e.g. querying a Salford address against an index built only from
    Manchester's register - must not be reported as near-certain absence.
    Zero matches here means "never checked", not "checked and clean"."""
    idx = _index("23 Example Road, Leeds, LS6 1AA")  # only LS6 is covered
    ev = absence_posterior(normalise_address("1 Other Road, Bristol, BS1 1AA"), idx)
    assert ev.no_coverage is True
    assert "not covered" in ev.reasoning


def test_absence_has_coverage_when_index_tracks_no_postcodes_at_all():
    """Backward-compat fallback: if an index's licences carry no postcode
    at all, covered_postcode_outward stays empty and no_coverage must not
    fire for everything - there's nothing to gate against."""
    idx = LicenceIndex()
    idx.add("L0", normalise_address("23 Example Road"))  # no postcode
    ev = absence_posterior(normalise_address("1 Other Road, LS6 1AA"), idx)
    assert ev.no_coverage is False


def test_absence_is_only_a_base_rate_for_street_only_listings():
    idx = _index("23 Example Road, Leeds, LS6 1AA", "25 Example Road, Leeds, LS6 1AA")
    ev = absence_posterior(
        normalise_address("Example Road, Leeds LS6"), idx, plausible_dwellings=50
    )
    assert ev.is_street_level_only
    assert ev.p_unlicensed < 0.6, "must not present a base rate as strong evidence"


def test_matched_licence_drives_absence_to_zero():
    idx = _index("23 Example Road, Leeds, LS6 1AA")
    ev = absence_posterior(normalise_address("23 Example Rd, Leeds LS6 1AA"), idx)
    assert ev.p_unlicensed < 0.05


def test_triage_listing_suppresses_absence_flags_outside_register_coverage():
    idx = _index("23 Example Road, Leeds, LS6 1AA")  # only LS6 covered
    outside = _listing(
        bedrooms=6, tenure=Tenure.ROOM_ONLY,
        address=normalise_address("1 Other Road, Bristol, BS1 1AA"),
        description="Six bed house share, bills included, pppw.",
    )
    result = triage_listing(outside, idx, {}, [])
    assert result.flags == []
    assert result.absence.no_coverage is True


# --------------------------------------------------------------------------
# Second pass: flags the snapshot-staleness gate suppressed
# --------------------------------------------------------------------------

def test_staleness_discount_ceiling_decay_and_floor():
    assert staleness_discount(0) == pytest.approx(0.9)
    assert staleness_discount(180) == pytest.approx(0.45)
    assert staleness_discount(10_000) == pytest.approx(0.3)  # floor, never zero


def test_second_pass_returns_nothing_when_index_has_no_snapshot_date():
    idx = LicenceIndex()  # no snapshot_date set: nothing can be "stale"
    listing = _listing(
        bedrooms=6, tenure=Tenure.ROOM_ONLY,
        description="Six bed house share, bills included, pppw.",
    )
    result = triage_listing(listing, idx, {}, [])
    assert result.absence is not None and not result.absence.stale
    assert second_pass_stale_flags(result, []) == []


def test_second_pass_flags_a_stale_absence_the_first_pass_suppressed():
    idx = LicenceIndex(snapshot_date=dt.date(2026, 1, 1))
    listing = _listing(
        bedrooms=6, tenure=Tenure.ROOM_ONLY,
        seen=dt.date(2026, 7, 1),  # 181 days after the snapshot
        description="Six bed house share, bills included, pppw.",
    )
    result = triage_listing(listing, idx, {}, [])
    assert result.flags == []  # first pass's hard gate suppressed it
    assert result.absence is not None and result.absence.stale
    assert result.requirements is not None  # cached for second_pass_stale_flags to reuse

    second = second_pass_stale_flags(result, [])
    assert len(second) == 1
    flag = second[0]
    assert flag.stale_ground_truth is True
    assert flag.severity is Severity.REVIEW  # never STRONG
    assert flag.kind is FlagKind.NO_LICENCE_MANDATORY
    assert flag.p_identity < result.absence.p_unlicensed  # discounted
    assert any("PROVISIONAL" in e for e in flag.evidence)


def test_second_pass_stale_flags_uses_cached_requirements_not_a_recompute():
    """Proves the cache is actually consulted, not merely present: a
    TriageResult carrying a fabricated ``requirements`` (distinguishable
    from whatever required_licences([], ...) would really produce) must
    have that fabricated value show up in the emitted flag."""
    from landlord_radar.licensing import Requirement

    idx = LicenceIndex(snapshot_date=dt.date(2026, 1, 1))
    listing = _listing(
        bedrooms=6, tenure=Tenure.ROOM_ONLY,
        seen=dt.date(2026, 7, 1),
        description="Six bed house share, bills included, pppw.",
    )
    absence = absence_posterior(listing.address, idx, listing_seen=listing.seen)
    fake_req = Requirement(
        scheme=SchemeType.MANDATORY, required=True, confidence=0.42,
        reason="FAKE-CACHED-REASON", statute="FAKE-CACHED-STATUTE",
    )
    result = TriageResult(listing=listing, flags=[], best_match=None, absence=absence, requirements=[fake_req])

    second = second_pass_stale_flags(result, [])
    assert len(second) == 1
    assert "FAKE-CACHED-REASON" in " ".join(second[0].evidence)
    assert second[0].statute.startswith("FAKE-CACHED-STATUTE")
    assert second[0].p_breach == pytest.approx(0.42)


def test_second_pass_returns_nothing_outside_register_coverage_even_if_stale():
    """no_coverage is a harder gate than staleness - the second pass's
    "assume the register is still accurate" premise doesn't apply to a
    postcode with no register at all, regardless of how stale the index is
    elsewhere."""
    idx = LicenceIndex(snapshot_date=dt.date(2026, 1, 1))
    idx.add("L0", normalise_address("23 Example Road, Leeds, LS6 1AA"), snapshot_date=dt.date(2026, 1, 1))
    listing = _listing(
        bedrooms=6, tenure=Tenure.ROOM_ONLY,
        address=normalise_address("1 Other Road, Bristol, BS1 1AA"),
        seen=dt.date(2026, 7, 1),
        description="Six bed house share, bills included, pppw.",
    )
    result = triage_listing(listing, idx, {}, [])
    assert result.flags == []
    assert result.absence.no_coverage is True
    assert second_pass_stale_flags(result, []) == []


# --------------------------------------------------------------------------
# Street-level discrepancy: pigeonhole counting, no address match needed
# --------------------------------------------------------------------------

def test_property_candidate_key_merges_same_spec_same_street():
    a = _listing(listing_id="A", bedrooms=6, property_type="House")
    b = _listing(listing_id="B", bedrooms=6, property_type="House")
    assert property_candidate_key(a) == property_candidate_key(b)


def test_property_candidate_key_merges_on_phone_despite_a_different_agent_name():
    """Real precision gap found and closed this session: agent_phone is a
    far more reliable same-advertiser signal than the displayed name,
    which the same source can render inconsistently for one real
    landlord. Two listings sharing a phone number must merge even when
    their agent NAME text doesn't match."""
    a = _listing(listing_id="A", bedrooms=6, property_type="House", agent="Tom E.", agent_phone="07911111111")
    b = _listing(listing_id="B", bedrooms=6, property_type="House", agent="T Edwards", agent_phone="07911111111")
    assert property_candidate_key(a) == property_candidate_key(b)


def test_property_candidate_key_splits_on_different_phones_despite_the_same_agent_name():
    a = _listing(listing_id="A", bedrooms=6, property_type="House", agent="Tom E.", agent_phone="07911111111")
    b = _listing(listing_id="B", bedrooms=6, property_type="House", agent="Tom E.", agent_phone="07922222222")
    assert property_candidate_key(a) != property_candidate_key(b)


def test_property_candidate_key_falls_back_to_agent_name_without_a_phone():
    a = _listing(listing_id="A", bedrooms=6, property_type="House", agent="Tom E.")
    b = _listing(listing_id="B", bedrooms=6, property_type="House", agent="Tom E.")
    c = _listing(listing_id="C", bedrooms=6, property_type="House", agent="Sarah S.")
    assert property_candidate_key(a) == property_candidate_key(b)
    assert property_candidate_key(a) != property_candidate_key(c)


def test_property_candidate_key_splits_different_streets():
    """Backlog item 1's own over-merge risk: two genuinely different
    properties that happen to share bedrooms/type/agent must not collapse
    just because a street/postcode wasn't included in the key."""
    a = _listing(
        listing_id="A", bedrooms=6, property_type="House",
        address=normalise_address("1 Example Road, Leeds, LS6 1AA"),
    )
    b = _listing(
        listing_id="B", bedrooms=6, property_type="House",
        address=normalise_address("1 Other Road, Bristol, BS1 1AA"),
    )
    assert property_candidate_key(a) != property_candidate_key(b)


def test_property_candidate_key_treats_a_relisting_months_later_the_same_as_a_concurrent_ad():
    """Backlog item 1: 'the same property appears... in repeated
    relistings' - the key is time-independent, unlike detect_relistings'
    own gap-based pairing, which is a separate diagnostic."""
    a = _listing(listing_id="A", bedrooms=6, property_type="House", seen=dt.date(2026, 1, 1))
    b = _listing(listing_id="B", bedrooms=6, property_type="House", seen=dt.date(2026, 6, 1))
    assert property_candidate_key(a) == property_candidate_key(b)


def test_property_candidate_key_gives_each_streetless_listing_its_own_key():
    """A listing with no resolvable street at all (normalise_address gives
    street_key=None only for genuinely empty text - see its own docstring)
    must never merge with another just because both lack one - that would
    collapse every same-spec streetless listing NATIONWIDE, a far worse
    over-merge than the documented single-street risk when agent is
    unavailable."""
    a = _listing(listing_id="A", bedrooms=6, property_type="House", address=normalise_address(""))
    b = _listing(listing_id="B", bedrooms=6, property_type="House", address=normalise_address(""))
    assert property_candidate_key(a) != property_candidate_key(b)


def test_dedup_same_property_collapses_matching_bedrooms_and_type():
    a = _listing(listing_id="A", bedrooms=6, property_type="House")
    b = _listing(listing_id="B", bedrooms=6, property_type="House")  # same house, different room ad
    c = _listing(listing_id="C", bedrooms=5, property_type="House")  # a different house
    deduped = _dedup_same_property([a, b, c])
    assert len(deduped) == 2
    assert {l.listing_id for l in deduped} == {"A", "C"}


def test_dedup_same_property_splits_same_bedrooms_type_when_agents_differ():
    """agent must only ever split groups bedrooms+type would have merged,
    never merge groups that were kept apart - two different landlords each
    advertising an identical-looking 6-bed house on the same street are two
    different houses, not a false dedup collapse."""
    a = _listing(listing_id="A", bedrooms=6, property_type="House", agent="Tom E.")
    b = _listing(listing_id="B", bedrooms=6, property_type="House", agent="Tom E.")  # same landlord, same house
    c = _listing(listing_id="C", bedrooms=6, property_type="House", agent="Sarah S.")  # different landlord
    deduped = _dedup_same_property([a, b, c])
    assert len(deduped) == 2
    assert {l.listing_id for l in deduped} == {"A", "C"}


def test_dedup_same_property_not_defeated_by_a_per_listing_landlord_id():
    """Real-data regression: landlord_id is numerically identical to the
    listing's own URL id on every real row checked (OpenRent's
    /messagelandlord/<id> is a per-property route, not a persistent
    account id - see openrent_hmo_scraper/parser.py's _get_landlord_id),
    so it must play no part in this grouping key - if it did, every
    listing would get its own unique group and dedup would silently do
    nothing (exactly the bug this pins, found via a direct real-data
    check)."""
    a = _listing(listing_id="A", bedrooms=6, property_type="House", landlord_id="3001", agent="Tom E.")
    b = _listing(listing_id="B", bedrooms=6, property_type="House", landlord_id="3002", agent="Tom E.")
    deduped = _dedup_same_property([a, b])
    assert len(deduped) == 1


def test_street_level_discrepancy_flags_shortfall_and_probability():
    # 2 licences on the street; 4 room-ads collapsing (via dedup) to 3
    # distinct likely-HMOs -> shortfall = 1, p_identity = 1/3 for each.
    idx = _index("1 Example Road, Leeds, LS6 1AA", "2 Example Road, Leeds, LS6 1AA")
    street_addr = normalise_address("Example Road, Leeds LS6")
    listings = [
        _listing(listing_id="L5", bedrooms=5, tenure=Tenure.ROOM_ONLY, address=street_addr,
                 description="Five bed house share, bills included, pppw."),
        _listing(listing_id="L6a", bedrooms=6, tenure=Tenure.ROOM_ONLY, address=street_addr,
                 description="Six bed house share, bills included, pppw."),
        _listing(listing_id="L6b", bedrooms=6, tenure=Tenure.ROOM_ONLY, address=street_addr,
                 description="Six bed house share, bills included, pppw."),  # same house as L6a
        _listing(listing_id="L7", bedrooms=7, tenure=Tenure.ROOM_ONLY, address=street_addr,
                 description="Seven bed house share, bills included, pppw."),
    ]
    flags = street_level_discrepancy_flags(listings, idx, [])
    assert len(flags) == 4  # n=3 distinct homes (L6a+L6b share a candidate key), shortfall=1 -> 1/3 each, propagated to sibling
    assert {f.listing_id for f in flags} == {"L5", "L6a", "L6b", "L7"}
    for f in flags:
        assert f.street_level_aggregate is True
        assert f.kind is FlagKind.NO_LICENCE_MANDATORY
        assert f.p_identity == pytest.approx(1 / 3, rel=1e-3)
        assert f.matched_licence_id is None


def test_street_count_ignores_selective_licences():
    """A selective licence can't cover an HMO (s.85(1)): a street of selective
    licences has no room for HMO lets, and the evidence says HMO licences."""
    from types import SimpleNamespace

    idx = _index("1 Example Road, Leeds, LS6 1AA", "2 Example Road, Leeds, LS6 1AA")
    street_addr = normalise_address("Example Road, Leeds LS6")
    listings = [_listing(listing_id="L5", bedrooms=5, tenure=Tenure.ROOM_ONLY, address=street_addr,
                         description="Five bed house share, bills included, pppw.")]
    sel = {k: SimpleNamespace(scheme=SchemeType.SELECTIVE, licence_holder=None) for k in ("L0", "L1")}
    assert street_level_discrepancy_flags(listings, idx, []) == []  # 2 licences, 1 let: no shortfall
    flags = street_level_discrepancy_flags(listings, idx, [], licences=sel)
    assert len(flags) == 1 and "0 HMO licence(s)" in flags[0].evidence[0]


def test_street_level_discrepancy_flags_tolerates_duplicate_listing_ids():
    # The scraper can return one advert twice (two search terms) with
    # different details. The 3-bed copy has no mandatory requirement and used
    # to overwrite the 7-bed copy's requirements, crashing with StopIteration.
    idx = _index("1 Example Road, Leeds, LS6 1AA")
    street_addr = normalise_address("Example Road, Leeds LS6")
    listings = [
        _listing(listing_id="L5", bedrooms=5, tenure=Tenure.ROOM_ONLY, address=street_addr,
                 description="Five bed house share, bills included, pppw."),
        _listing(listing_id="DUP", bedrooms=7, tenure=Tenure.ROOM_ONLY, address=street_addr,
                 description="Seven bed house share, bills included, pppw."),
        _listing(listing_id="DUP", bedrooms=3, tenure=Tenure.WHOLE_PROPERTY, address=street_addr,
                 description="Three bed family house."),
    ]
    flags = street_level_discrepancy_flags(listings, idx, [])
    assert {f.listing_id for f in flags} <= {"L5", "DUP"}


def test_street_level_discrepancy_flags_nothing_when_supply_covers_demand():
    idx = _index(
        "1 Example Road, Leeds, LS6 1AA", "2 Example Road, Leeds, LS6 1AA", "3 Example Road, Leeds, LS6 1AA",
    )
    street_addr = normalise_address("Example Road, Leeds LS6")
    listings = [
        _listing(listing_id="L5", bedrooms=5, tenure=Tenure.ROOM_ONLY, address=street_addr,
                 description="Five bed house share, bills included, pppw."),
        _listing(listing_id="L6", bedrooms=6, tenure=Tenure.ROOM_ONLY, address=street_addr,
                 description="Six bed house share, bills included, pppw."),
    ]
    # 3 licences >= 2 distinct likely-HMOs: no shortfall, nothing to flag.
    assert street_level_discrepancy_flags(listings, idx, []) == []


def test_street_level_discrepancy_flags_skips_streets_outside_register_coverage():
    idx = _index("1 Example Road, Leeds, LS6 1AA")  # only LS6 covered, 1 licence
    listings = [
        _listing(listing_id="L5", bedrooms=5, tenure=Tenure.ROOM_ONLY,
                 address=normalise_address("Other Road, Bristol BS1"),
                 description="Five bed house share, bills included, pppw."),
        _listing(listing_id="L6", bedrooms=6, tenure=Tenure.ROOM_ONLY,
                 address=normalise_address("Other Road, Bristol BS1"),
                 description="Six bed house share, bills included, pppw."),
    ]
    # 2 likely-HMOs on an uncovered street vs 0 known licences would look
    # like a shortfall of 2 - but there's no register for BS1 at all, so
    # this must be skipped, not flagged.
    assert street_level_discrepancy_flags(listings, idx, []) == []


def test_street_level_discrepancy_flags_skips_streets_not_in_gazetteer():
    idx = _index("1 Example Road, Leeds, LS6 1AA")  # LS6 covered, 1 licence
    street_addr = normalise_address("Example Road, Leeds LS6")
    listings = [
        _listing(listing_id="L5", bedrooms=5, tenure=Tenure.ROOM_ONLY, address=street_addr,
                 description="Five bed house share, bills included, pppw."),
        _listing(listing_id="L6", bedrooms=6, tenure=Tenure.ROOM_ONLY, address=street_addr,
                 description="Six bed house share, bills included, pppw."),
    ]
    # 2 likely-HMOs vs 1 licence would look like a shortfall of 1, but
    # "example rd" isn't in the given gazetteer - skipped, not flagged.
    assert street_level_discrepancy_flags(
        listings, idx, [], street_gazetteer={"other rd"}
    ) == []
    # Sanity check: with "example rd" included, the same scenario still
    # produces the shortfall it always did.
    assert street_level_discrepancy_flags(
        listings, idx, [], street_gazetteer={"example rd", "other rd"}
    )


def test_street_level_discrepancy_flags_reweights_by_agent_cross_street_footprint():
    """The 'zero in on the rogue landlord' refactor: an advertiser with
    listings on multiple shortfall streets gets a larger share of each
    street's unlicensed-probability than a uniform split, and probability
    mass is still conserved (shares on one street still sum to that
    street's shortfall) - reweighting redistributes suspicion, it never
    changes how many are believed unlicensed in aggregate."""
    idx = _index("1 Example Road, Leeds, LS6 1AA")  # one licence, on Example Road only
    example_addr = normalise_address("Example Road, Leeds LS6")
    other_addr = normalise_address("Other Road, Leeds LS6")

    listings = [
        # Example Road: 2 candidates, 1 licence -> shortfall 1
        _listing(listing_id="A1", bedrooms=5, tenure=Tenure.ROOM_ONLY, address=example_addr,
                 agent="Rogue R.", description="Five bed house share, bills included, pppw."),
        _listing(listing_id="A2", bedrooms=6, tenure=Tenure.ROOM_ONLY, address=example_addr,
                 agent=None, description="Six bed house share, bills included, pppw."),
        # Other Road: 1 candidate, 0 licences -> shortfall 1. Same agent as A1.
        _listing(listing_id="B1", bedrooms=5, tenure=Tenure.ROOM_ONLY, address=other_addr,
                 agent="Rogue R.", description="Five bed house share, bills included, pppw."),
    ]
    flags = street_level_discrepancy_flags(listings, idx, [], agent_risk_weight=0.5)
    by_id = {f.listing_id: f for f in flags}

    # Example Road: Rogue R. (weight 1 + 0.5*1 other-street = 1.5) vs no
    # agent (weight 1.0), shortfall 1 -> shares 0.6 / 0.4.
    assert by_id["A1"].p_identity == pytest.approx(0.6, rel=1e-3)
    assert by_id["A2"].p_identity == pytest.approx(0.4, rel=1e-3)
    assert by_id["A1"].p_identity > by_id["A2"].p_identity
    assert "other shortfall street" in " ".join(by_id["A1"].evidence)
    assert "other shortfall street" not in " ".join(by_id["A2"].evidence)

    # Other Road: sole candidate - reweighting is a no-op (normalizes away).
    assert by_id["B1"].p_identity == pytest.approx(1.0, rel=1e-3)

    # Probability mass conserved on Example Road (still sums to shortfall=1).
    assert by_id["A1"].p_identity + by_id["A2"].p_identity == pytest.approx(1.0, rel=1e-3)


def test_street_level_discrepancy_flags_never_exceeds_probability_one():
    """Every advert on a street unlicensed (shortfall == n) plus an
    agent-risk reweight used to push one listing's p_identity to 1.5
    ("150% chance") on the November 2026 Liverpool run. Each share is a
    probability and must cap at 1, with the street still summing to its
    shortfall."""
    idx = _index("1 Example Road, Leeds, LS6 1AA")  # no licence on Other/Third Road
    other_addr = normalise_address("Other Road, Leeds LS6")
    third_addr = normalise_address("Third Road, Leeds LS6")
    listings = [
        # Other Road: 2 candidates, 0 licences -> shortfall 2.
        _listing(listing_id="O1", bedrooms=5, tenure=Tenure.ROOM_ONLY, address=other_addr,
                 agent="Rogue R.", description="Five bed house share, bills included, pppw."),
        _listing(listing_id="O2", bedrooms=6, tenure=Tenure.ROOM_ONLY, address=other_addr,
                 agent=None, description="Six bed house share, bills included, pppw."),
        # Third Road gives Rogue R. a cross-street footprint.
        _listing(listing_id="T1", bedrooms=5, tenure=Tenure.ROOM_ONLY, address=third_addr,
                 agent="Rogue R.", description="Five bed house share, bills included, pppw."),
    ]
    flags = street_level_discrepancy_flags(listings, idx, [])
    by_id = {f.listing_id: f for f in flags}
    assert all(f.p_identity <= 1.0 for f in flags)
    assert by_id["O1"].p_identity == pytest.approx(1.0)
    assert by_id["O2"].p_identity == pytest.approx(1.0)


def test_capped_shares_redistributes_excess_and_conserves_total():
    from landlord_radar.triage import _capped_shares

    assert _capped_shares([3.0, 1.0], 2) == pytest.approx([1.0, 1.0])
    assert _capped_shares([8.0, 1.0, 1.0], 2) == pytest.approx([1.0, 0.5, 0.5])
    assert _capped_shares([1.5, 1.0], 1) == pytest.approx([0.6, 0.4])


def test_street_level_discrepancy_flags_agent_risk_weight_zero_matches_uniform_split():
    """agent_risk_weight=0 must reproduce the old, pre-refactor uniform
    1/N behaviour exactly - a regression guard on the refactor itself."""
    idx = _index("1 Example Road, Leeds, LS6 1AA")
    example_addr = normalise_address("Example Road, Leeds LS6")
    other_addr = normalise_address("Other Road, Leeds LS6")
    listings = [
        _listing(listing_id="A1", bedrooms=5, tenure=Tenure.ROOM_ONLY, address=example_addr,
                 agent="Rogue R.", description="Five bed house share, bills included, pppw."),
        _listing(listing_id="A2", bedrooms=6, tenure=Tenure.ROOM_ONLY, address=example_addr,
                 agent=None, description="Six bed house share, bills included, pppw."),
        _listing(listing_id="B1", bedrooms=5, tenure=Tenure.ROOM_ONLY, address=other_addr,
                 agent="Rogue R.", description="Five bed house share, bills included, pppw."),
    ]
    flags = street_level_discrepancy_flags(listings, idx, [], agent_risk_weight=0.0)
    by_id = {f.listing_id: f for f in flags}
    assert by_id["A1"].p_identity == pytest.approx(0.5, rel=1e-3)
    assert by_id["A2"].p_identity == pytest.approx(0.5, rel=1e-3)


def _street_shortfall_scenario(holder: str):
    idx = _index("1 Example Road, Leeds, LS6 1AA")  # -> licence_id "L0"
    licences = {
        "L0": Licence(
            licence_id="L0", council="Leeds",
            address=normalise_address("1 Example Road, Leeds, LS6 1AA"),
            licence_holder=holder,
        ),
    }
    street_addr = normalise_address("Example Road, Leeds LS6")
    listings = [
        _listing(listing_id="L5", bedrooms=5, tenure=Tenure.ROOM_ONLY, address=street_addr,
                 description="Five bed house share, bills included, pppw."),
        _listing(listing_id="L6", bedrooms=6, tenure=Tenure.ROOM_ONLY, address=street_addr,
                 description="Six bed house share, bills included, pppw."),
    ]
    return idx, licences, listings


def test_street_level_discrepancy_flags_notes_a_known_portfolio_landlord():
    idx, licences, listings = _street_shortfall_scenario("Big Landlord Ltd")
    flags = street_level_discrepancy_flags(
        listings, idx, [], licences=licences, portfolio_holders={"Big Landlord Ltd"}
    )
    assert flags
    assert all("Big Landlord Ltd" in " ".join(f.evidence) for f in flags)


def test_street_level_discrepancy_flags_silent_when_holder_not_a_portfolio_landlord():
    idx, licences, listings = _street_shortfall_scenario("Small Landlord")
    flags = street_level_discrepancy_flags(
        listings, idx, [], licences=licences, portfolio_holders={"Big Landlord Ltd"}
    )
    assert flags
    assert all("known large-scale operator" not in " ".join(f.evidence) for f in flags)


# --------------------------------------------------------------------------
# Advertised room-count inconsistency: sibling room-ads vs declared bedrooms
# --------------------------------------------------------------------------

def _room_ad(listing_id: str, *, agent: str = "Rogue R.", bedrooms: int | None,
             street: str = "Example Road, Leeds LS6", property_type: str = "House") -> Listing:
    return Listing(
        listing_id=listing_id, source="openrent", tenure=Tenure.ROOM_ONLY,
        address=normalise_address(street), agent=agent, bedrooms=bedrooms,
        property_type=property_type, seen=SEEN,
    )


def test_advertised_room_count_inconsistency_fires_when_ads_exceed_max_bedrooms():
    listings = [_room_ad(f"L{i}", bedrooms=3) for i in range(4)]  # 4 ads, all claim 3 bed
    flags = check_advertised_room_count_inconsistency(listings)
    assert len(flags) == 4
    for f in flags:
        assert f.kind is FlagKind.ROOM_COUNT_INFLATION
        assert f.street_level_aggregate is True
        assert f.severity is Severity.INFO


def test_advertised_room_count_inconsistency_abstains_when_a_larger_ad_covers_the_count():
    """One ad reporting a bigger house (5 bed) covers all 4 concurrent
    room-ads - no inconsistency, must not fire."""
    listings = [_room_ad(f"L{i}", bedrooms=3) for i in range(3)] + [_room_ad("L3", bedrooms=5)]
    assert check_advertised_room_count_inconsistency(listings) == []


def test_advertised_room_count_inconsistency_ignores_whole_property_lets():
    listings = [
        Listing(listing_id=f"L{i}", source="openrent", tenure=Tenure.WHOLE_PROPERTY,
                address=normalise_address("Example Road, Leeds LS6"), agent="Rogue R.",
                bedrooms=3, property_type="House", seen=SEEN)
        for i in range(4)
    ]
    assert check_advertised_room_count_inconsistency(listings) == []


def test_advertised_room_count_inconsistency_ignores_listings_without_agent_or_street():
    listings = [_room_ad(f"L{i}", bedrooms=3, agent=None) for i in range(4)]
    assert check_advertised_room_count_inconsistency(listings) == []
    listings2 = [_room_ad(f"L{i}", bedrooms=3, street="") for i in range(4)]
    assert check_advertised_room_count_inconsistency(listings2) == []


def test_advertised_room_count_inconsistency_abstains_without_any_bedroom_data():
    listings = [_room_ad(f"L{i}", bedrooms=None) for i in range(4)]
    assert check_advertised_room_count_inconsistency(listings) == []


def test_advertised_room_count_inconsistency_different_agents_kept_separate():
    """Two different agents each with 2 room-ads (bedrooms=3) on the same
    street must not be pooled into one group of 4 - that would wrongly
    imply one property with 4 concurrent ads."""
    listings = (
        [_room_ad(f"A{i}", bedrooms=3, agent="Agent A") for i in range(2)]
        + [_room_ad(f"B{i}", bedrooms=3, agent="Agent B") for i in range(2)]
    )
    assert check_advertised_room_count_inconsistency(listings) == []


def test_advertised_room_count_inconsistency_silent_when_street_not_in_gazetteer():
    listings = [_room_ad(f"L{i}", bedrooms=3) for i in range(4)]  # "example rd"
    assert check_advertised_room_count_inconsistency(
        listings, street_gazetteer={"other rd"}
    ) == []


def test_advertised_room_count_inconsistency_fires_when_street_in_gazetteer():
    listings = [_room_ad(f"L{i}", bedrooms=3) for i in range(4)]  # "example rd"
    flags = check_advertised_room_count_inconsistency(
        listings, street_gazetteer={"example rd", "other rd"}
    )
    assert len(flags) == 4


# --------------------------------------------------------------------------
# Cheap-room-outlier: self-referential local rent plausibility
# --------------------------------------------------------------------------

def _room_listing_with_rent(listing_id: str, rent_pcm: float, *, postcode: str = "LS6 1AA") -> Listing:
    return Listing(
        listing_id=listing_id, source="openrent", tenure=Tenure.ROOM_ONLY,
        address=normalise_address(f"Example Road, Leeds, {postcode}"),
        rent_pcm=rent_pcm, seen=SEEN,
    )


def test_cheap_room_outlier_fires_well_below_local_median():
    # 5 listings at 800, one outlier at 300 (37.5% of median - "very cheap").
    listings = [_room_listing_with_rent(f"L{i}", 800.0) for i in range(5)]
    listings.append(_room_listing_with_rent("L5", 300.0))
    flags = check_cheap_room_outlier(listings, min_area_sample=5)
    assert len(flags) == 1
    assert flags[0].listing_id == "L5"
    assert flags[0].kind is FlagKind.UNDERSIZED_ROOM_INDICATOR
    assert flags[0].severity is Severity.REVIEW  # < 40% of median
    assert flags[0].p_identity == 1.0


def test_cheap_room_outlier_info_severity_for_a_milder_outlier():
    listings = [_room_listing_with_rent(f"L{i}", 800.0) for i in range(5)]
    listings.append(_room_listing_with_rent("L5", 450.0))  # 56% of median
    flags = check_cheap_room_outlier(listings, min_area_sample=5)
    assert len(flags) == 1
    assert flags[0].severity is Severity.INFO


def test_cheap_room_outlier_abstains_within_normal_range():
    listings = [_room_listing_with_rent(f"L{i}", 800.0) for i in range(5)]
    listings.append(_room_listing_with_rent("L5", 750.0))  # 94% of median
    assert check_cheap_room_outlier(listings, min_area_sample=5) == []


def test_cheap_room_outlier_requires_minimum_area_sample():
    """A sparsely-scraped area (below min_area_sample) must not produce a
    'local median' at all - too few points to be meaningful."""
    listings = [_room_listing_with_rent(f"L{i}", 800.0) for i in range(3)]
    listings.append(_room_listing_with_rent("L3", 100.0))
    assert check_cheap_room_outlier(listings, min_area_sample=5) == []


def test_cheap_room_outlier_ignores_whole_property_lets():
    listings = [
        Listing(listing_id=f"L{i}", source="openrent", tenure=Tenure.WHOLE_PROPERTY,
                address=normalise_address("Example Road, Leeds LS6 1AA"), rent_pcm=800.0, seen=SEEN)
        for i in range(5)
    ]
    listings.append(Listing(listing_id="L5", source="openrent", tenure=Tenure.WHOLE_PROPERTY,
                             address=normalise_address("Example Road, Leeds LS6 1AA"), rent_pcm=100.0, seen=SEEN))
    assert check_cheap_room_outlier(listings, min_area_sample=5) == []


def test_cheap_room_outlier_median_excludes_the_listing_under_test():
    """Leave-one-out: a listing's own price must not count towards the
    median it's judged against. With exactly min_area_sample=5 listings at
    800 and one at 490, a shared median over all 6 is 645 - 490/645 = 76%,
    inside cheap_ratio (0.6) and so, wrongly, not flagged. The correct
    reference point excludes the listing being tested: median of the other
    5 (all 800) is 800, and 490/800 = 61.25% ... still inside 60%. Push it
    down to 470: shared-median ratio would be 470/641.7=73% (no flag) but
    leave-one-out ratio is 470/800=58.75% (flags) - this pins the leave-
    one-out behaviour specifically, not just a ratio-arithmetic check."""
    listings = [_room_listing_with_rent(f"L{i}", 800.0) for i in range(5)]
    listings.append(_room_listing_with_rent("L5", 470.0))
    flags = check_cheap_room_outlier(listings, min_area_sample=5)
    assert len(flags) == 1
    assert flags[0].listing_id == "L5"


def test_cheap_room_outlier_separates_different_postcode_areas():
    """A cheap room in one area must be judged against ITS OWN area's
    median, not a different area's."""
    cheap_area = [_room_listing_with_rent(f"A{i}", 400.0, postcode="SW1 1AA") for i in range(5)]
    other_area = [_room_listing_with_rent(f"B{i}", 800.0, postcode="LS6 1AA") for i in range(5)]
    # A room at 380 in the SW1 area (median 400) is normal there, not cheap.
    listings = cheap_area + other_area + [_room_listing_with_rent("A5", 380.0, postcode="SW1 1AA")]
    assert check_cheap_room_outlier(listings, min_area_sample=5) == []


# --------------------------------------------------------------------------
# EPC-based room-count inflation (confident match and street-level fallback)
# --------------------------------------------------------------------------

def _epc(**kw) -> EpcRecord:
    base = dict(
        lmk_key="EPC1",
        address=normalise_address("12 Example Road, Leeds, LS6 1AA"),
        habitable_rooms=4,
        lodgement_date=dt.date(2022, 1, 1),
    )
    base.update(kw)
    return EpcRecord(**base)


def _listing_seen(bedrooms: int, **kw) -> Listing:
    base = dict(
        listing_id="OR-1",
        source="openrent",
        address=normalise_address("12 Example Road, Leeds, LS6 1AA"),
        seen=SEEN,
        bedrooms=bedrooms,
    )
    base.update(kw)
    return Listing(**base)


def test_check_room_count_inflation_fires_when_bedrooms_exceed_habitable_rooms():
    epc = _epc(habitable_rooms=4)
    flags = check_room_count_inflation(_listing_seen(6), epc)
    assert flags
    assert flags[0].kind is FlagKind.ROOM_COUNT_INFLATION
    assert flags[0].p_breach == pytest.approx(0.70)  # gap of 2


def test_check_room_count_inflation_abstains_when_bedrooms_fit():
    epc = _epc(habitable_rooms=6)
    assert check_room_count_inflation(_listing_seen(5), epc) == []


def test_check_room_count_inflation_abstains_without_bedrooms_or_rooms():
    assert check_room_count_inflation(_listing_seen(None), _epc()) == []
    assert check_room_count_inflation(_listing_seen(6), _epc(habitable_rooms=None)) == []


def test_check_room_count_inflation_discounts_a_stale_epc():
    old_epc = _epc(habitable_rooms=4, lodgement_date=dt.date(2010, 1, 1))
    flags = check_room_count_inflation(_listing_seen(6), old_epc)
    assert flags[0].p_breach < 0.70


def test_check_room_count_inflation_fires_on_implausible_floor_area_alone():
    """Real signal gap closed this session: epc.total_floor_area was
    parsed and stored but never read anywhere. A tiny total floor area
    across many advertised bedrooms is independent overcrowding evidence,
    even when the habitable-rooms comparison alone looks fine."""
    epc = _epc(habitable_rooms=6, total_floor_area=30.0)  # 6 bedrooms, 30sqm total = 5sqm/bedroom
    flags = check_room_count_inflation(_listing_seen(6), epc)  # bedrooms == habitable_rooms: no room_gap
    assert flags
    assert flags[0].kind is FlagKind.ROOM_COUNT_INFLATION
    assert any("floor area" in line for line in flags[0].evidence)
    assert "2018" in flags[0].statute


def test_check_room_count_inflation_abstains_on_plausible_floor_area():
    epc = _epc(habitable_rooms=6, total_floor_area=90.0)  # 15sqm/bedroom - comfortably above the floor
    assert check_room_count_inflation(_listing_seen(6), epc) == []


def test_check_room_count_inflation_reports_both_signals_when_both_fire():
    epc = _epc(habitable_rooms=4, total_floor_area=30.0)  # room gap AND implausible floor area
    flags = check_room_count_inflation(_listing_seen(6), epc)
    assert len(flags) == 1  # one flag, not two - same underlying claim
    joined = " ".join(flags[0].evidence)
    assert "habitable rooms" in joined
    assert "floor area" in joined


def test_check_room_count_inflation_ignores_a_zero_or_missing_floor_area():
    assert check_room_count_inflation(_listing_seen(6), _epc(habitable_rooms=6, total_floor_area=0.0)) == []
    assert check_room_count_inflation(_listing_seen(6), _epc(habitable_rooms=6, total_floor_area=None)) == []


def test_check_room_count_inflation_handles_missing_lodgement_date():
    """Real-data crash found validating geo-matching against a real EPC
    bulk CSV: some genuine EPC rows have no lodgement date recorded, and
    the evidence line unconditionally called .isoformat() on it regardless
    of the None guard already used to compute age_years just above -
    AttributeError on every one of them. age_years correctly can't be
    computed either; the flag must still fire, just without an age claim."""
    epc = _epc(habitable_rooms=4, lodgement_date=None)
    flags = check_room_count_inflation(_listing_seen(6), epc)
    assert flags
    assert "lodgement date not recorded" in flags[0].evidence[1].lower()


def _street_match(rooms: list[int | None], bands: list[str] | None = None):
    from landlord_radar.epc import EpcStreetMatch

    known = [r for r in rooms if r is not None]
    return EpcStreetMatch(
        candidate_count=len(rooms),
        habitable_rooms=sorted(known),
        max_habitable_rooms=max(known) if known else None,
        current_bands=bands or [],
        reasoning=f"{len(rooms)} EPC-certified properties found on this street.",
    )


def test_check_room_count_inflation_street_level_fires_when_bedrooms_exceed_every_candidate():
    match = _street_match([3, 4, 5])
    flags = check_room_count_inflation_street_level(_listing_seen(6), match)
    assert flags
    assert flags[0].kind is FlagKind.ROOM_COUNT_INFLATION
    assert flags[0].street_level_aggregate is True
    assert flags[0].matched_licence_id is None


def test_check_room_count_inflation_street_level_abstains_when_some_candidate_fits():
    """6 bedrooms fits under the 8-room candidate - that candidate could be
    the true match, so this must not claim inflation just because a
    *different* candidate on the street is smaller."""
    match = _street_match([3, 4, 8])
    assert check_room_count_inflation_street_level(_listing_seen(6), match) == []


def test_check_room_count_inflation_street_level_abstains_with_no_room_data():
    match = _street_match([None, None])
    assert check_room_count_inflation_street_level(_listing_seen(6), match) == []


def test_triage_listing_prefers_confident_epc_match_over_street_level():
    """When both a confident match and street-level context are available,
    only the confident-match check should run - the street-level fallback
    exists for when best_match() found nothing, not as an additional signal
    layered on top of a real match."""
    idx = LicenceIndex(snapshot_date=SEEN)
    listing = _listing_seen(6)
    epc = _epc(habitable_rooms=4)
    street_match = _street_match([1, 2])  # would also fire alone, if reached

    result = triage_listing(listing, idx, {}, [], epc=epc, epc_street=street_match)
    inflation_flags = [f for f in result.flags if f.kind is FlagKind.ROOM_COUNT_INFLATION]
    assert len(inflation_flags) == 1
    assert inflation_flags[0].street_level_aggregate is False


# --------------------------------------------------------------------------
# Geo-matching (uprn.GeoEpcMatch): a second, independent identity route,
# never blended with the text-address one - see CLAUDE.md invariant 1 and
# Flag.geo_matched's own docstring.
# --------------------------------------------------------------------------

def _geo_match(**kw):
    from landlord_radar.uprn import GeoEpcMatch
    return GeoEpcMatch(**kw)


def test_check_room_count_inflation_uses_geo_p_identity_override_when_given():
    epc = _epc(habitable_rooms=4)
    flags = check_room_count_inflation(_listing_seen(6), epc, p_identity=0.62, geo_matched=True)
    assert flags[0].p_identity == pytest.approx(0.62)
    assert flags[0].geo_matched is True


def test_check_room_count_inflation_default_proxy_unchanged_without_override():
    """Every existing (text-address) caller must be unaffected by the new
    optional parameters - same epc.uprn-presence proxy as before."""
    epc = _epc(habitable_rooms=4, uprn="100")
    flags = check_room_count_inflation(_listing_seen(6), epc)
    assert flags[0].p_identity == pytest.approx(0.95)
    assert flags[0].geo_matched is False


def test_check_mees_epc_uses_geo_p_identity_override_when_given():
    epc = _epc(current_band="F")
    flags = check_mees_epc(_listing_seen(6), epc, p_identity=0.71, geo_matched=True)
    assert flags[0].p_identity == pytest.approx(0.71)
    assert flags[0].geo_matched is True


def test_check_room_count_inflation_adds_a_blind_spot_caveat_when_given():
    """uprn.GeoEpcMatch.blind_spot_distance_m (a closer, non-EPC-linked
    UPRN near the pin - real limitation found this session) must reach the
    flag's own evidence, not just internal reasoning a reviewer never
    sees - and must never change p_identity (see geo_match_epc's own
    docstring on why that was tried and reverted)."""
    epc = _epc(habitable_rooms=4)
    flags = check_room_count_inflation(
        _listing_seen(6), epc, p_identity=0.57, geo_matched=True, blind_spot_distance_m=4.9,
    )
    assert flags[0].p_identity == pytest.approx(0.57)
    assert any("CAVEAT" in line and "5m" in line for line in flags[0].evidence)


def test_check_room_count_inflation_no_caveat_when_no_blind_spot():
    epc = _epc(habitable_rooms=4)
    flags = check_room_count_inflation(_listing_seen(6), epc, p_identity=0.57, geo_matched=True)
    assert not any("CAVEAT" in line for line in flags[0].evidence)


def test_check_room_count_inflation_notes_agreement_with_the_adverts_own_epc_band():
    """Real gap closed this session: OpenRent's own Features table
    surfaces an EPC Rating a scraper fix now captures into Listing.
    epc_band - this must corroborate (or cast doubt on) the identification
    for ANY check that received a matched epc record, not just
    check_mees_epc's own band comparison."""
    epc = _epc(habitable_rooms=4, current_band="D")
    listing = _listing_seen(6, epc_band="D")
    flags = check_room_count_inflation(listing, epc)
    assert any("agrees with the matched record" in line for line in flags[0].evidence)


def test_check_room_count_inflation_flags_a_caveat_when_the_adverts_own_band_disagrees():
    epc = _epc(habitable_rooms=4, current_band="D")
    listing = _listing_seen(6, epc_band="B")
    flags = check_room_count_inflation(listing, epc)
    assert any("CAVEAT" in line and "does NOT match" in line for line in flags[0].evidence)


def test_check_room_count_inflation_no_band_note_without_a_self_reported_band():
    epc = _epc(habitable_rooms=4, current_band="D")
    flags = check_room_count_inflation(_listing_seen(6), epc)
    assert not any("agrees with the matched record" in line or "does NOT match" in line for line in flags[0].evidence)


def test_check_room_count_inflation_ignores_non_band_self_reported_text():
    epc = _epc(habitable_rooms=4, current_band="D")
    listing = _listing_seen(6, epc_band="Not Required")
    flags = check_room_count_inflation(listing, epc)
    assert not any("agrees with the matched record" in line or "does NOT match" in line for line in flags[0].evidence)


def test_check_mees_epc_adds_a_blind_spot_caveat_when_given():
    epc = _epc(current_band="F")
    flags = check_mees_epc(
        _listing_seen(6), epc, p_identity=0.57, geo_matched=True, blind_spot_distance_m=4.9,
    )
    assert flags[0].p_identity == pytest.approx(0.57)
    assert any("CAVEAT" in line for line in flags[0].evidence)


def test_annotate_mees_corroboration_notes_agreement_across_two_routes():
    """Real redundancy-vs-corroboration gap found this session: two
    independently-sourced mees_breach flags (e.g. text_rules.check_mees
    reading the advert's own band, and check_mees_epc reading a matched
    EPC record) must be marked as agreeing, not left looking like
    unexplained duplication."""
    a = Flag(listing_id="X", kind=FlagKind.MEES_BREACH, p_identity=1.0, p_breach=0.65, severity=Severity.STRONG)
    b = Flag(listing_id="X", kind=FlagKind.MEES_BREACH, p_identity=0.75, p_breach=0.65, severity=Severity.STRONG)
    other = Flag(listing_id="X", kind=FlagKind.ROOM_COUNT_INFLATION, p_identity=0.9, p_breach=0.5, severity=Severity.REVIEW)
    flags = [a, b, other]
    _annotate_mees_corroboration(flags)
    assert any("CORROBORATION" in line for line in a.evidence)
    assert any("CORROBORATION" in line for line in b.evidence)
    assert not any("CORROBORATION" in line for line in other.evidence)


def test_annotate_mees_corroboration_does_nothing_for_a_single_flag():
    a = Flag(listing_id="X", kind=FlagKind.MEES_BREACH, p_identity=1.0, p_breach=0.65, severity=Severity.STRONG)
    _annotate_mees_corroboration([a])
    assert not any("CORROBORATION" in line for line in a.evidence)


def test_annotate_mees_corroboration_does_nothing_with_no_mees_flags():
    other = Flag(listing_id="X", kind=FlagKind.ROOM_COUNT_INFLATION, p_identity=0.9, p_breach=0.5, severity=Severity.REVIEW)
    _annotate_mees_corroboration([other])  # must not raise
    assert other.evidence == []


def test_check_room_count_inflation_street_level_geo_coverage_confidence_override():
    match = _street_match([1, 2])
    flags = check_room_count_inflation_street_level(
        _listing_seen(6), match, coverage_confidence=0.33, geo_matched=True,
    )
    assert flags[0].p_identity == pytest.approx(0.33)
    assert flags[0].geo_matched is True
    assert flags[0].street_level_aggregate is True


def test_check_mees_street_level_geo_coverage_confidence_override():
    match = _street_match([], bands=["F", "G"])
    flags = check_mees_street_level(_listing_seen(6), match, coverage_confidence=0.4, geo_matched=True)
    assert flags[0].p_identity == pytest.approx(0.4)
    assert flags[0].geo_matched is True


def test_triage_listing_dispatches_confident_geo_match_independently_of_text_match():
    """A geo match must fire ALONGSIDE a text-address one, not replace it -
    two independent identity routes, per CLAUDE.md invariant 1."""
    idx = LicenceIndex(snapshot_date=SEEN)
    listing = _listing_seen(6)
    text_epc = _epc(habitable_rooms=4)
    geo_epc = _epc(lmk_key="EPC-GEO", habitable_rooms=5)
    geo_match = _geo_match(matched=geo_epc, p_identity=0.83, candidate_count=1, nearest_distance_m=8.0)

    result = triage_listing(listing, idx, {}, [], epc=text_epc, geo_epc_match=geo_match)
    inflation_flags = [f for f in result.flags if f.kind is FlagKind.ROOM_COUNT_INFLATION]
    assert len(inflation_flags) == 2
    geo_flags = [f for f in inflation_flags if f.geo_matched]
    text_flags = [f for f in inflation_flags if not f.geo_matched]
    assert len(geo_flags) == 1 and len(text_flags) == 1
    assert geo_flags[0].p_identity == pytest.approx(0.83)


def test_triage_listing_dispatches_geo_street_level_aggregate():
    idx = LicenceIndex(snapshot_date=SEEN)
    listing = _listing_seen(6)
    street_match = _street_match([1, 2])
    geo_match = _geo_match(street_match=street_match, p_identity=0.44, candidate_count=2, nearest_distance_m=35.0)

    result = triage_listing(listing, idx, {}, [], geo_epc_match=geo_match)
    inflation_flags = [f for f in result.flags if f.kind is FlagKind.ROOM_COUNT_INFLATION]
    assert len(inflation_flags) == 1
    assert inflation_flags[0].geo_matched is True
    assert inflation_flags[0].street_level_aggregate is True
    assert inflation_flags[0].p_identity == pytest.approx(0.44)


def test_triage_listing_geo_match_none_produces_no_geo_flags():
    idx = LicenceIndex(snapshot_date=SEEN)
    listing = _listing_seen(6)
    geo_match = _geo_match()  # matched=None, street_match=None
    result = triage_listing(listing, idx, {}, [], geo_epc_match=geo_match)
    assert not any(f.geo_matched for f in result.flags)


# --------------------------------------------------------------------------
# check_lapsed_licence: staleness discount on p_breach
# --------------------------------------------------------------------------

def _lapsed_licence(**kw) -> Licence:
    base = dict(
        licence_id="L0", council="Leeds",
        address=normalise_address("12 Ashfield Road, Leeds, LS6 1AA"),
        expires=dt.date(2025, 12, 13),
    )
    base.update(kw)
    return Licence(**base)


def _match(posterior: float = 0.95) -> MatchScore:
    return MatchScore(licence_id="L0", posterior=posterior, log_odds=0.0, features={})


def test_check_lapsed_licence_fires_at_face_value_without_a_snapshot_date():
    """Every existing caller (no register_snapshot_date) must be entirely
    unaffected - p_breach stays the fixed 0.70 it always was."""
    listing = _listing(listing_id="X", seen=dt.date(2026, 9, 9))
    flags = check_lapsed_licence(listing, _lapsed_licence(), _match())
    assert flags[0].p_breach == pytest.approx(0.70)


def test_check_lapsed_licence_undiscounted_for_a_fresh_register():
    """Register snapshotted the same day the listing was seen - no room
    for an undetected renewal, so no discount applies."""
    listing = _listing(listing_id="X", seen=dt.date(2026, 9, 9))
    flags = check_lapsed_licence(
        listing, _lapsed_licence(), _match(), register_snapshot_date=dt.date(2026, 9, 9),
    )
    assert flags[0].p_breach == pytest.approx(0.70)


def test_check_lapsed_licence_discounted_for_a_stale_register():
    """Real-data finding: a geo-derived match's p_identity can legitimately
    reach 90%+ regardless of register age (identity and data-currency are
    different questions), but p_breach must NOT pass a stale register's
    claim through at face value - a renewal granted after the snapshot
    would not yet appear in it. 377 days stale (this session's real
    Manchester register) must discount p_breach well below its 0.70 face
    value, using the exact same staleness_discount function second_pass_
    stale_flags already uses for absence claims."""
    listing = _listing(listing_id="X", seen=dt.date(2026, 9, 9))
    snapshot = dt.date(2025, 8, 28)  # 377 days before the listing was seen
    days_stale = (listing.seen - snapshot).days
    assert days_stale == 377
    flags = check_lapsed_licence(listing, _lapsed_licence(), _match(), register_snapshot_date=snapshot)
    expected = round(0.70 * staleness_discount(377), 4)
    assert flags[0].p_breach == pytest.approx(expected)
    assert flags[0].p_breach < 0.70
    assert "377 day(s) old" in " ".join(flags[0].evidence)


def test_check_lapsed_licence_ignores_a_licence_issued_after_the_sighting():
    """Real-data finding: with adverts dated by their own sighting, a licence
    issued after the advert was seen (expiring years ahead) failed
    active_on() and was reported as "lapsed". That property was licensed
    soon after - an application was very likely pending, a statutory
    defence - so it must never be flagged. Only a recorded expiry before
    the sighting is a lapse."""
    listing = _listing(listing_id="X", seen=dt.date(2026, 10, 6))
    lic = _lapsed_licence(issued=dt.date(2026, 11, 1), expires=dt.date(2031, 8, 18))
    assert check_lapsed_licence(listing, lic, _match()) == []


def test_check_lapsed_licence_p_identity_unaffected_by_staleness():
    """The whole point: identity confidence (which building/licence this
    is) and the staleness discount (whether the recorded status is still
    current) are different questions, tracked separately, exactly as
    CLAUDE.md invariant 1 already requires for p_identity vs p_breach in
    general - so a 90%+ p_identity is untouched by register age."""
    listing = _listing(listing_id="X", seen=dt.date(2026, 9, 9))
    flags = check_lapsed_licence(
        listing, _lapsed_licence(), _match(0.95), p_identity=0.95,
        register_snapshot_date=dt.date(2025, 8, 28),
    )
    assert flags[0].p_identity == pytest.approx(0.95)


def test_triage_listing_geo_derived_lapsed_licence_discounted_by_register_staleness():
    """End-to-end: triage_listing must thread index.snapshot_date through
    to the geo-derived check_lapsed_licence call, not just the text-based
    one. p_identity is the two-stage chained product (geo confidence times
    the resulting address-match posterior - see check_over_occupancy's own
    docstring), so it need not equal the raw geo p_identity exactly, but it
    must be IDENTICAL regardless of how stale the register is - only
    p_breach should move."""
    def _run(snapshot_date):
        idx = LicenceIndex(snapshot_date=snapshot_date)
        idx.add("L0", normalise_address("12 Ashfield Road, Leeds, LS6 1AA"), snapshot_date=snapshot_date)
        licences = {"L0": _lapsed_licence()}
        listing = _listing(
            listing_id="X", bedrooms=6, tenure=Tenure.ROOM_ONLY,
            address=normalise_address("Ashfield Road, Leeds LS6"),
            seen=dt.date(2026, 9, 9),
        )
        geo_epc = _epc_at("12 Ashfield Road, Leeds, LS6 1AA")
        geo_match = _geo_match(matched=geo_epc, p_identity=0.95, candidate_count=1, nearest_distance_m=5.0)
        result = triage_listing(listing, idx, licences, [], geo_epc_match=geo_match)
        lapsed = [f for f in result.flags if f.kind is FlagKind.LAPSED_LICENCE]
        assert len(lapsed) == 1
        return lapsed[0]

    fresh = _run(dt.date(2026, 9, 9))       # snapshot == seen date, no staleness
    stale = _run(dt.date(2025, 8, 28))      # 377 days stale

    assert fresh.p_identity == pytest.approx(stale.p_identity)  # untouched by staleness
    assert stale.p_breach < fresh.p_breach  # discounted
    assert fresh.p_breach == pytest.approx(0.70)


# --------------------------------------------------------------------------
# Geo-derived licence matching: borrowing a confidently geo-matched EPC
# record's own real address (which has a house number) to re-attempt a
# licence match the listing's number-less text address never could - see
# uprn.py's module docstring and triage_listing's own comment block.
# --------------------------------------------------------------------------

def _epc_at(address: str, **kw) -> EpcRecord:
    base = dict(lmk_key="EPC-GEO", address=normalise_address(address))
    base.update(kw)
    return EpcRecord(**base)


def test_triage_listing_geo_derived_match_fires_over_occupancy():
    """The listing's own text address has no house number (street-only) -
    text-based matching can never clear the 0.5 bar. The geo match's own
    resolved EPC record DOES have one, and a licence exists at exactly
    that address - over_occupancy must fire via the geo-derived route,
    tagged geo_matched, with p_identity as the two-stage chained product."""
    idx = _index("12 Ashfield Road, Leeds, LS6 1AA")  # -> licence "L0"
    licences = {
        "L0": Licence(
            licence_id="L0", council="Leeds",
            address=normalise_address("12 Ashfield Road, Leeds, LS6 1AA"),
            max_persons=4,
        ),
    }
    listing = _listing(
        listing_id="X", bedrooms=6, tenure=Tenure.ROOM_ONLY,
        address=normalise_address("Ashfield Road, Leeds LS6"),  # no number
        max_tenants=6,
    )
    geo_epc = _epc_at("12 Ashfield Road, Leeds, LS6 1AA")
    geo_match = _geo_match(matched=geo_epc, p_identity=0.9, candidate_count=1, nearest_distance_m=5.0)

    result = triage_listing(listing, idx, licences, [], geo_epc_match=geo_match)
    over_occ = [f for f in result.flags if f.kind is FlagKind.OVER_OCCUPANCY]
    assert len(over_occ) == 1
    assert over_occ[0].geo_matched is True
    assert over_occ[0].matched_licence_id == "L0"
    # Chained: geo p_identity (0.9) * the resulting exact-address match
    # posterior (an exact address match should be very high, close to 1).
    assert over_occ[0].p_identity == pytest.approx(0.9 * 1.0, abs=0.05)


def test_triage_listing_geo_derived_match_suppresses_text_based_absence_flags():
    """Confirming a licence via the geo route must suppress the ordinary
    no_licence_* absence flags the same way a text-based confident match
    already does - licensed_match must account for both routes."""
    idx = _index("12 Ashfield Road, Leeds, LS6 1AA")
    licences = {
        "L0": Licence(
            licence_id="L0", council="Leeds",
            address=normalise_address("12 Ashfield Road, Leeds, LS6 1AA"),
        ),
    }
    listing = _listing(
        listing_id="X", bedrooms=6, tenure=Tenure.ROOM_ONLY,
        address=normalise_address("Ashfield Road, Leeds LS6"),
        description="Six bed house share, bills included, pppw.",
    )
    geo_epc = _epc_at("12 Ashfield Road, Leeds, LS6 1AA")
    geo_match = _geo_match(matched=geo_epc, p_identity=0.9, candidate_count=1, nearest_distance_m=5.0)

    result = triage_listing(listing, idx, licences, [], geo_epc_match=geo_match)
    assert not any(f.kind is FlagKind.NO_LICENCE_MANDATORY for f in result.flags)


def test_triage_listing_geo_derived_absence_flag_when_no_licence_at_resolved_address():
    """The geo-resolved address has NO licence anywhere on its street -
    a geo-derived no_licence_mandatory flag must fire, tagged geo_matched,
    with p_identity as the chained product of the geo match's own
    confidence and the resulting absence posterior."""
    idx = _index("99 Other Road, Leeds, LS6 1AA")  # different street entirely
    licences = {
        "L0": Licence(licence_id="L0", council="Leeds",
                       address=normalise_address("99 Other Road, Leeds, LS6 1AA")),
    }
    listing = _listing(
        listing_id="X", bedrooms=6, tenure=Tenure.ROOM_ONLY,
        address=normalise_address("Ashfield Road, Leeds LS6"),
        description="Six bed house share, bills included, pppw.",
    )
    geo_epc = _epc_at("12 Ashfield Road, Leeds, LS6 1AA")
    geo_match = _geo_match(matched=geo_epc, p_identity=0.9, candidate_count=1, nearest_distance_m=5.0)

    result = triage_listing(listing, idx, licences, [], geo_epc_match=geo_match)
    geo_absence_flags = [
        f for f in result.flags if f.kind is FlagKind.NO_LICENCE_MANDATORY and f.geo_matched
    ]
    assert len(geo_absence_flags) == 1
    assert geo_absence_flags[0].p_identity == pytest.approx(0.9, rel=1e-2)  # completeness is applied at calibration, not here


def test_triage_listing_no_geo_derived_flags_without_a_geo_match():
    """Every existing (no geo_epc_match) caller must be entirely
    unaffected - no geo-derived licence matching attempted at all."""
    idx = _index("12 Ashfield Road, Leeds, LS6 1AA")
    licences = {
        "L0": Licence(licence_id="L0", council="Leeds",
                       address=normalise_address("12 Ashfield Road, Leeds, LS6 1AA")),
    }
    listing = _listing(
        listing_id="X", bedrooms=6, tenure=Tenure.ROOM_ONLY,
        address=normalise_address("Ashfield Road, Leeds LS6"),
        description="Six bed house share, bills included, pppw.",
    )
    result = triage_listing(listing, idx, licences, [])
    assert not any(f.geo_matched for f in result.flags)


def test_check_mees_epc_fires_on_f_or_g_band():
    epc = _epc(current_band="F")
    flags = check_mees_epc(_listing_seen(6), epc)
    assert flags
    assert flags[0].kind is FlagKind.MEES_BREACH
    assert flags[0].severity is Severity.STRONG


def test_check_mees_epc_abstains_above_the_floor():
    epc = _epc(current_band="D")
    assert check_mees_epc(_listing_seen(6), epc) == []


def test_check_mees_epc_abstains_without_a_band():
    epc = _epc(current_band=None)
    assert check_mees_epc(_listing_seen(6), epc) == []


def test_check_mees_epc_defeated_by_a_matching_exemption():
    from landlord_radar.exemptions import Exemption
    epc = _epc(current_band="F", uprn="100")
    exemption = Exemption(
        exemption_id="EX1", reference="0102532",
        address=normalise_address("12 Example Road, LS6 1AA"),
        landlord_name=None, registered_date=dt.date(2026, 1, 1),
    )
    flags = check_mees_epc(_listing_seen(6), epc, exempt_uprns={"100": exemption})
    assert flags == []


def test_check_mees_epc_fires_when_exemptions_checked_but_none_found():
    """exempt_uprns={} (checked, empty) must still fire, with evidence
    saying the register WAS checked - distinct from exempt_uprns=None
    (never checked)."""
    epc = _epc(current_band="F", uprn="100")
    flags = check_mees_epc(_listing_seen(6), epc, exempt_uprns={})
    assert flags
    assert "checked" in flags[0].evidence[1].lower()
    assert "not checked" not in flags[0].evidence[1].lower()


def test_check_mees_epc_unaffected_by_an_exemption_on_a_different_uprn():
    from landlord_radar.exemptions import Exemption
    epc = _epc(current_band="F", uprn="100")
    other = Exemption(
        exemption_id="EX1", reference="0102532",
        address=normalise_address("99 Other Road, LS6 1AA"),
        landlord_name=None, registered_date=dt.date(2026, 1, 1),
    )
    flags = check_mees_epc(_listing_seen(6), epc, exempt_uprns={"999": other})
    assert flags


def test_check_mees_street_level_fires_when_every_candidate_is_sub_floor():
    match = _street_match([], bands=["F", "G"])
    flags = check_mees_street_level(_listing_seen(6), match)
    assert flags
    assert flags[0].kind is FlagKind.MEES_BREACH
    assert flags[0].street_level_aggregate is True


def test_check_mees_street_level_abstains_when_one_candidate_is_better():
    """A single better-banded candidate anywhere on the street disproves the
    aggregate claim entirely - it could be the true match."""
    match = _street_match([], bands=["F", "C"])
    assert check_mees_street_level(_listing_seen(6), match) == []


def test_check_mees_street_level_abstains_without_band_data():
    match = _street_match([], bands=[])
    assert check_mees_street_level(_listing_seen(6), match) == []


def test_check_no_epc_fires_when_street_has_zero_epc_records():
    from landlord_radar.linkage import AddressIndex

    idx = AddressIndex()
    idx.add("EPC1", normalise_address("1 Other Road, Leeds, LS6 2BB"))  # covers LS6, not this street
    # "example rd" must be a KNOWN street somewhere (any postcode) for the
    # gazetteer gate not to (correctly) suppress this as an implausible
    # street - added in a different postcode/street pair so it doesn't
    # also satisfy street_records() for the LS6 lookup this test needs
    # to stay empty.
    idx.add("EPC2", normalise_address("1 Example Road, Bristol, BS1 1AA"))
    flags = check_no_epc(_listing_seen(6), None, None, idx)
    assert flags
    assert flags[0].kind is FlagKind.NO_EPC
    assert flags[0].severity is Severity.INFO


def test_check_no_epc_silent_when_a_confident_match_exists():
    from landlord_radar.linkage import AddressIndex

    idx = AddressIndex()
    idx.add("EPC1", normalise_address("1 Other Road, Leeds, LS6 2BB"))
    assert check_no_epc(_listing_seen(6), _epc(), None, idx) == []


def test_check_no_epc_silent_outside_epc_index_coverage():
    """Same hard gate as absence_posterior's no_coverage: a postcode this
    EPC index never loaded data for must not read as "no EPC exists"."""
    from landlord_radar.linkage import AddressIndex

    idx = AddressIndex()
    idx.add("EPC1", normalise_address("1 Other Road, Bristol, BS1 1AA"))  # BS1 only
    assert check_no_epc(_listing_seen(6), None, None, idx) == []  # listing is LS6


def test_check_no_epc_silent_when_street_has_uncertain_candidates():
    """The street has EPC data, just none confidently matched - that looks
    like an address-parse failure, not absence, so this must abstain."""
    from landlord_radar.linkage import AddressIndex

    match = _street_match([4, 5])
    epc_idx = AddressIndex()
    epc_idx.add("EPC1", normalise_address("12 Example Road, Leeds, LS6 1AA"))
    assert check_no_epc(_listing_seen(6), None, match, epc_idx) == []


def test_check_no_epc_silent_with_no_epc_index_at_all():
    assert check_no_epc(_listing_seen(6), None, None, None) == []


def test_check_no_epc_silent_when_street_is_not_in_the_gazetteer():
    """Real-data finding: OpenRent's location field sometimes returns a
    locality name ("Sharston, M22") with no real street at all -
    normalise_address parses it as if it were one, and it will always
    return zero EPC candidates because it was never a real street, not
    because of genuine absence. known_street_keys (built from real EPC
    address data) catches this: a street_key that never appears as a real
    street anywhere in the corpus must not produce a no_epc claim."""
    from landlord_radar.linkage import AddressIndex

    idx = AddressIndex()
    # LS6 is covered and "example rd" is deliberately absent from the
    # gazetteer (only "other rd" was ever indexed) - the listing's own
    # street ("example rd") never appears as a real street anywhere.
    idx.add("EPC1", normalise_address("1 Other Road, Leeds, LS6 2BB"))
    assert check_no_epc(_listing_seen(6), None, None, idx) == []


def test_check_no_epc_fires_when_gazetteer_confirms_a_real_street():
    """Sanity check that the gazetteer gate isn't just silencing
    everything: a genuinely real street (present in the gazetteer via a
    different postcode) still produces a flag when its own postcode has
    zero EPC records."""
    from landlord_radar.linkage import AddressIndex

    idx = AddressIndex()
    idx.add("EPC1", normalise_address("1 Other Road, Leeds, LS6 2BB"))
    idx.add("EPC2", normalise_address("1 Example Road, Bristol, BS1 1AA"))
    flags = check_no_epc(_listing_seen(6), None, None, idx)
    assert flags


def test_triage_listing_produces_no_epc_when_street_covered_but_empty():
    from landlord_radar.linkage import AddressIndex

    idx = LicenceIndex(snapshot_date=SEEN)
    epc_idx = AddressIndex()
    epc_idx.add("EPC1", normalise_address("1 Other Road, Leeds, LS6 2BB"))  # LS6 covered, not this street
    epc_idx.add("EPC2", normalise_address("1 Example Road, Bristol, BS1 1AA"))  # makes "example rd" a known street

    result = triage_listing(_listing_seen(6), idx, {}, [], epc_index=epc_idx)
    no_epc_flags = [f for f in result.flags if f.kind is FlagKind.NO_EPC]
    assert len(no_epc_flags) == 1


# --------------------------------------------------------------------------
# Licensing thresholds
# --------------------------------------------------------------------------

def _listing(**kw) -> Listing:
    base = dict(
        listing_id="X",
        source="t",
        address=normalise_address("23 Example Road, Leeds, LS6 1AA"),
        seen=SEEN,
    )
    base.update(kw)
    return Listing(**base)


DESIG = [
    Designation(
        council="Leeds",
        scheme=SchemeType.ADDITIONAL,
        start=dt.date(2022, 1, 1),
        end=dt.date(2027, 12, 31),
        min_occupants=3,
        min_households=2,
        postcode_outward=("LS6",),
    )
]

LAPSED = [
    Designation(
        council="Leeds",
        scheme=SchemeType.ADDITIONAL,
        start=dt.date(2015, 1, 1),
        end=dt.date(2020, 1, 1),
        min_occupants=3,
        min_households=2,
        postcode_outward=("LS6",),
    )
]


def test_five_bed_share_needs_mandatory_licence():
    reqs = required_licences(
        _listing(bedrooms=5, tenure=Tenure.ROOM_ONLY), DESIG, council="Leeds"
    )
    assert SchemeType.MANDATORY in {r.scheme for r in reqs}


def test_family_let_needs_no_hmo_licence():
    reqs = required_licences(
        _listing(
            bedrooms=6,
            tenure=Tenure.WHOLE_PROPERTY,
            description="Six bedroom family home, not suitable for sharers.",
        ),
        DESIG,
        council="Leeds",
    )
    assert not [r for r in reqs if r.scheme is SchemeType.MANDATORY]


def test_self_contained_flat_is_not_an_hmo():
    reqs = required_licences(
        _listing(bedrooms=6, property_type="Purpose built flat", tenure=Tenure.WHOLE_PROPERTY),
        DESIG,
        council="Leeds",
    )
    assert reqs == []


def test_lapsed_designation_generates_no_requirement():
    """The commonest false-positive source: a designation that has expired."""
    reqs = required_licences(
        _listing(bedrooms=3, tenure=Tenure.ROOM_ONLY), LAPSED, council="Leeds"
    )
    assert not [r for r in reqs if r.scheme is SchemeType.ADDITIONAL]


def test_designation_outside_area_generates_no_requirement():
    outside = _listing(
        bedrooms=4,
        tenure=Tenure.ROOM_ONLY,
        address=normalise_address("23 Example Road, Leeds, LS11 5AA"),
    )
    reqs = required_licences(outside, DESIG, council="Leeds")
    assert not [r for r in reqs if r.scheme is SchemeType.ADDITIONAL]


def test_wards_only_designation_does_not_match_nationally():
    """A designation recorded with only `wards` (no postcode_outward proxy)
    must cover nothing, not everything - see Designation.covers(). Wards
    aren't matchable against a CanonAddress at all yet, so the safe default
    is under- not over-matching."""
    wards_only = Designation(
        council="Somewhere",
        scheme=SchemeType.SELECTIVE,
        start=dt.date(2020, 1, 1),
        end=None,
        wards=("Some Ward",),
    )
    assert not wards_only.covers(normalise_address("1 Any Road, Anytown, ZZ1 1ZZ"))
    assert not wards_only.covers(normalise_address("23 Example Road, Leeds, LS6 1AA"))


def test_wards_only_designation_matches_a_resolved_ward():
    """councils.py (backlog item 3) resolves an address to its ONS admin_
    ward - once that's available, a wards-only designation can finally
    fire; see the previous test for the (still correct) no-resolution
    default this supersedes only when a ward IS supplied."""
    wards_only = Designation(
        council="Somewhere", scheme=SchemeType.SELECTIVE,
        start=dt.date(2020, 1, 1), end=None, wards=("Some Ward",),
    )
    addr = normalise_address("1 Any Road, Anytown, ZZ1 1ZZ")
    assert wards_only.covers(addr, ward="Some Ward")
    assert not wards_only.covers(addr, ward="A Different Ward")


def test_postcode_outward_takes_precedence_over_wards_when_both_are_set():
    """An entry with BOTH fields set (e.g. schemes.yaml's Barking and
    Dagenham selective designation, whose own notes say wards is recorded
    but deliberately not functional there) must keep using postcode_
    outward - adding ward resolution must not silently change already-
    verified behaviour for existing entries."""
    both = Designation(
        council="Somewhere", scheme=SchemeType.SELECTIVE,
        start=dt.date(2020, 1, 1), end=None,
        postcode_outward=("LS6",), wards=("Some Ward",),
    )
    in_outward_wrong_ward = normalise_address("23 Example Road, Leeds, LS6 1AA")
    assert both.covers(in_outward_wrong_ward, ward="A Different Ward")
    outside_outward_right_ward = normalise_address("1 Any Road, Anytown, ZZ1 1ZZ")
    assert not both.covers(outside_outward_right_ward, ward="Some Ward")


def test_borough_wide_designation_with_no_geography_covers_everywhere():
    borough_wide = Designation(
        council="Somewhere", scheme=SchemeType.SELECTIVE, start=dt.date(2020, 1, 1), end=None,
    )
    assert borough_wide.covers(normalise_address("1 Any Road, Anytown, ZZ1 1ZZ"))


_SQUARE = ((((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)),
            ((4.0, 4.0), (6.0, 4.0), (6.0, 6.0), (4.0, 6.0), (4.0, 4.0))),)


def test_point_in_polygons_respects_holes():
    from landlord_radar.licensing import point_in_polygons

    assert point_in_polygons((1.0, 1.0), _SQUARE)
    assert not point_in_polygons((5.0, 5.0), _SQUARE)  # in the hole
    assert not point_in_polygons((11.0, 1.0), _SQUARE)


def test_boundary_designation_needs_a_point_inside():
    d = Designation(
        council="Somewhere", scheme=SchemeType.SELECTIVE, start=dt.date(2020, 1, 1), end=None,
        boundary=_SQUARE,
    )
    addr = normalise_address("1 Any Road, Anytown, ZZ1 1ZZ")
    assert d.covers(addr, point=(1.0, 1.0))
    assert not d.covers(addr, point=(20.0, 20.0))
    # No pin: a boundary designation must not fall back to covering everywhere.
    assert not d.covers(addr)


def test_required_licences_uses_listing_pin_for_boundary_designation():
    d = [Designation(
        council="Somewhere", scheme=SchemeType.SELECTIVE, start=dt.date(2020, 1, 1), end=None,
        boundary=_SQUARE,
    )]
    inside = _listing(listing_id="in", lat=1.0, lng=1.0)
    outside = _listing(listing_id="out", lat=20.0, lng=20.0)
    unpinned = _listing(listing_id="none")
    assert any(r.scheme is SchemeType.SELECTIVE for r in required_licences(inside, d, include_selective=True))
    assert not any(r.scheme is SchemeType.SELECTIVE for r in required_licences(outside, d, include_selective=True))
    assert not any(r.scheme is SchemeType.SELECTIVE for r in required_licences(unpinned, d, include_selective=True))
    assert not any(r.scheme is SchemeType.SELECTIVE for r in required_licences(inside, d))


def test_schemes_yaml_boundaries_load_and_place_known_points():
    from pathlib import Path

    from landlord_radar.licensing import load_designations

    ds = {(d.council, d.scheme): d for d in load_designations(
        Path(__file__).resolve().parent.parent / "data" / "schemes.yaml"
    )}
    addr = normalise_address("1 Any Road")
    notts_additional = ds[("Nottingham", SchemeType.ADDITIONAL)]
    lpool_selective = ds[("Liverpool", SchemeType.SELECTIVE)]
    # Nottingham Market Square is in the city; Beeston (Broxtowe, NG9) is not.
    assert notts_additional.covers(addr, point=(-1.1505, 52.9536))
    assert not notts_additional.covers(addr, point=(-1.2150, 52.9260))
    # Smithdown Road, Wavertree (L15) is in a designated ward; Woolton (L25) is not.
    assert lpool_selective.covers(addr, point=(-2.9380, 53.3960))
    assert not lpool_selective.covers(addr, point=(-2.8670, 53.3740))


def test_required_licences_resolves_a_wards_only_additional_designation():
    wards_only_additional = [
        Designation(
            council="Leeds", scheme=SchemeType.ADDITIONAL,
            start=dt.date(2020, 1, 1), end=None,
            min_occupants=3, min_households=2, wards=("Headingley",),
        )
    ]
    listing = _listing(bedrooms=4, tenure=Tenure.ROOM_ONLY)
    assert not [
        r for r in required_licences(listing, wards_only_additional, council="Leeds")
        if r.scheme is SchemeType.ADDITIONAL
    ]
    resolved = [
        r for r in required_licences(listing, wards_only_additional, council="Leeds", ward="Headingley")
        if r.scheme is SchemeType.ADDITIONAL
    ]
    assert len(resolved) == 1
    assert resolved[0].confidence > 0


def test_household_inference_distinguishes_share_from_family():
    share, c1 = infer_households(
        _listing(bedrooms=5, description="Student house share, bills included, pppw")
    )
    fam, c2 = infer_households(
        _listing(bedrooms=5, description="Family home, no sharers")
    )
    assert share == 5 and c1 > 0.8
    assert fam == 1 and c2 > 0.8


def test_bedrooms_alone_do_not_establish_a_requirement():
    reqs = required_licences(
        _listing(bedrooms=6, tenure=Tenure.UNKNOWN, description="Six bedroom property."),
        DESIG,
        council="Leeds",
    )
    assert reqs == [], "an advert with no sharing signal must not be flagged"


# --------------------------------------------------------------------------
# Text rules
# --------------------------------------------------------------------------

def test_prohibited_fee_detected():
    flags = check_prohibited_fees(_listing(description="Admin fee of £150 applies."))
    assert len(flags) == 1


def test_no_fees_wording_does_not_fire():
    assert check_prohibited_fees(_listing(description="No admin fees charged.")) == []
    assert check_prohibited_fees(_listing(description="Fee-free application.")) == []


def test_deposit_cap_arithmetic():
    over = check_deposit_cap(_listing(rent_pcm=1000, deposit=1500))
    assert len(over) == 1
    assert "weeks" in over[0].evidence[0]
    assert check_deposit_cap(_listing(rent_pcm=1000, deposit=1150)) == []


def test_deposit_cap_uses_six_weeks_above_fifty_thousand():
    """Annual rent of £54,000 gets a six-week cap, not five."""
    assert check_deposit_cap(_listing(rent_pcm=4500, deposit=6100)) == []
    assert len(check_deposit_cap(_listing(rent_pcm=4500, deposit=6900))) == 1


def test_holding_deposit_cap():
    flags = check_holding_deposit(
        _listing(rent_pcm=1000, description="Holding deposit of £500 required.")
    )
    assert len(flags) == 1
    assert check_holding_deposit(
        _listing(rent_pcm=1000, description="Holding deposit of £200 required.")
    ) == []


def test_text_rules_have_full_identity_confidence():
    """Advert-only breaches carry no identification risk."""
    flags = run_text_rules(
        _listing(rent_pcm=1000, deposit=1600, description="Admin fee £100. No DSS.")
    )
    assert flags
    assert all(f.p_identity == 1.0 for f in flags)
    assert all(f.statute for f in flags)


# --------------------------------------------------------------------------
# Ingest: column inference against real-shaped registers.
#
# These patterns were found by running load_register against real council
# HMO registers (not checked in here, per the no-real-fixtures rule): a
# constant-valued "Licence" column that out-scores the true reference column
# on header text alone, and blank Excel cells that pandas returns as NaN.
# --------------------------------------------------------------------------

def test_repeated_category_column_is_rejected_as_licence_id():
    """A column headed 'Licence' holding the same value on every row must not
    win the licence_id slot merely because 'licence' is in its header - the
    real reference number is what makes a column an identifier."""
    df = pd.DataFrame(
        {
            "Address": [f"{n} Example Road, Leeds LS6 1AA" for n in range(1, 5)],
            "Licence": ["HMO Licence"] * 4,
            "Licence: Licence Name": [f"LC202501-00000{n}" for n in range(1, 5)],
        }
    )
    mapping = infer_columns(df)
    assert mapping.mapping["licence_id"] == "Licence: Licence Name"


def test_free_text_columns_do_not_win_scheme_or_status():
    """'Description of Shared Amenities' and a combined
    commencement/duration column must not be mistaken for scheme or status,
    which have no real column here."""
    df = pd.DataFrame(
        {
            "Property address": ["1 Example Road, Leeds LS6 1AA"],
            "Licence Ref.": ["HMO/2024/001"],
            "Description of Shared Amenities": ["1:5 amenity ratio for kitchen and bathroom"],
            "Commencement date of licence & duration of licence": [
                "14th November 2024 - 13th November 2029 - 5 years"
            ],
        }
    )
    mapping = infer_columns(df)
    assert "scheme" not in mapping.mapping
    assert "status" not in mapping.mapping


def test_blank_excel_cells_do_not_become_the_literal_string_nan(tmp_path):
    """pandas represents a blank Excel cell as float NaN even under
    dtype=str; str(nan) == 'nan', which used to leak into optional text
    fields as a bogus non-empty value."""
    df = pd.DataFrame(
        {
            "Premises Address": ["1 Example Road, Leeds LS6 1AA", "2 Example Road, Leeds LS6 1AA"],
            "Licence Ref.": ["HMO/2024/001", "HMO/2024/002"],
            "Licence Holder": ["A Landlord", None],
            "Licence Status": ["Licensed", None],
        }
    )
    path = tmp_path / "register.xlsx"
    df.to_excel(path, index=False)

    load = load_register(path, council="Leeds", snapshot_date=dt.date(2026, 9, 1))
    holders = {lic.address.primary_number: lic.licence_holder for lic in load.licences}
    statuses = {lic.address.primary_number: lic.status for lic in load.licences}
    assert holders[1] == "A Landlord"
    assert holders[2] is None
    assert statuses[2] is None


def test_home_sharing_evidence_propagates_across_whole_property_and_room_adverts():
    street_addr = normalise_address("Example Road, Leeds LS6")
    room_ad = _listing(
        listing_id="R1", bedrooms=5, tenure=Tenure.ROOM_ONLY, address=street_addr,
        agent="Alice A.", property_type="House", description="Double room to let in shared house.",
    )
    whole_ad = _listing(
        listing_id="W1", bedrooms=5, tenure=Tenure.WHOLE_PROPERTY, address=street_addr,
        agent="Alice A.", property_type="House", description="Spacious five bedroom terraced house.",
    )
    family_ad = _listing(
        listing_id="F1", bedrooms=5, tenure=Tenure.WHOLE_PROPERTY, address=street_addr,
        agent="Alice A.", property_type="House", description="Large house, family only, no sharers.",
    )
    anon_ad = _listing(
        listing_id="A1", bedrooms=5, tenure=Tenure.WHOLE_PROPERTY, address=street_addr,
        agent=None, agent_phone=None, property_type="House", description="Five bedroom house.",
    )
    sharing = build_home_sharing_evidence([room_ad, whole_ad, family_ad, anon_ad])
    assert sharing["W1"] == ("R1", 0.92)
    assert "R1" not in sharing
    assert "A1" not in sharing  # never merges without an advertiser key

    reqs_whole = required_licences(whole_ad, [], sibling_sharing=sharing.get("W1"))
    assert [r.scheme for r in reqs_whole] == [SchemeType.MANDATORY]
    assert "Sibling advert R1" in reqs_whole[0].reason

    reqs_family = required_licences(family_ad, [], sibling_sharing=sharing.get("F1"))
    assert reqs_family == []  # family-only exclusion still holds


def test_room_adverts_months_before_a_whole_house_let_do_not_make_it_shared():
    street_addr = normalise_address("Example Road, Leeds LS6")
    kw = dict(bedrooms=5, address=street_addr, agent="Alice A.", property_type="House")
    old_room = _listing(listing_id="R1", tenure=Tenure.ROOM_ONLY, seen=dt.date(2026, 3, 1),
                        description="Double room to let in shared house.", **kw)
    whole = _listing(listing_id="W1", tenure=Tenure.WHOLE_PROPERTY, seen=dt.date(2026, 11, 1),
                     description="Spacious five bedroom terraced house.", **kw)
    first = {"R1": dt.date(2026, 2, 1), "W1": dt.date(2026, 10, 20)}
    assert build_home_sharing_evidence([old_room, whole], first) == {}
    # Live together (or within a month of each other): one shared house.
    near_room = _listing(listing_id="R2", tenure=Tenure.ROOM_ONLY, seen=dt.date(2026, 9, 25),
                         description="Double room to let in shared house.", **kw)
    first["R2"] = dt.date(2026, 9, 1)
    assert build_home_sharing_evidence([old_room, near_room, whole], first)["W1"] == ("R2", 0.92)


def test_triage_uses_first_seen_when_advert_spans_register_snapshot():
    snap = dt.date(2026, 10, 26)
    idx = LicenceIndex()
    idx.add("L0", normalise_address("10 Other Road, Birmingham, B15 1AA"), snapshot_date=snap)
    addr = normalise_address("Example Road, Birmingham B15")
    live_long = _listing(
        listing_id="L_SPAN", bedrooms=6, tenure=Tenure.ROOM_ONLY, address=addr,
        seen=dt.date(2026, 11, 23), description="6 bed house share.",
    )
    res_default = triage_listing(live_long, idx, {}, [])
    assert res_default.absence.stale is True
    assert not any(f.kind is FlagKind.NO_LICENCE_MANDATORY for f in res_default.flags)

    res_first = triage_listing(live_long, idx, {}, [], first_seen=dt.date(2026, 10, 18))
    assert res_first.absence.stale is False
    mand = [f for f in res_first.flags if f.kind is FlagKind.NO_LICENCE_MANDATORY]
    assert len(mand) == 1 and "2026-10-18" in mand[0].evidence[1]

    # Invariant 5: an advert genuinely first posted after the snapshot remains gated
    res_post = triage_listing(live_long, idx, {}, [], first_seen=dt.date(2026, 10, 27))
    assert res_post.absence.stale is True
    assert not any(f.kind is FlagKind.NO_LICENCE_MANDATORY for f in res_post.flags)


def test_required_licences_excludes_selective_for_non_hmo_and_hmo_s79():
    sel_desig = [
        Designation(
            council="Liverpool",
            scheme=SchemeType.SELECTIVE,
            start=dt.date(2022, 4, 1),
            end=dt.date(2027, 3, 31),
            postcode_outward=("L13",),
        )
    ]
    addr = normalise_address("70 Brookland Road West, Liverpool, L13 3BQ")
    single_flat = _listing(
        listing_id="FLAT1", bedrooms=1, tenure=Tenure.WHOLE_PROPERTY,
        property_type="Purpose built flat", address=addr,
    )
    hmo_six = _listing(
        listing_id="HMO6", bedrooms=6, tenure=Tenure.ROOM_ONLY,
        property_type="House", address=addr,
    )
    # Default focuses strictly on Part 2 HMOs: never emits Selective Licensing.
    assert required_licences(single_flat, sel_desig) == []
    assert [r.scheme for r in required_licences(hmo_six, sel_desig)] == [SchemeType.MANDATORY]

    # Even with include_selective=True, Housing Act 2004 s.79(2)(a) excludes Part 2 HMOs
    # from Part 3 Selective Licensing, while non-HMOs get SELECTIVE.
    assert [r.scheme for r in required_licences(single_flat, sel_desig, include_selective=True)] == [SchemeType.SELECTIVE]
    assert [r.scheme for r in required_licences(hmo_six, sel_desig, include_selective=True)] == [SchemeType.MANDATORY]


def test_selective_licence_does_not_mask_unlicensed_mandatory_hmo():
    snap = dt.date(2026, 11, 17)
    addr = normalise_address("70 Brookland Road West, Liverpool, L13 3BQ")
    sel_lic = Licence(
        licence_id="97686",
        council="Liverpool",
        address=addr,
        scheme=SchemeType.SELECTIVE,
        issued=dt.date(2023, 8, 7),
        expires=dt.date(2028, 8, 6),
        status="Licence Granted - In Force",
    )
    idx = LicenceIndex()
    idx.add("Liverpool:97686", addr, snapshot_date=snap)
    licences = {"Liverpool:97686": sel_lic}

    hmo_ad = _listing(
        listing_id="openrent-999", bedrooms=6, tenure=Tenure.ROOM_ONLY,
        address=addr, seen=dt.date(2026, 11, 10),
        description="Double room in 6-bed shared house.",
    )
    res = triage_listing(hmo_ad, idx, licences, [])
    mand = [f for f in res.flags if f.kind is FlagKind.NO_LICENCE_MANDATORY]
    assert len(mand) == 1
    assert mand[0].severity is Severity.STRONG
    assert any("Part 3 Selective Licence, which does not cover a Part 2 HMO" in ev for ev in mand[0].evidence)


def test_a_selective_licence_on_the_street_is_a_home_that_could_make_the_let_legal():
    """A home holding only a selective licence, let to sharers, holds the wrong licence
    rather than none: a street with one isn't a street where no home could be licensed
    (6 Dec 2026; this test asserted the opposite before)."""
    from landlord_radar.street_identity import street_alternatives
    from landlord_radar.triage import StreetBuildingProfile

    addr = normalise_address("Brookland Road West, Liverpool, L13")
    listing = _listing(listing_id="H1", bedrooms=6, tenure=Tenure.ROOM_ONLY, address=addr)
    flag = Flag(
        listing_id="H1",
        kind=FlagKind.NO_LICENCE_MANDATORY,
        p_identity=0.8,
        p_breach=0.92,
        severity=Severity.REVIEW,
        evidence=["test"],
        statute="Housing Act 2004 s.61",
    )
    sel_only_bldg = StreetBuildingProfile(
        door_id="70", has_selective=True, has_any_licence=True, n_licences=1,
    )
    hmo_bldg = StreetBuildingProfile(
        door_id="72", has_mandatory=True, has_any_licence=True, n_licences=1,
    )
    assert flag.kind.value == "no_licence_mandatory"
    unlicensed_bldg = StreetBuildingProfile(door_id="74")
    assert street_alternatives([sel_only_bldg], [flag.kind.value], listing.bedrooms)[1] == ["70"]
    assert street_alternatives([hmo_bldg], [flag.kind.value], listing.bedrooms)[1] == ["72"]
    assert street_alternatives([unlicensed_bldg], [flag.kind.value], listing.bedrooms)[1] == []


def test_mees_applies_only_where_an_epc_is_required_and_valid():
    """Not an exemption: whether the MEES rules apply at all. A room let on its own needs
    no EPC; an advert saying "EPC not required" says so; an EPC over ten years old has
    expired and a new letting needs a new one."""
    from landlord_radar.text_rules import mees_applies

    whole = _listing(listing_id="W", bedrooms=3, tenure=Tenure.WHOLE_PROPERTY, description="Three bed house.")
    assert mees_applies(whole)[0]
    assert not mees_applies(_listing(listing_id="R", bedrooms=5, tenure=Tenure.ROOM_ONLY))[0]
    assert not mees_applies(_listing(listing_id="N", bedrooms=3, tenure=Tenure.WHOLE_PROPERTY,
                                     description="Features: EPC Not Required: Shared Accommodation"))[0]
    old = whole.seen - dt.timedelta(days=11 * 365)
    assert not mees_applies(whole, old)[0] and mees_applies(whole, whole.seen - dt.timedelta(days=3 * 365))[0]


def test_street_count_counts_homes_live_at_the_same_time():
    """One licence on the street and two HMO adverts months apart: one home at a time,
    so no shortfall. Live together, one of them must be unlicensed."""
    idx = _index("1 Example Road, Leeds, LS6 1AA")
    street_addr = normalise_address("Example Road, Leeds LS6")
    a = _listing(listing_id="A", bedrooms=5, tenure=Tenure.ROOM_ONLY, address=street_addr, agent="Ann B.",
                 description="Five bed house share, bills included, pppw.", seen=dt.date(2026, 3, 1))
    b = _listing(listing_id="B", bedrooms=6, tenure=Tenure.ROOM_ONLY, address=street_addr, agent="Carl D.",
                 description="Six bed house share, bills included, pppw.", seen=dt.date(2026, 9, 1))
    first = {"A": dt.date(2026, 2, 1), "B": dt.date(2026, 8, 1)}
    assert street_level_discrepancy_flags([a, b], idx, [], first_seen_by_id=first) == []
    first_overlap = {"A": dt.date(2026, 2, 1), "B": dt.date(2026, 2, 15)}
    assert street_level_discrepancy_flags([a, b], idx, [], first_seen_by_id=first_overlap)


def test_a_five_bed_room_let_counts_five_occupants_once_let():
    """Invariant 3: the advertised room is empty when seen, but the finding is about the
    home as the advert means to fill it."""
    from landlord_radar.licensing import required_licences

    listing = _listing(bedrooms=5, tenure=Tenure.ROOM_ONLY, description="Room in a shared house, rent per room")
    assert any(r.scheme is SchemeType.MANDATORY and r.required for r in required_licences(listing, [], council=None))
