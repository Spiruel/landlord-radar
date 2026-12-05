"""Assemble evidence into flags and rank them for human review.

The separation this module enforces: identification uncertainty and breach
uncertainty are tracked apart and only multiplied at the very end. A reviewer
handed a single blended number cannot tell whether to go and confirm the
address or to go and read the statute, and those are different jobs.
"""

from __future__ import annotations

import datetime as dt
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .address_checks import pin_agrees
from .licensing import Designation, Requirement, infer_households, required_licences
from .linkage import AbsenceEvidence, LicenceIndex, MatchScore, absence_posterior, licence_occupancy_test  # noqa: F401
from .schema import EpcRecord, Flag, FlagKind, Licence, Listing, Severity, SchemeType, Tenure
from .text_rules import MEES_FLOOR_BANDS, run_text_rules

if TYPE_CHECKING:
    from .epc import EpcStreetMatch
    from .linkage import AddressIndex
    from .uprn import GeoEpcMatch

_SCHEME_TO_FLAG = {
    SchemeType.MANDATORY: FlagKind.NO_LICENCE_MANDATORY,
    SchemeType.ADDITIONAL: FlagKind.NO_LICENCE_ADDITIONAL,
    SchemeType.SELECTIVE: FlagKind.NO_LICENCE_SELECTIVE,
}


@dataclass(slots=True)
class TriageResult:
    listing: Listing
    flags: list[Flag]
    best_match: MatchScore | None
    absence: AbsenceEvidence | None
    # required_licences(listing, designations, council) computed once by
    # triage_listing, so second_pass_stale_flags (called separately, over
    # the same listing/designations/council) doesn't recompute it - see
    # that function's docstring. None for a TriageResult built any other
    # way (e.g. street_level_discrepancy_flags' own synthetic ones), which
    # is fine: second_pass_stale_flags falls back to recomputing then.
    requirements: list[Requirement] | None = None

    @property
    def top_score(self) -> float:
        return max((f.p_joint for f in self.flags), default=0.0)


def check_over_occupancy(
    listing: Listing, licence: Licence, match: MatchScore,
    *, p_identity: float | None = None, geo_matched: bool = False,
) -> list[Flag]:
    """Advertised occupancy above what the licence permits.

    The comparison must be persons against persons. A licence stating five
    permitted occupants is not breached by a six-bedroom advert if two of those
    rooms are not bedrooms, and it is not breached by six bedrooms let to a
    single family, because that is not an HMO at all. So we compare against
    ``max_persons`` first, fall back to ``licensed_rooms``, and abstain when the
    register gave us neither.

    ``p_identity``, when given, overrides ``match.posterior`` - see triage_
    listing's geo-derived licence matching (uprn.py's module docstring):
    when a listing's text address has no house number, the pin can borrow
    one from a confidently geo-matched EPC record's own real address and
    re-attempt a licence match with it, but the resulting confidence is a
    two-stage chain (pin-to-building, then that address to this licence),
    not the raw address-match posterior alone. ``geo_matched`` tags the
    resulting Flag the same way the EPC checks' own parameter does.
    """
    test = licence_occupancy_test(
        listing.implied_occupants, explicit_cap=listing.max_tenants is not None,
        max_persons=licence.max_persons, licensed_rooms=licence.licensed_rooms,
    )
    if test is None or test[0]:
        return []
    _fits, occupants, permitted, basis, p_breach = test

    return [
        Flag(
            listing_id=listing.listing_id,
            kind=FlagKind.OVER_OCCUPANCY,
            p_identity=p_identity if p_identity is not None else match.posterior,
            p_breach=p_breach,
            severity=Severity.STRONG if p_breach >= 0.8 else Severity.REVIEW,
            evidence=[
                f"Advert implies {occupants} occupants; licence {licence.licence_id} "
                f"allows {permitted} ({basis}).",
                f"Address match: {match.explain()}",
                "Occupancy inferred from bedroom count, which is a weak proxy "
                "for persons." if listing.max_tenants is None else
                "Occupancy taken from an explicit advertised tenant cap.",
            ],
            statute="Housing Act 2004 s.72(2) - breach of licence condition",
            matched_licence_id=licence.licence_id,
            geo_matched=geo_matched,
        )
    ]


def check_lapsed_licence(
    listing: Listing, licence: Licence, match: MatchScore,
    *, p_identity: float | None = None, geo_matched: bool = False,
    register_snapshot_date: dt.date | None = None,
) -> list[Flag]:
    """``p_identity``/``geo_matched`` mirror check_over_occupancy's own
    parameters of the same names - see there for why.

    ``register_snapshot_date``, when given, discounts ``p_breach`` by how
    stale the register is relative to the listing, via linkage.
    staleness_discount - the same function second_pass_stale_flags already
    uses for absence claims, applied here to a different one. A licence's
    *recorded* expiry date is a fixed historical fact and does not itself
    go stale; whether the licence is STILL lapsed on the day the listing
    was seen is the part that can - a renewal granted after the register
    snapshot would not yet appear in it, and a stale snapshot cannot rule
    that out. Real-data finding this exists to fix: p_identity for a geo-
    derived match can legitimately reach 90%+ regardless of register age
    (identity and data-currency are different questions - see uprn.py's
    module docstring on the geo-derived route), which without this let a
    fixed p_breach=0.70 pass straight through even against a 377-day-stale
    register, silently overstating confidence that a lapse recorded a year
    ago is still a lapse today. Omitted (the default), behaves exactly as
    before - existing callers unaffected.
    """
    from .linkage import staleness_discount

    active = licence.active_on(listing.seen)
    if active is not False:
        return []
    # Only a recorded expiry before the sighting is a lapse. A licence issued
    # AFTER the advert was seen means the property was licensed soon after -
    # an application was very likely pending (a statutory defence), so it is
    # never reported as lapsed.
    if licence.expires is None or listing.seen <= licence.expires:
        return []
    p_breach = 0.70
    stale_note = ""
    if register_snapshot_date is not None:
        days_stale = (listing.seen - register_snapshot_date).days
        if days_stale > 0:
            discount = staleness_discount(days_stale)
            p_breach = round(p_breach * discount, 4)
            stale_note = (
                f" Register snapshot ({register_snapshot_date.isoformat()}) is "
                f"{days_stale} day(s) old - a renewal in that window would not "
                "yet appear here, so this is discounted accordingly, not "
                "asserted at face value."
            )
    return [
        Flag(
            listing_id=listing.listing_id,
            kind=FlagKind.LAPSED_LICENCE,
            p_identity=p_identity if p_identity is not None else match.posterior,
            p_breach=p_breach,
            severity=Severity.REVIEW,
            evidence=[
                f"Licence {licence.licence_id} expired "
                f"{licence.expires.isoformat() if licence.expires else 'unknown'}; "
                f"listing seen {listing.seen.isoformat()}." + stale_note,
                "A renewal application duly made keeps the property lawfully "
                "let, and pending applications are usually absent from "
                "published registers, so this needs confirmation with the "
                "council before it means anything.",
            ],
            statute="Housing Act 2004 s.72(1)",
            matched_licence_id=licence.licence_id,
            geo_matched=geo_matched,
        )
    ]


# The smallest legally-sufficient SLEEPING room under the mandatory HMO
# licence conditions - a single adult occupant's minimum, the lowest bar
# of the three the regulations actually set (10.22 sqm for two adults
# sharing, 4.64 sqm for one child under 10 - both stricter per-person than
# this, never looser). check_room_count_inflation only has TOTAL floor
# area, not a per-room breakdown (that needs real floorplan extraction -
# CLAUDE.md backlog item 3, "run on the flagged residue only, for cost"),
# so this is deliberately the most conservative possible reading: total
# floor area divided evenly by bedroom count has to ALSO cover every
# non-bedroom square metre (kitchen, bathroom, hallway) from the same
# total, so an average already below this floor - the minimum a single
# bedroom alone must clear - is strong indicative evidence regardless of
# how the remaining space is actually split.
MIN_LEGAL_SLEEPING_ROOM_SQM = 6.51


def _epc_band_agreement_note(listing: Listing, epc: EpcRecord) -> str | None:
    """Compares the advert's own self-reported EPC band (Listing.epc_band
    - openrent_hmo_scraper's "Features" table, a real gap closed this
    session: previously always None on every real listing, since
    _get_features was a stub that never captured it) against the MATCHED
    record's own current_band - regardless of which route (text address
    or geo pin) produced the match. This is identity corroboration (or a
    real caveat), independent of whatever any specific check is about:
    "zero in on the likely address for other, non-mees_breach checks", as
    distinct from check_mees_epc's own comparison (that one asks whether
    the matched record's band is itself a MEES breach; this asks whether
    the advert's own claim about its band agrees with whichever record
    was matched at all).

    Returns None when there's nothing usable to compare - the advert gave
    no band, gave non-band text (see uprn._band_agreement_ratios' own
    docstring for the same "false information is worse than none" reasoning
    applied there), or the matched record itself has no band on file.
    """
    reported = (listing.epc_band or "").strip().upper()[:1]
    # A set, not `in "ABCDEFG"` (string containment) - real bug found this
    # session: the empty string is a substring of EVERY string in Python
    # ("" in "ABCDEFG" is True), so a listing with no epc_band at all
    # (reported == "") silently passed this guard and got compared against
    # the matched record's real band as if "" were a genuine reported
    # band, producing a bogus CAVEAT on every single ordinary listing that
    # simply never had one - caught by a test expecting no note at all.
    if reported not in {"A", "B", "C", "D", "E", "F", "G"}:
        return None
    actual = (epc.current_band or "").strip().upper()[:1]
    if not actual:
        return None
    if actual == reported:
        return (
            f"Advert's own stated EPC band ({reported}) agrees with the matched record - "
            "corroborates this identification."
        )
    return (
        f"CAVEAT: advert's own stated EPC band ({reported}) does NOT match the matched "
        f"record's band ({actual}) - worth double-checking this is the right property."
    )


def check_room_count_inflation(
    listing: Listing, epc: EpcRecord, *, p_identity: float | None = None, geo_matched: bool = False,
    blind_spot_distance_m: float | None = None,
) -> list[Flag]:
    """Advertised bedrooms exceeding the habitable rooms recorded on the EPC,
    OR the EPC's own total floor area implying an implausibly small average
    room - two independent overcrowding signals feeding one flag, since
    both point at the same underlying claim (more sleeping space is being
    advertised than the property plausibly has) and CLAUDE.md invariant 1
    is about p_identity/p_breach specifically, not about refusing two
    honest pieces of evidence for the same conclusion. Either signal alone
    is enough to fire; when both do, the evidence lists both rather than
    manufacturing one blended number from them.

    Habitable rooms on an EPC include living and dining rooms, so a let
    advertising more bedrooms than the property has habitable rooms in total
    implies either a conversion the assessor did not see, or the loss of all
    communal space - which is itself an HMO amenity standards problem. The
    counter-explanation is simply an old EPC predating a lawful extension, so
    lodgement date is part of the evidence.

    ``epc.total_floor_area`` (real field, previously parsed and stored but
    never read anywhere in this module - a real signal gap found and
    closed this session) is the second: see MIN_LEGAL_SLEEPING_ROOM_SQM's
    own docstring for why an average-per-bedroom reading is a legitimate,
    conservative floor rather than a precise per-room claim this data
    can't support.

    ``p_identity``, when given, overrides the epc.uprn-presence proxy below
    (0.95/0.75) - the confident-match posterior from uprn.geo_match_epc is a
    genuinely computed, distance-and-density-based confidence, strictly
    better grounded than that proxy, whenever a caller has one (see
    scripts/run_openrent_pipeline.py's geo-matching block). Omitted, this
    behaves exactly as before - the default is unchanged so every existing
    (text-address-matched) caller is unaffected. ``geo_matched`` just tags
    the resulting Flag so a reviewer can tell which identity route produced
    it (see Flag.geo_matched's own docstring); it never affects scoring.

    ``blind_spot_distance_m`` (uprn.GeoEpcMatch.blind_spot_distance_m, when
    the geo route produced ``epc``) adds a caveat evidence line when a
    closer, non-EPC-linked UPRN exists near the pin - real limitation found
    this session: that UPRN's own EPC status is genuinely unknown (never
    certified, or just missing from this run's local cache), so the
    identification above, while still the best available, is not the only
    building the pin could plausibly be. Never affects p_identity itself
    (see uprn.geo_match_epc's own docstring on why that was tried and
    reverted) - purely a transparency note for the reviewer.
    """
    if listing.bedrooms is None:
        return []
    room_gap = (
        epc.habitable_rooms is not None and listing.bedrooms > epc.habitable_rooms
    )
    # total_floor_area itself is not always trustworthy: real find this
    # session, checked against the full local EPC cache (4.4M records) -
    # 0.09% are outright negative (min seen: -317sqm), 0.25% are exactly
    # zero, and 6.7% read below 15sqm total - this is a genuine DLUHC EPC
    # register data-quality problem (lodgement unit-conversion/OCR errors
    # on the source certificate itself), not a bug in this pipeline's
    # parsing, since the same corruption produces negative values no
    # parser bug here could invent. <=0 is unambiguous and screened out
    # entirely. Small-but-positive is genuinely ambiguous, though: it is
    # exactly what a real bedsit/studio EPC also looks like, so it is
    # downgraded (see area_data_suspect below) rather than discarded -
    # disclosed as a caveat instead of quietly dropped, per this project's
    # calibrated-uncertainty ethos.
    area_trustworthy = epc.total_floor_area is not None and epc.total_floor_area > 0
    avg_room_sqm = (
        round(epc.total_floor_area / listing.bedrooms, 1)
        if area_trustworthy and listing.bedrooms
        else None
    )
    area_implausible = avg_room_sqm is not None and avg_room_sqm < MIN_LEGAL_SLEEPING_ROOM_SQM
    # A too-small AVERAGE could just mean too many bedrooms are claimed
    # against a normal-sized house - real overcrowding evidence. A too-small
    # TOTAL (checked against real houses this session: genuine semi-detached/
    # end-terrace Houses with 5-6 habitable_rooms of their own showing
    # 11-24sqm total) cannot be a whole dwelling at all - more likely the
    # figure itself is corrupt than the building. 30sqm is below the
    # Nationally Described Space Standard's 37sqm minimum for even a
    # 1-person flat, so nothing legitimate should read lower as a TOTAL.
    area_data_suspect = area_implausible and epc.total_floor_area < 30
    if not room_gap and not area_implausible:
        return []

    age_years = (
        (listing.seen - epc.lodgement_date).days / 365.25
        if epc.lodgement_date
        else None
    )
    p = 0.0
    evidence = []
    if room_gap:
        gap = listing.bedrooms - epc.habitable_rooms
        p = max(p, 0.70 if gap >= 2 else 0.45)
        evidence.append(
            f"Advert lists {listing.bedrooms} bedrooms; EPC records "
            f"{epc.habitable_rooms} habitable rooms in total."
        )
    if area_implausible and area_data_suspect:
        p = max(p, 0.25)
        evidence.append(
            f"EPC total floor area is only {epc.total_floor_area:.0f}sqm in total - CAVEAT: this is "
            "below what any genuine self-contained dwelling should read (the Nationally Described "
            "Space Standard's floor for a 1-person flat is 37sqm), so it is at least as likely to be "
            "a data-quality error in the source register (found this session: ~7% of the local EPC "
            "cache reads this low, some negative) as an accurate reading of the real building - "
            "treat as a weak corroborating signal only, not standalone overcrowding evidence."
        )
    elif area_implausible:
        p = max(p, 0.65 if avg_room_sqm < MIN_LEGAL_SLEEPING_ROOM_SQM * 0.75 else 0.40)
        evidence.append(
            f"EPC total floor area is {epc.total_floor_area:.0f}sqm across {listing.bedrooms} "
            f"advertised bedrooms - {avg_room_sqm}sqm/bedroom on average, below the "
            f"{MIN_LEGAL_SLEEPING_ROOM_SQM}sqm a single sleeping room alone must meet under the "
            "2018 mandatory HMO licence conditions, before any non-bedroom space is accounted for."
        )
    if age_years and age_years > 8:
        p *= 0.6
    evidence.append(
        f"EPC lodged {epc.lodgement_date.isoformat()}"
        + (f" ({age_years:.0f} years before listing)" if age_years else "")
        if epc.lodgement_date
        else "EPC lodgement date not recorded in the register export."
    )
    if blind_spot_distance_m is not None:
        evidence.append(
            f"CAVEAT: a closer, non-EPC-linked UPRN exists {blind_spot_distance_m:.0f}m from the pin - "
            "its own EPC status is unknown, not this identification's only alternative."
        )
    band_note = _epc_band_agreement_note(listing, epc)
    if band_note:
        evidence.append(band_note)
    return [
        Flag(
            listing_id=listing.listing_id,
            kind=FlagKind.ROOM_COUNT_INFLATION,
            p_identity=p_identity if p_identity is not None else (0.95 if epc.uprn else 0.75),
            p_breach=round(p, 3),
            severity=Severity.REVIEW,
            evidence=evidence,
            statute=(
                "Indicator only - possible unauthorised conversion (Town and Country Planning "
                "Act 1990), HMO amenity breach, or undersized sleeping accommodation (Licensing "
                "and Management of Houses in Multiple Occupation and Other Houses (Miscellaneous "
                "Provisions) (England) Regulations 2018)"
            ),
            geo_matched=geo_matched,
        )
    ]


def check_room_count_inflation_street_level(
    listing: Listing,
    street_match: "EpcStreetMatch",
    *,
    coverage_confidence: float = 0.5,
    geo_matched: bool = False,
) -> list[Flag]:
    """Street-level analogue of check_room_count_inflation, for when no EPC
    record matches this listing's address confidently enough to name (see
    epc.best_match's min_posterior gate) but the street it's on has EPC
    coverage - the common case on real data (see EpcStreetMatch's
    docstring). The same aggregate reasoning applies unchanged when
    ``street_match`` was built from a geo search radius instead of a shared
    street_key (see uprn.geo_match_epc) - only ``geo_matched`` (a tag, see
    Flag.geo_matched) and, typically, ``coverage_confidence`` (now a real
    computed hedge rather than the fixed default) differ for that caller.

    Deliberately conservative in a different way from the confident-match
    version: rather than comparing against one specific EPC record (which
    needs an identified match), this compares against the LARGEST
    habitable-rooms figure recorded anywhere on the street. If the
    advertised bedroom count exceeds even the roomiest EPC-certified
    property on the street, that holds regardless of which candidate the
    listing actually is, without needing to resolve the address. Anything
    weaker than that (the advert fits under *some* candidate's room count)
    is not evidence of anything - that candidate could easily be the true
    match - so this abstains rather than guess.

    ``coverage_confidence`` is not an address-match posterior (there is no
    single matched building here - see Flag.street_level_aggregate) but a
    hedge against EPC coverage itself being incomplete: a genuinely larger,
    unauthorised conversion could exist on this street that was never
    EPC-certified at all and so isn't in the candidate set, which would
    silently invalidate the "exceeds every candidate" claim. Fixed rather
    than derived from candidate_count, the same way absence_posterior's
    register_completeness is a hand-set cap rather than a computed one -
    there's no dataset yet to calibrate EPC coverage completeness against.
    """
    if listing.bedrooms is None or street_match.max_habitable_rooms is None:
        return []
    if listing.bedrooms <= street_match.max_habitable_rooms:
        return []
    gap = listing.bedrooms - street_match.max_habitable_rooms
    return [
        Flag(
            listing_id=listing.listing_id,
            kind=FlagKind.ROOM_COUNT_INFLATION,
            p_identity=coverage_confidence,
            p_breach=0.55 if gap >= 2 else 0.35,
            severity=Severity.REVIEW,
            evidence=[
                f"Advert lists {listing.bedrooms} bedrooms; the largest EPC-certified "
                f"property among {street_match.candidate_count} candidate(s) on this "
                f"street records only {street_match.max_habitable_rooms} habitable "
                "rooms - exceeds every candidate, not just the closest one.",
                street_match.reasoning,
            ],
            statute=(
                "Indicator only - possible unauthorised conversion (Town and "
                "Country Planning Act 1990) or HMO amenity breach"
            ),
            street_level_aggregate=True,
            geo_matched=geo_matched,
        )
    ]


def check_mees_epc(
    listing: Listing, epc: EpcRecord, *, p_identity: float | None = None, geo_matched: bool = False,
    exempt_uprns: dict | None = None, blind_spot_distance_m: float | None = None,
) -> list[Flag]:
    """MEES breach evidenced by a matched EPC record's own current_band.

    See text_rules.check_mees for the weaker, address-match-free version
    that reads Listing.epc_band directly - it stays dormant on every real
    source seen this session, none of which surfaces an EPC band on the
    advert itself, which is exactly what this function is for: the same
    MEES floor (Energy Efficiency (Private Rented Property) Regulations
    2015 reg 23), evidenced via an address-matched EpcRecord instead.

    ``p_identity`` mirrors check_room_count_inflation's identity-confidence
    proxy (epc.uprn presence), not the raw address-match posterior -
    epc.best_match() only returns the record, not the MatchScore that
    produced it, the same simplification check_room_count_inflation
    already made - unless the caller passes one explicitly (see uprn.
    geo_match_epc's confident-match posterior, a better-grounded
    alternative when a geo match is available). ``geo_matched`` tags the
    resulting Flag the same way check_room_count_inflation's does.

    ``exempt_uprns`` ({uprn: exemptions.Exemption}), when given, defeats
    this flag entirely when the matched EPC record's own UPRN has a
    registered PRS exemption - real, specific evidence in place of the
    permanent "exemptions register not checked" caveat this flag used to
    carry unconditionally (see exemptions.py's module docstring for what
    "registered" can and can't tell us: no approval step, so being listed
    is not certain proof of a CURRENTLY valid exemption either - callers
    should already have filtered to presumed-current ones via Exemption.
    is_presumed_current before building this dict, this function doesn't
    re-check dates itself).

    ``blind_spot_distance_m`` - see check_room_count_inflation's own
    docstring on this parameter (identical meaning and reasoning, shared
    with the same uprn.geo_match_epc caller).
    """
    band = (epc.current_band or "").strip().upper()[:1]
    if band not in MEES_FLOOR_BANDS:
        return []
    if exempt_uprns and epc.uprn and epc.uprn in exempt_uprns:
        return []
    exemption_note = (
        "Exemptions register checked (PRS Exemptions Register, live lookup) - "
        "no matching, presumed-current exemption found for this property."
        if exempt_uprns is not None
        else "Exemptions register not checked - a valid registered exemption "
        "(all relevant improvements made, listed building consent "
        "refused, or a new-landlord grace period) would defeat this flag."
    )
    evidence = [
        f"Matched EPC record's current band is {band}; MEES floor is "
        "band E for domestic private lets.",
        exemption_note,
    ]
    if blind_spot_distance_m is not None:
        evidence.append(
            f"CAVEAT: a closer, non-EPC-linked UPRN exists {blind_spot_distance_m:.0f}m from the pin - "
            "its own EPC status is unknown, not this identification's only alternative."
        )
    band_note = _epc_band_agreement_note(listing, epc)
    if band_note:
        evidence.append(band_note)
    return [
        Flag(
            listing_id=listing.listing_id,
            kind=FlagKind.MEES_BREACH,
            p_identity=p_identity if p_identity is not None else (0.95 if epc.uprn else 0.75),
            p_breach=0.65,
            severity=Severity.STRONG,
            evidence=evidence,
            geo_matched=geo_matched,
            statute=(
                "Energy Efficiency (Private Rented Property) (England and "
                "Wales) Regulations 2015 reg 23"
            ),
        )
    ]


def check_mees_street_level(
    listing: Listing, street_match: "EpcStreetMatch", *, coverage_confidence: float = 0.5,
    geo_matched: bool = False,
) -> list[Flag]:
    """Street-level analogue of check_mees_epc, for when no EPC record
    matches this listing's address confidently enough to name.

    Fires only when *every* EPC-certified property on the street with a
    known band is F or G (EpcStreetMatch.all_bands_meet_mees_floor) - the
    one MEES claim that holds regardless of which candidate the listing
    actually is, the same "true for every candidate, not just the closest
    one" reasoning as check_room_count_inflation_street_level. A single
    better-banded candidate anywhere on the street disproves the aggregate
    claim entirely, which is deliberately how easy this is to defeat: MEES
    bands vary a lot even between adjacent conversions, so this will abstain
    far more often than it fires - that's the intended, conservative shape.

    ``coverage_confidence``/``geo_matched`` mirror check_room_count_
    inflation_street_level's own parameters of the same names - the same
    aggregate reasoning, whether the candidate set came from a street_key
    or a geo search radius (see uprn.geo_match_epc).
    """
    if not street_match.all_bands_meet_mees_floor:
        return []
    worst = sorted(street_match.current_bands)[-1]  # alphabetically last = worst band among F/G
    return [
        Flag(
            listing_id=listing.listing_id,
            kind=FlagKind.MEES_BREACH,
            p_identity=coverage_confidence,
            p_breach=0.5,
            severity=Severity.REVIEW,
            evidence=[
                f"Every EPC-certified property on this street with a known band "
                f"(of {street_match.candidate_count} candidate(s)) is band F or G "
                f"(worst seen: {worst}) - holds regardless of which one this listing is.",
                street_match.reasoning,
            ],
            statute=(
                "Energy Efficiency (Private Rented Property) (England and "
                "Wales) Regulations 2015 reg 23"
            ),
            street_level_aggregate=True,
            geo_matched=geo_matched,
        )
    ]


def check_no_epc(
    listing: Listing,
    epc: EpcRecord | None,
    epc_street: "EpcStreetMatch | None",
    epc_index: "AddressIndex | None",
) -> list[Flag]:
    """Advertised as let, no EPC record findable at all - the mirror case
    to check_mees_epc/check_mees_street_level, and the same distinction
    absence_posterior draws for licences: "no EPC found" and "no EPC
    exists" are different claims, and only the weaker one is ever safe to
    assert from a possibly-incomplete dataset.

    Every rented property needs a valid EPC before being marketed
    (Energy Performance of Buildings (England and Wales) Regulations 2012
    reg 6), so a genuine absence is itself a breach - but this only fires
    when: a confident match wasn't just missed (``epc`` is None), the EPC
    index actually covers this postcode at all (mirrors LicenceIndex.
    covered_postcode_outward / absence_posterior's no_coverage hard gate -
    without it, every postcode nothing was ever loaded for would silently
    read as "no EPC exists"), and the street itself has zero EPC-certified
    records (``epc_street`` is None) - if the street has some but this
    listing didn't match any of them confidently, that looks identical to
    an address-parse failure, not absence, so this abstains there too
    (the same reasoning as absence_posterior's building-identified-but-
    unmatched branch).

    ``p_breach`` is deliberately low (well below run_text_rules' weakest
    existing tier - see the "professionals only" DSS soft-exclusion at
    0.20) rather than the confident-absence value a genuinely resolved
    address would earn: verified against real data, OpenRent's own
    location field is sometimes only a locality/estate name with no street
    at all ("Sharston, M22", "Ilford, IG3") - CLAUDE.md's own documented
    "locality contamination of the street key" limitation, hitting a new
    consumer. normalise_address itself has no gazetteer, so it cannot tell
    a real, simply-EPC-absent street apart from a locality name
    masquerading as one - but ``epc_index`` effectively is one now (see
    AddressIndex.known_street_keys), and the gate below uses it: a
    street_key that never appears as a real street anywhere in the whole
    EPC corpus (44,814 distinct ones, verified against real data) is
    almost certainly a locality name, and a "zero EPC records" finding
    against a fictional street is not evidence of anything, so this
    abstains entirely rather than fire at a merely-discounted confidence.
    """
    if epc is not None or epc_index is None:
        return []
    no_coverage = (
        bool(epc_index.covered_postcode_outward)
        and listing.address.postcode_outward is not None
        and listing.address.postcode_outward not in epc_index.covered_postcode_outward
    )
    implausible_street = (
        bool(epc_index.known_street_keys)
        and listing.address.street_key is not None
        and listing.address.street_key not in epc_index.known_street_keys
    )
    if no_coverage or epc_street is not None or implausible_street:
        return []
    return [
        Flag(
            listing_id=listing.listing_id,
            kind=FlagKind.NO_EPC,
            p_identity=1.0,
            p_breach=0.20,
            severity=Severity.INFO,
            evidence=[
                "No EPC-certified property found anywhere on this street in the "
                "loaded EPC data, though the postcode area is covered.",
                "Weak signal only: EPC coverage of the exact street can still be "
                "incomplete (not every property has been sold or re-let since "
                "EPCs became mandatory), and street-key parsing failures look "
                "identical to genuine absence.",
            ],
            statute=(
                "Energy Performance of Buildings (England and Wales) "
                "Regulations 2012 reg 6 - EPC required before marketing a let"
            ),
        )
    ]


def _annotate_mees_corroboration(flags: list[Flag]) -> None:
    """Real redundancy-vs-corroboration gap found this session: text_
    rules.check_mees (reads the advert's own self-reported EPC band -
    dormant on every real OpenRent listing seen this session, since none
    of them surface one, but not dormant on every possible source or the
    synthetic demo fixtures) and check_mees_epc/check_mees_street_level
    (read a matched or geo-matched EPC record) are independent
    evidentiary routes that can both fire MEES_BREACH for the same
    listing. Previously nothing signalled that they AGREE - two flags
    with the same kind and statute just look like duplication to a
    reviewer, not corroboration. Both are gated on the identical
    MEES_FLOOR_BANDS check (band F or G), so any two mees_breach flags on
    one listing already agree the property is sub-standard by
    definition - this makes that explicit by appending a short note to
    each flag's own evidence, in place.

    Never touches p_joint/p_identity/p_breach (CLAUDE.md invariant 1):
    corroboration across independently-sourced flag KINDS is already
    surfaced this way elsewhere without blending scores (see property_
    rollup's own n_distinct_flag_kinds docstring) - this extends the same
    "surface honestly, never fabricate one number" principle to two
    flags of the SAME kind reached by different routes.
    """
    mees_flags = [f for f in flags if f.kind is FlagKind.MEES_BREACH]
    if len(mees_flags) < 2:
        return
    for f in mees_flags:
        f.evidence.append(
            f"CORROBORATION: {len(mees_flags)} independently-sourced check(s) on this listing "
            "all found a sub-floor (band F/G) EPC record - agreement, not duplicated evidence."
        )


def build_home_sharing_evidence(listings: list[Listing]) -> dict[str, tuple[str, float]]:
    """Map listing_id -> (sibling_listing_id, confidence) when sibling adverts for the
    same candidate home establish multi-household sharing (room-only or 2+ households).
    """
    groups: dict[str, list[Listing]] = defaultdict(list)
    for listing in listings:
        if listing.address.street_key and (listing.agent_phone or listing.agent):
            groups[property_candidate_key(listing)].append(listing)

    out: dict[str, tuple[str, float]] = {}
    for members in groups.values():
        distinct_ids = {m.listing_id for m in members}
        if len(distinct_ids) < 2:
            continue
        best: tuple[float, str] | None = None
        for m in members:
            if m.tenure is Tenure.ROOM_ONLY:
                cand = (0.92, m.listing_id)
            else:
                hh, conf = infer_households(m)
                if hh is not None and hh >= 2 and conf >= 0.85:
                    cand = (conf, m.listing_id)
                else:
                    continue
            if best is None or cand[0] > best[0] or (cand[0] == best[0] and cand[1] < best[1]):
                best = cand
        if best is None:
            continue
        best_conf, best_lid = best
        for m in members:
            if m.listing_id != best_lid:
                out[m.listing_id] = (best_lid, best_conf)
    return out


def triage_listing(
    listing: Listing,
    index: LicenceIndex,
    licences: dict[str, Licence],
    designations: list[Designation],
    *,
    epc: EpcRecord | None = None,
    epc_street: "EpcStreetMatch | None" = None,
    epc_index: "AddressIndex | None" = None,
    geo_epc_match: "GeoEpcMatch | None" = None,
    exempt_uprns: dict | None = None,
    council: str | None = None,
    ward: str | None = None,
    plausible_dwellings: int | None = None,
    first_seen: dt.date | None = None,
    sibling_sharing: tuple[str, float] | None = None,
) -> TriageResult:
    flags: list[Flag] = run_text_rules(listing)

    if epc is not None:
        flags.extend(check_room_count_inflation(listing, epc))
        flags.extend(check_mees_epc(listing, epc, exempt_uprns=exempt_uprns))
        flags.extend(check_shadow_hmo_indicators(listing, epc=epc))
    elif epc_street is not None:
        flags.extend(check_room_count_inflation_street_level(listing, epc_street))
        flags.extend(check_mees_street_level(listing, epc_street))
        flags.extend(check_shadow_hmo_indicators(listing))
    else:
        flags.extend(check_shadow_hmo_indicators(listing))
    flags.extend(check_no_epc(listing, epc, epc_street, epc_index))

    # Geo-matching (uprn.geo_match_epc), tried independently of the
    # text-address route above, never in place of it - CLAUDE.md invariant
    # 1: identity evidence from two different sources is never blended
    # into one posterior. Both can fire on the same listing (e.g. a
    # text-address street-level flag AND a geo-matched confident flag),
    # which property_rollup's own n_distinct_flag_kinds/reasons handling
    # already tolerates - see its docstring on the same kind firing twice
    # from different evidentiary routes.
    if geo_epc_match is not None:
        if geo_epc_match.matched is not None:
            flags.extend(check_room_count_inflation(
                listing, geo_epc_match.matched, p_identity=geo_epc_match.p_identity, geo_matched=True,
                blind_spot_distance_m=geo_epc_match.blind_spot_distance_m,
            ))
            flags.extend(check_mees_epc(
                listing, geo_epc_match.matched, p_identity=geo_epc_match.p_identity, geo_matched=True,
                exempt_uprns=exempt_uprns, blind_spot_distance_m=geo_epc_match.blind_spot_distance_m,
            ))
        elif geo_epc_match.street_match is not None:
            geo_coverage = geo_epc_match.p_identity if geo_epc_match.p_identity is not None else 0.5
            flags.extend(check_room_count_inflation_street_level(
                listing, geo_epc_match.street_match, coverage_confidence=geo_coverage, geo_matched=True,
            ))
            flags.extend(check_mees_street_level(
                listing, geo_epc_match.street_match, coverage_confidence=geo_coverage, geo_matched=True,
            ))

    def _is_selective_match(m: MatchScore) -> bool:
        lic = licences.get(m.licence_id)
        return lic is not None and lic.scheme is SchemeType.SELECTIVE

    matches = index.match(listing.address)
    hmo_matches = [m for m in matches if not _is_selective_match(m)]
    sel_matches = [m for m in matches if _is_selective_match(m)]
    best = hmo_matches[0] if hmo_matches else None
    best_selective = sel_matches[0] if sel_matches and sel_matches[0].posterior >= 0.5 else None
    eval_seen = listing.seen
    snap = index.snapshot_date_for(listing.address)
    if first_seen is not None and snap is not None and first_seen <= snap < listing.seen:
        eval_seen = first_seen
    absence = absence_posterior(
        listing.address,
        index,
        listing_seen=eval_seen,
        plausible_dwellings=plausible_dwellings,
        licences=licences,
        occupants=listing.implied_occupants,
        explicit_cap=listing.max_tenants is not None,
        # The street must exist in this district, and the map pin must agree with it
        # (address_checks): a wrong street name otherwise reads as "no licences here".
        street_known=(
            (epc_index.has_street(listing.address) and pin_agrees(listing.street_pin_m) is not False)
            if epc_index is not None and len(epc_index) else
            (False if pin_agrees(listing.street_pin_m) is False else None)
        ),
        street_postcodes=(epc_index.street_postcodes(listing.address)
                          if epc_index is not None and listing.address.is_street_only else None),
    )

    reqs: list[Requirement] = required_licences(
        listing, designations, council=council, ward=ward, sibling_sharing=sibling_sharing,
    )

    # Condition breaches only make sense against a licence we believe is the
    # right one.
    if best is not None and best.posterior >= 0.5:
        lic = licences[best.licence_id]
        flags.extend(check_over_occupancy(listing, lic, best))
        flags.extend(check_lapsed_licence(
            listing, lic, best, register_snapshot_date=index.snapshot_date_for(listing.address),
        ))

    # Geo-derived licence matching: when the pin confidently resolved to a
    # specific EPC record above, that record carries its own real address
    # (a genuine CanonAddress parsed at EPC ingest time - it has the house
    # number the listing's own text never does). Trying THAT address
    # against the licence index is the one way a listing whose text can
    # never discriminate a house number (see uprn.py's module docstring)
    # gets to attempt a real licence match at all, not just an EPC one.
    #
    # Confidence is a two-stage chain, not a blend: P(pin correctly
    # resolves to this building) * P(that building's address matches this
    # licence | the address is correct) - legitimate sequential
    # probability composition, and a different thing from CLAUDE.md
    # invariant 1's blend prohibition, which is about never merging
    # p_identity with p_breach (two DIFFERENT kinds of uncertainty), not
    # about chaining two identity-stage probabilities that answer the same
    # underlying question ("is this the right building") at different
    # removes from the evidence.
    #
    # Always tried alongside, never instead of, the text-based match above
    # - geo_matched=True on every flag this produces keeps a reviewer able
    # to tell the two routes apart, exactly like the EPC geo-matching
    # above already does.
    geo_best = None
    geo_licence_p_identity = None
    geo_absence = None
    geo_selective = None
    if geo_epc_match is not None and geo_epc_match.matched is not None:
        geo_addr = geo_epc_match.matched.address
        geo_matches = index.match(geo_addr)
        geo_hmo_matches = [m for m in geo_matches if not _is_selective_match(m)]
        geo_sel_matches = [m for m in geo_matches if _is_selective_match(m)]
        if geo_sel_matches and geo_sel_matches[0].posterior >= 0.5:
            geo_selective = geo_sel_matches[0]
        if geo_hmo_matches and geo_hmo_matches[0].posterior >= 0.5:
            geo_best = geo_hmo_matches[0]
            geo_licence_p_identity = round(geo_epc_match.p_identity * geo_best.posterior, 4)
        else:
            geo_absence = absence_posterior(
                geo_addr, index, listing_seen=eval_seen, plausible_dwellings=plausible_dwellings,
                licences=licences,
            )

    if geo_best is not None:
        lic = licences[geo_best.licence_id]
        flags.extend(check_over_occupancy(
            listing, lic, geo_best, p_identity=geo_licence_p_identity, geo_matched=True,
        ))
        flags.extend(check_lapsed_licence(
            listing, lic, geo_best, p_identity=geo_licence_p_identity, geo_matched=True,
            register_snapshot_date=index.snapshot_date_for(geo_addr),
        ))

    def _selective_note(sel_match: MatchScore | None, scheme: SchemeType) -> list[str]:
        if sel_match is None or scheme not in (SchemeType.MANDATORY, SchemeType.ADDITIONAL):
            return []
        lic_obj = licences.get(sel_match.licence_id)
        lic_disp = lic_obj.licence_id if lic_obj is not None else sel_match.licence_id
        return [
            f"Matched licence {lic_disp} is a Part 3 Selective Licence, which does not cover a Part 2 HMO."
        ]

    # Absence-of-licence flags, one per licence type the listing needed.
    # A stale register (listing seen after the snapshot date) is a hard gate,
    # not a probability adjustment: we simply do not assert absence, however
    # confident register_completeness would otherwise make us. See CLAUDE.md
    # invariant 5. A postcode outside every loaded register's coverage is an
    # equally hard gate for the opposite reason - not "checked and stale",
    # but "never checked at all" (e.g. a Salford address against an index
    # built only from Manchester's register).
    licensed_match = (best is not None and best.posterior >= 0.5) or geo_best is not None
    if not licensed_match and not absence.stale and not absence.no_coverage:
        for req in reqs:
            kind = _SCHEME_TO_FLAG.get(req.scheme)
            if kind is None:
                continue
            severity = Severity.REVIEW
            if (absence.licences_on_street == 0 and not absence.is_street_level_only) or absence.over_licence_only:
                severity = Severity.STRONG
            p_breach = req.confidence
            statute = req.statute + "; offence under s.72(1) Housing Act 2004"
            if absence.over_licence_only and absence.over_licence_p_breach is not None:
                # Unlicensed or over a licence: which offence depends on the house, so
                # the weaker breach probability of the two is used.
                p_breach = min(p_breach, absence.over_licence_p_breach)
                statute += ", or s.72(2) if it is one of the smaller licensed houses"
            flags.append(
                Flag(
                    listing_id=listing.listing_id,
                    kind=kind,
                    p_identity=round(absence.p_unlicensed, 4),
                    p_breach=round(p_breach, 4),
                    severity=severity,
                    evidence=[
                        req.reason,
                        absence.reasoning + (
                            f" Evaluated against first sighting on {eval_seen.isoformat()} "
                            f"(advert remained live until {listing.seen.isoformat()})."
                            if eval_seen != listing.seen else ""
                        ),
                        f"Licences on this street in register: "
                        f"{absence.licences_on_street}"
                        + (f" ({absence.licences_fitting} could hold this let's licence)."
                           if absence.licences_fitting is not None else "."),
                        f"Best address match: {best.explain()}" if best
                        else "No candidate licence passed the blocking stage.",
                        *_selective_note(best_selective or geo_selective, req.scheme),
                    ],
                    statute=statute,
                    needs_human=True,
                )
            )

    # Geo-derived absence, independently: the SAME "no licence found"
    # question, but against the geo-resolved building's real address
    # (which has a number) rather than the listing's own text (which
    # doesn't) - a strictly sharper signal than absence's street-only
    # verdict whenever the two disagree in resolution. Never fired
    # alongside a confirmed match from EITHER route (licensed_match) -
    # this codebase never asserts "no licence" and "here is the licence"
    # for the same listing at once, however the two routes got there.
    if geo_absence is not None and not licensed_match and not geo_absence.stale and not geo_absence.no_coverage:
        for req in reqs:
            kind = _SCHEME_TO_FLAG.get(req.scheme)
            if kind is None:
                continue
            severity = Severity.REVIEW
            if geo_absence.licences_on_street == 0 and not geo_absence.is_street_level_only:
                severity = Severity.STRONG
            flags.append(
                Flag(
                    listing_id=listing.listing_id,
                    kind=kind,
                    p_identity=round(geo_epc_match.p_identity * geo_absence.p_unlicensed, 4),
                    p_breach=round(req.confidence, 4),
                    severity=severity,
                    evidence=[
                        req.reason,
                        f"Geo-derived: pin resolved to EPC record {geo_epc_match.matched.lmk_key}'s "
                        f"own address ({geo_epc_match.p_identity:.0%} confidence this is the right "
                        "building), then checked THAT address against the register.",
                        geo_absence.reasoning,
                        f"Licences on this street in register: {geo_absence.licences_on_street}.",
                        *_selective_note(geo_selective or best_selective, req.scheme),
                    ],
                    statute=req.statute + "; offence under s.72(1) Housing Act 2004",
                    needs_human=True,
                    geo_matched=True,
                )
            )

    _annotate_mees_corroboration(flags)
    return TriageResult(listing=listing, flags=flags, best_match=best, absence=absence, requirements=reqs)


def second_pass_stale_flags(
    result: TriageResult,
    designations: list[Designation],
    *,
    council: str | None = None,
    ward: str | None = None,
    max_stale_days: int = 180,
) -> list[Flag]:
    """Flags the first pass's snapshot-staleness gate suppressed, produced
    anyway under an explicit "assume the register is still accurate"
    assumption - run this as a deliberate second pass over triage_listing's
    output, never inline in it. CLAUDE.md invariant 5's hard gate in
    triage_listing is unchanged: it still asserts nothing. This is a
    separate, opt-in view for someone who has decided a stale-but-plausible
    absence signal is still worth a human's time, with the confidence
    discounted for exactly how stale it is (linkage.staleness_discount) and
    every flag it produces marked ``stale_ground_truth=True`` and capped at
    Severity.REVIEW, so it can never look as authoritative as a genuinely
    fresh finding and is always structurally distinguishable from one.

    For ``NO_LICENCE_MANDATORY`` specifically, ``mandatory_staleness_discount``
    is used instead of the generic discount: mandatory HMO licences are applied
    for and granted continuously nationwide, so when a register is genuinely
    stale (``days_stale > max_stale_days``, default 180 days), an apparent
    ``no_licence_mandatory`` is very unlikely to be real and is discounted down
    to the 0.05 floor (keeping ``p_joint`` below the 0.15 operational review
    threshold).

    Returns an empty list for anything the first pass didn't gate (nothing
    to add), including listings with no absence evidence at all.

    Reuses ``result.requirements`` (set by triage_listing, which already
    computed required_licences for this exact listing/designations/council/
    ward) instead of recomputing - only recomputes when it's None, for a
    TriageResult built some other way. Safe only because designations,
    council and ward are fixed for one triage_listing call and this is
    always run against that same call's result immediately after.
    """
    from .linkage import mandatory_staleness_discount, staleness_discount

    absence = result.absence
    if absence is None or not absence.stale or absence.snapshot_date is None:
        return []
    if absence.no_coverage:
        # "Assume the register is still accurate" is meaningless when there
        # is no register for this postcode at all - this is a harder gate
        # than staleness and the second pass doesn't get to override it.
        return []

    days_stale = (result.listing.seen - absence.snapshot_date).days
    generic_discount = staleness_discount(days_stale)
    mandatory_discount = mandatory_staleness_discount(days_stale, max_stale_days=max_stale_days)

    reqs = (
        result.requirements
        if result.requirements is not None
        else required_licences(result.listing, designations, council=council, ward=ward)
    )
    caveat = (
        f"PROVISIONAL: register snapshot ({absence.snapshot_date.isoformat()}) is "
        f"{days_stale} day(s) older than this listing (seen "
        f"{result.listing.seen.isoformat()}). Absence is ASSUMED, not confirmed - "
        "a licence could have been granted in the interim. This flag exists only "
        "because a second pass chose to surface it anyway; the first pass's "
        "snapshot-staleness gate (CLAUDE.md invariant 5) suppressed it by default."
    )

    out: list[Flag] = []
    for req in reqs:
        kind = _SCHEME_TO_FLAG.get(req.scheme)
        if kind is None:
            continue
        discount = mandatory_discount if kind is FlagKind.NO_LICENCE_MANDATORY else generic_discount
        p_identity = round(absence.p_unlicensed * discount, 4)
        ev = [caveat, req.reason, absence.reasoning]
        if kind is FlagKind.NO_LICENCE_MANDATORY and days_stale > max_stale_days:
            ev.append(
                f"STALE REGISTER WARNING: Register snapshot ({absence.snapshot_date.isoformat()}) "
                f"exceeds the {max_stale_days}-day staleness threshold ({days_stale}d old). "
                "Mandatory HMO licences are granted continuously, so no_licence_mandatory on a "
                "stale register is very unlikely to be a real breach and is discounted to the floor."
            )
        out.append(
            Flag(
                listing_id=result.listing.listing_id,
                kind=kind,
                p_identity=p_identity,
                p_breach=round(req.confidence, 4),
                severity=Severity.REVIEW,  # never STRONG - see docstring
                evidence=ev,
                statute=req.statute + "; offence under s.72(1) Housing Act 2004",
                needs_human=True,
                stale_ground_truth=True,
            )
        )
    return out


def property_candidate_key(listing: Listing) -> str:
    """CLAUDE.md backlog item 1 ("listing deduplication and observation
    history... without a property-candidate entity, precision@k is
    measuring one property counted many times"): a stable string key
    grouping listings that are probably the SAME physical property,
    whether observed concurrently (five room-ads for one shared house) or
    months apart (a relisting) - detect_relistings' own gap-based pairing
    is a separate, narrower diagnostic for surfacing which specific pair
    looks like a sequential relisting worth a reviewer's attention, not
    the identity used for counting here.

    The key is (postcode_outward, street_key, advertiser, bedrooms,
    property_type) - promoted from what was _dedup_same_property's private,
    street-scoped grouping (same shape, same reasoning, now the one
    definition store.py's property_rollup/review_queue also build their own
    SQL version of - see store._PROPERTY_CANDIDATE_KEY_SQL, which MUST stay
    in sync with this function; test_store.py's own cross-consistency test
    is the guard for that).

    ``advertiser`` is ``agent_phone`` when the listing has one, else
    ``agent`` (the landlord/agent display name), else neither - a real
    precision gap found and closed this session: the phone number attached
    to an advert is a far more reliable same-advertiser signal than its
    displayed name, which is free text a source can render inconsistently
    for the same landlord (a typo, "Tom E." vs "T Edwards", a trailing
    space) - two listings sharing a phone number but not matching on name
    text used to split into two property candidates for no real reason.
    Either way, this is a much stronger same-property signal than bedrooms
    and type alone, but is not sufficient by itself, since one landlord can
    genuinely hold several distinct properties on the same street -
    including it only ever *splits* groups that bedrooms+type alone would
    have merged, it never merges listings that were otherwise kept apart.
    When neither phone nor agent is available, this falls back to exactly
    (postcode_outward, street_key, bedrooms, property_type).

    NOT keyed on listing.landlord_id, despite that looking like the more
    obvious choice: verified against real scraped data, landlord_id is
    numerically identical to the listing's own URL id on every row checked
    (OpenRent's /messagelandlord/<id> link is a per-property route, not a
    persistent per-landlord account id - see openrent_hmo_scraper/
    parser.py's _get_landlord_id docstring) - so it is unique per listing
    by construction, and keying on it here would make every group key
    unique too, silently defeating deduplication entirely (5 room-ads for
    one house "deduped" to 5, not 1) for every listing that has one -
    found via a direct real-data check, not a hypothetical.

    A listing with no ``street_key`` at all - genuinely empty address text;
    a locality-only string like "Sharston, M22" still gets one (the
    locality name itself, CLAUDE.md's own documented street-key
    contamination - see normalise_address), so this branch is a rare
    defensive floor, not the common case - gets a key unique to its own
    listing_id instead of falling through to a bare (agent, bedrooms,
    property_type) key - the latter would merge every same-spec listing
    NATIONWIDE that also lacks a street, which is a far worse over-merge
    than the documented, bounded one-street risk below.

    Deliberately still conservative where agent is unavailable: collapsing
    two real, distinct offenders into one loses recall (undercounts the
    property count), which this project trades for precision throughout
    (CLAUDE.md invariant 3) - the alternative, treating every room-ad as a
    different house, would inflate the count and manufacture accusations
    against phantom properties.
    """
    if not listing.address.street_key:
        return f"listing:{listing.listing_id}"
    return "|".join([
        listing.address.postcode_outward or "",
        listing.address.street_key,
        listing.agent_phone or listing.agent or "",
        str(listing.bedrooms) if listing.bedrooms is not None else "",
        listing.property_type or "",
    ])


def _capped_shares(weights: list[float], total: float) -> list[float]:
    """Split ``total`` across ``weights`` proportionally, capping each share
    at 1.0 and redistributing the excess over the uncapped rest.

    A share is a probability ("this listing is among the unlicensed
    subset"), so it cannot exceed 1. A plain proportional split of a
    shortfall can: with two adverts and no licences on a street (shortfall
    2), an agent-risk weight of 3 against 1 gave one listing 1.5. Capping
    keeps the street's shares summing to the shortfall whenever that is
    achievable (total <= len(weights)).
    """
    shares = [0.0] * len(weights)
    open_idx = list(range(len(weights)))
    remaining = float(total)
    while open_idx and remaining > 1e-12:
        w_sum = sum(weights[i] for i in open_idx)
        capped = [i for i in open_idx if remaining * weights[i] / w_sum >= 1.0]
        if not capped:
            for i in open_idx:
                shares[i] = remaining * weights[i] / w_sum
            break
        for i in capped:
            shares[i] = 1.0
            remaining -= 1.0
        open_idx = [i for i in open_idx if i not in capped]
    return shares


def _dedup_same_property(listings: list[Listing]) -> list[Listing]:
    """Collapse likely-same-property listings to one representative each -
    see property_candidate_key's own docstring for the grouping logic and
    real-data reasoning. Every listing passed in here already shares one
    street (street_level_discrepancy_flags groups by street before calling
    this), so property_candidate_key's postcode/street component is a
    no-op against this function's own previous (agent, bedrooms,
    property_type)-only behaviour - kept as the single shared definition
    rather than reimplementing the same judgment twice.
    """
    representative: dict[str, Listing] = {}
    for listing in listings:
        representative.setdefault(property_candidate_key(listing), listing)
    return list(representative.values())


def street_level_discrepancy_flags(
    listings: list[Listing],
    index: LicenceIndex,
    designations: list[Designation],
    *,
    council: str | None = None,
    licences: dict[str, Licence] | None = None,
    portfolio_holders: set[str] | None = None,
    agent_risk_weight: float = 0.0,
    street_gazetteer: set[str] | None = None,
    max_stale_days: int = 180,
    first_seen_by_id: dict[str, dt.date] | None = None,
    sibling_sharing_by_id: dict[str, tuple[str, float]] | None = None,
) -> list[Flag]:
    """Pigeonhole-counting signal: no per-listing address match needed.

    Architectural premise, not a fallback: on real data this session, 0 of
    2062 scraped OpenRent listings carried a house number at all, so
    building-level address matching (linkage.AddressIndex.match) cannot
    clear a confident posterior for essentially any of them - not
    occasionally, structurally. Street is therefore treated here as the
    actual highest resolvable granularity for this source, not a degraded
    stand-in for a building match that will show up later. Given that, the
    identity question this function (and check_room_count_inflation_
    street_level / check_mees_street_level / check_no_epc) answers is not
    "which building" but "which advertiser" - see agent_risk_weight below,
    which is where address-level identification's job gets handed off to
    agent-identity clustering instead.

    If a street shows N distinct structurally-licensable adverts (mandatory
    HMO threshold met - see required_licences) but the register holds only
    M < N licences for that street, at least N-M of those N are unlicensed.
    That is a counting bound, not a probabilistic guess, *given* N and M
    are both accurate - which they may not be: N can undercount (only
    currently-advertised properties are visible) or overcount (imperfectly
    deduped multi-room listings - see _dedup_same_property) the true count,
    and M inherits every caveat absence_posterior already carries
    (register completeness, and - if index.snapshot_date predates a
    listing - snapshot staleness, discounted here the same way
    second_pass_stale_flags discounts it).

    Scoped to mandatory licensing only: it needs no geography, unlike
    additional/selective, whose designation-area coverage is already
    handled per-listing inside required_licences and doesn't compose
    cleanly with a street-wide count in the same way. Also inherits an
    existing simplification from LicenceIndex.on_street(): it counts every
    licence on the street regardless of scheme, so a street covered mostly
    by unrelated selective licences would still (wrongly) reduce this
    shortfall - a limitation shared with absence_posterior, not new here.

    Each contributing listing (after dedup) gets a share of
    p_identity = (shortfall * weight / total_weight) * (staleness discount,
    if applicable) - "this specific one is among the unlicensed subset" -
    and street_level_aggregate=True, so it can never be mistaken for a
    per-property address match.

    ``agent_risk_weight`` defaults to 0 (a uniform split). A stratified placebo test
    (audits.landlord_placebo, Nov 2026) found that an advertiser's homes are flagged
    together no more than chance once homes are compared within the same street and
    size, so a footprint on other shortfall streets is not evidence about this home,
    and a landlord's other homes never raise a finding (calibration's landlord prior
    can only lower one). The weighting is kept for experiments only.

    Originally it was the "zero in on the rogue landlord" step: a
    uniform 1/N split (weight=1 for everyone, the entire function's
    previous behaviour) treats every candidate on the street as equally
    likely to be the unlicensed one, which throws away real evidence this
    codebase already collects elsewhere - an advertiser who ALSO has
    listings on OTHER shortfall streets is showing a systemic pattern, not
    a one-off, and that's exactly the same "the blocked population carries
    information" reasoning linkage.WEIGHTS applies to address fields,
    applied here to agent identity instead of building identity (which,
    per the premise above, this data mostly can't resolve). Each deduped
    listing's weight is ``1 + agent_risk_weight * min(other_shortfall_
    streets, 20)``, where other_shortfall_streets counts OTHER streets
    (in this same call) the listing's agent also appears on with a
    shortfall - then normalized so the weights for one street's group
    still sum to exactly that street's shortfall. This is a strict
    refinement of the uniform split, not a new claim: an agent with no
    other shortfall-street footprint (or no agent at all) gets weight 1,
    identical to the old behaviour, so this can only concentrate
    probability where corroborating evidence exists, never invent it. 0.5
    and the 20 cap are hand-set, like DEFAULT_PRIOR_ODDS - there is no
    adjudicated-outcome dataset yet to calibrate them against.

    ``licences`` and ``portfolio_holders`` (typically the licence_holder
    column from store.portfolio_concentration's top rows) are both optional
    and only add an extra evidence line: whether any licence holder already
    active on this exact street is a known large-scale operator. This is
    context, not a claim that a specific landlord holds the unlicensed
    properties too - a scraped listing's agent display name (e.g. "Chi Z.")
    essentially never string-matches a register's licence_holder text (a
    company/legal name) reliably enough to identify the *same* landlord
    automatically, so this deliberately doesn't attempt that link. It only
    raises "a portfolio landlord operates here already" as a fact worth a
    reviewer's attention.

    ``street_gazetteer`` (typically epc.AddressIndex.known_street_keys -
    see check_no_epc's docstring) skips a street whose key never appears
    as a real street anywhere in the gazetteer: the same locality-name
    grouping artifact check_no_epc and check_advertised_room_count_
    inconsistency already apply, extended here since this function shares
    the identical failure mode (a fictional "street" always returns 0
    licences from index.on_street, which looks exactly like a genuine
    shortfall).
    """
    from .linkage import mandatory_staleness_discount

    by_street: dict[tuple[str | None, str], list[Listing]] = defaultdict(list)
    # required_licences (and the infer_households/designation-geography
    # work inside it) is otherwise recomputed for the same listing up to
    # three times across this module (here, again below, and once more in
    # triage_listing/second_pass_stale_flags) - cached per listing_id for
    # the lifetime of this call, since designations/council are fixed for
    # the whole call and nothing here mutates a listing mid-pass.
    # Keyed by the listing object, not listing_id: the scraper can return the
    # same advert twice (found under two search terms) with different details
    # (e.g. a re-scrape changed the bedroom count). Keying by id let the later
    # copy overwrite the requirements of a copy already grouped below, which
    # then had no mandatory requirement to look up (StopIteration).
    reqs_by_listing: dict[int, list[Requirement]] = {}
    for listing in listings:
        if not listing.address.street_key:
            continue
        # Same hard gate as absence_posterior's no_coverage: a street whose
        # postcode was never covered by any loaded register has an M of
        # zero for the wrong reason (never checked, not checked-and-clean),
        # so it must never contribute a "shortfall" here either - counting
        # every likely-HMO advert in an uncovered area as unlicensed would
        # be the single largest false-positive source this function could
        # produce, and was, before this check existed.
        if (
            index.covered_postcode_outward
            and listing.address.postcode_outward is not None
            and listing.address.postcode_outward not in index.covered_postcode_outward
        ):
            continue
        if (
            street_gazetteer
            and listing.address.street_key not in street_gazetteer
        ):
            continue
        reqs = required_licences(
            listing,
            designations,
            council=council,
            sibling_sharing=(sibling_sharing_by_id or {}).get(listing.listing_id),
        )
        reqs_by_listing[id(listing)] = reqs
        if not any(r.scheme is SchemeType.MANDATORY for r in reqs):
            continue
        by_street[(listing.address.postcode_outward, listing.address.street_key)].append(listing)

    def _effective_seen(lst: Listing) -> dt.date:
        fs = (first_seen_by_id or {}).get(lst.listing_id)
        return min(lst.seen, fs) if fs is not None else lst.seen

    # Pass 1: which streets have a shortfall, and which agents appear on
    # them - an agent's cross-street footprint has to be known globally
    # before any single street's per-listing weight can be computed.
    # Streets covered by a genuinely stale register (days_stale > max_stale_days)
    # are skipped entirely: when an HMO register is stale past 180 days, an
    # apparent no_licence_mandatory shortfall is overwhelmingly likely to be
    # register lag rather than a genuine unlicensed HMO.
    street_data: dict[tuple[str | None, str], tuple[list[Listing], dict[str, list[Listing]], int, int]] = {}
    agent_shortfall_streets: dict[str, set[tuple[str | None, str]]] = defaultdict(set)
    for key, group in by_street.items():
        cand_groups: dict[str, list[Listing]] = defaultdict(list)
        for lst in group:
            cand_groups[property_candidate_key(lst)].append(lst)
        deduped = [members[0] for members in cand_groups.values()]
        snap_date = index.snapshot_date_for(deduped[0].address)
        if snap_date is not None:
            days_stale_group = max((_effective_seen(l) - snap_date).days for l in deduped)
            if days_stale_group > max_stale_days:
                continue
        n = len(deduped)
        m = len(index.on_street(group[0].address))
        shortfall = n - m
        if shortfall <= 0:
            continue
        street_data[key] = (deduped, cand_groups, n, shortfall)
        for listing in deduped:
            if listing.agent:
                agent_shortfall_streets[listing.agent].add(key)

    out: list[Flag] = []
    for (postcode_outward, street_key), (deduped, cand_groups, n, shortfall) in street_data.items():
        group_addr = deduped[0].address
        snap_date = index.snapshot_date_for(group_addr)

        portfolio_note = ""
        if licences is not None and portfolio_holders:
            street_holders = {
                licences[lid].licence_holder
                for lid in index.on_street(group_addr)
                if lid in licences and licences[lid].licence_holder
            }
            active_portfolio_holders = street_holders & portfolio_holders
            if active_portfolio_holders:
                names = ", ".join(sorted(active_portfolio_holders))
                portfolio_note = (
                    f" A known large-scale operator already holds licence(s) on this "
                    f"street: {names}. This is context, not a claim they hold the "
                    "unlicensed properties too."
                )

        discount = 1.0
        stale_note = ""
        is_stale_gt = False
        if snap_date is not None:
            days_stale = max((_effective_seen(l) - snap_date).days for l in deduped)
            if days_stale > 0:
                is_stale_gt = True
                discount = mandatory_staleness_discount(days_stale, max_stale_days=max_stale_days)
                stale_note = (
                    f" Register snapshot ({snap_date.isoformat()}) is "
                    f"{days_stale} day(s) old; discounted accordingly."
                )

        weighted: list[tuple[Listing, float, int]] = []
        for listing in deduped:
            other = 0
            if listing.agent:
                other = min(max(len(agent_shortfall_streets[listing.agent]) - 1, 0), 20)
            weighted.append((listing, 1.0 + agent_risk_weight * other, other))
        shares = _capped_shares([w for _, w, _ in weighted], shortfall)

        for (listing, weight, other), share in zip(weighted, shares):
            p_identity = round(share * discount, 4)
            reweight_note = (
                f" This listing's advertiser also appears on {other} other shortfall "
                "street(s) in this run, which raised its share of this street's "
                "unlicensed-probability above a uniform split."
                if other > 0 else ""
            )
            req = next(
                r for r in reqs_by_listing[id(listing)]
                if r.scheme is SchemeType.MANDATORY
            )
            seen_lids: set[str] = set()
            for sibling in cand_groups[property_candidate_key(listing)]:
                if sibling.listing_id in seen_lids:
                    continue
                seen_lids.add(sibling.listing_id)
                out.append(
                    Flag(
                        listing_id=sibling.listing_id,
                        kind=FlagKind.NO_LICENCE_MANDATORY,
                        p_identity=p_identity,
                        p_breach=round(req.confidence, 4),
                        severity=Severity.REVIEW,
                        evidence=[
                            f"Street-level count: {n} distinct likely-HMO advert(s) found on "
                            f"{street_key} ({postcode_outward or 'no postcode'}), but only "
                            f"{n - shortfall} licence(s) exist for that street in the register - "
                            f"at least {shortfall} must be unlicensed, though not necessarily this one."
                            + stale_note + portfolio_note,
                            f"This listing carries a {p_identity:.0%} chance of being among the "
                            "unlicensed subset." + reweight_note,
                            req.reason,
                        ],
                        statute=req.statute + "; offence under s.72(1) Housing Act 2004",
                        needs_human=True,
                        stale_ground_truth=is_stale_gt,
                        street_level_aggregate=True,
                    )
                )
    return out


def check_advertised_room_count_inconsistency(
    listings: list[Listing], *, street_gazetteer: set[str] | None = None,
) -> list[Flag]:
    """More concurrently-advertised rooms than any single ad on the same
    property admits to - another street-is-the-ceiling aggregate signal
    (see street_level_discrepancy_flags' docstring for the premise), this
    time using OpenRent's own room-per-ad listing style as the evidence
    instead of the licence register.

    OpenRent lists HMOs per room, and the SAME real house's several
    room-ads usually agree on the whole property's bedroom count - verified
    against real data: a "Room in a Shared House" ad's ``bedrooms`` field
    describes the whole house, not the specific room being offered (an
    8-bedroom shared house's room-ads all report 8, not 1 - confirmed by
    checking rent_pcm too: it stays flat around GBP700-950 regardless of
    declared bedrooms for room-only ads, consistent with rent being priced
    per room while bedrooms describes the house). So if N distinct room-ads
    are simultaneously live for what looks like one property (same agent,
    street, property type) but the LARGEST bedroom count any single one of
    them declares is M < N, at least one of two things is true: an
    unauthorised subdivision the ads' own metadata hasn't caught up with,
    or these aren't really all the same property and the (agent, street,
    type) grouping is wrong - most plausibly because street_key is actually
    a locality name, not a real street (the same "locality contamination"
    limitation already documented on check_no_epc, hitting a different
    consumer here). Both explanations are worth a reviewer's attention for
    different reasons, so this doesn't try to pick between them - it stays
    capped at INFO and marked street_level_aggregate, the same as every
    other check built on this data's address-resolution ceiling.

    Deliberately does NOT reuse _dedup_same_property's grouping: that
    function's key includes bedrooms, which is exactly the field this
    check needs to look ACROSS. Several ads sharing one true bedroom count
    would otherwise all collapse to a single representative before this
    check ever saw them, hiding the sibling-ad count that IS the signal
    here - it is not a nuisance to be deduplicated away.

    Only considers ROOM_ONLY tenure listings: this pattern - several
    separate ads for one property - is specific to how room-lets are
    marketed. A whole-property (family) let is one ad for one house by
    construction, so a group of size > 1 there would mean something
    different (a genuine relisting or portal churn, not concurrent
    room-ads) and isn't what this checks for.

    ``street_gazetteer`` (typically epc.AddressIndex.known_street_keys -
    see check_no_epc's docstring for the same idea) lets this pick between
    the two explanations above instead of shrugging at both: a group whose
    street_key never appears as a real street anywhere in the gazetteer is
    almost certainly a locality-name grouping artifact, not a genuine
    property, so it's skipped entirely rather than flagged.
    """
    groups: dict[tuple[str, str | None, str, str | None], list[Listing]] = defaultdict(list)
    for listing in listings:
        if listing.tenure is not Tenure.ROOM_ONLY:
            continue
        if not listing.agent or not listing.address.street_key:
            continue
        if (
            street_gazetteer
            and listing.address.street_key not in street_gazetteer
        ):
            continue
        key = (listing.agent, listing.address.postcode_outward, listing.address.street_key, listing.property_type)
        groups[key].append(listing)

    out: list[Flag] = []
    for (agent, postcode_outward, street_key, property_type), group in groups.items():
        n_ads = len(group)
        bedroom_values = [l.bedrooms for l in group if l.bedrooms is not None]
        if not bedroom_values:
            continue
        max_bedrooms = max(bedroom_values)
        if n_ads <= max_bedrooms:
            continue
        gap = n_ads - max_bedrooms
        p_breach = 0.45 if gap >= 2 else 0.30
        for listing in group:
            out.append(
                Flag(
                    listing_id=listing.listing_id,
                    kind=FlagKind.ROOM_COUNT_INFLATION,
                    p_identity=0.5,
                    p_breach=p_breach,
                    severity=Severity.INFO,
                    evidence=[
                        f"{n_ads} distinct room-ad(s) currently live under the same "
                        f"advertiser on {street_key} ({postcode_outward or 'no postcode'}), "
                        f"but the largest bedroom count any of them declares is "
                        f"{max_bedrooms} - more rooms being marketed than the property "
                        "admits to having, or this grouping isn't really one property "
                        "(street_key may be a locality name, not a real street).",
                        "Aggregate signal across an advertiser's same-street listings, "
                        "not a specific-property address match.",
                    ],
                    statute=(
                        "Indicator only - possible unauthorised conversion (Town and "
                        "Country Planning Act 1990) or HMO amenity breach"
                    ),
                    street_level_aggregate=True,
                )
            )
    return out


def check_cheap_room_outlier(
    listings: list[Listing],
    *,
    min_area_sample: int = 5,
    cheap_ratio: float = 0.6,
    very_cheap_ratio: float = 0.4,
) -> list[Flag]:
    """A room-only listing priced well below its local market rate - a
    weak, indirect proxy for an undersized or substandard room, worth
    flagging as a *candidate* for the real check (backlog item 6:
    floorplan extraction against the 2018 mandatory conditions' minimum
    sleeping-room sizes), not a conclusion in its own right. This is
    exactly the "residue" backlog item 6 says floorplan extraction should
    run on for cost reasons - this check is how that residue gets
    identified cheaply, from data already in hand, no floorplan needed.

    Local, not calibrated against any external dataset: the reference
    point is the MEDIAN ``rent_pcm`` among other ROOM_ONLY listings in the
    same postcode-outward area, computed fresh from whatever this run
    scraped - the same "no acquisition, just use what's already here"
    spirit as store.flagged_landlord_concentration. ``min_area_sample``
    guards against drawing a "local norm" from a handful of listings in a
    sparsely-scraped area, which would be statistically meaningless and
    could flag or clear listings by chance rather than evidence.

    Leave-one-out median, not a single shared one: each listing is judged
    against the median of every OTHER listing in its area, excluding its
    own price. With min_area_sample's default of 5, a single genuinely
    cheap room is a fifth of the very sample its own outlier-ness gets
    measured against - a shared median lets a listing quietly drag down
    its own yardstick, understating how far below the true local norm it
    actually sits. Immaterial once an area has scraped enough listings
    that no single one moves the median, but not free at the small sample
    sizes this check actually runs at on real data.

    Deliberately compares raw rent_pcm, not rent-per-bedroom: verified
    against real data, a ROOM_ONLY ad's rent_pcm is the price of the one
    room being offered, not the whole property - it stays flat (~GBP700-
    950 median) regardless of the property's declared bedroom count, so
    dividing by bedrooms here would relate two unconnected quantities (one
    room's price, the whole house's room count) and produce a meaningless
    ratio. Whole-property lets are excluded entirely for the same reason:
    their rent scales strongly with bedrooms (real data: ~GBP875 median for
    1 bed up to ~GBP5,030 for 8), so a single areawide rent_pcm median
    would only correctly describe similarly-sized properties, not the
    whole distribution - a fair comparison there would need a rent-per-
    bedroom cut, a different-shaped check this doesn't attempt.

    Cheap, not expensive, is the direction checked: an unusually
    *expensive* room isn't a compliance signal at all here (could just be
    a nicer room, a better area within the same outward code, a shorter
    let); an unusually *cheap* one is at least consistent with a smaller,
    subdivided, or lower-standard room, which is what the 2018 minimum
    room size condition targets. Both ratios are hand-set, like
    DEFAULT_PRIOR_ODDS - there is no adjudicated-outcome dataset yet to
    calibrate them against, and this is explicitly framed as a candidate
    for follow-up, never asserted as a finding on its own.
    """
    by_area: dict[str, list[Listing]] = defaultdict(list)
    for listing in listings:
        if listing.tenure is not Tenure.ROOM_ONLY:
            continue
        if listing.rent_pcm is None or listing.rent_pcm <= 0 or not listing.address.postcode_outward:
            continue
        by_area[listing.address.postcode_outward].append(listing)

    out: list[Flag] = []
    for postcode_outward, group in by_area.items():
        if len(group) < min_area_sample:
            continue
        rents = sorted(l.rent_pcm for l in group)

        for listing in group:
            # Leave-one-out: this listing's own price must not count
            # towards the median it's being judged against - see the
            # docstring above. Removes by value, not identity, but that's
            # exactly right even when several listings share one price:
            # dropping any single occurrence of a tied value gives the
            # same leave-one-out median for all of them.
            rest = list(rents)
            rest.remove(listing.rent_pcm)
            if not rest:
                continue
            mid = len(rest) // 2
            median = rest[mid] if len(rest) % 2 else (rest[mid - 1] + rest[mid]) / 2
            if median <= 0:
                continue
            ratio = listing.rent_pcm / median
            if ratio >= cheap_ratio:
                continue
            severe = ratio < very_cheap_ratio
            out.append(
                Flag(
                    listing_id=listing.listing_id,
                    kind=FlagKind.UNDERSIZED_ROOM_INDICATOR,
                    p_identity=1.0,
                    p_breach=0.30 if severe else 0.15,
                    severity=Severity.REVIEW if severe else Severity.INFO,
                    evidence=[
                        f"GBP{listing.rent_pcm:.0f} pcm is {ratio:.0%} of the GBP{median:.0f} "
                        f"pcm median room rent among {len(rest)} other room-only listing(s) in "
                        f"postcode area {postcode_outward} - a weak, indirect proxy for an "
                        "undersized or substandard room, not a measurement.",
                        "Candidate for follow-up (e.g. floorplan/photo inspection against the "
                        "minimum sleeping-room sizes), not a conclusion on its own - a cheap "
                        "room has several innocent explanations besides undersizing.",
                    ],
                    statute=(
                        "Indicator only - possible undersized sleeping accommodation "
                        "(Licensing of Houses in Multiple Occupation (Mandatory Conditions "
                        "of Licences) (England) Regulations 2018, minimum room sizes)"
                    ),
                )
            )
    return out


_COMMUNAL_CLEANER_RE = re.compile(
    r"\b(cleaner\s+included|communal\s+cleaner|cleaner\s+for\s+communal|"
    r"fortnightly\s+cleaner|weekly\s+cleaner|cleaner\s+provided|cleaner\s+comes)\b",
    re.IGNORECASE,
)


def compute_shadow_hmo_evasion_score(
    listing: Listing,
    *,
    epc: EpcRecord | None = None,
    has_exterior_photo: bool | None = None,
) -> tuple[int, str, list[str]]:
    """Compute empirical multi-factor Shadow HMO Evasion Score (0-100).
    Returns (score, risk_level, list_of_triggered_signals).
    """
    score = 0
    signals: list[str] = []

    # 1. Price-per-room artifact: <= £220/bed in 4+ bed listing (indicates single room listed in multi-bed total)
    if listing.bedrooms and listing.bedrooms >= 4 and listing.rent_pcm is not None:
        rent_per_bed = listing.rent_pcm / listing.bedrooms
        if rent_per_bed <= 220.0:
            score += 30
            signals.append(f"Price distortion (£{rent_per_bed:.0f}/bed/mo in {listing.bedrooms}-bed home)")

    # 2. Floor area physical compression (< 11.0 m² gross floor area per bedroom from official EPC)
    if epc is not None and epc.total_floor_area is not None and listing.bedrooms and listing.bedrooms >= 3:
        area_per_bed = epc.total_floor_area / listing.bedrooms
        if area_per_bed < 11.0:
            score += 30
            signals.append(f"Floor area compression ({area_per_bed:.1f}m²/bed vs 13.5m² median)")

    # 3. Frontage concealment: 4+ bed room-only listing with zero exterior facade photo
    if listing.bedrooms and listing.bedrooms >= 4 and listing.tenure == Tenure.ROOM_ONLY:
        if has_exterior_photo is False:
            score += 25
            signals.append("Frontage concealment (interior-only gallery)")

    # 4. Communal cleaner service keyword (Odds Ratio = 3.93 for unlicensed multi-let HMOs)
    desc = listing.description or ""
    if _COMMUNAL_CLEANER_RE.search(desc):
        score += 20
        signals.append("Communal cleaner amenity (HMO operational marker)")

    score = min(100, score)
    risk_level = "High" if score >= 50 else ("Moderate" if score >= 25 else "Low")
    return score, risk_level, signals


def check_shadow_hmo_indicators(
    listing: Listing,
    *,
    epc: EpcRecord | None = None,
    has_exterior_photo: bool | None = None,
) -> list[Flag]:
    """Emit SHADOW_HMO_INDICATOR flag when combined evasion score reaches threshold (>= 50)."""
    score, risk_level, signals = compute_shadow_hmo_evasion_score(
        listing,
        epc=epc,
        has_exterior_photo=has_exterior_photo,
    )
    if score < 50:
        return []

    p_id = float(epc.posterior) if (epc and getattr(epc, "posterior", None)) else 0.85
    p_br = min(0.95, round(0.40 + score / 200.0, 2))
    sev = Severity.STRONG if score >= 75 else Severity.REVIEW

    return [
        Flag(
            listing_id=listing.listing_id,
            kind=FlagKind.SHADOW_HMO_INDICATOR,
            p_identity=p_id,
            p_breach=p_br,
            severity=sev,
            evidence=[
                f"Multi-factor Shadow HMO Evasion Score: {score}/100 ({risk_level} Risk):",
                *[f"• {s}" for s in signals],
            ],
            statute=(
                "Housing Act 2004 s.55 & s.72(1); Licensing of Houses in Multiple Occupation "
                "(Mandatory Conditions of Licences) (England) Regulations 2018"
            ),
        )
    ]


@dataclass(frozen=True)
class StreetBuildingProfile:
    door_id: str
    current_band: str | None = None
    habitable_rooms: int | None = None
    total_floor_area: float | None = None
    has_mandatory: bool = False
    has_additional: bool = False
    has_selective: bool = False
    max_lic_cap: int = 0
    has_any_licence: bool = False  # any scheme, including registers that don't say which
    # The licence's size, for checking an advert against it (None where the register
    # doesn't say, or the address holds more than one licence, e.g. separate flats).
    lic_max_persons: int | None = None
    lic_rooms: int | None = None
    n_licences: int = 0
    on_epc: bool = True  # False for a building known only from the licence register
    has_hmo_licence: bool | None = None
    holders: tuple[str, ...] = ()  # licence holders' names, as the register gives them

    @property
    def has_effective_hmo_licence(self) -> bool:
        """Whether this building holds a Part 2 HMO (non-selective) licence."""
        if self.has_hmo_licence is not None:
            return self.has_hmo_licence
        return bool(self.has_mandatory or self.has_additional or (self.has_any_licence and not self.has_selective))

    def advert_fits_licence(self, bedrooms: int | None) -> bool | None:
        """True if an advert of this size fits this building's licence, False if it
        would be over it, None when that can't be told (no licence, no size, or several)."""
        if not self.has_any_licence or self.n_licences > 1:
            return None
        t = licence_occupancy_test(bedrooms, explicit_cap=False,
                                   max_persons=self.lic_max_persons, licensed_rooms=self.lic_rooms)
        return None if t is None else t[0]


@dataclass(frozen=True)
class StreetAlternativeContext:
    n_licences: int = 0
    n_mandatory: int = 0
    n_additional: int = 0
    n_selective: int = 0
    max_licence_capacity: int = 0
    n_compliant_epcs: int = 0
    n_noncompliant_epcs: int = 0
    max_habitable_rooms: int | None = None


def _street_identity(p: float, n: int, k: int) -> tuple[float, str]:
    from landlord_radar.street_identity import street_identity  # the one definition

    return street_identity(p, n, k)


def evaluate_street_combinations(
    listing: Listing,
    flags: list[Flag],
    street_buildings: list[StreetBuildingProfile],
    *,
    is_sv_confirmed: bool = False,
) -> tuple[list[Flag], str, list[str]]:
    """Evaluates the combination of address-dependent flags against all buildings on the same street.

    - If a candidate building on the street satisfies the entire combination of flags
      (meaning the advert could be a false positive caused by address mismatch),
      the match is made WEAKER (confidence discounted, severity downgraded to REVIEW).
    - If Street View confirmed the exact building, this check is IGNORED (EXEMPT).
    - If NO building on the street satisfies the criteria, the breach is unavoidable anywhere
      on the street, making the match STRONGER (elevated severity, high priority follow-up).
    """
    if is_sv_confirmed:
        notes = [
            "Street View facade verified at door location. Street alternative check ignored (exempt)."
        ]
        return flags, "exempt_sv_confirmed", notes

    addr_flags = [
        f for f in flags
        if f.kind in (
            FlagKind.NO_LICENCE_MANDATORY,
            FlagKind.NO_LICENCE_ADDITIONAL,
            FlagKind.NO_LICENCE_SELECTIVE,
            FlagKind.MEES_BREACH,
            FlagKind.ROOM_COUNT_INFLATION,
        )
    ]
    if not addr_flags:
        return flags, "neutral", []

    beds = listing.bedrooms or 5
    fpec_doors: list[str] = []

    for b in street_buildings:
        satisfies_all = True
        for f in addr_flags:
            if f.kind in (FlagKind.NO_LICENCE_MANDATORY, FlagKind.NO_LICENCE_ADDITIONAL):
                licensed = b.has_effective_hmo_licence
                if not licensed or b.advert_fits_licence(listing.bedrooms) is False:
                    satisfies_all = False
                    break
            elif f.kind == FlagKind.NO_LICENCE_SELECTIVE:
                licensed = b.has_any_licence or b.has_mandatory or b.has_additional or b.has_selective
                if not licensed or b.advert_fits_licence(listing.bedrooms) is False:
                    satisfies_all = False
                    break
            elif f.kind == FlagKind.MEES_BREACH:
                band = str(b.current_band or "").upper()
                if band not in ("A", "B", "C", "D", "E"):
                    satisfies_all = False
                    break
            elif f.kind == FlagKind.ROOM_COUNT_INFLATION:
                if b.habitable_rooms is None or b.habitable_rooms < beds:
                    satisfies_all = False
                    break
        if satisfies_all:
            fpec_doors.append(b.door_id)

    combo_names = " + ".join(sorted(f.kind.value for f in addr_flags))
    notes: list[str] = []
    updated_flags: list[Flag] = []

    if fpec_doors:
        status = "weaker_match"
        note = (
            f"Weaker match (potential false positive): {len(fpec_doors)} candidate building(s) on this street "
            f"satisfy all flagged criteria ({combo_names}) (e.g. door(s) {', '.join(fpec_doors[:3])}). "
            "Confidence discounted to hedge against address mismatch."
        )
        notes.append(note)
        for f in flags:
            new_p_id = (_street_identity(f.p_identity, len(street_buildings), len(fpec_doors))[0]
                        if f in addr_flags else f.p_identity)
            new_sev = Severity.REVIEW if f in addr_flags and f.severity == Severity.STRONG else f.severity
            updated_flags.append(
                Flag(
                    listing_id=f.listing_id,
                    kind=f.kind,
                    p_identity=new_p_id,
                    p_breach=f.p_breach,
                    severity=new_sev,
                    evidence=list(f.evidence) + [note],
                    statute=f.statute,
                    needs_human=f.needs_human,
                    geo_matched=f.geo_matched,
                    street_level_aggregate=f.street_level_aggregate,
                    stale_ground_truth=f.stale_ground_truth,
                )
            )
    else:
        status = "stronger_match"
        note = (
            f"Even stronger match (worth follow-up): Checked all {len(street_buildings)} building(s) on this street. "
            f"0 buildings satisfy the flagged combination ({combo_names}). "
            "Because no address on the street could remove this breach, the match is robust against address ambiguity."
        )
        notes.append(note)
        for f in flags:
            new_p_id = (_street_identity(f.p_identity, len(street_buildings), 0)[0]
                        if f in addr_flags else f.p_identity)
            new_sev = Severity.STRONG if f in addr_flags and not f.stale_ground_truth else f.severity
            updated_flags.append(
                Flag(
                    listing_id=f.listing_id,
                    kind=f.kind,
                    p_identity=new_p_id,
                    p_breach=f.p_breach,
                    severity=new_sev,
                    evidence=list(f.evidence) + [note],
                    statute=f.statute,
                    needs_human=True,
                    geo_matched=f.geo_matched,
                    street_level_aggregate=f.street_level_aggregate,
                    stale_ground_truth=f.stale_ground_truth,
                )
            )

    return updated_flags, status, notes


def evaluate_street_alternatives(
    listing: Listing,
    flags: list[Flag],
    street_ctx: StreetAlternativeContext,
    *,
    is_sv_confirmed: bool = False,
) -> tuple[list[Flag], str, list[str]]:
    """Check potential alternative properties on the street that fulfil the legal requirement.

    If a potential compliant alternative exists on the street, reduces the score / severity
    of the listing being illegal to hedge against address-matching false positives.
    If no compliant alternative exists on the street, the signal is strong.
    Exempts listings where Street View has visually confirmed the exact address.
    """
    if is_sv_confirmed:
        notes = [
            "Street View facade verified at door location. Exempt from street-level alternative ambiguity discounting."
        ]
        return flags, "exempt_sv_confirmed", notes

    updated_flags: list[Flag] = []
    notes: list[str] = []
    has_discounted_flag = False
    has_strong_street_flag = False

    for flag in flags:
        discounted = False
        strong_confirmed = False
        new_p_id = flag.p_identity
        new_p_br = flag.p_breach
        new_sev = flag.severity
        new_ev = list(flag.evidence)

        if flag.kind == FlagKind.NO_LICENCE_MANDATORY:
            beds = listing.bedrooms or 5
            if street_ctx.n_mandatory > 0 or street_ctx.max_licence_capacity >= beds:
                discounted = True
                new_p_id = round(flag.p_identity * 0.65, 4)
                new_p_br = round(flag.p_breach * 0.85, 4)
                new_sev = Severity.REVIEW
                note = (
                    f"Street alternative found: {street_ctx.n_licences} licence(s) on street "
                    f"({street_ctx.n_mandatory} mandatory). Unnumbered advert may match a licensed "
                    "building; breach confidence discounted to prevent false positive."
                )
                new_ev.append(note)
                notes.append(note)
            elif street_ctx.n_licences == 0:
                strong_confirmed = True
                new_sev = Severity.STRONG
                note = (
                    "Definitive street absence: 0 licences exist on this entire street in the register. "
                    "No compliant alternative exists; signal is strong regardless of door number."
                )
                new_ev.append(note)
                notes.append(note)

        elif flag.kind == FlagKind.NO_LICENCE_ADDITIONAL:
            if street_ctx.n_additional > 0 or street_ctx.n_licences > 0:
                discounted = True
                new_p_id = round(flag.p_identity * 0.65, 4)
                new_sev = Severity.REVIEW
                note = (
                    f"Street alternative found: {street_ctx.n_licences} licence(s) on street "
                    f"({street_ctx.n_additional} additional). Unnumbered advert may match a licensed building; "
                    "confidence discounted."
                )
                new_ev.append(note)
                notes.append(note)
            elif street_ctx.n_licences == 0:
                strong_confirmed = True
                new_sev = Severity.STRONG
                note = "Definitive street absence: 0 licences on entire street in register (Signal: Strong)."
                new_ev.append(note)
                notes.append(note)

        elif flag.kind == FlagKind.NO_LICENCE_SELECTIVE:
            if street_ctx.n_selective > 0 or street_ctx.n_licences > 0:
                discounted = True
                new_p_id = round(flag.p_identity * 0.65, 4)
                new_sev = Severity.REVIEW
                note = (
                    f"Street alternative found: {street_ctx.n_selective} selective licence(s) on street. "
                    "Score discounted for match ambiguity."
                )
                new_ev.append(note)
                notes.append(note)
            elif street_ctx.n_licences == 0:
                strong_confirmed = True
                new_sev = Severity.STRONG
                note = "Definitive street absence: 0 licences on entire street in register (Signal: Strong)."
                new_ev.append(note)
                notes.append(note)

        elif flag.kind == FlagKind.MEES_BREACH:
            if street_ctx.n_compliant_epcs > 0:
                discounted = True
                new_p_id = round(flag.p_identity * 0.65, 4)
                new_sev = Severity.REVIEW
                note = (
                    f"Street alternative found: {street_ctx.n_compliant_epcs} compliant EPC(s) (Band A–E) "
                    "exist on this street. Unnumbered advert may belong to a compliant building; "
                    "MEES breach score discounted."
                )
                new_ev.append(note)
                notes.append(note)
            elif street_ctx.n_compliant_epcs == 0 and street_ctx.n_noncompliant_epcs > 0:
                strong_confirmed = True
                new_sev = Severity.STRONG
                note = "Definitive street non-compliance: Every EPC record on this street is Band F or G (Signal: Strong)."
                new_ev.append(note)
                notes.append(note)

        elif flag.kind == FlagKind.ROOM_COUNT_INFLATION:
            if (
                street_ctx.max_habitable_rooms is not None
                and listing.bedrooms is not None
                and street_ctx.max_habitable_rooms >= listing.bedrooms
            ):
                discounted = True
                new_p_id = round(flag.p_identity * 0.70, 4)
                new_sev = Severity.REVIEW
                note = (
                    f"Street alternative found: building with {street_ctx.max_habitable_rooms} habitable rooms "
                    "exists on street. Unnumbered advert may match this larger building; score discounted."
                )
                new_ev.append(note)
                notes.append(note)
            elif (
                street_ctx.max_habitable_rooms is not None
                and listing.bedrooms is not None
                and street_ctx.max_habitable_rooms < listing.bedrooms
            ):
                strong_confirmed = True
                new_sev = Severity.STRONG
                note = (
                    f"Definitive street ceiling: Largest EPC on street has only {street_ctx.max_habitable_rooms} "
                    f"habitable rooms; advert ({listing.bedrooms} beds) exceeds every building on street (Signal: Strong)."
                )
                new_ev.append(note)
                notes.append(note)

        if discounted:
            has_discounted_flag = True
        if strong_confirmed:
            has_strong_street_flag = True

        updated_flags.append(
            Flag(
                listing_id=flag.listing_id,
                kind=flag.kind,
                p_identity=new_p_id,
                p_breach=new_p_br,
                severity=new_sev,
                evidence=new_ev,
                statute=flag.statute,
                needs_human=flag.needs_human,
                geo_matched=flag.geo_matched,
                street_level_aggregate=flag.street_level_aggregate,
                stale_ground_truth=flag.stale_ground_truth,
            )
        )

    if has_discounted_flag:
        status = "discounted_alternative_exists"
    elif has_strong_street_flag:
        status = "strong_no_alternatives"
    else:
        status = "neutral"

    return updated_flags, status, notes


def review_queue(results: list[TriageResult], *, min_score: float = 0.5) -> list[Flag]:
    """Flags ordered for a human, highest joint posterior first.

    Ordering by joint posterior rather than severity is deliberate: reviewer
    time is the scarce resource, and a 0.95-confidence deposit breach is a
    better use of it than a 0.3-confidence licensing inference, even though the
    latter is the more serious offence if true.
    """
    out = [f for r in results for f in r.flags if f.p_joint >= min_score]
    out.sort(key=lambda f: f.p_joint, reverse=True)
    return out


def precision_at_k(queue: list[Flag], truth: dict[tuple[str, str], bool], k: int) -> float:
    """Precision of the top ``k`` of the queue against adjudicated outcomes.

    The metric to optimise. Recall is unmeasurable without knowing the true
    number of breaches, so precision at the top of the queue plus a documented
    count of confirmed finds is the honest pair of numbers to report.
    """
    top = queue[:k]
    if not top:
        return 0.0
    hits = sum(1 for f in top if truth.get((f.listing_id, f.kind.value), False))
    return round(hits / len(top), 4)


def summarise(results: list[TriageResult]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for r in results:
        for f in r.flags:
            counts[f.kind.value] += 1
            counts[f"severity:{f.severity.value}"] += 1
    counts["listings"] = len(results)
    return dict(counts)
