"""Rigorous Bayesian probability calibration, survival freshness, and SV refutation fixes.

Provides deterministic, auditable calibration used both by live DuckDB exports
(`webapp.build_frontend_payload`) and standalone payload recalibration.
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import math
import re
import statistics
import urllib.parse
from collections import Counter
from pathlib import Path
from typing import Any

from uidgen.data import adjectives as _UIDGEN_ADJECTIVES, nouns as _UIDGEN_NOUNS

from landlord_radar.constants import (
    NATIONAL_UNLICENSED_SHARE, REGISTER_MAX_AGE_DAYS, REGISTER_MAX_EFFECTIVE_AGE_DAYS, p_unlicensed_given_not_found,
)
from landlord_radar.normalise import display_address, display_street, normalise_address
from landlord_radar.identity_fit import identity_bounds, identity_cap
from landlord_radar.register_staleness import still_unlicensed
from landlord_radar.street_identity import fitted_r, fitted_view_set, street_identity
from landlord_radar.sv_assets import public_door_run, short_house_label

PRS_EXEMPTIONS_URL = "https://www.view-energy-efficiency-exemptions.service.gov.uk/"
EPC_TYPE_OF_PROPERTY_URL = "https://find-energy-certificate.service.gov.uk/find-a-certificate/type-of-property"
FULL_UK_POSTCODE_RE = re.compile(r"^[A-Z]{1,2}\d[A-Z\d]?\s+\d[A-Z]{2}$", re.I)


def extract_full_postcode(*candidates: Any) -> str | None:
    """Return the first normalised full UK postcode (e.g. ``'L7 8XB'``), else ``None``."""
    for raw in candidates:
        if not raw:
            continue
        cleaned = " ".join(str(raw).strip().upper().split())
        if FULL_UK_POSTCODE_RE.match(cleaned):
            return cleaned
    return None


def build_epc_postcode_search_url(full_postcode: str | None) -> str:
    """Build a GOV.UK EPC search URL prefilled with a validated full UK postcode."""
    pc = extract_full_postcode(full_postcode)
    if pc:
        return (
            "https://find-energy-certificate.service.gov.uk/find-a-certificate/"
            f"search-by-postcode?postcode={urllib.parse.quote_plus(pc)}"
        )
    return EPC_TYPE_OF_PROPERTY_URL

# Statutory local housing authorities across England (296 lower-tier/unitary) and Wales (22 unitary).
ENGLAND_HOUSING_AUTHORITIES = 296
WALES_HOUSING_AUTHORITIES = 22
TOTAL_EW_HOUSING_AUTHORITIES = ENGLAND_HOUSING_AUTHORITIES + WALES_HOUSING_AUTHORITIES

_UIDGEN_ADJECTIVE_LIST: tuple[str, ...] = tuple(_UIDGEN_ADJECTIVES)
_UIDGEN_NOUN_LIST: tuple[str, ...] = tuple(_UIDGEN_NOUNS)

# Exponential hazard rate for council-register snapshot decay (per day).
# S(0)=1.00, S(30)=0.947, S(90)=0.850, S(180)=0.723; >180d hard-gated to 0.0.
FRESHNESS_LAMBDA_PER_DAY = 0.0018

RULE_CATALOG: dict[str, dict[str, str]] = {
    "no_licence_mandatory": {
        "category": "statutory",
        "family": "licence",
        "scope": "licence",
        "label": "Unlicensed Large Shared House (HMO, 5+ People)",
        "statute": "Housing Act 2004, Part 2 s.72",
        "plain_desc": (
            "Any shared home for five or more people from two or more households requires a mandatory council licence. "
            "We found no valid licence for this property on the council's register."
        ),
    },
    "no_licence_additional": {
        "category": "statutory",
        "family": "licence",
        "scope": "licence",
        "label": "Unlicensed Shared House (HMO, 3–4 People)",
        "statute": "Housing Act 2004, Part 2 s.72",
        "plain_desc": (
            "This council requires an additional licence for smaller shared homes of three or four people. "
            "We found no valid licence for this property on the council's register."
        ),
    },
    "no_licence_selective": {
        "category": "statutory",
        "family": "licence",
        "scope": "licence",
        "label": "Unlicensed Private Rental (Selective Area)",
        "statute": "Housing Act 2004, Part 3 s.95",
        "plain_desc": (
            "All private rentals in this designated zone must hold a council selective licence. "
            "We found no valid licence for this property on the council's register."
        ),
    },
    "mees_breach": {
        "category": "statutory",
        "family": "mees",
        "scope": "door",
        "label": "Cold Home (Energy Rating Band F or G)",
        "statute": "Energy Efficiency (Private Rented Property) Regs 2015, reg.23",
        "plain_desc": (
            "Landlords cannot legally let homes rated Band F or G unless they register a valid exemption. "
            "Official government records show an F or G energy certificate and no matching exemption."
        ),
    },
    "discriminatory_terms": {
        "category": "advisory",
        "family": "equality",
        "scope": "advert",
        "label": "Blanket Ban on Tenants on Benefits or with Children",
        "statute": "Renters' Rights Act 2025 ss.33-34 (from 1 May 2026); Equality Act 2010, s.19 before",
        "plain_desc": (
            "The advert refuses tenants claiming benefits or families with children. "
            "The Renters' Rights Act bans these blanket refusals from 1 May 2026."
        ),
    },
    "rental_bidding": {
        "category": "advisory",
        "family": "advert_terms",
        "scope": "advert",
        "label": "Invites Offers Above the Rent",
        "statute": "Renters' Rights Act 2025 s.56(3)(a) (from 1 May 2026)",
        "plain_desc": (
            "The advert asks tenants to bid above the stated monthly rent. "
            "From 1 May 2026, landlords and agents must advertise one fixed rent."
        ),
    },
    "rent_in_advance": {
        "category": "advisory",
        "family": "advert_terms",
        "scope": "advert",
        "label": "Asks for Months of Rent Up Front",
        "statute": "Renters' Rights Act 2025 ss.8-9 (from 1 May 2026)",
        "plain_desc": (
            "The advert asks the tenant to pay several months of rent before moving in. "
            "From 1 May 2026, demanding advance rent before a tenancy starts is prohibited."
        ),
    },
    "lapsed_licence": {
        "category": "statutory",
        "family": "licence_condition",
        "scope": "door",
        "label": "Expired Shared House (HMO) Licence",
        "statute": "Housing Act 2004, Part 2 s.72",
        "plain_desc": (
            "The council register shows an expired shared house licence for this address. "
            "No renewal appears in our copy of the register."
        ),
    },
    "over_occupancy": {
        "category": "statutory",
        "family": "licence_condition",
        "scope": "door",
        "label": "More Bedrooms Advertised Than Licence Allows",
        "statute": "Housing Act 2004, s.72(2)",
        "plain_desc": (
            "The advert offers more bedrooms than the property's council licence permits. "
            "Letting a house to more people than its licence allows is a breach."
        ),
    },
    "room_count_inflation": {
        "category": "indicative",
        "family": "indicative_room",
        "scope": "door",
        "label": "More Bedrooms Than Energy Certificate Shows",
        "statute": "Licensing of HMOs (Mandatory Conditions) Regs 2018",
        "plain_desc": (
            "The advert lists more bedrooms than the official energy certificate records as habitable rooms. "
            "It can also flag tight floor space below the 6.51 m² legal minimum per adult."
        ),
    },
    "undersized_room_indicator": {
        "category": "indicative",
        "family": "indicative_room",
        "scope": "advert",
        "label": "Unusually Cheap Room Rent (Small Room Risk)",
        "statute": "Licensing of HMOs (Mandatory Conditions) Regs 2018",
        "plain_desc": (
            "The room rent is below 55% of the local postcode median. "
            "Low rent is a warning sign of a partitioned box room, though not a measurement."
        ),
    },
    "shadow_hmo_indicator": {
        "category": "indicative",
        "family": "indicative_evasion",
        "scope": "advert",
        "label": "Hidden Shared House Pattern",
        "statute": "Housing Act 2004, Parts 2–3 (Evasion Risk)",
        "plain_desc": (
            "The advert matches pricing and layout patterns often seen in unlicensed shared homes. "
            "We treat this as an investigative lead rather than proof of a breach."
        ),
    },
}

from landlord_radar.metastreet import ALL_REGISTERS, register_url


def _build_council_register_urls() -> dict[str, str]:
    """Build official council HMO/licensing register URLs from live-verified portals."""
    urls: dict[str, str] = {}
    for reg in ALL_REGISTERS:
        if reg.available and reg.council not in urls:
            urls[reg.council] = register_url(reg)
    urls.update({
        "Bristol, City of": "https://maps.bristol.gov.uk/pinpoint/",
        "Camden": "https://opendata.camden.gov.uk/Housing/HMO-Licensing-Register/x43g-c2rf/data_preview",
        "Leicester": "https://data.leicester.gov.uk/explore/assets/public-register-of-licenced-hmos/view/",
        "Nottingham": (
            "https://www.nottinghamcity.gov.uk/information-for-residents/housing/"
            "private-rented-accommodation/information-for-landlords/licensing-for-landlords/"
            "mandatory-licensing-for-hmos"
        ),
        "Sheffield": "https://www.sheffield.gov.uk/housing/houses-multiple-occupation/hmo",
    })
    return urls


# Official council HMO register pages: Metastreet/Tascomi portals from metastreet.py
# plus live-verified non-Metastreet council register portals.
COUNCIL_REGISTER_URLS: dict[str, str] = _build_council_register_urls()

TIER_RANK: dict[str, int] = {
    "likely_illegal": 3,
    "high_priority": 2,
    "needs_review": 1,
    "downgraded": 0,
}

TIER_META: dict[str, dict[str, str]] = {
    "likely_illegal": {
        "label": "Likely Illegal",
        "detail": "A legal finding about the home at 50%+ (a missing licence on a register under 180 days old, or one "
                  "from the house's own records), with the house confirmed by Street View or no home on the street "
                  "that could make the let legal",
    },
    "high_priority": {
        "label": "High Priority",
        "detail": "A legal finding above 28%, the share of licensable HMOs in England that are unlicensed, or a "
                  "supporting finding at 60%+ about a house 85%+ certain, backed by another finding",
    },
    "needs_review": {
        "label": "Needs Verification",
        "detail": "20%+ with an active finding; not published, kept for an officer to check the door or register",
    },
    "downgraded": {
        "label": "Downgraded / Cleared",
        "detail": "Below 20%, refuted (by a Street View match to a licensed house, or an exemption), or paused "
                  "because the council register is missing or over 180 days old",
    },
}

_SWEEP_CHECKED_RE = re.compile(r"Checked all (\d+) building", re.IGNORECASE)
_SWEEP_COMPLIANT_RE = re.compile(r"(\d+) address\(es\) on this street (?:satisfy|could clear)", re.IGNORECASE)


def _n_live_kinds(flags: list[dict[str, Any]]) -> int:
    """Distinct finding kinds that actually score: not paused, not advisory, above zero."""
    return len({f.get("kind") for f in flags
                if f.get("status") != "paused" and not f.get("advisory_only")
                and f.get("category") != "advisory" and (f.get("p_joint") or 0) > 0})


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def register_freshness_survival(
    council: str | None,
    snapshot_date: str | None,
    age_days: int | None,
) -> tuple[float, str]:
    """Exponential hazard survival S(dt) = exp(-lambda * dt) for register freshness.

    Enforces the hard 180-day statutory snapshot gate (CLAUDE.md invariant 5).
    """
    if not council or council == "Unresolved" or not snapshot_date or age_days is None:
        return 0.0, "missing"
    age = max(0, int(age_days))
    if age > REGISTER_MAX_AGE_DAYS:
        return 0.0, "stale"
    survival = round(math.exp(-FRESHNESS_LAMBDA_PER_DAY * age), 4)
    if age <= 30:
        return survival, "fresh"
    if age <= 90:
        return survival, "aging"
    return survival, "old"


def bayesian_street_identity_posterior(
    p0: float,
    n_checked: int,
    k_compliant: int,
    *,
    scope: str = "licence",
    is_provisional: bool = False,
    holder_matches: int = 0,
    competing_lets: int = 1,
    legal_places: int | None = None,
    r: float | None = None,
) -> tuple[float, str]:
    """Identity for a street-only advert from the street sweep: see street_identity.

    n_checked is the number of homes that could be the advert, k_compliant how many of
    them could make it legal. Kept under this name for its callers."""
    return street_identity(p0, n_checked, k_compliant, r=r, holder_matches=holder_matches,
                           competing_lets=competing_lets, legal_places=legal_places,
                           is_provisional=is_provisional, scope=scope)


def resolve_council_register_url(council: str | None) -> str | None:
    """Return official council HMO/licensing register URL for a council label."""
    if not council or council == "Unresolved":
        return None
    if council in COUNCIL_REGISTER_URLS:
        return COUNCIL_REGISTER_URLS[council]
    for part in council.split(","):
        cleaned = part.strip()
        if cleaned in COUNCIL_REGISTER_URLS:
            return COUNCIL_REGISTER_URLS[cleaned]
    return None


def _sweep_context(prop: dict[str, Any]) -> tuple[int | None, int, int, int, int | None]:
    """(homes that could be the advert, how many could make it legal, of those how many
    have a holder with the advertiser's name, separate live lets competing for them,
    licences among those homes) from the structured sweep, else from the note of an
    older payload."""
    sw = prop.get("street_sweep")
    if isinstance(sw, dict) and sw.get("n_plausible") is not None:
        lets = prop.get("street_lets") or {}
        places = lets.get("places")
        return (int(sw["n_plausible"]), int(sw.get("n_compliant") or 0), int(sw.get("n_holder_match") or 0),
                int(lets.get("competing") or 1), None if places is None else int(places))
    n, k = _extract_sweep_counts(prop)
    return n, k, 0, 1, None


def _extract_sweep_counts(prop: dict[str, Any]) -> tuple[int | None, int]:
    note = str(prop.get("street_alternative_note") or "")
    m_checked = _SWEEP_CHECKED_RE.search(note)
    m_comp = _SWEEP_COMPLIANT_RE.search(note)
    n_checked = int(m_checked.group(1)) if m_checked else None
    k_comp = int(m_comp.group(1)) if m_comp else 0
    return n_checked, k_comp


def _recover_flag_p_breach(
    kind: str,
    qualifier: str,
    raw_score: float,
    top_p_identity: float,
    top_p_breach: float,
    max_p_joint: float,
    evasion_score: int | None = None,
) -> float:
    """Recover conditional breach probability p_breach for one parsed reason."""
    if kind == "shadow_hmo_indicator":
        score_val = float(evasion_score or 0)
        if score_val >= 80:
            return 0.65
        if score_val >= 60:
            return 0.50
        return 0.38
    if kind == "discriminatory_terms":
        # No floor: soft wording scored low stays low.
        return round(_clamp(raw_score, 0.0, 0.85), 4)
    # A fallback for flags whose own p_breach wasn't stored. No floors: a low score stays
    # low, and dividing by identity never assumes more identity than was recorded.
    if kind == "undersized_room_indicator":
        return round(_clamp(raw_score, 0.0, 0.45), 4)
    if abs(raw_score - max_p_joint) <= 0.025 and top_p_breach > 0 and qualifier != "provisional":
        return round(_clamp(top_p_breach, 0.0, 0.92), 4)
    est = raw_score / top_p_identity if top_p_identity > 0 else 0.0
    return round(_clamp(est, 0.0, 0.92 if qualifier != "provisional" else 0.68), 4)


# Street View narrowing the advert to a run of next-door houses. Only a confident
# single-house match earns the top identity (0.95); a run, however tight, stops below.
CLUSTER_MIN_CANDIDATES = 5  # fewer houses viewed and the run is most of what was looked at
CLUSTER_MIN_MASS = 0.50
CLUSTER_P_MAX = 0.90


def _door_range_label(cluster: dict[str, Any]) -> str:
    doors = [int(d) for d in cluster.get("doors") or []]
    street = display_street(cluster.get("street_key"), *(cluster.get("addresses") or []))
    if not doors:
        return street
    span = str(doors[0]) if len(doors) == 1 else f"{min(doors)}-{max(doors)}"
    return f"{span} {street}".strip()


def view_set_shares(
    sv: dict[str, Any], *, licensed_prior_weight: float = 1.0,
) -> list[tuple[dict[str, Any], float]] | None:
    """Probability that the let is each house in the confirmed match's view set.

    The shares come from the Street View sweep's photo-match posterior (fitted on the
    blind test), renormalised over the houses in view, optionally weighted by
    `licensed_prior_weight` (fitted `r`) on licensed houses. A neighbour the sweep
    didn't view can't be told apart from the matched house by the photo, so it gets
    the matched house's weight.
    """
    vs = sv.get("view_set") or {}
    houses = vs.get("houses") or []
    match = next((h for h in houses if h.get("role") == "match"), None)
    if match is None:
        return None
    w_match = match.get("vision_share")
    if w_match is None:
        w = [1.0 for _ in houses]
    else:
        w = [float(h["vision_share"]) if h.get("vision_share") is not None else float(w_match) for h in houses]
    if licensed_prior_weight > 1.0:
        for i, h in enumerate(houses):
            if h.get("licensed") is True:
                w[i] *= float(licensed_prior_weight)
    z = sum(w) or 1.0
    return [(h, x / z) for h, x in zip(houses, w)]


def matched_licence_over_occupancy(p: dict[str, Any]) -> dict[str, Any] | None:
    """The advert against the licence of the house Street View confirmed, if it's over it.

    Uses the same rule as a licence matched by address (triage.licence_occupancy_test):
    an advert with fewer rooms than the licence allows fits, and a bedroom count must
    exceed a persons limit by more than one. Nothing is claimed when the house holds
    licences for separate flats, or the register gives no size.
    """
    from landlord_radar.triage import licence_occupancy_test

    sv = p.get("sv_verification") or {}
    size = sv.get("door_licence_size") or {}
    if sv.get("status") != "confirmed_match" or not sv.get("door_licensed") or size.get("units") != 1:
        return None
    beds = p.get("bedrooms")
    t = licence_occupancy_test(int(beds) if beds is not None else None, explicit_cap=False,
                               max_persons=size.get("max_persons"), licensed_rooms=size.get("licensed_rooms"))
    if t is None or t[0]:
        return None
    house = sv.get("sv_reverse_address") or "the matched house"
    return {"p_breach": t[4], "note": (
        f"Street View matched the advert to {house}. That house is licensed for {t[2]} {t[3]}, "
        f"while the advert offers {t[1]} bedrooms. Bedroom count is only an indirect guide to occupancy, "
        "so this is a lead for the council to check rather than a confirmed breach.")}


def _confirmed_house_licensed(sv: dict[str, Any]) -> bool:
    """True when the house a confirmed Street View match names holds a council licence."""
    houses = (sv.get("view_set") or {}).get("houses") or []
    return any(h.get("role") == "match" and h.get("licensed") is True for h in houses)


def view_set_label(h: dict[str, Any], match_address: str | None = None) -> str:
    """'69 Stanley Park Avenue South' for a house in the view set, or a description of an unnamed one."""
    if h.get("door") is None:
        return "the unnumbered house next door"
    if h.get("address"):
        return short_house_label(h.get("door"), h.get("street_key"), h.get("address")) or f"door {h['door']}"
    from landlord_radar.normalise import display_street

    street = display_street(h.get("street_key"), match_address) if h.get("street_key") else None
    return f"{h['door']} {street}" if street else f"door {h['door']}"


def view_set_identity(sv: dict[str, Any], *, p_conf: float, kind: str, scope: str) -> tuple[float, str] | None:
    """Identity for a finding on a confirmed match, allowing for next-door houses in the photo.

    The let is the matched house or a neighbour in the same frame, with the shares from
    view_set_shares. The finding is about the matched house (its breach probability is
    scored separately), and holds for a neighbour only if that house fails the same
    test: no council licence for a licence finding, an EPC of band F or G for a MEES
    finding. A neighbour's other records (rooms, floor area) aren't assessed, so for
    other findings a neighbour never counts in the finding's favour:

        p = p_conf * sum(share_h for the houses h the finding holds for).

    p_conf, the chance that the let is one of the houses in view, stays the ceiling, so
    the maximum is reached only when every house in view fails the test.
    """
    pairs = view_set_shares(sv, licensed_prior_weight=fitted_r() if scope == "licence" else 1.0)
    if not pairs or len(pairs) < 2:
        return None

    def holds(h: dict[str, Any]) -> bool | None:
        if h.get("role") == "match":
            return True
        if scope == "licence":
            # An unnamed house can't be looked up on the licence register: unknown, not unlicensed.
            lic = h.get("licensed")
            return None if lic is None else not lic
        if kind == "mees_breach":
            band = (h.get("epc_band") or "").upper()
            return band in ("F", "G") if band else None
        return None

    covered = sum(x for h, x in pairs if holds(h))
    p = _clamp(float(p_conf), 0.0, 1.0) * covered
    m_addr = next((h.get("address") for h, _ in pairs if h.get("role") == "match"), None)

    def _disp(h: dict[str, Any]) -> str:
        return view_set_label(h, m_addr)

    nbrs = [h for h, _ in pairs if h.get("role") != "match"]
    names = " and ".join(_disp(h) for h in nbrs)
    against = [(h, x) for h, x in pairs if not holds(h)]
    if not against:
        if scope == "licence":
            test = "Neither neighbour holds a council licence." if len(nbrs) == 2 else "That neighbour does not hold a council licence either."
        else:
            test = "Both neighbours also have a Band F or G energy certificate." if len(nbrs) == 2 else "That neighbour also has a Band F or G energy certificate."
        houses = "houses next door" if len(nbrs) == 2 else "house next door"
        note = (f"The advert photo may also include the {houses} ({names}). "
                f"{test} The finding holds whichever house is let.")
    else:
        bits = []
        for h, x in against:
            st = holds(h)
            why = ("holds a council licence" if scope == "licence" and h.get("licensed")
                   else "has no address on record to check against the register"
                   if scope == "licence" and h.get("licensed") is None
                   else "has an energy rating of Band E or better" if st is False
                   else "has no energy certificate on record" if kind == "mees_breach"
                   else "has not had its own records checked")
            bits.append(f"{_disp(h)} {why}, with an estimated {x:.0%} chance of being the advertised home")
        note_body = ". ".join(bits)
        if note_body:
            note_body = note_body[0].upper() + note_body[1:]
        note = ("The advert photo may also include the house next door. " + note_body
                + ". This uncertainty reduces confidence in the finding.")
    return round(p, 4), note


def vision_cluster_identity(
    sv: dict[str, Any], *, p_old: float, p_in_set: float, requirement: str,
) -> tuple[float, str] | None:
    """Identity for a finding that holds for every house in Street View's best run.

    The vision posterior (streetview.candidate_cluster_summary, fitted on the blind
    test) gives `mass`, the probability that the advertised house is in the run of up
    to three next-door houses, given that it is among the houses viewed. `p_in_set`, the
    chance that it is among them at all, is taken as the address match's own identity,
    which can only understate it. Where the advertised house is in the run the finding
    holds outright (every house in it is unlicensed, or below band E); elsewhere the
    previous estimate stands:

        p = M + (1 - M) * p_old,   M = p_in_set * mass,   capped at CLUSTER_P_MAX.

    `requirement` is "unlicensed" or "below_e". Returns None when the run doesn't
    qualify, with the plain-English reason otherwise.
    """
    raw = sv.get("candidate_cluster")
    if not raw:
        return None
    try:
        info = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except (TypeError, ValueError):
        return None
    c = info.get("cluster") or {}
    doors = c.get("doors") or []
    mass = float(c.get("mass") or 0.0)
    n = int(info.get("n_candidates") or 0)
    if n < CLUSTER_MIN_CANDIDATES or not doors or len(doors) > 3 or mass < CLUSTER_MIN_MASS:
        return None
    if requirement == "unlicensed" and c.get("any_licensed"):
        return None
    if requirement == "below_e" and not c.get("all_below_e"):
        return None
    m = _clamp(float(p_in_set), 0.0, 1.0) * mass
    p_new = min(CLUSTER_P_MAX, m + (1.0 - m) * _clamp(float(p_old), 0.0, 1.0))
    what = "holds a council licence" if requirement == "unlicensed" else "has an energy rating of Band E or better"
    houses = "this house" if len(doors) == 1 else f"these {len(doors)} houses"
    note = (
        f"Street View narrowed the advert photo to {_door_range_label(c)}. "
        f"Those houses carry {mass:.0%} of the model's match weight across {n} houses checked. "
        f"None of {houses} {what}, so the finding applies across them. "
        "Only a single-house match could raise this estimate further."
    )
    return round(p_new, 4), note


def _view_set_posterior(sv: dict[str, Any], *, p_old: float, p_known: float,
                        requirement: str, licensed_prior_weight: float = 1.0) -> tuple[float, str] | None:
    """vision_posterior_identity with m, the chance the home is among the houses viewed,
    measured rather than assumed: p_known (the street, or the house, is right) times the
    share of adverts whose house their own photos show to be in the viewed set
    (street_identity.fitted_view_set). p is linear in v_in_set, so the lower of the two
    results at the interval's ends is the one that favours the landlord."""
    lo, _, hi = fitted_view_set()
    outs = [vision_posterior_identity(sv, p_old=p_old, p_in_set=p_known * v,
                                      requirement=requirement, licensed_prior_weight=licensed_prior_weight,
                                      v_in_set=v)
            for v in (lo, hi)]
    outs = [o for o in outs if o is not None]
    return min(outs, key=lambda o: o[0]) if outs else None


def vision_posterior_identity(
    sv: dict[str, Any], *, p_old: float, p_in_set: float, requirement: str,
    licensed_prior_weight: float = 1.0, v_in_set: float | None = None,
) -> tuple[float, str] | None:
    """Identity from Street View's photo-match probabilities over every house it viewed.

    Street View often can't pick one house out of a terrace, but it does give each
    viewed house a probability of being the one in the advert photo (the vision
    posterior, fitted on the blind test). When `v_in_set` is given, updates via the
    exact Law of Total Probability so P(unlicensed) cannot exceed P(right street).
    """
    raw = sv.get("candidate_cluster")
    if not raw:
        return None
    try:
        info = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except (TypeError, ValueError):
        return None
    cands = [c for c in info.get("candidates") or [] if c.get("posterior") is not None]
    if len(cands) < CLUSTER_MIN_CANDIDATES:
        return None

    def holds(c: dict[str, Any]) -> bool:
        if requirement == "unlicensed":
            return c.get("licensed") is False
        return str(c.get("epc_band") or "").upper() in ("F", "G")

    def prior_w(c: dict[str, Any]) -> float:
        p_w = float(c["posterior"])
        if requirement == "unlicensed" and c.get("licensed") is True and licensed_prior_weight > 1.0:
            p_w *= float(licensed_prior_weight)
        return p_w

    total = sum(prior_w(c) for c in cands) or 1.0
    q = sum(prior_w(c) for c in cands if holds(c)) / total
    m = _clamp(float(p_in_set), 0.0, 1.0)
    rem = 1.0 - (_clamp(float(v_in_set), 0.0, 1.0) if v_in_set is not None else m)
    p_new = min(CLUSTER_P_MAX, m * q + rem * _clamp(float(p_old), 0.0, 1.0))
    run = vision_cluster_identity(sv, p_old=p_old, p_in_set=p_in_set, requirement=requirement)
    if run is not None and p_new >= p_old:
        note = run[1]  # "Street View narrows the advert photo to ..." (the published door run)
    else:
        what = "no council licence" if requirement == "unlicensed" else "a Band F or G energy rating"
        other = "hold a council licence" if requirement == "unlicensed" else "hold a Band E or better energy rating"
        note = (f"Street View compared the advert photo against {len(cands)} houses on the street. "
                f"Houses with {what} account for {q:.0%} of the visual match weight, while {1 - q:.0%} "
                f"falls on houses that {other}.")
    return round(p_new, 4), note


def _door_of(address: Any) -> tuple[str, str] | None:
    """The building's door number ("49 Gilroy Road" -> ("49", ""); "Flat 5, 6 Ullet Road" -> ("6", "")), or None."""
    canon = normalise_address(str(address or ""))
    if canon.primary_number is None:
        return None
    return (str(canon.primary_number), str(canon.number_suffix or "").lower())


# A missing licence can only be shown by a register that lists that kind of licence.
# Registers that don't say which scheme a licence is under ("unknown") are HMO lists.
_SCHEMES_NEEDED = {
    "no_licence_mandatory": ("mandatory", "unknown"),
    "no_licence_additional": ("additional",),
    "no_licence_selective": ("selective",),
}


# Mandatory HMO licences each council reports having issued (MHCLG Local Authority
# Housing Statistics 2024-25, section F, f10a, position at 31 March 2025):
# https://www.gov.uk/government/statistical-data-sets/local-authority-housing-statistics-data-returns-for-2024-to-2025
# Where the loaded register holds fewer, a house missing from it may only be missing
# from our copy, so a missing-licence finding is scaled down by the shortfall.
LAHS_MANDATORY_LICENSED = {
    "Liverpool": 2393, "Nottingham": 2712, "Newham": 1678, "Redbridge": 998,
    "Waltham Forest": 413, "Camden": 316, "Leeds": 2938, "Birmingham": 2437,
}


def register_completeness(council: str, registers: dict[str, dict[str, Any]] | None,
                          scheme: str = "mandatory") -> float | None:
    """Measured share of the council's licences that our copy holds (None if unknown).

    Uses the register's measured completeness (register_quality: the lower of the
    official count and the issue-date gaps for HMO licences; issue-date gaps for other
    schemes) where present; otherwise the hand-entered official counts below.
    """
    reg = (registers or {}).get(council)
    measured = (reg or {}).get("completeness")
    if isinstance(measured, dict):
        v = measured.get("mandatory" if scheme == "mandatory" else "other")
        if v is not None:
            return float(v)
        if scheme != "mandatory":
            return None
    issued = LAHS_MANDATORY_LICENSED.get(council)
    if not reg or not issued or "scheme_counts" not in reg:
        return None
    counts = reg.get("scheme_counts") or {}
    held = int(counts.get("mandatory", 0)) + int(counts.get("unknown", 0))
    return round(min(1.0, held / issued), 4)


AUDIT_DIR = Path(__file__).resolve().parents[2] / "data" / "audits"
MISS_SHRINK = 200  # licences' worth of the pooled rate added to each council's own count


def load_address_miss_rates(audit_dir: Path | None = None) -> dict[str, Any]:
    """How often a licensed home, written as adverts write addresses, fails to find its own
    licence, from the latest audit's licensed-address placebo (run_audits.py): per council,
    shrunk towards the pooled rate, with licences that don't link to an EPC address (not
    testable directly) taking the hard-spelling rate. {} when no audit has run."""
    try:
        files = sorted((audit_dir or AUDIT_DIR).glob("audit-*.json"))
        lap = json.loads(files[-1].read_text()).get("licensed_address_placebo") or {} if files else {}
    except (OSError, ValueError, IndexError):
        return {}
    if not lap.get("n"):
        return {}
    pooled = float(lap.get("false_strong_rate") or 0.0)
    hard = float(lap.get("hard_false_strong_rate") or 0.0)
    linked = float(lap.get("share_licences_uprn_linked") or 1.0)
    out = {"pooled": round(linked * pooled + (1 - linked) * hard, 5), "by_council": {}}
    for c in lap.get("by_council") or []:
        n = int(c.get("n") or 0)
        own = (int(c.get("false_strong") or 0) + MISS_SHRINK * pooled) / (n + MISS_SHRINK)
        share = (int(c.get("n_uprn_linked") or 0) / c["n_licences"]) if c.get("n_licences") else linked
        out["by_council"][c["council"]] = round(share * own + (1 - share) * hard, 5)
    return out


_MISS_RATES_CACHE: dict[str, Any] | None = None


def cached_address_miss_rates() -> dict[str, Any]:
    global _MISS_RATES_CACHE
    if _MISS_RATES_CACHE is None:
        _MISS_RATES_CACHE = load_address_miss_rates()
    return _MISS_RATES_CACHE


def address_miss_rate(council: str | None, rates: dict[str, Any] | None = None) -> float:
    rates = cached_address_miss_rates() if rates is None else rates
    return float((rates.get("by_council") or {}).get(council or "", rates.get("pooled") or 0.0))


def default_completeness(registers: dict[str, dict[str, Any]] | None) -> float | None:
    """Completeness assumed for a register we can't measure: the median of the councils
    where we can (LAHS_MANDATORY_LICENSED with a loaded register). A "no licence on this
    street" finding is only as good as the register behind it, and an unmeasured
    register is not assumed to be complete."""
    councils = set(LAHS_MANDATORY_LICENSED) | set(registers or {})
    vals = sorted(v for c in councils if (v := register_completeness(c, registers)) is not None)
    if not vals:
        return None
    n = len(vals)
    return round(vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2, 4)


def _register_gap(kind: str, council: str, registers: dict[str, dict[str, Any]]) -> str | None:
    """Why the council's loaded register can't support this missing-licence finding, if it can't."""
    reg = registers.get(council)
    if reg is None:
        return f"Paused: no licence register is loaded for {council}, so a missing licence can't be checked."
    need = _SCHEMES_NEEDED.get(kind)
    if need and "schemes" in reg and not set(reg.get("schemes") or ()) & set(need):
        scheme = kind.removeprefix("no_licence_")
        return (f"Paused: the register loaded for {council} doesn't list {scheme} licences, "
                "so a missing one can't be checked.")
    return None


def recalibrate_property(prop: dict[str, Any], audit_date: str,
                         registers: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Recalibrate probabilities, SV refutations, and tier for one property record.

    `registers` (council -> loaded register, with its snapshot date and schemes) makes
    licence findings rest on the listing's own council's register only.
    """
    p = copy.deepcopy(prop)
    if registers is not None:
        # The listing's own council's register, not one that happens to share its
        # postcode district, sets the snapshot date.
        reg = registers.get(p.get("council") or "")
        snap = str(reg.get("snapshot_date") or "")[:10] if reg else ""
        p["register_snapshot_date"] = snap or None
        age = reg.get("age_days") if reg else None
        if age is None and snap:
            try:
                age = (dt.date.fromisoformat(str(audit_date)[:10]) - dt.date.fromisoformat(snap)).days
            except ValueError:
                age = None
        p["register_age_days"] = age
    sv = p.get("sv_verification") or {}
    sv_status = sv.get("status")
    # A "wrong house" verdict reached on EPC grounds (the advert's own Street View points
    # at a door whose EPC passes) says nothing about the licence finding unless that door
    # is itself licensed; a photo that doesn't match the house is different evidence.
    _sv_ev = str(sv.get("evidence_summary") or "")
    sv_epc_refutation = (
        sv_status == "refuted_wrong_uprn"
        and sv.get("door_licensed") is not None
        and any(t in _sv_ev for t in ("REFUTED MEES BREACH", "REFUTED EPC IMPUTATION", "REFUTED NEIGHBOUR IMPUTATION"))
        and "FRONTAGE MISMATCH" not in _sv_ev
    )
    street_alt = p.get("street_alternative_status") or "neutral"
    top_p_id = float(p.get("top_p_identity") or 0.0)
    top_p_br = float(p.get("top_p_breach") or 0.0)
    max_p_joint = float(p.get("max_p_joint") or 0.0)
    council = p.get("council") or "Unresolved"
    evasion_score = p.get("evasion_score")

    n_checked, k_comp, n_holder, n_competing, n_places = _sweep_context(p)
    # The sweep's starting point: identity before the export applied the sweep (which
    # top_p_identity already includes), so the sweep isn't counted twice.
    p_street = float((p.get("street_sweep") or {}).get("p_street") or top_p_id)
    # Fix vacuous 0-building street-wide confirmation from legacy payloads
    if street_alt == "stronger_match" and n_checked == 0:
        street_alt = "neutral"
        p["street_alternative_status"] = "neutral"
        p["street_alternative_label"] = "No Street Buildings Indexed"

    has_advert_door = bool(re.match(r"^\s*\d+[a-z]?\b", str(p.get("address") or "")))
    street_unreliable = (
        not has_advert_door
        and street_alt == "neutral"
        and p.get("street_alternative_label") in (
            "Map Pin Disagrees With The Street", "Street Not Found In This District", "No Street Buildings Indexed"
        )
    )

    freshness_factor, register_status = register_freshness_survival(
        council,
        p.get("register_snapshot_date"),
        p.get("register_age_days"),
    )
    # A licence absent from our copy ages: the council may have granted one since. The
    # chance it is still missing when the advert was first seen, from the council's own
    # export lag and grant rate (register_staleness), replaces the age-today decay and
    # the flat provisional discount for "no licence" findings. A register too old to
    # use is still paused (register_status), whatever the advert's date.
    absent_survival, absent_months, absent_fit = 1.0, 0.0, {}
    horizon_d, starts_later = None, False
    audit_d: dt.date | None = None
    try:
        audit_d = dt.date.fromisoformat(str(audit_date)[:10]) if audit_date else None
    except ValueError:
        audit_d = None
    try:
        snap_d = dt.date.fromisoformat(str(p.get("register_snapshot_date"))[:10]) if p.get("register_snapshot_date") else None
        seen_raw = p.get("advert_first_seen") or p.get("advert_last_seen")
        seen_d = dt.date.fromisoformat(str(seen_raw)[:10]) if seen_raw else None
        last_seen_raw = p.get("advert_last_seen") or p.get("advert_first_seen")
        last_seen_d = dt.date.fromisoformat(str(last_seen_raw)[:10]) if last_seen_raw else seen_d
        # A let advertised months ahead (a July student let seen in November) breaches
        # only if the house is still unlicensed when it starts: compare against last_seen
        # because "Available From: Today" is stamped as last_seen on scrape.
        start_d = dt.date.fromisoformat(str(p["advert_available_from"])[:10]) if p.get("advert_available_from") else None
        if start_d and last_seen_d and start_d > last_seen_d:
            horizon_d, starts_later = start_d, True
        absent_survival, absent_months, absent_fit = still_unlicensed(council, snap_d, horizon_d or seen_d)
    except ValueError:
        pass
    effective_stale = False
    if register_status not in ("missing", "stale") and absent_fit.get("effective_date"):
        try:
            eff_age = (dt.date.fromisoformat(str(audit_date)[:10])
                       - dt.date.fromisoformat(str(absent_fit["effective_date"])[:10])).days
        except ValueError:
            eff_age = 0
        if eff_age > REGISTER_MAX_EFFECTIVE_AGE_DAYS:
            register_status, effective_stale = "stale", True
    eff_raw = absent_fit.get("effective_date") or str(p.get("register_snapshot_date") or "")[:10]
    eff_label = _fmt_day(eff_raw) or eff_raw
    snap_label = _fmt_day(p.get("register_snapshot_date")) or str(p.get("register_snapshot_date") or "")[:10]
    stale_msg = (
        f"Paused: our copy of {council}'s register reflects licences issued up to {eff_label}, "
        f"which is over {REGISTER_MAX_EFFECTIVE_AGE_DAYS} days before this check."
        if effective_stale else
        f"Paused: our copy of {council}'s register from {snap_label} is {p.get('register_age_days')} days old, "
        "which exceeds our 180-day limit."
    )
    absence_freshness = 0.0 if register_status in ("missing", "stale") else absent_survival
    if absent_months > 0 and eff_label:
        if starts_later and horizon_d is not None:
            start_label = _fmt_day(horizon_d.isoformat()) or horizon_d.isoformat()
            start_verb = "was due to start on" if (audit_d is not None and horizon_d <= audit_d) else "starts on"
            absence_note = (
                f"Our copy of {council}'s register covers licences issued up to {eff_label}. "
                f"This tenancy {start_verb} {start_label}, {absent_months:.1f} months later. "
                f"We apply a rough {absent_survival:.0%} register-age discount based on past grant rates "
                "rather than claiming the property is guaranteed to be still unlicensed, and pending applications do not show here."
            )
        else:
            absence_note = (
                f"Our copy of {council}'s register covers licences issued up to {eff_label}. "
                f"We first recorded this advert {absent_months:.1f} months later. "
                f"We apply a rough {absent_survival:.0%} register-age discount based on past grant rates "
                "rather than claiming the property is still unlicensed with certainty, and pending applications do not show here."
            )
    else:
        absence_note = None
    p["register_effective_date"] = eff_raw or None
    p["absent_months"] = round(float(absent_months), 1)
    p["absent_survival"] = round(float(absent_survival), 4)
    p["advert_starts_later"] = bool(starts_later)
    if starts_later and horizon_d is not None:
        p["advert_start_date"] = horizon_d.isoformat()

    best_by_kind: dict[str, dict[str, Any]] = {}
    for entry in p.get("reasons_parsed") or []:
        kind = entry.get("kind")
        if not kind:
            continue
        prev = best_by_kind.get(kind)
        if prev is None or float(entry.get("score") or 0.0) > float(prev.get("score") or 0.0):
            best_by_kind[kind] = entry

    for kind in p.get("flag_kinds") or []:
        if kind not in best_by_kind:
            best_by_kind[kind] = {"kind": kind, "qualifier": "", "score": max_p_joint}

    # Street View pinned the advert to a licensed house: the "no licence" finding falls,
    # but the advert must still fit that licence. An advert offering more rooms than the
    # licence allows people is a finding against the house itself (s.72(2)).
    from_matched_house: dict[str, str] = {}
    flag_probs = dict(p.get("flag_probs") or {})
    over = matched_licence_over_occupancy(p)
    if over is not None and "over_occupancy" not in best_by_kind:
        best_by_kind["over_occupancy"] = {"kind": "over_occupancy", "qualifier": "", "score": 0.0}
        flag_probs["over_occupancy"] = {"p_breach": over["p_breach"]}
        from_matched_house["over_occupancy"] = over["note"]

    active_flags: list[dict[str, Any]] = []
    invalidated_flags: list[dict[str, Any]] = list(p.get("refuted_flags") or [])
    sv_refuted_any = False

    for kind, entry in best_by_kind.items():
        # A kind the catalogue doesn't know (fees, deposits, no EPC) is a note on the
        # advert, never a scored finding: nothing has measured how reliable it is.
        meta = RULE_CATALOG.get(
            kind,
            {
                "category": "advisory",
                "family": "other",
                "scope": "advert",
                "label": kind,
                "statute": "Housing Act 2004",
                "plain_desc": "",
            },
        )
        scope = meta["scope"]
        category = meta["category"]
        family = meta["family"]
        qualifier = entry.get("qualifier") or ""
        raw_score = float(entry.get("score") or 0.0)
        is_prov_flag = "provisional" in qualifier.lower()

        stored = flag_probs.get(kind)
        # Each finding starts from its own identity as triage scored it, so one finding
        # doesn't inherit another's (a licence finding's street-wide confidence isn't a
        # room-count finding's). top_p_identity is only a fallback for older payloads.
        own_id = float(stored["p_identity"]) if stored is not None and stored.get("p_identity") is not None else top_p_id
        if stored is not None and kind != "shadow_hmo_indicator":
            # The flag's own breach probability as triage scored it.
            p_breach = round(_clamp(float(stored["p_breach"]), 0.0, 0.95), 4)
        else:
            p_breach = _recover_flag_p_breach(
                kind, qualifier, raw_score, top_p_id, top_p_br, max_p_joint, evasion_score
            )
        if kind == "shadow_hmo_indicator" and p.get("shadow_model_prob") is not None:
            # The trained model's calibrated score replaces the hand-set score bands.
            p_breach = round(_clamp(float(p["shadow_model_prob"]), 0.05, 0.95), 4)

        refuted_reason: str | None = None
        paused_reason: str | None = None
        statute = meta["statute"]
        flag_freshness = 1.0
        refuted_by_matched_door = False
        identity_note: str | None = None
        f_c_used: float | None = None
        comp_measured: bool | None = None
        matched_door = sv.get("sv_reverse_address") or "the matched house"
        if sv_status == "confirmed_match" and scope == "licence" and sv.get("door_any_licence") and not sv.get("door_licensed"):
            # The council has licensed this house under a selective licence. A let that
            # looks like an HMO may need an HMO licence instead, but that is a question for
            # the council about a licensed home, not a home with no licence.
            refuted_reason = (
                f"Street View matched the advert to {matched_door}, which holds a selective licence; "
                f"whether it needs an HMO licence instead is for the council."
            )
            refuted_by_matched_door = True
        elif sv_status == "confirmed_match" and scope == "licence" and (sv.get("door_licensed") or _confirmed_house_licensed(sv)):
            # Street View pinned the advert to a door that is on the council register
            # (by address, or by UPRN for registers that carry one).
            refuted_reason = f"Street View matched the advert to {matched_door}, which holds a council licence."
            refuted_by_matched_door = True
        elif (sv_status == "confirmed_match" and scope == "door" and kind not in from_matched_house
              and sv.get("match_source") in ("street_sweep", "door_number")):
            # The finding was worked out from the first suggested house's records; the
            # advert turned out to be a different house, so it can't be carried over.
            refuted_reason = (
                f"This finding came from the records of the first suggested house; "
                f"Street View matched the advert to {matched_door} instead."
            )
            refuted_by_matched_door = True
        elif sv_epc_refutation and scope == "licence" and sv.get("door_licensed"):
            refuted_reason = (
                f"The advert's own Street View points at {matched_door}, which holds a council licence."
            )
            refuted_by_matched_door = True

        exemption_code = p.get("hmo_exemption_code")
        exemption_reason = p.get("hmo_exemption_reason")
        if refuted_by_matched_door:
            p_id_eff = 0.0
        elif exemption_code == "pbsa_or_social_landlord" and kind in (
            "no_licence_mandatory",
            "no_licence_additional",
            "no_licence_selective",
        ):
            refuted_reason = str(
                exemption_reason
                or "Excluded under Housing Act 2004 Schedule 14 (PBSA or registered social landlord)."
            )
            p_id_eff = 0.0
        elif exemption_code == "resident_landlord" and kind in (
            "no_licence_mandatory",
            "no_licence_additional",
        ):
            refuted_reason = str(
                exemption_reason
                or "Excluded under Housing Act 2004 Schedule 14 para 6 (resident landlord, no more than two others)."
            )
            p_id_eff = 0.0
        elif exemption_code == "resident_landlord" and kind == "no_licence_selective":
            # Part 3 reaches a house only when the whole of it is let (s.79(2)(b)); the
            # landlord's own home, with lodgers, is not.
            refuted_reason = ("Outside selective licensing: the advert says the landlord lives in the home, and "
                              "Part 3 applies only where the whole house is let (Housing Act 2004 s.79(2)(b)).")
            p_id_eff = 0.0
        elif exemption_code == "single_family_only" and kind in (
            "no_licence_mandatory",
            "no_licence_additional",
        ):
            refuted_reason = str(
                exemption_reason
                or "Excluded under Housing Act 2004 s.254 (single-family household, no sharers)."
            )
            p_id_eff = 0.0
        elif scope == "advert":
            p_id_eff = 1.0
            if kind == "shadow_hmo_indicator" and sv_status == "refuted_wrong_uprn":
                p_breach = round(p_breach * 0.72, 4)
        elif scope == "licence":
            flag_freshness = absence_freshness
            solid_sweep = (
                street_alt == "stronger_match"
                and not is_prov_flag
                and (n_checked is None or n_checked > 0)
            )
            # Identity is built in one order, each step once: the street sweep, then Street
            # View, then the photo's probabilities over the houses it viewed, then the
            # provisional-register discount (x0.85) last.
            if solid_sweep:
                if n_checked is not None and n_checked > 0:
                    p_sweep, _ = bayesian_street_identity_posterior(
                        p_street, n_checked, 0, scope="licence", is_provisional=False
                    )
                else:
                    p_sweep = p_street
            elif street_alt == "weaker_match":
                # An unknown home count is the fewest homes the note allows (the compliant
                # ones plus this one), which gives the lowest identity, not an assumed 20.
                eff_k = k_comp if k_comp > 0 else 1
                eff_n = n_checked if (n_checked is not None and n_checked > 0) else eff_k + 1
                p_sweep, _ = bayesian_street_identity_posterior(
                    p_street, eff_n, eff_k, scope="licence", is_provisional=False,
                    holder_matches=n_holder, competing_lets=n_competing, legal_places=n_places,
                )
            elif street_alt == "stronger_match":
                # No compliant home on the street, but the register is provisional: the
                # street's own confidence, not promoted (the discount comes below).
                p_sweep = p_street
            else:
                p_sweep = own_id

            if solid_sweep:
                p_id_eff = p_sweep
            elif sv_status == "confirmed_match":
                # On a mixed street (other homes hold HMO licences), a confirmed unlicensed
                # door rests on the confirmed-door measurement rather than the street-level
                # measurement; only when zero homes on the street could clear it does the
                # higher of the two ceilings apply.
                zero_lic_street = (
                    street_alt == "stronger_match"
                    or (street_alt == "exempt_sv_confirmed" and (p.get("register_extract") or {}).get("n_licences") == 0)
                )
                base_cap = identity_cap("licence", confirmed=False)
                conf_cap = identity_cap("licence", confirmed=True)
                start_cap = max(base_cap, conf_cap) if zero_lic_street else conf_cap
                p_id_eff = start_cap if sv.get("door_licensed") is False else own_id
                vsi = view_set_identity(sv, p_conf=p_id_eff, kind=kind, scope=scope)
                if vsi is not None:
                    p_id_eff, identity_note = vsi
            elif sv_epc_refutation:
                # Street View ruled out the EPC record, not the licence finding: the door
                # it points at was checked against the register (door_licensed) and is
                # not on it, so the licence evidence stands as the sweep left it, not at
                # the refuted house's identity.
                p_id_eff = p_sweep
            elif sv_status == "refuted_wrong_uprn":
                # Not a street sweep and the house refuted: nothing is left to rest on.
                p_id_eff = 0.0
                paused_reason = paused_reason or (
                    "Paused: Street View ruled out the suggested house and no street-wide check could settle the remaining homes."
                )
            else:
                p_id_eff = p_sweep

            if (is_prov_flag and p_id_eff == own_id and register_status != "stale"
                    and "PROVISIONAL:" in " ".join(str(x) for x in (p.get("evidence") or []))):
                # second_pass_stale_flags already multiplied absence.p_unlicensed by a discount.
                flag_freshness = 1.0

            allow_vision_posterior = (
                not street_unreliable
                and sv_status != "confirmed_match"
                and (sv_status != "refuted_wrong_uprn" or sv_epc_refutation)
                and not sv.get("door_any_licence")
            )
            if allow_vision_posterior:
                cl = _view_set_posterior(
                    sv, p_old=p_id_eff, p_known=p_street, requirement="unlicensed",
                    licensed_prior_weight=fitted_r(),
                )
                if cl is not None:
                    # The photo's probabilities can lower a finding or lift within street limits,
                    # but on a mixed street (weaker_match) never exceed NATIONAL_UNLICENSED_SHARE.
                    p_id_eff, identity_note = cl[0], cl[1]
                    if street_alt == "weaker_match":
                        p_id_eff = min(p_id_eff, NATIONAL_UNLICENSED_SHARE)
                    if street_alt in ("stronger_match", "weaker_match"):
                        # The finding can't be likelier than the street being right.
                        p_id_eff = min(p_id_eff, p_street)

            if (street_unreliable and sv_status != "confirmed_match"
                    and not (p.get("street_sweep") or {}).get("scope") == "door"):
                # The street the advert names can't be relied on (not a street here, a
                # pin far from it, nothing indexed): no street-wide claim is made.
                p_id_eff = 0.0

            # A provisional finding (advert seen after the copy) is no longer discounted by a
            # flat factor here: absence_freshness prices exactly that, from the council's
            # own grant rate and how long after the copy the advert appeared.

            sol = p.get("street_over_licence")
            comp_used = None
            comp_measured = None
            f_c_used = None
            if sol and street_alt == "stronger_match" and kind.startswith("no_licence_"):
                # Every building on the street is either unlicensed or licensed for fewer
                # people than the advert offers. Either way the let is unlawful, but which
                # offence depends on the house, so the weaker of the two breaches is used.
                p_breach = round(min(p_breach, float(sol["p_breach"])), 4)
                statute = f"{meta['statute']} (or s.72(2) if over its licence limit)"
                identity_note = ((identity_note + " ") if identity_note else "") + (
                    f"{sol['n']} houses on this street hold a licence, each for fewer than the advert needs "
                    f"(largest allows {sol['largest']} {sol['basis']}). If this advert is one of those homes, "
                    "letting over its licence limit is still an offence, so we apply the lower breach estimate.")
            if registers is not None and kind in _SCHEMES_NEEDED:
                paused_reason = _register_gap(kind, council, registers)
            if kind.startswith("no_licence_"):
                scheme = "mandatory" if kind == "no_licence_mandatory" else "other"
                comp = register_completeness(council, registers, scheme)
                # A licence we hold can still be missed by matching the advert's address to
                # it (measured by the licensed-address placebo): a home is "found" only if its
                # licence is in our copy and matched, so a complete copy is not certainty.
                miss = address_miss_rate(council)
                if comp is not None:
                    comp_measured = True
                    comp = comp * (1.0 - miss)
                if comp is not None and comp < 1.0:
                    f_c = p_unlicensed_given_not_found(comp)
                    comp_used, f_c_used = round(comp, 4), round(f_c, 4)
                    p_breach = round(p_breach * f_c, 4)
                    identity_note = ((identity_note + " ") if identity_note else "") + (
                        f"Our copy of {council}'s register accounts for an estimated {comp:.0%} of its licences "
                        f"after allowing for address-matching misses of {miss:.1%}. Assuming roughly "
                        f"{NATIONAL_UNLICENSED_SHARE:.0%} of licensable HMOs in England are unlicensed, "
                        f"we scale this estimate down to {f_c:.0%} of its initial value.")
                elif comp is None and registers is not None and council in registers:
                    comp = default_completeness(registers)
                    comp = comp * (1.0 - miss) if comp is not None else None
                    if comp is not None and comp < 1.0:
                        comp_measured = False
                        f_c = p_unlicensed_given_not_found(comp)
                        comp_used, f_c_used = round(comp, 4), round(f_c, 4)
                        p_breach = round(p_breach * f_c, 4)
                        identity_note = ((identity_note + " ") if identity_note else "") + (
                            f"We cannot directly measure how complete our copy of {council}'s register is, "
                            f"so we assume it holds {comp:.0%} of licences using the median across measured councils. "
                            f"We scale the licence-required estimate down to {f_c:.0%} to reflect this uncertainty.")
            if paused_reason is not None:
                pass
            elif register_status == "missing":
                paused_reason = "Paused: council unresolved or no HMO register snapshot indexed yet."
            elif register_status == "stale":
                paused_reason = (
                    stale_msg
                )
        elif kind in from_matched_house:
            # Street View named the house and the register gives its licence's size.
            p_id_eff = 1.0  # Street View named the house; the measured cap applies below
            vsi = view_set_identity(sv, p_conf=p_id_eff, kind=kind, scope=scope)
            if vsi is not None:
                p_id_eff = vsi[0]
            identity_note = from_matched_house[kind]
            # A licence can be varied, so the finding is only as current as the register.
            flag_freshness = freshness_factor
            if register_status == "missing":
                paused_reason = "Paused: no licence register snapshot indexed for this council."
            elif register_status == "stale":
                paused_reason = (
                    stale_msg
                )
        else:  # scope == "door"
            cl = None
            if kind == "mees_breach" and sv_status != "confirmed_match":
                cl = _view_set_posterior(
                    sv, p_old=0.0 if sv_status == "refuted_wrong_uprn" else own_id,
                    p_known=own_id, requirement="below_e",
                )
            if cl is not None:
                # Weighted by the photo's probabilities over the houses viewed, so the MEES
                # finding can stand even though the first suggested house may be wrong, and
                # falls when the photo leans towards houses rated E or better.
                p_id_eff, identity_note = cl
            elif sv_status == "refuted_wrong_uprn":
                p_id_eff = 0.0
                sv_refuted_any = True
                sv_addr = sv.get("sv_reverse_address") or "another building"
                refuted_reason = (
                    f"Refuted by Street View: camera ray/photo showed the matched EPC/UPRN ({sv_addr}) "
                    "belongs to a different door."
                )
            elif sv_status == "confirmed_match":
                p_id_eff = 1.0  # the measured cap for confirmed houses applies below
                vsi = view_set_identity(sv, p_conf=p_id_eff, kind=kind, scope=scope)
                if vsi is not None:
                    p_id_eff, identity_note = vsi
            else:
                # A closer UPRN with no EPC (has_blind_spot) is surfaced, not scored:
                # uprn.geo_match_epc measured a discount for it as an over-correction.
                p_id_eff = own_id
                if street_alt == "weaker_match" and (p.get("street_sweep") or {}).get("scope") == "door":
                    eff_k = k_comp if k_comp > 0 else 1
                    eff_n = n_checked if (n_checked is not None and n_checked > 0) else eff_k + 1
                    p_id_eff, _ = bayesian_street_identity_posterior(
                        own_id, eff_n, eff_k, scope="door", is_provisional=False,
                    )

            if kind in ("lapsed_licence", "over_occupancy"):
                flag_freshness = freshness_factor
                if register_status == "missing":
                    paused_reason = "Paused: no licence register snapshot indexed for this council."
                elif register_status == "stale":
                    paused_reason = stale_msg

        if kind == "mees_breach":
            # This finding's own evidence (stored per flag by the export), not the top
            # flag's; matched case-insensitively, as triage writes "not checked".
            own_ev = (stored or {}).get("evidence") if stored is not None else None
            ev_text = " ".join(str(x) for x in (own_ev if own_ev else (p.get("evidence") or []))).lower()
            if "exemptions register not checked" in ev_text and not paused_reason:
                # A registered exemption would defeat the finding, so it waits for that check.
                paused_reason = "Paused: the MEES exemptions register hasn't been checked for this home."
            if "does not match the matched record's band" in ev_text:
                # The advert's own EPC band contradicts the record: maybe not this house.
                p_id_eff = min(p_id_eff, 0.5)
                identity_note = ("The advert's own EPC band doesn't match the matched record's, "
                                 "so the record may be for a different home.")

        # The measured ceiling for this kind of finding (identity_fit): however the
        # identity was reached, it can't claim more than such findings have earned when
        # checked. A licence finding on a house Street View confirmed and found
        # unlicensed may rise to the confirmed-house rate, if that is the higher.
        p_before_cap = _clamp(p_id_eff, 0.0, 1.0)
        id_bounds: tuple[float, float] | None = None
        if scope != "advert":
            licence_door = (scope == "licence" and sv_status == "confirmed_match"
                            and sv.get("door_licensed") is False)
            confirmed_house = sv_status == "confirmed_match" and (scope != "licence" or kind in from_matched_house)
            if scope == "licence" and kind not in from_matched_house:
                base_cap = identity_cap("licence", confirmed=False)
                conf_cap = identity_cap("licence", confirmed=True)
                zero_lic_street = (
                    street_alt == "stronger_match"
                    or (street_alt == "exempt_sv_confirmed" and (p.get("register_extract") or {}).get("n_licences") == 0)
                )
                cap = (max(base_cap, conf_cap) if zero_lic_street else conf_cap) if licence_door else base_cap
                p_capped = min(p_id_eff, cap)
                id_bounds = identity_bounds("licence", confirmed=False)
                if licence_door:
                    conf_b = identity_bounds("licence", confirmed=True)
                    if not zero_lic_street:
                        id_bounds = conf_b
                    elif conf_b and (id_bounds is None or conf_b[0] > id_bounds[0]):
                        id_bounds = conf_b
            else:
                cap = identity_cap("house", confirmed=confirmed_house)
                id_bounds = identity_bounds("house", confirmed=confirmed_house)
                if cap <= 0.0 and id_bounds is None:
                    # Unmeasured route (n == 0 in identity_fit): pause instead of clamping p_identity to 0%.
                    p_capped = p_id_eff
                    paused_reason = paused_reason or (
                        "Paused: single-house record matching has not yet been validated against ground-truth outcomes."
                    )
                else:
                    p_capped = min(p_id_eff, cap)
            if p_capped < p_id_eff - 1e-9:
                what = ("a Street View house match" if confirmed_house
                        else "a missing-licence street check" if scope == "licence" else "a single-house record match")
                identity_note = ((identity_note + " ") if identity_note else "") + (
                    f"We cap this house-match estimate at {p_capped:.0%} based on how often {what} "
                    "identifies the correct home in validation tests.")
            p_id_eff = p_capped
        p_id_eff = round(_clamp(p_id_eff, 0.0, 1.0), 4)
        # The upper end scales the same estimate by how far the fitted rate could rise.
        p_id_hi = (
            max(p_id_eff, round(_clamp(p_id_eff * id_bounds[1] / id_bounds[0], 0.0, 0.98), 4))
            if (id_bounds is not None and id_bounds[0] > 0.0 and p_id_eff > 0.0)
            else p_id_eff
        )
        is_advisory = category == "advisory" or kind == "discriminatory_terms"
        # The Shadow HMO signature is hand-scored and its model learns from this
        # pipeline's own outputs, so it is shown as a reason to look closer and never
        # scores (a model "lead" is set separately and only reaches the review queue).
        p_joint_cal = 0.0 if (paused_reason or is_advisory or kind == "shadow_hmo_indicator") else round(_clamp(p_id_eff * p_breach * flag_freshness, 0.0, 0.98), 4)
        p_joint_ci95 = (
            None
            if (paused_reason or is_advisory or kind == "shadow_hmo_indicator")
            else [
                p_joint_cal,
                round(_clamp(p_id_hi * p_breach * flag_freshness, 0.0, 0.98), 4),
            ]
        )

        item = {
            "kind": kind,
            "label": meta["label"],
            "category": "advisory" if is_advisory else category,
            "family": family,
            "scope": scope,
            "statute": statute,
            "qualifier": qualifier,
            "p_identity": p_id_eff,
            "identity_note": identity_note,
            "p_breach": p_breach,
            "freshness_factor": round(flag_freshness, 4),
            **({"staleness_note": absence_note} if scope == "licence" and absence_note else {}),
            **({"completeness_factor": f_c_used, "completeness_measured": comp_measured} if scope == "licence" and f_c_used is not None else {}),
            "p_joint": p_joint_cal,
            **({"p_joint_ci95": p_joint_ci95} if p_joint_ci95 is not None else {}),
            "raw_score": round(raw_score, 4),
            "status": "paused" if paused_reason else "active",
            "refuted_reason": refuted_reason or paused_reason,
            "ml_discovery": bool(entry.get("ml_discovery")),
            **({"advisory_only": True} if is_advisory else {}),
        }

        if refuted_reason and (sv_status == "refuted_wrong_uprn" or exemption_code or refuted_by_matched_door):
            already_listed = any(rf.get("kind") == kind for rf in invalidated_flags)
            if not already_listed:
                is_exempt = bool(exemption_code) and not refuted_by_matched_door
                invalidated_flags.append({
                    "kind": kind,
                    "title": (
                        f"{meta['label']} — Statutory Exemption"
                        if is_exempt
                        else f"{meta['label']} — Refuted by Street View"
                    ),
                    "badge": "Statutory Exemption" if is_exempt else "Refuted via Door Verification",
                    "reason": refuted_reason,
                    "p_joint_before": round(raw_score, 4),
                })
        else:
            active_flags.append(item)

    # Revert wrong door address whenever Street View refuted the matched UPRN
    # (unless an exact ray-confirmed EPC door explicitly refuted an imputed MEES flag).
    has_ray_epc_door = bool(p.get("is_mees_refuted") and int(p.get("epc_match_rank") or 0) >= 2 and p.get("epc_address"))
    if sv_status == "refuted_wrong_uprn" and not has_ray_epc_door:
        if p.get("determined_address") and p.get("determined_address") != p.get("address"):
            sv["rejected_epc_address"] = p.get("determined_address")
        p["determined_address"] = p.get("address")
        p["determined_postcode_type"] = "street_district"
        if p.get("postcode_outward"):
            p["determined_postcode"] = p.get("postcode_outward")
        if sv_refuted_any:
            p["sv_refutation_fixed"] = True

    # A confirmed Street View match names the house. It replaces an address reached
    # another way (the EPC record or door nearest the pin), and a certificate for a
    # different door no longer describes this house.
    matched = str(sv.get("sv_reverse_address") or "").strip()
    if sv_status == "confirmed_match" and matched and matched != "Target Building":
        if _door_of(p.get("determined_address")) != _door_of(matched):
            p["determined_address"] = matched
            p["determined_postcode_type"] = "exact_door"
        if p.get("epc_address") and _door_of(p["epc_address"]) != _door_of(matched):
            pc = extract_full_postcode(p.get("full_postcode"), p.get("epc_postcode"), p.get("determined_postcode"))
            for k in ("epc_address", "epc_lmk_key", "epc_current_band"):
                p[k] = None
            p["epc_url"] = build_epc_postcode_search_url(pc)
            p["epc_link_text"] = f"GOV.UK EPC search for {pc} ↗" if pc else "GOV.UK EPC search ↗"
            p["epc_btn_text"] = f"Official EPC search ({pc}) ↗" if pc else "Official EPC search ↗"

    # The Shadow HMO signature and advisory wording notes ('No DSS') never adjust
    # property probabilities or tiers; extract them before scoring.
    advisory_flags = [
        f for f in active_flags if f.get("category") == "advisory" or f.get("kind") == "discriminatory_terms"
    ]
    if advisory_flags:
        active_flags = [f for f in active_flags if f not in advisory_flags]
    shadow_flag = next((f for f in active_flags if f["kind"] == "shadow_hmo_indicator"), None)
    if shadow_flag is not None:
        active_flags.remove(shadow_flag)
    active_flags.sort(key=lambda f: (-f["p_joint"], 0 if f["category"] == "statutory" else 1))

    # The strongest single statutory finding. Findings about one home aren't
    # independent (they share its identity, its occupancy and its register), so they
    # are never combined into something surer than the best of them.
    p_statutory = round(min(0.98, max((f["p_joint"] for f in active_flags
                                       if f["category"] == "statutory" and f["p_joint"] > 0), default=0.0)), 4)

    def _p_indicative() -> float:
        return round(
            max((f["p_joint"] for f in active_flags if f["category"] == "indicative"), default=0.0),
            4,
        )

    p_indicative = _p_indicative()
    p_calibrated = round(max(p_statutory, p_indicative), 4)
    top_active = active_flags[0] if active_flags else None
    verdict_tier = _verdict_tier_for_property(
        p_statutory=p_statutory,
        p_indicative=p_indicative,
        p_calibrated=p_calibrated,
        active_flags=active_flags,
        street_alt=street_alt,
        p_id_top_active=top_active["p_identity"] if top_active else 0.0,
    )

    shadow_role, lead_reasons = _shadow_role(
        p,
        conventional_tier=verdict_tier,
        shadow_flag=shadow_flag,
        sv_status=sv_status,
        street_alt=street_alt,
        register_status=register_status,
        active_flags=active_flags,
        invalidated_flags=invalidated_flags,
    )
    if shadow_role == "lead":
        model_p = float(p["shadow_model_prob"])
        active_flags.insert(0, {
            "kind": "shadow_hmo_indicator",
            "label": "Shadow HMO Model Lead",
            "category": "indicative",
            "family": "indicative_evasion",
            "scope": "advert",
            "statute": RULE_CATALOG["shadow_hmo_indicator"]["statute"],
            "qualifier": "model lead",
            "p_identity": 1.0,
            "p_breach": round(model_p, 4),
            "freshness_factor": 1.0,
            "p_joint": round(_clamp(model_p, 0.0, 0.98), 4),
            "raw_score": round(model_p, 4),
            "status": "active",
            "refuted_reason": None,
            "ml_discovery": True,
            "shadow_lead": True,
        })
        # A model score alone never publishes a home: it's a lead for a person to check.
        if verdict_tier == "downgraded":
            verdict_tier = "needs_review"
    elif shadow_role == "indicative" and shadow_flag is not None:
        active_flags.append(shadow_flag)
        if verdict_tier == "downgraded" and shadow_flag["p_joint"] >= 0.20:
            verdict_tier = "needs_review"
    p["shadow_hmo_role"] = shadow_role
    p["shadow_lead_reasons"] = lead_reasons
    p["advisory_flags"] = advisory_flags

    p_indicative = _p_indicative()
    p_calibrated = round(max(p_statutory, p_indicative), 4)
    top_active = active_flags[0] if active_flags else None
    p_id_top_active = top_active["p_identity"] if top_active else 0.0
    p_br_top_active = top_active["p_breach"] if top_active else 0.0

    # Only mention Blanket Benefit Ban ('No DSS') when already High Priority or above.
    if verdict_tier in ("high_priority", "likely_illegal") and advisory_flags:
        active_flags.extend(advisory_flags)

    p["raw_max_p_joint"] = max_p_joint
    p["raw_severity"] = prop.get("severity")
    p["flag_kinds"] = [f["kind"] for f in active_flags]
    p["n_distinct_flag_kinds"] = _n_live_kinds(active_flags)
    p["calibrated_flags"] = active_flags
    p["refuted_flags"] = invalidated_flags
    p["p_statutory"] = p_statutory
    p["p_indicative"] = p_indicative
    p["p_calibrated"] = p_calibrated
    p["max_p_joint"] = p_calibrated
    if top_active and top_active.get("p_joint_ci95"):
        p["p_calibrated_ci95"] = top_active["p_joint_ci95"]
    else:
        p.pop("p_calibrated_ci95", None)
    p["top_p_identity"] = round(p_id_top_active, 4)
    p["top_p_breach"] = round(p_br_top_active, 4)
    p["verdict_tier"] = verdict_tier
    p["verdict_label"] = TIER_META[verdict_tier]["label"]
    p["register_effective_date"] = absent_fit.get("effective_date")
    p["tier_detail"] = tier_detail(
        verdict_tier, p_statutory=p_statutory, active_flags=active_flags, sv_status=sv_status,
        street_alt=street_alt, street_note=p.get("street_alternative_note"),
        register_snapshot_date=p.get("register_snapshot_date"),
        register_effective_date=p.get("register_effective_date"),
        seen_date=audit_date,
    )
    p["severity"] = "strong" if verdict_tier in ("likely_illegal", "high_priority") else "review"
    p["detected_at"] = audit_date
    p["register_freshness_survival"] = freshness_factor
    p["freshness_factor"] = round(
        float(top_active["freshness_factor"])
        if (top_active and top_active.get("scope") == "licence" and top_active.get("freshness_factor") is not None)
        else freshness_factor,
        4,
    )
    p["register_status"] = register_status
    p["council_register_url"] = resolve_council_register_url(council)
    p["prs_exemptions_url"] = PRS_EXEMPTIONS_URL
    if sv_status == "confirmed_match":
        p["location_basis"] = "confirmed_door"
    elif street_alt == "stronger_match":
        p["location_basis"] = "street_wide_zero_licences"
    else:
        p["location_basis"] = "street_unconfirmed"  # street from the advert; house not identified
    full_pc = extract_full_postcode(p.get("full_postcode"), p.get("epc_postcode"), p.get("determined_postcode"))
    if full_pc:
        p["full_postcode"] = full_pc
        p["epc_search_url"] = build_epc_postcode_search_url(full_pc)
    elif p.get("epc_search_url"):
        # Replace any legacy outward-only search URL with GOV.UK landing page.
        p["epc_search_url"] = EPC_TYPE_OF_PROPERTY_URL
    if sv:
        p["sv_verification"] = sv

    return p


SHADOW_LEAD_REASONS: dict[str, str] = {
    "address": "We couldn't pin down which house this is, so the licence check couldn't be completed.",
    "register": "Our copy of the licence register is missing or older than the advert, so it can't settle this.",
    "features": "The advert doesn't spell out how many people share, which the licence rules depend on.",
}


def _shadow_role(
    p: dict[str, Any],
    *,
    conventional_tier: str,
    shadow_flag: dict[str, Any] | None,
    sv_status: str | None,
    street_alt: str,
    register_status: str,
    active_flags: list[dict[str, Any]],
    invalidated_flags: list[dict[str, Any]],
) -> tuple[str | None, list[str]]:
    """Decide what the Shadow HMO signature may do for this property.

    - "not_counted": the other evidence already makes the property publishable, so the
      signature adds nothing and must not stack on top of it.
    - "lead": the usual checks were inconclusive for a stated reason and the trained model
      scores the advert at or above its operating threshold. The model alone sets the
      probability; nothing is multiplied together.
    - "indicative": the signature stays as an unpublished warning sign.
    """
    model_p = p.get("shadow_model_prob")
    thr = p.get("shadow_model_threshold")
    model_high = model_p is not None and thr is not None and float(model_p) >= float(thr)
    if shadow_flag is None and not model_high:
        return None, []
    if conventional_tier in ("likely_illegal", "high_priority"):
        return "not_counted", []
    if p.get("hmo_exemption_code"):
        return ("indicative" if shadow_flag is not None else None), []

    reasons: list[str] = []
    if sv_status != "confirmed_match" and street_alt != "stronger_match":
        reasons.append("address")
    if (
        register_status in ("missing", "stale")
        or any(f["status"] == "paused" for f in active_flags)
        or any("provisional" in str(f.get("qualifier") or "").lower() for f in active_flags if f["scope"] == "licence")
    ):
        reasons.append("register")
    licence_kinds = {"no_licence_mandatory", "no_licence_additional", "no_licence_selective", "lapsed_licence"}
    seen_kinds = {f["kind"] for f in active_flags} | {f.get("kind") for f in invalidated_flags}
    beds = p.get("bedrooms")
    if not (seen_kinds & licence_kinds) and (beds is None or int(beds) < 5):
        reasons.append("features")

    if model_high and reasons:
        return "lead", reasons
    return ("indicative" if shadow_flag is not None else None), reasons


# Likely Illegal: more likely than not illegal (the balance of probabilities) on numbers
# measured where they can be and taken at the end that favours the landlord, with a
# licence finding on a street where no home could make the let legal.
PUBLISH_MIN_P_STATUTORY = 0.50
# High Priority: a statutory finding stronger than the national prior, i.e. more likely
# illegal than a licensable HMO picked at random (LAHS: 28% unlicensed). A street-only
# advert that some home on its street could make legal is capped at that prior
# (street_identity), so being somewhere a licence might cover never reaches it; the
# end-to-end placebo adverts (scripts/run_placebos.py) gate that no licensed house does.
HIGH_PRIORITY_MIN_P_STATUTORY = NATIONAL_UNLICENSED_SHARE
PUBLISHED_TIERS: tuple[str, ...] = ("likely_illegal", "high_priority")


def _fmt_day(iso: Any) -> str | None:
    try:
        d = dt.date.fromisoformat(str(iso)[:10])
    except ValueError:
        return None
    return f"{d.day} {d.strftime('%B %Y')}"


def tier_detail(
    tier: str,
    *,
    p_statutory: float,
    active_flags: list[dict[str, Any]],
    sv_status: str | None,
    street_alt: str | None,
    street_note: str | None,
    register_snapshot_date: Any = None,
    register_effective_date: Any = None,
    seen_date: Any = None,
) -> str:
    """Plain-English summary of why a property sits in its tier, leading with the conclusion."""
    generic = TIER_META.get(tier, {}).get("detail", "")
    statutory = [f for f in active_flags
                 if f.get("category") == "statutory" and f.get("status") == "active" and float(f.get("p_joint") or 0) > 0]
    top = max(statutory, key=lambda f: float(f.get("p_joint") or 0), default=None)
    if tier not in ("likely_illegal", "high_priority") or top is None or p_statutory <= HIGH_PRIORITY_MIN_P_STATUTORY:
        return generic
    pct = f"{round(p_statutory * 100)}%"
    label = str(top.get("label") or top.get("kind") or "a legal requirement")
    sentences: list[str] = []
    if tier == "likely_illegal":
        sentences.append(f"We estimate a {pct} likelihood that this property breaches housing rules ({label}).")
    else:
        sentences.append(
            f"We estimate a {pct} likelihood that this property breaches housing rules ({label}), "
            f"above the {round(NATIONAL_UNLICENSED_SHARE * 100)}% national baseline for shared homes."
        )
    if top.get("scope") == "licence":
        reg = _fmt_day(register_snapshot_date)
        eff = _fmt_day(register_effective_date)
        eff_gap = False
        if register_effective_date and register_snapshot_date:
            try:
                gap_d = (dt.date.fromisoformat(str(register_snapshot_date)[:10])
                         - dt.date.fromisoformat(str(register_effective_date)[:10])).days
                eff_gap = gap_d > 30 and bool(eff)
            except (TypeError, ValueError):
                pass
        age = None
        try:
            age = (dt.date.fromisoformat(str(seen_date)[:10]) - dt.date.fromisoformat(str(register_snapshot_date)[:10])).days
        except (TypeError, ValueError):
            pass
        if reg:
            when_str = f" ({age} days before this check)" if age is not None and age >= 0 else ""
            sentences.append(f"The council's licence register from {reg}{when_str} lists no valid licence for it.")
            if eff_gap and eff:
                sentences.append(f"That register reflects licences issued up to {eff}.")
        else:
            sentences.append("Our copy of the council's register lists no valid licence for it.")
    else:
        sentences.append("This finding comes from official records matched to this specific property.")

    m = _SWEEP_CHECKED_RE.search(street_note or "")
    n_checked = int(m.group(1)) if m else None
    street = re.search(r"building\(s\) on (.+?)\.\s", street_note or "")
    street_name = street.group(1) if street else "this street"
    if sv_status == "confirmed_match":
        sentences.append("Google Street View matched the advert photo to this building.")
    elif street_alt == "stronger_match":
        if n_checked:
            sentences.append(
                f"We checked all {n_checked} {'building' if n_checked == 1 else 'buildings'} on {street_name}, "
                "and none holds a matching licence."
            )
        else:
            sentences.append(f"No building on {street_name} holds a licence that covers this let.")
    if tier == "high_priority":
        if p_statutory < PUBLISH_MIN_P_STATUTORY:
            sentences.append("Confidence sits below the 50% threshold required for Likely Illegal.")
        elif sv_status != "confirmed_match" and street_alt != "stronger_match":
            sentences.append(
                "Some houses on the street hold licences, and Street View has not yet confirmed the exact house."
            )
        elif p_statutory >= PUBLISH_MIN_P_STATUTORY and top.get("scope") == "advert":
            sentences.append("Findings based only on advert wording stop at High Priority.")
    return " ".join(sentences)


def _verdict_tier_for_property(
    *,
    p_statutory: float,
    p_indicative: float,
    p_calibrated: float,
    active_flags: list[dict[str, Any]],
    street_alt: str,
    p_id_top_active: float,
) -> str:
    non_paused_active = [f for f in active_flags if f["status"] == "active" and f["p_joint"] > 0]
    # The Shadow HMO signature never counts as corroboration for another flag.
    conventional = [f for f in non_paused_active if f["kind"] != "shadow_hmo_indicator"]
    p_ind_conv = max((f["p_joint"] for f in conventional if f["category"] == "indicative"), default=0.0)
    # The house certainty that goes with the strongest supporting finding (it used to be
    # whichever finding happened to be listed first).
    top_ind = max((f for f in conventional if f["category"] == "indicative"), key=lambda f: f["p_joint"], default=None)
    p_id_conv = float(top_ind["p_identity"]) if top_ind is not None else 0.0
    active_licence_strong = any(
        f["category"] == "statutory"
        and f["scope"] == "licence"
        and f["freshness_factor"] > 0.0
        and f["p_joint"] >= PUBLISH_MIN_P_STATUTORY
        for f in active_flags
    )
    # Advert-wording findings rest on reading the text, and a licence sweep says nothing
    # about them, so on their own they stop at High Priority.
    active_non_licence_statutory_strong = any(
        f["category"] == "statutory"
        and f["scope"] not in ("licence", "advert")
        and f["p_joint"] >= PUBLISH_MIN_P_STATUTORY
        for f in active_flags
    )
    if (
        p_statutory >= PUBLISH_MIN_P_STATUTORY
        and (active_licence_strong or active_non_licence_statutory_strong)
        and street_alt in ("stronger_match", "exempt_sv_confirmed")
    ):
        return "likely_illegal"
    if (
        p_statutory > HIGH_PRIORITY_MIN_P_STATUTORY
        or (p_ind_conv >= 0.60 and p_id_conv >= 0.85 and len(conventional) >= 2)
    ):
        return "high_priority"
    if p_calibrated >= 0.20 and len(non_paused_active) >= 1:
        return "needs_review"
    return "downgraded"


def apply_landlord_correlation_prior(
    props: list[dict[str, Any]],
    *,
    corpus_counts_by_agent: dict[str, int] | None = None,
    base_rate: float = 0.08,
    prior_strength: float = 8.0,
    temper: float = 0.50,
) -> dict[str, Any]:
    """Apply leave-one-out Empirical-Bayes Beta-Binomial landlord correlation prior.

    Groups by resolved cluster (`cluster_id` else normalised `agent_name`), deduplicating
    by distinct `(street_key/address, postcode_outward)` so two listings on the same street
    never self-boost. Adjusts ONLY `p_breach` on active non-paused/non-refuted flags while
    preserving `p_identity` strictly unchanged.
    """
    alpha0 = prior_strength * base_rate
    beta0 = prior_strength * (1.0 - base_rate)
    prior_odds = base_rate / (1.0 - base_rate)

    def _entity_key(p: dict[str, Any]) -> str | None:
        cid = str(p.get("cluster_id") or "").strip()
        if cid:
            return f"cluster:{cid}"
        agent = re.sub(r"\s+", " ", str(p.get("agent_name") or "").strip())
        if not agent or agent == "Unattributed Agent":
            return None
        return f"agent:{agent.lower()}"

    def _street_prop_key(p: dict[str, Any]) -> tuple[str, str]:
        sk = str(p.get("street_key") or p.get("address") or p.get("listing_id") or "").strip().lower()
        ow = str(p.get("postcode_outward") or "").strip().upper()
        return (sk, ow)

    # Map entity -> {street_key: max p_statutory across listings on that street}
    entity_streets: dict[str, dict[tuple[str, str], float]] = {}
    entity_listings: dict[str, list[dict[str, Any]]] = {}
    for p in props:
        ekey = _entity_key(p)
        if not ekey:
            continue
        entity_listings.setdefault(ekey, []).append(p)
        entity_streets.setdefault(ekey, {})
        if (any(f.get("status") == "paused" for f in p.get("calibrated_flags") or [])
                or p.get("refuted_flags") or p.get("duplicate_of")):
            continue  # not checked, ruled out or a repeat: not a clean audited home
        skey = _street_prop_key(p)
        p_stat = float(p.get("p_statutory") or 0.0)
        prev = entity_streets.setdefault(ekey, {}).get(skey, 0.0)
        if p_stat > prev:
            entity_streets[ekey][skey] = p_stat

    n_multi = 0
    n_boosted = 0
    n_promoted = 0
    bfs: list[float] = []
    brier_before_sq: list[float] = []
    brier_after_sq: list[float] = []

    for ekey, plist in entity_listings.items():
        streets_map = entity_streets[ekey]
        if len(streets_map) < 2:
            continue
        for p in plist:
            skey = _street_prop_key(p)
            other_streets = {k: v for k, v in streets_map.items() if k != skey}
            if not other_streets:
                continue

            n_multi += 1
            other_strong_vals = [v for v in other_streets.values() if v >= 0.50]
            s_tilde = sum(other_strong_vals)
            agent_norm = re.sub(r"\s+", " ", str(p.get("agent_name") or "").strip())
            corpus_n = int((corpus_counts_by_agent or {}).get(agent_norm, 0))
            n_other = max(len(other_streets), max(0, corpus_n - 1))

            theta_loo = (alpha0 + s_tilde) / max(1e-6, alpha0 + beta0 + float(n_other))
            theta_loo = _clamp(theta_loo, 0.01, 0.95)
            post_odds = theta_loo / (1.0 - theta_loo)
            # Other homes can only lower confidence here, never raise it: a finding
            # must stand on its own evidence, not the landlord's record elsewhere
            # (which street-level flags already weigh through the agent's risk weight).
            lr = _clamp((post_odds / prior_odds) ** temper, 0.85, 1.0)
            if not other_strong_vals and n_other < 3:
                lr = 1.0

            p_cal_before = float(p.get("p_calibrated") or 0.0)
            tier_before = str(p.get("verdict_tier") or "needs_review")
            active_flags = p.get("calibrated_flags") or []
            sv_status = (p.get("sv_verification") or {}).get("status")

            # Evaluate held-out LOO Brier proxy on multi-property landlords with known strong/clean split
            is_other_strong = len(other_strong_vals) >= 1
            y_proxy = 1.0 if float(p.get("p_statutory") or 0.0) >= 0.50 else 0.0  # fixed before the prior moves it
            if other_streets:
                brier_before_sq.append((p_cal_before - y_proxy) ** 2)

            if abs(lr - 1.0) > 1e-3:
                for f in active_flags:
                    if f.get("status") == "paused" or float(f.get("freshness_factor") or 0.0) <= 0.0:
                        continue
                    if f.get("kind") == "shadow_hmo_indicator" or f.get("category") == "advisory" or f.get("kind") == "discriminatory_terms":
                        # Shadow model sees portfolio already; advisory notes ('No DSS') never alter scores.
                        continue
                    p_br0 = _clamp(float(f.get("p_breach") or 0.5), 0.02, 0.98)
                    o_post = (p_br0 / (1.0 - p_br0)) * lr
                    p_br1 = _clamp(o_post / (1.0 + o_post), 0.02, 0.98)
                    f["p_breach"] = round(p_br1, 4)
                    old_j = float(f.get("p_joint") or 0.0)
                    f["p_joint"] = round(
                        _clamp(float(f["p_identity"]) * p_br1 * float(f["freshness_factor"]), 0.0, 0.98),
                        4,
                    )
                    if isinstance(f.get("p_joint_ci95"), list) and len(f["p_joint_ci95"]) == 2 and old_j > 0.0:
                        scale = p_br1 / p_br0
                        f["p_joint_ci95"] = [
                            f["p_joint"],
                            round(_clamp(float(f["p_joint_ci95"][1]) * scale, f["p_joint"], 0.98), 4),
                        ]

                active_flags.sort(key=lambda fl: (0 if fl.get("category") != "advisory" else 1, -fl["p_joint"], 0 if fl["category"] == "statutory" else 1))
                p_statutory = round(min(0.98, max((f["p_joint"] for f in active_flags
                                                   if f["category"] == "statutory" and f["p_joint"] > 0),
                                                  default=0.0)), 4)
                p_indicative = round(
                    max((f["p_joint"] for f in active_flags if f["category"] == "indicative"), default=0.0),
                    4,
                )
                p_calibrated = round(max(p_statutory, p_indicative), 4)
                scored_active = [f for f in active_flags if f.get("category") != "advisory"]
                top_active = scored_active[0] if scored_active else None
                new_tier = _verdict_tier_for_property(
                    p_statutory=p_statutory,
                    p_indicative=p_indicative,
                    p_calibrated=p_calibrated,
                    active_flags=scored_active,
                    street_alt=str(p.get("street_alternative_status") or "neutral"),
                    p_id_top_active=float(top_active["p_identity"]) if top_active else 0.0,
                )

                if new_tier not in ("high_priority", "likely_illegal"):
                    active_flags = [f for f in active_flags if f.get("category") != "advisory"]
                    p["calibrated_flags"] = active_flags
                    p["flag_kinds"] = [f["kind"] for f in active_flags]
                    p["n_distinct_flag_kinds"] = _n_live_kinds(active_flags)

                p["p_statutory"] = p_statutory
                p["p_indicative"] = p_indicative
                p["p_calibrated"] = p_calibrated
                p["max_p_joint"] = p_calibrated
                if top_active:
                    p["top_p_identity"] = round(float(top_active["p_identity"]), 4)
                    p["top_p_breach"] = round(float(top_active["p_breach"]), 4)
                    if top_active.get("p_joint_ci95"):
                        p["p_calibrated_ci95"] = top_active["p_joint_ci95"]
                    else:
                        p.pop("p_calibrated_ci95", None)
                    if top_active.get("scope") == "licence" and top_active.get("freshness_factor") is not None:
                        p["freshness_factor"] = round(float(top_active["freshness_factor"]), 4)
                p["verdict_tier"] = new_tier
                p["verdict_label"] = TIER_META[new_tier]["label"]
                p["tier_detail"] = tier_detail(
                    new_tier, p_statutory=p_statutory, active_flags=scored_active,
                    sv_status=(p.get("sv_verification") or {}).get("status"),
                    street_alt=p.get("street_alternative_status"), street_note=p.get("street_alternative_note"),
                    register_snapshot_date=p.get("register_snapshot_date"),
                    register_effective_date=p.get("register_effective_date"),
                    seen_date=p.get("detected_at"),
                )
                p["severity"] = "strong" if new_tier in ("likely_illegal", "high_priority") else "review"

                if is_other_strong and p_calibrated > p_cal_before + 0.005:
                    n_boosted += 1
                if TIER_RANK.get(new_tier, 0) > TIER_RANK.get(tier_before, 0):
                    n_promoted += 1

            p_cal_after = float(p.get("p_calibrated") or 0.0)
            if other_streets:
                brier_after_sq.append((p_cal_after - y_proxy) ** 2)
            bfs.append(lr)
            p["landlord_prior"] = {
                "other_strong_properties": len(other_strong_vals),
                "other_audited_properties": int(n_other),
                "bayes_factor": round(lr, 3),
                "p_calibrated_before": round(p_cal_before, 4),
                "p_calibrated_after": round(p_cal_after, 4),
                "boosted": bool(len(other_strong_vals) >= 1 and p_cal_after > p_cal_before + 0.005),
            }

    return {
        "n_multi_property_evaluated": n_multi,
        "n_boosted": n_boosted,
        "n_promoted_tier": n_promoted,
        "mean_bayes_factor": round(sum(bfs) / len(bfs), 3) if bfs else 1.0,
        "loo_brier_before": round(sum(brier_before_sq) / len(brier_before_sq), 4) if brier_before_sq else None,
        "loo_brier_after": round(sum(brier_after_sq) / len(brier_after_sq), 4) if brier_after_sq else None,
    }


def needs_streetview_check(prop: dict[str, Any]) -> bool:
    """True when a Street View check could settle this property's address but
    none has run yet: it has an active finding that depends on which house
    it is (licence or door scope), the street has compliant alternatives or
    only a map pin, and there is no Street View result of any kind. The
    vision batch's --unsettled-addresses selection uses the same rule.
    """
    sv = prop.get("sv_verification") or {}
    if sv.get("status"):
        return False
    if prop.get("street_alternative_status") not in ("weaker_match", "neutral"):
        return False
    address_kinds = {k for k, v in RULE_CATALOG.items() if v.get("scope") in ("licence", "door")}
    kinds = {f.get("kind") for f in prop.get("calibrated_flags") or [] if f.get("status") != "paused"}
    return bool(kinds & address_kinds)


def recalibrate_payload(
    raw_data: dict[str, Any],
    *,
    corpus_counts_by_agent: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Calibrate a raw Landlord Radar payload (webapp.build_site_payload) and recompute rollups.

    Runs exactly once per raw payload: calibration overwrites fields it also reads
    (max_p_joint, top_p_identity, top_p_breach, flag_kinds, refuted_flags, addresses),
    so a second pass recovers breach probabilities from calibrated numbers and moves
    verdicts. An already calibrated payload is refused.
    """
    if any("calibrated_flags" in p for p in raw_data.get("properties") or []):
        raise ValueError(
            "payload is already calibrated; calibrate the raw export (webapp.build_site_payload) exactly once"
        )
    data = copy.deepcopy(raw_data)
    embedded_corpus = data.pop("_corpus_counts_by_agent", None)
    audit_date = str(data.get("generated_at") or dt.date.today().isoformat())[:10]

    registers = {str(r.get("council")): r for r in data.get("registers") or [] if r.get("council")}
    recalibrated_props = [recalibrate_property(p, audit_date, registers if registers else None)
                          for p in data.get("properties") or []]
    prior_summary = apply_landlord_correlation_prior(
        recalibrated_props,
        corpus_counts_by_agent=corpus_counts_by_agent if corpus_counts_by_agent is not None else embedded_corpus,
    )
    recalibrated_props.sort(
        key=lambda x: (
            -TIER_RANK.get(x["verdict_tier"], 0),
            -x["p_statutory"],
            -x["p_calibrated"],
            -(x.get("bedrooms") or 0),
        )
    )
    for prop in recalibrated_props:
        prop["sv_check_pending"] = needs_streetview_check(prop)
    data["properties"] = recalibrated_props
    data.setdefault("stats", {})["landlord_prior_summary"] = prior_summary

    for reg in data.get("registers") or []:
        reg["register_url"] = resolve_council_register_url(reg.get("council") or "")

    props_by_agent: dict[str, list[dict[str, Any]]] = {}
    for p in recalibrated_props:
        agent = p.get("agent_name")
        if agent and agent != "Unattributed Agent":
            props_by_agent.setdefault(agent, []).append(p)

    for landlord in data.get("landlords") or []:
        agent = landlord.get("agent_name")
        l_props = props_by_agent.get(agent, [])
        landlord["n_likely_illegal"] = sum(1 for x in l_props if x["verdict_tier"] == "likely_illegal")
        landlord["n_high_priority"] = sum(1 for x in l_props if x["verdict_tier"] == "high_priority")
        landlord["n_strong"] = landlord["n_likely_illegal"] + landlord["n_high_priority"]
        landlord["max_p_statutory"] = round(max((x["p_statutory"] for x in l_props), default=0.0), 4)
        landlord["max_p_joint"] = round(max((x["p_calibrated"] for x in l_props), default=0.0), 4)
        landlord["flag_kinds"] = sorted({k for x in l_props for k in x.get("flag_kinds") or []})

    data["landlords"] = sorted(
        data.get("landlords") or [],
        key=lambda l: (-l.get("n_likely_illegal", 0), -l.get("n_high_priority", 0), -l.get("n_properties", 0)),
    )

    tier_counts = Counter(p["verdict_tier"] for p in recalibrated_props)
    sv_statuses = Counter(
        (p.get("sv_verification") or {}).get("status")
        for p in recalibrated_props
        if p.get("sv_verification")
    )
    sv_ext_count = sum(
        1 for p in recalibrated_props
        if (p.get("sv_verification") or {}).get("has_exterior_photo")
    )

    bins = []
    for i in range(10):
        lo, hi = round(i / 10, 1), round((i + 1) / 10, 1)
        count = sum(
            1 for p in recalibrated_props
            if (lo <= p["p_calibrated"] < hi) or (i == 9 and p["p_calibrated"] == 1.0)
        )
        bins.append({"range": f"{int(lo * 100)}-{int(hi * 100)}%", "count": count})

    stats = data.setdefault("stats", {})
    stats["flagged_properties"] = len(recalibrated_props)
    stats["likely_illegal"] = tier_counts["likely_illegal"]
    stats["high_priority"] = tier_counts["high_priority"]
    stats["needs_review"] = tier_counts["needs_review"]
    stats["downgraded"] = tier_counts["downgraded"]
    stats["strong_breaches"] = tier_counts["likely_illegal"] + tier_counts["high_priority"]
    stats["multi_breach_properties"] = sum(1 for p in recalibrated_props if p["n_distinct_flag_kinds"] >= 2)
    stats["sv_verified_count"] = sv_ext_count
    stats["sv_stats"] = {
        "checked": sum(sv_statuses.values()),
        "exterior_compared": sv_ext_count,
        "confirmed_match": sv_statuses.get("confirmed_match", 0),
        "refuted_wrong_uprn": sv_statuses.get("refuted_wrong_uprn", 0),
        "ambiguous_terrace": sv_statuses.get("ambiguous_terrace", 0),
        "no_exterior_photo": sv_statuses.get("ray_confirmed_no_exterior_photo", 0),
    }
    stats["calibration_summary"] = {
        "audit_date": audit_date,
        "sv_refutations_fixed": sum(1 for p in recalibrated_props if p.get("sv_refutation_fixed")),
        "unresolved_council_count": sum(1 for p in recalibrated_props if p.get("council") == "Unresolved"),
        "stale_or_missing_register_count": sum(
            1 for p in recalibrated_props if p.get("register_status") in ("stale", "missing")
        ),
        "histogram": bins,
    }
    stats["tier_counts"] = {
        k: tier_counts.get(k, 0)
        for k in ("likely_illegal", "high_priority", "needs_review", "downgraded")
    }
    data["rule_catalog"] = RULE_CATALOG
    data["tier_meta"] = TIER_META

    return data


def anonymise_landlord_name(
    real_name: str | None,
    name_map: dict[str, str],
    used_aliases: set[str],
    *,
    salt: str = "landlord-radar-uidgen-v1",
) -> str:
    """Deterministically map a landlord/agent string to a unique ``uidgen``-style
    ``adjective-noun`` pseudonym.

    Walks the same candidate sequence as the earlier ``adjective-noun-digit``
    scheme, so a landlord keeps the same words; only the digit is dropped.
    """
    cleaned = str(real_name or "").strip()
    if not cleaned or cleaned == "Unattributed Agent":
        return "Unattributed Agent"
    norm = re.sub(r"\s+", " ", cleaned)
    if norm in name_map:
        return name_map[norm]

    digest = hashlib.sha256(f"{salt}:{norm}".encode("utf-8")).digest()
    n_adj = len(_UIDGEN_ADJECTIVE_LIST)
    n_noun = len(_UIDGEN_NOUN_LIST)
    n_digits = 10
    total = n_adj * n_noun * n_digits
    idx = int.from_bytes(digest[:6], "big") % total
    for offset in range(total):
        cand = (idx + offset) % total
        rem = cand // n_digits
        adj = _UIDGEN_ADJECTIVE_LIST[(rem // n_noun) % n_adj]
        noun = _UIDGEN_NOUN_LIST[rem % n_noun]
        alias = f"{adj}-{noun}"
        if alias not in used_aliases:
            used_aliases.add(alias)
            name_map[norm] = alias
            return alias
    raise RuntimeError("Exhausted landlord anonymisation alias space")


def _compute_authority_coverage(
    registers: list[dict[str, Any]],
    all_properties: list[dict[str, Any]],
    audit_date: str,
    total_ew_authorities: int = TOTAL_EW_HOUSING_AUTHORITIES,
) -> dict[str, Any]:
    """Summarise indexed HMO register freshness and coverage vs England & Wales authorities."""
    from landlord_radar.register_quality import expected_hmos_for_council, load_expected_hmos

    try:
        ref_day = dt.date.fromisoformat(audit_date[:10])
    except ValueError:
        ref_day = dt.date.today()

    try:
        hmos = load_expected_hmos()
    except Exception:
        hmos = {}

    indexed_names: set[str] = set()
    active_councils = 0
    stale_councils = 0
    total_licences = 0
    hmo_licences_indexed = 0
    indexed_expected_hmos = 0
    active_expected_hmos = 0
    stale_expected_hmos = 0
    active_effective_hmos = 0
    stale_effective_hmos = 0
    partial_gap_hmos = 0

    for reg in registers:
        c_name = str(reg.get("council") or "").strip()
        if not c_name:
            continue
        indexed_names.add(c_name)
        n_lic = int(reg.get("n_licences") or 0)
        total_licences += n_lic
        hmo_licences_indexed += int(
            reg.get("n_hmo_licences") if reg.get("n_hmo_licences") is not None else n_lic
        )
        est = reg.get("expected_hmos")
        if est is None:
            est = expected_hmos_for_council(c_name, hmos)
            if est is not None:
                reg["expected_hmos"] = int(est)
        comp_val = (reg.get("completeness") or {}).get("mandatory")
        comp = max(0.0, min(1.0, float(comp_val))) if comp_val is not None else 1.0
        snap = str(reg.get("snapshot_date") or "")[:10]
        try:
            age = max(0, (ref_day - dt.date.fromisoformat(snap)).days)
        except ValueError:
            age = 9999
        if age <= REGISTER_MAX_AGE_DAYS:
            active_councils += 1
            if est is not None:
                active_expected_hmos += int(est)
                eff = round(int(est) * comp)
                active_effective_hmos += eff
                partial_gap_hmos += max(0, int(est) - eff)
        else:
            stale_councils += 1
            if est is not None:
                stale_expected_hmos += int(est)
                eff = round(int(est) * comp)
                stale_effective_hmos += eff
                partial_gap_hmos += max(0, int(est) - eff)
        if est is not None:
            indexed_expected_hmos += int(est)

    unindexed_in_audit: set[str] = set()
    for p in all_properties:
        raw_c = str(p.get("council") or "").strip()
        if not raw_c or raw_c == "Unresolved":
            continue
        safe_c = raw_c.replace(", City of", "\x00City of")
        for part in safe_c.split(","):
            part_c = part.replace("\x00City of", ", City of").strip()
            if part_c and part_c != "Unresolved" and part_c not in indexed_names:
                unindexed_in_audit.add(part_c)

    n_indexed = len(indexed_names)
    total_ew_hmos = int(hmos.get("total_ew_hmos") or 0)
    return {
        "indexed_councils": n_indexed,
        "active_councils": active_councils,
        "stale_councils": stale_councils,
        "total_licences_indexed": total_licences,
        "hmo_licences_indexed": hmo_licences_indexed,
        "total_ew_authorities": total_ew_authorities,
        "england_housing_authorities": ENGLAND_HOUSING_AUTHORITIES,
        "wales_housing_authorities": WALES_HOUSING_AUTHORITIES,
        "coverage_pct": round((n_indexed / max(1, total_ew_authorities)) * 100.0, 1),
        "total_ew_expected_hmos": total_ew_hmos,
        "england_expected_hmos": int(hmos.get("england_total_hmos") or 0),
        "wales_expected_hmos": int(hmos.get("wales_total_hmos") or 0),
        "indexed_expected_hmos": indexed_expected_hmos,
        "active_expected_hmos": active_expected_hmos,
        "stale_expected_hmos": stale_expected_hmos,
        "active_effective_hmos": active_effective_hmos,
        "stale_effective_hmos": stale_effective_hmos,
        "partial_gap_hmos": partial_gap_hmos,
        "hmo_coverage_pct": round((indexed_expected_hmos / total_ew_hmos) * 100.0, 1) if total_ew_hmos else 0.0,
        "active_hmo_coverage_pct": round((active_expected_hmos / total_ew_hmos) * 100.0, 1) if total_ew_hmos else 0.0,
        "stale_hmo_coverage_pct": round((stale_expected_hmos / total_ew_hmos) * 100.0, 1) if total_ew_hmos else 0.0,
        "active_effective_hmo_coverage_pct": round((active_effective_hmos / total_ew_hmos) * 100.0, 1) if total_ew_hmos else 0.0,
        "stale_effective_hmo_coverage_pct": round((stale_effective_hmos / total_ew_hmos) * 100.0, 1) if total_ew_hmos else 0.0,
        "partial_gap_hmo_pct": round((partial_gap_hmos / total_ew_hmos) * 100.0, 1) if total_ew_hmos else 0.0,
        "effective_hmo_coverage_pct": round(((active_effective_hmos + stale_effective_hmos) / total_ew_hmos) * 100.0, 1) if total_ew_hmos else 0.0,
        "hmo_stock_source": hmos.get("source"),
        "unindexed_councils_in_audit": sorted(unindexed_in_audit),
    }


_ADDRESS_FIELDS = ("address", "determined_address", "epc_address")
_SV_ADDRESS_FIELDS = ("sv_reverse_address", "contrast_address")
_NO_REWRITE_KEYS = {"listing_id", "street_key", "url", "cluster_id", "panoid", "contrast_panoid", "epc_lmk_key",
                    "ray_confirmed_uprn", "kind", "scope", "status", "category", "family", "verdict_tier"}


def prettify_property_text(p: dict[str, Any]) -> None:
    """Readable street names in the public text, in place.

    Texts built from the normalised street key read "on all hallows rd"; each mention
    of the key becomes the street's own name ("All Hallows Road", taken from the
    advert or EPC address where it appears there). Address fields in capitals or all
    lowercase are title-cased. Identifier fields are left alone.
    """
    key = str(p.get("street_key") or "").strip()
    for f in _ADDRESS_FIELDS:
        if isinstance(p.get(f), str):
            p[f] = display_address(p[f])
    sv = p.get("sv_verification")
    if isinstance(sv, dict):
        for f in _SV_ADDRESS_FIELDS:
            if isinstance(sv.get(f), str):
                sv[f] = display_address(sv[f])
    if not key:
        return
    pretty = display_street(key, p.get("address"), p.get("determined_address"), p.get("epc_address"))
    if not pretty or pretty == key:
        return
    pat = re.compile(r"(?<![\w/])" + re.escape(key) + r"(?![\w/])")

    def fix(obj: Any, k: str | None = None) -> Any:
        if k in _NO_REWRITE_KEYS or (k and (k.endswith("_url") or k.endswith("_rel"))):
            return obj
        if isinstance(obj, str):
            return pat.sub(pretty, obj)
        if isinstance(obj, list):
            return [fix(x) for x in obj]
        if isinstance(obj, dict):
            return {kk: fix(v, kk) for kk, v in obj.items()}
        return obj

    for k in list(p.keys()):
        p[k] = fix(p[k], k)


_DOOR_ADDRESS_RE = re.compile(
    r"\(?\b\d+[A-Za-z]?,?\s+(?:[A-Z][\w'-]*\s+){0,4}"
    r"(?:Road|Street|Avenue|Lane|Close|Way|Drive|Crescent|Grove|Gardens|Place|Terrace|Square|Mews|Rise|Hill|Row|Walk|Court|Park|Green|Parade|View|Vale"
    r"|St|Rd|Ave|Ln|Cl|Dr|Cres|Gdns|Pl|Ter|Terr|Sq)\b\.?\)?"
)


def _unname_doors(text: str) -> str:
    """Replace a door-and-street address ("137 Dacy Road", "(44, Luckwell Road)") with
    "the suggested house": a reason for striking a finding out shouldn't name a home."""
    return _DOOR_ADDRESS_RE.sub("the suggested house", text)


HELD_BACK_SV_IMAGE_KEYS = ("openrent_img_rel", "sv_target_img_rel", "sv_contrast_img_rel", "door_number_img_rel")


def held_back_summary(
    p: dict[str, Any], reason: str, name_map: dict[str, str], used_aliases: set[str]
) -> dict[str, Any]:
    """A flagged property that isn't a public alert, cut down to what a list and a map pin
    need: no photos, Street View, evidence text or EPC details. `reason` is why it was held
    back: "low_confidence" (below the High Priority bar), "refuted" (Street View ruled the
    suggested house out) or
    "duplicate" (the same home, published under another of its adverts)."""
    # The rules it tripped, including any a Street View refutation later struck out.
    kinds = sorted(
        {str(f.get("kind")) for f in (p.get("calibrated_flags") or []) if f.get("kind")}
        | {str(k) for k in (p.get("flag_kinds") or []) if k}
        | {str(f.get("kind")) for f in (p.get("refuted_flags") or []) if isinstance(f, dict) and f.get("kind")}
    )

    def _round(x: Any) -> float | None:
        try:
            return round(float(x), 5)
        except (TypeError, ValueError):
            return None

    flag_keys = ("kind", "label", "category", "status", "scope", "statute", "p_identity", "p_breach", "p_joint",
                 "p_joint_ci95", "freshness_factor", "identity_note", "staleness_note", "completeness_factor",
                 "completeness_measured", "refuted_reason", "shadow_lead", "advisory_only")
    flags = [{k: (round(v, 3) if isinstance(v, float) else _unname_doors(v) if k in ("identity_note", "refuted_reason") else v)
              for k in flag_keys if (v := f.get(k)) is not None}
             for f in (p.get("calibrated_flags") or [])]
    # Findings Street View struck out, with why. The door it ruled out isn't named: the
    # advert isn't that house, and naming it would tie an unrelated home to the finding.
    struck = [
        {"kind": f.get("kind"),
         "label": re.sub(r"\s+—\s+Refuted.*$", "", str(f.get("title") or f.get("kind") or "")),
         "reason": _unname_doors(str(f.get("reason") or ""))}
        for f in (p.get("refuted_flags") or []) if isinstance(f, dict)
    ]
    sv = p.get("sv_verification") or {}
    sv_keys = ("status", "has_exterior_photo", "door_licensed", "target_similarity", "contrast_similarity", "contrast_margin",
               "door_number_read", "match_source", "verified_at", "ray_lateral_offset_m", "p_identity_before",
               "p_identity_after", "sweep_summary")
    sv_lite = {k: sv.get(k) for k in sv_keys if sv.get(k) is not None}
    if sv.get("status") == "confirmed_match":
        # A Street View match is the one held-back case published with its photos: the
        # advert photo, the matched house and the neighbour it was compared against.
        for k in ("sv_reverse_address", "contrast_address", *HELD_BACK_SV_IMAGE_KEYS):
            if sv.get(k):
                sv_lite[k] = sv[k]
    elif sv_lite:
        # Every other check is published as text only, and doesn't name the house it ruled out.
        sv_lite["sv_reverse_address"] = "the suggested house"
    lp = p.get("landlord_prior") or {}

    return {
        "listing_id": p.get("listing_id"),
        "calibrated_flags": flags,
        "struck_flags": struck,
        "sv_verification": sv_lite or None,
        "street_alternative_status": p.get("street_alternative_status"),
        "street_alternative_note": p.get("street_alternative_note"),
        "determined_address": p.get("determined_address"),
        "sv_check_pending": p.get("sv_check_pending"),
        "landlord_prior": {k: lp.get(k) for k in ("boosted", "other_strong_properties")} if lp.get("boosted") else None,
        "register_snapshot_date": p.get("register_snapshot_date"),
        "register_effective_date": p.get("register_effective_date"),
        "register_status": p.get("register_status"),
        "absent_months": p.get("absent_months"),
        "absent_survival": p.get("absent_survival"),
        "advert_starts_later": p.get("advert_starts_later"),
        "advert_start_date": p.get("advert_start_date"),
        "council_register_url": p.get("council_register_url"),
        "detected_at": p.get("detected_at"),
        "advert_last_seen": p.get("advert_last_seen"),
        "verdict_tier": p.get("verdict_tier"),
        "address": p.get("address"),
        "council": p.get("council"),
        "postcode_outward": p.get("postcode_outward"),
        "lat": _round(p.get("lat")),
        "lng": _round(p.get("lng")),
        "bedrooms": p.get("bedrooms"),
        "rent_pcm": p.get("rent_pcm"),
        "url": p.get("url"),
        "agent_name": anonymise_landlord_name(p.get("agent_name"), name_map, used_aliases),
        "findings": kinds,
        "reason": reason,
        # For a duplicate, the advert the home is published under, so the site can link to it.
        "duplicate_of": p.get("duplicate_of") if reason == "duplicate" else None,
        "p_calibrated": round(float(p["p_calibrated"]), 3) if p.get("p_calibrated") is not None else None,
    }


_HOLDER_IN_TEXT_RE = re.compile(
    r"(Licensed on (?:the )?council register|holds a council (?:HMO )?licence)\s*\([^)\"]*\)", re.IGNORECASE)


def _strip_holder_names(obj: Any, scrub: Any = None) -> Any:
    """Every string in obj with "(<licence holder>)" after "Licensed on council register"
    or "holds a council HMO licence" removed, and passed through scrub (pseudonyms for advertiser names) if given."""
    if isinstance(obj, str):
        out = _HOLDER_IN_TEXT_RE.sub(r"\1", obj)
        return scrub(out) if scrub else out
    if isinstance(obj, dict):
        return {k: _strip_holder_names(v, scrub) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip_holder_names(v, scrub) for v in obj]
    return obj


def sanitise_public_payload(
    raw_data: dict[str, Any],
    *,
    keep_tiers: tuple[str, ...] = PUBLISHED_TIERS,
    total_ew_authorities: int = TOTAL_EW_HOUSING_AUTHORITIES,
    name_map: dict[str, str] | None = None,
    used_aliases: set[str] | None = None,
) -> dict[str, Any]:
    """Produce a public frontend payload:
    1. Removes all FOI / WhatDoTheyKnow fields.
    2. Excludes refuted, downgraded/cleared, and low-confidence review items,
       keeping only the published tiers (`likely_illegal`, `high_priority`).
    3. Deterministically anonymises landlord/agent names to `<Adjective> <Noun>` labels.
    4. Adds England & Wales housing authority coverage stats.
    """
    data = copy.deepcopy(raw_data)
    data.pop("foi_requests", None)
    data.pop("_corpus_counts_by_agent", None)

    audit_date = str(
        (data.get("stats") or {}).get("calibration_summary", {}).get("audit_date")
        or data.get("generated_at")
        or dt.date.today().isoformat()
    )[:10]

    all_props = data.get("properties") or []
    registers = data.get("registers") or []
    coverage = _compute_authority_coverage(
        registers, all_props, audit_date, total_ew_authorities=total_ew_authorities
    )

    # Build consistent pseudonym table across every name seen in properties/landlords/clusters.
    # Pass name_map/used_aliases in to keep using the same table afterwards (the register
    # tables published alongside, webapp.export_register_tables).
    name_map = {} if name_map is None else name_map
    used_aliases = set() if used_aliases is None else used_aliases
    for p in all_props:
        anonymise_landlord_name(p.get("agent_name"), name_map, used_aliases)
    for l in data.get("landlords") or []:
        anonymise_landlord_name(l.get("agent_name"), name_map, used_aliases)
    for c in data.get("clusters") or []:
        anonymise_landlord_name(c.get("canonical_name"), name_map, used_aliases)
        for member in re.split(r"[;,]", str(c.get("member_names") or "")):
            if member.strip():
                anonymise_landlord_name(member.strip(), name_map, used_aliases)

    # Longest names first so substring scrubbing handles full names before shorter fragments.
    scrub_names = sorted((n for n in name_map if len(n) >= 4), key=len, reverse=True)

    def _scrub_text(text: str) -> str:
        out = text
        for real in scrub_names:
            if real in out:
                out = out.replace(real, name_map[real])
        return out

    kept_props: list[dict[str, Any]] = []
    held_back: list[dict[str, Any]] = []
    for p in all_props:
        active_flags = p.get("calibrated_flags") or []
        sv = p.get("sv_verification") or {}
        if not active_flags:
            # Street View ruling out the suggested house leaves the street open: listed as
            # refuted. Every other way of ending with no finding (the matched house holds a
            # licence, an exemption, nothing left to flag) clears the home, and a cleared
            # home isn't listed as flagged at all.
            if sv.get("status") == "refuted_wrong_uprn":
                held_back.append(held_back_summary(p, "refuted", name_map, used_aliases))
            continue
        # A refuted house can't carry a house-specific finding. A licence finding is about
        # the street, and Street View not matching the suggested house leaves it standing
        # (it was right 34 times in 35 when checked, refutations included).
        licence_left = any(f.get("scope") == "licence" and f.get("category") == "statutory"
                           and float(f.get("p_joint") or 0) > 0 for f in active_flags)
        if sv.get("status") == "refuted_wrong_uprn" and not licence_left:
            held_back.append(held_back_summary(p, "refuted", name_map, used_aliases))
            continue
        if p.get("duplicate_of"):
            # The same home is published once, under the advert kept (also_advertised_as).
            held_back.append(held_back_summary(p, "duplicate", name_map, used_aliases))
            continue
        if p.get("verdict_tier") not in keep_tiers:
            held_back.append(held_back_summary(p, "low_confidence", name_map, used_aliases))
            continue

        p.pop("refuted_flags", None)
        p.pop("flag_probs", None)
        full_pc = extract_full_postcode(p.get("full_postcode"), p.get("epc_postcode"), p.get("determined_postcode"))
        is_confirmed_door = (p.get("determined_postcode_type") == "exact_door") or (sv.get("status") == "confirmed_match")
        unconfirmed_or_refuted = (not is_confirmed_door) or (sv.get("status") == "refuted_wrong_uprn")
        if p.get("sv_refutation_fixed") or unconfirmed_or_refuted:
            sv.pop("rejected_epc_address", None)
            p["epc_address"] = None
            p["epc_postcode"] = None
            p["epc_lmk_key"] = None
            p["epc_url"] = EPC_TYPE_OF_PROPERTY_URL if unconfirmed_or_refuted else build_epc_postcode_search_url(full_pc or p.get("full_postcode"))
            if not is_confirmed_door or sv.get("status") == "refuted_wrong_uprn":
                p["full_postcode"] = None
        elif full_pc and not p.get("full_postcode"):
            p["full_postcode"] = full_pc

        p["agent_name"] = anonymise_landlord_name(p.get("agent_name"), name_map, used_aliases)
        # Our copy of the register on this street: holders get the same pseudonyms as
        # landlords, so a landlord who holds a licence here shows up under one name.
        for lic in (p.get("register_extract") or {}).get("licences") or []:
            if lic.get("holder"):
                lic["holder"] = anonymise_landlord_name(str(lic["holder"]).strip(), name_map, used_aliases)
        raw_cid = str(p.get("cluster_id") or "")
        if raw_cid.startswith("agent:") or any(rn in raw_cid for rn in scrub_names):
            p["cluster_id"] = f"alias:{p['agent_name']}"
        if p.get("evidence"):
            p["evidence"] = [_scrub_text(str(item)) for item in p["evidence"]]
        # Street View's own text can carry a licence holder's name (older rows wrote
        # "Licensed on council register (<holder>)"): strip it, and pseudonymise any
        # advertiser name, in every string the check publishes.
        p["sv_verification"] = sv = _strip_holder_names(sv, _scrub_text)
        # The candidate list stays private; export only a non-identifying sweep count/score summary
        # alongside any door run that carries a finding.
        raw_cluster = sv.get("candidate_cluster")
        if isinstance(raw_cluster, str):
            try:
                raw_cluster = json.loads(raw_cluster)
            except Exception:
                raw_cluster = None
        if isinstance(raw_cluster, dict) and raw_cluster.get("candidates"):
            cands_sorted = sorted(
                raw_cluster["candidates"],
                key=lambda c: float(c.get("similarity") or -1.0),
                reverse=True,
            )
            n_checked = int(raw_cluster.get("n_candidates") or len(cands_sorted))
            sweep_summary: dict[str, Any] = {
                "houses_checked": n_checked,
                "expanded_street": "expanded along street" in str(sv.get("evidence_summary") or "").lower(),
            }
            if cands_sorted and cands_sorted[0].get("similarity") is not None:
                sweep_summary["best_similarity"] = round(float(cands_sorted[0]["similarity"]), 4)
            if len(cands_sorted) > 1 and cands_sorted[1].get("similarity") is not None:
                sweep_summary["second_similarity"] = round(float(cands_sorted[1]["similarity"]), 4)
            sv["sweep_summary"] = sweep_summary
        run_note = next((f.get("identity_note") for f in active_flags
                         if str(f.get("identity_note") or "").startswith("Street View narrow")), None)
        run = public_door_run(sv, run_note) if run_note and sv.get("candidate_cluster") else None
        if run:
            sv["door_run"] = run
        sv.pop("candidate_cluster", None)
        sv.pop("run_img_rels", None)
        sv.pop("rejected_epc_address", None)  # internal: the door Street View ruled out
        has_lic_active = any(f.get("scope") == "licence" and f.get("status") == "active" for f in active_flags)
        pairs = (
            view_set_shares(sv, licensed_prior_weight=fitted_r() if has_lic_active else 1.0)
            if sv.get("view_set") else None
        )
        if pairs:
            m_addr = next((h.get("address") for h, _ in pairs if h.get("role") == "match"), None)
            sv["view_set"] = {"houses": [
                {"door": h.get("door"), "role": h.get("role"),
                 "address": view_set_label(h, m_addr) if h.get("door") is not None else None,
                 "licensed": None if h.get("licensed") is None else bool(h.get("licensed")),
                 "epc_band": h.get("epc_band"),
                 "door_inferred": bool(h.get("door_inferred")), "on_record": h.get("on_record", True),
                 "photo_checked": h.get("vision_share") is not None, "share": round(x, 4)}
                for h, x in pairs]}
        else:
            sv.pop("view_set", None)
        prettify_property_text(p)
        kept_props.append(p)

    # Rebuild landlords cleanly from kept high-confidence properties only.
    props_by_alias: dict[str, list[dict[str, Any]]] = {}
    for p in kept_props:
        alias = p.get("agent_name")
        if alias and alias != "Unattributed Agent":
            props_by_alias.setdefault(alias, []).append(p)

    rebuilt_landlords: list[dict[str, Any]] = []
    for alias, l_props in props_by_alias.items():
        if len(l_props) < 2:
            continue
        rents = [float(x["rent_pcm"]) for x in l_props if x.get("rent_pcm")]
        beds = [int(x["bedrooms"]) for x in l_props if x.get("bedrooms")]
        councils = sorted({str(x.get("council")) for x in l_props if x.get("council") and x.get("council") != "Unresolved"})
        streets = {str(x.get("street_key") or x.get("address") or "") for x in l_props}
        lats = [float(x["lat"]) for x in l_props if x.get("lat") is not None]
        lngs = [float(x["lng"]) for x in l_props if x.get("lng") is not None]
        n_li = sum(1 for x in l_props if x.get("verdict_tier") == "likely_illegal")
        n_hp = sum(1 for x in l_props if x.get("verdict_tier") == "high_priority")
        avg_rent = round(sum(rents) / len(rents), 1) if rents else 0.0
        total_rent = round(sum(rents), 1)
        shadow_cnt = sum(1 for x in l_props if "shadow_hmo_indicator" in (x.get("flag_kinds") or []))
        room_cnt = sum(1 for x in l_props if "room_count_inflation" in (x.get("flag_kinds") or []))
        mees_cnt = sum(1 for x in l_props if "mees_breach" in (x.get("flag_kinds") or []))

        max_span_km = 0.0
        for i in range(len(lats)):
            for j in range(i + 1, len(lats)):
                dlat = math.radians(lats[j] - lats[i])
                dlng = math.radians(lngs[j] - lngs[i])
                a_h = (
                    math.sin(dlat / 2) ** 2
                    + math.cos(math.radians(lats[i])) * math.cos(math.radians(lats[j])) * math.sin(dlng / 2) ** 2
                )
                max_span_km = max(max_span_km, 6371.0 * 2 * math.asin(min(1.0, math.sqrt(a_h))))

        rebuilt_landlords.append({
            "agent_name": alias,
            "n_properties": len(l_props),
            "n_streets": len(streets),
            "n_likely_illegal": n_li,
            "n_high_priority": n_hp,
            "n_strong": n_li + n_hp,
            "councils": councils,
            "is_multi_council": len(councils) >= 2,
            "flag_kinds": sorted({k for x in l_props for k in (x.get("flag_kinds") or [])}),
            "max_p_statutory": round(max((float(x.get("p_statutory") or 0.0) for x in l_props), default=0.0), 4),
            "max_p_joint": round(max((float(x.get("p_calibrated") or 0.0) for x in l_props), default=0.0), 4),
            "centroid_lat": round(sum(lats) / len(lats), 6) if lats else None,
            "centroid_lng": round(sum(lngs) / len(lngs), 6) if lngs else None,
            "total_rent_pcm": total_rent,
            "avg_rent_pcm": avg_rent,
            "annual_rent_roll": round(total_rent * 12, 1),
            "max_span_km": round(max_span_km, 1),
            "avg_bedrooms": round(sum(beds) / len(beds), 1) if beds else None,
            "shadow_hmo_pct": round((shadow_cnt / len(l_props)) * 100, 1),
            "room_inflation_pct": round((room_cnt / len(l_props)) * 100, 1),
            "mees_breach_pct": round((mees_cnt / len(l_props)) * 100, 1),
            "listing_ids": [x["listing_id"] for x in l_props],
        })

    rebuilt_landlords.sort(
        key=lambda l: (-l["n_likely_illegal"], -l["n_high_priority"], -l["n_properties"])
    )

    kept_aliases = {p["agent_name"] for p in kept_props if p.get("agent_name") != "Unattributed Agent"}
    public_clusters: list[dict[str, Any]] = []
    for c in data.get("clusters") or []:
        canon_alias = anonymise_landlord_name(c.get("canonical_name"), name_map, used_aliases)
        members = [
            anonymise_landlord_name(m.strip(), name_map, used_aliases)
            for m in re.split(r"[;,]", str(c.get("member_names") or ""))
            if m.strip()
        ]
        if canon_alias not in kept_aliases and not any(m in kept_aliases for m in members):
            continue
        raw_cid = str(c.get("cluster_id") or "")
        if raw_cid.startswith("agent:") or any(rn in raw_cid for rn in scrub_names):
            c["cluster_id"] = f"alias:{canon_alias}"
        c["canonical_name"] = canon_alias
        c["member_names"] = ", ".join(dict.fromkeys(members))
        # Counts from the published alerts only: the raw ones count held-back adverts
        # and name councils where nothing is published.
        names = {canon_alias, *members}
        cprops = [p for p in kept_props if p.get("agent_name") in names]
        c["n_flagged_listings"] = len(cprops)
        c["n_strong_flags"] = sum(1 for p in cprops if p.get("severity") == "strong")
        c["max_p_joint"] = round(max((p.get("max_p_joint") or 0.0 for p in cprops), default=0.0), 4)
        c["councils"] = ", ".join(sorted({p["council"] for p in cprops
                                          if p.get("council") and p["council"] != "Unresolved"}))
        public_clusters.append(c)
    public_clusters.sort(key=lambda x: (-x["n_flagged_listings"], -x["n_strong_flags"], -x["max_p_joint"]))

    data["properties"] = kept_props
    data["held_back"] = held_back
    data["landlords"] = rebuilt_landlords
    data["clusters"] = public_clusters

    tier_counts = Counter(p["verdict_tier"] for p in kept_props)
    stats = data.setdefault("stats", {})
    stats["flagged_properties"] = len(kept_props)
    stats["excluded_low_or_refuted"] = len(all_props) - len(kept_props)
    stats["likely_illegal"] = tier_counts.get("likely_illegal", 0)
    stats["high_priority"] = tier_counts.get("high_priority", 0)
    stats["needs_review"] = 0
    stats["downgraded"] = 0
    stats["strong_breaches"] = len(kept_props)
    stats["multi_breach_properties"] = sum(1 for p in kept_props if (p.get("n_distinct_flag_kinds") or 0) >= 2)
    stats["repeat_landlords"] = len(rebuilt_landlords)
    stats["tier_counts"] = {
        "likely_illegal": tier_counts.get("likely_illegal", 0),
        "high_priority": tier_counts.get("high_priority", 0),
    }
    stats["authority_coverage"] = coverage
    if isinstance(stats.get("landlord_benchmarks"), dict):
        stats["landlord_benchmarks"] = _published_benchmarks(kept_props, rebuilt_landlords)

    return _nonfinite_to_none(data)


def _published_benchmarks(props: list[dict[str, Any]], landlords: list[dict[str, Any]]) -> dict[str, Any]:
    """The landlord benchmarks, over the published alerts and the landlords rebuilt from
    them; the raw ones counted held-back adverts. No rent per bedroom: a room advert's
    rent is one room's, so dividing it by the house's bedrooms means nothing."""
    n = len(props)
    beds = [p["bedrooms"] for p in props if p.get("bedrooms")]
    return {
        "total_repeat_landlords": len(landlords),
        "repeat_landlords": len(landlords),
        "total_portfolio_properties": sum(l.get("n_properties") or 0 for l in landlords),
        "total_annual_rro": round(sum(l.get("annual_rent_roll") or 0 for l in landlords), 1),
        "median_span_km": (round(float(statistics.median([l.get("max_span_km") or 0 for l in landlords])), 1)
                           if landlords else None),
        "multi_council_pct": (round(sum(1 for l in landlords if l.get("is_multi_council")) / len(landlords) * 100, 1)
                              if landlords else None),
        "cohort_room_inflation_pct": (round(sum(1 for p in props if "room_count_inflation" in (p.get("flag_kinds") or []))
                                            / n * 100, 1) if n else None),
        "cohort_shadow_hmo_pct": (round(sum(1 for p in props if "shadow_hmo_indicator" in (p.get("flag_kinds") or []))
                                        / n * 100, 1) if n else None),
        "cohort_mean_bedrooms": round(float(statistics.mean(beds)), 1) if beds else None,
    }


def _nonfinite_to_none(obj: Any) -> Any:
    """Replace NaN/inf floats with None so the public payload is strict JSON.

    Browsers' ``JSON.parse`` rejects bare ``NaN``; a missing value is exported
    as ``null`` (never imputed).
    """
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _nonfinite_to_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_nonfinite_to_none(v) for v in obj]
    return obj


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Raw input JSON path")
    parser.add_argument("--output", type=Path, required=True, help="Calibrated output JSON path")
    parser.add_argument(
        "--public-frontend",
        action="store_true",
        help="Apply public frontend sanitisation (anonymise landlords, drop FOI/refuted/downgraded items, add authority coverage)",
    )
    args = parser.parse_args()

    raw = json.loads(args.input.read_text(encoding="utf-8"))
    calibrated = recalibrate_payload(raw)
    if args.public_frontend:
        calibrated = sanitise_public_payload(calibrated)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(calibrated, separators=(",", ":"), allow_nan=not args.public_frontend),
        encoding="utf-8",
    )

    s = calibrated["stats"]
    print(f"Calibrated {s['flagged_properties']} properties -> {args.output}")
    print(f"Tiers: {s['tier_counts']}")
    if args.public_frontend:
        cov = s["authority_coverage"]
        print(
            f"Coverage: {cov['indexed_councils']}/{cov['total_ew_authorities']} ({cov['coverage_pct']}%) | "
            f"HMOs: {cov.get('hmo_coverage_pct', 0.0)}% | Repeat landlords: {s['repeat_landlords']}"
        )
    else:
        print(f"SV stats: {s['sv_stats']} | refutations fixed: {s['calibration_summary']['sv_refutations_fixed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
