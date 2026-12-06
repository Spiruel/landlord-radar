"""Breaches detectable from the advert alone, with no address matching.

This is the cheapest tier in the system and should be built first. It needs no
register join, so it has no identification uncertainty: ``p_identity`` is 1.0
because the advert itself is the evidence and the advertiser is named on it.
It is also the tier where a rules engine beats a language model outright, on
cost, latency, determinism and auditability. An LLM is reserved for the
residue: adverts whose wording is ambiguous enough that the rules abstain.

Statutory basis for each rule is recorded on the flag, because a flag without a
citation is not actionable by a reviewer.
"""

from __future__ import annotations

import datetime as dt
import re

from .schema import Flag, FlagKind, Listing, Severity, Tenure

# ---------------------------------------------------------------------------
# Tenant Fees Act 2019: prohibited payments
# ---------------------------------------------------------------------------

# Permitted payments are exhaustively listed in Sch 1. Anything else charged in
# connection with a tenancy is prohibited. These patterns target the charges
# that persisted in adverts after commencement.
_PROHIBITED_FEE_PATTERNS: list[tuple[str, str]] = [
    (r"\badmin(?:istration)?\s+(?:fee|charge)\b", "administration fee"),
    (r"\breferenc(?:ing|e)\s+(?:fee|charge|cost)\b", "referencing fee"),
    (r"\bcredit\s+check\s+(?:fee|charge|cost)\b", "credit check fee"),
    (r"\bte(?:nancy|nnancy)\s+set[\s-]?up\s+(?:fee|charge)\b", "tenancy set-up fee"),
    (r"\binventory\s+(?:fee|charge)\b", "inventory fee"),
    (r"\bcheck[\s-]?out\s+(?:fee|charge)\b", "check-out fee"),
    (r"\brenewal\s+(?:fee|charge)\b", "renewal fee"),
    (r"\bguarantor\s+(?:fee|charge)\b", "guarantor fee"),
    (r"\bright\s+to\s+rent\s+(?:check\s+)?(?:fee|charge)\b", "right to rent check fee"),
    (r"\bprofessional\s+clean(?:ing)?\s+(?:fee|charge)\s+(?:of|at)?\s*£", "mandatory cleaning fee"),
]

# Wording that looks like a fee but is a permitted payment, so must not fire.
_FEE_EXCLUSIONS = [
    r"\bno\s+admin(?:istration)?\s+fees?\b",
    r"\bzero\s+admin\s+fees?\b",
    r"\bno\s+tenant\s+fees?\b",
    r"\bfee[\s-]?free\b",
    r"\bno\s+referencing\s+fees?\b",
    r"\bwe\s+do\s+not\s+charge\b",
]

# ---------------------------------------------------------------------------
# Benefit and source-of-income exclusions
# ---------------------------------------------------------------------------

# Blanket "No DSS" advertising was found to be unlawful indirect discrimination
# on grounds of sex and disability in county court rulings in 2020 (notably the
# York and Birmingham cases brought with Shelter's support). These are not
# binding precedent at appellate level, so the flag is framed as a likely
# unlawful term rather than a settled breach.
_DSS_PATTERNS: list[tuple[str, str]] = [
    (r"\bno\s+d\.?s\.?s\.?\b", "no DSS"),
    (r"\bno\s+housing\s+benefit\b", "no housing benefit"),
    (r"\bno\s+universal\s+credit\b", "no Universal Credit"),
    (r"\bno\s+benefits?\b(?!\s+(?:package|to))", "no benefits"),
    (r"\bnot\s+suitable\s+for\s+(?:those\s+on\s+)?benefits?\b", "not suitable for benefits"),
    (r"\bworking\s+(?:tenants|applicants)\s+only\b", "working tenants only"),
    (r"\bemployed\s+(?:tenants|applicants)\s+only\b", "employed only"),
]

# Weaker signal: widely used, arguably lawful, and included only as INFO so it
# never drives an accusation on its own.
_SOFT_EXCLUSION_PATTERNS = [
    (r"\bprofessionals?\s+only\b", "professionals only"),
    (r"\bno\s+students?\b", "no students"),
]


def _matches(text: str, patterns: list[tuple[str, str]]) -> list[str]:
    return [label for pat, label in patterns if re.search(pat, text, re.IGNORECASE)]


def check_prohibited_fees(listing: Listing) -> list[Flag]:
    text = listing.description
    clauses = [c for c in re.split(r"(?:[.;!\n]|(?<!\d)\.(?!\d))+", text) if c.strip()]
    filtered_clauses = [
        c for c in clauses
        if not any(re.search(p, c, re.IGNORECASE) for p in _FEE_EXCLUSIONS)
    ]
    hits: list[str] = []
    for clause in filtered_clauses:
        for h in _matches(clause, _PROHIBITED_FEE_PATTERNS):
            if h not in hits:
                hits.append(h)
    if not hits:
        return []
    return [
        Flag(
            listing_id=listing.listing_id,
            kind=FlagKind.PROHIBITED_FEE,
            p_identity=1.0,
            p_breach=0.80,
            severity=Severity.STRONG if len(hits) > 1 else Severity.REVIEW,
            evidence=[f"Advert references: {', '.join(hits)}"],
            statute="Tenant Fees Act 2019 s.1 and Sch 1",
        )
    ]


def check_deposit_cap(listing: Listing) -> list[Flag]:
    """Deposit cap: five weeks' rent, or six where annual rent is £50,000+.

    Pure arithmetic on two numbers the advert usually publishes, so this is
    close to free and has almost no false-positive mode beyond adverts that
    quote a deposit for a different tenancy length.
    """
    if not listing.deposit or not listing.rent_pcm:
        return []
    annual = listing.rent_pcm * 12
    weekly = annual / 52
    cap_weeks = 6 if annual >= 50_000 else 5
    cap = weekly * cap_weeks
    if listing.deposit <= cap * 1.02:  # 2% tolerance for rounding in adverts
        return []
    weeks = listing.deposit / weekly
    return [
        Flag(
            listing_id=listing.listing_id,
            kind=FlagKind.EXCESSIVE_DEPOSIT,
            p_identity=1.0,
            p_breach=0.90,
            severity=Severity.STRONG,
            evidence=[
                f"Deposit £{listing.deposit:,.0f} against rent £{listing.rent_pcm:,.0f} pcm "
                f"= {weeks:.1f} weeks, cap {cap_weeks} weeks (£{cap:,.0f})."
            ],
            statute="Tenant Fees Act 2019 Sch 1 para 2",
        )
    ]


_HOLDING_RE = re.compile(
    r"holding\s+(?:deposit|fee)\s*(?:of|:)?\s*£\s?([\d,]+(?:\.\d{2})?)", re.IGNORECASE
)


def check_holding_deposit(listing: Listing) -> list[Flag]:
    """Holding deposit is capped at one week's rent."""
    if not listing.rent_pcm:
        return []
    m = _HOLDING_RE.search(listing.description)
    if not m:
        return []
    amount = float(m.group(1).replace(",", ""))
    weekly = listing.rent_pcm * 12 / 52
    if amount <= weekly * 1.02:
        return []
    return [
        Flag(
            listing_id=listing.listing_id,
            kind=FlagKind.EXCESSIVE_HOLDING_DEPOSIT,
            p_identity=1.0,
            p_breach=0.88,
            severity=Severity.STRONG,
            evidence=[
                f"Holding deposit £{amount:,.0f} exceeds one week's rent "
                f"(£{weekly:,.0f})."
            ],
            statute="Tenant Fees Act 2019 Sch 1 para 3",
        )
    ]


# Renters' Rights Act 2025 provisions on advertising and letting, in force in England
# from 1 May 2026 (Commencement No. 2 Regulations 2026, SI 2026/421, regs 2-3).
RRA_IN_FORCE = dt.date(2026, 5, 1)

_CHILDREN_PATTERNS: list[tuple[str, str]] = [
    (r"\bno\s+(?:children|kids)\b", "no children"),
    (r"\bnot\s+suitable\s+for\s+(?:children|kids)\b", "not suitable for children"),
    (r"\b(?:adults?|no\s+one\s+under\s+18)\s+only\b", "adults only"),
]


def _rra_in_force(listing: Listing) -> bool:
    seen = listing.seen.date() if isinstance(listing.seen, dt.datetime) else listing.seen
    return seen is not None and seen >= RRA_IN_FORCE


def check_discriminatory_terms(listing: Listing) -> list[Flag]:
    """Blanket refusals of tenants on benefits, or (from 1 May 2026) with children.

    From 1 May 2026 the Renters' Rights Act 2025 forbids a landlord or agent to bar
    enquiries, viewings or tenancies because a child would live with or visit the tenant
    (s.33) or because the tenant claims benefits (s.34), or to apply a practice that makes
    them less likely to rent (civil penalty up to £7,000, s.40). The bare publisher of
    someone else's advert is carved out (ss.33(3)(a)(i), 34(3)(a)(i)), but an OpenRent
    advert is written by the landlord or agent letting the home. Before then only the
    Equality Act route existed: county court rulings in 2020 held blanket "No DSS" to be
    indirect discrimination, not appellate authority."""
    hits = _matches(listing.description, _DSS_PATTERNS)
    kids = _matches(listing.description, _CHILDREN_PATTERNS) if _rra_in_force(listing) else []
    soft = _matches(listing.description, _SOFT_EXCLUSION_PATTERNS)
    flags: list[Flag] = []
    if (hits or kids) and _rra_in_force(listing):
        sections = [s for s, h in (("s.33 (children)", kids), ("s.34 (benefits)", hits)) if h]
        flags.append(
            Flag(
                listing_id=listing.listing_id,
                kind=FlagKind.DISCRIMINATORY_TERMS,
                p_identity=1.0,
                p_breach=0.85,
                severity=Severity.REVIEW,
                evidence=[f"Blanket exclusion in the advert: {', '.join(hits + kids)}",
                          "Seen on or after 1 May 2026, when the Renters' Rights Act 2025 bans it."],
                statute=f"Renters' Rights Act 2025 {' and '.join(sections)}; civil penalty s.40",
            )
        )
    elif hits:
        flags.append(
            Flag(
                listing_id=listing.listing_id,
                kind=FlagKind.DISCRIMINATORY_TERMS,
                p_identity=1.0,
                p_breach=0.75,
                severity=Severity.REVIEW,
                evidence=[
                    f"Blanket income-source exclusion: {', '.join(hits)}",
                    "County court rulings in 2020 held blanket 'No DSS' policies "
                    "to be indirect discrimination; not appellate authority.",
                ],
                statute="Equality Act 2010 s.19",
            )
        )
    elif soft:
        flags.append(
            Flag(
                listing_id=listing.listing_id,
                kind=FlagKind.DISCRIMINATORY_TERMS,
                p_identity=1.0,
                p_breach=0.20,
                severity=Severity.INFO,
                evidence=[f"Soft exclusion wording only: {', '.join(soft)}"],
                statute="Equality Act 2010 s.19 (arguable)",
            )
        )
    return flags


_BIDDING_PATTERNS: list[tuple[str, str]] = [
    (r"\boffers?\s+(?:over|above|in\s+excess\s+of|exceeding)\s+£", "offers over a stated rent"),
    (r"\b(?:best|highest)\s+(?:offers?|bids?|bidder)\b", "best or highest offer"),
    (r"\bo\.?i\.?e\.?o\b", "offers in excess of"),
    (r"\b(?:bidding|bids?)\s+(?:war|process|welcome|invited)\b", "invites bids"),
]


def check_rental_bidding(listing: Listing) -> list[Flag]:
    """Inviting offers above the advertised rent, from 1 May 2026.

    Renters' Rights Act 2025 s.56(3)(a): a landlord or anyone acting for them must not
    invite or encourage offers of rent above the rent the advert states (s.56(2) makes
    stating one a requirement). Civil penalty up to £7,000, s.57."""
    if not _rra_in_force(listing):
        return []
    hits = _matches(listing.description, _BIDDING_PATTERNS)
    if not hits:
        return []
    return [Flag(
        listing_id=listing.listing_id, kind=FlagKind.RENTAL_BIDDING, p_identity=1.0, p_breach=0.80,
        severity=Severity.REVIEW,
        evidence=[f"The advert invites offers: {', '.join(hits)}",
                  "Seen on or after 1 May 2026, when the Renters' Rights Act 2025 bans rental bidding."],
        statute="Renters' Rights Act 2025 s.56(3)(a); civil penalty s.57",
    )]


_NUM_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
              "ten": 10, "eleven": 11, "twelve": 12}
_ADVANCE_RE = re.compile(
    r"\b(\d{1,2}|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+months?'?s?\s+"
    r"(?:of\s+)?rent\s+(?:paid\s+|payable\s+|required\s+)?(?:in\s+advance|up\s*front|upfront)\b"
    r"|\b(?:full\s+(?:year|term)'?s?|annual|year'?s)\s+rent\s+(?:paid\s+|payable\s+)?(?:in\s+advance|up\s*front|upfront)\b",
    re.IGNORECASE)


def check_rent_in_advance(listing: Listing) -> list[Flag]:
    """Asks for more than a month's rent before the tenancy, from 1 May 2026.

    Renters' Rights Act 2025 s.9 makes rent paid before the tenancy is entered into a
    prohibited payment under the Tenant Fees Act 2019 (new s.5A, Sch 1 para 1(1A)), and
    s.8 inserts Housing Act 1988 s.4B, under which a term making rent due in advance has
    no effect beyond the initial rent permitted before the tenancy. An advert asking for
    several months up front asks for what can no longer be required."""
    if not _rra_in_force(listing):
        return []
    m = _ADVANCE_RE.search(listing.description or "")
    if not m:
        return []
    if m.group(1):
        n = _NUM_WORDS.get(m.group(1).lower()) or int(m.group(1))
        if n < 2:
            return []
    return [Flag(
        listing_id=listing.listing_id, kind=FlagKind.RENT_IN_ADVANCE, p_identity=1.0, p_breach=0.70,
        severity=Severity.REVIEW,
        evidence=[f"The advert asks for rent up front: \"{m.group(0)}\"",
                  "Seen on or after 1 May 2026, when the Renters' Rights Act 2025 limits rent in advance."],
        statute=("Renters' Rights Act 2025 ss.8-9 (Housing Act 1988 s.4B; Tenant Fees Act 2019 s.5A, "
                 "Sch 1 para 1(1A))"),
    )]


# ---------------------------------------------------------------------------
# Minimum Energy Efficiency Standard
# ---------------------------------------------------------------------------

# The MEES floor for domestic private rented property in England and Wales has
# been EPC band E for all existing tenancies since 1 April 2020. The Warm Homes
# Plan of 21 January 2026 confirmed a rise to band C by 1 October 2030, to be
# measured against new metrics under a replacement EPC regime. Until that
# legislation is in force, only F and G lets are breaches, and the flag must
# not be written against the future standard.
MEES_FLOOR_BANDS = {"F", "G"}


EPC_VALID_YEARS = 10
_EPC_NOT_REQUIRED_RE = re.compile(r"\bEPC\s*(?:is\s*)?not\s*required\b", re.IGNORECASE)


def mees_applies(listing: Listing, lodgement_date: dt.date | None = None) -> tuple[bool, str | None]:
    """Whether the MEES regulations can bite on this let at all, and why not if they can't.

    The 2015 Regulations apply to a property let on a relevant tenancy that is legally
    required to have an EPC (reg 20, by way of the Energy Performance of Buildings
    (England and Wales) Regulations 2012). A room let on its own in a shared house is not
    a building or building unit and needs no EPC, and the advert saying "EPC not required"
    says the same. An EPC more than ten years old is no longer valid: a new letting needs
    a new one, which may rate better, so an old band F/G is not evidence of a breach now.
    This is not an exemption (those are registered on the PRS Exemptions Register, which
    is checked separately): it is whether the rules apply in the first place."""
    if listing.tenure is Tenure.ROOM_ONLY:
        return False, "A room let on its own needs no EPC, so the MEES rules don't apply to it."
    if _EPC_NOT_REQUIRED_RE.search(listing.description or ""):
        return False, "The advert says no EPC is required, so the MEES rules don't apply to it."
    if lodgement_date is not None and listing.seen is not None:
        if (listing.seen - lodgement_date).days > EPC_VALID_YEARS * 365.25:
            return False, (f"The EPC was lodged {lodgement_date.isoformat()}, over {EPC_VALID_YEARS} years before "
                           "the advert: it has expired, and a new letting needs a new one.")
    return True, None


def check_mees(listing: Listing, *, exempt_uprns: set[str] | None = None,
               uprn: str | None = None) -> list[Flag]:
    band = (listing.epc_band or "").strip().upper()[:1]
    if band not in MEES_FLOOR_BANDS:
        return []
    if not mees_applies(listing)[0]:
        return []
    if exempt_uprns and uprn and uprn in exempt_uprns:
        return []
    return [
        Flag(
            listing_id=listing.listing_id,
            kind=FlagKind.MEES_BREACH,
            p_identity=1.0,
            p_breach=0.85 if exempt_uprns is not None else 0.65,
            severity=Severity.STRONG,
            evidence=[
                f"Advertised EPC band {band}; MEES floor is band E for domestic "
                "private lets.",
                "Exemptions register checked."
                if exempt_uprns is not None
                else "Exemptions register NOT checked - a valid registered "
                     "exemption would defeat this flag.",
            ],
            statute=(
                "Energy Efficiency (Private Rented Property) (England and "
                "Wales) Regulations 2015 reg 23"
            ),
        )
    ]


ALL_TEXT_RULES = (
    check_prohibited_fees,
    check_deposit_cap,
    check_holding_deposit,
    check_discriminatory_terms,
    check_rental_bidding,
    check_rent_in_advance,
)


# Statutory HMO exemptions (Housing Act 2004 s.254 single household & Sch 14 PBSA / social housing)
_SINGLE_FAMILY_EXCLUSION_RE = re.compile(
    r"\b(?:single\s+family|family\s+only|families\s+only|no\s+sharers|not\s+suitable\s+for\s+sharers|ideal\s+for\s+(?:a\s+)?family|single\s+household)\b",
    re.IGNORECASE,
)
_PBSA_SOCIAL_EXCLUSION_RE = re.compile(
    r"\b(?:purpose[\s-]built\s+student|pbsa|student\s+halls|unite\s+students|iq\s+student|scape\s+student|vita\s+student|vitastudent|housing\s+association|registered\s+social\s+landlord|local\s+authority\s+housing|council\s+housing)\b",
    re.IGNORECASE,
)

# Sch 14 para 6: the owner living in the house with their household plus no more than
# two others is not an HMO. Only words saying the landlord lives there count: "join our
# home" or "live with us" is as often tenants finding a housemate, which is an HMO.
_RESIDENT_LANDLORD_RE = re.compile(
    r"\b(?:live[\s-]?in\s+(?:landlord|landlady|owner|host)"
    r"|(?:landlord|landlady|owner)s?\s+(?:also\s+)?(?:lives?|living|resides?)\b"
    r"|lodgers?|rent\s+a\s+room\s+scheme|owner[\s-]occupied"
    r"|join\s+(?:our|my)\s+(?:\w+\s+){0,2}family"
    r"|(?:our|my)\s+(?:\w+\s+){0,2}family\s+(?:home|household|house))\b",
    re.IGNORECASE,
)
# More than two others is an HMO even with the owner in: "3 lodgers", "four rooms available".
# Not "people": "a family of four people" is the owner's own household, not lodgers.
_THREE_PLUS_OTHERS_RE = re.compile(
    r"\b(?:[3-9]|three|four|five|six|seven|eight|nine)\s+(?:\w+\s+)?(?:lodgers|rooms|housemates|tenants|sharers)\b",
    re.IGNORECASE,
)


def detect_hmo_statutory_exemption(
    *,
    title: str = "",
    description: str = "",
    features: str = "",
    agent_name: str = "",
) -> tuple[str | None, str | None]:
    """Return ``(exemption_code, plain_reason)`` when advert text or operator
    indicates a statutory HMO exemption (single family household, Sch 14 PBSA/RSL, or
    a resident landlord with at most two others, Sch 14 para 6).
    """
    combined = " ".join(x for x in (title, description, features, agent_name) if x).strip()
    if not combined:
        return None, None
    m_pbsa = _PBSA_SOCIAL_EXCLUSION_RE.search(combined)
    if m_pbsa:
        return (
            "pbsa_or_social_landlord",
            f"Excluded under Housing Act 2004 Schedule 14: advert/operator matches exempt student hall or social housing ({m_pbsa.group(0)}).",
        )
    m_fam = _SINGLE_FAMILY_EXCLUSION_RE.search(combined)
    if m_fam:
        return (
            "single_family_only",
            f"Excluded under Housing Act 2004 s.254: advert specifies single-family/no-sharers household ({m_fam.group(0)}).",
        )
    m_rl = _RESIDENT_LANDLORD_RE.search(combined)
    if m_rl and not _THREE_PLUS_OTHERS_RE.search(combined):
        return (
            "resident_landlord",
            "Excluded under Housing Act 2004 Schedule 14 para 6: the advert says the landlord lives in "
            f"the home ({m_rl.group(0)}), and an owner's household with no more than two others is not an HMO.",
        )
    return None, None


def run_text_rules(listing: Listing) -> list[Flag]:
    flags: list[Flag] = []
    for rule in ALL_TEXT_RULES:
        flags.extend(rule(listing))
    flags.extend(check_mees(listing))
    return flags
