"""Probabilistic record linkage between listings and licence registers.

A Fellegi-Sunter model over hand-specified agreement levels. Hand-specified
rather than EM-estimated because we have no labelled training pairs at the
start; the ``m``/``u`` values below are priors that should be re-estimated from
adjudicated review outcomes once a few hundred exist. :func:`calibrate` does
that re-estimation.

Why not just fuzzy string matching? Because a Levenshtein score conflates
disagreement that is highly informative (different house number on the same
street) with disagreement that is nearly uninformative ("Rd" vs "Road"). The
agreement-level formulation prices each field separately, and yields a
posterior that can be thresholded defensibly.
"""

from __future__ import annotations

import datetime as dt
import math
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum

from rapidfuzz import fuzz

from .normalise import CanonAddress


class Agreement(StrEnum):
    EXACT = "exact"
    NEAR = "near"
    PARTIAL = "partial"
    MISSING = "missing"
    DISAGREE = "disagree"


# m = P(level | records refer to the same property)
# u = P(level | records refer to different properties)
#
# Critical calibration point, and the easiest way to get this model badly wrong:
# **u must be conditioned on the blocked population, not the national one.**
# Candidates only reach the scorer if they already share a street or postcode,
# so P(postcode agrees | non-match) inside a block is close to 1, not close to
# zero. Setting u from national frequencies gives the blocking keys enormous
# spurious weight, with the result that two different houses on the same street
# score as a probable match because the postcode and street agree. The fields
# used for blocking are therefore given near-neutral log-odds, and the building
# number carries the discrimination, which is where it belongs.
#
# The number u values follow from numbering density: on a street with roughly
# 200 addressable buildings, the chance that an unrelated licence carries the
# same number as the listing is around 1 in 200.
WEIGHTS: dict[str, dict[Agreement, tuple[float, float]]] = {
    "postcode": {
        Agreement.EXACT: (0.90, 0.450),    # full unit postcode; near-neutral in block
        Agreement.PARTIAL: (0.08, 0.350),  # outward code only
        Agreement.MISSING: (0.02, 0.100),
        Agreement.DISAGREE: (0.005, 0.600),
    },
    "street": {
        Agreement.EXACT: (0.93, 0.800),    # a blocking key: deliberately weak
        Agreement.NEAR: (0.05, 0.060),     # token-set overlap, e.g. trailing locality
        Agreement.MISSING: (0.01, 0.030),
        Agreement.DISAGREE: (0.01, 0.850),
    },
    "number": {
        Agreement.EXACT: (0.90, 0.006),    # the real discriminator
        Agreement.NEAR: (0.05, 0.004),     # 23 vs 23A: same building, different unit
        Agreement.MISSING: (0.04, 0.120),  # street-only listing: cannot identify
        Agreement.DISAGREE: (0.01, 0.870),
    },
    "sub_building": {
        Agreement.EXACT: (0.60, 0.060),
        Agreement.MISSING: (0.35, 0.500),  # very common; carries little weight
        Agreement.DISAGREE: (0.05, 0.440),
    },
}

# Prior odds that a randomly drawn candidate pair inside a block is a match.
# Median blocked candidate set across the registers seen so far is about a
# dozen, hence 1/12. This is worth measuring per council rather than assuming,
# because dense student streets run far higher and suburban streets far lower.
DEFAULT_PRIOR_ODDS = 1 / 12


@dataclass(slots=True)
class MatchScore:
    licence_id: str
    posterior: float
    log_odds: float
    features: dict[str, Agreement]

    def explain(self) -> str:
        parts = [f"{k}={v.value}" for k, v in self.features.items()]
        return f"p={self.posterior:.3f} ({', '.join(parts)})"


def _cmp_postcode(a: CanonAddress, b: CanonAddress) -> Agreement:
    if a.postcode_outward is None or b.postcode_outward is None:
        return Agreement.MISSING
    if a.postcode_outward != b.postcode_outward:
        return Agreement.DISAGREE
    if a.postcode_inward and b.postcode_inward:
        return Agreement.EXACT if a.postcode_inward == b.postcode_inward else Agreement.DISAGREE
    return Agreement.PARTIAL


def _cmp_street(a: CanonAddress, b: CanonAddress) -> Agreement:
    if not a.street_key or not b.street_key:
        return Agreement.MISSING
    if a.street_key == b.street_key:
        return Agreement.EXACT
    # Token-set ratio handles the common failure of locality names being pulled
    # into the street field on comma-less addresses.
    if fuzz.token_set_ratio(a.street_key, b.street_key) >= 90:
        return Agreement.NEAR
    if fuzz.token_sort_ratio(a.street_key, b.street_key) >= 85:
        return Agreement.NEAR
    return Agreement.DISAGREE


def _cmp_number(a: CanonAddress, b: CanonAddress) -> Agreement:
    if a.primary_number is None or b.primary_number is None:
        return Agreement.MISSING
    if a.primary_number != b.primary_number:
        return Agreement.DISAGREE
    if (a.number_suffix or "") == (b.number_suffix or ""):
        return Agreement.EXACT
    return Agreement.NEAR


def _cmp_sub(a: CanonAddress, b: CanonAddress) -> Agreement:
    if not a.sub_building or not b.sub_building:
        return Agreement.MISSING
    if a.sub_building == b.sub_building:
        return Agreement.EXACT
    if fuzz.ratio(a.sub_building, b.sub_building) >= 90:
        return Agreement.EXACT
    return Agreement.DISAGREE


COMPARATORS = {
    "postcode": _cmp_postcode,
    "street": _cmp_street,
    "number": _cmp_number,
    "sub_building": _cmp_sub,
}


def compare(a: CanonAddress, b: CanonAddress) -> dict[str, Agreement]:
    return {name: fn(a, b) for name, fn in COMPARATORS.items()}


def score_pair(
    a: CanonAddress,
    b: CanonAddress,
    *,
    prior_odds: float = DEFAULT_PRIOR_ODDS,
    weights: dict[str, dict[Agreement, tuple[float, float]]] | None = None,
) -> tuple[float, float, dict[str, Agreement]]:
    """Return ``(posterior, log_odds, features)`` for one candidate pair."""
    w = weights or WEIGHTS
    features = compare(a, b)
    log_odds = math.log(prior_odds)
    for field, level in features.items():
        m, u = w[field][level]
        log_odds += math.log(m / u)
    posterior = 1.0 / (1.0 + math.exp(-log_odds))
    return posterior, log_odds, features


class AddressIndex:
    """Blocked index over (key, address) pairs, so we never do a full cross
    join. A national register set is a few hundred thousand rows; blocking
    on postcode outward plus street keeps candidate sets in the tens and
    makes the whole pipeline runnable on a laptop, which is the cost
    constraint that matters.

    This is the generic blocking-and-scoring core shared by LicenceIndex
    (which adds absence-reasoning bookkeeping: on_street, snapshot_date,
    covered_postcode_outward) and epc.py's EPC-to-listing matching, which
    needs the same address-matching but none of the licence-specific
    absence machinery. ``key`` is deliberately a plain string, not a
    Licence/EpcRecord id type, so either can use this directly.
    """

    def __init__(self) -> None:
        self._by_key: dict[str, list[tuple[str, CanonAddress]]] = defaultdict(list)
        self._by_street: dict[tuple[str | None, str], list[str]] = defaultdict(list)
        self._addresses: dict[str, CanonAddress] = {}
        # Every postcode-outward code that appears on at least one added
        # address - an approximate but safe proxy for "which areas does this
        # index actually hold data for". Approximate because a source with
        # zero entries in one particular outward code (rare but possible)
        # would wrongly read as uncovered - the safe direction to be wrong
        # in, since it only ever under-asserts coverage, never over-asserts
        # it. Without this, a query for a postcode belonging to an area
        # whose data was never loaded at all (e.g. Salford when only
        # Manchester's register is loaded) returns zero matches
        # indistinguishably from "checked and genuinely absent" - see
        # absence_posterior's no_coverage gate, which uses this on a
        # LicenceIndex, and street_records below, which any AddressIndex
        # can use the same way regardless of what it's indexing.
        self.covered_postcode_outward: set[str] = set()
        # Every street_key that appears on at least one added address,
        # regardless of postcode - a free gazetteer when this index was
        # built from a large, real-address source (e.g. epc.py's EPC
        # records: 44,814 distinct street keys, verified against real
        # data). Deliberately postcode-agnostic: the question this answers
        # is "does this token pattern look like a real UK street at all",
        # not "is this the specific street in this specific area" - proven
        # useful because real data shows the two failure modes separate
        # cleanly. Verified: none of "sharston"/"rusholme"/"hulme"/"ilford"
        # (locality names OpenRent's location field sometimes returns with
        # no actual street, normalise_address's own "locality contamination
        # of the street key" limitation - see CLAUDE.md) appear anywhere in
        # the EPC corpus's street keys, while genuine streets like
        # "schuster rd" do. See triage.check_no_epc and check_advertised_
        # room_count_inconsistency, which use this to stop asserting
        # anything about a "street" that was never a street to begin with.
        self.known_street_keys: set[str] = set()

    def add(self, key: str, addr: CanonAddress) -> None:
        self._addresses[key] = addr
        for block_key in addr.blocking_keys():
            self._by_key[block_key].append((key, addr))
        if addr.street_key:
            self._by_street[(addr.postcode_outward, addr.street_key)].append(key)
            self.known_street_keys.add(addr.street_key)
        if addr.postcode_outward:
            self.covered_postcode_outward.add(addr.postcode_outward)

    def __len__(self) -> int:
        return len(self._addresses)

    def candidates(self, addr: CanonAddress) -> dict[str, CanonAddress]:
        out: dict[str, CanonAddress] = {}
        for block_key in addr.blocking_keys():
            for k, kaddr in self._by_key.get(block_key, ()):
                out[k] = kaddr
        return out

    def street_records(self, addr: CanonAddress) -> list[str]:
        """Keys on the same street, regardless of building number - used
        both for absence reasoning (LicenceIndex, via on_street) and for
        street-level probabilistic matching against a source with no
        street number at all (see epc.street_level_match): every OpenRent
        listing this session, for instance - 0/1088 real ones carried a
        house number - so a specific address match can never clear a
        "confident" threshold, but the set of candidates on the same
        street is still real, useful evidence with its own uncertainty.
        """
        if not addr.street_key:
            return []
        ids = list(self._by_street.get((addr.postcode_outward, addr.street_key), []))
        if ids:
            return ids
        # Fall back to street name alone when the listing has no postcode.
        for (_ow, street), keys in self._by_street.items():
            if street == addr.street_key:
                ids.extend(keys)
        return ids

    def match(
        self,
        addr: CanonAddress,
        *,
        prior_odds: float = DEFAULT_PRIOR_ODDS,
        min_posterior: float = 0.05,
    ) -> list[MatchScore]:
        scored: list[MatchScore] = []
        for k, kaddr in self.candidates(addr).items():
            p, lo, feats = score_pair(addr, kaddr, prior_odds=prior_odds)
            if p >= min_posterior:
                scored.append(MatchScore(k, round(p, 4), round(lo, 3), feats))
        scored.sort(key=lambda s: s.posterior, reverse=True)
        return scored


class LicenceIndex(AddressIndex):
    """AddressIndex plus the absence-reasoning bookkeeping only licence
    registers need: how stale the oldest folded-in register is
    (snapshot_date). street_records and covered_postcode_outward now live
    on the base class - every AddressIndex gets them, not just this one.
    """

    def __init__(self, *, snapshot_date: dt.date | None = None) -> None:
        super().__init__()
        # The oldest snapshot date among all registers folded into this index.
        # An index built from several councils' registers is only as fresh as
        # its stalest source: absence reasoning must be gated on that date, not
        # on whichever register happens to cover the street in question.
        self.snapshot_date = snapshot_date
        # Per-postcode-outward snapshot date so a multi-council index can
        # accurately distinguish a genuinely stale register (e.g. Stockport >180d)
        # from a fresh one (e.g. Sheffield/Manchester <90d) while keeping
        # self.snapshot_date as the global floor fallback.
        self.snapshot_by_postcode_outward: dict[str, dt.date] = {}

    def add(
        self,
        licence_id: str,
        addr: CanonAddress,
        *,
        snapshot_date: dt.date | None = None,
    ) -> None:
        super().add(licence_id, addr)
        if snapshot_date is not None:
            self.snapshot_date = (
                snapshot_date
                if self.snapshot_date is None
                else min(self.snapshot_date, snapshot_date)
            )
            if addr.postcode_outward:
                ow = addr.postcode_outward
                prev = self.snapshot_by_postcode_outward.get(ow)
                self.snapshot_by_postcode_outward[ow] = (
                    snapshot_date if prev is None else min(prev, snapshot_date)
                )

    def snapshot_date_for(self, addr: CanonAddress) -> dt.date | None:
        """Return the snapshot date for ``addr``'s postcode outward area if
        known, falling back to the global ``self.snapshot_date`` floor.
        """
        if addr.postcode_outward and addr.postcode_outward in self.snapshot_by_postcode_outward:
            return self.snapshot_by_postcode_outward[addr.postcode_outward]
        return self.snapshot_date

    def on_street(self, addr: CanonAddress) -> list[str]:
        """Licence ids on the same street. Used for absence reasoning.
        Kept as a name-compatible alias: street_records is the same thing,
        generalised to any AddressIndex, not just this one."""
        return self.street_records(addr)


# ---------------------------------------------------------------------------
# Absence reasoning
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class AbsenceEvidence:
    """Evidence that no licence covers a listing.

    Absence is the cheapest and strongest signal available, and it behaves very
    differently depending on whether the street holds *zero* licences or merely
    *few*:

    * Zero licences on the street, and the listing needs one, is a near-certain
      breach modulo register completeness. Address ambiguity is irrelevant,
      because every candidate building on the street is unlicensed.
    * Some licences on the street reduces to a base rate. It says something
      about the street, not about this property, and must not be presented as
      though it identified a specific offender.
    """

    licences_on_street: int
    plausible_dwellings: int | None
    p_unlicensed: float
    reasoning: str
    is_street_level_only: bool
    stale: bool = False
    snapshot_date: dt.date | None = None
    # True when this address's postcode-outward code appears in no loaded
    # register at all (LicenceIndex.covered_postcode_outward) - e.g. a
    # Salford address queried against an index built only from Manchester's
    # register. Distinct from "zero licences on a covered street": that's
    # real absence evidence, this is simply never having checked. A harder
    # gate than `stale` - it's not about trusting an assumption, there is no
    # register here to be stale or fresh.
    no_coverage: bool = False


def absence_posterior(
    addr: CanonAddress,
    index: LicenceIndex,
    *,
    listing_seen: dt.date | None = None,
    plausible_dwellings: int | None = None,
    register_completeness: float = 0.97,
    licensed_share_of_hmo_stock: float = 0.55,
) -> AbsenceEvidence:
    """Posterior that the advertised property holds no licence.

    ``register_completeness`` accounts for licences the council holds but did
    not publish or export correctly; it caps how confident absence can make us.
    It does **not** account for the register simply being older than the
    listing - that is a different failure mode with a different remedy, and is
    handled below as a hard gate (``stale``) rather than folded into this
    probability. See CLAUDE.md invariant 5: never assert absence of a licence
    past the register snapshot date.

    ``licensed_share_of_hmo_stock`` is the base rate used when the property
    cannot be pinned to a building: HMO-sized lets are far more likely to be
    licensed than a random dwelling, so treating the street as a uniform urn
    would badly overstate the breach rate.
    """
    on_street = index.on_street(addr)
    n_lic = len(on_street)
    eff_snapshot = index.snapshot_date_for(addr)
    stale = (
        listing_seen is not None
        and eff_snapshot is not None
        and listing_seen > eff_snapshot
    )
    no_coverage = (
        bool(index.covered_postcode_outward)
        and addr.postcode_outward is not None
        and addr.postcode_outward not in index.covered_postcode_outward
    )

    exact = [s for s in index.match(addr) if s.posterior >= 0.5]
    if exact:
        # A positive match is an identification, not an absence claim, so
        # staleness of the register does not weaken it.
        return AbsenceEvidence(
            licences_on_street=n_lic,
            plausible_dwellings=plausible_dwellings,
            p_unlicensed=round(1 - max(s.posterior for s in exact), 4),
            reasoning="A licence matches this address with high posterior.",
            is_street_level_only=False,
            snapshot_date=eff_snapshot,
        )

    if n_lic == 0:
        reasoning = (
            "No licence exists anywhere on this street in the register, so "
            "the listing is unlicensed regardless of which building it is. "
            "Remaining doubt is register completeness, not identification."
        )
        if no_coverage:
            reasoning = (
                f"Postcode {addr.postcode_outward} is not covered by any loaded "
                "register - this index has never checked this area at all, which "
                "is not the same as checking and finding nothing. Absence cannot "
                "be asserted outside register coverage."
            )
        elif stale and eff_snapshot is not None:
            reasoning = (
                "No licence exists on this street, but the listing was seen "
                f"after the register snapshot of {eff_snapshot.isoformat()}; "
                "a licence could have been granted since. Absence cannot be "
                "asserted past the snapshot date."
            )
        return AbsenceEvidence(
            licences_on_street=0,
            plausible_dwellings=plausible_dwellings,
            p_unlicensed=round(register_completeness, 4),
            reasoning=reasoning,
            is_street_level_only=False,
            stale=stale,
            snapshot_date=eff_snapshot,
            no_coverage=no_coverage,
        )

    if not addr.is_street_only:
        # We know the building and no licence matched it, but there are licences
        # nearby, which raises the chance that a parse failure hid the true one.
        return AbsenceEvidence(
            licences_on_street=n_lic,
            plausible_dwellings=plausible_dwellings,
            p_unlicensed=0.80,
            reasoning=(
                f"Building identified and unmatched, but {n_lic} licence(s) on "
                "the same street mean a normalisation failure cannot be excluded."
            ),
            is_street_level_only=False,
            stale=stale,
            snapshot_date=eff_snapshot,
            no_coverage=no_coverage,
        )

    # Street-only listing with some licences present: base rate only.
    if plausible_dwellings and plausible_dwellings > n_lic:
        share_licensed = n_lic / plausible_dwellings
        # Reweight towards the HMO-specific base rate rather than the raw share.
        p = 1 - max(share_licensed, licensed_share_of_hmo_stock)
    else:
        p = 1 - licensed_share_of_hmo_stock
    return AbsenceEvidence(
        licences_on_street=n_lic,
        plausible_dwellings=plausible_dwellings,
        p_unlicensed=round(max(p, 0.0), 4),
        no_coverage=no_coverage,
        reasoning=(
            "Listing gives street but not building. This is a street-level base "
            "rate, not evidence about a specific property; the address must be "
            "resolved before any conclusion is drawn."
        ),
        is_street_level_only=True,
        stale=stale,
        snapshot_date=eff_snapshot,
    )


def staleness_discount(
    days_stale: int, *, half_life_days: float = 180.0, floor: float = 0.3, ceiling: float = 0.9
) -> float:
    """How much to trust an absence claim that's known to be stale.

    Used only by triage.second_pass_stale_flags: the first pass's hard gate
    (CLAUDE.md invariant 5) already refuses to assert absence past the
    snapshot date, full stop. This function exists for an explicit,
    separately-run second pass that assumes the register is still accurate
    anyway and wants a confidence number to go with that assumption, not a
    replacement for the gate.

    Exponential decay, half-life 180 days: a listing seen a week after the
    snapshot is barely discounted (a licence being granted in that window is
    unlikely), a listing seen a year after it is discounted hard (councils
    grant licences continuously; a year of missed grants is plausible). The
    half-life itself is a guess, not fitted to anything - there's no dataset
    of "how often do councils grant a new licence per week" to calibrate
    against yet. ``ceiling`` caps even zero-day staleness below 1.0, so a
    second-pass flag can never look as confident as a genuinely fresh one;
    ``floor`` stops the discount going to zero for very old snapshots, since
    the underlying evidence (no licence existed as of some date) still has
    *some* value even years later.
    """
    if days_stale <= 0:
        return ceiling
    return max(floor, ceiling * (0.5 ** (days_stale / half_life_days)))


def mandatory_staleness_discount(
    days_stale: int,
    *,
    max_stale_days: int = 180,
    half_life_days: float = 90.0,
    floor: float = 0.05,
    ceiling: float = 0.80,
) -> float:
    """Steeper staleness discount specifically for ``NO_LICENCE_MANDATORY``.

    Mandatory HMO licensing (Housing Act 2004 s.55(2)(a), 5+ occupants in 2+
    households) is a universal national duty that landlords of 5+ bed HMOs
    routinely apply for upon letting or conversion, and councils grant new
    mandatory HMO licences continuously. When a council's HMO register is
    genuinely stale (``days_stale > max_stale_days``, default 180 days — the
    same threshold that triggers a WDTK FOI refresh request), an apparent
    ``no_licence_mandatory`` is overwhelmingly likely to be register lag
    rather than a real unlicensed HMO, so the discount drops immediately to
    ``floor`` (0.05), keeping ``p_joint`` well below the operational review
    threshold while preserving a non-zero trace for auditability.
    """
    if days_stale <= 0:
        return ceiling
    if days_stale > max_stale_days:
        return floor
    return max(floor, ceiling * (0.5 ** (days_stale / half_life_days)))


# ---------------------------------------------------------------------------
# Calibration from adjudicated outcomes
# ---------------------------------------------------------------------------


def calibrate(
    labelled: list[tuple[CanonAddress, CanonAddress, bool]],
    *,
    smoothing: float = 1.0,
) -> dict[str, dict[Agreement, tuple[float, float]]]:
    """Re-estimate ``m``/``u`` from adjudicated pairs.

    Feed this the reviewer's accept/reject decisions. Roughly 300 adjudicated
    pairs is enough to beat the hand-set priors; below that the priors are
    safer because Laplace smoothing dominates.
    """
    counts: dict[str, dict[Agreement, list[float]]] = {
        f: {lvl: [smoothing, smoothing] for lvl in WEIGHTS[f]} for f in WEIGHTS
    }
    for a, b, is_match in labelled:
        for field, level in compare(a, b).items():
            if level not in counts[field]:
                continue
            counts[field][level][0 if is_match else 1] += 1.0

    out: dict[str, dict[Agreement, tuple[float, float]]] = {}
    for field, levels in counts.items():
        m_total = sum(v[0] for v in levels.values())
        u_total = sum(v[1] for v in levels.values())
        out[field] = {
            lvl: (v[0] / m_total, v[1] / u_total) for lvl, v in levels.items()
        }
    return out
