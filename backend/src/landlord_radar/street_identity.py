"""Which house on the street is the advert? The identity half of a street-only finding.

An advert that names a street but not a door ("Southbank Road, L7") could be any home
on that street that could hold it. A licence finding ("no HMO licence") holds for some
of those homes and not for others: a home that holds a fitting licence would make the
let legal. This module turns the street sweep (webapp: every building on the advert's
street in its district, from the EPC register and the licence register) into
p_identity: the probability that the advert is a home the finding holds for.

Scenarios, and how each is scored:

1. No home on the street could make the let legal (K = 0). The finding holds whichever
   house it is, so the exact house doesn't matter; what remains is whether the street
   is right: the measured rate for licence findings (identity_fit). It does not grow with the
   number of homes on the street: a long street is no likelier to be the right street.

2. K homes could make it legal, among N homes that could be the advert. A weighted
   mixture over the homes:

       p_identity = p_street * U / (U + r * K)

   U is the number of plausible homes that couldn't make it legal. r is how much
   likelier a licensed home is to be the advertised one than an unlicensed home that
   could hold the let: a licensed HMO is a known shared house and is re-let often,
   while most homes on a street are family homes. r is fitted from adverts whose
   house is known (door numbers read from the photos, Street View matches;
   scripts/fit_street_identity.py -> data/street_identity_fit.json), taking the upper
   end of its 95% interval so that uncertainty about r favours the landlord. Homes'
   own features (size, tenure) are not used: they were tried and don't tell a
   licensed HMO from the unlicensed large rentals around it
   (scripts/house_posterior_rejected.py).

   The mixture is capped at NATIONAL_UNLICENSED_SHARE: with a home on the street that
   could make the let legal, the advert is an unlicensed home no more often than
   licensable HMOs nationally are unlicensed. Without the cap a licensed house's own
   street-only advert scored 0.6 on a 150-home street (the placebo adverts of
   scripts/run_placebos.py), because the fitted r, from a small Street View-selected
   sample, treats every home on the street as a candidate HMO.

   A home is only plausible if it could hold the let: one whose EPC records fewer
   habitable rooms than the advert's bedrooms minus MAX_ROOMS_SHORTFALL is left out
   (licensed HMOs' EPCs record up to three rooms fewer than the licence, from
   conversions after the EPC). Missing room counts keep a home in. Licensed homes are
   always kept. Both choices lower p_identity, never raise it.

3. Several separate lets on the street at once, more than the homes that could make
   them legal. They can't all be licensed: at most K of them can sit in the K licensed
   homes, so on average each of the M lets that compete for the same K homes is in one
   of them at most K / M of the time. Each let's chance of being a legal one is capped
   at that. Lets only count as separate when they have different landlords and were
   live at the same time (webapp.street_let_groups): the same house advertised room by
   room or re-posted would otherwise fake the count.

4. The licence holder's name matches the advertiser. That licensed home is much likelier
   to be the advert: its weight is multiplied by R_HOLDER_MATCH (hand-set; not yet
   fitted). A holder who matches a different live advert on the street is taken as
   that advert's home, and stops counting as a legal home for the others. A holder who
   simply has a different name is not used as evidence: agents and companies often
   hold licences for landlords.

5. Street View or a door number read from the photos identifies the house: the sweep
   is not used (calibration handles that first).

Every hand-set value here is named, and the reliability audit (audits.reliability)
checks p_identity against Street View outcomes.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from landlord_radar.constants import NATIONAL_UNLICENSED_SHARE
from landlord_radar.identity_fit import p_street_known as _p_street_known

# Relative weight of a licensed home against a plausible unlicensed one, used only when
# there is no fit (data/street_identity_fit.json). Cautious: high favours the landlord.
# The first fit (5 Dec 2026, 67 known houses) found 2.7, 95% interval 1.6-4.7.
R_LICENSED_DEFAULT = 8.0
# A compliant home whose licence holder has the advertiser's name. Hand-set.
R_HOLDER_MATCH = 10.0
# An EPC may record up to this many habitable rooms fewer than the let has bedrooms.
MAX_ROOMS_SHORTFALL = 3

FIT_PATH = Path(__file__).resolve().parents[2] / "data" / "street_identity_fit.json"
_fit_cache: dict[str, Any] | None = None


def public_fit(path: Path | None = None) -> dict[str, Any]:
    """The fit's numbers the site quotes (r and its interval, how many adverts it rests
    on, and the hand-set values beside it), so its text renders them, not copies."""
    try:
        fit = json.loads((path or FIT_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        fit = {}
    out = {"r_used": float(fit.get("r_used") or R_LICENSED_DEFAULT), "p_street_known": _p_street_known(),
           "r_holder_match": R_HOLDER_MATCH, "max_rooms_shortfall": MAX_ROOMS_SHORTFALL}
    for k in ("fitted_at", "r_mle", "r_ci95", "n_mixed_street_cases", "n_licensed_hits", "r_without_street_view",
              "n_cases_without_street_view"):
        if fit.get(k) is not None:
            out[k] = fit[k]
    return out


def fitted_r(path: Path | None = None) -> float:
    """r from data/street_identity_fit.json (upper 95% bound), else the default."""
    global _fit_cache
    if path is None and _fit_cache is not None:
        return float(_fit_cache.get("r_used") or R_LICENSED_DEFAULT)
    p = path or FIT_PATH
    try:
        fit = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        fit = {}
    if path is None:
        _fit_cache = fit
    return float(fit.get("r_used") or R_LICENSED_DEFAULT)


# Share of adverts whose house is among the houses Street View viewed, when nothing is
# fitted: the point estimate of the first fit (23 of 29 photo house numbers, 5 Dec 2026).
VIEW_SET_DEFAULT = (0.61, 0.79, 0.90)  # (95% low, estimate, 95% high)


def fitted_view_set(path: Path | None = None) -> tuple[float, float, float]:
    """(low, estimate, high) chance the advertised home is among the houses Street View
    viewed, given the street is right: from adverts whose door their own photos show
    (scripts/fit_street_identity.py), else VIEW_SET_DEFAULT."""
    fitted_r(path)  # fills the cache
    fit = _fit_cache if path is None else json.loads((path).read_text(encoding="utf-8"))
    v = (fit or {}).get("view_set") or {}
    if v.get("ci95") and v.get("estimate") is not None:
        return float(v["ci95"][0]), float(v["estimate"]), float(v["ci95"][1])
    return VIEW_SET_DEFAULT


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    ph = k / n
    d = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / d
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def plausible(habitable_rooms: int | None, bedrooms: int | None) -> bool:
    """Could a home with this EPC room count hold a let of this many bedrooms?"""
    if habitable_rooms is None or not bedrooms:
        return True
    return habitable_rooms >= bedrooms - MAX_ROOMS_SHORTFALL


ADDRESS_DEPENDENT_KINDS = (
    "no_licence_mandatory", "no_licence_additional", "no_licence_selective", "mees_breach", "room_count_inflation",
)


def licence_counts(building: Any, kind: str) -> bool:
    """Does this building hold a licence that keeps a "no licence" finding from standing
    if the advert is this home? Any council licence does, a selective one included, for
    an HMO finding too. In law a selective (Part 3) licence doesn't cover letting the
    house as an HMO, but a licensed home let to sharers holds the wrong licence rather
    than none, and which licence it needs is for the council (6 Dec 2026: before, a
    street whose only licences were selective counted as having no legal home, and
    adverts there were published as unlicensed; the confirmed-door rule in calibration
    already treated a selective licence this way)."""
    return bool(building.has_any_licence or building.has_effective_hmo_licence or building.has_mandatory
                or building.has_additional or building.has_selective)


def building_clears(building: Any, kind: str, bedrooms: int | None) -> bool:
    """Would the advert being this building make this finding false?

    Missing data counts in the landlord's favour (an unknown band or room count could
    be compliant), and any licence counts whatever its scheme (several registers don't
    say which; see licence_counts), provided the advert fits within it."""
    if kind.startswith("no_licence_"):
        return licence_counts(building, kind) and building.advert_fits_licence(bedrooms) is not False
    if kind == "mees_breach":
        return str(building.current_band or "").upper() not in ("F", "G")
    if kind == "room_count_inflation":
        hr = building.habitable_rooms
        return hr is None or hr >= (bedrooms or 1)
    return True


def street_alternatives(buildings: list[Any], kinds: list[str], bedrooms: int | None) -> tuple[list[Any], list[str]]:
    """The homes that could be the advert, and the doors among them that would clear
    at least one finding (a finding needs only one house to clear it, so each is
    checked on its own). The one definition, used by the published sweep."""
    plaus = [b for b in buildings if b.has_any_licence or plausible(b.habitable_rooms, bedrooms)]
    doors = [b.door_id for b in plaus if any(building_clears(b, k, bedrooms) for k in kinds)]
    return plaus, doors


def street_identity(
    p_street: float,
    n_plausible: int,
    k_compliant: int,
    *,
    r: float | None = None,
    holder_matches: int = 0,
    competing_lets: int = 1,
    legal_places: int | None = None,
    is_provisional: bool = False,
    scope: str = "licence",
) -> tuple[float, str]:
    """p_identity for a street-only advert, and the sweep's verdict
    ("neutral", "stronger_match" or "weaker_match"). See the module docstring.

    n_plausible counts every home that could be the advert, compliant or not;
    k_compliant of them could make it legal, holder_matches of those have a licence
    holder with the advertiser's name. competing_lets is how many separate live lets on
    the street could each be in those compliant homes (this one included), and
    legal_places how many lets those homes can hold between them (one per licence; k
    when not given).

    scope "door" (an EPC finding, e.g. band F/G): a compliant home is one whose record
    clears it, with no reason to think the advert likelier to be one, so r = 1.
    """
    p0 = min(0.99, max(0.02, float(p_street)))
    if n_plausible <= 0:
        return round(p0, 4), "neutral"
    if k_compliant <= 0:
        # No home on the street could make the let legal: the street's own confidence,
        # never raised. A provisional register is priced by staleness in calibration.
        return round(p0, 4), "stronger_match"
    rr = 1.0 if scope == "door" else (fitted_r() if r is None else float(r))
    k = int(k_compliant)
    h = max(0, min(int(holder_matches), k))
    u = max(0, int(n_plausible) - k)
    w_comp = rr * (k - h) + rr * R_HOLDER_MATCH * h
    q_comp = w_comp / (u + w_comp) if (u + w_comp) > 0 else 1.0
    if competing_lets > 1:
        places = k if legal_places is None else max(k, int(legal_places))
        q_comp = min(q_comp, places / float(competing_lets))
    q_unlicensed = 1.0 - q_comp
    if scope != "door":
        # With a home on the street that could make the let legal, the advert is an
        # unlicensed home no more often than licensable HMOs in England are unlicensed:
        # for every licensed HMO there are NATIONAL_UNLICENSED_SHARE / (1 - share) unlicensed
        # ones, not one per other home on the street. r (fitted from a small sample of
        # adverts whose house Street View or a photo found) would put a licensed house's
        # own advert at 0.6 on a long street (run_placebos.py); the population rate
        # favours the landlord, so it caps the mixture.
        q_unlicensed = min(q_unlicensed, NATIONAL_UNLICENSED_SHARE)
    p = p0 * q_unlicensed
    return round(min(0.98, max(0.02, p)), 4), "weaker_match"


# --- Licence holder against advertiser -------------------------------------------------

_TITLES = {"mr", "mrs", "ms", "miss", "dr", "mx", "prof", "sir", "rev"}


def _name_tokens(name: str) -> list[str]:
    toks = re.findall(r"[a-z]+", str(name or "").lower())
    return [t for t in toks if t not in _TITLES]


def holder_matches_advertiser(holder: str | None, advertiser: str | None) -> bool:
    """Whether a licence holder's name is the advertiser's.

    OpenRent shows a landlord as a first name and an initial ("Giovanni P."). A holder
    matches when one of its words is that first name and a later word starts with the
    initial, or when the full names are the same. Companies and agents rarely match,
    which is right: they say nothing either way.
    """
    h, a = _name_tokens(holder or ""), _name_tokens(advertiser or "")
    if not h or not a:
        return False
    if h == a:
        return True
    if len(a) == 2 and len(a[1]) == 1 and len(a[0]) >= 3:
        first, initial = a
        for i, t in enumerate(h):
            if t == first and any(u.startswith(initial) for u in h[i + 1:]):
                return True
    return False


# --- Separate lets on one street (scenario 3) ------------------------------------------

def max_matching(compatible: dict[str, set[str]], capacity: dict[str, int] | None = None) -> int:
    """Largest number of lets that can each sit in a compliant home, no home holding
    more lets than it has licences (capacity, default one each): a bipartite matching
    by augmenting paths, with each licence a separate place."""
    cap = capacity or {}
    places = {let: [(h, i) for h in sorted(homes) for i in range(max(1, int(cap.get(h, 1))))]
              for let, homes in compatible.items()}
    owner: dict[tuple[str, int], str] = {}

    def augment(let: str, seen: set[tuple[str, int]]) -> bool:
        for slot in places.get(let, ()):
            if slot in seen:
                continue
            seen.add(slot)
            if slot not in owner or augment(owner[slot], seen):
                owner[slot] = let
                return True
        return False

    return sum(1 for let in compatible if augment(let, set()))


def windows_overlap(a: tuple[str | None, str | None], b: tuple[str | None, str | None]) -> bool:
    """Whether two adverts were live at the same time (ISO dates; unknown = no)."""
    a0, a1 = a
    b0, b1 = b
    if not (a0 and a1 and b0 and b1):
        return False
    return str(a0)[:10] <= str(b1)[:10] and str(b0)[:10] <= str(a1)[:10]


PHOTO_HASH_MAX_BITS = 6  # 64-bit dHashes this close are the same photo (resized, recompressed)
_TRADE_WORDS = {"lettings", "letting", "lets", "property", "properties", "estates", "estate",
                "homes", "home", "ltd", "limited", "llp", "group", "management", "rentals",
                "residential", "living", "agents", "agency", "the", "and", "co", "uk", "london"}


def _name_core(name: str) -> list[str]:
    return [t for t in _name_tokens(name) if t not in _TRADE_WORDS]


def names_overlap(a: str | None, b: str | None) -> bool:
    """Whether two advertiser names could be the same person or firm: a holder-style
    match either way ("Ann B." and "Ann Bell"), or a shared word of three letters or
    more, other than trade words, whose following initials don't disagree ("Ann B." and
    "Ann T." are two people)."""
    if holder_matches_advertiser(a, b) or holder_matches_advertiser(b, a):
        return True
    ta, tb = _name_core(a or ""), _name_core(b or "")
    for i, t in enumerate(ta):
        if len(t) < 3 or t not in tb:
            continue
        j = tb.index(t)
        ra, rb = ta[i + 1:i + 2], tb[j + 1:j + 2]
        if ra and rb and ra[0][0] != rb[0][0]:
            continue
        return True
    return False


def photos_overlap(a: Any, b: Any, max_bits: int = PHOTO_HASH_MAX_BITS) -> bool:
    """Whether any photo of one advert is (near enough) a photo of the other."""
    return any(bin((int(x) ^ int(y)) & 0xFFFFFFFFFFFFFFFF).count("1") <= max_bits
               for x in a or () for y in b or ())


def possibly_same_home(x: dict[str, Any], y: dict[str, Any]) -> bool:
    """Could two adverts by different names be one home (an agent and the landlord, or a
    landlord with two accounts)? Only if their names or their photos overlap, and their
    sizes don't say otherwise. Without either, different names advertising at the same
    time are taken as different homes. The map pin plays no part (invariant 9)."""
    bx, by = x.get("bedrooms"), y.get("bedrooms")
    if bx is not None and by is not None and bx != by:
        return False
    return (names_overlap(x.get("landlord"), y.get("landlord"))
            or photos_overlap(x.get("photo_hashes"), y.get("photo_hashes"))
            or same_text(x.get("text_hash"), y.get("text_hash")))


def same_text(a: str | None, b: str | None) -> bool:
    """Word-for-word the same advert text (advert_text_hash), a copy like a shared photo."""
    return bool(a) and a == b


def advert_text_hash(text: str | None) -> str | None:
    """Fingerprint of an advert's words (case, spacing and punctuation ignored), or None
    for text too short to say two adverts are copies of each other."""
    words = re.findall(r"[a-z0-9]+", str(text or "").lower())
    if len(" ".join(words)) < 60:
        return None
    import hashlib
    return hashlib.sha1(" ".join(words).encode()).hexdigest()[:16]


def duplicate_homes(props: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Adverts on one street that are one home published more than once: {kept id: [the
    other ids]}. Same home means sizes agree and the photos or words are copies, or (two
    different names) the names overlap. One landlord's adverts need copied photos or words:
    a landlord can let two homes of one size on a street. The map pin plays no part. The
    kept advert is the one with the highest confidence. Each prop: {"id", "street",
    "landlord", "bedrooms", "photo_hashes", "text_hash", "p"}."""
    by_street: dict[Any, list[dict[str, Any]]] = {}
    for x in props:
        if x.get("street"):
            by_street.setdefault(x["street"], []).append(x)
    parent: dict[str, str] = {}

    def find(a: str) -> str:
        while parent.get(a, a) != a:
            a = parent[a]
        return a

    for xs in by_street.values():
        for i, x in enumerate(xs):
            for y in xs[i + 1:]:
                bx, by = x.get("bedrooms"), y.get("bedrooms")
                if bx is not None and by is not None and bx != by:
                    continue
                copied = (photos_overlap(x.get("photo_hashes"), y.get("photo_hashes"))
                          or same_text(x.get("text_hash"), y.get("text_hash")))
                names = (x.get("landlord") != y.get("landlord")
                         and names_overlap(x.get("landlord"), y.get("landlord")))
                if copied or names:
                    parent[find(x["id"])] = find(y["id"])
    groups: dict[str, list[dict[str, Any]]] = {}
    for x in props:
        if x["id"] in parent or any(v == x["id"] for v in parent.values()):
            groups.setdefault(find(x["id"]), []).append(x)
    out: dict[str, list[str]] = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        keep = max(members, key=lambda m: (float(m.get("p") or 0.0), str(m["id"])))
        out[keep["id"]] = sorted(m["id"] for m in members if m is not keep)
    return out


def street_let_groups(lets: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """For lets on one street, each {"id", "landlord", "window": (first, last),
    "compliant": set of homes that could make it legal, "holder_homes": set of
    compliant homes whose holder has this let's landlord's name, and optionally
    "capacity": {home: licences there}, "bedrooms", "photo_hashes"}, return per let id:

        n_lets              separate lets live alongside it (itself included)
        n_legal_places      the most of those that could all be legal at once
        at_least_unlicensed n_lets - n_legal_places: of these lets, if each needs a
                            licence, how many must be without one
        competing           lets that could be in any of this let's compliant homes
        places              licences among this let's compliant homes (one let each)
        compliant           this let's compliant homes, less any taken by another
                            let's landlord holding the licence

    Lets with no landlord name, never live alongside a let by a different landlord, or
    possibly the same home as every such let (names, photos or words overlap:
    possibly_same_home), are left out: there's
    nothing to say they are different homes. A group holds only lets that are pairwise
    separate, so a let that could be another's home is not counted twice.
    """
    named = [x for x in lets if x.get("landlord")]
    out: dict[str, dict[str, Any]] = {}

    def separate(a: dict[str, Any], b: dict[str, Any]) -> bool:
        return (a["landlord"] != b["landlord"] and windows_overlap(a["window"], b["window"])
                and not possibly_same_home(a, b))

    for x in named:
        # Greedily keep lets separate from x and from every let already kept (input order).
        group = [x]
        for y in named:
            if y is not x and all(separate(y, z) for z in group):
                group.append(y)
        if len(group) < 2:
            continue
        # A compliant home held by another let's landlord is that let's home.
        claimed = {h: y["id"] for y in group for h in y.get("holder_homes") or ()}
        comp = {y["id"]: {h for h in y["compliant"] if claimed.get(h, y["id"]) == y["id"]} for y in group}
        cap: dict[str, int] = {}
        for y in group:
            for h, c in (y.get("capacity") or {}).items():
                cap[h] = max(cap.get(h, 1), int(c or 1))
        n = len(group)
        legal = min(n, max_matching(comp, cap))
        mine = comp[x["id"]]
        competing = sum(1 for y in group if mine and mine <= comp[y["id"]])
        out[x["id"]] = {"n_lets": n, "n_legal_places": legal, "at_least_unlicensed": n - legal,
                        "competing": max(1, competing), "places": sum(cap.get(h, 1) for h in mine),
                        "compliant": sorted(mine)}
    return out
