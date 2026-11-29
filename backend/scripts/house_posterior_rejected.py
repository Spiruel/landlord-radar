"""REJECTED (29 Nov 2026), kept as the record of a negative result: not used in scoring.

On the test bench (scripts/house_posterior_eval.py -> data/audits/house_posterior_eval.json)
it flagged 70% of adverts that really were the licensed house on a mixed street, against
74% of adverts for unlicensed houses, and its scores carried no calibration (every band
47-53% truly unlicensed). A licensed HMO looks like the unlicensed large rentals around
it, so size and tenure describe the street, not the advert. Size and tenure may still
order a Street View search (look at large private rentals first), never decide.

Which house on the street is the advert? A probability for every home, from its records.

A street-only advert ("Brookfield Avenue, BS7") could be any home on the street. Rather
than all-or-nothing ("a licensed building exists here, so cut confidence hard"), each
home gets a probability of being the advertised one, and a finding counts the
probability on homes it holds for (no licence; or an EPC of band F or G):

    weight(home) = size likelihood x tenure likelihood
    q = sum of weights on homes the finding holds for / sum of all weights

Both likelihoods are fitted from data, not set by hand:

* Size. In licensed HMOs that record their room count (17,650 linked to an EPC), the
  EPC's habitable rooms minus the licensed rooms is distributed as SIZE_DIFF below:
  mostly the same or one more. Divided by how common each habitable-room count is
  among all homes in the same districts (ALL_ROOMS), this says how much more likely a
  home of that size is to be a let of the advertised number of bedrooms.
* Tenure. Share of each latest-EPC tenure among licensed HMOs over its share among all
  homes in the same districts (TENURE_LR): "rented (private)" 3.3x, social 0.2x.

The map pin is not used: it isn't necessarily where the home is, so it only directs the
search. Homes with no EPC size or tenure get a likelihood of 1 (no evidence either way).
Licences on the street that can't be placed on a particular home (filed under another
name, or found only by postcode) are added as licensed homes of typical weight, so they
always count for the landlord. A single-house Street View match outranks this, and on
its own it can't make a finding Likely Illegal.
"""

from __future__ import annotations

from typing import Any

# EPC habitable rooms minus licensed rooms, licensed HMOs (counts; -3 / +3 are "or more").
SIZE_DIFF = {-3: 396, -2: 742, -1: 2707, 0: 4282, 1: 6492, 2: 2438, 3: 593}
# Habitable rooms, all homes in districts with a loaded register (12 = 12 or more).
ALL_ROOMS = {1: 28433, 2: 172093, 3: 232628, 4: 180299, 5: 162076, 6: 56006, 7: 27457, 8: 12185,
             9: 4795, 10: 2068, 11: 840, 12: 929}
# Latest EPC tenure: share among licensed HMOs / share among all homes (same districts).
TENURE_LR = {"private": 3.26, "owner": 1.12, "social": 0.23, "unknown": 0.51}

P_MAX = 0.90  # short of a single-house match, as for Street View runs


def size_lr(habitable_rooms: int | None, bedrooms: int | None) -> float:
    if habitable_rooms is None or bedrooms is None:
        return 1.0
    pos = SIZE_DIFF[max(-3, min(3, habitable_rooms - bedrooms))] / sum(SIZE_DIFF.values())
    base = ALL_ROOMS[max(1, min(12, habitable_rooms))] / sum(ALL_ROOMS.values())
    return pos / base


def tenure_lr(tenure: str | None) -> float:
    t = (tenure or "").lower()
    key = ("private" if "rent" in t and "priv" in t else "social" if "rent" in t and "soc" in t
           else "owner" if "owner" in t else "unknown")
    return TENURE_LR[key]


def posterior(houses: list[dict[str, Any]], *, bedrooms: int | None,
              n_unplaced_licences: int = 0) -> dict[str, Any] | None:
    """Probability over `houses` (dicts with door, habitable_rooms, tenure, licensed, band).

    Returns {"q_unlicensed", "q_below_e", "n_houses", "n_licensed", "top": [...]} or None
    when there are no houses.
    """
    if not houses:
        return None
    w = [size_lr(h.get("habitable_rooms"), bedrooms) * tenure_lr(h.get("tenure")) for h in houses]
    # Licences we can't place on a home count as licensed homes of typical weight.
    typical = sorted(w)[len(w) // 2]
    z = sum(w) + n_unplaced_licences * typical
    if z <= 0:
        return None
    q = sum(x for x, h in zip(w, houses) if h.get("licensed") is False) / z
    q_fg = sum(x for x, h in zip(w, houses) if str(h.get("band") or "").upper() in ("F", "G")) / sum(w)
    ranked = sorted(zip(w, houses), key=lambda t: -t[0])[:5]
    return {
        "q_unlicensed": round(q, 4),
        "q_below_e": round(q_fg, 4),
        "n_houses": len(houses),
        "n_licensed": sum(1 for h in houses if h.get("licensed")) + n_unplaced_licences,
        "top": [{"door": h.get("door"), "p": round(x / z, 4), "licensed": bool(h.get("licensed")),
                 "habitable_rooms": h.get("habitable_rooms")} for x, h in ranked],
    }


def street_houses(conn, street_key: str, outward: str) -> tuple[list[dict[str, Any]], int]:
    """Homes on the street (one per door, with EPC size, tenure, point and licence status)
    and the number of licences on the street that can't be placed on one of them."""
    rows = conn.execute("""
        SELECT e.primary_number AS door, any_value(e.uprn) AS uprn,
               max_by(e.habitable_rooms, e.lodgement_date) AS hr, max_by(e.tenure, e.lodgement_date) AS tenure,
               max_by(e.current_band, e.lodgement_date) AS band, list(DISTINCT e.uprn) AS uprns
        FROM epc_records e
        WHERE e.street_key = ? AND e.postcode_outward = ? AND e.primary_number IS NOT NULL
        GROUP BY e.primary_number""", [street_key, outward]).fetchall()
    lic = conn.execute("""
        SELECT licence_id, primary_number, uprn, street_key FROM licences
        WHERE postcode_outward = ? AND (street_key = ? OR starts_with(street_key, ? || ' ')
                                        OR ends_with(street_key, ' ' || ?)
                                        OR postcode_inward IN (SELECT DISTINCT postcode_inward FROM epc_records
                                                               WHERE street_key = ? AND postcode_outward = ?))""",
                       [outward, street_key, street_key, street_key, street_key, outward]).fetchall()
    houses, placed = [], set()
    by_door = {int(r[0]): r for r in rows}
    lic_doors = {int(d) for _, d, _, sk in lic if d is not None and sk == street_key}
    lic_uprns = {str(u) for _, _, u, _ in lic if u}
    for door, uprn, hr, tenure, band, uprns in rows:
        licensed = int(door) in lic_doors or bool({str(u) for u in (uprns or []) if u} & lic_uprns)
        houses.append({"door": int(door), "habitable_rooms": int(hr) if hr is not None else None, "tenure": tenure,
                       "band": band, "licensed": licensed})
    for lid, d, u, sk in lic:
        if (d is not None and sk == street_key and int(d) in by_door) or (u and any(
                str(u) in {str(x) for x in (r[5] or [])} for r in rows)):
            placed.add(lid)
    unplaced = len({l[0] for l in lic} - placed)
    return houses, unplaced
