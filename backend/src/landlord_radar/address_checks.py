"""Double-checks on an advert's street, using its map pin.

OpenRent adverts give a street name and a postcode district, plus a map pin. The street
name is parsed text and can be wrong (a misspelling, a district or building name, a
same-named street elsewhere); the pin is independent evidence of where the home is.
Real pins sit close to the street they name: median 3 m, 90% within 19 m, 99% within
150 m (measured on 10,867 adverts whose street is in the EPC register).

Two checks survived testing (scripts/address_checks_eval.py, data/audits/
address_checks_eval.json), against licensed houses and houses on unlicensed streets
with simulated pins:

* Pin-street agreement. The advert's street must pass within PIN_STREET_MAX_M of the pin
  before anything is claimed about "this street". When the advert named the wrong
  street, the street-wide check called a licensed house unlicensed 55% of the time;
  with this check, 1%. Detection on genuinely unlicensed streets fell 0.7 points.
* Misspelling repair near the pin. An advert street that isn't a street in its district
  is replaced by the most similar street name (rapidfuzz ratio >= REPAIR_MIN_RATIO)
  among streets within REPAIR_RADIUS_M of the pin. Misspelt adverts on unlicensed
  streets went from 4% checkable to 78%; licensed misspelt ones were wrongly called
  unlicensed 0.17% of the time.

Torn down after the same test: district agreement (no gain beyond the pin check), a
parse-error lint (lost a quarter of detection), a fuzzy pass over licence street names
(no measurable gain), counting licences within 50 m of the pin (worse than the pin
check), a nearest-street vote (lost 18 points of detection) and re-keying register
streets from their postcode (no gain beyond postcode matching in the licence lookup).
"""

from __future__ import annotations

import dataclasses
import math
from collections import defaultdict
from typing import Any

PIN_STREET_MAX_M = 150.0
REPAIR_RADIUS_M = 200.0
REPAIR_MIN_RATIO = 85
_M_LAT = 110574.0


def _dist(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    return math.hypot((lat2 - lat1) * _M_LAT, (lng2 - lng1) * 111320.0 * math.cos(math.radians(lat1)))


class StreetGeo:
    """EPC homes with OS UPRN points, by street and on a ~100 m grid, for some districts."""

    def __init__(self, conn, districts: set[str]):
        self.street_pts: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
        self.grid: dict[tuple[float, float], list[tuple[str, str, float, float]]] = defaultdict(list)
        districts = {d for d in districts if d}
        if not districts:
            return
        q = ",".join("?" * len(districts))
        rows = conn.execute(f"""
            SELECT DISTINCT e.street_key, e.postcode_outward, u.lat, u.lng
            FROM epc_records e JOIN uprn_points u USING (uprn)
            WHERE e.postcode_outward IN ({q}) AND e.street_key IS NOT NULL""", sorted(districts)).fetchall()
        for sk, ow, la, ln in rows:
            self.street_pts[(sk, ow)].append((la, ln))
            self.grid[(round(la, 3), round(ln, 3))].append((sk, ow, la, ln))

    def knows(self, street_key: str | None, outward: str | None) -> bool:
        return (street_key, outward) in self.street_pts

    def street_distance(self, street_key: str, outward: str, lat: float, lng: float) -> float | None:
        pts = self.street_pts.get((street_key, outward))
        if not pts:
            return None
        return min(_dist(lat, lng, a, b) for a, b in pts)

    def streets_near(self, lat: float, lng: float, radius: float, outward: str) -> set[str]:
        k = math.ceil(radius / 100) + 1
        out = set()
        for i in range(-k, k + 1):
            for j in range(-k, k + 1):
                for sk, ow, la, ln in self.grid.get((round(lat + i * 0.001, 3), round(lng + j * 0.001, 3)), ()):
                    if ow == outward and _dist(lat, lng, la, ln) <= radius:
                        out.add(sk)
        return out


def check_listings(conn, listings: list) -> tuple[list, dict[str, Any]]:
    """Repair misspelt advert streets near the pin and record how far the pin is from
    the named street. Returns new Listing objects (street_key replaced where repaired,
    street_repaired_from and street_pin_m set) and counts for the run log."""
    from rapidfuzz import fuzz, process

    geo = StreetGeo(conn, {l.address.postcode_outward for l in listings if l.lat is not None})
    out, n_rep, n_far, n_checked = [], 0, 0, 0
    for l in listings:
        a = l.address
        if l.lat is None or l.lng is None or not a.street_key or not a.postcode_outward or not geo.street_pts:
            out.append(l)
            continue
        update: dict[str, Any] = {}
        key = a.street_key
        if not geo.knows(key, a.postcode_outward) and a.primary_number is None:
            near = geo.streets_near(l.lat, l.lng, REPAIR_RADIUS_M, a.postcode_outward)
            best = process.extractOne(key, near, scorer=fuzz.ratio) if near else None
            if best and best[1] >= REPAIR_MIN_RATIO:
                update["address"] = dataclasses.replace(a, street_key=best[0])
                update["street_repaired_from"] = key
                key = best[0]
                n_rep += 1
        d = geo.street_distance(key, a.postcode_outward, l.lat, l.lng)
        if d is not None:
            n_checked += 1
            update["street_pin_m"] = round(d, 1)
            n_far += d > PIN_STREET_MAX_M
        out.append(l.model_copy(update=update) if update else l)
    return out, {"checked": n_checked, "repaired": n_rep, "pin_far_from_street": n_far}


def pin_agrees(street_pin_m: float | None) -> bool | None:
    """Whether the pin supports the advert's street (None when it can't be told)."""
    if street_pin_m is None:
        return None
    return street_pin_m <= PIN_STREET_MAX_M
