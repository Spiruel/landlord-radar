"""The houses an advert photo could show when Street View confirms one of them.

An advert's exterior photo often takes in next-door houses too: a pair of terraced
front doors, or a semi and its twin. Street View can match the photo to one house
while the let is actually its neighbour in the same frame. So a confirmed match puts
the let among a small *view set*: the matched door and the next door on each side, on
the same side of the street, that stands within NEIGHBOUR_MAX_M of it.

`view_set` gathers those houses from the store with what each finding needs to know
about them: whether the door holds a council licence, and its EPC band.
calibration.view_set_identity turns them into the finding's identity probability.

Which side counts as "next door" follows the same rule as the Street View sweep
(streetview.seeded_candidate_houses): if door +-1 stands nearer the matched house
than door +-2, the street is numbered consecutively; otherwise odd and even doors face
each other and the neighbours are +-2.
"""

from __future__ import annotations

import json
import math
from typing import Any

import duckdb

# Next-door UPRN points are ~5-6 m apart on terraces and ~10-15 m on semis; past
# 20 m a house is unlikely to share the frame with the matched one.
NEIGHBOUR_MAX_M = 20.0


def _haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _street_doors(conn: duckdb.DuckDBPyConnection, street_key: str, outward: str) -> list[dict[str, Any]]:
    """Plain-numbered located houses on the street, one per door, with the latest EPC band."""
    df = conn.execute(
        """
        SELECT e.primary_number AS door, any_value(e.uprn) AS uprn,
               max_by(e.address_raw, coalesce(e.lodgement_date, DATE '1970-01-01')) AS address,
               max_by(e.current_band, coalesce(e.lodgement_date, DATE '1970-01-01')) AS band,
               any_value(u.lat) AS lat, any_value(u.lng) AS lng
        FROM epc_records e JOIN uprn_points u USING (uprn)
        WHERE e.street_key = ? AND e.postcode_outward = ? AND e.primary_number IS NOT NULL
          AND coalesce(e.number_suffix, '') = ''
        GROUP BY e.primary_number
        """,
        [street_key, outward],
    ).fetchdf()
    out = []
    for r in df.to_dict("records"):
        band = r["band"]
        out.append({"door": int(r["door"]), "uprn": str(r["uprn"]), "address": r["address"],
                    "epc_band": str(band).upper() if isinstance(band, str) and band else None,
                    "lat": float(r["lat"]), "lng": float(r["lng"])})
    return out


def _licensed_doors(conn: duckdb.DuckDBPyConnection, street_key: str, outward: str) -> set[int]:
    df = conn.execute(
        "SELECT DISTINCT primary_number FROM licences WHERE street_key = ? AND postcode_outward = ? "
        "AND primary_number IS NOT NULL",
        [street_key, outward],
    ).fetchdf()
    return {int(d) for d in df["primary_number"].tolist()}


def _vision_shares(sv: dict[str, Any], street_key: str) -> dict[int, float]:
    """The sweep's photo-match probability per door on this street, where it was viewed."""
    raw = sv.get("candidate_cluster")
    if not raw:
        return {}
    try:
        info = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except (TypeError, ValueError):
        return {}
    return {int(c["door"]): float(c["posterior"]) for c in info.get("candidates") or []
            if c.get("door") is not None and c.get("posterior") is not None and c.get("street_key") == street_key}


def view_set(conn: duckdb.DuckDBPyConnection, sv: dict[str, Any], street_key: str | None,
             outward: str | None) -> dict[str, Any] | None:
    """The matched house and its next-door neighbours in the photo's frame, or None.

    Returns {"step", "houses": [{"door", "role" ("match" | "lower" | "higher"),
    "address", "uprn", "licensed", "epc_band", "vision_share" (None if not viewed),
    "dist_m"}]}. Only for confirmed matches whose door is found on the street.
    """
    door = sv.get("inferred_door_number")
    if sv.get("status") != "confirmed_match" or door is None or not outward:
        return None
    door = int(door)
    # The matched address names the street more reliably than the advert's own text
    # (which can give only a locality).
    from landlord_radar.normalise import normalise_address

    matched = normalise_address(str(sv.get("sv_reverse_address") or ""))
    if matched.street_key and matched.primary_number == door:
        street_key = matched.street_key
    if not street_key:
        return None
    houses = _street_doors(conn, street_key, outward)
    match = next((h for h in houses if h["door"] == door), None)
    if match is None:
        return None

    def dist(h: dict[str, Any]) -> float:
        return _haversine_m(match["lat"], match["lng"], h["lat"], h["lng"])

    def nearest(gap: int) -> float | None:
        ds = [dist(h) for h in houses if abs(h["door"] - door) == gap]
        return min(ds) if ds else None

    d1, d2 = nearest(1), nearest(2)
    step = 1 if d1 is not None and (d2 is None or d1 < d2) else 2
    same_side = [h for h in houses if h["door"] != door and (step == 1 or (h["door"] - door) % 2 == 0)]
    lower = max((h for h in same_side if h["door"] < door), key=lambda h: h["door"], default=None)
    higher = min((h for h in same_side if h["door"] > door), key=lambda h: h["door"], default=None)
    licensed = _licensed_doors(conn, street_key, outward)
    shares = _vision_shares(sv, street_key)
    out = []
    for role, h in (("lower", lower), ("match", match), ("higher", higher)):
        if h is None:
            continue
        d = dist(h)
        if role != "match" and d > NEIGHBOUR_MAX_M:
            continue
        out.append({"door": h["door"], "role": role, "address": h["address"], "street_key": street_key, "uprn": h["uprn"],
                    "licensed": h["door"] in licensed, "epc_band": h["epc_band"],
                    "vision_share": shares.get(h["door"]), "dist_m": round(d, 1)})
    return {"step": step, "houses": out}
