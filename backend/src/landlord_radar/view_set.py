"""The houses an advert photo could show when Street View confirms one of them.

An advert's exterior photo often takes in next-door houses too: a pair of terraced
front doors, or a semi and its twin. Street View can match the photo to one house
while the let is actually its neighbour in the same frame. So a confirmed match puts
the let among a small *view set*: the matched house and the next house on each side,
on the same side of the street, within NEIGHBOUR_MAX_M of it.

The houses are found on the map, from OS Open UPRN points (every addressable
building, with or without an EPC), not just from EPC certificates, so a house with no
certificate is still placed:

* the street's direction comes from the line of its EPC-addressed houses nearby (both
  sides run parallel); with too few of them, from the camera, which faces the house;
* points within FRONTAGE_TOL_M of the line through the matched house, along the
  street, are on its frontage (houses across the road or behind are further off);
* points within CLUSTER_M of each other are one building (flats share a point);
* a building whose only addresses are on another street can't be the let and is
  skipped; one with no address on record is kept, since the photo could show it.

A building's door number and EPC band come from its EPC records. One with no record
is named only when the numbering leaves no doubt: if the gap to the next numbered
house on that side holds exactly as many unnumbered buildings as missing numbers
(67 and 71 with one building between: it is 69). Otherwise it stays unnamed.

Whether a house holds a council licence is checked by its UPRN (most registers carry
one) and, where its number is known, by address. An unnamed house with no UPRN match
can't be checked: `licensed` is None, and calibration doesn't count it for the
finding.

Lower/higher sides follow the numbered houses on the frontage. The street counts as
numbered consecutively if a door of the other parity stands on the frontage;
otherwise odd and even doors face each other.
"""

from __future__ import annotations

import json
import math
from typing import Any

import duckdb

# Next-door UPRN points are ~5-6 m apart on terraces and ~10-15 m on semis; past
# 20 m a house is unlikely to share the frame with the matched one.
NEIGHBOUR_MAX_M = 20.0
FRONTAGE_TOL_M = 4.0    # off the frontage line by more than this: across the road or behind
CLUSTER_M = 1.5         # points this close are one building
SEARCH_M = 45.0         # how far along the frontage to look for numbered houses
STREET_FIT_M = 40.0     # EPC houses within this distance fix the street's direction (streets curve)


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


def _licensed(
    conn: duckdb.DuckDBPyConnection,
    street_key: str,
    outward: str,
    *,
    include_selective: bool = False,
) -> tuple[set[int], set[str]]:
    """Licensed doors on the street, and licensed UPRNs (from registers that carry them)."""
    sql = "SELECT primary_number, uprn FROM licences WHERE street_key = ? AND postcode_outward = ?"
    if not include_selective:
        sql += " AND lower(coalesce(scheme, '')) != 'selective'"
    rows = conn.execute(sql, [street_key, outward]).fetchall()
    return {int(d) for d, _ in rows if d is not None}, {str(u) for _, u in rows if u}


def _licensed_uprns(
    conn: duckdb.DuckDBPyConnection,
    uprns: list[str],
    outward: str | None = None,
    *,
    include_selective: bool = False,
) -> set[str]:
    """Licensed UPRNs among these. A licence's UPRN counts only inside the licence's own
    postcode district (a wrong cross-city link would otherwise lend its licence here)."""
    if not uprns:
        return set()
    q = ",".join("?" * len(uprns))
    sql = f"SELECT DISTINCT uprn FROM licences WHERE uprn IN ({q})"
    params = list(uprns)
    if outward:
        sql += " AND postcode_outward = ?"
        params.append(outward)
    if not include_selective:
        sql += " AND lower(coalesce(scheme, '')) != 'selective'"
    return {str(u) for (u,) in conn.execute(sql, params).fetchall()}


def _vision_shares(sv: dict[str, Any], street_key: str) -> tuple[dict[int, float], dict[str, float]]:
    """The sweep's photo-match probability per door (and per UPRN) on this street, where viewed."""
    raw = sv.get("candidate_cluster")
    if not raw:
        return {}, {}
    try:
        info = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except (TypeError, ValueError):
        return {}, {}
    by_door, by_uprn = {}, {}
    for c in info.get("candidates") or []:
        if c.get("posterior") is None or c.get("street_key") != street_key:
            continue
        if c.get("door") is not None:
            by_door[int(c["door"])] = float(c["posterior"])
        if c.get("uprn"):
            by_uprn[str(c["uprn"])] = float(c["posterior"])
    return by_door, by_uprn


def _points_near(conn: duckdb.DuckDBPyConnection, lat: float, lng: float, radius_m: float) -> list[dict[str, Any]]:
    """UPRN points within radius_m, each with its EPC addresses (street, door, band)."""
    dlat = radius_m / 110574.0
    dlng = radius_m / (111320.0 * math.cos(math.radians(lat)))
    df = conn.execute(
        """
        SELECT u.uprn, u.lat, u.lng, e.street_key, e.primary_number, e.number_suffix, e.address_raw,
               e.current_band, e.lodgement_date
        FROM uprn_points u LEFT JOIN epc_records e ON e.uprn = u.uprn
        WHERE u.lat BETWEEN ? AND ? AND u.lng BETWEEN ? AND ?
        """,
        [lat - dlat, lat + dlat, lng - dlng, lng + dlng],
    ).fetchdf()
    pts: dict[str, dict[str, Any]] = {}
    for r in df.to_dict("records"):
        p = pts.setdefault(str(r["uprn"]), {"uprn": str(r["uprn"]), "lat": float(r["lat"]), "lng": float(r["lng"]), "epc": []})
        if isinstance(r["street_key"], str):
            p["epc"].append(r)
    return list(pts.values())


class _Plane:
    """Local metres east/north of an origin."""

    def __init__(self, lat: float, lng: float):
        self.lat, self.lng = lat, lng
        self.kx = 111320.0 * math.cos(math.radians(lat))

    def xy(self, lat: float, lng: float) -> tuple[float, float]:
        return (lng - self.lng) * self.kx, (lat - self.lat) * 110574.0


def _street_axis(xy: list[tuple[float, float]]) -> tuple[float, float] | None:
    """Unit direction of the main axis of a set of points (None if too few or no clear line)."""
    if len(xy) < 3:
        return None
    mx = sum(x for x, _ in xy) / len(xy)
    my = sum(y for _, y in xy) / len(xy)
    sxx = sum((x - mx) ** 2 for x, _ in xy)
    syy = sum((y - my) ** 2 for _, y in xy)
    sxy = sum((x - mx) * (y - my) for x, y in xy)
    tr, det = sxx + syy, sxx * syy - sxy * sxy
    l1 = tr / 2 + math.sqrt(max(tr * tr / 4 - det, 0.0))
    l2 = tr - l1
    if l1 <= 0 or l2 / l1 > 0.25:  # not elongated: no clear street line
        return None
    if abs(sxy) > 1e-9:
        vx, vy = l1 - syy, sxy
    else:
        vx, vy = (1.0, 0.0) if sxx >= syy else (0.0, 1.0)
    n = math.hypot(vx, vy)
    return vx / n, vy / n


def view_set(
    conn: duckdb.DuckDBPyConnection,
    sv: dict[str, Any],
    street_key: str | None,
    outward: str | None,
    *,
    include_selective: bool = False,
) -> dict[str, Any] | None:
    """The matched house and its next-door neighbours in the photo's frame, or None.

    Returns {"step", "houses": [{"door" (None if unnamed), "role" ("match" | "lower" |
    "higher" | "next"), "address", "street_key", "uprn", "licensed" (True/False/None),
    "epc_band", "vision_share" (None if not viewed), "dist_m", "door_inferred",
    "on_record" (has an EPC record)}]}. Only for confirmed matches that can be placed.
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
    by_door = {h["door"]: h for h in houses}
    match = by_door.get(door)
    m_uprn = match["uprn"] if match else (str(sv["ray_confirmed_uprn"]) if sv.get("ray_confirmed_uprn") else None)
    if match is not None:
        m_lat, m_lng = match["lat"], match["lng"]
    elif m_uprn:
        row = conn.execute("SELECT lat, lng FROM uprn_points WHERE uprn = ?", [m_uprn]).fetchone()
        if row is None:
            return None
        m_lat, m_lng = float(row[0]), float(row[1])
    else:
        return None
    plane = _Plane(m_lat, m_lng)

    # Street direction: the line of this street's EPC houses nearby; else across the camera ray.
    # Same-parity doors first: they stand on one side of the road whichever way the street is
    # numbered, so a wide road between the two sides doesn't blur the line.
    near = [h for h in houses if _haversine_m(m_lat, m_lng, h["lat"], h["lng"]) <= STREET_FIT_M]
    axis = (_street_axis([plane.xy(h["lat"], h["lng"]) for h in near if (h["door"] - door) % 2 == 0] + [(0.0, 0.0)])
            or _street_axis([plane.xy(h["lat"], h["lng"]) for h in near] + [(0.0, 0.0)]))
    if axis is None and sv.get("openrent_sv_lat") is not None and sv.get("openrent_sv_lng") is not None:
        cx, cy = plane.xy(float(sv["openrent_sv_lat"]), float(sv["openrent_sv_lng"]))
        d = math.hypot(cx, cy)
        if d > 1.0:
            axis = (cy / d, -cx / d)
    if axis is None:
        return None
    ax, ay = axis

    # Buildings on the matched house's frontage.
    pts = _points_near(conn, m_lat, m_lng, SEARCH_M)
    for p in pts:
        x, y = plane.xy(p["lat"], p["lng"])
        p["s"], p["t"] = x * ax + y * ay, -x * ay + y * ax
    front = [p for p in pts if abs(p["t"]) <= FRONTAGE_TOL_M and abs(p["s"]) <= SEARCH_M]
    front.sort(key=lambda p: p["s"])
    clusters: list[list[dict[str, Any]]] = []
    for p in front:
        if clusters and any(math.hypot(p["s"] - q["s"], p["t"] - q["t"]) <= CLUSTER_M for q in clusters[-1]):
            clusters[-1].append(p)
        else:
            clusters.append([p])

    # Consecutive numbering if a door of the other parity stands on this frontage; otherwise
    # odd and even doors face each other (the usual UK layout, and the safe reading when the
    # doors on this side have no EPC records to tell).
    def on_front(h: dict[str, Any]) -> bool:
        x, y = plane.xy(h["lat"], h["lng"])
        return abs(-x * ay + y * ax) <= FRONTAGE_TOL_M and abs(x * ax + y * ay) <= SEARCH_M
    step = 1 if any((h["door"] - door) % 2 and on_front(h) for h in houses) else 2

    bldgs = []
    for c in clusters:
        uprns = [p["uprn"] for p in c]
        if m_uprn in uprns:
            continue
        recs = [r for p in c for r in p["epc"]]
        on_street = [r for r in recs if r["street_key"] == street_key and r["primary_number"] is not None]
        if recs and not on_street:
            continue  # addressed on another street: not the let
        doors = {int(r["primary_number"]) for r in on_street}
        if len(doors) > 1:
            continue  # several numbers at one point (a block): not a house next door
        bdoor = next(iter(doors), None)
        if bdoor == door or (bdoor is not None and step == 2 and (bdoor - door) % 2):
            continue
        plain = [r for r in on_street if not r["number_suffix"]] or on_street  # "10" over "10a"
        latest = max(plain, key=lambda r: str(r["lodgement_date"] or ""), default=None)
        band = latest["current_band"] if latest is not None else None
        s = sum(p["s"] for p in c) / len(c)
        bldgs.append({"s": s, "uprns": uprns, "door": bdoor, "door_inferred": False,
                      "address": latest["address_raw"] if latest is not None else None,
                      "epc_band": str(band).upper() if isinstance(band, str) and band else None,
                      "on_record": bool(on_street)})

    # Which side is lower-numbered, from the numbered buildings on the frontage.
    votes = sum((1 if (b["door"] < door) == (b["s"] < 0) else -1) for b in bldgs if b["door"] is not None)
    lower_sign = -1 if votes > 0 else 1 if votes < 0 else 0

    def side(sign: int) -> list[dict[str, Any]]:
        return sorted((b for b in bldgs if (b["s"] < 0) == (sign < 0)), key=lambda b: abs(b["s"]))

    out_bldgs: list[tuple[str, dict[str, Any]]] = []
    for sign in (-1, 1):
        run = side(sign)
        if not run:
            continue
        nb = run[0]
        role = "next" if lower_sign == 0 else ("lower" if sign == lower_sign else "higher")
        if nb["door"] is None and role != "next":
            # Name an unnumbered building only when the gap to the next numbered one leaves no doubt.
            k = next((i for i, b in enumerate(run) if b["door"] is not None), None)
            if k is not None and ((role == "lower" and run[k]["door"] < door) or (role == "higher" and run[k]["door"] > door)):
                gap = abs(run[k]["door"] - door) // step - 1
                if gap == k and all(b["door"] is None for b in run[:k]):
                    nb["door"] = door - step if role == "lower" else door + step
                    nb["door_inferred"] = True
        if abs(nb["s"]) <= NEIGHBOUR_MAX_M:
            out_bldgs.append((role, nb))

    doors_lic, uprns_lic = _licensed(conn, street_key, outward, include_selective=include_selective)
    uprns_lic |= _licensed_uprns(
        conn, [u for _, b in out_bldgs for u in b["uprns"]] + ([m_uprn] if m_uprn else []),
        outward, include_selective=include_selective,
    )
    share_door, share_uprn = _vision_shares(sv, street_key)

    def share(d: int | None, uprns: list[str]) -> float | None:
        for u in uprns:
            if u in share_uprn:
                return share_uprn[u]
        return share_door.get(d) if d is not None else None

    m_uprns = [m_uprn] if m_uprn else []
    out = [{"door": door, "role": "match", "address": match["address"] if match else sv.get("sv_reverse_address"),
            "street_key": street_key, "uprn": m_uprn,
            "licensed": door in doors_lic or bool(set(m_uprns) & uprns_lic),
            "epc_band": match["epc_band"] if match else None, "vision_share": share(door, m_uprns),
            "dist_m": 0.0, "door_inferred": False, "on_record": match is not None, "_s": 0.0}]
    for role, b in out_bldgs:
        by_uprn = bool(set(b["uprns"]) & uprns_lic)
        lic = True if by_uprn or (b["door"] is not None and b["door"] in doors_lic) else (False if b["door"] is not None else None)
        out.append({"door": b["door"], "role": role, "address": b["address"], "street_key": street_key,
                    "uprn": b["uprns"][0], "licensed": lic, "epc_band": b["epc_band"],
                    "vision_share": share(b["door"], b["uprns"]), "dist_m": round(abs(b["s"]), 1),
                    "door_inferred": b["door_inferred"], "on_record": b["on_record"], "_s": b["s"]})
    # Along the street, lower-numbered side first.
    out.sort(key=lambda h: -h["_s"] * lower_sign if lower_sign else h["_s"])
    for h in out:
        h.pop("_s")
    return {"step": step, "houses": out}


def _door_target(sv: dict[str, Any], street_key: str | None) -> tuple[str | None, int | None]:
    """The street and door number Street View points at."""
    from landlord_radar.normalise import normalise_address

    door = sv.get("inferred_door_number")
    if door is None:
        return None, None
    door = int(door)
    matched = normalise_address(str(sv.get("sv_reverse_address") or ""))
    if matched.street_key and matched.primary_number == door:
        street_key = matched.street_key
    return street_key, door


def door_licence_status(
    conn: duckdb.DuckDBPyConnection,
    sv: dict[str, Any],
    street_key: str | None,
    outward: str | None,
    *,
    include_selective: bool = False,
) -> bool | None:
    """Whether the door Street View points at holds a council licence (None if it can't be checked)."""
    street_key, door = _door_target(sv, street_key)
    if door is None or not outward or not street_key:
        return None
    doors, uprns = _licensed(conn, street_key, outward, include_selective=include_selective)
    if door in doors:
        return True
    u = sv.get("ray_confirmed_uprn")
    if u and _licensed_uprns(conn, [str(u)], outward, include_selective=include_selective):
        return True
    return False


def door_licence_size(
    conn: duckdb.DuckDBPyConnection,
    sv: dict[str, Any],
    street_key: str | None,
    outward: str | None,
    *,
    include_selective: bool = False,
) -> dict[str, Any] | None:
    """The size of the licence held at the door Street View points at, for checking the advert against.

    {"units", "max_persons", "licensed_rooms"}: units counts separately licensed flats
    (a renewal of the same house is one unit); the sizes are the largest recorded, so a
    renewal never makes the house look smaller than it is licensed for. None when the
    door holds no licence.
    """
    street_key, door = _door_target(sv, street_key)
    if door is None or not outward or not street_key:
        return None
    u = str(sv.get("ray_confirmed_uprn") or "")
    sql = """
        SELECT count(*), count(DISTINCT coalesce(sub_building, '')), max(max_persons), max(licensed_rooms)
        FROM licences
        WHERE postcode_outward = ? AND ((street_key = ? AND primary_number = ?) OR (uprn IS NOT NULL AND uprn = ?))
    """
    if not include_selective:
        sql += " AND lower(coalesce(scheme, '')) != 'selective'"
    row = conn.execute(sql, [outward, street_key, door, u or "-"]).fetchone()
    if not row or not row[0]:
        return None
    return {"units": int(row[1]),
            "max_persons": int(row[2]) if row[2] is not None else None,
            "licensed_rooms": int(row[3]) if row[3] is not None else None}


def refresh_candidate_licences(
    conn: duckdb.DuckDBPyConnection,
    sv: dict[str, Any],
    outward: str | None,
    *,
    include_selective: bool = False,
) -> None:
    """Re-check every house Street View viewed against the current register, in place.

    The licence flags in candidate_cluster were written when Street View ran, by street
    and door number only. A licence filed under another name ("The Brandon Trust, 8 All
    Hallows Road") or found by its UPRN would be missed, and a missed licence would count
    against the landlord in calibration.vision_posterior_identity. Looked up now by door
    number and by UPRN (within the district).
    """
    raw = sv.get("candidate_cluster")
    if not raw or not outward:
        return
    try:
        info = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except (TypeError, ValueError):
        return
    cands = info.get("candidates") or []
    by_street: dict[str, set[int]] = {}
    uprns = _licensed_uprns(
        conn, [str(c["uprn"]) for c in cands if c.get("uprn")], outward, include_selective=include_selective,
    )
    for c in cands:
        sk = c.get("street_key")
        if sk and sk not in by_street:
            by_street[sk] = _licensed(conn, sk, outward, include_selective=include_selective)[0]
        door = c.get("door")
        c["licensed"] = bool((door is not None and sk and int(door) in by_street.get(sk, set()))
                             or (c.get("uprn") and str(c["uprn"]) in uprns))
    cl = info.get("cluster") or {}
    run = {d for d in cl.get("doors") or []}
    if cl:
        cl_sk = cl.get("street_key")
        cl["any_licensed"] = any(
            c["licensed"] for c in cands
            if c.get("door") in run and (not cl_sk or c.get("street_key") == cl_sk)
        )
    sv["candidate_cluster"] = json.dumps(info)
