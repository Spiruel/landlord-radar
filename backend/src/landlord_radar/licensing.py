"""Which licence, if any, does a given listing require?

This module exists because the threshold is not a constant. Mandatory HMO
licensing is England-wide, but additional and selective schemes are council
designations with their own occupancy thresholds, their own geographies (often
named wards rather than postcodes) and, critically, their own start and end
dates. A designation that lapsed last year turns every flag derived from it
into a false positive.

Everything here is deliberately conservative: where the scheme registry does
not positively establish that a licence was required on the date the listing
was seen, no requirement is asserted.
"""

from __future__ import annotations

import re

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from .normalise import CanonAddress
from .schema import Listing, SchemeType, Tenure

# Mandatory licensing under the Licensing of Houses in Multiple Occupation
# (Prescribed Descriptions) (England) Order 2018: 5 or more occupants forming
# 2 or more households, sharing amenities. No storey threshold since Oct 2018.
MANDATORY_MIN_OCCUPANTS = 5
MANDATORY_MIN_HOUSEHOLDS = 2

SELF_CONTAINED_TYPES = {
    "flat", "apartment", "studio", "purpose built flat", "maisonette",
}


@dataclass(frozen=True, slots=True)
class Designation:
    """One additional or selective licensing designation."""

    council: str
    scheme: SchemeType
    start: dt.date
    end: dt.date | None
    min_occupants: int | None = None
    min_households: int | None = None
    postcode_outward: tuple[str, ...] = ()
    wards: tuple[str, ...] = ()
    notes: str = ""
    # Polygons as ((outer_ring, *hole_rings), ...), each ring a tuple of
    # (lng, lat) in WGS84 - see load_boundary.
    boundary: tuple[tuple[tuple[tuple[float, float], ...], ...], ...] = ()

    def in_force_on(self, when: dt.date) -> bool:
        if when < self.start:
            return False
        return self.end is None or when <= self.end

    def covers(
        self,
        addr: CanonAddress,
        *,
        ward: str | None = None,
        point: tuple[float, float] | None = None,
    ) -> bool:
        """Geographic coverage.

        ``boundary``, when given, is the designation's own map and takes
        precedence over everything else: ``point`` (the listing's (lng, lat))
        must fall inside it. No point means no coverage, for the same reason
        as an unresolved ward below - several designations cover only part
        of a ward or postcode district, so neither proxy is safe to fall back
        to.

        ``postcode_outward``, when given, always takes precedence - it is a
        coarse proxy for ward-based designations and will both over- and
        under-include at boundaries (see e.g. schemes.yaml's Waltham Forest
        entry, which knowingly over-includes three excluded wards), but every
        entry that carries it was deliberately set up to use it (see e.g.
        Barking and Dagenham's selective entry, whose own notes say its
        ``wards`` list is recorded but not functional for exactly this
        reason) - falling through to ward matching instead would silently
        change already-verified behaviour.

        Otherwise, ``wards`` is matched against ``ward`` - the caller's own
        resolution of ``addr``'s postcode to an ONS admin_ward, typically via
        councils.fetch_postcode_areas (backlog item 3: postcode-to-ward
        resolution via ONS NSPL, done through postcodes.io rather than a raw
        NSPL download - see councils.py's module docstring). ``ward=None``
        (no resolution available this run, e.g. --resolve-councils wasn't
        passed) means a wards-only designation covers nothing rather than
        everywhere - the reverse of what an empty postcode_outward means
        when wards is also empty. Silently matching every address in the
        country against a single-ward designation is a far worse failure
        than under-matching one that hasn't been resolved yet.

        A designation with neither ``postcode_outward`` nor ``wards`` set
        applies with no sub-borough geography at all (a genuinely
        borough-wide scheme) and covers everywhere.
        """
        if self.boundary:
            return point is not None and point_in_polygons(point, self.boundary)
        if self.postcode_outward:
            return addr.postcode_outward in self.postcode_outward
        if self.wards:
            return ward is not None and ward in self.wards
        return True


def _point_in_ring(x: float, y: float, ring: tuple[tuple[float, float], ...]) -> bool:
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def point_in_polygons(
    point: tuple[float, float],
    polygons: tuple[tuple[tuple[tuple[float, float], ...], ...], ...],
) -> bool:
    """Even-odd ray casting over (outer, *holes) polygons in (lng, lat)."""
    x, y = point
    for rings in polygons:
        if _point_in_ring(x, y, rings[0]) and not any(
            _point_in_ring(x, y, hole) for hole in rings[1:]
        ):
            return True
    return False


def load_boundary(path: str | Path) -> tuple[tuple[tuple[tuple[float, float], ...], ...], ...]:
    """Read a GeoJSON FeatureCollection of Polygon/MultiPolygon features in
    WGS84 (as written by scripts/acquire_council_registers.py boundaries)."""
    gj = json.loads(Path(path).read_text())
    polygons = []
    for feat in gj.get("features", []):
        geom = feat.get("geometry") or {}
        parts = (
            [geom["coordinates"]] if geom.get("type") == "Polygon"
            else geom.get("coordinates", []) if geom.get("type") == "MultiPolygon"
            else []
        )
        for poly in parts:
            polygons.append(tuple(tuple((float(x), float(y)) for x, y, *_ in ring) for ring in poly))
    if not polygons:
        raise ValueError(f"No polygon geometry in {path}")
    return tuple(polygons)


@dataclass(frozen=True, slots=True)
class Requirement:
    scheme: SchemeType
    required: bool
    confidence: float
    reason: str
    statute: str
    designation: Designation | None = None


def load_designations(path: str | Path) -> list[Designation]:
    """Load the scheme registry from YAML.

    Keeping this as data rather than code matters because it has to be
    maintained by hand from council designation notices, and it will be the
    most frequently wrong part of the system.
    """
    raw = yaml.safe_load(Path(path).read_text()) or []
    out: list[Designation] = []
    for row in raw:
        boundary = ()
        if row.get("boundary"):
            # Relative to the YAML file, i.e. data/boundaries/...
            boundary = load_boundary(Path(path).parent / row["boundary"])
        out.append(
            Designation(
                council=row["council"],
                scheme=SchemeType(row["scheme"]),
                start=dt.date.fromisoformat(row["start"]),
                end=dt.date.fromisoformat(row["end"]) if row.get("end") else None,
                min_occupants=row.get("min_occupants"),
                min_households=row.get("min_households"),
                postcode_outward=tuple(row.get("postcode_outward", ())),
                wards=tuple(row.get("wards", ())),
                notes=row.get("notes", ""),
                boundary=boundary,
            )
        )
    return out


def infer_households(listing: Listing) -> tuple[int | None, float]:
    """Estimate household count and how confident we are.

    "Household" is the load-bearing term and adverts almost never state it. A
    room-only let is by definition multiple households. A whole-property let to
    a single family is one household however many bedrooms it has, which is why
    bedroom count alone cannot establish a licensing requirement.
    """
    if listing.tenure is Tenure.ROOM_ONLY:
        return (listing.implied_occupants or 2), 0.92
    if listing.tenure is Tenure.STUDIO:
        return 1, 0.90

    text = listing.description.lower()
    family_markers = (
        "family home", "ideal for a family", "single family", "no sharers",
        "not suitable for sharers", "family only",
    )
    if any(m in text for m in family_markers):
        return 1, 0.85
    # Negated mentions ("no students", "not suitable for sharers", "no HMO") aren't evidence.
    text = re.sub(r"\b(?:no|not suitable for|not for|unsuitable for|sorry no)\s+(?:students?|sharers?|hmos?|house ?shares?)\b",
                  " ", text)
    # Distinct kinds of evidence, each counted once however many ways it's phrased.
    # "Bills included" isn't one: whole houses are often let with bills included.
    sharer_groups = (
        r"\b(?:house ?share|flat ?share|sharers?|room ?share)\b",
        r"\bhmo\b",
        r"\bstudents?\b",
        r"\b(?:per room|pppw|per person per week|rent per person)\b",
    )
    hits = sum(1 for g in sharer_groups if re.search(g, text))
    # A whole-property let is one household unless the advert says otherwise twice over.
    strong = 3 if listing.tenure is Tenure.WHOLE_PROPERTY else 2
    if hits >= strong:
        return (listing.implied_occupants or 2), 0.85
    if hits >= 1:
        return (listing.implied_occupants or 2), 0.55 if listing.tenure is Tenure.WHOLE_PROPERTY else 0.65
    return None, 0.30


def is_self_contained(listing: Listing) -> bool:
    pt = (listing.property_type or "").lower()
    if listing.tenure is Tenure.STUDIO:
        return True
    return any(t in pt for t in SELF_CONTAINED_TYPES)


_FAMILY_MARKERS = (
    "family home", "ideal for a family", "single family", "no sharers",
    "not suitable for sharers", "family only",
)


INFERRED_OCCUPANCY_MARGIN = 1


def required_licences(
    listing: Listing,
    designations: list[Designation],
    *,
    council: str | None = None,
    ward: str | None = None,
    sibling_sharing: tuple[str, float] | None = None,
    include_selective: bool = False,
) -> list[Requirement]:
    """All licence types this listing plausibly required on the date seen.

    ``ward`` is the listing's resolved ONS admin_ward (see councils.py and
    Designation.covers), only used by ward-only designations - most callers
    pass ``council=None, ward=None`` (geography-only matching; see
    triage_listing's own docstring on why council filtering is off by
    default) and it is simply ignored by every postcode_outward-based or
    borough-wide designation.

    When ``sibling_sharing`` is provided as ``(sibling_listing_id, confidence)``,
    another advert for the same home positively establishes multi-household sharing;
    that evidence transfers to this listing unless it is self-contained or
    explicitly advertised as family-only / no sharers.

    Focuses strictly on Part 2 HMO licensing (Mandatory and Additional) unless
    ``include_selective=True`` is explicitly passed; even then, under Housing
    Act 2004 s.79(2)(a), a house required to hold a Part 2 HMO licence is
    excluded from Part 3 Selective Licensing.
    """
    out: list[Requirement] = []
    occupants = listing.implied_occupants
    # A room advert means that room is empty when the advert is seen, so a house let by
    # the room holds at least one person fewer than its bedrooms (the same margin of one
    # a licence's size check gives inferred occupancy, linkage.licence_occupancy_test).
    # A whole-house let goes to the group at once; a tenant cap the advert states is
    # taken as stated.
    room_vacancy = listing.tenure is Tenure.ROOM_ONLY and listing.max_tenants is None
    if occupants is not None and room_vacancy:
        occupants -= INFERRED_OCCUPANCY_MARGIN
    households, hh_conf = infer_households(listing)
    sibling_note = ""
    if (
        sibling_sharing is not None
        and listing.tenure is not Tenure.STUDIO
        and not any(m in listing.description.lower() for m in _FAMILY_MARKERS)
        and (households is None or hh_conf < sibling_sharing[1])
    ):
        households = occupants or 2
        hh_conf = sibling_sharing[1]
        sibling_note = (
            f" Sibling advert {sibling_sharing[0]} for the same home "
            "advertises shared/room-only letting."
        )
    point = (listing.lng, listing.lat) if listing.lat is not None and listing.lng is not None else None

    if not is_self_contained(listing) and occupants is not None:
        # --- Mandatory HMO licensing ---------------------------------------
        if occupants >= MANDATORY_MIN_OCCUPANTS and (households or 0) >= MANDATORY_MIN_HOUSEHOLDS:
            out.append(
                Requirement(
                    scheme=SchemeType.MANDATORY,
                    required=True,
                    confidence=round(min(0.95, hh_conf), 3),
                    reason=(
                        f"Advertised for {listing.implied_occupants} occupants"
                        + (f" ({occupants} or more with the advertised room still empty)" if room_vacancy else "")
                        + " in an apparent "
                        f"{households}-household share, meeting the England-wide "
                        "mandatory threshold of 5+ occupants in 2+ households."
                        + sibling_note
                    ),
                    statute=(
                        "Housing Act 2004 s.61; Licensing of HMOs (Prescribed "
                        "Descriptions) (England) Order 2018"
                    ),
                )
            )

        # --- Additional licensing ------------------------------------------
        for d in designations:
            if d.scheme is not SchemeType.ADDITIONAL:
                continue
            if council and d.council != council:
                continue
            if not d.in_force_on(listing.seen) or not d.covers(listing.address, ward=ward, point=point):
                continue
            min_occ = d.min_occupants or 3
            min_hh = d.min_households or 2
            if occupants >= min_occ and (households or 0) >= min_hh:
                geo_confidence = 0.9 if (d.postcode_outward or d.wards) else 0.75
                out.append(
                    Requirement(
                        scheme=SchemeType.ADDITIONAL,
                        required=True,
                        confidence=round(min(0.88, hh_conf) * geo_confidence, 3),
                        reason=(
                            f"{d.council} additional licensing designation "
                            f"({min_occ}+ occupants, {min_hh}+ households) in force "
                            f"on {listing.seen.isoformat()}." + sibling_note
                        ),
                        statute="Housing Act 2004 s.56",
                        designation=d,
                    )
                )

    # --- Selective licensing: Part 3 only applies when not a Part 2 HMO ----
    if include_selective and not out:
        for d in designations:
            if d.scheme is not SchemeType.SELECTIVE:
                continue
            if council and d.council != council:
                continue
            if not d.in_force_on(listing.seen) or not d.covers(listing.address, ward=ward, point=point):
                continue
            out.append(
                Requirement(
                    scheme=SchemeType.SELECTIVE,
                    required=True,
                    confidence=0.85 if listing.address.postcode_inward else 0.60,
                    reason=(
                        f"{d.council} selective licensing designation in force on "
                        f"{listing.seen.isoformat()}; applies to all private lets "
                        "in the designated area irrespective of occupancy."
                    ),
                    statute="Housing Act 2004 Part 3",
                    designation=d,
                )
            )
    return out
