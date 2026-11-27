"""Resolve a listing's map pin (lat/lng) to OS Open UPRN points, and from
there to the EPC record for that UPRN - a second, independent identity
route alongside linkage.py's text-address matching, never blended with it
(CLAUDE.md invariant 1).

Why this exists: verified against real scraped data this session, 3915 of
4019 OpenRent listings (97.4%) carry a lat/lng from the listing's embedded
map, while 0 carry a house number in the address text at all (see
openrent.py's own module docstring) - text-address matching against a
licence register or EPC record is structurally capped at a ~0.04 posterior
for these listings regardless of how good everything else agrees (see
linkage.score_pair: WEIGHTS["number"][MISSING] alone caps it there). A
captured-but-unresolved coordinate is the one path back to building-level
identification this data actually supports.

Scope, deliberately narrow: this resolves listings to EPC records only, not
to licences. EPC records already carry a real UPRN nationally
(schema.EpcRecord.uprn); council FOI registers are free-text addresses with
no UPRN at all, and OS Open UPRN itself carries coordinates only, no
address text - resolving a *register* entry to a UPRN would need a further
dataset (e.g. AddressBase, not openly licensed) or a geocoder (network,
against this project's own no-network-acquisition-in-analysis-code split -
see README's "Scraping" section). That is a documented gap, not something
this module works around.

Two tiers, deliberately mirroring epc.py's own confident-match /
street-level-aggregate split for text addresses, because the same
principle applies to coordinates: a pin is real evidence, but "which
candidate building, if any, is the true one" depends on how far away the
nearest few candidates are AND how many other candidates compete for the
same small patch of ground - the same "the blocked population carries the
information" lesson CLAUDE.md invariant 2 already states for address
fields, applied here to geographic density instead of postcode/street
agreement:

* PRECISE: a tight-radius, tight-sigma read of the pin, for when the
  nearest EPC-certified UPRN is close enough, and unambiguous enough
  relative to its neighbours, to trust as a specific-building match -
  comparable in kind (though not in method) to linkage's >=0.5 "confident
  match" bar.
* IMPRECISE: a wider-radius, wider-sigma read of the same pin, producing an
  EpcStreetMatch aggregate (the exact epc.py dataclass, reused as-is - the
  aggregate reasoning is identical regardless of whether the candidate set
  came from a shared street_key or a search radius) when no single
  candidate clears the confident bar - the same fallback shape triage_
  listing already uses for text-based street-level EPC context.

The posterior itself is a small, explicit Bayesian model - see
_posterior_over_candidates - not a distance-ratio heuristic, so it can
degrade honestly: a lone nearby candidate gets high but never certain
confidence (bounded by GEO_PIN_MATCH_PRIOR, the prior odds the pin
corresponds to any known UPRN at all - there is always a live alternative
hypothesis that it doesn't, e.g. the true building sits outside the search
radius because the pin is fuzzed further than assumed), and a crowded
cluster of near-equidistant candidates gets its confidence correctly split
between them rather than arbitrarily awarded to whichever the search
happened to return first.

Every constant below (GEO_SIGMA_PRECISE_M, GEO_SIGMA_IMPRECISE_M,
GEO_PIN_MATCH_PRIOR, GEO_NULL_DISTANCE_M, GEO_PRECISE_MIN_POSTERIOR) is
hand-set, like linkage.DEFAULT_PRIOR_ODDS - there is no adjudicated-outcome
dataset yet to calibrate them against (see store.calibration_pairs' own
docstring on why real data has produced ~0 identity-match reviews so far).
They are named and isolated specifically so a future calibration pass has
somewhere obvious to write real numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .epc import EpcStreetMatch
from .schema import EpcRecord

# ---------------------------------------------------------------------------
# WGS84 -> OSGB36 National Grid (the "small Helmert" transform, no OSTN15
# correction grid - see module docstring). Verified this session against 11
# real (lat, lon, easting, northing) rows sampled from the actual OS Open
# UPRN download (data/osopenuprn_202608_csv), spread from southern England
# to Glasgow: max error 2.08m, comfortably inside the ~5m accuracy this
# simplified transform is documented to achieve across Great Britain
# without OSTN15 - more than sufficient at the 10-75m radii this module
# actually matches against.
# ---------------------------------------------------------------------------

_WGS84_A, _WGS84_B = 6378137.000, 6356752.3141
_AIRY1830_A, _AIRY1830_B = 6377563.396, 6356256.909

# Helmert transform parameters, WGS84 -> OSGB36 (Airy 1830): translation in
# metres, rotation in arcseconds, scale in ppm - the standard published
# 7-parameter set (Ordnance Survey, "A guide to coordinate systems in Great
# Britain", Annex B).
_HELMERT_TX, _HELMERT_TY, _HELMERT_TZ = -446.448, 125.157, -542.060
_HELMERT_RX_ARCSEC, _HELMERT_RY_ARCSEC, _HELMERT_RZ_ARCSEC = -0.1502, -0.2470, -0.8421
_HELMERT_S_PPM = 20.4894

# OSGB36 National Grid Transverse Mercator projection parameters.
_NATGRID_F0 = 0.9996012717
_NATGRID_LAT0_DEG, _NATGRID_LON0_DEG = 49.0, -2.0
_NATGRID_N0, _NATGRID_E0 = -100000.0, 400000.0


def wgs84_to_osgb36(lat_deg, lon_deg) -> tuple[np.ndarray, np.ndarray]:
    """(WGS84 latitude, longitude) in degrees -> (easting, northing) in
    metres on the OSGB36 National Grid - the same coordinate system OS Open
    UPRN's own X_COORDINATE/Y_COORDINATE columns are already in, so a
    listing's lat/lng converted through here lands in the same metric
    space as the UPRN gazetteer without needing a projection library
    (pyproj/geopandas) this project doesn't otherwise depend on.

    Vectorised: accepts scalars or array-likes, returns numpy arrays (or
    0-d arrays for scalar input - callers doing a single lookup should
    call float() on the result).

    Height is assumed zero on both ellipsoids - OpenRent's embedded map
    gives no elevation, and the resulting few-metre-scale error this
    introduces is already inside the ~5m error band of skipping OSTN15
    (see module docstring); adding a wrong non-zero height would not
    improve on that.
    """
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    lon = np.radians(np.asarray(lon_deg, dtype=float))

    e2_wgs84 = 1 - (_WGS84_B**2 / _WGS84_A**2)
    nu1 = _WGS84_A / np.sqrt(1 - e2_wgs84 * np.sin(lat) ** 2)
    x1 = nu1 * np.cos(lat) * np.cos(lon)
    y1 = nu1 * np.cos(lat) * np.sin(lon)
    z1 = (1 - e2_wgs84) * nu1 * np.sin(lat)

    arcsec = math.pi / (180 * 3600)
    rx, ry, rz = (
        _HELMERT_RX_ARCSEC * arcsec,
        _HELMERT_RY_ARCSEC * arcsec,
        _HELMERT_RZ_ARCSEC * arcsec,
    )
    s = _HELMERT_S_PPM * 1e-6
    x2 = _HELMERT_TX + (1 + s) * x1 - rz * y1 + ry * z1
    y2 = _HELMERT_TY + rz * x1 + (1 + s) * y1 - rx * z1
    z2 = _HELMERT_TZ - ry * x1 + rx * y1 + (1 + s) * z1

    e2_airy = 1 - (_AIRY1830_B**2 / _AIRY1830_A**2)
    p = np.sqrt(x2**2 + y2**2)
    lat2 = np.arctan2(z2, p * (1 - e2_airy))
    for _ in range(10):  # converges to sub-millimetre precision in ~4-5 passes
        nu2 = _AIRY1830_A / np.sqrt(1 - e2_airy * np.sin(lat2) ** 2)
        lat2 = np.arctan2(z2 + e2_airy * nu2 * np.sin(lat2), p)
    lon2 = np.arctan2(y2, x2)

    lat0, lon0 = math.radians(_NATGRID_LAT0_DEG), math.radians(_NATGRID_LON0_DEG)
    n = (_AIRY1830_A - _AIRY1830_B) / (_AIRY1830_A + _AIRY1830_B)
    nu = _AIRY1830_A * _NATGRID_F0 / np.sqrt(1 - e2_airy * np.sin(lat2) ** 2)
    rho = (
        _AIRY1830_A * _NATGRID_F0 * (1 - e2_airy) / (1 - e2_airy * np.sin(lat2) ** 2) ** 1.5
    )
    eta2 = nu / rho - 1

    dlat, slat = lat2 - lat0, lat2 + lat0
    m = _AIRY1830_B * _NATGRID_F0 * (
        (1 + n + 5 / 4 * n**2 + 5 / 4 * n**3) * dlat
        - (3 * n + 3 * n**2 + 21 / 8 * n**3) * np.sin(dlat) * np.cos(slat)
        + (15 / 8 * n**2 + 15 / 8 * n**3) * np.sin(2 * dlat) * np.cos(2 * slat)
        - (35 / 24 * n**3) * np.sin(3 * dlat) * np.cos(3 * slat)
    )

    i = m + _NATGRID_N0
    ii = nu / 2 * np.sin(lat2) * np.cos(lat2)
    iii = nu / 24 * np.sin(lat2) * np.cos(lat2) ** 3 * (5 - np.tan(lat2) ** 2 + 9 * eta2)
    iiia = (
        nu / 720 * np.sin(lat2) * np.cos(lat2) ** 5
        * (61 - 58 * np.tan(lat2) ** 2 + np.tan(lat2) ** 4)
    )
    iv = nu * np.cos(lat2)
    v = nu / 6 * np.cos(lat2) ** 3 * (nu / rho - np.tan(lat2) ** 2)
    vi = (
        nu / 120 * np.cos(lat2) ** 5
        * (5 - 18 * np.tan(lat2) ** 2 + np.tan(lat2) ** 4 + 14 * eta2 - 58 * np.tan(lat2) ** 2 * eta2)
    )

    dlon = lon2 - lon0
    northing = i + ii * dlon**2 + iii * dlon**4 + iiia * dlon**6
    easting = _NATGRID_E0 + iv * dlon + v * dlon**3 + vi * dlon**5
    return easting, northing


# ---------------------------------------------------------------------------
# Loading OS Open UPRN into a spatially-indexable set of points
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class UprnLoad:
    points: pd.DataFrame  # columns: uprn, easting, northing, lat, lng


GridCell = tuple[int, int]  # (round(lat / cell_degrees), round(lng / cell_degrees))

# 0.02 degrees is roughly 2km at UK latitudes - comfortably larger than
# GEO_WIDE_RADIUS_M, so no genuine candidate near a listing's pin is ever
# missed at a cell boundary once neighbouring cells are included (see
# grid_cells).
DEFAULT_CELL_DEGREES = 0.02


def grid_cells(
    latlngs: list[tuple[float, float]], *, cell_degrees: float = DEFAULT_CELL_DEGREES
) -> set[GridCell]:
    """Turn a list of (lat, lng) points into the set of grid cells they (and
    their immediate neighbours) fall into - the key set an equality JOIN
    filters OS Open UPRN's bulk CSV against, instead of a WHERE clause
    checking each row against many separate bounding boxes.

    This distinction is not cosmetic. A first version of this filter built
    one bounding box per occupied cell and OR'd them together in a single
    WHERE clause; verified this session against the real ~41.6M-row/2.3GB
    OS Open UPRN download with ~425 boxes (a realistic count for a few
    thousand nationally-scattered real OpenRent listings - Leeds, London,
    Manchester, Nottingham, Birmingham, ... in the same run), that filter
    had not finished after several minutes, because each additional OR'd
    range condition adds roughly constant work per row, scaling the whole
    scan roughly linearly with box count. Reframed as an equality JOIN
    against a small table of grid-cell keys (this function's output,
    joined against the same cell computed per UPRN row - see load_uprn_csv
    and store.load_uprn_index), DuckDB uses a genuine hash join instead:
    verified against the same real data and box count, under 4 seconds.

    Includes the 8 immediate neighbours of each point's own cell (not just
    the cell it falls in): a point sitting near a cell's edge could have a
    genuinely relevant, nearby UPRN registered in the adjacent cell, and
    the whole point of ``cell_degrees`` being much larger than the actual
    search radius (uprn.GEO_WIDE_RADIUS_M) is so this comfortably covers
    that without needing precise boundary handling.
    """
    cells: set[GridCell] = set()
    for lat, lng in latlngs:
        base_lat, base_lng = round(lat / cell_degrees), round(lng / cell_degrees)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                cells.add((base_lat + di, base_lng + dj))
    return cells


def _join_on_grid_cells(
    conn: duckdb.DuckDBPyConnection,
    source: duckdb.DuckDBPyRelation,
    *,
    lat_col: str,
    lng_col: str,
    cells: set[GridCell],
    cell_degrees: float,
) -> pd.DataFrame:
    """Run ``source`` (a relation producing at least ``lat_col``/
    ``lng_col`` DOUBLE columns) filtered down to rows whose grid cell (or
    its query-side neighbour, already baked into ``cells`` by grid_cells)
    appears in ``cells`` - see grid_cells' own docstring for why this is an
    equality hash join, not a range filter.

    Takes a relation OBJECT, not a SQL string referencing a table/relation
    by name: DuckDB's Python API resolves a bare name like ``rel`` in a
    query string by inspecting the CALLING frame's local variables, which
    only works when the query executes in the same frame that relation was
    created in - a query string built by a caller and merely handed to
    this function no longer has that frame available. Registering the
    relation explicitly here sidesteps that entirely.
    """
    if not cells:
        return source.limit(0).df()  # correct columns/dtypes, zero rows
    key_df = pd.DataFrame(list(cells), columns=["cell_lat", "cell_lng"])
    conn.register("_grid_keys", key_df)
    conn.register("_grid_source", source)
    try:
        return conn.execute(
            f"""
            SELECT s.* EXCLUDE (cell_lat, cell_lng)
            FROM (
                SELECT *,
                       CAST(ROUND({lat_col} / {cell_degrees}) AS BIGINT) AS cell_lat,
                       CAST(ROUND({lng_col} / {cell_degrees}) AS BIGINT) AS cell_lng
                FROM _grid_source
            ) s
            JOIN _grid_keys k ON s.cell_lat = k.cell_lat AND s.cell_lng = k.cell_lng
            """
        ).df()
    finally:
        conn.unregister("_grid_keys")
        conn.unregister("_grid_source")


def load_uprn_csv(
    path: str | Path,
    *,
    cells: set[GridCell] | None = None,
    cell_degrees: float = DEFAULT_CELL_DEGREES,
) -> UprnLoad:
    """Load OS Open UPRN's bulk CSV (verified this session against a real
    download: columns UPRN, X_COORDINATE, Y_COORDINATE, LATITUDE, LONGITUDE
    - unlike epc.py's HEADER_HINTS-based inference, these names are fixed
    and confirmed, not guessed).

    ``cells`` (typically grid_cells' output over the listings actually
    being triaged), if given, filters via a hash join at the DuckDB level
    before a single row reaches pandas, the same reasoning as epc.
    load_epc_csv's postcode_outward filter - the real file is ~41.6M rows /
    ~2.3GB, and a pipeline run only ever needs the small areas its own
    listings' lat/lng actually fall within. See grid_cells' own docstring
    for why this is a cell-key join, not a bounding-box filter. Always
    pass ``cells`` in production use; omitting it (as tests do, against
    small synthetic fixtures) loads the whole file.
    """
    conn = duckdb.connect(":memory:")
    rel = conn.read_csv(str(path), all_varchar=True)
    # Cast LATITUDE/LONGITUDE to DOUBLE exactly once, not inline inside a
    # per-row filter expression evaluated once per join key - the same
    # "compute it once" reasoning as everywhere else, cheap here since it's
    # only two columns.
    casted = rel.project(
        "UPRN, X_COORDINATE, Y_COORDINATE, "
        "TRY_CAST(LATITUDE AS DOUBLE) AS LATITUDE, TRY_CAST(LONGITUDE AS DOUBLE) AS LONGITUDE"
    )
    if cells is not None:
        df = _join_on_grid_cells(
            conn, casted, lat_col="LATITUDE", lng_col="LONGITUDE",
            cells=cells, cell_degrees=cell_degrees,
        )
    else:
        df = casted.df()
    conn.close()
    points = pd.DataFrame({
        "uprn": df["UPRN"].astype(str),
        "easting": pd.to_numeric(df["X_COORDINATE"], errors="coerce"),
        "northing": pd.to_numeric(df["Y_COORDINATE"], errors="coerce"),
        "lat": pd.to_numeric(df["LATITUDE"], errors="coerce"),
        "lng": pd.to_numeric(df["LONGITUDE"], errors="coerce"),
    }).dropna(subset=["easting", "northing"])
    return UprnLoad(points=points)


class UprnIndex:
    """A scipy cKDTree over UPRN points in OSGB36 National Grid metres -
    the metric space the tree needs for a Euclidean nearest-neighbour query
    to correspond to a real ground distance, which raw lat/lng degrees
    would not (a degree of longitude is a very different physical distance
    at 51N than at 55N - see linkage.AddressIndex's own string-blocking for
    the address-text equivalent of "don't compare in the wrong space").

    Built once per pipeline run over whatever load_uprn_csv's bbox filter
    (or store.load_uprn_index's cached, pre-filtered read) already
    narrowed down to - not the full national file.
    """

    def __init__(self, points: pd.DataFrame) -> None:
        self._uprns = points["uprn"].to_numpy()
        self._lat = points["lat"].to_numpy()
        self._lng = points["lng"].to_numpy()
        coords = points[["easting", "northing"]].to_numpy()
        self._tree = cKDTree(coords) if len(coords) else None

    def __len__(self) -> int:
        return len(self._uprns)

    def candidates_within(
        self, easting: float, northing: float, radius_m: float
    ) -> list[tuple[str, float, float, float]]:
        """UPRNs within ``radius_m`` of a point, sorted nearest first, as
        (uprn, distance_m, lat, lng) tuples - lat/lng carried through
        purely for evidence text, not used in the distance calculation
        itself (that's done in the projected easting/northing space, see
        class docstring)."""
        if self._tree is None:
            return []
        idx = self._tree.query_ball_point([easting, northing], r=radius_m)
        if not idx:
            return []
        idx = np.array(idx)
        coords = self._tree.data[idx]
        dists = np.sqrt((coords[:, 0] - easting) ** 2 + (coords[:, 1] - northing) ** 2)
        order = np.argsort(dists)
        return [
            (str(self._uprns[idx[i]]), float(dists[i]), float(self._lat[idx[i]]), float(self._lng[idx[i]]))
            for i in order
        ]


# ---------------------------------------------------------------------------
# Distance -> posterior, and the precise/imprecise dispatch
# ---------------------------------------------------------------------------

# Assumed 1-sigma pin error (metres) under each reading of the pin. Real
# GPS/web-map pins are "quite accurate but can be fuzzy" (portal privacy
# jittering, indoor/urban GPS multipath) - no measurement of OpenRent's
# actual pin error exists yet, so these remain placeholders in the same
# spirit as DEFAULT_PRIOR_ODDS, pending real numbers once store.
# calibration_pairs has enough reviewed geo-matches to fit them against.
#
# GEO_SIGMA_PRECISE_M was retuned from 10.0 to 5.0 this session, on the
# nearest thing to real evidence available without a full calibration
# pass: two genuine cases on the same real, densely-terraced street
# (Sycamore Road, B66), one independently confirmed correct via a live
# find-energy-certificate.service.gov.uk lookup. At sigma=10.0, a 2.3m
# match with 61 real competing candidates scored only 0.57 - correct, but
# barely past the 0.5 bar - and a second listing's true match (2.0m, its
# nearest real competitor 13.0m away) scored 0.32, failing to clear the
# bar at all despite a nearest-neighbour gap most reviewers would call
# unambiguous. At sigma=5.0, checked against the SAME real candidate sets
# rather than guessed: the already-correct match strengthens to 0.96, and
# the previously-too-cautious one clears the bar at 0.57 - both moved the
# right direction, not just one. This is exactly the "compare posterior
# against known-correct UPRN matches" real-data check a proper calibration
# pass would do, on the two real cases this session happened to produce -
# a stronger basis than the untested placeholder, but still not a
# systematic calibration (two points, not a dataset) - keep watching for
# the opposite failure (false confidence on a genuinely ambiguous pair)
# once store.calibration_pairs has more reviewed geo-matches to check
# against.
GEO_SIGMA_PRECISE_M = 5.0
GEO_SIGMA_IMPRECISE_M = 40.0

# How far to even look. Wide enough to catch a moderately fuzzed pin,
# narrow enough that a national UPRN density doesn't turn every search into
# an expensive dense-candidate scan.
GEO_WIDE_RADIUS_M = 75.0

# Prior probability, before looking at distances at all, that a pin
# genuinely corresponds to SOME UPRN within the wide search radius, as
# against the null hypothesis that it doesn't (the true building is
# further away than the radius assumes, the pin is on non-addressable
# land, etc). Not 1.0: there is always a live alternative to "one of these
# candidates is right", and a model that can't express that would report
# false certainty from a lone nearby candidate every time - exactly the
# same reason linkage.absence_posterior's register_completeness caps
# confidence below 1.0 rather than trusting a clean absence completely.
GEO_PIN_MATCH_PRIOR = 0.5

# The "null hypothesis" is scored as a Gaussian likelihood evaluated at
# this notional distance - i.e. an unmatched pin behaves, for scoring
# purposes, like a candidate sitting exactly this far away. Larger values
# make the null hypothesis less competitive (posteriors run higher);
# smaller values make it more competitive (posteriors run lower, more
# hedged). Hand-set, like the sigmas above.
GEO_NULL_DISTANCE_M = 40.0

# The confident/PRECISE tier's bar - deliberately the same 0.5 "confident
# match" threshold used throughout this codebase (linkage's own posterior
# gate in triage_listing, epc.best_match's default min_posterior) so a geo
# match is held to the same evidentiary standard as a text-address one
# before being trusted enough to feed check_room_count_inflation/
# check_mees_epc as a specific-building identification.
GEO_PRECISE_MIN_POSTERIOR = 0.5

# A geo match further than this from the pin is never treated as a
# confident specific-building identification, however few competitors it
# has - competitor-free is not the same claim as "definitely this one";
# see GeoEpcMatch's own docstring on the single-candidate blind spot this
# guards against.
GEO_PRECISE_MAX_DISTANCE_M = 30.0

# Aggregate-tier candidates weaker than this (against the wide-sigma
# reading) are dropped as implausible rather than included in an
# EpcStreetMatch that's supposed to describe genuinely live candidates.
GEO_AGGREGATE_MIN_POSTERIOR = 0.05

# Likelihood ratios for the advert's own self-reported EPC band (Listing.
# epc_band - real gap closed this session: openrent_hmo_scraper's Features
# table surfaces an "EPC Rating" row on real listings that was previously
# never captured at all, see openrent_hmo_scraper/parser.py's
# _get_epc_rating) agreeing or disagreeing with a specific geo candidate's
# OWN current_band. Not calibrated against real matching-accuracy data (no
# adjudicated dataset exists here either - the same honesty as
# GEO_SIGMA_PRECISE_M's own docstring), but grounded in a defensible base
# rate: assume the advert's stated band genuinely reflects the true
# building's band roughly 90% of the time one is given at all (typos,
# staleness, or the wrong unit in a converted block aside), against a
# uniform ~1-in-7 chance an UNRELATED candidate's band happens to match by
# coincidence. That gives a ~6.3x boost on agreement and a ~0.12x penalty
# on disagreement - enough to move a farther, band-agreeing candidate
# ahead of a nearer, band-disagreeing one (see geo_match_epc's own
# docstring for why that is the point, not a bug), without being so
# extreme that a single mismatched candidate is asserted impossible.
EPC_BAND_AGREEMENT_RATIO = 0.9 / (1 / 7)
EPC_BAND_DISAGREEMENT_RATIO = 0.1 / (6 / 7)


def _posterior_over_candidates(
    distances_m: list[float], *, sigma_m: float, prior: float, null_distance_m: float,
    likelihood_ratios: list[float] | None = None,
) -> list[float]:
    """P(candidate i is the true match | pin position), for each candidate,
    plus an implicit P(none of them is | pin position) that the returned
    list does NOT sum to 1.0 against - it sums to (1 - that null mass).

    A direct continuous analogue of linkage.score_pair's log-odds model:
    each candidate's distance is scored as a Gaussian likelihood (an
    unnormalised "how consistent is this distance with a real match, given
    assumed pin error sigma_m"), competing against a null hypothesis scored
    the same way at a fixed notional distance (``null_distance_m``) instead
    of a candidate's real one - Bayes' rule over that then gives each
    candidate's posterior share. ``prior`` is the odds, before any distance
    evidence, that some candidate here is right at all (linkage's
    DEFAULT_PRIOR_ODDS, in probability rather than odds form since there's
    no fixed "number of candidates" to divide 1 among the way a blocked
    address search has).

    This is exactly what stops a single candidate landing near the edge of
    the search radius from reporting false certainty just because it has
    no competitors: nothing here treats "only one candidate found" as
    itself evidence of a match - a lone FAR candidate still scores low,
    because its own likelihood is what's being compared against the null,
    not against other candidates that happen not to exist.

    ``likelihood_ratios``, when given, multiplies candidate i's distance
    likelihood by a further factor BEFORE normalising - the same Bayesian
    update distance evidence gets, applied to a second, independent piece
    of evidence (see geo_match_epc's own use: the advert's self-reported
    EPC band agreeing or disagreeing with a specific candidate's actual
    one). A ratio > 1 makes that candidate MORE likely relative to its
    distance-only score; < 1 makes it less so - deliberately NOT applied
    to the null term, since the null hypothesis has no specific building's
    band to compare against. One real consequence worth being explicit
    about: with ratios given, the CLOSEST candidate is no longer
    guaranteed to be the highest-scoring one - a farther candidate whose
    band agrees can outscore a nearer one whose band doesn't. That is the
    point (see geo_match_epc's module docstring on using this to correct
    for a mismatched-pin-vs-nearest-building scenario), not a bug - callers
    must pick the argmax, not assume index 0.
    """
    if not distances_m:
        return []
    null_likelihood = math.exp(-(null_distance_m**2) / (2 * sigma_m**2))
    unnorm = [prior * math.exp(-(d**2) / (2 * sigma_m**2)) for d in distances_m]
    if likelihood_ratios is not None:
        unnorm = [u * r for u, r in zip(unnorm, likelihood_ratios)]
    total = sum(unnorm) + (1 - prior) * null_likelihood
    if total <= 0:
        return [0.0 for _ in distances_m]
    return [u / total for u in unnorm]


@dataclass(slots=True)
class GeoEpcMatch:
    """The result of resolving one listing's lat/lng to an EPC record via
    OS Open UPRN - the geographic analogue of epc.best_match/epc.
    street_level_epc_context's pair, kept as a single result type because a
    caller wants exactly one of ``matched``/``street_match`` populated
    (never both), the same "which situation is this" branch triage_listing
    already makes for the text-address case.

    ``matched`` is a confident, specific-building identification (PRECISE
    tier) - ``p_identity`` is populated and should be passed to
    check_room_count_inflation/check_mees_epc as an override for their own
    epc.uprn-presence proxy, since this is a materially better-grounded
    confidence estimate when it's available.

    ``street_match`` is an EpcStreetMatch aggregate (IMPRECISE tier,
    reusing epc.py's own dataclass unchanged - the "distribution across
    candidates, not a match" reasoning is identical regardless of whether
    the candidate set came from a shared street_key or a search radius) -
    ``p_identity`` here is the top candidate's imprecise-sigma posterior,
    intended as an override for check_room_count_inflation_street_level/
    check_mees_street_level's own ``coverage_confidence`` parameter, a
    genuinely-computed hedge in place of their fixed 0.5 default.

    Both None means no EPC-linked UPRN was found within GEO_WIDE_RADIUS_M
    of the pin at all - silence, not a claim of absence (mirrors epc.
    street_level_epc_context's own None-means-nothing-indexed-here
    convention; this module makes no "no EPC exists near here" absence
    claim, unlike triage.check_no_epc's text-based one).

    ``blind_spot_distance_m`` names the real limitation found this session:
    OS Open UPRN carries coordinates only, no address text (see module
    docstring's scope note), so a UPRN with no cached EPC record is
    invisible to this module as anything other than "some real building is
    here" - it can never become ``matched`` or appear in a street_match,
    because there is no address to report it under. Previously this meant
    such a UPRN was silently dropped from consideration entirely, which
    both hid a real "there might be a closer building here we can't name"
    caveat AND, worse, let it inflate confidence in a farther EPC-linked
    candidate by removing it from the competition (see geo_match_epc's own
    docstring for how this is fixed). Populated with that UPRN's distance
    whenever it is CLOSER than whichever candidate this match actually
    reports (None otherwise - most calls have no closer unlinked UPRN at
    all, and this is not populated just because one exists somewhere
    farther away than the real match).
    """

    matched: EpcRecord | None = None
    street_match: EpcStreetMatch | None = None
    p_identity: float | None = None
    candidate_count: int = 0
    # Distance from the pin to whichever candidate this match actually
    # names (matched, or street_match's own top entry) - equal to the
    # single closest candidate whenever geo_match_epc had no self-reported
    # EPC band to re-weight against, but NOT guaranteed to be literally the
    # minimum distance among all candidates once one is given (see
    # geo_match_epc's own docstring: a farther, band-agreeing candidate can
    # legitimately outscore and replace the nearest one).
    nearest_distance_m: float | None = None
    blind_spot_distance_m: float | None = None
    reasoning: str = ""


def _band_agreement_ratios(
    candidates: list[tuple[str, float, float, float]],
    epc_by_uprn: dict[str, EpcRecord],
    listing_epc_band: str | None,
) -> list[float] | None:
    """Per-candidate likelihood_ratios for _posterior_over_candidates, from
    the advert's self-reported EPC band agreeing/disagreeing with each
    candidate's own current_band - see geo_match_epc's own docstring and
    EPC_BAND_AGREEMENT_RATIO/EPC_BAND_DISAGREEMENT_RATIO for the reasoning.
    None (no re-weighting at all - distance alone decides) when the
    listing gave no band, or gave text that isn't a real band letter at
    all (a scraped "Not Required"/"N/A"/empty-table-cell value would
    otherwise silently become a nonsense "band" no real candidate could
    ever agree with, penalising every candidate identically for no real
    reason - false information is worse than none here).
    """
    if not listing_epc_band:
        return None
    reported = listing_epc_band.strip().upper()[:1]
    # A set, not `in "ABCDEFG"` (string containment) - the empty string is
    # a substring of every string in Python ("" in "ABCDEFG" is True), so
    # that check would silently treat a whitespace-only listing_epc_band
    # (truthy, but empty once stripped) as a valid band instead of
    # rejecting it - a real bug found and fixed the same session as its
    # sibling in triage._epc_band_agreement_note.
    if reported not in {"A", "B", "C", "D", "E", "F", "G"}:
        return None
    ratios = []
    for uprn, _dist, _lat, _lng in candidates:
        actual = (epc_by_uprn[uprn].current_band or "").strip().upper()[:1]
        if not actual:
            ratios.append(1.0)
        elif actual == reported:
            ratios.append(EPC_BAND_AGREEMENT_RATIO)
        else:
            ratios.append(EPC_BAND_DISAGREEMENT_RATIO)
    return ratios


def geo_match_epc(
    lat: float,
    lng: float,
    uprn_index: UprnIndex,
    epc_by_uprn: dict[str, EpcRecord],
    *,
    listing_epc_band: str | None = None,
) -> GeoEpcMatch:
    """Resolve one listing's lat/lng to an EPC record via its nearest OS
    Open UPRN point(s) - see module and GeoEpcMatch docstrings for the
    PRECISE/IMPRECISE tier split and the posterior model.

    ``epc_by_uprn`` should be epc.index_by_uprn(records) - a real UPRN is
    the only legal join key between OS Open UPRN and EPC data (see
    EpcRecord's own docstring on the OGL/Royal-Mail licensing split), never
    address text.

    ``listing_epc_band`` (Listing.epc_band - real gap closed this session:
    OpenRent's own "Features" table surfaces an "EPC Rating" row on real
    listings that openrent_hmo_scraper never captured before now - see
    openrent_hmo_scraper/parser.py's _get_epc_rating), when given, re-
    weights EVERY candidate's distance-based likelihood by whether ITS OWN
    current_band agrees with the advert's stated one (see _band_agreement_
    ratios/EPC_BAND_AGREEMENT_RATIO). This is the mechanism for exactly
    the failure mode found earlier this session (Ferndale Avenue, E17): a
    confident geo-match landed on the nearest building, which happened to
    be the wrong one, because the advert's own map pin was ~58m off the
    true address - distance alone had no way to prefer the correct,
    slightly-farther building over the wrong, slightly-nearer one. A
    self-reported band that agrees with a farther candidate but not the
    nearest one is real evidence pointing at exactly that scenario, and
    can now move the match there instead - the nearest candidate is no
    longer assumed to win by construction (see this function's own use of
    argmax over the re-weighted posteriors, not index 0). When no band is
    given (the common case for any listing scraped before this session,
    or any source that never surfaces one), this parameter is a no-op and
    behaviour is unchanged - distance decides alone, exactly as before.

    A UPRN with no cached EPC record can never be ``matched`` (there is no
    address to report it under - OS Open UPRN carries coordinates only),
    and it deliberately does NOT compete in the posterior calculation
    below, on real evidence found this session: verified against the
    actual candidate set behind a real match, 77 of 138 UPRNs within 75m
    had no EPC record in a fairly ordinary residential street - almost all
    of them long-term owner-occupied houses, garages or outbuildings that
    have simply never been sold or let and so have never triggered an EPC
    requirement at all (Energy Performance regulations only require one on
    sale, letting, or construction). That is real, *negative* evidence
    against such a UPRN being the true match for an ADVERTISED RENTAL
    listing, not neutral competition for it - a genuinely rented property
    is required by law to have an EPC on record somewhere, which the
    UPRNs that have simply never transacted structurally cannot. Treating
    them as equal-strength competitors was tried and measured this
    session: it cut a correct, real match's confidence from 0.57 to 0.23
    on real data, an over-correction in the opposite direction from the
    blind spot this exists to fix.

    What genuinely matters - and previously disappeared silently - is
    narrower: a closer UPRN whose OWN certificate may simply be missing
    from this run's local cache (recently lodged, not yet re-ingested).
    That case is surfaced, not scored, via GeoEpcMatch.blind_spot_
    distance_m: purely informational context for a caller (e.g. a live
    find-energy-certificate.service.gov.uk cross-check) to note or act on,
    never a silent confidence adjustment either way.
    """
    easting, northing = wgs84_to_osgb36(lat, lng)
    easting, northing = float(easting), float(northing)
    all_candidates = uprn_index.candidates_within(easting, northing, GEO_WIDE_RADIUS_M)
    candidates = [c for c in all_candidates if c[0] in epc_by_uprn]
    if not candidates:
        return GeoEpcMatch(reasoning=f"No EPC-linked UPRN within {GEO_WIDE_RADIUS_M:.0f}m of the pin.")

    unlinked_distances = [c[1] for c in all_candidates if c[0] not in epc_by_uprn]

    def _blind_spot(closer_than: float) -> float | None:
        nearer = [d for d in unlinked_distances if d < closer_than]
        return round(min(nearer), 1) if nearer else None

    distances = [c[1] for c in candidates]
    band_ratios = _band_agreement_ratios(candidates, epc_by_uprn, listing_epc_band)
    precise_posteriors = _posterior_over_candidates(
        distances, sigma_m=GEO_SIGMA_PRECISE_M, prior=GEO_PIN_MATCH_PRIOR,
        null_distance_m=GEO_NULL_DISTANCE_M, likelihood_ratios=band_ratios,
    )
    # argmax, not index 0 (nearest) - see _posterior_over_candidates' own
    # docstring: with band_ratios given, the nearest candidate is no
    # longer guaranteed to score highest, and that reordering is the whole
    # point of this feature (see this function's own docstring).
    best_i = max(range(len(candidates)), key=lambda i: precise_posteriors[i])
    top_uprn, top_distance, top_lat, top_lng = candidates[best_i]
    top_posterior = precise_posteriors[best_i]
    if top_posterior >= GEO_PRECISE_MIN_POSTERIOR and top_distance <= GEO_PRECISE_MAX_DISTANCE_M:
        blind_spot = _blind_spot(top_distance)
        blind_spot_note = (
            f" A closer, non-EPC-linked UPRN exists {blind_spot:.0f}m away - its own EPC status is "
            "unknown (never certified, or simply not yet in this cache), not asserted absent."
            if blind_spot is not None else ""
        )
        band_note = ""
        if band_ratios is not None and best_i != 0:
            band_note = (
                f" Not the nearest candidate ({distances[0]:.0f}m) - the advert's own stated EPC "
                f"band ({listing_epc_band}) agrees with this one instead."
            )
        return GeoEpcMatch(
            matched=epc_by_uprn[top_uprn],
            p_identity=round(top_posterior, 4),
            candidate_count=len(candidates),
            nearest_distance_m=round(top_distance, 1),
            blind_spot_distance_m=blind_spot,
            reasoning=(
                f"Pin resolved to UPRN {top_uprn}, {top_distance:.0f}m away "
                f"(posterior {top_posterior:.2f} against {len(candidates) - 1} other "
                f"EPC-linked candidate(s) within {GEO_WIDE_RADIUS_M:.0f}m), treating the "
                f"pin as precise.{blind_spot_note}{band_note}"
            ),
        )

    # PRECISE tier didn't clear the bar - fall back to an IMPRECISE,
    # aggregate read: recompute posteriors with the wider sigma (spreads
    # probability mass further, appropriate for a pin assumed fuzzier),
    # and build an EpcStreetMatch over every candidate still plausible
    # under that reading.
    imprecise_posteriors = _posterior_over_candidates(
        distances, sigma_m=GEO_SIGMA_IMPRECISE_M, prior=GEO_PIN_MATCH_PRIOR,
        null_distance_m=GEO_NULL_DISTANCE_M, likelihood_ratios=band_ratios,
    )
    plausible = [
        (c, p) for c, p in zip(candidates, imprecise_posteriors) if p >= GEO_AGGREGATE_MIN_POSTERIOR
    ]
    if not plausible:
        return GeoEpcMatch(
            candidate_count=len(candidates),
            nearest_distance_m=round(top_distance, 1),
            blind_spot_distance_m=_blind_spot(top_distance),
            reasoning=(
                f"{len(candidates)} EPC-linked UPRN(s) within {GEO_WIDE_RADIUS_M:.0f}m, but "
                "none plausible enough (even treating the pin as fuzzy) to report as a "
                "candidate set."
            ),
        )
    records = [epc_by_uprn[c[0]] for c, _ in plausible]
    rooms = sorted(r.habitable_rooms for r in records if r.habitable_rooms is not None)
    bands = [r.current_band for r in records if r.current_band]
    n = len(records)
    street_match = EpcStreetMatch(
        candidate_count=n,
        habitable_rooms=rooms,
        max_habitable_rooms=rooms[-1] if rooms else None,
        current_bands=bands,
        reasoning=(
            f"{n} EPC-linked UPRN(s) within {GEO_WIDE_RADIUS_M:.0f}m of the pin, none "
            "individually confident enough to name a specific building - treating the "
            "pin as fuzzy, this is a distribution across all plausible candidates, not a "
            "specific-property match."
        ),
    )
    return GeoEpcMatch(
        street_match=street_match,
        # max, not plausible[0] (nearest-that-passed) - with band_ratios
        # given, the strongest aggregate member need not be the closest
        # one either, same reasoning as the precise tier's own argmax.
        p_identity=round(max(p for _, p in plausible), 4),
        candidate_count=len(candidates),
        nearest_distance_m=round(top_distance, 1),
        blind_spot_distance_m=_blind_spot(top_distance),
        reasoning=street_match.reasoning,
    )
