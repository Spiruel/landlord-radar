"""On-demand Street View & OpenRent frontage verification pipeline.

Designed as a surgical, high-precision verification stage (`Part A`) that runs
ONLY on high-priority flagged listings where building-level identity needs
100% confirmation (e.g. withheld door number in the OpenRent title, `geo_match_epc`
nearest-UPRN imputation with competing nearby non-EPC UPRNs, or `p_identity < 1.0`).

Two complementary signals are fused:
1. **Geometric & Reverse-Geocode Camera Ray Signal**:
   - Re-scrapes the OpenRent listing page `<div id="map">` for the landlord's
     saved Street View camera pose (`data-streetview-lat`, `data-streetview-lng`,
     `data-streetview-heading`, `data-streetview-pitch`).
   - Queries Google Maps' keyless `MapsJsInternalService/SingleImageSearch`
     endpoint to recover the primary Street View `panoid`, Google's reverse-
     geocoded building door number (`2 Ferndale Ave`, `94 Norwood Rd`, etc.),
     and the linked street panorama graph along the road.
   - Ray-casts the camera sightline in OSGB36 metres against all nearby UPRNs
     (both EPC-linked and non-EPC-linked) to catch cases where `geo_match_epc`
     jumped across the street to an EPC-holding house while the pin/camera
     points at an unlinked house directly in front of the camera.
2. **Local Vision Model Contrastive Frontage Signal (`LocalFrontageVisionModel`)**:
   - Stage 1 (`classify_exterior_photo`): Evaluates OpenRent gallery photos
     using a fast local multi-cue vision model (sky/daylight upper-frame
     chromaticity, CIE Lab masonry/brickwork distribution, rectilinear Sobel
     fenestration grid alignment, and OpenCV texture/edge structure) to detect
     whether the landlord uploaded an exterior house frontage photo vs only
     interior bedroom/bathroom/kitchen photos.
   - Stage 2 (`compare_frontage_with_contrast`): Walks down the street panorama
     chain (20m–65m away, ~3–8 houses down the street) to render contrasting
     house frontages as negative controls, then computes multi-scale frontage
     similarity combining Spatial-Pyramid CIE Lab facade colour, HOG/Sobel
     architectural fenestration structure, and OpenCV ORB + RANSAC homography
     inliers:
         margin = S(OpenRent_Exterior, SV_Target) - max_j S(OpenRent_Exterior, SV_Contrast_j)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import io
import json
import math
from pathlib import Path
import re
from typing import Any, Callable
import urllib.parse

from bs4 import BeautifulSoup
import cv2
import duckdb
import numpy as np
import pandas as pd
from PIL import Image
import requests

from landlord_radar.door_numbers import doors_near, ocr_available, pick_door, read_numbers
from landlord_radar.normalise import normalise_address
from landlord_radar.store import (
    list_pipeline_runs,
    property_rollup,
    upsert_streetview_verifications,
)
from landlord_radar.uprn import wgs84_to_osgb36


SINGLE_IMAGE_SEARCH_URL = (
    "https://maps.googleapis.com/$rpc/google.internal.maps.mapsjs.v1."
    "MapsJsInternalService/SingleImageSearch"
)
STREETVIEW_THUMBNAIL_URL = "https://streetviewpixels-pa.googleapis.com/v1/thumbnail"

_DOOR_NUM_RE = re.compile(r"^\s*(\d+[A-Za-z]?)\b")
_CLOSER_UPRN_EVIDENCE_RE = re.compile(
    r"closer than EPC-matched UPRN|nearest overall UPRN is ([0-9.]+)m", re.IGNORECASE
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OpenRentVisualProfile:
    """Scraped Street View camera pose and gallery URLs from an OpenRent page."""

    listing_id: str
    url: str
    map_lat: float | None
    map_lng: float | None
    sv_lat: float | None
    sv_lng: float | None
    sv_heading: float | None
    sv_pitch: float | None
    sv_zoom: float | None
    photo_urls: list[str] = field(default_factory=list)
    photo_captions: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class StreetViewNeighborPano:
    """One linked panorama step along the street from SingleImageSearch."""

    panoid: str
    lat: float
    lng: float
    distance_m: float
    bearing_from_target_deg: float


@dataclass(frozen=True)
class StreetViewPanoGraph:
    """Metadata and street-graph neighbors for a target Street View panorama."""

    panoid: str
    lat: float
    lng: float
    reverse_address: str | None
    reverse_locality: str | None
    inferred_door_number: int | None
    default_heading_deg: float | None
    neighbors: list[StreetViewNeighborPano] = field(default_factory=list)


@dataclass(frozen=True)
class RaycastUprnCandidate:
    """Geometric relation between the Street View camera ray and a UPRN."""

    uprn: str
    lat: float
    lng: float
    easting: float
    northing: float
    dist_from_pin_m: float
    forward_dist_m: float
    lateral_offset_m: float
    angle_diff_deg: float
    has_epc: bool
    epc_address: str | None = None
    epc_primary_number: int | None = None
    epc_rating: str | None = None


@dataclass(frozen=True)
class ExteriorPhotoScore:
    """Stage-1 local vision model classification for an OpenRent listing photo."""

    photo_url: str
    is_exterior: bool
    confidence: float
    sky_score: float
    masonry_score: float
    facade_grid_score: float
    ground_score: float
    caption_boost: float
    reason: str


@dataclass(frozen=True)
class FrontageSimilarityBreakdown:
    """Multi-branch local vision similarity between two building views."""

    total_similarity: float
    lab_pyramid_similarity: float
    fenestration_hog_similarity: float
    orb_ransac_similarity: float
    orb_inliers: int
    deep_embedding_similarity: float | None = None


@dataclass(frozen=True)
class ContrastHouseEvaluation:
    """Evaluation of a contrasting house further down the same street."""

    panoid: str
    lat: float
    lng: float
    distance_from_target_m: float
    camera_heading_deg: float
    reverse_address: str | None
    inferred_door_number: int | None
    similarity_to_target_sv: float
    similarity_to_openrent: float | None
    image_path: str | None = None


@dataclass(frozen=True)
class StreetViewVerificationResult:
    """Complete verification record for a high-priority listing."""

    listing_id: str
    status: str
    openrent_sv_lat: float | None
    openrent_sv_lng: float | None
    openrent_sv_heading: float | None
    openrent_sv_pitch: float | None
    panoid: str | None
    sv_reverse_address: str | None
    inferred_door_number: int | None
    ray_confirmed_uprn: str | None
    ray_lateral_offset_m: float | None
    ray_forward_dist_m: float | None
    has_exterior_photo: bool
    exterior_photo_url: str | None
    exterior_confidence: float | None
    target_similarity: float | None
    contrast_panoid: str | None
    contrast_address: str | None
    contrast_similarity: float | None
    contrast_margin: float | None
    p_identity_before: float
    p_identity_after: float
    evidence_summary: str
    match_source: str | None = None
    door_licensed: bool | None = None
    door_epc_bands: str | None = None
    # JSON from candidate_cluster_summary: vision probabilities over the candidate houses
    # and the best run of next-door houses.
    candidate_cluster: str | None = None
    target_sv_image_path: str | None = None
    contrast_sv_image_path: str | None = None
    openrent_ext_image_path: str | None = None

    def to_store_row(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("target_sv_image_path", None)
        d.pop("contrast_sv_image_path", None)
        d.pop("openrent_ext_image_path", None)
        return d


# ---------------------------------------------------------------------------
# Step 1: Gating Function (Only Verify When Needed for 100% Confirmation)
# ---------------------------------------------------------------------------


def needs_streetview_confirmation(
    *,
    p_joint: float,
    p_identity: float,
    severity: str,
    primary_number: int | None = None,
    has_closer_non_epc_uprn: bool = False,
    min_p_joint: float = 0.48,
) -> bool:
    """Return True ONLY when a listing is high-priority AND its building-level
    identity requires extra visual/spatial confirmation.

    Listings that already have an exact parsed door number (`p_identity >= 0.999`
    and no competing closer non-EPC UPRN) or low-priority review flags are
    skipped to conserve scraping and vision compute.
    """
    is_high_priority = (p_joint >= min_p_joint) or (severity == "strong")
    if not is_high_priority:
        return False

    needs_disambiguation = (
        (p_identity < 0.999)
        or (primary_number is None)
        or has_closer_non_epc_uprn
    )
    return bool(needs_disambiguation)


# ---------------------------------------------------------------------------
# Step 2: OpenRent Listing Page Visual & Street View Pose Scraper
# ---------------------------------------------------------------------------


def parse_openrent_visual_profile_html(
    html: str,
    *,
    listing_id: str,
    url: str = "",
) -> OpenRentVisualProfile:
    """Extract `<div id="map">` Street View attributes and gallery image URLs
    from an OpenRent listing HTML document.
    """
    soup = BeautifulSoup(html, "html.parser")
    map_div = soup.find("div", id="map")

    def _float_attr(el: Any, attr: str) -> float | None:
        if el is None:
            return None
        raw = el.get(attr)
        if raw is None or str(raw).strip() == "":
            return None
        try:
            return float(str(raw).strip())
        except ValueError:
            return None

    map_lat = _float_attr(map_div, "data-lat")
    map_lng = _float_attr(map_div, "data-lng")
    sv_lat = _float_attr(map_div, "data-streetview-lat") or map_lat
    sv_lng = _float_attr(map_div, "data-streetview-lng") or map_lng
    sv_heading = _float_attr(map_div, "data-streetview-heading")
    sv_pitch = _float_attr(map_div, "data-streetview-pitch")
    sv_zoom = _float_attr(map_div, "data-streetview-zoom")

    photo_urls: list[str] = []
    photo_captions: list[str] = []
    seen_urls: set[str] = set()

    # Primary: high-res lightbox links (`a.lightbox_item`)
    for a_tag in soup.select("a.lightbox_item[href]"):
        href = str(a_tag.get("href") or "").strip()
        if not href or "imagescdn.openrent.co.uk/listings/" not in href:
            continue
        norm_url = ("https:" + href) if href.startswith("//") else href
        if norm_url not in seen_urls:
            seen_urls.add(norm_url)
            photo_urls.append(norm_url)
            img = a_tag.find("img")
            alt = str(img.get("alt") or a_tag.get("title") or "").strip() if img else ""
            photo_captions.append(alt)

    # Fallback: `img[src*="imagescdn.openrent.co.uk/listings/"]`
    if not photo_urls:
        for img_tag in soup.select('img[src*="imagescdn.openrent.co.uk/listings/"]'):
            src = str(img_tag.get("src") or "").strip()
            if not src:
                continue
            norm_url = ("https:" + src) if src.startswith("//") else src
            norm_url = norm_url.replace("_thumb.jpg", ".jpg")
            if norm_url not in seen_urls:
                seen_urls.add(norm_url)
                photo_urls.append(norm_url)
                photo_captions.append(str(img_tag.get("alt") or "").strip())

    return OpenRentVisualProfile(
        listing_id=listing_id,
        url=url,
        map_lat=map_lat,
        map_lng=map_lng,
        sv_lat=sv_lat,
        sv_lng=sv_lng,
        sv_heading=sv_heading,
        sv_pitch=sv_pitch if sv_pitch is not None else 0.0,
        sv_zoom=sv_zoom if sv_zoom is not None else 1.0,
        photo_urls=photo_urls,
        photo_captions=photo_captions,
    )


def fetch_openrent_visual_profile(
    listing_id: str,
    url: str | None = None,
    *,
    client: requests.Session | None = None,
) -> OpenRentVisualProfile:
    """Fetch the live OpenRent listing page and parse its Street View camera
    pose and gallery photo URLs.
    """
    num_id = listing_id.replace("openrent-", "")
    target_url = url or f"https://www.openrent.co.uk/{num_id}"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml",
    }
    own_client = client is None
    http = client or requests.Session()
    try:
        resp = http.get(target_url, headers=headers, timeout=20.0)
        resp.raise_for_status()
        return parse_openrent_visual_profile_html(
            resp.text, listing_id=listing_id, url=str(resp.url)
        )
    finally:
        if own_client:
            http.close()


# ---------------------------------------------------------------------------
# Step 3: Keyless Google Street View Panorama Graph & Perspective Renderer
# ---------------------------------------------------------------------------


def _haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r_earth = 6371000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_earth * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _compass_bearing_deg(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dl = math.radians(lng2 - lng1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _angular_diff_deg(a: float, b: float) -> float:
    diff = abs((a - b) % 360.0)
    return 360.0 - diff if diff > 180.0 else diff


def _extract_door_number(address_str: str | None) -> int | None:
    if not address_str:
        return None
    m = _DOOR_NUM_RE.match(address_str.strip())
    if not m:
        return None
    digits = re.sub(r"[^0-9]", "", m.group(1))
    return int(digits) if digits else None


def parse_single_image_search_response(
    payload: list[Any],
    *,
    query_lat: float,
    query_lng: float,
) -> StreetViewPanoGraph | None:
    """Parse the protobuf-JSON array returned by Google Maps'
    `MapsJsInternalService/SingleImageSearch` endpoint.
    """
    if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
        return None
    try:
        pano_block = payload[1]
        panoid = str(pano_block[1][1])
    except (IndexError, TypeError, KeyError):
        return None

    if not panoid:
        return None

    # Reverse-geocoded street address (e.g. [['2 Ferndale Ave', 'en'], ['London, England', 'en']])
    reverse_address: str | None = None
    reverse_locality: str | None = None
    try:
        addr_block = pano_block[3][2]
        if isinstance(addr_block, list) and len(addr_block) >= 1:
            if isinstance(addr_block[0], list) and addr_block[0]:
                reverse_address = str(addr_block[0][0])
            if len(addr_block) >= 2 and isinstance(addr_block[1], list) and addr_block[1]:
                reverse_locality = str(addr_block[1][0])
    except (IndexError, TypeError):
        pass

    # Exact panorama camera coordinates
    pano_lat = query_lat
    pano_lng = query_lng
    try:
        loc_block = pano_block[5][0][1][0]
        if isinstance(loc_block, list) and len(loc_block) >= 4:
            pano_lat = float(loc_block[2])
            pano_lng = float(loc_block[3])
    except (IndexError, TypeError, ValueError):
        pass

    # Default heading toward query point
    default_heading: float | None = None
    try:
        if len(payload) > 2 and isinstance(payload[2], list) and payload[2]:
            default_heading = float(payload[2][0])
    except (IndexError, TypeError, ValueError):
        default_heading = _compass_bearing_deg(pano_lat, pano_lng, query_lat, query_lng)

    # Linked neighbor panoramas along the street (`payload[4][0][3][0]` or `pano_block[5][0][3][0]`)
    raw_neighbors: list[Any] = []
    for candidate_path in (
        lambda p: p[4][0][3][0],
        lambda p: p[1][5][0][3][0],
    ):
        try:
            cand = candidate_path(payload)
            if isinstance(cand, list) and cand:
                raw_neighbors = cand
                break
        except (IndexError, TypeError):
            continue

    neighbors: list[StreetViewNeighborPano] = []
    seen_panoids = {panoid}
    for item in raw_neighbors:
        try:
            n_panoid = str(item[0][1])
            if not n_panoid or n_panoid in seen_panoids:
                continue
            n_coords = item[2][0] if (len(item) > 2 and item[2]) else item[1][0]
            n_lat = float(n_coords[2])
            n_lng = float(n_coords[3])
            dist_m = _haversine_m(pano_lat, pano_lng, n_lat, n_lng)
            if dist_m < 1.0:
                continue
            bearing = _compass_bearing_deg(pano_lat, pano_lng, n_lat, n_lng)
            seen_panoids.add(n_panoid)
            neighbors.append(
                StreetViewNeighborPano(
                    panoid=n_panoid,
                    lat=n_lat,
                    lng=n_lng,
                    distance_m=round(dist_m, 2),
                    bearing_from_target_deg=round(bearing, 2),
                )
            )
        except (IndexError, TypeError, ValueError):
            continue

    neighbors.sort(key=lambda n: n.distance_m)
    return StreetViewPanoGraph(
        panoid=panoid,
        lat=pano_lat,
        lng=pano_lng,
        reverse_address=reverse_address,
        reverse_locality=reverse_locality,
        inferred_door_number=_extract_door_number(reverse_address),
        default_heading_deg=default_heading,
        neighbors=neighbors,
    )


def find_road_perpendicular_headings(
    pano_graph: StreetViewPanoGraph,
) -> tuple[float, float]:
    """Calculate the two perpendicular compass headings looking away from the road
    (Side A and Side B, +/- 90 deg from road axis), derived from neighboring
    panoramas along the street.
    """
    valid_neighbors = [
        (n.distance_m, n.bearing_from_target_deg)
        for n in pano_graph.neighbors
        if 4.0 <= n.distance_m <= 55.0
    ]
    if valid_neighbors:
        # Circular mean of doubled angles to find the undirected street line axis
        X = sum(math.cos(math.radians(2.0 * b)) / max(1.0, d) for d, b in valid_neighbors)
        Y = sum(math.sin(math.radians(2.0 * b)) / max(1.0, d) for d, b in valid_neighbors)
        phi = (math.degrees(math.atan2(Y, X)) + 360.0) % 360.0
        road_axis = (phi / 2.0) % 180.0
    elif pano_graph.default_heading_deg is not None:
        road_axis = pano_graph.default_heading_deg % 180.0
    else:
        road_axis = 0.0

    side_a = (road_axis - 90.0) % 360.0
    side_b = (road_axis + 90.0) % 360.0
    return side_a, side_b


def fetch_streetview_pano_graph(
    lat: float,
    lng: float,
    *,
    radius_m: float = 20.0,
    client: requests.Session | None = None,
) -> StreetViewPanoGraph | None:
    """Query Google's keyless `MapsJsInternalService/SingleImageSearch` RPC
    around `(lat, lng)` and return the parsed `StreetViewPanoGraph`.
    Tries a tight `20m` radius first so the closest street panorama to the
    target building pin is selected, falling back to `55m` if needed.
    """
    headers = {
        "Content-Type": "application/json+protobuf",
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Chrome/128.0.0.0",
    }
    own_client = client is None
    http = client or requests.Session()
    radii = [float(radius_m)] if radius_m > 25.0 else [float(radius_m), 55.0]
    try:
        for r_try in radii:
            req_body = json.dumps(
                [["apiv3"], [[None, None, float(lat), float(lng)], r_try], None, [[1, 2, 3, 4, 8, 6]]]
            )
            resp = http.post(SINGLE_IMAGE_SEARCH_URL, data=req_body, headers=headers, timeout=15.0)
            if resp.status_code != 200:
                continue
            payload = json.loads(resp.text)
            parsed = parse_single_image_search_response(payload, query_lat=lat, query_lng=lng)
            if parsed is not None:
                return parsed
        return None
    except Exception:
        return None
    finally:
        if own_client:
            http.close()


def build_streetview_thumbnail_url(
    panoid: str,
    *,
    heading_deg: float,
    pitch_deg: float = 0.0,
    fov_deg: float = 75.0,
    width: int = 1024,
    height: int = 768,
) -> str:
    """Construct the keyless `streetviewpixels-pa.googleapis.com/v1/thumbnail` URL."""
    params = {
        "panoid": panoid,
        "cb_client": "maps_sv.tactile.gps",
        "w": str(width),
        "h": str(height),
        "yaw": f"{heading_deg % 360.0:.2f}",
        "pitch": f"{pitch_deg:.2f}",
        "thumbfov": str(int(round(fov_deg))),
    }
    return f"{STREETVIEW_THUMBNAIL_URL}?{urllib.parse.urlencode(params)}"


def is_valid_non_blank_image(image: Image.Image | None) -> tuple[bool, str]:
    """Check whether a candidate photo or Street View image is valid and non-blank.

    Rejects:
    1. None, empty, or degenerate images (<64x64).
    2. Solid uniform grey/black/white frames (e.g. Google Street View missing-tile
       placeholder where standard deviation of pixel values is < 10.0).
    3. Low-texture/flat blurry frames where Laplacian variance is < 5.0.
    """
    if image is None:
        return False, "Image is None"
    try:
        arr = np.asarray(image.convert("RGB"))
    except Exception as exc:
        return False, f"Failed to convert image to RGB: {exc}"
    if arr.ndim != 3 or arr.shape[0] < 64 or arr.shape[1] < 64:
        return False, f"Image dimensions too small ({arr.shape[1]}x{arr.shape[0]} < 64x64)"
    std = float(arr.std())
    if std < 10.0:
        return False, f"Standard deviation too low ({std:.2f} < 10.0) — solid/blank frame"
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap_var < 5.0:
        return False, f"Laplacian variance too low ({lap_var:.2f} < 5.0) — flat/textureless frame"
    return True, f"Valid non-blank image (std={std:.1f}, lap_var={lap_var:.1f})"


def fetch_streetview_perspective(
    panoid: str,
    *,
    heading_deg: float,
    pitch_deg: float = 0.0,
    fov_deg: float = 75.0,
    width: int = 1024,
    height: int = 768,
    save_path: Path | None = None,
    client: requests.Session | None = None,
    force_refresh: bool = False,
) -> Image.Image | None:
    """Fetch a perspective-projected JPEG of `panoid` at `(heading_deg, pitch_deg)`
    and verify it is a valid non-blank image.
    """
    if not force_refresh and save_path is not None and save_path.exists() and save_path.stat().st_size > 1024:
        try:
            cached_img = Image.open(save_path).convert("RGB")
            valid, _ = is_valid_non_blank_image(cached_img)
            if valid:
                return cached_img
        except Exception:
            pass

    url = build_streetview_thumbnail_url(
        panoid,
        heading_deg=heading_deg,
        pitch_deg=pitch_deg,
        fov_deg=fov_deg,
        width=width,
        height=height,
    )
    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
        "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
    }
    own_client = client is None
    http = client or requests.Session()
    try:
        resp = http.get(url, headers=headers, timeout=15.0)
        if resp.status_code != 200 or len(resp.content) < 1024:
            return None
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        valid, _reason = is_valid_non_blank_image(img)
        if not valid:
            return None
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.write_bytes(resp.content)
        return img
    except Exception:
        return None
    finally:
        if own_client:
            http.close()


# ---------------------------------------------------------------------------
# Step 4: OSGB36 Camera Sightline Ray-Casting Against All Nearby UPRNs
# ---------------------------------------------------------------------------


def raycast_uprn_candidates(
    conn: duckdb.DuckDBPyConnection,
    *,
    sv_lat: float,
    sv_lng: float,
    sv_heading_deg: float,
    pin_lat: float | None = None,
    pin_lng: float | None = None,
    search_radius_m: float = 55.0,
) -> list[RaycastUprnCandidate]:
    """Project the Street View camera `(sv_lat, sv_lng)` and compass bearing
    `sv_heading_deg` into OSGB36 metres and evaluate all nearby UPRNs (both
    EPC-linked and non-EPC-linked).

    Returns candidates sorted by how closely they sit on the forward camera ray
    and near the OpenRent pin.
    """
    cam_e, cam_n = wgs84_to_osgb36(np.array([sv_lat]), np.array([sv_lng]))
    cam_x = float(cam_e[0])
    cam_y = float(cam_n[0])

    if pin_lat is not None and pin_lng is not None:
        pin_e, pin_n = wgs84_to_osgb36(np.array([pin_lat]), np.array([pin_lng]))
        pin_x, pin_y = float(pin_e[0]), float(pin_n[0])
    else:
        pin_x, pin_y = cam_x, cam_y

    # Unit vector in OSGB36 (East = sin(theta), North = cos(theta))
    rad = math.radians(sv_heading_deg % 360.0)
    ux = math.sin(rad)
    uy = math.cos(rad)

    df = conn.execute(
        """
        WITH nearby_uprns AS (
            SELECT u.uprn,
                   u.lat,
                   u.lng,
                   u.easting,
                   u.northing
            FROM uprn_points u
            WHERE u.easting BETWEEN ? AND ?
              AND u.northing BETWEEN ? AND ?
        ),
        latest_epc AS (
            SELECT e.uprn,
                   max_by(e.address_raw, coalesce(e.lodgement_date, DATE '1970-01-01')) AS epc_address,
                   max_by(e.primary_number, coalesce(e.lodgement_date, DATE '1970-01-01')) AS epc_primary_number,
                   max_by(e.current_band, coalesce(e.lodgement_date, DATE '1970-01-01')) AS epc_rating
            FROM epc_records e
            INNER JOIN nearby_uprns n ON e.uprn = n.uprn
            GROUP BY e.uprn
        )
        SELECT n.uprn,
               n.lat,
               n.lng,
               n.easting,
               n.northing,
               e.epc_address,
               e.epc_primary_number,
               e.epc_rating
        FROM nearby_uprns n
        LEFT JOIN latest_epc e ON n.uprn = e.uprn
        """,
        [
            cam_x - search_radius_m,
            cam_x + search_radius_m,
            cam_y - search_radius_m,
            cam_y + search_radius_m,
        ],
    ).fetchdf()

    candidates: list[RaycastUprnCandidate] = []
    for r in df.to_dict("records"):
        ex = float(r["easting"])
        ey = float(r["northing"])
        dx = ex - cam_x
        dy = ey - cam_y
        dist_cam = math.hypot(dx, dy)
        if dist_cam > search_radius_m:
            continue

        dist_pin = math.hypot(ex - pin_x, ey - pin_y)
        forward_m = dx * ux + dy * uy
        lateral_m = abs(dx * uy - dy * ux)
        bearing_to_uprn = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
        angle_diff = _angular_diff_deg(sv_heading_deg, bearing_to_uprn)

        has_epc = pd.notna(r.get("epc_address")) and bool(str(r.get("epc_address") or "").strip())
        p_num = int(r["epc_primary_number"]) if pd.notna(r.get("epc_primary_number")) else None

        candidates.append(
            RaycastUprnCandidate(
                uprn=str(r["uprn"]),
                lat=float(r["lat"]),
                lng=float(r["lng"]),
                easting=ex,
                northing=ey,
                dist_from_pin_m=round(dist_pin, 2),
                forward_dist_m=round(forward_m, 2),
                lateral_offset_m=round(lateral_m, 2),
                angle_diff_deg=round(angle_diff, 2),
                has_epc=has_epc,
                epc_address=str(r["epc_address"]) if has_epc else None,
                epc_primary_number=p_num,
                epc_rating=str(r["epc_rating"]) if pd.notna(r.get("epc_rating")) else None,
            )
        )

    # Sort candidates that lie in the forward cone (forward_dist_m > 1.5m and angle_diff <= 55 deg)
    # ahead of behind-camera UPRNs, ranked by combined lateral offset + distance to pin.
    def _rank_key(c: RaycastUprnCandidate) -> tuple[int, float]:
        in_cone = 0 if (1.5 <= c.forward_dist_m <= 38.0 and c.angle_diff_deg <= 50.0) else 1
        score = c.lateral_offset_m * 1.4 + c.dist_from_pin_m * 0.8 + max(0.0, c.forward_dist_m - 12.0) * 0.25
        return (in_cone, score)

    candidates.sort(key=_rank_key)
    return candidates


def select_facade_heading(
    conn: duckdb.DuckDBPyConnection,
    pano_graph: StreetViewPanoGraph,
    pin_lat: float,
    pin_lng: float,
    profile_sv_heading: float | None = None,
    profile_sv_lat: float | None = None,
    profile_sv_lng: float | None = None,
) -> tuple[float, RaycastUprnCandidate | None, list[RaycastUprnCandidate]]:
    """Determine the optimal camera heading facing the target house.

    Instead of assuming camera heading from vehicle driving direction or coarse pin,
    computes the road perpendiculars looking away from the road (Side A and Side B)
    and checks both sides of the street to find which side faces the target house.
    """
    cam_lat = profile_sv_lat if profile_sv_lat is not None else pano_graph.lat
    cam_lng = profile_sv_lng if profile_sv_lng is not None else pano_graph.lng

    side_a, side_b = find_road_perpendicular_headings(pano_graph)

    candidates = [side_a, side_b]
    if profile_sv_heading is not None:
        candidates.append((profile_sv_heading + 360.0) % 360.0)

    pin_bearing = _compass_bearing_deg(cam_lat, cam_lng, pin_lat, pin_lng)

    def _evaluate(h: float) -> tuple[float, RaycastUprnCandidate | None, list[RaycastUprnCandidate]]:
        cands = raycast_uprn_candidates(
            conn,
            sv_lat=cam_lat,
            sv_lng=cam_lng,
            sv_heading_deg=h,
            pin_lat=pin_lat,
            pin_lng=pin_lng,
        )
        if not cands:
            if profile_sv_heading is not None and _angular_diff_deg(h, profile_sv_heading) <= 1.0:
                return 8900.0, None, []
            return 9000.0 + _angular_diff_deg(h, pin_bearing), None, []
        top = cands[0]
        in_cone = (1.5 <= top.forward_dist_m <= 40.0 and top.angle_diff_deg <= 48.0)
        cone_penalty = 0.0 if in_cone else 1000.0
        pin_penalty = top.dist_from_pin_m * 2.0
        lat_penalty = top.lateral_offset_m * 1.5
        setback_penalty = max(0.0, top.forward_dist_m - 12.0) * 0.3
        pref_bonus = 0.0
        if profile_sv_heading is not None and abs((h - profile_sv_heading + 180.0) % 360.0 - 180.0) <= 15.0:
            pref_bonus -= 15.0
        if pano_graph.inferred_door_number is not None and top.epc_primary_number is not None:
            if top.epc_primary_number == pano_graph.inferred_door_number:
                pref_bonus -= 5.0
            elif (top.epc_primary_number % 2) == (pano_graph.inferred_door_number % 2):
                pref_bonus -= 3.0
        elif top.has_epc:
            pref_bonus -= 2.0
        score = cone_penalty + pin_penalty + lat_penalty + setback_penalty + pref_bonus
        return score, top, cands

    scored = []
    for h in candidates:
        sc, top, cands = _evaluate(h)
        scored.append((sc, h, top, cands))
    scored.sort(key=lambda x: x[0])
    best_score, best_h, best_top, best_cands = scored[0]
    return best_h, best_top, best_cands


# ---------------------------------------------------------------------------
_DINOV2_MODEL = None
_DINOV2_PROCESSOR = None
_CLIP_MODEL = None
_CLIP_PROCESSOR = None


def get_huggingface_dinov2_model(model_name: str = "facebook/dinov2-small"):
    """Lazy-load and cache the Hugging Face DINOv2 vision transformer on CPU."""
    global _DINOV2_MODEL, _DINOV2_PROCESSOR
    if _DINOV2_MODEL is None:
        try:
            from transformers import AutoImageProcessor, AutoModel

            _DINOV2_PROCESSOR = AutoImageProcessor.from_pretrained(model_name)
            _DINOV2_MODEL = AutoModel.from_pretrained(model_name)
            _DINOV2_MODEL.eval()
        except Exception:
            return None, None
    return _DINOV2_MODEL, _DINOV2_PROCESSOR


def compute_huggingface_dinov2_embedding(image: Image.Image) -> np.ndarray | None:
    """Extract a 384-dimensional normalized CLS embedding from Hugging Face DINOv2."""
    model, processor = get_huggingface_dinov2_model()
    if model is None or processor is None:
        return None
    try:
        import torch

        inputs = processor(images=image.convert("RGB"), return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
            cls_token = outputs.last_hidden_state[:, 0, :]
            norm = cls_token.norm(dim=-1, keepdim=True)
            norm_token = cls_token / torch.clamp(norm, min=1e-8)
            return norm_token.cpu().numpy().ravel()
    except Exception:
        return None


def get_huggingface_clip_model(model_name: str = "openai/clip-vit-base-patch32"):
    """Lazy-load and cache the Hugging Face CLIP multi-modal vision model on CPU."""
    global _CLIP_MODEL, _CLIP_PROCESSOR
    if _CLIP_MODEL is None:
        try:
            from transformers import CLIPModel, CLIPProcessor

            _CLIP_PROCESSOR = CLIPProcessor.from_pretrained(model_name)
            _CLIP_MODEL = CLIPModel.from_pretrained(model_name)
            _CLIP_MODEL.eval()
        except Exception:
            return None, None
    return _CLIP_MODEL, _CLIP_PROCESSOR


def classify_exterior_photo_huggingface(
    image: Image.Image,
    *,
    photo_url: str = "",
    caption: str = "",
) -> tuple[float, str] | None:
    """Classify front streetview frontage vs back garden/rear vs interior using Hugging Face CLIP.

    Returns `(exterior_frontage_probability, explanation_reason)` or None if model unavailable.
    """
    model, processor = get_huggingface_clip_model()
    if model is None or processor is None:
        return None
    try:
        import torch

        prompts = [
            # Front exterior (0..3)
            "a photo of the front exterior facade of a house or building from the street",
            "an outdoor street view of a terraced, semi-detached, or detached house exterior with a front door, windows, or driveway",
            "an exterior photo of a residential house and its roof from outside",
            # Rear garden / patio / alley (3..6)
            "a photo of a back garden, lawn, or backyard behind a house",
            "a photo of a back patio or decking with garden furniture behind a house",
            "a photo of a narrow side alleyway or passage beside a house",
            # Interior rooms (6..9)
            "a photo of an indoor room inside a house such as a bedroom, living room, hallway, or dining room",
            "a photo of an indoor kitchen with cabinets, worktops, oven, or sink",
            "a photo of an indoor bathroom with a toilet, sink, shower, or bathtub",
            # Graphics / floorplans / EPC charts (9..12)
            "a floorplan diagram or map",
            "an energy performance certificate chart with coloured rating bars",
            "a document, chart, logo, or graphic with text",
        ]
        class_slices = [(0, 3), (3, 6), (6, 9), (9, 12)]
        inputs = processor(text=prompts, images=image.convert("RGB"), return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits_per_image[0]
            # Take the max logit per class before softmax so multiple phrasings do not inflate any class prior.
            class_logits = torch.stack([logits[s:e].max() for s, e in class_slices])
            probs = class_logits.softmax(dim=-1).cpu().numpy()
            front_prob = float(probs[0])
            rear_or_garden_prob = float(probs[1])
            interior_prob = float(probs[2])
            graphic_prob = float(probs[3])

            if graphic_prob > front_prob and graphic_prob >= max(rear_or_garden_prob, interior_prob):
                reason = f"HF CLIP zero-shot: rejected plan/chart/graphic (graphic={graphic_prob:.1%}, front={front_prob:.1%})"
                front_prob = min(front_prob, 0.05)
            elif rear_or_garden_prob > front_prob and rear_or_garden_prob >= interior_prob:
                reason = (
                    f"HF CLIP zero-shot: rejected back garden/rear photo "
                    f"(garden={rear_or_garden_prob:.1%}, front={front_prob:.1%}, interior={interior_prob:.1%})"
                )
                # Suppress front_prob so rear garden/alleyway photos are never selected as street frontage
                front_prob = min(front_prob, 0.15)
            elif interior_prob > front_prob:
                reason = (
                    f"HF CLIP zero-shot: interior={interior_prob:.1%}, front={front_prob:.1%}"
                )
            else:
                reason = (
                    f"HF CLIP zero-shot: front_frontage={front_prob:.1%}, "
                    f"garden={rear_or_garden_prob:.1%}, interior={interior_prob:.1%}"
                )
            return front_prob, reason
    except Exception:
        return None


class LocalFrontageVisionModel:
    """Two-stage local computer vision model for OpenRent vs Street View
    building frontage verification.

    Combines Hugging Face vision transformers on CPU with OpenCV spatial geometry:
    - **Stage 1 (`classify_exterior_photo`)**: Distinguishes genuine exterior
      building frontages from interior bedroom/kitchen/bathroom photos using
      zero-shot Hugging Face CLIP (`openai/clip-vit-base-patch32`) blended with
      spatial color and fenestration cues.
    - **Stage 2 (`compare_frontages`)**: Computes calibrated structural,
      chromatic, and geometric frontage similarity in `[0, 1]` between two
      building images by combining:
      1. **Hugging Face DINOv2 (`facebook/dinov2-small`) Self-Supervised Vision Transformer**:
         extracts deep dense structural facade embeddings invariant to lighting.
      2. **Spatial-Pyramid CIE Lab Chromatic Descriptor (`4x4` facade grid)**:
         captures brick/render colour palette across upper/lower storeys.
      3. **Architectural Fenestration HOG Descriptor (`4x4` 8-bin Sobel
         orientation pyramid)**: captures window layout, bay window geometry,
         roof pitch, and porch structure invariant to weather/cloud lighting.
      4. **OpenCV ORB Local Keypoint + RANSAC Homography Inliers**: verifies
         geometric point-to-point correspondence on the facade.
    """

    def __init__(
        self,
        *,
        embedding_fn: Callable[[Image.Image], np.ndarray] | None = None,
        use_huggingface: bool = True,
        exterior_threshold: float = 0.52,
        remove_sky: bool = False,
    ) -> None:
        # Cut the mostly-sky rows off both photos before comparing them (landlord_radar.sky),
        # so two skies don't count as a likeness between two houses.
        self.remove_sky = remove_sky
        self._sky_cache: dict[int, tuple[Image.Image, Image.Image]] = {}
        if embedding_fn is not None:
            self.embedding_fn = embedding_fn
        elif use_huggingface:
            self.embedding_fn = compute_huggingface_dinov2_embedding
        else:
            self.embedding_fn = None
        self.use_huggingface = use_huggingface
        self.exterior_threshold = exterior_threshold
        self._orb = cv2.ORB_create(nfeatures=600, scaleFactor=1.2, nlevels=8)

    def classify_exterior_photo(
        self,
        image: Image.Image,
        *,
        photo_url: str = "",
        caption: str = "",
    ) -> ExteriorPhotoScore:
        """Score whether an OpenRent gallery photo shows the exterior frontage
        of a house rather than an indoor room.
        """
        valid, non_blank_reason = is_valid_non_blank_image(image)
        if not valid:
            return ExteriorPhotoScore(
                photo_url=photo_url,
                is_exterior=False,
                confidence=0.0,
                sky_score=0.0,
                masonry_score=0.0,
                facade_grid_score=0.0,
                ground_score=0.0,
                caption_boost=0.0,
                reason=f"Rejected: {non_blank_reason}",
            )

        rgb = np.asarray(image.convert("RGB").resize((384, 288), Image.Resampling.BILINEAR), dtype=np.uint8)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

        h_px, w_px = gray.shape
        top_band = rgb[: int(h_px * 0.32), :, :].astype(np.float32)
        mid_band_lab = lab[int(h_px * 0.22) : int(h_px * 0.80), :, :]
        bot_band_hsv = hsv[int(h_px * 0.72) :, :, :]

        # 1. Sky / outdoor daylight in upper third:
        # Outdoor sky is either high-luminance overcast white/grey with low warm-yellow
        # indoor tungsten cast, or blue-cyan (`B > R + 12` and `B > 135`).
        r_top, g_top, b_top = top_band[:, :, 0], top_band[:, :, 1], top_band[:, :, 2]
        blue_sky_mask = (b_top > r_top + 12.0) & (b_top >= 125.0) & (g_top >= 110.0)
        overcast_sky_mask = (
            (b_top >= 185.0)
            & (r_top >= 180.0)
            & (np.abs(b_top - r_top) <= 18.0)
            & (b_top >= r_top - 4.0)  # Rejects warm yellow indoor ceilings (R >> B)
        )
        # Penalize warm indoor ceiling/wall tones in top third (`R > B + 18` at mid luminance)
        warm_indoor_ceiling = np.mean((r_top > b_top + 18.0) & (b_top < 190.0))
        raw_sky = float(np.mean(blue_sky_mask) * 1.35 + np.mean(overcast_sky_mask) * 0.85)
        sky_score = float(np.clip(raw_sky - warm_indoor_ceiling * 0.55, 0.0, 1.0))

        # 2. Masonry / brick / exterior render + slate distribution in middle band:
        # UK brick has warm terracotta Lab `a > 134, b > 134` with high micro-texture;
        # exterior render/pebbledash/slate sits paired with high high-frequency gradient.
        l_mid = mid_band_lab[:, :, 0]
        a_mid = mid_band_lab[:, :, 1]
        b_mid = mid_band_lab[:, :, 2]
        laplacian_var = float(cv2.Laplacian(gray[int(h_px * 0.22) : int(h_px * 0.80), :], cv2.CV_32F).var())
        texture_factor = float(np.clip(laplacian_var / 650.0, 0.0, 1.0))
        brick_mask = (a_mid >= 134.0) & (b_mid >= 132.0) & (l_mid >= 55.0) & (l_mid <= 195.0)
        slate_mask = (np.abs(a_mid - 128.0) <= 6.0) & (np.abs(b_mid - 128.0) <= 8.0) & (l_mid >= 60.0) & (l_mid <= 165.0)
        masonry_score = float(
            np.clip((np.mean(brick_mask) * 1.4 + np.mean(slate_mask) * 0.45) * (0.45 + 0.55 * texture_factor), 0.0, 1.0)
        )

        # 3. Rectilinear architectural fenestration grid (Sobel horizontal + vertical dominance
        # combined with dense multi-window repetition):
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        strong_edges = mag > max(35.0, float(np.percentile(mag, 75)))
        edge_density = float(np.mean(mag > 45.0))
        if np.any(strong_edges):
            angles = (np.degrees(np.arctan2(np.abs(gy[strong_edges]), np.abs(gx[strong_edges]))))
            axis_aligned = np.mean((angles <= 14.0) | (angles >= 76.0))
        else:
            axis_aligned = 0.0
        facade_grid_score = float(np.clip(axis_aligned * min(1.0, edge_density * 3.2), 0.0, 1.0))

        # 4. Outdoor ground-plane cues (tarmac/pavement neutral dark grey or green hedge/grass):
        h_bot, s_bot, v_bot = bot_band_hsv[:, :, 0], bot_band_hsv[:, :, 1], bot_band_hsv[:, :, 2]
        foliage_mask = (h_bot >= 32.0) & (h_bot <= 92.0) & (s_bot >= 45.0) & (v_bot >= 35.0)
        tarmac_mask = (s_bot <= 38.0) & (v_bot >= 40.0) & (v_bot <= 145.0)
        foliage_fraction = float(np.mean(foliage_mask))
        tarmac_fraction = float(np.mean(tarmac_mask))
        if foliage_fraction > 0.40 and tarmac_fraction < 0.12:
            ground_score = 0.12  # Penalize expansive grass lawns indicating a back garden rather than street frontage
        else:
            ground_score = float(np.clip(foliage_fraction * 0.7 + tarmac_fraction * 1.1, 0.0, 1.0))

        # 5. Caption keyword boost/penalty if OpenRent caption includes explicit hints
        cap_lower = caption.lower()
        caption_boost = 0.0
        if any(w in cap_lower for w in ("front", "street", "facade", "frontage", "exterior front")):
            caption_boost = 0.22
        elif any(
            w in cap_lower
            for w in ("garden", "back garden", "rear", "patio", "yard", "back yard", "lawn", "shed", "decking")
        ):
            caption_boost = -0.35
        elif any(
            w in cap_lower
            for w in ("bedroom", "room ", "kitchen", "bathroom", "shower", "toilet", "en-suite", "ensuite", "lounge")
        ):
            caption_boost = -0.25

        confidence = float(
            np.clip(
                0.38 * sky_score
                + 0.26 * masonry_score
                + 0.20 * facade_grid_score
                + 0.16 * ground_score
                + caption_boost,
                0.0,
                1.0,
            )
        )
        # Require genuine sky/outdoor evidence or strong masonry+ground unless caption explicitly says exterior
        if sky_score < 0.12 and ground_score < 0.25 and caption_boost <= 0.0:
            confidence = min(confidence, 0.42)

        reason = (
            f"sky={sky_score:.2f}, masonry={masonry_score:.2f}, "
            f"grid={facade_grid_score:.2f}, ground={ground_score:.2f}"
        )

        if getattr(self, "use_huggingface", True):
            hf_res = classify_exterior_photo_huggingface(image, photo_url=photo_url, caption=caption)
            if hf_res is not None:
                hf_prob, hf_reason = hf_res
                # Blend deep vision-language zero-shot score (60%) with spatial CV cues (40%)
                confidence = float(np.clip(0.60 * hf_prob + 0.40 * confidence, 0.0, 1.0))
                reason = f"{hf_reason}; cv=({reason})"

        is_exterior = bool(confidence >= self.exterior_threshold)
        return ExteriorPhotoScore(
            photo_url=photo_url,
            is_exterior=is_exterior,
            confidence=round(confidence, 4),
            sky_score=round(sky_score, 4),
            masonry_score=round(masonry_score, 4),
            facade_grid_score=round(facade_grid_score, 4),
            ground_score=round(ground_score, 4),
            caption_boost=round(caption_boost, 4),
            reason=reason,
        )

    def _below_sky(self, image: Image.Image) -> Image.Image:
        """The photo below its sky, cached per image object (one advert is compared with many houses)."""
        hit = self._sky_cache.get(id(image))
        if hit is not None and hit[0] is image:
            return hit[1]
        from landlord_radar.sky import crop_below_sky

        out = crop_below_sky(image)
        if len(self._sky_cache) > 64:
            self._sky_cache.clear()
        self._sky_cache[id(image)] = (image, out)
        return out

    def _extract_facade_roi(self, image: Image.Image) -> np.ndarray:
        """Crop the central building facade band (removing extreme upper sky and
        lower car-bonnet/road foreground) and resize to `384x288` RGB.
        """
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        h, w, _ = rgb.shape
        y0 = int(h * 0.10)
        y1 = int(h * 0.86)
        x0 = int(w * 0.08)
        x1 = int(w * 0.92)
        cropped = rgb[y0:y1, x0:x1]
        return cv2.resize(cropped, (384, 288), interpolation=cv2.INTER_AREA)

    def _extract_entrance_roi(self, image: Image.Image) -> np.ndarray:
        """Crop the ground-floor entrance, door, and bay-window focal band
        (`y: 0.35..0.84, x: 0.20..0.80`) where neighbouring terraced houses
        differ most in door paint, porch canopy, and ground-floor window frames.
        """
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        h, w, _ = rgb.shape
        y0 = int(h * 0.35)
        y1 = int(h * 0.84)
        x0 = int(w * 0.20)
        x1 = int(w * 0.80)
        cropped = rgb[y0:y1, x0:x1]
        return cv2.resize(cropped, (256, 256), interpolation=cv2.INTER_AREA)

    def _lab_spatial_pyramid_descriptor(self, roi_rgb: np.ndarray) -> np.ndarray:
        """Compute a normalized `4x4` spatial-pyramid CIE Lab colour + luminance
        contrast descriptor over the building facade.
        """
        lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        # Normalize L channel locally with CLAHE to reduce shadow/sunlight sensitivity
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0].astype(np.uint8)).astype(np.float32)

        h, w, _ = lab.shape
        gh, gw = h // 4, w // 4
        feats: list[np.ndarray] = []
        for gy in range(4):
            for gx in range(4):
                cell = lab[gy * gh : (gy + 1) * gh, gx * gw : (gx + 1) * gw]
                # 8-bin histogram for L, 12-bin for A (red-green brick), 12-bin for B (yellow-blue)
                h_l, _ = np.histogram(cell[:, :, 0], bins=8, range=(0, 256), density=True)
                h_a, _ = np.histogram(cell[:, :, 1], bins=12, range=(96, 176), density=True)
                h_b, _ = np.histogram(cell[:, :, 2], bins=12, range=(96, 176), density=True)
                # Give higher weight to A/B chromatic channels (brickwork/paint) than raw luminance
                cell_vec = np.concatenate([h_l * 0.5, h_a * 1.25, h_b * 1.25])
                feats.append(cell_vec)
        vec = np.concatenate(feats).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-8 else vec

    def _fenestration_hog_descriptor(self, roi_rgb: np.ndarray) -> np.ndarray:
        """Compute a `6x6` spatial grid of 12-bin unsigned Sobel edge orientation
        histograms + edge density to capture window/door/bay-front layout.
        """
        gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(6, 6))
        gray_eq = clahe.apply(gray).astype(np.float32)

        gx = cv2.Sobel(gray_eq, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_eq, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        ori = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0

        h, w = gray_eq.shape
        gh, gw = h // 6, w // 6
        feats: list[np.ndarray] = []
        for iy in range(6):
            for ix in range(6):
                c_mag = mag[iy * gh : (iy + 1) * gh, ix * gw : (ix + 1) * gw]
                c_ori = ori[iy * gh : (iy + 1) * gh, ix * gw : (ix + 1) * gw]
                hist, _ = np.histogram(
                    c_ori, bins=12, range=(0.0, 180.0), weights=c_mag, density=False
                )
                hist = hist.astype(np.float32)
                c_norm = float(np.linalg.norm(hist))
                if c_norm > 1e-6:
                    hist = hist / c_norm
                feats.append(hist)
        vec = np.concatenate(feats).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-8 else vec

    def _orb_ransac_similarity(self, roi_a: np.ndarray, roi_b: np.ndarray) -> tuple[float, int]:
        """Compute OpenCV ORB feature matches + RANSAC homography inlier score."""
        gray_a = cv2.cvtColor(roi_a, cv2.COLOR_RGB2GRAY)
        gray_b = cv2.cvtColor(roi_b, cv2.COLOR_RGB2GRAY)
        kp_a, des_a = self._orb.detectAndCompute(gray_a, None)
        kp_b, des_b = self._orb.detectAndCompute(gray_b, None)
        if des_a is None or des_b is None or len(kp_a) < 8 or len(kp_b) < 8:
            return 0.0, 0

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        raw_matches = matcher.knnMatch(des_a, des_b, k=2)
        good = []
        for pair in raw_matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < 0.78 * n.distance:
                    good.append(m)

        if len(good) < 4:
            sim = float(np.clip(len(good) / 16.0, 0.0, 0.25))
            return sim, len(good)

        pts_a = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts_b = np.float32([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        _, mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, 5.0)
        inliers = int(mask.ravel().sum()) if mask is not None else 0
        # 18+ geometric RANSAC inliers across two street-level photos is a very strong match
        sim = float(np.clip(0.55 * (inliers / 18.0) + 0.45 * (len(good) / 35.0), 0.0, 1.0))
        return round(sim, 4), inliers

    def compare_frontages(
        self,
        image_a: Image.Image,
        image_b: Image.Image,
    ) -> FrontageSimilarityBreakdown:
        """Compare two building frontage images and return a detailed
        `FrontageSimilarityBreakdown` combining whole-facade and ground-floor
        entrance/fenestration focal descriptors.
        """
        valid_a, _ = is_valid_non_blank_image(image_a)
        valid_b, _ = is_valid_non_blank_image(image_b)
        if not valid_a or not valid_b:
            return FrontageSimilarityBreakdown(
                total_similarity=0.0,
                lab_pyramid_similarity=0.0,
                fenestration_hog_similarity=0.0,
                orb_ransac_similarity=0.0,
                orb_inliers=0,
            )

        if self.remove_sky:
            image_a, image_b = self._below_sky(image_a), self._below_sky(image_b)
        roi_a = self._extract_facade_roi(image_a)
        roi_b = self._extract_facade_roi(image_b)
        ent_a = self._extract_entrance_roi(image_a)
        ent_b = self._extract_entrance_roi(image_b)

        lab_a = self._lab_spatial_pyramid_descriptor(roi_a)
        lab_b = self._lab_spatial_pyramid_descriptor(roi_b)
        ent_lab_a = self._lab_spatial_pyramid_descriptor(ent_a)
        ent_lab_b = self._lab_spatial_pyramid_descriptor(ent_b)
        lab_sim = float(
            np.clip(
                0.60 * np.dot(lab_a, lab_b) + 0.40 * np.dot(ent_lab_a, ent_lab_b),
                0.0,
                1.0,
            )
        )

        hog_a = self._fenestration_hog_descriptor(roi_a)
        hog_b = self._fenestration_hog_descriptor(roi_b)
        ent_hog_a = self._fenestration_hog_descriptor(ent_a)
        ent_hog_b = self._fenestration_hog_descriptor(ent_b)
        hog_sim = float(
            np.clip(
                0.60 * np.dot(hog_a, hog_b) + 0.40 * np.dot(ent_hog_a, ent_hog_b),
                0.0,
                1.0,
            )
        )

        orb_sim, inliers = self._orb_ransac_similarity(roi_a, roi_b)

        deep_sim: float | None = None
        if self.embedding_fn is not None:
            vec_a = np.asarray(self.embedding_fn(image_a), dtype=np.float32).ravel()
            vec_b = np.asarray(self.embedding_fn(image_b), dtype=np.float32).ravel()
            na = float(np.linalg.norm(vec_a))
            nb = float(np.linalg.norm(vec_b))
            if na > 1e-8 and nb > 1e-8:
                deep_sim = float(np.clip(np.dot(vec_a / na, vec_b / nb), 0.0, 1.0))

        if deep_sim is not None:
            total = 0.50 * deep_sim + 0.22 * lab_sim + 0.16 * hog_sim + 0.12 * orb_sim
        else:
            total = 0.44 * lab_sim + 0.34 * hog_sim + 0.22 * orb_sim

        return FrontageSimilarityBreakdown(
            total_similarity=round(float(np.clip(total, 0.0, 1.0)), 4),
            lab_pyramid_similarity=round(lab_sim, 4),
            fenestration_hog_similarity=round(hog_sim, 4),
            orb_ransac_similarity=round(orb_sim, 4),
            orb_inliers=inliers,
            deep_embedding_similarity=round(deep_sim, 4) if deep_sim is not None else None,
        )


# ---------------------------------------------------------------------------
# Step 6: Walking Down the Street to Find a Contrasting House (Negative Control)
# ---------------------------------------------------------------------------


def select_down_street_candidates(
    pano_graph: StreetViewPanoGraph,
    *,
    min_dist_m: float = 18.0,
    max_dist_m: float = 70.0,
    max_candidates: int = 3,
) -> list[StreetViewNeighborPano]:
    """Select neighbor panoramas down the street (`18m..70m` away, roughly 3–8
    doors away) to serve as candidate contrasting houses.
    """
    in_band = [
        n for n in pano_graph.neighbors if min_dist_m <= n.distance_m <= max_dist_m
    ]
    if not in_band:
        in_band = [n for n in pano_graph.neighbors if n.distance_m >= 10.0]
    # Prefer panoramas around ~25m, ~40m, ~55m down the street
    in_band.sort(key=lambda n: abs(n.distance_m - 32.0))
    return in_band[:max_candidates]


def find_contrasting_street_houses(
    pano_graph: StreetViewPanoGraph,
    *,
    target_heading_deg: float,
    target_pitch_deg: float,
    target_sv_image: Image.Image,
    openrent_exterior_image: Image.Image | None,
    vision_model: LocalFrontageVisionModel,
    cache_dir: Path | None = None,
    client: requests.Session | None = None,
    max_candidates: int = 2,
) -> list[ContrastHouseEvaluation]:
    """Walk down the street panorama graph, render perpendicular house frontages
    at the same street-side orientation (`target_heading_deg`), and evaluate
    how strongly they contrast with the target house and the OpenRent exterior.
    """
    step_panos = select_down_street_candidates(pano_graph, max_candidates=max_candidates)
    evaluations: list[ContrastHouseEvaluation] = []

    for idx, neighbor in enumerate(step_panos):
        # Query SingleImageSearch at the neighbor coordinate to get its reverse-geocoded door number
        n_graph = fetch_streetview_pano_graph(
            neighbor.lat, neighbor.lng, radius_m=25.0, client=client
        )
        n_addr = n_graph.reverse_address if n_graph else None
        n_door = n_graph.inferred_door_number if n_graph else None

        save_path = (
            cache_dir / f"contrast_{idx + 1}_{neighbor.panoid}.jpg"
            if cache_dir is not None
            else None
        )
        n_img = fetch_streetview_perspective(
            neighbor.panoid,
            heading_deg=target_heading_deg,
            pitch_deg=target_pitch_deg,
            save_path=save_path,
            client=client,
        )
        if n_img is None:
            continue

        sim_to_target = vision_model.compare_frontages(target_sv_image, n_img).total_similarity
        sim_to_openrent = (
            vision_model.compare_frontages(openrent_exterior_image, n_img).total_similarity
            if openrent_exterior_image is not None
            else None
        )
        evaluations.append(
            ContrastHouseEvaluation(
                panoid=neighbor.panoid,
                lat=neighbor.lat,
                lng=neighbor.lng,
                distance_from_target_m=neighbor.distance_m,
                camera_heading_deg=target_heading_deg,
                reverse_address=n_addr,
                inferred_door_number=n_door,
                similarity_to_target_sv=sim_to_target,
                similarity_to_openrent=sim_to_openrent,
                image_path=str(save_path) if save_path is not None else None,
            )
        )

    # Sort so the best contrasting house (lowest similarity to target SV, i.e. genuine
    # negative control down the street) comes first.
    evaluations.sort(key=lambda e: e.similarity_to_target_sv)
    return evaluations


# ---------------------------------------------------------------------------
# Step 7: End-to-End Verification Orchestrator for One Listing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SweepFrontage:
    """One house on the street, viewed on Street View and compared with the advert photo."""

    panoid: str
    lat: float
    lng: float
    heading_deg: float
    similarity: float
    orb_inliers: int
    image_path: str | None
    door: int | None = None
    address: str | None = None
    uprn: str | None = None
    seeds: tuple[str, ...] = ()
    street_key: str | None = None
    postcode_outward: str | None = None
    step: int = 2  # door numbers between neighbours: 2 on odd/even streets, 1 on consecutive ones
    epc_band: str | None = None
    # Weighted sum of `similarity` and the trained matcher's score (see apply_trained_scores);
    # probabilities over candidates use it, at temperature 1, when every candidate has one.
    combined: float | None = None


def street_houses_near(
    conn: duckdb.DuckDBPyConnection,
    *,
    lat: float,
    lng: float,
    street_key: str,
    postcode_outward: str,
    radius_m: float = 80.0,
    limit: int = 14,
) -> list[dict[str, Any]]:
    """Numbered houses on the advert's street (EPC records with a UPRN point), nearest first, one per door."""
    if not street_key or not postcode_outward:
        return []
    df = conn.execute(
        """
        SELECT e.uprn, e.primary_number AS door, coalesce(e.number_suffix, '') AS suffix,
               max_by(e.address_raw, coalesce(e.lodgement_date, DATE '1970-01-01')) AS address,
               any_value(u.lat) AS lat, any_value(u.lng) AS lng
        FROM epc_records e JOIN uprn_points u USING (uprn)
        WHERE e.street_key = ? AND e.postcode_outward = ? AND e.primary_number IS NOT NULL
        GROUP BY e.uprn, e.primary_number, coalesce(e.number_suffix, '')
        """,
        [street_key, postcode_outward],
    ).fetchdf()
    houses: dict[tuple[int, str], dict[str, Any]] = {}
    for r in df.to_dict("records"):
        d = _haversine_m(lat, lng, float(r["lat"]), float(r["lng"]))
        if d > radius_m:
            continue
        key = (int(r["door"]), str(r["suffix"]))
        if key not in houses or d < houses[key]["dist_m"]:
            houses[key] = {**r, "door": int(r["door"]), "dist_m": d, "street_key": street_key,
                           "postcode_outward": postcode_outward}
    return sorted(houses.values(), key=lambda h: h["dist_m"])[:limit]


@dataclass(frozen=True)
class CandidateSeed:
    """A house the evidence points at, used to centre the Street View search.

    `source` says which evidence: the door Street View faces from the advert pin
    (`pin_ray`), the nearest certificated houses to the pin (`pin_nearest`), Google's
    reverse-geocoded door (`reverse_geocode`), houses whose EPC band matches the
    band the advert states (`advert_band`), the F/G certificate behind a MEES flag
    (`epc_flag`) and licensed doors on the council register (`register`).
    """

    source: str
    street_key: str
    postcode_outward: str
    door: int
    uprn: str | None = None


SEED_WINDOW_HOUSES = 3  # houses either side of each seed, same side of the street
SEED_MAX_DIST_M = 250.0  # seeds further than this from the advert pin are ignored
SEED_MAX_CANDIDATES = 24
WIDE_SWEEP_MAX_EXTRA_HOUSES = 48  # second-pass expansion along the same street when the +-3 seed window misses
WIDE_SWEEP_MAX_EXTRA_PANOS = 24


def _licences_has_scheme(conn: duckdb.DuckDBPyConnection) -> bool:
    """True when the store's ``licences`` table carries a ``scheme`` column."""
    try:
        cols = {str(r[1]).lower() for r in conn.execute("PRAGMA table_info('licences')").fetchall()}
    except Exception:
        return False
    return "scheme" in cols


def _street_houses(conn: duckdb.DuckDBPyConnection, street_key: str, outward: str) -> list[dict[str, Any]]:
    """Every numbered, located house on one street: one row per door (and suffix)."""
    df = conn.execute(
        """
        SELECT e.uprn, e.primary_number AS door, coalesce(e.number_suffix, '') AS suffix,
               max_by(e.address_raw, coalesce(e.lodgement_date, DATE '1970-01-01')) AS address,
               max_by(e.current_band, coalesce(e.lodgement_date, DATE '1970-01-01')) AS band,
               any_value(u.lat) AS lat, any_value(u.lng) AS lng
        FROM epc_records e JOIN uprn_points u USING (uprn)
        WHERE e.street_key = ? AND e.postcode_outward = ? AND e.primary_number IS NOT NULL
        GROUP BY e.uprn, e.primary_number, coalesce(e.number_suffix, '')
        """,
        [street_key, outward],
    ).fetchdf()
    houses: dict[tuple[int, str], dict[str, Any]] = {}
    # Plain doors first, so "12a" folds into "12" when they are one building.
    for r in sorted(df.to_dict("records"), key=lambda r: (int(r["door"]), str(r["suffix"]))):
        door = int(r["door"])
        plain = houses.get((door, ""))
        # 487 and 487a within a few metres are flats in one building, seen in one view:
        # as two candidates they would tie with each other and split the probability.
        if plain is not None and _haversine_m(float(plain["lat"]), float(plain["lng"]),
                                              float(r["lat"]), float(r["lng"])) <= 8.0:
            continue
        key = (door, str(r["suffix"]))
        if key not in houses:
            houses[key] = {**r, "door": door, "street_key": street_key, "postcode_outward": outward,
                           "band": (str(r["band"]).upper() if pd.notna(r["band"]) else None)}
    return list(houses.values())


def candidate_seeds(
    conn: duckdb.DuckDBPyConnection,
    *,
    pin_lat: float,
    pin_lng: float,
    listing_street: str,
    listing_outward: str,
    advert_band: str | None = None,
    flag_kinds: set[str] | frozenset[str] = frozenset(),
    ray_candidates: list[RaycastUprnCandidate] | None = None,
    top_ray: RaycastUprnCandidate | None = None,
    reverse_door: int | None = None,
    max_dist_m: float = SEED_MAX_DIST_M,
) -> list[CandidateSeed]:
    """Houses the evidence points at, strongest first, without duplicates."""
    seeds: list[CandidateSeed] = []
    seen: set[tuple[str, str, int]] = set()

    def add(source: str, street: str, outward: str, door: int, uprn: str | None = None) -> None:
        key = (street, outward, int(door))
        if street and outward and key not in seen:
            seen.add(key)
            seeds.append(CandidateSeed(source, street, outward, int(door), uprn))

    def by_uprn(uprns: list[str]) -> dict[str, tuple[str, str, int]]:
        if not uprns:
            return {}
        df = conn.execute(
            """
            SELECT uprn, max_by(street_key, coalesce(lodgement_date, DATE '1970-01-01')) AS street_key,
                   max_by(postcode_outward, coalesce(lodgement_date, DATE '1970-01-01')) AS outward,
                   max_by(primary_number, coalesce(lodgement_date, DATE '1970-01-01')) AS door
            FROM epc_records WHERE uprn IN (SELECT unnest(?)) AND primary_number IS NOT NULL
            GROUP BY uprn
            """,
            [uprns],
        ).fetchdf()
        return {str(r["uprn"]): (str(r["street_key"] or ""), str(r["outward"] or ""), int(r["door"]))
                for r in df.to_dict("records")}

    rays = ray_candidates or []
    near = sorted((c for c in rays if c.has_epc and c.dist_from_pin_m <= 40.0), key=lambda c: c.dist_from_pin_m)[:2]
    located = by_uprn([c.uprn for c in ([top_ray] if top_ray is not None else []) + near])
    if top_ray is not None and top_ray.uprn in located:
        add("pin_ray", *located[top_ray.uprn], uprn=top_ray.uprn)
    for c in near:
        if c.uprn in located:
            add("pin_nearest", *located[c.uprn], uprn=c.uprn)

    # Google's reverse geocode names a door; place it on the listing's street, or the
    # street the camera faces when the listing only gives a locality.
    if reverse_door is not None:
        streets = [(listing_street, listing_outward)] + [(s[0], s[1]) for s in located.values()]
        for street, outward in dict.fromkeys(streets):
            if any(h["door"] == reverse_door for h in _street_houses(conn, street, outward)):
                add("reverse_geocode", street, outward, reverse_door)
                break

    if listing_street and listing_outward:
        houses = _street_houses(conn, listing_street, listing_outward)
        for h in houses:
            h["dist_m"] = _haversine_m(pin_lat, pin_lng, float(h["lat"]), float(h["lng"]))
        houses = sorted((h for h in houses if h["dist_m"] <= max_dist_m), key=lambda h: h["dist_m"])
        band = (advert_band or "").strip().upper()[:1]
        if band:
            for h in [h for h in houses if h["band"] == band][:3]:
                add("advert_band", listing_street, listing_outward, h["door"], str(h["uprn"]))
        if "mees_breach" in flag_kinds:
            for h in [h for h in houses if h["band"] in ("F", "G") and h["dist_m"] <= 60.0][:2]:
                add("epc_flag", listing_street, listing_outward, h["door"], str(h["uprn"]))
        lic_sql = (
            "SELECT DISTINCT primary_number FROM licences "
            "WHERE street_key = ? AND postcode_outward = ? AND primary_number IS NOT NULL"
        )
        if _licences_has_scheme(conn):
            lic_sql += " AND lower(coalesce(scheme, '')) != 'selective'"
        lic = conn.execute(lic_sql, [listing_street, listing_outward]).fetchdf()
        licensed = {int(d) for d in lic["primary_number"].tolist()}
        for h in [h for h in houses if h["door"] in licensed][:4]:
            add("register", listing_street, listing_outward, h["door"], str(h["uprn"]))
    return seeds


def seeded_candidate_houses(
    conn: duckdb.DuckDBPyConnection,
    seeds: list[CandidateSeed],
    *,
    pin_lat: float,
    pin_lng: float,
    window: int = SEED_WINDOW_HOUSES,
    max_dist_m: float = SEED_MAX_DIST_M,
    limit: int = SEED_MAX_CANDIDATES,
) -> list[dict[str, Any]]:
    """The seed houses and `window` houses either side of each, on the same side of the street.

    UK streets are mostly numbered odd on one side and even on the other, so a seed's
    neighbours are the doors 2, 4, 6... away. Where door +-1 stands closer to the seed
    than door +-2, the street is numbered consecutively and the neighbours are the
    doors 1, 2, 3... away. Each house carries the seeds that reached it; seed doors
    come first, then by distance in doors.
    """
    streets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    picked: dict[str, dict[str, Any]] = {}
    for rank, s in enumerate(seeds):
        key = (s.street_key, s.postcode_outward)
        if key not in streets:
            streets[key] = _street_houses(conn, *key)
        houses = streets[key]
        centre = next((h for h in houses if h["door"] == s.door and (s.uprn is None or str(h["uprn"]) == s.uprn)), None)
        centre = centre or next((h for h in houses if h["door"] == s.door), None)
        if centre is None or _haversine_m(pin_lat, pin_lng, float(centre["lat"]), float(centre["lng"])) > max_dist_m:
            continue
        def _nearest(gaps: tuple[int, ...]) -> float | None:
            ds = [_haversine_m(float(centre["lat"]), float(centre["lng"]), float(h["lat"]), float(h["lng"]))
                  for h in houses if abs(h["door"] - s.door) in gaps]
            return min(ds) if ds else None

        d1, d2 = _nearest((1,)), _nearest((2,))
        consecutive = d1 is not None and (d2 is None or d1 < d2)
        for h in houses:
            gap = abs(h["door"] - s.door)
            if not (gap <= window if consecutive else (gap % 2 == 0 and gap <= 2 * window)):
                continue
            uid = str(h["uprn"])
            cur = picked.setdefault(uid, {**h, "uprn": uid, "seeds": [], "seed_rank": rank, "door_gap": gap,
                                          "step": 1 if consecutive else 2,
                                          "dist_m": _haversine_m(pin_lat, pin_lng, float(h["lat"]), float(h["lng"]))})
            if gap == 0 and s.source not in cur["seeds"]:
                cur["seeds"].append(s.source)
            cur["seed_rank"] = min(cur["seed_rank"], rank)
            cur["door_gap"] = min(cur["door_gap"], gap)
    ordered = sorted(picked.values(), key=lambda h: (h["door_gap"] > 0, h["door_gap"], h["seed_rank"], h["dist_m"]))
    return ordered[:limit]


def expanded_street_candidates(
    conn: duckdb.DuckDBPyConnection,
    *,
    street_key: str,
    postcode_outward: str,
    pin_lat: float,
    pin_lng: float,
    exclude_uprns: set[str],
    default_step: int = 2,
    limit: int = WIDE_SWEEP_MAX_EXTRA_HOUSES,
) -> list[dict[str, Any]]:
    """Remaining numbered houses on the same street (nearest to the advert pin first),
    used as a second-pass sweep when the initial +-3 seed window finds no clear match.
    """
    if not street_key or not postcode_outward or limit <= 0:
        return []
    houses = _street_houses(conn, street_key, postcode_outward)
    rem: list[dict[str, Any]] = []
    for h in houses:
        uid = str(h["uprn"])
        if uid in exclude_uprns:
            continue
        rem.append({
            **h,
            "uprn": uid,
            "seeds": [],
            "step": default_step,
            "dist_m": _haversine_m(pin_lat, pin_lng, float(h["lat"]), float(h["lng"])),
        })
    rem.sort(key=lambda h: (h["dist_m"], h["door"]))
    return rem[:limit]


def sweep_street_houses(
    pano_graph: StreetViewPanoGraph,
    houses: list[dict[str, Any]],
    *,
    openrent_exterior_image: Image.Image,
    pitch_deg: float,
    vision_model: LocalFrontageVisionModel,
    cache_dir: Path,
    client: requests.Session | None = None,
    max_pano_dist_m: float = 35.0,
    max_extra_panos: int = 4,
    existing_views: list[SweepFrontage] | None = None,
) -> list[SweepFrontage]:
    """View each house from the nearest panorama, aimed at it, and score it against the advert photo.

    One score per house, so the winner and runner-up are always different houses (a
    sweep by panorama compares the same house seen from two spots a few metres apart).
    Houses further than `max_pano_dist_m` from every panorama linked to the pin's get
    a panorama of their own (up to `max_extra_panos` lookups), so a seed away from a
    misplaced pin is still viewed. Views keep the default 75 degree field: framing
    one house tested worse (0 of 12 blind trials recovered, against 39% at 75
    degrees), because the matcher compares whole scenes the way an advert photo
    frames them.
    """
    panos = [(pano_graph.panoid, pano_graph.lat, pano_graph.lng)] + [(n.panoid, n.lat, n.lng) for n in pano_graph.neighbors]
    prior = list(existing_views or ())
    if prior:
        seen_panos = {p[0] for p in panos}
        for ev in prior:
            if ev.panoid and ev.panoid not in seen_panos:
                seen_panos.add(ev.panoid)
                panos.append((ev.panoid, ev.lat, ev.lng))
    extra = 0
    out: list[SweepFrontage] = []
    for h in houses:
        hlat, hlng = float(h["lat"]), float(h["lng"])
        pid, plat, plng = min(panos, key=lambda p: _haversine_m(p[1], p[2], hlat, hlng))
        if _haversine_m(plat, plng, hlat, hlng) > max_pano_dist_m and extra < max_extra_panos:
            extra += 1
            g = fetch_streetview_pano_graph(hlat, hlng, client=client)
            if g is not None:
                panos += [(g.panoid, g.lat, g.lng)] + [(n.panoid, n.lat, n.lng) for n in g.neighbors]
                pid, plat, plng = min(panos, key=lambda p: _haversine_m(p[1], p[2], hlat, hlng))
        dist = _haversine_m(plat, plng, hlat, hlng)
        if dist > max_pano_dist_m:
            continue
        heading = _compass_bearing_deg(plat, plng, hlat, hlng)
        if any(o.panoid == pid and _angular_diff_deg(o.heading_deg, heading) < 3.0 for o in (*prior, *out)):
            continue  # the same view as a house already compared: one building, not a rival
        save_path = cache_dir / f"sweep_house_{h['uprn']}.jpg"
        img = fetch_streetview_perspective(pid, heading_deg=heading, pitch_deg=pitch_deg, save_path=save_path, client=client)
        if img is None:
            continue
        br = vision_model.compare_frontages(openrent_exterior_image, img)
        out.append(SweepFrontage(
            panoid=pid, lat=plat, lng=plng, heading_deg=heading, similarity=br.total_similarity,
            orb_inliers=br.orb_inliers, image_path=str(save_path), door=int(h["door"]),
            address=str(h.get("address") or "") or None, uprn=str(h["uprn"]),
            seeds=tuple(h.get("seeds") or ()), street_key=h.get("street_key"),
            postcode_outward=h.get("postcode_outward"), step=int(h.get("step") or 2),
            epc_band=(str(h["band"]) if h.get("band") else None),
        ))
    return out


# How sure the frontage scores make us of each house, as probabilities. A softmax
# over the candidates' similarity scores with this temperature was fitted by maximum
# likelihood on the blind self-supervised test (data/vision_calibration/trials.jsonl,
# 412 trials, each the true house and its same-side neighbours up to 3 doors away):
# log-likelihood -604.1 against -625.7 for no information. The probabilities it gives
# are conservative: the best run of 3 neighbouring doors claimed 71% on average and
# held the true house 92% of the time (85% where it claimed 50-60%).
VISION_TEMPERATURE = 0.22
CLUSTER_MAX_HOUSES = 3


def candidate_posterior(views: list[SweepFrontage], *, temperature: float = VISION_TEMPERATURE) -> list[float]:
    """Probability that each viewed house is the advertised one, given the advert photo.

    Uses the combined score (temperature 1, fitted with it) when every view has one,
    otherwise the hand-weighted similarity at `temperature`."""
    if not views:
        return []
    if all(v.combined is not None for v in views):
        xs, temperature = [float(v.combined) for v in views], 1.0
    else:
        xs = [v.similarity for v in views]
    ok = [x for x in xs if x == x]
    if not ok:
        return [1.0 / len(xs)] * len(xs)
    xs = [x if x == x else min(ok) for x in xs]  # NaN: a failed comparison, the least similar
    top = max(xs)
    w = [math.exp((x - top) / temperature) for x in xs]
    z = sum(w)
    return [x / z for x in w]


def best_door_cluster(
    views: list[SweepFrontage], posterior: list[float], *, max_houses: int = CLUSTER_MAX_HOUSES,
) -> list[int]:
    """Indices of the run of up to `max_houses` next-door houses holding the most probability.

    A run only joins houses that are actually next door to each other (door numbers one
    step apart on the same side), all of which were viewed, so no unchecked house can
    sit inside it.
    """
    groups: dict[tuple, list[int]] = {}
    for i, v in enumerate(views):
        if v.door is None:
            continue
        side = v.door % 2 if v.step == 2 else 0
        groups.setdefault((v.street_key, v.postcode_outward, v.step, side), []).append(i)
    best: list[int] = []
    best_mass = -1.0
    for (_, _, step, _), idx in groups.items():
        idx = sorted(idx, key=lambda i: views[i].door)
        runs: list[list[int]] = [[idx[0]]]
        for i in idx[1:]:
            if views[i].door - views[runs[-1][-1]].door == step:
                runs[-1].append(i)
            elif views[i].door != views[runs[-1][-1]].door:
                runs.append([i])
        for run in runs:
            for a in range(len(run)):
                for b in range(a + 1, min(a + max_houses, len(run)) + 1):
                    mass = sum(posterior[i] for i in run[a:b])
                    if mass > best_mass + 1e-12 or (abs(mass - best_mass) <= 1e-12 and b - a < len(best)):
                        best, best_mass = run[a:b], mass
    return best


def apply_trained_scores(
    views: list[SweepFrontage], advert: Image.Image,
) -> tuple[list[SweepFrontage], dict[str, Any] | None]:
    """Add the trained matcher's combined score to each view, if the model is installed.

    Returns the views and the model's calibration (None, and the views unchanged, when
    models/frontage_matcher.pt or its calibration is missing or a view can't be read).
    """
    from dataclasses import replace

    from landlord_radar.frontage_model import load_frontage_scorer

    scorer = load_frontage_scorer()
    if scorer is None or not views:
        return views, None
    try:
        imgs = [Image.open(v.image_path).convert("RGB") for v in views]
    except Exception:
        return views, None
    cal = scorer.calibration
    wo, wn = float(cal["combine_old_weight"]), float(cal["combine_new_weight"])
    new = scorer.similarities(advert, imgs)
    # A comparison that failed (NaN) counts as the least similar view, not as a poison pill.
    ok = [v.similarity for v in views if v.similarity == v.similarity]
    floor = min(ok) if ok else 0.0
    return [replace(v, combined=wo * (v.similarity if v.similarity == v.similarity else floor) + wn * n)
            for v, n in zip(views, new)], cal


def trained_decision(
    views: list[SweepFrontage], *, target_uprn: str | None, target_door: int | None, cal: dict[str, Any],
) -> dict[str, Any]:
    """The trained matcher's verdicts over the houses viewed (calibrate_frontage_model.py).

    A house is confirmed when it is the most probable and its probability is at least
    `combined_p_confirm`; the suggested house is ruled out when its probability times the
    number of houses is at most `combined_refute_ratio` (1.0 being an even share).
    """
    post = candidate_posterior(views)
    n = len(post)
    target = next((i for i, v in enumerate(views) if target_uprn and v.uprn == target_uprn), None)
    if target is None and target_door is not None:
        target = next((i for i, v in enumerate(views) if v.door == target_door), None)
    top = max(range(n), key=lambda i: post[i]) if n else None
    p_conf = cal.get("combined_p_confirm")
    confirmed = top if (top is not None and n >= 2 and p_conf is not None and post[top] >= float(p_conf)) else None
    ruled_out = target is not None and n >= 2 and post[target] * n <= float(cal.get("combined_refute_ratio") or 0.0)
    return {"posterior": post, "target": target, "top": top, "confirmed": confirmed, "target_ruled_out": ruled_out,
            "p_confirm": p_conf}


def candidate_cluster_summary(conn: duckdb.DuckDBPyConnection, views: list[SweepFrontage]) -> dict[str, Any] | None:
    """The vision probabilities over the candidates and the best run of next-door houses.

    Each candidate is checked against the council register (same street, postcode
    district and door as the matched-door lookup) and carries its EPC band, so the
    calibration can ask whether every house in the run is unlicensed, or below band E.
    """
    views = [v for v in views if v.door is not None]
    if len(views) < 2:
        return None
    post = candidate_posterior(views)
    licensed: set[tuple[str | None, str | None, int]] = set()
    keys = {(v.street_key, v.postcode_outward) for v in views if v.street_key and v.postcode_outward}
    has_scheme = _licences_has_scheme(conn)
    for street, outward in keys:
        sql = (
            "SELECT DISTINCT primary_number FROM licences WHERE street_key = ? AND postcode_outward = ? "
            "AND primary_number IS NOT NULL"
        )
        if has_scheme:
            sql += " AND lower(coalesce(scheme, '')) != 'selective'"
        df = conn.execute(sql, [street, outward]).fetchdf()
        licensed |= {(street, outward, int(d)) for d in df["primary_number"].tolist()}
    cands = [
        {"door": v.door, "address": v.address, "uprn": v.uprn, "street_key": v.street_key,
         "similarity": round(v.similarity, 4), "posterior": round(p, 4),
         "licensed": (v.street_key, v.postcode_outward, v.door) in licensed, "epc_band": v.epc_band}
        for v, p in zip(views, post)
    ]
    run = best_door_cluster(views, post)
    members = [cands[i] for i in run]
    return {
        "temperature": VISION_TEMPERATURE,
        "n_candidates": len(cands),
        "candidates": sorted(cands, key=lambda c: -c["posterior"]),
        "cluster": {
            "doors": [m["door"] for m in members],
            "addresses": [m["address"] for m in members],
            "street_key": members[0]["street_key"] if members else None,
            "mass": round(sum(m["posterior"] for m in members), 4),
            "any_licensed": any(m["licensed"] for m in members),
            "all_below_e": bool(members) and all((m["epc_band"] or "").upper() in ("F", "G") for m in members),
        },
    }


# Decision thresholds, calibrated on the blind self-supervised test
# (scripts/calibrate_frontage_vision.py + analyse_frontage_calibration.py, 80 random
# houses, Nov 2026). The margin is always measured against the *most similar* other
# house on the street. Matching against the least similar neighbour (the old rule)
# confirmed a wrong neighbouring house in 4 of 80 trials. At these values no wrong
# house was confirmed (95% upper bound 4.6%). Neither were any right houses, because
# the current features can't separate adjacent terraced houses, so confirmations are
# effectively off until the matcher improves.
CONFIRM_MIN_SIMILARITY = 0.82
CONFIRM_MIN_MARGIN = 0.20
# Rule out the suggested house only when the photo is clearly unlike it, or another
# house on the street clearly beats it: 10% of right houses wrongly ruled out (old
# rule: 16%) while still ruling out 30% of wrong ones (old: 31%).
REFUTE_MAX_SIMILARITY = 0.55
REFUTE_MARGIN = -0.15


def is_suggested_house(
    v: SweepFrontage, *, target_uprn: str | None, target_door: int | None, target_street: str | None,
) -> bool:
    """Whether a swept view is of the suggested house itself, so it can't be its own neighbour.

    The address data can hold one house under two UPRNs (the camera ray's building and the
    EPC-addressed one, a few metres apart). Matching on street and door as well as UPRN stops
    the second record competing as "the most similar neighbour" (openrent-3095243: 17
    Arlington Rd beaten by 17 Arlington Road, i.e. by itself). This only removes the house
    from the comparison set; confirming it still needs the photo match.
    """
    if target_uprn and v.uprn == target_uprn:
        return True
    if target_door is None or v.door != target_door:
        return False
    return target_street is None or v.street_key is None or v.street_key == target_street


def is_confirmed_frontage_match(similarity: float, margin: float | None, orb_inliers: int = 0) -> bool:
    """The calibrated rule for calling a frontage the advertised house.

    Needs a comparison: with nothing to beat, one image can't show it's the right house.
    """
    return margin is not None and similarity >= CONFIRM_MIN_SIMILARITY and margin >= CONFIRM_MIN_MARGIN


def pick_sweep_match(
    sweep: list[SweepFrontage],
    *,
    other_similarities: list[float],
) -> tuple[SweepFrontage | None, float | None]:
    """Return the sweep frontage that clearly beats every other image compared, if any.

    The runner-up is the best of every other house compared. On a street of look-alike
    houses no house clears the margin, which is the safe outcome.
    """
    if not sweep:
        return None, None
    best = max(sweep, key=lambda s: s.similarity)
    rest = [s.similarity for s in sweep if s is not best] + [x for x in other_similarities if x is not None]
    runner_up = max(rest) if rest else None
    margin = None if runner_up is None else best.similarity - runner_up
    if margin is None:
        return None, None  # nothing to beat: a single image can't show it is the right house
    if is_confirmed_frontage_match(best.similarity, margin, best.orb_inliers):
        return best, runner_up
    return None, runner_up


def classify_frontage_comparison(
    *,
    has_exterior: bool,
    target_sim: float | None,
    contrast_margin: float | None,
    is_confirmed_frontage: bool,
) -> tuple[bool, bool]:
    """Classify non-confirmed exterior frontage comparison results.

    Returns ``(is_frontage_mismatch, is_partial_terrace_match)``. `contrast_margin`
    is measured against the most similar other house (see REFUTE_* constants).
    """
    if not has_exterior or target_sim is None or is_confirmed_frontage:
        return False, False
    is_mismatch = bool(
        target_sim < REFUTE_MAX_SIMILARITY
        or (contrast_margin is not None and contrast_margin < REFUTE_MARGIN)
    )
    return is_mismatch, not is_mismatch


def verify_listing_via_streetview(
    conn: duckdb.DuckDBPyConnection,
    *,
    listing_id: str,
    p_identity_before: float = 0.55,
    cache_root: Path = Path("data/streetview_cache"),
    vision_model: LocalFrontageVisionModel | None = None,
    max_gallery_photos: int = 20,
    client: requests.Session | None = None,
    force_refresh: bool = False,
    street_sweep: bool = False,
    sweep_radius_m: float = 80.0,
) -> StreetViewVerificationResult:
    """Execute the full on-demand Street View + OpenRent frontage verification
    for a single `listing_id`.

    With `street_sweep`, an advert photo that doesn't match the first suggested house
    is compared with frontages along the street; a clear winner with a door number
    becomes the matched house (`match_source='street_sweep'`).
    """
    model = vision_model or LocalFrontageVisionModel()
    listing_cache = cache_root / listing_id
    listing_cache.mkdir(parents=True, exist_ok=True)

    # Lookup stored listing coordinates & URL
    row_df = conn.execute(
        """
        SELECT listing_id,
               max_by(url, seen) AS url,
               max_by(lat, seen) AS lat,
               max_by(lng, seen) AS lng,
               max_by(address_raw, seen) AS address_raw,
               max_by(street_key, seen) AS street_key,
               max_by(primary_number, seen) AS primary_number,
               max_by(postcode_outward, seen) AS postcode_outward,
               max_by(bedrooms, seen) AS bedrooms,
               max_by(epc_band, seen) AS epc_band
        FROM listings
        WHERE listing_id = ?
        GROUP BY listing_id
        """,
        [listing_id],
    ).fetchdf()

    stored_url = str(row_df.iloc[0]["url"]) if not row_df.empty and pd.notna(row_df.iloc[0]["url"]) else None
    stored_lat = float(row_df.iloc[0]["lat"]) if not row_df.empty and pd.notna(row_df.iloc[0]["lat"]) else None
    stored_lng = float(row_df.iloc[0]["lng"]) if not row_df.empty and pd.notna(row_df.iloc[0]["lng"]) else None
    stored_street = str(row_df.iloc[0]["street_key"]) if not row_df.empty and pd.notna(row_df.iloc[0]["street_key"]) else ""
    stored_primary_number = int(row_df.iloc[0]["primary_number"]) if not row_df.empty and pd.notna(row_df.iloc[0]["primary_number"]) else None
    stored_outward = str(row_df.iloc[0]["postcode_outward"]) if not row_df.empty and pd.notna(row_df.iloc[0]["postcode_outward"]) else ""
    stored_bedrooms = int(row_df.iloc[0]["bedrooms"]) if not row_df.empty and pd.notna(row_df.iloc[0]["bedrooms"]) else None
    stored_band = str(row_df.iloc[0]["epc_band"]) if not row_df.empty and pd.notna(row_df.iloc[0]["epc_band"]) else None

    own_client = client is None
    http = client or requests.Session()
    if own_client:
        http.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
                )
            }
        )

    try:
        # 1. Fetch OpenRent page visual profile (`data-streetview-*` + gallery URLs)
        try:
            profile = fetch_openrent_visual_profile(listing_id, stored_url, client=http)
        except Exception:
            profile = OpenRentVisualProfile(
                listing_id=listing_id,
                url=stored_url or "",
                map_lat=stored_lat,
                map_lng=stored_lng,
                sv_lat=stored_lat,
                sv_lng=stored_lng,
                sv_heading=None,
                sv_pitch=0.0,
                sv_zoom=1.0,
            )

        pin_lat = profile.map_lat or stored_lat or profile.sv_lat
        pin_lng = profile.map_lng or stored_lng or profile.sv_lng
        if pin_lat is None or pin_lng is None:
            return StreetViewVerificationResult(
                listing_id=listing_id,
                status="no_coordinates",
                openrent_sv_lat=None,
                openrent_sv_lng=None,
                openrent_sv_heading=None,
                openrent_sv_pitch=None,
                panoid=None,
                sv_reverse_address=None,
                inferred_door_number=None,
                ray_confirmed_uprn=None,
                ray_lateral_offset_m=None,
                ray_forward_dist_m=None,
                has_exterior_photo=False,
                exterior_photo_url=None,
                exterior_confidence=None,
                target_similarity=None,
                contrast_panoid=None,
                contrast_address=None,
                contrast_similarity=None,
                contrast_margin=None,
                p_identity_before=p_identity_before,
                p_identity_after=p_identity_before,
                evidence_summary="No coordinates available for Street View lookup.",
            )

        # 2. Query Google Street View SingleImageSearch at the house pin so Google's
        # reverse-geocoder and default camera bearing target the exact building pin
        pano_graph = fetch_streetview_pano_graph(pin_lat, pin_lng, client=http)
        if pano_graph is None and profile.sv_lat is not None and profile.sv_lng is not None:
            pano_graph = fetch_streetview_pano_graph(profile.sv_lat, profile.sv_lng, client=http)
        if pano_graph is None:
            return StreetViewVerificationResult(
                listing_id=listing_id,
                status="no_streetview_coverage",
                openrent_sv_lat=pin_lat,
                openrent_sv_lng=pin_lng,
                openrent_sv_heading=profile.sv_heading,
                openrent_sv_pitch=profile.sv_pitch,
                panoid=None,
                sv_reverse_address=None,
                inferred_door_number=None,
                ray_confirmed_uprn=None,
                ray_lateral_offset_m=None,
                ray_forward_dist_m=None,
                has_exterior_photo=False,
                exterior_photo_url=None,
                exterior_confidence=None,
                target_similarity=None,
                contrast_panoid=None,
                contrast_address=None,
                contrast_similarity=None,
                contrast_margin=None,
                p_identity_before=p_identity_before,
                p_identity_after=p_identity_before,
                evidence_summary="No Street View panorama within 50m of OpenRent pin.",
            )

        # 2b. Select camera heading facing the house by checking perpendicular directions looking away from road
        heading, top_ray, ray_candidates = select_facade_heading(
            conn,
            pano_graph,
            pin_lat=pin_lat,
            pin_lng=pin_lng,
            profile_sv_heading=profile.sv_heading,
            profile_sv_lat=profile.sv_lat,
            profile_sv_lng=profile.sv_lng,
        )
        pitch = profile.sv_pitch if profile.sv_pitch is not None else 0.0

        # Also check building-level p_identity and evidence from flags
        flag_df = conn.execute(
            """
            SELECT string_agg(evidence, ' | ') AS all_evidence,
                   list(DISTINCT kind) AS kinds,
                   max_by(p_identity, run_at) FILTER (
                       WHERE kind IN ('mees_breach', 'room_count_inflation', 'no_licence_mandatory', 'no_licence_additional', 'no_licence_selective')
                   ) AS bldg_p_id
            FROM flags
            WHERE listing_id = ?
            """,
            [listing_id],
        ).fetchdf()
        flag_ev_str = str(flag_df.iloc[0]["all_evidence"] or "") if not flag_df.empty else ""
        flag_kinds = set(flag_df.iloc[0]["kinds"] if not flag_df.empty and flag_df.iloc[0]["kinds"] is not None else [])
        if not flag_df.empty and pd.notna(flag_df.iloc[0]["bldg_p_id"]):
            p_identity_before = float(flag_df.iloc[0]["bldg_p_id"])

        # 4. Render target Street View perspective image
        target_sv_path = listing_cache / "target_sv.jpg"
        target_sv_img = fetch_streetview_perspective(
            pano_graph.panoid,
            heading_deg=heading,
            pitch_deg=pitch,
            save_path=target_sv_path,
            client=http,
            force_refresh=force_refresh,
        )

        # 5. Stage 1 Local Vision Model: scan OpenRent gallery photos for exterior frontage
        best_ext_score: ExteriorPhotoScore | None = None
        best_ext_img: Image.Image | None = None
        best_ext_path: Path | None = None

        outside_photos: list[Path] = []
        photo_urls = list(profile.photo_urls[:max_gallery_photos])
        if not photo_urls:
            # Advert taken down (or the page didn't load): use the photos saved last time.
            photo_urls = [""] * max_gallery_photos  # missing files are skipped below
        for idx, p_url in enumerate(photo_urls):
            cap = profile.photo_captions[idx] if idx < len(profile.photo_captions) else ""
            local_photo_path = listing_cache / f"openrent_photo_{idx + 1}.jpg"
            try:
                if local_photo_path.exists() and local_photo_path.stat().st_size > 1024:
                    p_img = Image.open(local_photo_path).convert("RGB")
                elif not p_url:
                    continue
                else:
                    r_img = http.get(p_url, timeout=15.0)
                    if r_img.status_code != 200 or len(r_img.content) < 1024:
                        continue
                    local_photo_path.write_bytes(r_img.content)
                    p_img = Image.open(io.BytesIO(r_img.content)).convert("RGB")
            except Exception:
                continue

            ext_eval = model.classify_exterior_photo(p_img, photo_url=p_url, caption=cap)
            if ext_eval.confidence >= 0.35:
                outside_photos.append(local_photo_path)
            if best_ext_score is None or ext_eval.confidence > best_ext_score.confidence:
                best_ext_score = ext_eval
                if ext_eval.is_exterior:
                    best_ext_img = p_img
                    best_ext_path = listing_cache / "openrent_exterior.jpg"
                    p_img.save(best_ext_path, format="JPEG", quality=90)

        has_exterior = bool(best_ext_score is not None and best_ext_score.is_exterior and best_ext_img is not None)

        # 5b. A house number shown in the advert's own photos (door, plaque, bins) that fits a
        # door on the listing's street near the pin (door_numbers.py; macOS OCR only).
        door_pick: tuple[dict[str, Any], dict[str, Any]] | None = None
        if outside_photos and ocr_available():
            readings = read_numbers(outside_photos)
            if readings:
                by_number = {r["number"]: doors_near(conn, pin_lat, pin_lng, r["number"]) for r in readings}
                door_pick = pick_door(readings, by_number, stored_street)

        # 6. Stage 2 Local Vision Model: walk down the street to find contrasting house(s)
        target_sim: float | None = None
        contrast_evals: list[ContrastHouseEvaluation] = []
        contrast_panoid: str | None = None
        contrast_address: str | None = None
        contrast_sim: float | None = None
        contrast_margin: float | None = None

        is_confirmed_frontage = False
        house_views: list[SweepFrontage] = []
        # The houses compared with the advert photo; none when Street View has no image of
        # the suggested house, and the street sweep below then widens from nothing.
        houses: list[dict[str, Any]] = []
        # The suggested house, set below when Street View has an image of it; the street
        # sweep reads these to tell the suggested house from the others.
        target_door: int | None = top_ray.epc_primary_number if top_ray is not None else None
        target_uprn: str | None = top_ray.uprn if top_ray is not None else None
        self_door: int | None = target_door
        self_street: str | None = None
        seeds: list[CandidateSeed] = []
        trained: dict[str, Any] | None = None
        target_sim_breakdown: FrontageSimilarityBreakdown | None = None
        if has_exterior and best_ext_img is not None and target_sv_img is not None:
            target_sim_breakdown = model.compare_frontages(best_ext_img, target_sv_img)
            target_sim = target_sim_breakdown.total_similarity
            # Compare the advert photo with every other house on the street (one view per
            # house, aimed at it). The comparison is the *most similar* other house.
            target_door = top_ray.epc_primary_number if top_ray is not None else None
            target_uprn = top_ray.uprn if top_ray is not None else None
            # The suggested house's door for keeping it out of the neighbour list. When the
            # ray's building has no EPC the door shown as the target is Street View's own
            # (reverse geocode); it is used here only to exclude, never to pick the house.
            self_door, self_street = target_door, None
            if self_door is None and pano_graph.inferred_door_number is not None:
                self_door = int(pano_graph.inferred_door_number)
                self_street = (
                    normalise_address(pano_graph.reverse_address).street_key
                    if pano_graph.reverse_address else stored_street
                ) or stored_street
            # Candidates: the houses the evidence points at (the door Street View faces,
            # the nearest certificates, Google's door, EPC band, MEES certificate,
            # licensed doors) and a few either side of each, instead of every house
            # near the pin.
            seeds = candidate_seeds(
                conn, pin_lat=pin_lat, pin_lng=pin_lng, listing_street=stored_street,
                listing_outward=stored_outward, advert_band=stored_band, flag_kinds=flag_kinds,
                ray_candidates=ray_candidates, top_ray=top_ray, reverse_door=pano_graph.inferred_door_number,
            )
            if door_pick is not None:
                dn = door_pick[1]
                seeds = [CandidateSeed("door_number", str(dn["street_key"]), str(dn["outward"]),
                                       int(door_pick[0]["number"]), str(dn["uprn"]))] + seeds
            houses = seeded_candidate_houses(conn, seeds, pin_lat=pin_lat, pin_lng=pin_lng)
            if not houses:  # no seed lands on a numbered street: fall back to houses near the pin
                houses = street_houses_near(
                    conn, lat=pin_lat, lng=pin_lng, street_key=stored_street,
                    postcode_outward=stored_outward, radius_m=sweep_radius_m,
                )
            house_views = sweep_street_houses(
                pano_graph, houses, openrent_exterior_image=best_ext_img, pitch_deg=pitch,
                vision_model=model, cache_dir=listing_cache, client=http,
            )
            house_views, trained_cal = apply_trained_scores(house_views, best_ext_img)
            if trained_cal is not None:
                trained = trained_decision(house_views, target_uprn=target_uprn, target_door=target_door,
                                           cal=trained_cal)
            other_views = [
                v for v in house_views
                if not is_suggested_house(v, target_uprn=target_uprn, target_door=self_door, target_street=self_street)
            ]
            if not other_views:
                # No numbered houses known on this street: fall back to panoramas down the street.
                contrast_evals = find_contrasting_street_houses(
                    pano_graph,
                    target_heading_deg=heading,
                    target_pitch_deg=pitch,
                    target_sv_image=target_sv_img,
                    openrent_exterior_image=best_ext_img,
                    vision_model=model,
                    cache_dir=listing_cache,
                    client=http,
                    max_candidates=3,
                )
                other_views = [
                    SweepFrontage(panoid=e.panoid, lat=e.lat, lng=e.lng, heading_deg=e.camera_heading_deg,
                                  similarity=e.similarity_to_openrent, orb_inliers=0, image_path=e.image_path,
                                  door=e.inferred_door_number, address=e.reverse_address)
                    for e in contrast_evals if e.similarity_to_openrent is not None
                ]
            hardest = max(other_views, key=lambda v: v.similarity, default=None)
            if hardest is not None:
                contrast_panoid = hardest.panoid
                contrast_address = hardest.address or (f"door {hardest.door}" if hardest.door is not None else None)
                if hardest.image_path and Path(hardest.image_path).exists():
                    (listing_cache / "contrast_sv.jpg").write_bytes(Path(hardest.image_path).read_bytes())
                contrast_sim = hardest.similarity
                contrast_margin = round(target_sim - contrast_sim, 4)

            if trained is not None and trained["target"] is not None:
                is_confirmed_frontage = trained["confirmed"] == trained["target"]
            else:
                is_confirmed_frontage = is_confirmed_frontage_match(target_sim, contrast_margin)

        cluster_info = candidate_cluster_summary(conn, house_views) if house_views else None

        # 6b. Street sweep: look for the advertised house among every house on the street.
        match_source = "pin_target" if is_confirmed_frontage else None
        sweep_note: str | None = None
        sweep_winner: SweepFrontage | None = None
        door_number_confirmed = False
        if street_sweep and has_exterior and best_ext_img is not None and not is_confirmed_frontage:
            def _rank_sweep(
                views: list[SweepFrontage],
                trained_state: dict[str, Any] | None,
            ) -> tuple[SweepFrontage | None, float | None, list[SweepFrontage], SweepFrontage | None]:
                if trained_state is not None:
                    order = sorted(range(len(views)), key=lambda i: -trained_state["posterior"][i])
                    ranked_v = [views[i] for i in order]
                    win_v = views[trained_state["confirmed"]] if trained_state["confirmed"] is not None else None
                    ru_v = ranked_v[1].similarity if len(ranked_v) > 1 else None
                else:
                    win_v, ru_v = pick_sweep_match(views, other_similarities=[])
                    ranked_v = sorted(views, key=lambda x: -x.similarity)
                num_v = None
                if door_pick is not None:
                    num_v = next((v for v in views if v.uprn == str(door_pick[1]["uprn"])), None) or next(
                        (v for v in views if v.door == int(door_pick[0]["number"])
                         and v.street_key == door_pick[1]["street_key"]), None)
                if num_v is not None:
                    others = [v.similarity for v in views if v is not num_v and v.similarity == v.similarity]
                    best_other = max(others) if others else None
                    contradicted = num_v.similarity < REFUTE_MAX_SIMILARITY or (
                        best_other is not None and num_v.similarity - best_other < REFUTE_MARGIN)
                    if not contradicted:
                        win_v, ru_v = num_v, best_other
                        ranked_v = [num_v] + sorted((v for v in views if v is not num_v),
                                                    key=lambda x: -x.similarity)
                return win_v, ru_v, ranked_v, num_v

            sweep = house_views
            winner, runner_up, ranked, number_view = _rank_sweep(sweep, trained)
            widened_sweep = False
            if winner is None and stored_street and stored_outward:
                extra_houses = expanded_street_candidates(
                    conn,
                    street_key=stored_street,
                    postcode_outward=stored_outward,
                    pin_lat=pin_lat,
                    pin_lng=pin_lng,
                    exclude_uprns={str(h["uprn"]) for h in houses} | {str(v.uprn) for v in house_views if v.uprn},
                    default_step=int(houses[0].get("step", 2)) if houses else 2,
                )
                if extra_houses:
                    extra_views = sweep_street_houses(
                        pano_graph, extra_houses, openrent_exterior_image=best_ext_img, pitch_deg=pitch,
                        vision_model=model, cache_dir=listing_cache, client=http,
                        max_extra_panos=WIDE_SWEEP_MAX_EXTRA_PANOS, existing_views=house_views,
                    )
                    if extra_views:
                        widened_sweep = True
                        house_views = house_views + extra_views
                        house_views, trained_cal = apply_trained_scores(house_views, best_ext_img)
                        if trained_cal is not None:
                            trained = trained_decision(
                                house_views, target_uprn=target_uprn, target_door=target_door, cal=trained_cal,
                            )
                        cluster_info = candidate_cluster_summary(conn, house_views)
                        other_views = [
                            v for v in house_views
                            if not is_suggested_house(v, target_uprn=target_uprn, target_door=self_door,
                                                      target_street=self_street)
                        ]
                        hardest = max(other_views, key=lambda v: v.similarity, default=None)
                        if hardest is not None:
                            contrast_panoid = hardest.panoid
                            contrast_address = hardest.address or (f"door {hardest.door}" if hardest.door is not None else None)
                            if hardest.image_path and Path(hardest.image_path).exists():
                                (listing_cache / "contrast_sv.jpg").write_bytes(Path(hardest.image_path).read_bytes())
                            contrast_sim = hardest.similarity
                            contrast_margin = round(target_sim - contrast_sim, 4) if target_sim is not None else None
                        sweep = house_views
                        winner, runner_up, ranked, number_view = _rank_sweep(sweep, trained)

            seed_desc = ", ".join(
                f"{src} {', '.join(str(x.door) for x in seeds if x.source == src)}"
                for src in dict.fromkeys(x.source for x in seeds)
            )
            sweep_prefix = "STREET SWEEP (expanded along street)" if widened_sweep else "STREET SWEEP"
            sweep_note = (
                (f"{sweep_prefix}: compared the advert photo with {len(sweep)} houses: the doors the evidence "
                 f"points at ({seed_desc}) and up to {SEED_WINDOW_HOUSES} either side"
                 if seeds else
                 f"{sweep_prefix}: compared the advert photo with {len(sweep)} houses on the street within "
                 f"{sweep_radius_m:.0f} m")
                + (f" (best {ranked[0].address or ranked[0].door} S={ranked[0].similarity:.3f}" if ranked else "")
                + (f", next {ranked[1].address or ranked[1].door} S={ranked[1].similarity:.3f})" if len(ranked) > 1 else (")" if ranked else ""))
            )
            if winner is not None and runner_up is not None:
                sweep_winner = winner
                old_target = listing_cache / "target_sv.jpg"
                if old_target.exists():
                    (listing_cache / "first_candidate_sv.jpg").write_bytes(old_target.read_bytes())
                winner_img = Image.open(winner.image_path).convert("RGB")
                winner_img.save(old_target, format="JPEG", quality=90)
                target_sv_img = winner_img
                ru = ranked[1]
                if ru.image_path and Path(ru.image_path).exists():
                    (listing_cache / "contrast_sv.jpg").write_bytes(Path(ru.image_path).read_bytes())
                contrast_address = ru.address or (f"door {ru.door}" if ru.door is not None else "same street")
                contrast_panoid = ru.panoid
                contrast_sim = runner_up
                sweep_note += (
                    f" | STREET SWEEP MATCH: {winner.address or winner.door} S={winner.similarity:.3f} beats every other "
                    f"house by {winner.similarity - runner_up:+.3f}; first suggested house S={target_sim:.3f}"
                )
                target_sim = winner.similarity
                contrast_margin = round(winner.similarity - runner_up, 4)
                heading = winner.heading_deg
                w_rays = raycast_uprn_candidates(
                    conn, sv_lat=winner.lat, sv_lng=winner.lng, sv_heading_deg=winner.heading_deg,
                )
                top_ray = next((r for r in w_rays if r.uprn == winner.uprn), None)
                ray_candidates = w_rays
                is_confirmed_frontage = True
                door_number_confirmed = number_view is not None and winner is number_view
                same_as_first = door_number_confirmed and (
                    (target_uprn and winner.uprn == target_uprn) or (target_door is not None and winner.door == target_door))
                # The first suggested house turned out right: its own findings stand ("pin_target").
                match_source = "pin_target" if same_as_first else ("door_number" if door_number_confirmed else "street_sweep")
                pano_graph = StreetViewPanoGraph(
                    panoid=winner.panoid, lat=winner.lat, lng=winner.lng,
                    reverse_address=winner.address, reverse_locality=pano_graph.reverse_locality,
                    inferred_door_number=winner.door, default_heading_deg=winner.heading_deg,
                    neighbors=pano_graph.neighbors,
                )

        # 7. Fuse Geometric Ray + Reverse-Geocode Door Lookup + Local Vision Contrastive Signals
        p_after = p_identity_before
        status = "confirmed_match" if has_exterior else "no_exterior_photo"
        ev_parts: list[str] = []

        if door_pick is not None:
            rd, dd = door_pick
            ev_parts.append(
                f"ADVERT SHOWS DOOR NUMBER: {rd['number']}{rd['suffix']} read in {', '.join(rd['photos'][:2])} "
                f"(OCR {rd['conf']:.2f}); {dd['address']} is {dd['dist_m']} m from the pin"
                + ("; Street View of that door agrees with the advert photo" if door_number_confirmed else
                   "; Street View could not confirm the frontage, so the door is used for the register and EPC "
                   "lookups but not as a confirmed match")
            )
        # Determine the resolved door number and address from camera raycast or Street View
        resolved_door: int | None = None
        resolved_address: str | None = None
        if sweep_winner is not None:
            resolved_door = sweep_winner.door
            resolved_address = sweep_winner.address
        elif door_pick is not None:
            # The advert's own photo shows this number: it outranks the pin's geometry even
            # where Street View couldn't confirm the frontage (blocked or badly aimed views).
            resolved_door = int(door_pick[0]["number"])
            resolved_address = str(door_pick[1]["address"])
        elif top_ray is not None and top_ray.epc_primary_number is not None:
            resolved_door = int(top_ray.epc_primary_number)
            resolved_address = top_ray.epc_address
        elif pano_graph.inferred_door_number is not None:
            resolved_door = int(pano_graph.inferred_door_number)
            resolved_address = pano_graph.reverse_address

        target_display_address = (
            resolved_address
            or (f"{resolved_door} {stored_street.title()}" if (resolved_door and stored_street) else None)
            or pano_graph.reverse_address
            or "Target Building"
        )
        if resolved_door is not None and target_display_address:
            ev_parts.append(f"Target building door: '{target_display_address}' (door {resolved_door})")
        elif pano_graph.reverse_address:
            ev_parts.append(f"Street View reverse-geocode: '{pano_graph.reverse_address}' (pano {pano_graph.panoid[:10]}…)")

        # Cross-check resolved door number directly against epc_records and licences
        sv_door_epc_bands: list[str] = []
        sv_door_has_fg_epc = False
        # None until the register lookup actually runs: an unchecked door isn't "unlicensed".
        sv_door_has_licence: bool | None = None
        sv_door_licence_holder: str | None = None
        if resolved_door is not None and stored_outward:
            try:
                norm_sv = normalise_address(f"{target_display_address}, {stored_outward}")
                s_key = stored_street or norm_sv.street_key
                if s_key:
                    epc_door_df = conn.execute(
                        """
                        SELECT address_raw, current_band, habitable_rooms, total_floor_area
                        FROM epc_records
                        WHERE postcode_outward = ? AND street_key = ? AND primary_number = ?
                        ORDER BY lodgement_date DESC NULLS LAST
                        """,
                        [stored_outward, s_key, resolved_door],
                    ).fetchdf()
                    if not epc_door_df.empty:
                        sv_door_epc_bands = [
                            str(b).upper()
                            for b in epc_door_df["current_band"].dropna().tolist()
                            if str(b).strip()
                        ]
                        sv_door_has_fg_epc = any(b in ("F", "G") for b in sv_door_epc_bands)
                        top_epc_row = epc_door_df.iloc[0]
                        ev_parts.append(
                            f"Exact SV Door EPC Lookup ({resolved_door} {s_key.title()}, {stored_outward}): "
                            f"Band {'/'.join(dict.fromkeys(sv_door_epc_bands))} "
                            f"(rooms={top_epc_row.get('habitable_rooms')}, area={top_epc_row.get('total_floor_area')}m²)"
                        )
                    lic_door_df = conn.execute(
                        """
                        SELECT address_raw, licence_holder
                        FROM licences
                        WHERE postcode_outward = ? AND street_key = ? AND primary_number = ?
                        """,
                        [stored_outward, s_key, resolved_door],
                    ).fetchdf()
                    sv_door_has_licence = not lic_door_df.empty
                    if sv_door_has_licence:
                        sv_door_licence_holder = str(lic_door_df.iloc[0].get("licence_holder") or "Licensed")
                        # Never the holder's name: this text is published (privacy).
                        ev_parts.append("Exact SV Door Licence Lookup: Licensed on council register")
            except Exception:
                pass

        # Check if camera ray + pin hit a closer non-EPC UPRN that refutes an across-the-street EPC jump
        refuted_epc_jump = False
        nearest_epc_cand = min(
            (c for c in ray_candidates if c.has_epc),
            key=lambda c: c.dist_from_pin_m,
            default=None,
        )
        if top_ray is not None:
            ev_parts.append(
                f"Camera ray ({heading:.0f}°) hits UPRN {top_ray.uprn} "
                f"(forward {top_ray.forward_dist_m:.1f}m, lateral {top_ray.lateral_offset_m:.1f}m, "
                f"pin dist {top_ray.dist_from_pin_m:.1f}m, has_epc={top_ray.has_epc})"
            )
            has_epc_further = (
                nearest_epc_cand is not None
                and nearest_epc_cand.dist_from_pin_m > top_ray.dist_from_pin_m + 1.5
            )
            if (
                not top_ray.has_epc
                and top_ray.dist_from_pin_m <= 8.0
                and top_ray.lateral_offset_m <= 7.0
                and (
                    has_epc_further
                    or "closer than EPC-matched UPRN" in flag_ev_str
                    or "nearest overall UPRN" in flag_ev_str
                )
            ):
                refuted_epc_jump = True
            elif (
                top_ray.has_epc
                # The advert's Street View must be at the property: a view tens or
                # hundreds of metres from the map pin says nothing about its door.
                and top_ray.dist_from_pin_m <= 25.0
                and pano_graph.inferred_door_number is not None
                and top_ray.epc_primary_number is not None
                and abs(pano_graph.inferred_door_number - top_ray.epc_primary_number) >= 4
            ):
                refuted_epc_jump = True

        if has_exterior and target_sim is not None:
            ev_parts.append(
                f"LocalVision exterior photo (conf={best_ext_score.confidence:.2f}): "
                f"S(OpenRent, TargetSV)={target_sim:.3f}"
                + (
                    f" vs Contrast '{contrast_address or contrast_panoid}' "
                    f"S={contrast_sim:.3f} (margin={contrast_margin:+.3f})"
                    if contrast_sim is not None and contrast_margin is not None
                    else ""
                )
            )

        if sweep_note:
            ev_parts.append(sweep_note)

        is_numbered_listing = bool(
            stored_primary_number is not None
            and resolved_door is not None
            and stored_primary_number == resolved_door
        )

        is_frontage_mismatch, is_partial_terrace_match = classify_frontage_comparison(
            has_exterior=has_exterior,
            target_sim=target_sim,
            contrast_margin=contrast_margin,
            is_confirmed_frontage=is_confirmed_frontage,
        )
        if trained is not None and trained["target"] is not None and not is_confirmed_frontage and has_exterior:
            is_frontage_mismatch = bool(trained["target_ruled_out"])
            is_partial_terrace_match = not is_frontage_mismatch
        if trained is not None and house_views:
            post = trained["posterior"]
            top_v = house_views[trained["top"]]
            ev_parts.append(
                f"TRAINED MATCHER: most likely {top_v.address or top_v.door} (p={post[trained['top']]:.2f} over "
                f"{len(post)} houses; a single house is confirmed at p>={trained['p_confirm']})"
                + (f"; suggested house p={post[trained['target']]:.2f}" if trained["target"] is not None else "")
            )

        if is_confirmed_frontage:
            status = "confirmed_match"
            p_after = round(min(0.96, max(p_identity_before, 0.92)), 4)
            ev_parts.append(
                "CONFIRMED TARGET FRONTAGE: OpenRent exterior photo matches Street View "
                "target frontage with high structural fidelity and positive discriminative margin over down-street contrast house."
            )
            if sv_door_has_fg_epc:
                ev_parts.append(
                    f"CONFIRMED MEES BREACH: Matched target building '{target_display_address}' "
                    f"holds an EPC rated Band {'/'.join(dict.fromkeys(sv_door_epc_bands))}."
                )
        elif is_numbered_listing and sv_door_has_fg_epc:
            status = "confirmed_match"
            p_after = round(min(0.96, max(p_identity_before, 0.91)), 4)
            ev_parts.append(
                f"CONFIRMED EXACT DOOR & MEES BREACH: Listing-advertised door "
                f"'{target_display_address}' matches an EPC rated Band {'/'.join(dict.fromkeys(sv_door_epc_bands))}."
            )
        elif sv_door_epc_bands and not sv_door_has_fg_epc and (is_confirmed_frontage or is_numbered_listing or (top_ray is not None and top_ray.dist_from_pin_m <= 4.0)):
            status = "refuted_wrong_uprn"
            p_after = round(max(0.15, p_identity_before * 0.40), 4)
            if sv_door_has_licence:
                ev_parts.append(
                    f"REFUTED NEIGHBOUR IMPUTATION (COMPLIANT & LICENSED): Exact SV door '{target_display_address}' "
                    f"is EPC Band {'/'.join(dict.fromkeys(sv_door_epc_bands))} and holds a council HMO licence."
                )
            else:
                ev_parts.append(
                    f"REFUTED MEES BREACH: Exact SV door '{target_display_address}' "
                    f"is EPC Band {'/'.join(dict.fromkeys(sv_door_epc_bands))} (compliant with MEES minimum Band E floor)."
                )
        elif is_frontage_mismatch:
            status = "refuted_wrong_uprn"
            p_after = round(max(0.20, p_identity_before * 0.50), 4)
            margin_note = f", margin={contrast_margin:+.3f}" if contrast_margin is not None else ""
            ev_parts.append(
                f"FRONTAGE MISMATCH: OpenRent exterior photo does not match target Street View "
                f"frontage (S={target_sim:.3f}{margin_note})."
            )
        elif top_ray is not None and top_ray.has_epc and top_ray.epc_rating and top_ray.epc_rating.upper() not in ("F", "G") and "mees_breach" in flag_ev_str:
            status = "refuted_wrong_uprn"
            p_after = round(max(0.15, p_identity_before * 0.40), 4)
            ev_parts.append(
                f"REFUTED MEES BREACH: Ray-confirmed building UPRN {top_ray.uprn} "
                f"({top_ray.epc_address or 'door'}) is EPC Band {top_ray.epc_rating} (compliant with MEES minimum Band E floor)."
            )
        elif refuted_epc_jump:
            status = "refuted_wrong_uprn"
            p_after = round(max(0.15, p_identity_before * 0.45), 4)
            ev_parts.append(
                "REFUTED EPC IMPUTATION: Street View camera ray & pin align with closer "
                f"building {top_ray.uprn if top_ray else ''} "
                f"({(top_ray.epc_address if top_ray else None) or 'unlinked door'}), "
                "not the nearest Band F/G EPC neighbour."
            )
        elif is_partial_terrace_match:
            status = "ambiguous_terrace"
            p_after = p_identity_before
            ev_parts.append(
                "PARTIAL FRONTAGE MATCH (TERRACE/ANGLE UNCERTAINTY): OpenRent exterior photo resembles "
                f"target Street View frontage more than neighbour control, but falls below the confirmation rule "
                f"(S>={CONFIRM_MIN_SIMILARITY:.2f} and margin>={CONFIRM_MIN_MARGIN:.2f})."
            )
        elif top_ray is not None and top_ray.lateral_offset_m <= 5.0 and top_ray.dist_from_pin_m <= 8.0:
            status = "confirmed_match" if is_confirmed_frontage else "ray_confirmed_no_exterior_photo"
            p_after = round(min(0.86, max(p_identity_before, p_identity_before + 0.14)), 4)
            if not has_exterior:
                ev_parts.append(
                    "Interior-only OpenRent gallery (filtered by LocalVision Stage-1); "
                    "Street View camera ray & reverse-geocode confirm building sightline."
                )
        else:
            status = "ambiguous_terrace"
            p_after = p_identity_before

        return StreetViewVerificationResult(
            listing_id=listing_id,
            status=status,
            openrent_sv_lat=round(pano_graph.lat, 6),
            openrent_sv_lng=round(pano_graph.lng, 6),
            openrent_sv_heading=round(heading, 2),
            openrent_sv_pitch=round(pitch, 2),
            panoid=pano_graph.panoid,
            sv_reverse_address=target_display_address,
            inferred_door_number=resolved_door,
            ray_confirmed_uprn=top_ray.uprn if top_ray else None,
            ray_lateral_offset_m=top_ray.lateral_offset_m if top_ray else None,
            ray_forward_dist_m=top_ray.forward_dist_m if top_ray else None,
            has_exterior_photo=has_exterior,
            exterior_photo_url=best_ext_score.photo_url if (has_exterior and best_ext_score) else None,
            exterior_confidence=best_ext_score.confidence if best_ext_score else None,
            target_similarity=target_sim,
            contrast_panoid=contrast_panoid,
            contrast_address=contrast_address,
            contrast_similarity=contrast_sim,
            contrast_margin=contrast_margin,
            p_identity_before=round(p_identity_before, 4),
            p_identity_after=round(p_after, 4),
            evidence_summary=" | ".join(ev_parts),
            match_source=match_source if status == "confirmed_match" else None,
            door_licensed=sv_door_has_licence if resolved_door is not None else None,
            door_epc_bands="/".join(dict.fromkeys(sv_door_epc_bands)) or None,
            candidate_cluster=json.dumps(cluster_info) if cluster_info else None,
            target_sv_image_path=str(target_sv_path) if target_sv_path.exists() else None,
            contrast_sv_image_path=str(listing_cache / "contrast_sv.jpg")
            if (listing_cache / "contrast_sv.jpg").exists()
            else None,
            openrent_ext_image_path=str(best_ext_path) if (best_ext_path and best_ext_path.exists()) else None,
        )
    finally:
        if own_client:
            http.close()


def verify_high_priority_candidates(
    conn: duckdb.DuckDBPyConnection,
    *,
    limit: int = 12,
    min_p_joint: float = 0.45,
    cache_root: Path = Path("data/streetview_cache"),
    persist: bool = True,
) -> list[StreetViewVerificationResult]:
    """Identify the top high-priority listings in `conn` that satisfy
    `needs_streetview_confirmation`, run `verify_listing_via_streetview` on
    each, and persist the results into `streetview_verifications`.
    """
    runs_df = list_pipeline_runs(conn)
    if runs_df.empty:
        return []
    base_run = str(runs_df.iloc[0]["base_run_id"])
    run_ids_df = conn.execute(
        "SELECT DISTINCT run_id FROM flags WHERE run_id = ? OR run_id LIKE ?",
        [base_run, f"{base_run}-%"],
    ).fetchdf()
    run_ids = [str(r) for r in run_ids_df["run_id"].tolist()] or [base_run]

    rollup = property_rollup(
        conn,
        run_ids=run_ids,
        min_score=min_p_joint,
        top_n=250,
        min_severity="review",
    )
    if rollup.empty:
        return []

    # Check primary_number per listing
    pnum_df = conn.execute(
        "SELECT listing_id, max_by(primary_number, seen) AS primary_number FROM listings GROUP BY listing_id"
    ).fetchdf()
    pnum_by_id = {
        str(r["listing_id"]): (int(r["primary_number"]) if pd.notna(r["primary_number"]) else None)
        for r in pnum_df.to_dict("records")
    }

    candidates: list[tuple[str, float, float, str, bool]] = []
    for row in rollup.to_dict("records"):
        lid = str(row["listing_id"])
        reasons_str = str(row.get("reasons") or "")
        # Skip text-only discriminatory_terms flags that have no building-linked breach
        has_building_flag = any(
            k in reasons_str
            for k in (
                "mees_breach",
                "room_count_inflation",
                "no_licence_mandatory",
                "no_licence_additional",
                "no_licence_selective",
            )
        )
        if not has_building_flag:
            continue

        p_jt = float(row.get("max_p_joint") or 0.0)
        p_id = float(row.get("top_p_identity") or 0.55) if pd.notna(row.get("top_p_identity")) else 0.55
        sev = str(row.get("top_severity") or "review")
        ev_str = str(row.get("top_evidence") or "")
        has_closer = _CLOSER_UPRN_EVIDENCE_RE.search(ev_str) is not None
        p_num = pnum_by_id.get(lid)

        if needs_streetview_confirmation(
            p_joint=p_jt,
            p_identity=p_id,
            severity=sev,
            primary_number=p_num,
            has_closer_non_epc_uprn=has_closer,
            min_p_joint=min_p_joint,
        ):
            candidates.append((lid, p_jt, p_id, sev, has_closer))

    # Prioritize competing-UPRN / strong building breaches first
    candidates.sort(key=lambda x: (0 if x[4] else 1, 0 if x[3] == "strong" else 1, -x[1]))
    selected = [(c[0], c[1], c[2], c[3]) for c in candidates[:limit]]

    vision_model = LocalFrontageVisionModel()
    results: list[StreetViewVerificationResult] = []
    with requests.Session() as client:
        client.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
                )
            }
        )
        for lid, _p_jt, p_id, _sev in selected:
            res = verify_listing_via_streetview(
                conn,
                listing_id=lid,
                p_identity_before=p_id,
                cache_root=cache_root,
                vision_model=vision_model,
                client=client,
            )
            results.append(res)

    if persist and results:
        upsert_streetview_verifications(conn, [r.to_store_row() for r in results])

    return results
