"""Offline unit tests for `landlord_radar.streetview` (`Part A`)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from landlord_radar.store import (
    connect,
    load_streetview_verifications,
    upsert_streetview_verifications,
)
from landlord_radar.streetview import (
    LocalFrontageVisionModel,
    StreetViewPanoGraph,
    needs_streetview_confirmation,
    parse_openrent_visual_profile_html,
    parse_single_image_search_response,
    raycast_uprn_candidates,
    select_down_street_candidates,
    select_facade_heading,
)
from landlord_radar.uprn import wgs84_to_osgb36
import numpy as np


def _make_exterior_brick_house_image(
    *,
    brick_rgb: tuple[int, int, int] = (168, 76, 58),
    window_cols: int = 3,
    shift_x: int = 0,
) -> Image.Image:
    """Create a realistic synthetic UK brick terrace frontage image with blue/cloud
    sky in the upper frame, rectilinear white-framed windows, and dark tarmac ground.
    """
    img = Image.new("RGB", (384, 288), (145, 188, 232))  # Outdoor blue-cyan sky
    draw = ImageDraw.Draw(img)

    # Slate pitched roof
    draw.rectangle([20 + shift_x, 68, 364 + shift_x, 96], fill=(82, 86, 94))
    # Brick facade body with subtle mortar course lines
    draw.rectangle([24 + shift_x, 96, 360 + shift_x, 228], fill=brick_rgb)
    for y in range(100, 226, 6):
        draw.line([(24 + shift_x, y), (360 + shift_x, y)], fill=(190, 175, 165), width=1)

    # Rectilinear windows across upper and lower storeys
    col_step = 280 // max(1, window_cols)
    for c in range(window_cols):
        wx = 48 + shift_x + c * col_step
        # Upper floor window
        draw.rectangle([wx, 112, wx + 44, 154], outline=(242, 245, 248), fill=(42, 56, 72), width=3)
        draw.line([(wx + 22, 112), (wx + 22, 154)], fill=(242, 245, 248), width=2)
        # Ground floor window / door
        if c == 0:
            draw.rectangle([wx, 168, wx + 36, 226], outline=(240, 240, 240), fill=(35, 95, 65), width=3)
        else:
            draw.rectangle([wx, 168, wx + 48, 212], outline=(242, 245, 248), fill=(42, 56, 72), width=3)

    # Hedge + tarmac ground plane in bottom third
    draw.rectangle([0, 224, 384, 246], fill=(54, 118, 48))
    draw.rectangle([0, 246, 384, 288], fill=(74, 76, 80))
    return img


def _make_contrasting_render_house_image() -> Image.Image:
    """Create a contrasting white-pebbledash / cream-rendered detached house
    with wide arched garage and no red brickwork.
    """
    img = Image.new("RGB", (384, 288), (150, 192, 235))
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 82, 354, 226], fill=(232, 228, 214))  # Cream/white render
    # Single large horizontal garage + circular feature
    draw.rectangle([55, 165, 195, 225], fill=(110, 125, 145), outline=(60, 70, 80), width=2)
    draw.ellipse([235, 115, 310, 190], fill=(70, 85, 100), outline=(40, 45, 55), width=3)
    draw.rectangle([0, 226, 384, 288], fill=(82, 84, 88))
    return img


def _make_interior_bedroom_image() -> Image.Image:
    """Create a warm-lit indoor bedroom photo (cream ceiling, beige walls, wooden bed)."""
    img = Image.new("RGB", (384, 288), (228, 206, 172))  # Warm tungsten indoor ceiling/wall
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 195, 384, 288], fill=(158, 114, 72))  # Indoor wood floor
    draw.rectangle([70, 145, 310, 235], fill=(205, 185, 175), outline=(120, 85, 55), width=3)  # Bed
    return img


def test_needs_streetview_confirmation_gating() -> None:
    # High-priority + missing door number / p_identity < 1.0 -> True
    assert needs_streetview_confirmation(
        p_joint=0.62,
        p_identity=0.63,
        severity="strong",
        primary_number=None,
        has_closer_non_epc_uprn=True,
    ) is True

    # Already 100% exact door number match with no competing closer UPRN -> False
    assert needs_streetview_confirmation(
        p_joint=0.85,
        p_identity=1.0,
        severity="strong",
        primary_number=289,
        has_closer_non_epc_uprn=False,
    ) is False

    # Low-priority review flag -> False even if door number missing
    assert needs_streetview_confirmation(
        p_joint=0.22,
        p_identity=0.50,
        severity="review",
        primary_number=None,
        has_closer_non_epc_uprn=False,
    ) is False


def test_parse_openrent_visual_profile_html() -> None:
    html = """
    <html>
      <body>
        <a class="lightbox_item" href="//imagescdn.openrent.co.uk/listings/999/front.jpg" title="Front Exterior">
          <img src="//imagescdn.openrent.co.uk/listings/999/front_thumb.jpg" alt="Front of House" />
        </a>
        <a class="lightbox_item" href="//imagescdn.openrent.co.uk/listings/999/bed1.jpg">
          <img src="//imagescdn.openrent.co.uk/listings/999/bed1_thumb.jpg" alt="Bedroom 1" />
        </a>
        <div id="map"
             data-lat="51.584476"
             data-lng="-0.002975"
             data-streetview-lat="51.584405"
             data-streetview-lng="-0.003084"
             data-streetview-heading="55.12"
             data-streetview-pitch="4.5"
             data-streetview-zoom="1">
        </div>
      </body>
    </html>
    """
    prof = parse_openrent_visual_profile_html(
        html, listing_id="openrent-999", url="https://www.openrent.co.uk/999"
    )
    assert prof.listing_id == "openrent-999"
    assert prof.map_lat == pytest.approx(51.584476)
    assert prof.sv_lat == pytest.approx(51.584405)
    assert prof.sv_heading == pytest.approx(55.12)
    assert prof.sv_pitch == pytest.approx(4.5)
    assert len(prof.photo_urls) == 2
    assert prof.photo_urls[0] == "https://imagescdn.openrent.co.uk/listings/999/front.jpg"
    assert prof.photo_captions[0] == "Front of House"


def test_parse_single_image_search_response_and_down_street_selection() -> None:
    synthetic_rpc = [
        [0],
        [
            2,
            [2, "PANO_TARGET_1234567890"],
            None,
            [None, None, [["2 Ferndale Ave", "en"], ["London, England", "en"]]],
            None,
            [
                [
                    None,
                    [[None, None, 51.584405, -0.003084], [13.9], [160.3, 89.2, 0.2]],
                ]
            ],
        ],
        [43.4, 88.2, 0.0],
        None,
        [
            [
                [2, "PANO_TARGET_1234567890"],
                [[None, None, 51.584405, -0.003084]],
                None,
                [
                    [
                        [[2, "PANO_NEAR_6M"], [[None, None, 51.584450, -0.003084]]],
                        [[2, "PANO_CONTRAST_30M"], [[None, None, 51.584675, -0.003084]]],
                        [[2, "PANO_CONTRAST_45M"], [[None, None, 51.584810, -0.003084]]],
                    ]
                ],
            ]
        ],
    ]
    graph = parse_single_image_search_response(
        synthetic_rpc, query_lat=51.584476, query_lng=-0.002975
    )
    assert graph is not None
    assert graph.panoid == "PANO_TARGET_1234567890"
    assert graph.reverse_address == "2 Ferndale Ave"
    assert graph.inferred_door_number == 2
    assert len(graph.neighbors) == 3

    down_street = select_down_street_candidates(graph, min_dist_m=18.0, max_dist_m=60.0)
    assert len(down_street) == 2
    assert down_street[0].panoid == "PANO_CONTRAST_30M"
    assert 25.0 <= down_street[0].distance_m <= 35.0


def test_local_vision_model_exterior_classifier_and_contrastive_matching() -> None:
    model = LocalFrontageVisionModel()

    ext_openrent = _make_exterior_brick_house_image(brick_rgb=(168, 76, 58), window_cols=3, shift_x=0)
    sv_target = _make_exterior_brick_house_image(brick_rgb=(164, 74, 56), window_cols=3, shift_x=4)
    sv_contrast = _make_contrasting_render_house_image()
    indoor_bed = _make_interior_bedroom_image()

    score_ext = model.classify_exterior_photo(ext_openrent, caption="Front of house")
    score_in = model.classify_exterior_photo(indoor_bed, caption="Bedroom 1")

    assert score_ext.is_exterior is True
    assert score_in.is_exterior is False
    assert score_ext.confidence > score_in.confidence + 0.30

    sim_target = model.compare_frontages(ext_openrent, sv_target)
    sim_contrast = model.compare_frontages(ext_openrent, sv_contrast)
    margin = sim_target.total_similarity - sim_contrast.total_similarity

    assert sim_target.total_similarity >= 0.70
    assert margin >= 0.15


def test_raycast_uprn_candidates_and_store_roundtrip(tmp_path: Path) -> None:
    conn = connect(tmp_path / "test_sv.duckdb")
    try:
        cam_lat, cam_lng = 53.419559, -1.463119
        # Target house directly at 27 deg bearing (94 Norwood Rd, non-EPC UPRN)
        t_lat, t_lng = 53.419630, -1.463060
        # Across-the-street EPC house behind/side of camera (67 Norwood Rd)
        o_lat, o_lng = 53.419420, -1.463380

        e_arr, n_arr = wgs84_to_osgb36(np.array([t_lat, o_lat]), np.array([t_lng, o_lng]))
        conn.execute(
            "INSERT INTO uprn_points (uprn, easting, northing, lat, lng) VALUES (?, ?, ?, ?, ?), (?, ?, ?, ?, ?)",
            [
                "100051043392",
                float(e_arr[0]),
                float(n_arr[0]),
                t_lat,
                t_lng,
                "100051043370",
                float(e_arr[1]),
                float(n_arr[1]),
                o_lat,
                o_lng,
            ],
        )
        conn.execute(
            """
            INSERT INTO epc_records (
                lmk_key, uprn, address_raw, street_key, primary_number,
                postcode_outward, postcode_inward, current_band,
                lodgement_date
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                "epc-67",
                "100051043370",
                "67 Norwood Road, S5 7BD",
                "NORWOOD ROAD",
                67,
                "S5",
                "7BD",
                "G",
                "2023-05-01",
            ],
        )

        cands = raycast_uprn_candidates(
            conn,
            sv_lat=cam_lat,
            sv_lng=cam_lng,
            sv_heading_deg=26.5,
            pin_lat=t_lat,
            pin_lng=t_lng,
        )
        assert len(cands) == 2
        assert cands[0].uprn == "100051043392"
        assert cands[0].has_epc is False
        assert cands[0].lateral_offset_m < 3.0

        # Test persistence round-trip
        n_saved = upsert_streetview_verifications(
            conn,
            [
                {
                    "listing_id": "openrent-2964726",
                    "status": "refuted_wrong_uprn",
                    "openrent_sv_lat": cam_lat,
                    "openrent_sv_lng": cam_lng,
                    "openrent_sv_heading": 26.5,
                    "openrent_sv_pitch": 0.0,
                    "panoid": "X3Lve5u4D4gB60bG3k2kJQ",
                    "sv_reverse_address": "94 Norwood Rd",
                    "inferred_door_number": 94,
                    "ray_confirmed_uprn": "100051043392",
                    "ray_lateral_offset_m": cands[0].lateral_offset_m,
                    "ray_forward_dist_m": cands[0].forward_dist_m,
                    "has_exterior_photo": False,
                    "exterior_photo_url": None,
                    "exterior_confidence": 0.21,
                    "target_similarity": None,
                    "contrast_panoid": "CONTRAST_PANO",
                    "contrast_address": "108 Norwood Rd",
                    "contrast_similarity": 0.61,
                    "contrast_margin": None,
                    "p_identity_before": 0.63,
                    "p_identity_after": 0.28,
                    "evidence_summary": "Camera ray hits non-EPC UPRN 100051043392 (94 Norwood Rd)",
                }
            ],
        )
        assert n_saved == 1
        df_sv = load_streetview_verifications(conn)
        assert len(df_sv) == 1
        assert df_sv.iloc[0]["sv_reverse_address"] == "94 Norwood Rd"
    finally:
        conn.close()


def test_is_valid_non_blank_image() -> None:
    from landlord_radar.streetview import is_valid_non_blank_image

    # 1. Realistic brick house image passes
    img_house = _make_exterior_brick_house_image()
    valid, reason = is_valid_non_blank_image(img_house)
    assert valid is True
    assert "Valid non-blank" in reason

    # 2. Solid grey placeholder fails
    blank_grey = Image.new("RGB", (384, 288), (128, 128, 128))
    valid_g, reason_g = is_valid_non_blank_image(blank_grey)
    assert valid_g is False
    assert "Standard deviation too low" in reason_g

    # 3. Solid black frame fails
    blank_black = Image.new("RGB", (384, 288), (0, 0, 0))
    valid_b, reason_b = is_valid_non_blank_image(blank_black)
    assert valid_b is False
    assert "Standard deviation too low" in reason_b

    # 4. None and degenerate dimensions fail
    valid_none, _ = is_valid_non_blank_image(None)
    assert valid_none is False
    tiny = Image.new("RGB", (32, 32), (100, 150, 200))
    valid_tiny, _ = is_valid_non_blank_image(tiny)
    assert valid_tiny is False


def test_alwinton_avenue_vision_matching_contrast() -> None:
    """Test vision model matching on 27 Alwinton Ave target against 26 Alwinton Ave
    contrast (across street) and synthetic blank frames.
    """
    from landlord_radar.streetview import is_valid_non_blank_image

    model = LocalFrontageVisionModel()

    # Target 27 Alwinton Avenue: red/terracotta brick terrace with bay fenestration
    img_27_target = _make_exterior_brick_house_image(brick_rgb=(168, 76, 58), window_cols=3)
    # Comparison view of 27 Alwinton Ave (e.g. slight shift / angle variation)
    img_27_source = _make_exterior_brick_house_image(brick_rgb=(165, 78, 55), window_cols=3, shift_x=4)
    # 26 Alwinton Ave (across the street / contrasting render/pebbledash frontage)
    img_26_across = _make_contrasting_render_house_image()
    # Blank grey tile
    img_blank = Image.new("RGB", (384, 288), (128, 128, 128))

    sim_target = model.compare_frontages(img_27_source, img_27_target)
    sim_across = model.compare_frontages(img_27_source, img_26_across)
    sim_blank = model.compare_frontages(img_27_source, img_blank)

    assert sim_target.total_similarity >= 0.85, f"Expected high target similarity, got {sim_target.total_similarity}"
    assert sim_across.total_similarity < 0.65, f"Expected lower contrast similarity, got {sim_across.total_similarity}"
    margin = sim_target.total_similarity - sim_across.total_similarity
    assert margin >= 0.20, f"Expected >= 20% margin between 27 and 26 Alwinton Ave, got {margin:.3f}"
    assert sim_blank.total_similarity == 0.0, "Blank frame must score 0.0"


def test_huggingface_vision_models_cpu() -> None:
    """Verify that Hugging Face DINOv2 and CLIP models run on CPU, produce
    normalized embeddings, and zero-shot classify house exterior vs interior.
    """
    from landlord_radar.streetview import (
        classify_exterior_photo_huggingface,
        compute_huggingface_dinov2_embedding,
    )

    house_img = _make_exterior_brick_house_image()
    emb = compute_huggingface_dinov2_embedding(house_img)
    assert emb is not None, "DINOv2 embedding should succeed on CPU"
    assert emb.shape == (384,), f"Expected shape (384,), got {emb.shape}"
    norm = float(np.linalg.norm(emb))
    assert 0.99 <= norm <= 1.01, f"Expected unit norm, got {norm}"

    # Zero-shot classification with CLIP
    hf_class = classify_exterior_photo_huggingface(house_img)
    assert hf_class is not None, "CLIP classification should succeed on CPU"
    ext_prob, reason = hf_class
    assert ext_prob > 0.50, f"Exterior image should have > 50% probability, got {ext_prob:.3f}"
    assert "HF CLIP zero-shot" in reason


def test_norwood_road_regression_perpendicular_heading_and_epc_refutation(tmp_path: Path) -> None:
    """Regression test for Norwood Road S5:
    1. Road perpendicular headings: calculates the two sides looking away from road.
    2. Heading selection: checks both sides of the street looking away from road,
       rejects the driving heading facing across the street (~89 deg facing door 92),
       and selects the house heading facing door 69 (~280.8 deg / ~271.9 deg, UPRN 100051043392).
    3. EPC refutation: verifies that a confirmed door with EPC Band C or D (MEES compliant)
       refutes the imputed Band G MEES breach (status == 'refuted_wrong_uprn').
    """
    from landlord_radar.streetview import (
        StreetViewNeighborPano,
        StreetViewPanoGraph,
        find_road_perpendicular_headings,
        select_facade_heading,
    )

    # 1. Pano graph for Norwood Road running North-South (neighbors around 359 deg and 179 deg)
    pano = StreetViewPanoGraph(
        panoid="2u_kvBkpVVbkGhnycP7-CA",
        lat=53.406367,
        lng=-1.461878,
        reverse_address="69 Norwood Rd",
        reverse_locality="Sheffield",
        inferred_door_number=69,
        default_heading_deg=89.21,  # Car driving heading (facing East across the street)
        neighbors=[
            StreetViewNeighborPano(panoid="p1", lat=53.406457, lng=-1.461878, distance_m=10.05, bearing_from_target_deg=359.33),
            StreetViewNeighborPano(panoid="p2", lat=53.406277, lng=-1.461878, distance_m=10.09, bearing_from_target_deg=179.25),
            StreetViewNeighborPano(panoid="p3", lat=53.406547, lng=-1.461878, distance_m=20.05, bearing_from_target_deg=9.83),
            StreetViewNeighborPano(panoid="p4", lat=53.406187, lng=-1.461878, distance_m=20.17, bearing_from_target_deg=179.26),
        ],
    )

    side_a, side_b = find_road_perpendicular_headings(pano)
    # Road runs roughly North-South (0 / 180 deg), so perpendiculars face East (~90 deg) and West (~270 deg)
    assert 70.0 <= min(side_a, side_b) <= 105.0, f"Expected East perpendicular ~90 deg, got {min(side_a, side_b)}"
    assert 250.0 <= max(side_a, side_b) <= 285.0, f"Expected West perpendicular ~270 deg, got {max(side_a, side_b)}"

    # 2. Database with 69 Norwood Rd on West side and 92 Norwood Rd on East side
    conn = connect(tmp_path / "test_norwood_regress.duckdb")
    try:
        # Target house (69 Norwood Road, West of street)
        house_lat, house_lng = 53.406394, -1.462133
        # Opposite house (92 Norwood Road, East of street)
        opp_lat, opp_lng = 53.406360, -1.461440

        e_arr, n_arr = wgs84_to_osgb36(np.array([house_lat, opp_lat]), np.array([house_lng, opp_lng]))
        conn.execute(
            "INSERT INTO uprn_points (uprn, easting, northing, lat, lng) VALUES (?, ?, ?, ?, ?), (?, ?, ?, ?, ?)",
            [
                "100051043392", float(e_arr[0]), float(n_arr[0]), house_lat, house_lng,
                "100051043407", float(e_arr[1]), float(n_arr[1]), opp_lat, opp_lng,
            ],
        )
        conn.execute(
            """
            INSERT INTO epc_records (
                lmk_key, uprn, address_raw, street_key, primary_number,
                postcode_outward, postcode_inward, current_band, lodgement_date
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?), (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                "epc-69", "100051043392", "69b Norwood Road", "norwood rd", 69, "S5", "7BP", "C", "2023-01-01",
                "epc-92", "100051043407", "92 Norwood Road", "norwood rd", 92, "S5", "7BE", "D", "2022-01-01",
            ],
        )

        # Candidate selection must pick West side looking away from road toward house, NOT East driving heading 89.2 deg
        best_heading, top_ray, _ = select_facade_heading(
            conn,
            pano,
            pin_lat=house_lat,
            pin_lng=house_lng,
            profile_sv_heading=280.84,
        )

        assert top_ray is not None
        assert top_ray.uprn == "100051043392", f"Expected hit on 69 Norwood Rd (100051043392), got {top_ray.uprn}"
        assert 240.0 <= best_heading <= 295.0, f"Expected heading facing West, got {best_heading}"
        assert top_ray.epc_primary_number == 69
        assert top_ray.epc_rating == "C"
        assert top_ray.dist_from_pin_m < 5.0
    finally:
        conn.close()


def test_scotland_green_road_regression_terrace_door_93_resolution(tmp_path: Path) -> None:
    """Regression test for Scotland Green Road EN3:
    Ground truth address is 93 Scotland Green Road (EPC Band F).
    1. Google Street View car stopped at 51.645358 (outside #97, reverse-geocode '97 Scotland Green Rd').
    2. OpenRent listing has pin at 51.645287, -0.0389635, with Street View camera at 51.645267, -0.039142, heading 80.76 deg.
    3. Raycasting from camera at 80.76 deg must hit 93 Scotland Green Road (UPRN 207123102, Band F) with lateral offset < 1.0m,
       NOT falsely anchoring on the vehicle stop position #97.
    """
    pano = StreetViewPanoGraph(
        panoid="GixNRM3GQBGEZSICYru0jQ",
        lat=51.645358,
        lng=-0.039128,
        default_heading_deg=355.0,
        reverse_address="97 Scotland Green Rd",
        inferred_door_number=97,
        reverse_locality="Enfield",
    )

    conn = connect(tmp_path / "test_scotland_green.duckdb")
    try:
        # Populate terrace houses: 91, 93, 95, 97
        conn.execute(
            """
            INSERT INTO uprn_points (uprn, easting, northing, lat, lng, loaded_at) VALUES
                ('207123103', 535781.0, 195869.0, 51.645235, -0.038958, CURRENT_TIMESTAMP),
                ('207123102', 535778.0, 195873.0, 51.645272, -0.039000, CURRENT_TIMESTAMP),
                ('207123101', 535780.0, 195877.0, 51.645307, -0.038969, CURRENT_TIMESTAMP),
                ('207123100', 535781.0, 195881.0, 51.645343, -0.038953, CURRENT_TIMESTAMP)
            """
        )
        conn.execute(
            """
            INSERT INTO epc_records (
                lmk_key, uprn, address_raw, street_key, primary_number,
                postcode_outward, postcode_inward, current_band, lodgement_date
            ) VALUES
                ('epc-91', '207123103', '91 Scotland Green Road', 'scotland green rd', 91, 'EN3', '4RB', 'E', '2023-01-01'),
                ('epc-93', '207123102', '93 Scotland Green Road', 'scotland green rd', 93, 'EN3', '4RB', 'F', '2022-01-01'),
                ('epc-95', '207123101', '95 Scotland Green Road', 'scotland green rd', 95, 'EN3', '4RB', 'G', '2021-01-01'),
                ('epc-97', '207123100', '97 Scotland Green Road', 'scotland green rd', 97, 'EN3', '4RB', 'D', '2020-01-01')
            """
        )

        pin_lat, pin_lng = 51.645287, -0.0389635
        cam_lat, cam_lng, cam_heading = 51.645267, -0.039142, 80.75886

        best_heading, top_ray, _ = select_facade_heading(
            conn,
            pano,
            pin_lat=pin_lat,
            pin_lng=pin_lng,
            profile_sv_heading=cam_heading,
            profile_sv_lat=cam_lat,
            profile_sv_lng=cam_lng,
        )

        assert top_ray is not None
        assert top_ray.uprn == "207123102", f"Expected hit on 93 Scotland Green Rd (207123102), got {top_ray.uprn}"
        assert top_ray.epc_primary_number == 93, f"Expected door 93, got {top_ray.epc_primary_number}"
        assert top_ray.epc_rating == "F", f"Expected Band F, got {top_ray.epc_rating}"
        assert top_ray.lateral_offset_m < 1.0, f"Expected tight lateral offset < 1.0m, got {top_ray.lateral_offset_m}"
    finally:
        conn.close()


def test_select_facade_heading_falls_back_to_profile_and_pin_bearing_without_uprns(tmp_path: Path) -> None:
    """When `uprn_points` is empty, `select_facade_heading` should prefer `profile_sv_heading`
    or the road perpendicular facing `(pin_lat, pin_lng)`, never blindly defaulting to `side_a`.
    """
    from landlord_radar.streetview import StreetViewNeighborPano

    # North-South road (road_axis ~= 0 deg -> perpendiculars side_a=270 W, side_b=90 E)
    pano = StreetViewPanoGraph(
        panoid="test_empty_uprn_pano",
        lat=53.4000,
        lng=-2.9000,
        reverse_address="12 Test Rd",
        reverse_locality="Liverpool",
        inferred_door_number=12,
        default_heading_deg=0.0,
        neighbors=[
            StreetViewNeighborPano(
                panoid="n1", lat=53.4002, lng=-2.9000, distance_m=22.0, bearing_from_target_deg=0.0
            ),
            StreetViewNeighborPano(
                panoid="n2", lat=53.3998, lng=-2.9000, distance_m=22.0, bearing_from_target_deg=180.0
            ),
        ],
    )
    conn = connect(tmp_path / "empty_uprns.duckdb")
    try:
        # Pin lies East of road (lng -2.8997 > -2.9000 -> ~90 deg); side_b (90) must win over side_a (270)
        h_pin, top_ray, _ = select_facade_heading(
            conn, pano, pin_lat=53.4000, pin_lng=-2.8997, profile_sv_heading=None
        )
        assert top_ray is None
        assert 80.0 <= h_pin <= 100.0, f"Expected East-facing perpendicular (~90°), got {h_pin}"

        # Explicit OpenRent SV heading (~105 deg) must beat both bare perpendiculars
        h_prof, _, _ = select_facade_heading(
            conn, pano, pin_lat=53.4000, pin_lng=-2.8997, profile_sv_heading=105.0
        )
        assert abs(h_prof - 105.0) <= 1.0, f"Expected profile_sv_heading 105.0°, got {h_prof}"
    finally:
        conn.close()


def test_classify_frontage_comparison_thresholds() -> None:
    """Positive-margin partial terrace matches should not trigger wrong-UPRN refutation."""
    from landlord_radar.streetview import classify_frontage_comparison

    # Positive margin on a terrace/angle-shifted view -> partial match, NOT mismatch
    mismatch, partial = classify_frontage_comparison(
        has_exterior=True,
        target_sim=0.7098,
        contrast_margin=0.2131,
        is_confirmed_frontage=False,
    )
    assert mismatch is False
    assert partial is True

    # Low similarity or negative contrast margin -> genuine frontage mismatch
    mismatch_low, partial_low = classify_frontage_comparison(
        has_exterior=True,
        target_sim=0.45,
        contrast_margin=0.05,
        is_confirmed_frontage=False,
    )
    assert mismatch_low is True
    assert partial_low is False

    # Another house on the street clearly beats it -> mismatch. A small deficit against
    # the most similar neighbour is normal on terraces (blind test) and stays ambiguous.
    mismatch_neg, partial_neg = classify_frontage_comparison(
        has_exterior=True,
        target_sim=0.62,
        contrast_margin=-0.20,
        is_confirmed_frontage=False,
    )
    assert mismatch_neg is True
    mismatch_small, partial_small = classify_frontage_comparison(
        has_exterior=True, target_sim=0.62, contrast_margin=-0.07, is_confirmed_frontage=False,
    )
    assert mismatch_small is False and partial_small is True
    assert partial_neg is False


def test_classify_exterior_photo_huggingface_balanced_max_logit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Balanced 3-prompt groups take max logit per class before softmax so multiple phrasings do not inflate priors."""
    from types import SimpleNamespace
    import torch
    from landlord_radar import streetview as sv

    captured: dict[str, object] = {}

    class _StubProcessor:
        def __call__(self, *, text, images, return_tensors, padding):
            captured["prompts"] = list(text)
            return {"pixel_values": images}

    class _StubModel:
        def __init__(self) -> None:
            self.logits: list[float] = [0.0] * 12

        def __call__(self, **kwargs):
            return SimpleNamespace(logits_per_image=torch.tensor([self.logits], dtype=torch.float32))

    stub_model = _StubModel()
    stub_proc = _StubProcessor()
    monkeypatch.setattr(sv, "get_huggingface_clip_model", lambda: (stub_model, stub_proc))

    img = _make_exterior_brick_house_image()

    # 1. UK street-view house with front door/driveway (index 1) wins cleanly
    stub_model.logits = [18.0, 28.0, 20.0, 21.0, 21.0, 19.0, 15.0, 14.0, 14.0, 12.0, 12.0, 12.0]
    res = sv.classify_exterior_photo_huggingface(img)
    assert res is not None
    assert len(captured["prompts"]) == 12
    front_prob, reason = res
    assert front_prob > 0.80
    assert "front_frontage=" in reason

    # 2. Rear garden/patio wins -> capped at <= 0.15 with rear rejection reason
    stub_model.logits = [20.0, 21.0, 19.0, 24.0, 29.0, 22.0, 16.0, 15.0, 15.0, 12.0, 12.0, 12.0]
    front_prob, reason = sv.classify_exterior_photo_huggingface(img)
    assert front_prob <= 0.15
    assert "rejected back garden/rear photo" in reason

    # 3. Graphic / floorplan / EPC wins -> capped at <= 0.05 with graphic rejection reason
    stub_model.logits = [18.0, 19.0, 18.0, 17.0, 17.0, 17.0, 16.0, 16.0, 16.0, 28.0, 22.0, 20.0]
    front_prob, reason = sv.classify_exterior_photo_huggingface(img)
    assert front_prob <= 0.05
    assert "rejected plan/chart/graphic" in reason

    # 4. Kitchen/bathroom interior wins -> interior reason and front_prob < 0.10
    stub_model.logits = [18.0, 19.0, 18.0, 17.0, 17.0, 17.0, 22.0, 29.0, 24.0, 12.0, 12.0, 12.0]
    front_prob, reason = sv.classify_exterior_photo_huggingface(img)
    assert front_prob < 0.10
    assert "interior=" in reason




