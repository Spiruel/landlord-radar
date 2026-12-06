import json

from landlord_radar.calibration import _door_of, recalibrate_property
from landlord_radar.sv_assets import public_door_run, publish_evidence_assets, run_members


def _cluster():
    cands = [
        {"door": d, "address": f"{d} ULLET ROAD", "uprn": str(100 + d), "street_key": "ullet road",
         "posterior": p}
        for d, p in ((4, 0.1), (6, 0.2), (8, 0.18), (10, 0.13), (12, 0.05))
    ]
    return json.dumps({"n_candidates": 5, "candidates": cands,
                       "cluster": {"doors": [6, 8, 10], "street_key": "ullet road", "mass": 0.51}})


def _jpg(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xff\xd8" + b"0" * 400)


def test_run_members_in_door_order():
    assert [m["door"] for m in run_members({"candidate_cluster": _cluster()})] == [6, 8, 10]
    assert run_members({}) == []


def test_publish_copies_run_and_number_photos(tmp_path):
    cache, out = tmp_path / "cache", tmp_path / "out"
    for u in ("106", "108", "110"):
        _jpg(cache / "L1" / f"sweep_house_{u}.jpg")
    _jpg(cache / "L1" / "openrent_photo_3.jpg")
    sv = {"candidate_cluster": _cluster(),
          "evidence_summary": "ADVERT SHOWS DOOR NUMBER: 8 read in openrent_photo_3.jpg (OCR 0.99); x | y"}
    publish_evidence_assets(sv, "L1", cache, out)
    assert sv["run_img_rels"] == {u: f"sv_assets/L1/house_{u}.jpg" for u in ("106", "108", "110")}
    assert sv["door_number_img_rel"] == "sv_assets/L1/number_photo.jpg"
    assert sv["door_number_read"] == "8"
    assert (out / "L1" / "house_108.jpg").exists() and (out / "L1" / "number_photo.jpg").exists()


def test_public_door_run_titles_addresses():
    sv = {"candidate_cluster": _cluster(), "run_img_rels": {"106": "sv_assets/L1/house_106.jpg"}}
    run = public_door_run(sv, "note")
    assert [h["address"] for h in run["houses"]] == ["6 Ullet Road", "8 Ullet Road", "10 Ullet Road"]
    assert run["houses"][0]["img_rel"] == "sv_assets/L1/house_106.jpg" and run["houses"][1]["img_rel"] is None


def test_door_of():
    assert _door_of("49 Gilroy Road") == ("49", "")
    assert _door_of("83, Empress Road") == ("83", "")
    assert _door_of("12a High St") == ("12", "a")
    assert _door_of("Empress Road, L7") is None


def test_confirmed_match_names_the_house_and_drops_other_doors_epc():
    p = {
        "listing_id": "L1", "address": "Gilroy Road, L6", "determined_address": "47 Gilroy Road",
        "epc_address": "47 Gilroy Road", "epc_lmk_key": "k", "epc_current_band": "C", "epc_postcode": "L6 6BG",
        "epc_url": "https://find-energy-certificate.service.gov.uk/energy-certificate/k",
        "council": "Liverpool", "flags": [],
        "sv_verification": {"status": "confirmed_match", "sv_reverse_address": "49 Gilroy Road",
                            "has_exterior_photo": True},
    }
    out = recalibrate_property(p, "2026-11-28")
    assert out["determined_address"] == "49 Gilroy Road"
    assert out["epc_address"] is None and out["epc_lmk_key"] is None
    assert "/energy-certificate/" not in out["epc_url"]


def _frame(n_share=(0.07, 0.10, 0.07), licensed=(False, False, False), bands=("C", "D", "C"), viewed=(True, True, True)):
    roles = ("lower", "match", "higher")
    return {"status": "confirmed_match", "view_set": {"step": 2, "houses": [
        {"door": 81 + 2 * i, "role": r, "address": f"{81 + 2 * i} Empress Road", "licensed": lic,
         "epc_band": b, "vision_share": s if v else None}
        for i, (r, s, lic, b, v) in enumerate(zip(roles, n_share, licensed, bands, viewed))]}}


def test_view_set_shares_renormalise_and_unviewed_neighbour_matches_the_match():
    from landlord_radar.calibration import view_set_shares

    sh = [x for _, x in view_set_shares(_frame())]
    assert abs(sum(sh) - 1) < 1e-9 and sh[1] > sh[0]
    sh = [x for _, x in view_set_shares(_frame(viewed=(False, True, True)))]
    assert abs(sh[0] - sh[1]) < 1e-9  # the photo can't rule the unviewed neighbour out


def test_house_number_does_not_shift_shares_within_the_frame():
    from landlord_radar.calibration import view_set_shares

    sv = _frame()
    sv["evidence_summary"] = "ADVERT SHOWS DOOR NUMBER: 83 read in openrent_photo_1.jpg"
    assert [x for _, x in view_set_shares(sv)] == [x for _, x in view_set_shares(_frame())]


def test_licence_finding_keeps_full_confidence_when_no_house_in_frame_is_licensed():
    from landlord_radar.calibration import view_set_identity

    p, note = view_set_identity(_frame(), p_conf=0.95, kind="no_licence_selective", scope="licence")
    assert p == 0.95 and "Neither neighbour holds a council licence" in note


def test_licensed_neighbour_takes_its_share_off():
    from landlord_radar.calibration import view_set_identity, view_set_shares
    from landlord_radar.street_identity import fitted_r

    sv = _frame(licensed=(False, False, True))
    share85 = view_set_shares(sv, licensed_prior_weight=fitted_r())[2][1]
    p, note = view_set_identity(sv, p_conf=0.95, kind="no_licence_selective", scope="licence")
    assert abs(p - 0.95 * (1 - share85)) < 1e-3 and "85 Empress Road holds a council licence" in note


def test_mees_counts_only_neighbours_below_band_e():
    from landlord_radar.calibration import view_set_identity

    p_all, _ = view_set_identity(_frame(bands=("F", "G", "G")), p_conf=0.95, kind="mees_breach", scope="door")
    p_some, _ = view_set_identity(_frame(bands=("C", "G", "F")), p_conf=0.95, kind="mees_breach", scope="door")
    assert p_all == 0.95 and p_some < p_all


def test_other_door_findings_never_count_a_neighbour():
    from landlord_radar.calibration import view_set_identity, view_set_shares

    sv = _frame()
    p, _ = view_set_identity(sv, p_conf=0.95, kind="room_count_inflation", scope="door")
    assert abs(p - 0.95 * view_set_shares(sv)[1][1]) < 1e-3


def test_no_neighbours_in_frame_leaves_the_match_alone():
    from landlord_radar.calibration import view_set_identity

    sv = _frame()
    sv["view_set"]["houses"] = [h for h in sv["view_set"]["houses"] if h["role"] == "match"]
    assert view_set_identity(sv, p_conf=0.95, kind="no_licence_selective", scope="licence") is None


def test_short_house_label_names_the_building():
    from landlord_radar.sv_assets import short_house_label

    assert short_house_label(8, "ullet rd", "Flat 4, 8 Ullet Road, Princes Park") == "8 Ullet Road"
    assert short_house_label(None, None, "8 ULLET ROAD") == "8 Ullet Road"


def test_match_regions_find_the_same_facade(tmp_path):
    """A photo and a shifted, rescaled crop of it: matches exist and fit one mapping."""
    import numpy as np
    import pytest
    from PIL import Image

    pytest.importorskip("torch")
    from landlord_radar import similarity_map as sm

    try:
        sm._model()
    except Exception:
        pytest.skip("DINOv2 weights not available")
    rng = np.random.default_rng(0)
    base = Image.fromarray((rng.random((60, 80, 3)) * 255).astype("uint8")).resize((640, 480), Image.NEAREST)
    crop = base.crop((60, 40, 600, 445)).resize((560, 420))
    a, b = tmp_path / "a.jpg", tmp_path / "b.jpg"
    base.save(a)
    crop.save(b)
    meta = sm.write_overlays(a, b, tmp_path)
    assert meta and meta["n_pairs"] >= sm.MIN_INLIERS
    assert (tmp_path / "glow_advert.png").exists() and Image.open(tmp_path / "glow_target.png").mode == "RGBA"
    assert sm.write_overlays(a, b, tmp_path) == meta  # cached while the photos are unchanged


def test_sky_cut_row_cuts_only_mostly_sky_rows():
    import numpy as np

    from landlord_radar.sky import MAX_CUT, sky_cut_row

    m = np.zeros((100, 50), dtype=bool)
    assert sky_cut_row(m) == 0
    m[:30] = True             # sky across the top 30 rows
    m[30:60, :10] = True      # a gap of sky beside the roof: 20% of those rows
    assert sky_cut_row(m) == 30
    m[:90] = True             # almost all sky: never cut more than half
    assert sky_cut_row(m) == int(100 * MAX_CUT)


def test_sanitise_public_payload_exports_sweep_summary_and_strips_candidate_cluster():
    from landlord_radar.calibration import sanitise_public_payload

    cluster = json.dumps({
        "n_candidates": 4,
        "candidates": [
            {"door": 58, "address": "58 Test St", "uprn": "u1", "similarity": 0.6193},
            {"door": 56, "address": "56 Test St", "uprn": "u2", "similarity": 0.5782},
            {"door": 48, "address": "48 Test St", "uprn": "u3", "similarity": 0.5673},
            {"door": 46, "address": "46 Test St", "uprn": "u4", "similarity": 0.4969},
        ],
    })
    raw = {
        "properties": [{
            "listing_id": "openrent-999999",
            "verdict_tier": "likely_illegal",
            "p_calibrated": 0.80,
            "p_statutory": 0.80,
            "address": "Test St, BS16",
            "full_postcode": "BS16 1AA",
            "calibrated_flags": [{"kind": "no_licence_mandatory", "label": "No HMO Licence", "p_joint": 0.80,
                                  "scope": "licence", "category": "statutory"}],
            "sv_verification": {
                "status": "refuted_wrong_uprn",
                "has_exterior_photo": True,
                "candidate_cluster": cluster,
                "evidence_summary": "STREET SWEEP (expanded along street): compared the advert photo with 4 houses",
            },
        }],
    }
    pub = sanitise_public_payload(raw)
    sv = pub["properties"][0]["sv_verification"]
    assert "candidate_cluster" not in sv
    assert sv["sweep_summary"] == {
        "houses_checked": 4,
        "expanded_street": True,
        "best_similarity": 0.6193,
        "second_similarity": 0.5782,
    }


def test_matching_regions_leave_sky_out(monkeypatch):
    import numpy as np
    import pytest
    from PIL import Image

    from landlord_radar import similarity_map as sm

    # Identical photos: every patch matches itself, so only the sky rule can drop any.
    feats = np.eye(48, dtype=np.float32)
    monkeypatch.setattr(sm, "_patch_grid", lambda img: (feats, 8, 6))
    sky = np.zeros((6, 8), dtype=np.float32)
    sky[:2] = 1.0             # top two rows of patches are sky
    monkeypatch.setattr("landlord_radar.sky.sky_fraction_grid", lambda img, gw, gh, mask=None: sky)
    pytest.importorskip("cv2")
    img = Image.new("RGB", (80, 60))
    m = sm.match_regions(img, img)
    assert m["pairs"] and all(i >= 16 and j >= 16 for i, j, _, _ in m["pairs"])


def test_prune_keeps_only_referenced_assets(tmp_path):
    from landlord_radar.sv_assets import prune_unreferenced_assets

    _jpg(tmp_path / "sv_assets" / "L1" / "target_sv.jpg")
    _jpg(tmp_path / "sv_assets" / "L1" / "contrast_sv.jpg")
    _jpg(tmp_path / "sv_assets" / "L2" / "target_sv.jpg")
    refs = tmp_path / "data.json"
    refs.write_text(json.dumps({"properties": [{"sv_verification": {"sv_target_img_rel": "sv_assets/L1/target_sv.jpg"}}]}))
    other = tmp_path / "glow.json"
    other.write_text('{"advert": "sv_assets/L1/contrast_sv.jpg"}')
    assert prune_unreferenced_assets(tmp_path, refs, other) == 1
    assert (tmp_path / "sv_assets" / "L1" / "target_sv.jpg").exists()
    assert (tmp_path / "sv_assets" / "L1" / "contrast_sv.jpg").exists()
    assert not (tmp_path / "sv_assets" / "L2").exists()
