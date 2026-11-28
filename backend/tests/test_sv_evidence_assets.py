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
