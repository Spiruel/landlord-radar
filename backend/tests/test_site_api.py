"""The static API the site reads (site_api): split so no file holds everything."""

from __future__ import annotations

import json

from landlord_radar.site_api import held_back_row, register_shards, top_flag, write_register, write_static_api


def _flag(kind, pi, pb, status="active"):
    return {"kind": kind, "label": kind, "status": status, "p_identity": pi, "p_breach": pb, "p_joint": pi * pb}


def test_top_flag_skips_paused_and_model_signal():
    flags = [_flag("shadow_hmo_indicator", 0.9, 0.9), _flag("no_licence_additional", 0.95, 0.9, "paused"),
             _flag("no_licence_mandatory", 0.6, 0.8), _flag("over_occupancy", 0.5, 0.5)]
    assert top_flag(flags)["kind"] == "no_licence_mandatory"
    assert top_flag([_flag("shadow_hmo_indicator", 0.9, 0.9)]) is None


def test_held_back_row_is_lean():
    h = {"listing_id": "openrent-1", "address": "X Road, AB1", "council": "Leeds", "lat": 1.0, "lng": 2.0,
         "calibrated_flags": [_flag("no_licence_mandatory", 0.6, 0.8) | {"identity_note": "long note"}],
         "struck_flags": [{"kind": "x"}], "street_alternative_note": "long",
         "sv_verification": {"status": "refuted", "verified_at": "2026-12-01", "p_identity_before": 0.7}}
    row = held_back_row(h)
    assert row["top"] == {"kind": "no_licence_mandatory",
                          "p_identity": 0.6, "p_breach": 0.8, "p_joint": 0.6 * 0.8}
    assert row["sv"] == {"status": "refuted", "has_exterior_photo": False}
    assert not {"calibrated_flags", "struck_flags", "street_alternative_note", "sv_verification"} & set(row)


def test_write_static_api_splits_the_payload(tmp_path):
    pub = {"generated_at": "2026-12-05", "stats": {"n": 1}, "registers": [], "glossary": {},
           "properties": [{"listing_id": "openrent-9"}],
           "held_back": [{"listing_id": "openrent-1", "address": "A"}, {"listing_id": "../evil", "address": "B"}]}
    (tmp_path / "held-back").mkdir()
    (tmp_path / "held-back" / "openrent-old.json").write_text("{}")
    write_static_api(pub, tmp_path)
    index = json.loads((tmp_path / "index.json").read_text())
    assert "properties" not in index and "held_back" not in index
    assert index["counts"] == {"alerts": 1, "held_back": 2}
    assert json.loads((tmp_path / "alerts.json").read_text())["properties"] == pub["properties"]
    rows = json.loads((tmp_path / "held-back" / "index.json").read_text())["properties"]
    assert [r["listing_id"] for r in rows] == ["openrent-1"]  # an unsafe id gets no file
    assert json.loads((tmp_path / "held-back" / "openrent-1.json").read_text()) == pub["held_back"][0]
    assert not (tmp_path / "held-back" / "openrent-old.json").exists()


def test_registers_are_sharded_by_postcode_district(tmp_path):
    cols = ["licence_ref", "address", "postcode"]
    rows = [["1", "a", "E15 3PX"], ["2", "b", "E15 1AA"], ["3", "c", "E6 2RS"], ["4", "d", None], ["5", "e", "BAD"]]
    shards = register_shards(rows, 2)
    assert sorted(shards) == ["E15", "E6", "other"] and len(shards["other"]) == 2
    write_register(tmp_path, "newham", {"council": "Newham"}, cols, rows)
    idx = json.loads((tmp_path / "newham" / "index.json").read_text())
    assert idx["n_licences"] == 5 and "rows" not in idx
    assert [d["district"] for d in idx["districts"]] == ["E6", "E15", "other"]
    assert json.loads((tmp_path / "newham" / "e15.json").read_text())["rows"] == rows[:2]
