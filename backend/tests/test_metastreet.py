import importlib.util
import json
import pathlib

import pandas as pd

from landlord_radar.ingest import load_register
from landlord_radar.metastreet import (
    REGISTERS,
    capture_snapshot_date,
    capture_to_frame,
    coverage_gaps,
    hosts_for_council,
    record_to_row,
    register_for_host,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]

CARD = {
    "title": "12 Rye Lane, London SE15 4QN",
    "text": "12 Rye Lane, London SE15 4QN\nLicence number\nLIC-001\nLicence holder address\n9 Other Rd, N1 1AA",
    "pairs": {
        "Licence number": "LIC-001", "Licence type": "Selective", "Licence holder": "A Landlord",
        "Licence holder address": "9 Other Rd, N1 1AA", "Start date": "01/02/2024",
        "Expiry date": "31/01/2029", "Maximum occupants": "5",
    },
    "q": "SE15", "page": 1, "captured_at": "2026-11-28T01:01:22.247Z",
}
TABLE_ROW = {
    "title": "", "text": "T-1\n3 Peckham Rd\nSE15 8RR",
    "pairs": {"Licence No": "T-1", "Property address": "3 Peckham Rd", "Postcode": "SE15 8RR",
              "Licence type": "HMO Mandatory", "Expiry": "2028-05-01", "Max persons": "6"},
    "q": "SE16", "page": 1, "captured_at": "2026-11-29T10:00:00Z",
}


def _capture(host="southwark.metastreet.co.uk", districts=None, records=None):
    return {
        "format": "register-collector/1", "host": host, "council": "Southwark",
        "exported_at": "2026-11-29T12:00:00Z",
        "districts": districts if districts is not None else {
            "SE15": {"status": "done", "searched_at": "2026-11-28T01:01:22Z"},
            "SE16": {"status": "done", "searched_at": "2026-11-29T10:00:00Z"},
        },
        "records": records if records is not None else [CARD, TABLE_ROW],
    }


def test_card_record_maps_fields_and_ignores_the_holders_address():
    row = record_to_row(CARD)
    assert row["Property address"] == "12 Rye Lane, London SE15 4QN"
    assert row["Postcode"] == "SE15 4QN"
    assert row["Licence number"] == "LIC-001"
    assert row["Licence holder"] == "A Landlord"
    assert row["Date issued"] == "2024-02-01" and row["Expiry date"] == "2029-01-31"
    assert row["Maximum number of persons"] == "5"


def test_table_record_maps_fields():
    row = record_to_row(TABLE_ROW)
    assert row["Property address"] == "3 Peckham Rd" and row["Postcode"] == "SE15 8RR"
    assert row["Licence type"] == "HMO Mandatory" and row["Expiry date"] == "2028-05-01"
    assert row["Maximum number of persons"] == "6"


def test_record_without_any_address_is_dropped():
    assert record_to_row({"title": "", "text": "Licence number\nX", "pairs": {"Licence number": "X"}}) is None


def test_coverage_gaps():
    assert coverage_gaps(_capture()) == []
    gaps = coverage_gaps(_capture(districts={"SE15": {"status": "done"}, "SE16": {"status": "partial"},
                                             "SE1": {"status": "todo"}, "N1 1AA": {"status": "done", "extra": True}}))
    assert any(g.startswith("SE16") for g in gaps) and any(g.startswith("SE1 ") for g in gaps)
    assert len(gaps) == 2
    capped = {"SE15": {"status": "capped"}, **{f"SE15 {i}": {"status": "done", "extra": "sector"} for i in range(10)}}
    assert coverage_gaps(_capture(districts=capped)) == []
    capped["SE15 3"]["status"] = "todo"
    assert "SE15 3" in coverage_gaps(_capture(districts=capped))[0]


def test_coverage_gaps_handles_recursive_sector_splits():
    letters = "ABDEFGHJLNPQRSTUWXYZ"
    ds = {"SE1": {"status": "capped"}}
    for i in range(10):
        ds[f"SE1 {i}"] = {"status": "capped" if i == 7 else "done", "extra": "sector", "parent": "SE1"}
    for ch in letters:
        ds[f"SE1 7{ch}"] = {"status": "done", "extra": "sector", "parent": "SE1 7"}

    # Complete 2-level split (SE1 -> SE1 0..9, SE1 7 -> SE1 7A..7Z all done)
    assert coverage_gaps(_capture(host="southwark.metastreet.co.uk", districts=ds)) == []

    # Unfinished 2-level leaf is flagged
    ds["SE1 7G"]["status"] = "todo"
    gaps = coverage_gaps(_capture(host="southwark.metastreet.co.uk", districts=ds))
    assert len(gaps) == 1 and "SE1 7G" in gaps[0]

    # 3-level split (SE1 7G -> SE1 7GA..7GZ all done)
    ds["SE1 7G"]["status"] = "capped"
    for ch in letters:
        ds[f"SE1 7G{ch}"] = {"status": "done", "extra": "sector", "parent": "SE1 7G"}
    assert coverage_gaps(_capture(host="southwark.metastreet.co.uk", districts=ds)) == []

    # Stuck capped sector with no children added cannot pass
    stuck = {
        "SE1": {"status": "capped"},
        **{f"SE1 {i}": {"status": "capped" if i == 7 else "done", "extra": "sector"} for i in range(10)},
    }
    stuck_gaps = coverage_gaps(_capture(host="southwark.metastreet.co.uk", districts=stuck))
    assert len(stuck_gaps) == 1 and "SE1 7" in stuck_gaps[0]


def test_snapshot_date_is_the_first_day_saved():
    assert str(capture_snapshot_date(_capture())) == "2026-11-28"


def test_capture_frame_loads_through_the_register_parser(tmp_path):
    third = {**CARD, "title": "14 Rye Lane, London SE15 4QN", "pairs": {**CARD["pairs"], "Licence number": "LIC-002"}}
    df = capture_to_frame(_capture(records=[CARD, TABLE_ROW, third]))
    assert len(df) == 3
    path = tmp_path / "reg.csv"
    df.to_csv(path, index=False)
    import datetime as dt
    loaded = load_register(path, council="Southwark", snapshot_date=dt.date(2026, 11, 28))
    lics = loaded.licences
    assert {lic.address.postcode_outward for lic in lics} == {"SE15"}
    assert {lic.licence_id for lic in lics} == {"LIC-001", "LIC-002", "T-1"}


def test_registers_resolve_hosts_and_aliases():
    assert register_for_host("croydon.metastreet.co.uk").host == "landlordlicensing.croydon.gov.uk"
    assert len(hosts_for_council("Croydon")) == 2
    assert hosts_for_council("Oldham") == []
    assert len({r.host for r in REGISTERS}) == len(REGISTERS)


def _ingest_module():
    spec = importlib.util.spec_from_file_location("ingest_inbox", ROOT / "scripts" / "ingest_inbox.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_inbox_accepts_a_complete_capture_and_refuses_a_partial_one(tmp_path):
    mod = _ingest_module()
    folder = tmp_path / "southwark"
    folder.mkdir()
    (folder / "register-collector-southwark-2026-11-29.json").write_text(json.dumps(_capture()))
    snap, source, err = mod.prepare_captures(folder, "Southwark")
    assert err is None and str(snap) == "2026-11-28" and "southwark.metastreet.co.uk" in source
    out = pd.read_csv(folder / "register-collector-southwark.csv", dtype=str)
    assert len(out) == 2

    partial = tmp_path / "lewisham"
    partial.mkdir()
    cap = _capture(host="lewisham.metastreet.co.uk", districts={"SE4": {"status": "done"}, "SE6": {"status": "todo"}})
    (partial / "register-collector-lewisham.json").write_text(json.dumps(cap))
    _, _, err = mod.prepare_captures(partial, "Lewisham")
    assert err and "SE6" in err
    assert not list(partial.glob("*.csv"))

    croydon = tmp_path / "croydon"
    croydon.mkdir()
    (croydon / "register-collector-a.json").write_text(json.dumps(_capture(host="landlordlicensing.croydon.gov.uk")))
    _, _, err = mod.prepare_captures(croydon, "Croydon")
    assert err and "propertylicensing.croydon.gov.uk" in err
