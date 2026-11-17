import datetime as dt

import pandas as pd

from landlord_radar.council_registers import (
    CANONICAL_COLUMNS,
    fetch_lar_register,
    find_nottingham_register_link,
    normalise_lar_register,
    normalise_nottingham_register,
    nottingham_snapshot_date,
    parse_lar_register_html,
)
from landlord_radar.ingest import load_register
from landlord_radar.schema import SchemeType


def _nottingham_raw() -> pd.DataFrame:
    # Shape of hmo-public-register-02-11-26.xls read with header=None.
    rows = [
        ["Nottingham City Council", None, None, None, None, None, None, None, None],
        ["HMO Register  Of Licences", "2 November 2026", None, None, None, None, None, None, None],
        ["additional/mandatory", "address1", "address2", "address3", "address5",
         "date-of-issue", "renewal-date", "maximum-occupants", "maximum-households"],
        ["Renewal app rec - mandatory", "Flat A", "46 Addison Street", "Nottingham", "NG1 4HA",
         "2024-07-24 00:00:00", "2028-12-01 00:00:00", "6", "6"],
        ["Lic app rec - additional", None, "27 Abbey Bridge", "Nottingham", "NG7 2NH",
         "2022-11-08 00:00:00", "2027-05-01 00:00:00", "4", "4"],
    ]
    return pd.DataFrame(rows, dtype=object)


def test_nottingham_snapshot_date_read_from_preamble():
    assert nottingham_snapshot_date(_nottingham_raw()) == dt.date(2026, 11, 2)


def test_normalise_nottingham_finds_header_and_joins_address_parts():
    out = normalise_nottingham_register(_nottingham_raw())
    assert list(out.columns) == CANONICAL_COLUMNS
    assert len(out) == 2
    first = out.iloc[0]
    assert first["Property address"] == "Flat A, 46 Addison Street, Nottingham, NG1 4HA"
    assert first["Postcode"] == "NG1 4HA"
    assert first["Licence type"] == "Mandatory"
    assert first["Expiry date"] == "2028-12-01"
    assert out.iloc[1]["Licence type"] == "Additional"


def test_nottingham_canonical_csv_loads_through_ingest(tmp_path):
    path = tmp_path / "nottingham.csv"
    # Repeated so ingest's column plausibility checks have enough rows to score.
    canon = normalise_nottingham_register(_nottingham_raw())
    pd.concat([canon] * 5, ignore_index=True).to_csv(path, index=False)
    load = load_register(path, council="Nottingham", snapshot_date=dt.date(2026, 11, 2))
    lic = load.licences[0]
    assert lic.address.street_key == "addison st"
    assert lic.address.number_key == "46"
    assert lic.address.sub_building == "flat a"
    assert lic.max_persons == 6
    assert lic.scheme is SchemeType.MANDATORY
    assert load.licences[1].scheme is SchemeType.ADDITIONAL


def test_find_nottingham_register_link():
    html = '<a href="/media/x/fees.pdf">Fees</a><a href="/media/ydg/hmo-public-register-02-11-26.xls">HMO Public Register</a>'
    assert find_nottingham_register_link(html) == (
        "https://www.nottinghamcity.gov.uk/media/ydg/hmo-public-register-02-11-26.xls"
    )


_LAR_HTML = """
<table class="table"><thead><tr>
<th>Licence Number</th><th>Licence Type</th><th>Licence Status</th><th>Licensee</th>
<th>Licence Address</th><th>Issue Date</th><th>Start Date</th><th>Expiry Date</th>
<th>Council Area</th><th>Agent</th><th>Licence Number</th>
</tr></thead><tbody>
<tr><td>67131</td><td>HMO Licence</td><td>Licence Granted - In Force</td><td>ARW Property Solutions Ltd</td>
<td>66 Salisbury Road Liverpool L15 1HW</td><td>09-12-2021</td><td>09-12-2021</td><td>08-12-2026</td>
<td>LIVERPOOL</td><td></td></tr>
<tr><td></td></tr>
<tr><td>70001</td><td>HMO Licence</td><td>Licence Expired</td><td>Someone</td>
<td>1 Old Road Liverpool L15 1AA</td><td>01-01-2019</td><td>01-01-2019</td><td>31-12-2023</td>
<td>LIVERPOOL</td><td></td></tr>
<tr><td>70002</td><td>HMO Licence</td><td>Licence Granted - In Force</td><td>Elsewhere Ltd</td>
<td>2 Edge Road Huyton L36 1AA</td><td>01-01-2024</td><td>01-01-2024</td><td>31-12-2028</td>
<td>KNOWSLEY</td><td></td></tr>
</tbody></table>
"""


def test_parse_lar_register_html_drops_spacer_rows_and_keeps_first_header():
    df = parse_lar_register_html(_LAR_HTML)
    assert len(df) == 3
    assert df.iloc[0]["Licence Number"] == "67131"


def test_normalise_lar_keeps_in_force_liverpool_and_dedupes():
    frame = parse_lar_register_html(_LAR_HTML)
    out = normalise_lar_register([frame, frame])  # overlapping district prefixes
    assert list(out["Licence number"]) == ["67131"]
    row = out.iloc[0]
    assert row["Postcode"] == "L15 1HW"
    assert row["Licence type"] == "Mandatory"
    assert row["Licence holder"] == "ARW Property Solutions Ltd"
    assert row["Date issued"] == "2021-12-09"
    assert row["Expiry date"] == "2026-12-08"


class _Resp:
    def __init__(self, status, text=""):
        self.status_code, self.text = status, text

    def raise_for_status(self):
        if self.status_code >= 400:
            err = RuntimeError(f"HTTP {self.status_code}")
            err.response = self
            raise err


class _Session:
    def __init__(self):
        self.calls = []

    def post(self, url, data, headers, timeout):
        pc = data["postcode"]
        self.calls.append(pc)
        if pc.strip() == "L1":
            return _Resp(504)
        return _Resp(200, _LAR_HTML if pc == "L1 5" else "<table><thead></thead><tbody></tbody></table>")


def test_fetch_lar_splits_timed_out_district_into_sectors(tmp_path):
    session = _Session()
    frames = fetch_lar_register(session, ["L1 "], cache_dir=tmp_path, pause_s=0)
    assert session.calls == ["L1 "] + [f"L1 {n}" for n in range(10)]
    assert sum(len(f) for f in frames) == 3
    # Cached: a rerun makes no further requests.
    session.calls.clear()
    fetch_lar_register(session, [f"L1 {n}" for n in range(10)], cache_dir=tmp_path, pause_s=0)
    assert session.calls == []


def test_block_licence_rows_sharing_one_reference_stay_distinct(tmp_path):
    rows = [{c: "" for c in CANONICAL_COLUMNS} for _ in range(12)]
    for i, r in enumerate(rows):
        r.update({
            "Licence number": "BL01" if i < 3 else f"REF{i}",
            "Licence type": "Selective",
            "Property address": f"Flat {i + 1}, {10 + i} Traffic Street, Nottingham, NG2 1NE",
            "Postcode": "NG2 1NE",
        })
    path = tmp_path / "block.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    load = load_register(path, council="Nottingham", snapshot_date=dt.date(2026, 11, 2))
    ids = [lic.licence_id for lic in load.licences]
    assert len(ids) == len(set(ids)) == 12
    assert sum(i.startswith("BL01@") for i in ids) == 3
    assert "REF5" in ids
