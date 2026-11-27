import datetime as dt

import pandas as pd

from landlord_radar.council_registers import (
    CANONICAL_COLUMNS,
    camden_snapshot_date,
    find_sheffield_register_link,
    leicester_snapshot_date,
    normalise_bathnes_register,
    normalise_camden_register,
    normalise_leicester_register,
    normalise_sheffield_register,
    sheffield_snapshot_date,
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


# --------------------------------------------------------------------------
# Camden / Leicester / Sheffield / Bath and North East Somerset
# --------------------------------------------------------------------------


def test_camden_keeps_pending_renewals_and_blanks_zero_caps():
    raw = pd.DataFrame([
        {"Licence Number": "115353", "Type Of Licence": "Additional HMO Licence",
         "Status": "Licence Granted - In Force", "Property Address": "Flat 19 37 Camden Road London NW1 9LR",
         "Name Of Licence Holder": "A Holder", "Name Of Person Managing": None,
         "Maximum Number Of Persons": "5", "Commencement Date": "19/06/2025", "End Date": "18/06/2030"},
        {"Licence Number": "125941", "Type Of Licence": "HMO Mandatory Licensing",
         "Status": "Licence renewal applied for", "Property Address": "293 Gray's Inn Road London WC1X 8QF",
         "Name Of Licence Holder": "B Holder", "Name Of Person Managing": "B Holder",
         "Maximum Number Of Persons": "0", "Commencement Date": None, "End Date": None},
    ])
    out = normalise_camden_register(raw)
    assert list(out.columns) == CANONICAL_COLUMNS
    assert len(out) == 2  # pending renewal kept: a duly made application is a defence
    assert out.loc[0, "Postcode"] == "NW1 9LR"
    assert out.loc[0, "Date issued"] == "2025-06-19" and out.loc[0, "Expiry date"] == "2030-06-18"
    assert out.loc[1, "Maximum number of persons"] == ""
    assert camden_snapshot_date({"rowsUpdatedAt": 1795250144}) == dt.date(2026, 11, 21)


def test_leicester_tolerates_bom_and_typo_headers():
    raw = pd.DataFrame([{
        "\ufeffLicence Number": "L1447", "Date Issed": "2021-12-13", "Licence Expiry Date": "2026-12-13",
        "Street Name": "Fosse Road South", "Property Number": "190", "Postcode": "le3 0fr",
        "0ccupiers": "6", "Households": "6", "Landlord Last Name": "Singh", "Landlord First Name": "Herdev",
    }])
    out = normalise_leicester_register(raw)
    row = out.iloc[0]
    assert row["Licence number"] == "L1447"
    assert row["Property address"] == "190 Fosse Road South, Leicester, LE3 0FR"
    assert row["Licence holder"] == "Herdev Singh"
    assert row["Licence type"] == "HMO"  # scheme not published, so not guessed
    assert (row["Maximum number of persons"], row["Maximum number of households"]) == ("6", "6")
    assert leicester_snapshot_date({"metas": {"default": {"modified": "2026-11-10T08:50:06+00:00"}}}) == dt.date(2026, 11, 10)


def _sheffield_raw() -> pd.DataFrame:
    rows = [
        [None, "Full Address", None, "Postcode", "Permitted Occupants",
         "Licence issue date", "Licence expiry date", "Licence number"],
        ["Flat 1b", "1", "Abbeydale Road", "S7 1FA", "7", "2023-11-17 00:00:00", "2028-06-20 00:00:00", "6272"],
        [None, "14", "Clementson Road", "S10 1GS", "5", "2024-01-02 00:00:00", "2029-01-01 00:00:00", "7001"],
    ]
    return pd.DataFrame(rows, dtype=object)


def test_sheffield_joins_sub_unit_number_and_street():
    out = normalise_sheffield_register(_sheffield_raw())
    assert out["Property address"].tolist() == [
        "Flat 1b, 1 Abbeydale Road, Sheffield, S7 1FA",
        "14 Clementson Road, Sheffield, S10 1GS",
    ]
    assert out.loc[0, "Licence number"] == "6272"
    assert out.loc[0, "Expiry date"] == "2028-06-20"


def test_sheffield_link_and_snapshot_date_come_from_filename():
    html = '<a href="/sites/default/files/2026-11/hmo-licences-2-november-2026.xlsx">HMO licences (Excel)</a>'
    url = find_sheffield_register_link(html)
    assert url == "https://www.sheffield.gov.uk/sites/default/files/2026-11/hmo-licences-2-november-2026.xlsx"
    assert sheffield_snapshot_date(url) == dt.date(2026, 11, 2)
    assert find_sheffield_register_link('<a href="/other.pdf">x</a>') is None


def test_bathnes_splits_carriage_return_address():
    rows = [{
        "refval": "23/01265/HMO", "hmoaddress": "40 Brook Road\rTwerton\rBath\rBath And North East Somerset\rBA2 3RS\r",
        "licntype_text_dd": "Mandatory HMO Licence", "agentname": "Agent Ltd",
        "commend": "2023-08-12T00:00:00", "expiryd": "2028-08-11T00:00:00",
    }]
    row = normalise_bathnes_register(rows).iloc[0]
    assert row["Property address"] == "40 Brook Road, Twerton, Bath, Bath And North East Somerset, BA2 3RS"
    assert row["Postcode"] == "BA2 3RS"
    assert row["Expiry date"] == "2028-08-11"


def test_sheffield_canonical_csv_loads_through_ingest(tmp_path):
    path = tmp_path / "sheffield.csv"
    canon = normalise_sheffield_register(_sheffield_raw())
    pd.concat([canon] * 5, ignore_index=True).to_csv(path, index=False)
    load = load_register(path, council="Sheffield", snapshot_date=dt.date(2026, 11, 2))
    lic = load.licences[0]
    assert lic.address.street_key == "abbeydale rd"
    assert lic.address.number_key == "1"
    assert lic.max_persons == 7
    assert lic.scheme is SchemeType.UNKNOWN


def test_bristol_resolves_uprns_via_lookup_and_reports_the_rest():
    from landlord_radar.council_registers import normalise_bristol_register

    rows = [
        {"_layer": 0, "UPRN": 346363, "Licence_start_date": 1677628800000, "Licence_end_date": 1835395200000,
         "Permitted_Occupants_Mand_Lic": 8, "Permitted_Households_Mand_Lic": 8},
        {"_layer": 6, "UPRN": 124531, "Licence_start_date": 1727827200000, "Licence_end_date": 1885507200000},
        {"_layer": 7, "UPRN": 999999, "Licence_start_date": None, "Licence_end_date": None},
    ]
    lookup = {
        "346363": ("12 Example Road, Bristol, BS7 8AA", "BS7 8AA"),
        "124531": ("3 Sample Street, Bristol, BS3 4BB", "BS3 4BB"),
    }
    out, unresolved = normalise_bristol_register(rows, lookup)
    assert len(out) == 2 and [u["UPRN"] for u in unresolved] == [999999]  # never dropped silently
    first = out.iloc[0]
    assert first["Licence number"] == "uprn:346363:mandatory"
    assert first["Licence type"] == "Mandatory HMO licence"
    assert first["Date issued"] == "2023-03-01" and first["Maximum number of persons"] == "8"
    assert out.iloc[1]["Licence type"] == "Selective licence"
    assert out.iloc[1]["Maximum number of persons"] == ""


def test_bristol_placeholder_rows_put_unaddressed_licences_on_nearby_streets():
    """A Bristol licence with no known address must not vanish: it is entered
    on each nearby street with no number, occupancy or dates (so it can only
    weaken a finding there), and one with no nearby street is reported as
    unplaced rather than dropped."""
    from landlord_radar.council_registers import bristol_placeholder_rows
    from landlord_radar.normalise import normalise_address

    unresolved = [
        {"UPRN": "346363", "_layer": 0, "X": 357973, "Y": 174130},
        {"UPRN": "999", "_layer": 7, "X": 1, "Y": 1},
    ]
    near = {"346363": [("abbotsford rd", "BS6 6EY"), ("warwick rd", "BS6 6HE")]}
    df, unplaced = bristol_placeholder_rows(unresolved, near)
    assert list(df["Licence number"]) == ["uprn:346363:mandatory:near0", "uprn:346363:mandatory:near1"]
    assert [normalise_address(a).street_key for a in df["Property address"]] == ["abbotsford rd", "warwick rd"]
    assert (df[["Date issued", "Expiry date", "Maximum number of persons"]] == "").all().all()
    assert [r["UPRN"] for r in unplaced] == ["999"]
