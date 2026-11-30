"""Neighbours found on the map (OS Open UPRN points), and the licence-matching fixes."""

import math

from landlord_radar.calibration import view_set_identity
from landlord_radar.normalise import normalise_address
from landlord_radar.store import connect
from landlord_radar.view_set import view_set

LAT0, LNG0 = 53.4, -2.95
KX = 111320.0 * math.cos(math.radians(LAT0))


def _ll(x: float, y: float) -> tuple[float, float]:
    return LAT0 + y / 110574.0, LNG0 + x / KX


def _street(conn, *, missing=(69,), other_street_at=None, across=True):
    """Odd doors 61-79 along y=0, 5 m apart (67 at x=0); even doors across at y=-15."""
    for d in range(61, 80, 2):
        lat, lng = _ll((d - 67) * 2.5, 0.0)
        uprn = f"9{d:03d}"
        conn.execute("INSERT INTO uprn_points (uprn, easting, northing, lat, lng) VALUES (?, 0, 0, ?, ?)", [uprn, lat, lng])
        if d not in missing:
            conn.execute(
                "INSERT INTO epc_records (lmk_key, uprn, street_key, primary_number, postcode_outward, address_raw, "
                "current_band, lodgement_date) VALUES (?, ?, 'test rd', ?, 'L7', ?, 'D', DATE '2020-01-01')",
                [f"k{d}", uprn, d, f"{d}, Test Road"])
    if across:
        for d in range(60, 80, 2):
            lat, lng = _ll((d - 66) * 2.5, -15.0)
            uprn = f"8{d:03d}"
            conn.execute("INSERT INTO uprn_points (uprn, easting, northing, lat, lng) VALUES (?, 0, 0, ?, ?)", [uprn, lat, lng])
            conn.execute(
                "INSERT INTO epc_records (lmk_key, uprn, street_key, primary_number, postcode_outward, address_raw, "
                "current_band, lodgement_date) VALUES (?, ?, 'test rd', ?, 'L7', ?, 'C', DATE '2020-01-01')",
                [f"e{d}", uprn, d, f"{d}, Test Road"])


SV = {"status": "confirmed_match", "inferred_door_number": 67, "sv_reverse_address": "67, Test Road"}


def test_house_without_epc_between_numbered_doors_is_named():
    conn = connect()
    _street(conn)
    vs = view_set(conn, dict(SV), "test rd", "L7")
    by_role = {h["role"]: h for h in vs["houses"]}
    assert vs["step"] == 2
    assert by_role["lower"]["door"] == 65 and not by_role["lower"]["door_inferred"]
    assert by_role["higher"]["door"] == 69 and by_role["higher"]["door_inferred"]
    assert by_role["higher"]["licensed"] is False  # number known: checked by address
    assert all(h["door"] % 2 for h in vs["houses"])  # nothing from across the road


def test_unnamed_neighbour_cant_be_checked_and_goes_to_the_landlord():
    conn = connect()
    # 69 and 71 have no EPC and only one building stands between 67 and 73: which is it?
    _street(conn, missing=(69, 71))
    conn.execute("DELETE FROM uprn_points WHERE uprn = '9071'")
    conn.execute("UPDATE uprn_points SET lat = ?, lng = ? WHERE uprn = '9069'", list(_ll(5.0, 0.0)))
    vs = view_set(conn, dict(SV), "test rd", "L7")
    nb = next(h for h in vs["houses"] if h["role"] == "higher")
    assert nb["door"] is None and nb["licensed"] is None
    sv = {"status": "confirmed_match", "view_set": vs}
    p, note = view_set_identity(sv, p_conf=0.95, kind="no_licence_selective", scope="licence")
    assert p < 0.95 and "no address on record" in note


def test_licence_on_neighbours_uprn_counts():
    conn = connect()
    _street(conn)
    conn.execute("INSERT INTO licences (council, licence_id, street_key, postcode_outward, address_raw, uprn, snapshot_date) "
                 "VALUES ('X', 'L1', 'other', 'L7', 'somewhere', '9069', DATE '2026-01-01')")
    vs = view_set(conn, dict(SV), "test rd", "L7")
    assert next(h for h in vs["houses"] if h["door"] == 69)["licensed"] is True


def test_building_addressed_on_another_street_is_skipped():
    conn = connect()
    _street(conn, missing=())
    conn.execute("UPDATE epc_records SET street_key = 'side st' WHERE primary_number = 69")
    vs = view_set(conn, dict(SV), "test rd", "L7")
    assert 69 not in [h["door"] for h in vs["houses"]]


def test_register_line_without_commas_keeps_only_the_street():
    assert normalise_address("83 Empress Road Liverpool L7 8SE").street_key == "empress rd"
    assert normalise_address("12 Brookland Road West Liverpool L13 3BE").street_key == "brookland rd w"
    a = normalise_address("Flat 19 37 Camden Road London Greater London NW1 9LR")
    assert (a.primary_number, a.street_key) == (37, "camden rd")
    assert normalise_address("14 Ashfield Liverpool L15 1EZ").street_key == "ashfield"
    assert normalise_address("5 London Road Liverpool L3 8HY").street_key == "london rd"
    # No postcode (an EPC address field): a longer street name stays whole.
    assert normalise_address("253 Avenue Road Extension").street_key == "ave rd extension"


def test_floor_phrase_excel_breaks_and_bracket_notes():
    a = normalise_address("Flat First Floor 11, Thornton Road, Ilford, IG1 2ER")
    assert (a.primary_number, a.street_key) == (11, "thornton rd")
    a = normalise_address("32 Arle Gardens_x000D_Cheltenham_x000D_Gloucestershire_x000D_GL51 8HR_x000D_")
    assert (a.primary_number, a.street_key, a.postcode_outward) == (32, "arle gdns", "GL51")
    a = normalise_address("Flat 2 (third Floor Flat) 184, Streatham High Road, London, SW16 1BJ")
    assert (a.primary_number, a.street_key) == (184, "streatham high rd")


def test_confirmed_house_holding_a_licence_voids_the_licence_finding():
    from landlord_radar.calibration import recalibrate_property

    def run(licensed):
        p = {
            "listing_id": "L1", "address": "Empress Road, L7", "council": "Liverpool",
            "flag_kinds": ["no_licence_selective"], "top_p_identity": 0.6, "top_p_breach": 0.8, "max_p_joint": 0.48,
            "sv_verification": {"status": "confirmed_match", "sv_reverse_address": "83 Empress Road",
                                "view_set": {"houses": [{"door": 83, "role": "match", "licensed": licensed}]}},
        }
        return recalibrate_property(p, "2026-11-28")

    assert "no_licence_selective" in run(False)["flag_kinds"]
    out = run(True)
    assert "no_licence_selective" not in out["flag_kinds"]
    assert any(f["kind"] == "no_licence_selective" for f in out["refuted_flags"])


def test_door_licence_status_ignores_selective_by_default():
    from landlord_radar.view_set import door_licence_status

    conn = connect()
    conn.execute(
        "INSERT INTO licences (council, licence_id, street_key, primary_number, postcode_outward, "
        "address_raw, scheme, snapshot_date) VALUES "
        "('Liverpool', '97686', 'brookland rd w', 70, 'L13', '70 Brookland Road West, L13 3BQ', 'selective', DATE '2026-11-17')"
    )
    sv = {"inferred_door_number": 70, "sv_reverse_address": "70 Brookland Road West"}
    assert door_licence_status(conn, sv, "brookland rd w", "L13") is False
    assert door_licence_status(conn, sv, "brookland rd w", "L13", include_selective=True) is True
