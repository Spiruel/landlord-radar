"""Tests for the EPC bulk CSV loader.

Synthetic inline CSV only (invariant 7) - the header names used match this
module's own HEADER_HINTS guesses, which are explicitly documented as
unverified against a real downloaded file (see epc.py's module docstring).
These tests confirm the column-inference-plus-plausibility engine behaves
correctly given data shaped like the guess, and self-diagnoses rather than
silently mismapping when a column's content doesn't fit - they do not and
cannot confirm the guessed header text matches a real EPC bulk CSV.
"""

from __future__ import annotations

import datetime as dt

import pytest

from landlord_radar.epc import best_match, build_epc_index, load_epc_csv

CSV_HEADER = (
    "LMK_KEY,UPRN,ADDRESS1,POSTCODE,CURRENT_ENERGY_RATING,"
    "NUMBER_HABITABLE_ROOMS,TOTAL_FLOOR_AREA,PROPERTY_TYPE,BUILT_FORM,"
    "LODGEMENT_DATE,TENURE\n"
)


def _write_csv(tmp_path, rows: str):
    path = tmp_path / "epc-leeds.csv"
    path.write_text(CSV_HEADER + rows)
    return path


def test_load_epc_csv_maps_all_fields_from_real_shaped_headers(tmp_path):
    # >= 4 rows: _id_plausible (via infer_columns) requires a minimum row
    # count before it will trust a uniqueness check on lmk_key at all.
    rows = (
        "EPC0000000001,100000000001,12 Example Road,LS6 1AA,D,5,85.4,House,Semi-Detached,15/03/2022,Rented (private)\n"
        "EPC0000000002,100000000002,14 Example Road,LS6 1AA,C,4,72.1,Flat,End-Terrace,01/06/2021,Owner-occupied\n"
        "EPC0000000003,100000000003,16 Example Road,LS6 1AA,B,3,60.0,Flat,Mid-Terrace,10/02/2020,Owner-occupied\n"
        "EPC0000000004,100000000004,18 Example Road,LS6 1AA,E,6,110.2,House,Detached,05/09/2023,Rented (social)\n"
    )
    path = _write_csv(tmp_path, rows)
    load = load_epc_csv(path)

    assert len(load.records) == 4
    rec = load.records[0]
    assert rec.lmk_key == "EPC0000000001"
    assert rec.uprn == "100000000001"
    assert rec.address.primary_number == 12
    assert rec.current_band == "D"
    assert rec.habitable_rooms == 5
    assert rec.total_floor_area == pytest.approx(85.4)
    assert rec.property_type == "House"
    assert rec.built_form == "Semi-Detached"
    assert rec.lodgement_date == dt.date(2022, 3, 15)
    assert rec.tenure == "Rented (private)"


def test_load_epc_csv_rejects_implausible_habitable_rooms_column(tmp_path):
    """A NUMBER_HABITABLE_ROOMS-like header whose actual values aren't small
    integers (e.g. it's really a room-name list) must be rejected, not
    silently mapped - mirrors ingest.py's existing plausibility philosophy."""
    header = (
        "LMK_KEY,UPRN,ADDRESS1,POSTCODE,CURRENT_ENERGY_RATING,"
        "NUMBER_HABITABLE_ROOMS,TOTAL_FLOOR_AREA,PROPERTY_TYPE,BUILT_FORM,"
        "LODGEMENT_DATE,TENURE\n"
    )
    rows = (
        "EPC0000000001,100000000001,12 Example Road,LS6 1AA,D,"
        "Living Room; Kitchen; Bedroom,85.4,House,Semi-Detached,15/03/2022,Rented (private)\n"
        "EPC0000000002,100000000002,14 Example Road,LS6 1AA,C,"
        "Living Room; Kitchen,72.1,Flat,End-Terrace,01/06/2021,Owner-occupied\n"
        "EPC0000000003,100000000003,16 Example Road,LS6 1AA,B,"
        "Living Room,60.0,Flat,Mid-Terrace,10/02/2020,Owner-occupied\n"
        "EPC0000000004,100000000004,18 Example Road,LS6 1AA,E,"
        "Living Room; Kitchen; Bedroom; Study,110.2,House,Detached,05/09/2023,Rented (social)\n"
    )
    path = tmp_path / "epc-bad-rooms.csv"
    path.write_text(header + rows)
    load = load_epc_csv(path)
    assert "habitable_rooms" not in load.mapping.mapping
    assert load.records[0].habitable_rooms is None


def test_load_epc_csv_raises_without_an_identifier_column(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("Address1,Postcode\n12 Example Road,LS6 1AA\n")
    with pytest.raises(ValueError, match="No certificate identifier column"):
        load_epc_csv(path)


def test_load_epc_csv_skips_blank_address_rows(tmp_path):
    rows = (
        "EPC0000000001,100000000001,,LS6 1AA,D,5,85.4,House,Semi-Detached,15/03/2022,Rented (private)\n"
        "EPC0000000002,100000000002,14 Example Road,LS6 1AA,C,4,72.1,Flat,End-Terrace,01/06/2021,Owner-occupied\n"
        "EPC0000000003,100000000003,16 Example Road,LS6 1AA,B,3,60.0,Flat,Mid-Terrace,10/02/2020,Owner-occupied\n"
        "EPC0000000004,100000000004,18 Example Road,LS6 1AA,E,6,110.2,House,Detached,05/09/2023,Rented (social)\n"
    )
    path = _write_csv(tmp_path, rows)
    load = load_epc_csv(path)
    assert len(load.records) == 3
    assert load.records[0].lmk_key == "EPC0000000002"


def test_load_epc_csv_postcode_outward_filters_at_the_duckdb_level(tmp_path):
    """The fast-path pre-filter (critical for the full national dataset,
    tens of millions of rows - see module docstring) must give the exact
    same result as loading everything and filtering afterwards, including
    the tricky no-space-postcode / single-letter-suffix cases."""
    rows = (
        "EPC0000000001,100000000001,12 Example Road,LS6 1AA,D,5,85.4,House,Semi-Detached,15/03/2022,Rented (private)\n"
        "EPC0000000002,100000000002,1 Other Road,SW16 2AA,C,4,72.1,Flat,End-Terrace,01/06/2021,Owner-occupied\n"
        "EPC0000000003,100000000003,3 Third Road,W1A0AX,B,3,60.0,Flat,Mid-Terrace,10/02/2020,Owner-occupied\n"
        "EPC0000000004,100000000004,4 Fourth Road,M15 6JS,E,6,110.2,House,Detached,05/09/2023,Rented (social)\n"
        # extra rows in the two target postcode areas, so the post-filter
        # set is still >= 4 rows and clears _id_plausible's minimum-row
        # threshold - the filter's job is what's under test, not that.
        "EPC0000000005,100000000005,5 Fifth Road,LS6 2BB,D,4,80.0,House,Terraced,01/01/2021,Owner-occupied\n"
        "EPC0000000006,100000000006,6 Sixth Road,W1A0BX,C,3,55.0,Flat,Mid-Terrace,01/01/2021,Owner-occupied\n"
    )
    path = _write_csv(tmp_path, rows)

    load = load_epc_csv(path, postcode_outward={"LS6", "W1A"})
    assert {r.lmk_key for r in load.records} == {
        "EPC0000000001", "EPC0000000003", "EPC0000000005", "EPC0000000006",
    }

    # With no filter, everything comes back - confirms the filter is doing
    # the excluding, not some other side effect of the DuckDB read path.
    load_all = load_epc_csv(path)
    assert len(load_all.records) == 6


def test_index_by_uprn():
    from landlord_radar.epc import index_by_uprn
    from landlord_radar.normalise import normalise_address
    from landlord_radar.schema import EpcRecord

    records = [
        EpcRecord(lmk_key="A", uprn="123", address=normalise_address("1 Example Road, LS6 1AA")),
        EpcRecord(lmk_key="B", uprn=None, address=normalise_address("2 Example Road, LS6 1AA")),
    ]
    idx = index_by_uprn(records)
    assert set(idx) == {"123"}
    assert idx["123"].lmk_key == "A"


def test_index_by_uprn_prefers_the_most_recently_lodged_certificate_for_a_uprn():
    """Real bug found this session: the local EPC cache accumulates every
    certificate a UPRN has ever had (keyed on lmk_key, not uprn - see
    store.upsert_epc_records), and a plain {r.uprn: r for r in records}
    picked whichever happened to come last in an unordered iteration -
    verified to have actually produced a stale MEES_BREACH flag against a
    dateless band-F certificate for 80 Sycamore Road, B66, when a newer
    band-E one lodged 2024-11-20 was sitting in the very same cache."""
    from landlord_radar.epc import index_by_uprn
    from landlord_radar.normalise import normalise_address
    from landlord_radar.schema import EpcRecord

    older = EpcRecord(
        lmk_key="OLD", uprn="999", address=normalise_address("80 Sycamore Road, B66 4NT"),
        current_band="F", lodgement_date=None,
    )
    newer = EpcRecord(
        lmk_key="NEW", uprn="999", address=normalise_address("80 Sycamore Road, B66 4NT"),
        current_band="E", lodgement_date=dt.date(2024, 11, 20),
    )
    # Order must not matter - the bug was iteration-order dependence.
    assert index_by_uprn([older, newer])["999"].lmk_key == "NEW"
    assert index_by_uprn([newer, older])["999"].lmk_key == "NEW"


def test_index_by_uprn_a_dateless_certificate_only_wins_when_it_is_the_only_one():
    from landlord_radar.epc import index_by_uprn
    from landlord_radar.normalise import normalise_address
    from landlord_radar.schema import EpcRecord

    only = EpcRecord(
        lmk_key="ONLY", uprn="999", address=normalise_address("80 Sycamore Road, B66 4NT"),
        current_band="F", lodgement_date=None,
    )
    assert index_by_uprn([only])["999"].lmk_key == "ONLY"


def test_build_epc_index_and_best_match(tmp_path):
    from landlord_radar.normalise import normalise_address
    from landlord_radar.schema import EpcRecord

    records = [
        EpcRecord(lmk_key="A", uprn="1", address=normalise_address("12 Example Road, Leeds, LS6 1AA"),
                  habitable_rooms=4),
        EpcRecord(lmk_key="B", uprn="2", address=normalise_address("14 Example Road, Leeds, LS6 1AA"),
                  habitable_rooms=5),
    ]
    index, by_key = build_epc_index(records)
    assert len(index) == 2

    matched = best_match(index, by_key, normalise_address("12 Example Rd, Leeds LS6 1AA"))
    assert matched is not None
    assert matched.lmk_key == "A"
    assert matched.habitable_rooms == 4


def test_best_match_returns_none_below_threshold():
    from landlord_radar.normalise import normalise_address
    from landlord_radar.schema import EpcRecord

    records = [
        EpcRecord(lmk_key="A", uprn="1", address=normalise_address("12 Example Road, Leeds, LS6 1AA")),
    ]
    index, by_key = build_epc_index(records)
    # A different street entirely: must not confidently match.
    matched = best_match(index, by_key, normalise_address("1 Other Road, Bristol, BS1 1AA"))
    assert matched is None


def test_street_level_epc_context_returns_candidate_distribution():
    """The real-data situation this exists for: a listing with a street and
    postcode but no house number (0/1088 real OpenRent listings this
    session carried one) still gets useful, honestly-hedged EPC context."""
    from landlord_radar.epc import street_level_epc_context
    from landlord_radar.normalise import normalise_address
    from landlord_radar.schema import EpcRecord

    records = [
        EpcRecord(lmk_key="A", uprn="1", address=normalise_address("12 Example Road, Leeds, LS6 1AA"),
                   habitable_rooms=4, current_band="D"),
        EpcRecord(lmk_key="B", uprn="2", address=normalise_address("14 Example Road, Leeds, LS6 1AA"),
                   habitable_rooms=6, current_band="F"),
        EpcRecord(lmk_key="C", uprn="3", address=normalise_address("16 Example Road, Leeds, LS6 1AA"),
                   habitable_rooms=None),  # no rooms/band figure - excluded from the distributions
    ]
    index, by_key = build_epc_index(records)

    street_only = normalise_address("Example Road, Leeds, LS6 1AA")
    match = street_level_epc_context(index, by_key, street_only)
    assert match is not None
    assert match.candidate_count == 3
    assert match.habitable_rooms == [4, 6]
    assert match.max_habitable_rooms == 6
    assert set(match.current_bands) == {"D", "F"}
    assert match.all_bands_meet_mees_floor is False  # D doesn't meet the F/G floor


def test_epc_street_match_all_bands_meet_mees_floor_only_when_unanimous():
    from landlord_radar.epc import EpcStreetMatch

    both_bad = EpcStreetMatch(
        candidate_count=2, habitable_rooms=[], max_habitable_rooms=None,
        current_bands=["F", "G"], reasoning="",
    )
    assert both_bad.all_bands_meet_mees_floor is True

    mixed = EpcStreetMatch(
        candidate_count=2, habitable_rooms=[], max_habitable_rooms=None,
        current_bands=["F", "C"], reasoning="",
    )
    assert mixed.all_bands_meet_mees_floor is False

    no_data = EpcStreetMatch(
        candidate_count=2, habitable_rooms=[], max_habitable_rooms=None,
        current_bands=[], reasoning="",
    )
    assert no_data.all_bands_meet_mees_floor is False


def test_street_level_epc_context_returns_none_off_street():
    from landlord_radar.epc import street_level_epc_context
    from landlord_radar.normalise import normalise_address
    from landlord_radar.schema import EpcRecord

    records = [
        EpcRecord(lmk_key="A", uprn="1", address=normalise_address("12 Example Road, Leeds, LS6 1AA")),
    ]
    index, by_key = build_epc_index(records)
    match = street_level_epc_context(index, by_key, normalise_address("1 Other Road, Bristol, BS1 1AA"))
    assert match is None


def test_load_epc_zero_row_postcode_filter_returns_empty_not_column_error(tmp_path):
    """Filtering a valid EPC CSV or directory to a non-existent postcode outward (0 rows)
    should validate schema against the unfiltered source and return 0 records cleanly, while
    still rejecting CSVs missing the identifier column."""
    from landlord_radar.epc import load_epc_directory

    rows = (
        "EPC0000000001,100000000001,12 Example Road,LS6 1AA,D,5,85.4,House,Semi-Detached,15/03/2022,Rented (private)\n"
        "EPC0000000002,100000000002,14 Example Road,LS6 1AA,C,4,72.1,Flat,End-Terrace,01/06/2021,Owner-occupied\n"
        "EPC0000000003,100000000003,16 Example Road,LS6 1AA,B,3,60.0,Flat,Mid-Terrace,10/02/2020,Owner-occupied\n"
        "EPC0000000004,100000000004,18 Example Road,LS6 1AA,E,6,110.2,House,Detached,05/09/2023,Rented (social)\n"
    )
    csv_path = tmp_path / "certificates-2026.csv"
    csv_path.write_text(CSV_HEADER + rows)
    load_single = load_epc_csv(csv_path, postcode_outward={"ZZ99"})
    assert load_single.records == []
    assert "lmk_key" in load_single.mapping.mapping

    load_dir = load_epc_directory(tmp_path, postcode_outward={"ZZ99"})
    assert load_dir.records == []

    bad = tmp_path / "bad.csv"
    bad.write_text("Address1,Postcode\n12 Example Road,LS6 1AA\n")
    with pytest.raises(ValueError, match="No certificate identifier column"):
        load_epc_csv(bad, postcode_outward={"ZZ99"})
