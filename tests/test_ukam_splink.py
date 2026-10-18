"""Offline unit tests for uk_address_matcher UPRN linkage (ukam_linkage.py)
and Splink 4 landlord entity resolution (entity_resolution.py).
"""

from __future__ import annotations

import datetime as dt

from landlord_radar.entity_resolution import (
    clean_landlord_name,
    cluster_landlord_entities,
    cluster_licence_holders,
)
from landlord_radar.ingest import ColumnMapping, RegisterLoad
from landlord_radar.normalise import NormalisationStats, normalise_address
from landlord_radar.schema import EpcRecord, Flag, FlagKind, Licence, Listing, Severity
from landlord_radar.store import connect, insert_flags, upsert_epc_records, upsert_listings, upsert_register
from landlord_radar.triage import TriageResult
from landlord_radar.ukam_linkage import link_licences_to_uprn


def test_ukam_links_licences_to_epc_uprn_across_locality_and_abbreviation():
    conn = connect(":memory:")
    lic = Licence(
        licence_id="HMO/101",
        council="Leeds",
        address=normalise_address("12 Ashfield Rd, Headingley, Leeds, LS6 1AA"),
    )
    load = RegisterLoad(
        licences=[lic],
        mapping=ColumnMapping(),
        stats=NormalisationStats(),
        snapshot_date=dt.date(2026, 9, 1),
    )
    upsert_register(conn, load, council="Leeds", source_path="leeds.csv")

    epc_match = EpcRecord(
        lmk_key="LMK-1",
        uprn="100050001",
        address=normalise_address("12 ASHFIELD ROAD, LEEDS, LS6 1AA"),
        current_band="D",
    )
    epc_other = EpcRecord(
        lmk_key="LMK-2",
        uprn="100050002",
        address=normalise_address("99 BECKETT STREET, LEEDS, LS6 1AA"),
        current_band="C",
    )
    upsert_epc_records(conn, [epc_match, epc_other])

    matched = link_licences_to_uprn(conn)
    assert len(matched) == 1
    assert matched.iloc[0]["licence_id"] == "HMO/101"
    assert matched.iloc[0]["uprn"] == "100050001"

    stored_uprn = conn.execute(
        "SELECT uprn FROM licences WHERE council = 'Leeds' AND licence_id = 'HMO/101'"
    ).fetchone()[0]
    assert stored_uprn == "100050001"


def test_clean_landlord_name_strips_honorifics_and_corporate_suffixes():
    assert clean_landlord_name("Mr. J. Smith Ltd.") == "j smith"
    assert clean_landlord_name("KATCH HOMES LIMITED") == "katch homes"
    # OpenRent "FirstName X." without phone is scoped by postcode_outward so
    # common names across different cities do not merge.
    assert clean_landlord_name("John S.", postcode_outward="M14", has_phone=False) == "john s m14"
    assert clean_landlord_name("John S.", postcode_outward="SE15", has_phone=False) == "john s se15"
    # With a phone number, the name is not artificially split by postcode.
    assert clean_landlord_name("John S.", postcode_outward="M14", has_phone=True) == "john s"


def test_splink_clusters_licence_holder_variants_and_landlord_entities():
    conn = connect(":memory:")
    lics = [
        Licence(
            licence_id="L1",
            council="Southwark",
            address=normalise_address("10 Rye Lane, London, SE15 5AA"),
            licence_holder="Katch Homes Ltd",
        ),
        Licence(
            licence_id="L2",
            council="Lambeth",
            address=normalise_address("22 Brixton Road, London, SE15 5BB"),
            licence_holder="KATCH HOMES LIMITED",
        ),
        Licence(
            licence_id="L3",
            council="Leeds",
            address=normalise_address("5 Ashfield Road, Leeds, LS6 1AA"),
            licence_holder="Unrelated Northern Estates LLP",
        ),
    ]
    for council in ("Southwark", "Lambeth", "Leeds"):
        subset = [l for l in lics if l.council == council]
        upsert_register(
            conn,
            RegisterLoad(
                licences=subset,
                mapping=ColumnMapping(),
                stats=NormalisationStats(),
                snapshot_date=dt.date(2026, 8, 1),
            ),
            council=council,
            source_path=f"{council}.csv",
        )

    holders_df = cluster_licence_holders(conn)
    top = holders_df.iloc[0]
    assert top["n_licences"] == 2
    assert top["n_councils"] == 2
    assert "Katch Homes Ltd" in top["member_names"]
    assert "KATCH HOMES LIMITED" in top["member_names"]

    # Add two flagged OpenRent listings under "Katch Homes" in SE15
    l1 = Listing(
        listing_id="OR-100",
        source="openrent",
        address=normalise_address("Rye Lane, London, SE15 5AA"),
        seen=dt.date(2026, 9, 1),
        bedrooms=6,
        agent="Katch Homes",
        agent_phone="07911 222333",
    )
    l2 = Listing(
        listing_id="OR-101",
        source="openrent",
        address=normalise_address("Peckham High Street, London, SE15 5CC"),
        seen=dt.date(2026, 9, 1),
        bedrooms=5,
        agent="Katch Homes Ltd",
        agent_phone="+44 7911 222333",
    )
    upsert_listings(conn, [l1, l2])
    for listing in (l1, l2):
        flag = Flag(
            listing_id=listing.listing_id,
            kind=FlagKind.NO_LICENCE_MANDATORY,
            p_identity=0.9,
            p_breach=0.9,
            severity=Severity.STRONG,
            statute="Housing Act 2004 s.72(1)",
        )
        insert_flags(conn, "run-1", [TriageResult(listing=listing, flags=[flag], best_match=None, absence=None)])

    entities = cluster_landlord_entities(conn, persist=True)
    top_entity = entities.iloc[0]
    assert top_entity["n_flagged_listings"] == 2
    assert top_entity["n_licences"] == 2
    assert "07911222333" in top_entity["phones"]
    stored_count = conn.execute("SELECT count(*) FROM landlord_clusters").fetchone()[0]
    assert stored_count >= 3
