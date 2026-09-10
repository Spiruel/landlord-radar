"""End-to-end run on synthetic fixtures with a labelled evaluation set.

Fixtures are synthetic because the real registers and listings cannot be
reached from this environment, but the labels encode the failure modes that
matter: street-only listings, comma-less addresses, unit ranges, family lets
that are not HMOs, self-contained flats that are not HMOs, lapsed licences and
a register column whose header lies about its contents.

Run: uv run python scripts/demo.py
"""

from __future__ import annotations

import datetime as dt
import pathlib
import tempfile
import textwrap

import pandas as pd

from landlord_radar.ingest import load_register
from landlord_radar.licensing import Designation
from landlord_radar.linkage import LicenceIndex
from landlord_radar.normalise import normalise_address
from landlord_radar.schema import EpcRecord, Listing, SchemeType, Tenure
from landlord_radar.triage import precision_at_k, review_queue, summarise, triage_listing

SEEN = dt.date(2026, 9, 1)
# The register export is taken on the same day the rest of the corpus is
# observed; L009 below is seen a few days after it to exercise the snapshot
# staleness gate without disturbing the other listings' absence reasoning.
REGISTER_SNAPSHOT = SEEN

# --------------------------------------------------------------------------
# Synthetic council register, with realistically awkward headers.
# "Occupancy" here holds status strings, not numbers: the ingest validator
# should reject it rather than mapping it to max_persons.
# --------------------------------------------------------------------------
REGISTER_CSV = textwrap.dedent("""\
    Case Reference,Premises Address,Post Code,Licence Type,Maximum number of persons,Number of lettable rooms,Date of Issue,Valid Until,Licence Holder,Occupancy
    HMO/2023/001,"12 Ashfield Road, Leeds",LS6 1AA,Mandatory HMO,5,5,01/04/2023,31/03/2028,A Patel,Licensed
    HMO/2023/002,"Flats 1-4, 30 Ashfield Road, Leeds",LS6 1AA,Additional,4,4,01/06/2023,31/05/2028,Northgate Lettings Ltd,Licensed
    HMO/2021/003,"88 Victoria Terrace, Leeds",LS6 2BB,Mandatory HMO,6,6,01/09/2021,31/08/2024,R Singh,Expired
    HMO/2024/004,"4 Brudenell Grove, Leeds",LS6 1HR,Mandatory HMO,7,7,15/01/2024,14/01/2029,Brudenell Property Co,Licensed
    HMO/2024/005,"Flat 3, 51 Hyde Park Road, Leeds",LS6 1AH,Additional,4,4,01/02/2024,31/01/2029,M Ali,Licensed
    """)

DESIGNATIONS = [
    Designation(
        council="Leeds",
        scheme=SchemeType.ADDITIONAL,
        start=dt.date(2022, 1, 1),
        end=dt.date(2027, 12, 31),
        min_occupants=3,
        min_households=2,
        postcode_outward=("LS6",),
        notes="Synthetic designation for demo purposes only.",
    ),
]

# --------------------------------------------------------------------------
# Listings. `label` is the adjudicated truth for the flag kind in `expect`.
# --------------------------------------------------------------------------
LISTINGS: list[tuple[Listing, set[str]]] = [
    # 1. Clean positive: 6-bed share, street has licences but not this number.
    (
        Listing(
            listing_id="L001",
            source="demo",
            address=normalise_address("Kelsall Terrace, Leeds LS6 1RP"),
            seen=SEEN,
            bedrooms=6,
            tenure=Tenure.ROOM_ONLY,
            rent_pcm=2400,
            description="Six bedroom student house share, all bills included, pppw rates.",
        ),
        {"no_licence_mandatory", "no_licence_additional"},
    ),
    # 2. True negative: family let, four beds, no sharing.
    (
        Listing(
            listing_id="L002",
            source="demo",
            address=normalise_address("22 Ashfield Road, Leeds, LS6 1AA"),
            seen=SEEN,
            bedrooms=4,
            tenure=Tenure.WHOLE_PROPERTY,
            rent_pcm=1500,
            description="Lovely four bedroom family home, not suitable for sharers.",
        ),
        set(),
    ),
    # 3. True negative: self-contained flat, cannot be an HMO from the advert.
    (
        Listing(
            listing_id="L003",
            source="demo",
            address=normalise_address("Flat 2, 30 Ashfield Road, Leeds LS6 1AA"),
            seen=SEEN,
            bedrooms=2,
            tenure=Tenure.WHOLE_PROPERTY,
            property_type="Purpose built flat",
            rent_pcm=950,
            description="Two bed self-contained apartment.",
        ),
        set(),
    ),
    # 4. Over-occupancy against a matched licence, explicit tenant cap.
    (
        Listing(
            listing_id="L004",
            source="demo",
            address=normalise_address("12 Ashfield Rd, Leeds, LS6 1AA"),
            seen=SEEN,
            bedrooms=7,
            max_tenants=7,
            tenure=Tenure.ROOM_ONLY,
            rent_pcm=3150,
            description="Seven bedroom HMO, sharers welcome, seven tenants maximum.",
        ),
        {"over_occupancy"},
    ),
    # 5. Lapsed licence, comma-less address to exercise the normaliser.
    (
        Listing(
            listing_id="L005",
            source="demo",
            address=normalise_address("88 victoria terr leeds ls6 2bb"),
            seen=SEEN,
            bedrooms=6,
            tenure=Tenure.ROOM_ONLY,
            rent_pcm=2700,
            description="Six bed house share for students, bills included.",
        ),
        {"lapsed_licence"},
    ),
    # 6. Text-only breaches, no address matching involved.
    (
        Listing(
            listing_id="L006",
            source="demo",
            address=normalise_address("14 Cardigan Lane, Leeds LS4 2LE"),
            seen=SEEN,
            bedrooms=2,
            tenure=Tenure.WHOLE_PROPERTY,
            rent_pcm=1100,
            deposit=1800,
            epc_band="F",
            description=(
                "Two bed terrace. Admin fee of £150 payable on application. "
                "Holding deposit of £500 required. No DSS."
            ),
        ),
        {"excessive_deposit", "excessive_holding_deposit", "prohibited_fee",
         "discriminatory_terms", "mees_breach"},
    ),
    # 7. Street-only listing on a street with licences: base rate only,
    #    must not be presented as a specific accusation.
    (
        Listing(
            listing_id="L007",
            source="demo",
            address=normalise_address("Ashfield Road, Leeds LS6"),
            seen=SEEN,
            bedrooms=5,
            tenure=Tenure.ROOM_ONLY,
            rent_pcm=2100,
            description="Five bedroom house share available, students welcome.",
        ),
        set(),
    ),
    # 8. Matched unit inside an expanded range: licensed, so no flag.
    (
        Listing(
            listing_id="L008",
            source="demo",
            address=normalise_address("Flat 3, 51 Hyde Park Road, Leeds, LS6 1AH"),
            seen=SEEN,
            bedrooms=4,
            tenure=Tenure.ROOM_ONLY,
            rent_pcm=1600,
            description="Four bed flat share, sharers welcome, bills included.",
        ),
        set(),
    ),
    # 9. Same facts as L001, but seen after the register snapshot date. The
    #    street genuinely has no licence in this register, yet no absence flag
    #    may fire: a licence could have been granted in the days since the
    #    snapshot was taken. This is the hard gate from CLAUDE.md invariant 5,
    #    not a probability discount.
    (
        Listing(
            listing_id="L009",
            source="demo",
            address=normalise_address("Kelsall Terrace, Leeds LS6 1RP"),
            seen=REGISTER_SNAPSHOT + dt.timedelta(days=3),
            bedrooms=6,
            tenure=Tenure.ROOM_ONLY,
            rent_pcm=2400,
            description="Six bedroom student house share, all bills included, pppw rates.",
        ),
        set(),
    ),
]

EPC = {
    "L006": EpcRecord(
        lmk_key="EPC006",
        uprn="100000000006",
        address=normalise_address("14 Cardigan Lane, Leeds LS4 2LE"),
        current_band="F",
        habitable_rooms=4,
        lodgement_date=dt.date(2019, 5, 2),
    ),
    "L001": EpcRecord(
        lmk_key="EPC001",
        uprn="100000000001",
        address=normalise_address("Kelsall Terrace, Leeds LS6 1RP"),
        current_band="D",
        habitable_rooms=4,
        lodgement_date=dt.date(2022, 3, 11),
    ),
}


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = pathlib.Path(tmp) / "leeds_register.csv"
        csv_path.write_text(REGISTER_CSV)
        load = load_register(csv_path, council="Leeds", snapshot_date=REGISTER_SNAPSHOT)
    print(load.report())
    print()

    index = LicenceIndex(snapshot_date=load.snapshot_date)
    by_id = {lic.licence_id: lic for lic in load.licences}
    for lic in load.licences:
        index.add(lic.licence_id, lic.address)
    print(f"Indexed {len(index)} licence addresses "
          f"(from {len(REGISTER_CSV.strip().splitlines()) - 1} register rows).")
    print()

    results = []
    truth: dict[tuple[str, str], bool] = {}
    for listing, label in LISTINGS:
        res = triage_listing(
            listing,
            index,
            by_id,
            DESIGNATIONS,
            epc=EPC.get(listing.listing_id),
            council="Leeds",
            plausible_dwellings=60,
        )
        results.append(res)
        for flag in res.flags:
            truth[(listing.listing_id, flag.kind.value)] = flag.kind.value in label

    print("Per-listing outcome")
    print("-" * 78)
    for res in results:
        kinds = ", ".join(f"{f.kind.value}@{f.p_joint:.2f}" for f in res.flags) or "clean"
        print(f"{res.listing.listing_id}  {kinds}")
    print()

    queue = review_queue(results, min_score=0.30)
    print(f"Review queue ({len(queue)} flags at p_joint >= 0.30)")
    print("-" * 78)
    for flag in queue:
        print(f"[{flag.p_joint:>5.2f}] {flag.listing_id}  {flag.kind.value}  "
              f"(id={flag.p_identity:.2f} x breach={flag.p_breach:.2f})  {flag.severity.value}")
        for line in flag.evidence[:2]:
            print(f"         {line}")
    print()

    print("Summary:", summarise(results))
    for k in (3, 5, len(queue)):
        if k:
            print(f"precision@{k}: {precision_at_k(queue, truth, k)}")


if __name__ == "__main__":
    main()
