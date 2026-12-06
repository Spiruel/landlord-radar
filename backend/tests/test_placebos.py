"""Placebo adverts: innocent by construction, through the whole chain to publication.

A synthetic district (LS6, one register copy taken today) with licensed houses, a
street with no licences, and EPC homes. Each placebo advert is run through
triage_listing, stored, exported (webapp.build_site_payload), calibrated once and
sanitised exactly as the site is, and must not be published or carry an active
licence finding. Positive controls run through the same chain and must be caught,
so a clean placebo can't come from a chain that catches nothing.

The live version, against the real registers and the real pipeline script, is
scripts/run_placebos.py.
"""

from __future__ import annotations

import datetime as dt
import random
from pathlib import Path

import pytest

from landlord_radar.calibration import recalibrate_payload, sanitise_public_payload
from landlord_radar.constants import NATIONAL_UNLICENSED_SHARE
from landlord_radar.linkage import LicenceIndex
from landlord_radar.normalise import normalise_address
from landlord_radar.schema import FlagKind, Licence, Listing, SchemeType, Tenure
from landlord_radar.store import connect, insert_flags, upsert_listings
from landlord_radar.triage import triage_listing
from landlord_radar.webapp import build_site_payload

TODAY = dt.date.today()
RUN_ID = "run-20261205T000000Z"
COUNCIL = "Leeds"
LICENSED = {  # door on Oak Road -> persons licensed
    12: 6, 14: 5, 20: 7, 31: 8,
}
ELM_LICENSED = {3: 5}
LICENCE_KINDS = {"no_licence_mandatory", "no_licence_additional", "no_licence_selective", "over_occupancy"}
SHARE = "Double room in a shared house of professionals. Rent per room, bills included."


def _licences() -> dict[str, Licence]:
    out = {}
    for street, doors in (("Oak Road", LICENSED), ("Elm Street", ELM_LICENSED)):
        for door, persons in doors.items():
            lid = f"HMO/{street[:3]}/{door}"
            out[lid] = Licence(
                licence_id=lid, council=COUNCIL, scheme=SchemeType.MANDATORY, max_persons=persons,
                address=normalise_address(f"{door} {street}, Leeds, LS6 1AA"), snapshot_date=TODAY,
                expires=TODAY + dt.timedelta(days=900))
    return out


def _index(licences: dict[str, Licence]) -> LicenceIndex:
    idx = LicenceIndex()
    for lid, lic in licences.items():
        idx.add(lid, lic.address, snapshot_date=TODAY)
    return idx


def _advert(i: int, place: str, beds: int, *, room: bool = True, desc: str = SHARE, agent: str | None = None) -> Listing:
    return Listing(
        listing_id=f"openrent-{900 + i}", source="openrent", address=normalise_address(f"{place}, LS6"),
        bedrooms=beds, tenure=Tenure.ROOM_ONLY if room else Tenure.WHOLE_PROPERTY,
        property_type="House", rent_pcm=600.0 if room else 1800.0, description=desc, seen=TODAY,
        url=f"https://www.openrent.co.uk/{900 + i}", agent=agent or f"Placebo {i}", lat=53.8170, lng=-1.5630,
    )


def _publish(tmp_path: Path, adverts: list[Listing], licences: dict[str, Licence],
             completeness: float | None = None, swept: set[str] = frozenset()) -> tuple[dict, set[str]]:
    """Triage, store, export, calibrate once and sanitise: the site's chain. With
    `completeness`, the register is taken as measured that complete, the condition
    under which the chain is most willing to call a home unlicensed. `swept` adverts are
    given the street sweep's result that no home on the street could make the let legal
    (store.street sweeps aren't modelled here)."""
    idx = _index(licences)
    results = [triage_listing(a, idx, licences, [], council=COUNCIL) for a in adverts]
    tmp_path.mkdir(parents=True, exist_ok=True)
    db = tmp_path / "store.duckdb"
    conn = connect(db)
    upsert_listings(conn, adverts)
    insert_flags(conn, RUN_ID, results)
    conn.execute("INSERT INTO registers (council, snapshot_date, source_path, n_licences) VALUES (?, ?, 'x', ?)",
                 [COUNCIL, TODAY, len(licences)])
    for lid, lic in licences.items():
        a = lic.address
        conn.execute(
            "INSERT INTO licences (council, licence_id, street_key, primary_number, postcode_outward, postcode_inward, "
            "address_raw, scheme, max_persons, snapshot_date) VALUES (?, ?, ?, ?, ?, ?, ?, 'mandatory', ?, ?)",
            [COUNCIL, lid, a.street_key, a.primary_number, a.postcode_outward, a.postcode_inward,
             f"{a.primary_number} {a.street_key}", lic.max_persons, TODAY])
    conn.close()
    raw = build_site_payload(db)
    if completeness is not None:
        regs = [r for r in raw.get("registers") or [] if r.get("council") == COUNCIL]
        reg = regs[0] if regs else {"council": COUNCIL}
        if not regs:
            raw.setdefault("registers", []).append(reg)
        reg["completeness"] = {"mandatory": completeness, "other": completeness}
    for prop in raw.get("properties") or []:
        if prop["listing_id"] in swept:
            prop["street_alternative_status"] = "stronger_match"
    cal = recalibrate_payload(raw)
    published = {p["listing_id"] for p in sanitise_public_payload(cal)["properties"]}
    return {p["listing_id"]: p for p in cal["properties"]}, published


ACCUSING = ("likely_illegal", "high_priority")


def _accused(prop: dict | None) -> set[str]:
    """Licence findings stronger than the prior: in an accusing tier, or with more
    confidence than the national share of licensable HMOs that are unlicensed. A
    street-only advert on a street with licences keeps that prior (it could be any
    house there), which is not an accusation."""
    if not prop:
        return set()
    out = {f["kind"] for f in prop.get("calibrated_flags") or []
           if f["kind"] in LICENCE_KINDS and f.get("status", "active") == "active"
           and (f.get("p_joint") or 0) > NATIONAL_UNLICENSED_SHARE}
    if prop.get("verdict_tier") in ACCUSING:
        out.add(prop["verdict_tier"])
    return out


def _p(props: dict, lid: str) -> float:
    """p_statutory, 0 for an advert the export drops for having no finding at all."""
    return (props.get(lid) or {}).get("p_statutory") or 0.0


def _licence_findings(prop: dict | None) -> set[str]:
    if not prop:
        return set()
    return {f["kind"] for f in prop.get("calibrated_flags") or []
            if f["kind"] in LICENCE_KINDS and f.get("status", "active") == "active" and (f.get("p_joint") or 0) > 0}


# ---------------------------------------------------------------------------
# Placebos: none may be published or carry a licence finding.
# ---------------------------------------------------------------------------

def _licensed_placebos() -> list[Listing]:
    ads, i = [], 0
    for door, persons in LICENSED.items():
        for place, room in ((f"{door} Oak Road", True), ("Oak Road", True), (f"{door} Oak Road", False)):
            for beds in range(1, persons + 1):  # every size the licence allows
                ads.append(_advert(i, place, beds, room=room))
                i += 1
    return ads


@pytest.mark.parametrize("completeness", [None, 0.95])
def test_licensed_houses_advertised_within_their_licence_are_never_published(tmp_path, completeness):
    ads = _licensed_placebos()
    props, published = _publish(tmp_path, ads, _licences(), completeness)
    assert published.isdisjoint(a.listing_id for a in ads)
    wrong = {a.listing_id: _accused(props.get(a.listing_id)) for a in ads}
    assert not any(wrong.values()), {k: v for k, v in wrong.items() if v}
    # With the house number, the licence is found: nothing at all.
    numbered = [a for a in ads if a.address.primary_number is not None]
    assert not any(_licence_findings(props.get(a.listing_id)) for a in numbered)


@pytest.mark.parametrize("completeness", [None, 0.95])
def test_small_lets_on_an_unlicensed_street_are_never_published(tmp_path, completeness):
    ads = [_advert(i, place, beds, room=False, desc="A bright flat close to shops and transport.")
           for i, (place, beds) in enumerate((p, b) for p in ("4 Birch Lane", "Birch Lane", "9 Birch Lane")
                                             for b in (1, 2))]
    props, published = _publish(tmp_path, ads, _licences(), completeness)
    assert published.isdisjoint(a.listing_id for a in ads)
    assert not any(_licence_findings(props.get(a.listing_id)) for a in ads)


def test_a_council_whose_register_we_dont_hold_gets_no_licence_finding(tmp_path):
    ads = [_advert(i, place, 8) for i, place in enumerate(("5 Birch Lane", "Birch Lane", "12 Oak Road"))]
    props, published = _publish(tmp_path, ads, {})
    # No register at all: nothing to be absent from.
    assert published.isdisjoint(a.listing_id for a in ads)
    assert not any(k.startswith("no_licence") for a in ads for k in _licence_findings(props.get(a.listing_id)))


INNOCENT_WORDING = [
    "Families welcome, children welcome. Rent per room, bills included, shared house.",
    "We welcome tenants receiving housing benefit or universal credit. Shared house, rent per room.",
    "Holding deposit of one week's rent. Tenancy deposit of five weeks' rent, protected in a government scheme.",
    "Rent is payable monthly in advance. Shared house of professionals, rent per room.",
    "No bidding: the advertised rent is the rent. Room in a shared house.",
    "No smoking inside. No pets due to the lease. Shared house, rent per room.",
    "No fees to tenants. Referencing at the landlord's expense. Shared house.",
]


@pytest.mark.parametrize("text", INNOCENT_WORDING)
def test_lawful_wording_raises_no_statutory_finding(tmp_path, text):
    ad = _advert(0, "12 Oak Road", 5, desc=text)
    props, published = _publish(tmp_path, [ad], _licences())
    prop = props.get(ad.listing_id) or {}
    active = {f["kind"] for f in prop.get("calibrated_flags") or [] if (f.get("p_joint") or 0) > 0}
    assert ad.listing_id not in published and not active, active


# ---------------------------------------------------------------------------
# Invariances: things that carry no information must not change the outcome.
# ---------------------------------------------------------------------------

def _scores(props: dict, ads: list[Listing]) -> dict[str, tuple]:
    return {a.listing_id: (props[a.listing_id]["verdict_tier"], props[a.listing_id]["p_statutory"])
            for a in ads if a.listing_id in props}


def test_order_of_adverts_does_not_change_any_verdict(tmp_path):
    ads = _licensed_placebos()[:12] + [_advert(100 + i, f"{d} Elm Street", 7) for i, d in enumerate((5, 7, 9))]
    a, _ = _publish(tmp_path / "a", ads, _licences())
    shuffled = ads[:]
    random.Random(3).shuffle(shuffled)
    b, _ = _publish(tmp_path / "b", shuffled, _licences())
    assert _scores(a, ads) == _scores(b, ads)


@pytest.mark.parametrize("rewrite", [str.upper, lambda s: s.replace("Street", "St"), lambda s: s + " "])
def test_harmless_address_rewrites_do_not_change_the_verdict(tmp_path, rewrite):
    ads = [_advert(i, f"{d} Elm Street", 7) for i, d in enumerate((5, 7, 9))]
    re_ads = [a.model_copy(update={"address": normalise_address(rewrite(f"{d} Elm Street") + ", LS6")})
              for a, d in zip(ads, (5, 7, 9))]
    a, _ = _publish(tmp_path / "a", ads, _licences())
    b, _ = _publish(tmp_path / "b", re_ads, _licences())
    assert _scores(a, ads) == _scores(b, re_ads)


def test_licensing_the_advertised_house_never_raises_suspicion(tmp_path):
    """Monotonicity: one more licence, for the advert's own house, can only help it."""
    ads = [_advert(i, f"{d} Elm Street", 7) for i, d in enumerate((5, 7, 9))]
    before, _ = _publish(tmp_path / "a", ads, _licences())
    lics = _licences()
    for d in (5, 7, 9):
        lics[f"HMO/Elm/{d}"] = Licence(licence_id=f"HMO/Elm/{d}", council=COUNCIL, scheme=SchemeType.MANDATORY,
                                       max_persons=8, address=normalise_address(f"{d} Elm Street, Leeds, LS6 1AA"),
                                       snapshot_date=TODAY, expires=TODAY + dt.timedelta(days=900))
    after, published = _publish(tmp_path / "b", ads, lics)
    for a in ads:
        assert _p(after, a.listing_id) <= _p(before, a.listing_id)
        assert not _licence_findings(after.get(a.listing_id))
    assert published.isdisjoint(a.listing_id for a in ads)


def test_repeating_an_advert_never_raises_its_score(tmp_path):
    ad = _advert(0, "7 Elm Street", 7, agent="Same Landlord")
    once, _ = _publish(tmp_path / "a", [ad], _licences())
    again = [ad] + [ad.model_copy(update={"listing_id": f"openrent-{950 + k}", "url": f"https://x/{k}"})
                    for k in range(4)]
    many, _ = _publish(tmp_path / "b", again, _licences())
    best_many = max((p["p_statutory"] or 0 for p in many.values()), default=0.0)
    assert best_many <= _p(once, ad.listing_id) + 1e-9


# ---------------------------------------------------------------------------
# Positive controls: the same chain must catch the obvious case.
# ---------------------------------------------------------------------------

def test_positive_control_an_unlicensed_numbered_large_share_is_caught(tmp_path):
    ads = [_advert(i, f"{d} Elm Street", 7) for i, d in enumerate((5, 7, 9))]
    props, published = _publish(tmp_path, ads, _licences())
    for a in ads:
        assert "no_licence_mandatory" in _licence_findings(props[a.listing_id])


def test_positive_control_a_house_over_its_licence_is_not_a_placebo(tmp_path):
    # 12 Oak Road is licensed for 6; a 9-bedroom room let there is over it, never clean.
    ad = _advert(0, "12 Oak Road", 9)
    props, _ = _publish(tmp_path, [ad], _licences())
    assert _licence_findings(props[ad.listing_id])


def test_positive_control_publication_is_reachable_with_a_trusted_register(tmp_path):
    """Without this, "no placebo was published" could mean "nothing can be"."""
    ad = _advert(0, "5 Birch Lane", 7)
    props, published = _publish(tmp_path, [ad], _licences(), completeness=0.95)
    assert props[ad.listing_id]["verdict_tier"] == "high_priority" and ad.listing_id in published
    props, published = _publish(tmp_path / "swept", [ad], _licences(), completeness=0.95, swept={ad.listing_id})
    assert props[ad.listing_id]["verdict_tier"] == "likely_illegal" and ad.listing_id in published, (props[ad.listing_id]["verdict_tier"], props[ad.listing_id]["p_statutory"])
