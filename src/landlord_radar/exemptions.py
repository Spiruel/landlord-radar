"""Fetch and parse the PRS Exemptions Register - the public register of
registered MEES exemptions (Energy Efficiency (Private Rented Property)
(England and Wales) Regulations 2015 reg 25) - to check a MEES_BREACH flag
against a real, specific reason it might be defeated, instead of always
asserting the flag with "exemptions register not checked" as a permanent
caveat (see triage.check_mees_epc's own evidence text before this module
existed).

Verified this session (2026-09-09) against the real service at
view-energy-efficiency-exemptions.service.gov.uk: a public, unauthenticated
Salesforce Experience Cloud site (robots.txt allows all) exposing a JSON
POST endpoint (searchPropertyExemptionsPaginated) that takes a postcode and
returns registered exemptions - reference number, free-text address,
landlord business name (when given), and registration date. No API key, no
session cookie, no auth header of any kind required - the request payload
itself declares "asGuest": true. Response time ~0.2s per call.

Two real limitations, not glossed over:

1. No UPRN and no exemption TYPE/expiry date in the response - only a
   registration date. Per GOV.UK's own landlord guidance: exemptions
   self-certify (there is no approval step - "Received" is simply "on the
   register", not a status distinct from "valid"), and last 5 years by
   default, 6 months for a new-landlord exemption, or until the tenancy
   ends for a third-party-consent one. Without the type, this module can
   only apply the 5-year default as a plausibility window - see
   EXEMPTION_DEFAULT_VALIDITY_YEARS - and cannot rule out an exemption
   having already lapsed early (the two shorter-duration cases) or still
   running past 5 years (third-party consent, tenancy-length-dependent).
   Deliberately the SAME direction of caution as absence_posterior's
   register_completeness cap: this can defeat a MEES flag with real
   evidence, but never with total certainty.

2. Postcode search is a STRING PREFIX match, not an exact outward-code
   match (verified: searching "M1" returned M14/M16/M19 results too, since
   they all start with "M1") - safe as long as callers always search the
   FULL outward code (e.g. "M14", not "M1"), which is what every caller in
   this codebase already has via CanonAddress.postcode_outward. No UK
   outward code is itself a prefix of another full outward code, so this
   never over-matches when used that way.

No UPRN in the exemption data means resolving one requires the SAME
address-matching this module's caller already has lying around - see
resolve_to_uprn, which reuses epc.best_match against an already-built EPC
AddressIndex rather than duplicating address-matching logic here.

Acquisition (fetch_exemptions, real network I/O) is kept separable from
parsing (parse_exemption_records) and from resolution (resolve_to_uprn),
the same acquisition/analysis split ingest.py, epc.py and openrent.py all
follow (see README's "Scraping" section) - and, per invariant 7, never
called from a test.
"""

from __future__ import annotations

import datetime as dt
import json
import urllib.request
from dataclasses import dataclass

from .normalise import CanonAddress, normalise_address

_EXEMPTIONS_URL = (
    "https://www.view-energy-efficiency-exemptions.service.gov.uk"
    "/webruntime/api/apex/execute?language=en-GB&asGuest=true&htmlEncode=false"
)
_APEX_CLASSNAME = "@udd/01pQ2000003O7XQ"
_APEX_METHOD = "searchPropertyExemptionsPaginated"

# Default exemption validity window - see module docstring's limitation
# note. Most exemption types last exactly this long; the two exceptions
# (6-month new-landlord, tenancy-length third-party-consent) are not
# distinguishable from the API response alone.
EXEMPTION_DEFAULT_VALIDITY_YEARS = 5

# A postcode area with very few registered exemptions makes any one of
# them individually more identifiable - the same "the blocked population
# carries the information" reasoning CLAUDE.md invariant 2 already states
# for address matching, applied here to exemption density. Not used to
# override a real address match (resolve_to_uprn's own EPC-address match
# is always preferred when it clears the bar); only as a fallback hedge
# when address resolution itself fails to name one specific property but
# the area's exemption count is small enough that "some exemption exists
# nearby" is still worth a reviewer's attention on a street-level flag.
SPARSE_POSTCODE_EXEMPTION_THRESHOLD = 2


@dataclass(slots=True)
class Exemption:
    exemption_id: str
    reference: str
    address: CanonAddress
    landlord_name: str | None
    registered_date: dt.date

    def is_presumed_current(self, as_of: dt.date, *, validity_years: int = EXEMPTION_DEFAULT_VALIDITY_YEARS) -> bool:
        """Whether this exemption is still inside the default validity
        window - see module docstring on why this is a presumption, not a
        certainty, in both directions (could have lapsed early, could
        legitimately still be running past the default)."""
        return (as_of - self.registered_date).days <= validity_years * 365


def fetch_exemptions_by_postcode(postcode_outward: str, *, page_size: int = 100, max_pages: int = 20) -> list[dict]:
    """One postcode's worth of raw exemption records from the real PRS
    Exemptions Register API - see module docstring for what was verified
    about this endpoint. Real network I/O: never called from a test
    (invariant 7), and never called during triage itself - see
    fetch_exemptions, the batch entry point every caller should actually
    use, for the acquisition/analysis separation this exists to preserve.

    Paginates until a page returns fewer than ``page_size`` records or
    ``max_pages`` is reached (a safety cap - no real postcode area has
    thousands of exemptions; this guards against an unexpected response
    shape looping forever, not a realistic volume).
    """
    records: list[dict] = []
    for page in range(1, max_pages + 1):
        payload = {
            "namespace": "",
            "classname": _APEX_CLASSNAME,
            "method": _APEX_METHOD,
            "isContinuation": False,
            "params": {"postcode": postcode_outward, "pageSize": page_size, "pageNumber": page},
            "cacheable": False,
        }
        req = urllib.request.Request(
            _EXEMPTIONS_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8", "Accept": "*/*"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read())
        page_records = body.get("returnValue", {}).get("records", [])
        records.extend(page_records)
        if len(page_records) < page_size:
            break
    return records


def parse_exemption_records(raw_records: list[dict]) -> list[Exemption]:
    """Real field names verified this session: Id, Name (a human-readable
    reference like "0102532"), Full_Property_Address__c, PropertyPostcode__c,
    LandlordBusinessName__c (present only sometimes), Registered_Date__c
    (an ISO-8601 UTC timestamp). Rows with no usable address or date are
    dropped rather than guessed at, the same "silence beats a guess"
    convention every other loader in this codebase follows."""
    out: list[Exemption] = []
    for row in raw_records:
        raw_addr = row.get("Full_Property_Address__c")
        if not raw_addr:
            continue
        registered_raw = row.get("Registered_Date__c")
        if not registered_raw:
            continue
        try:
            registered_date = dt.datetime.fromisoformat(registered_raw.replace("Z", "+00:00")).date()
        except ValueError:
            continue
        postcode_hint = row.get("PropertyPostcode__c")
        addr = normalise_address(str(raw_addr), postcode_hint=postcode_hint)
        out.append(
            Exemption(
                exemption_id=str(row.get("Id") or row.get("Name") or raw_addr),
                reference=str(row.get("Name") or ""),
                address=addr,
                landlord_name=row.get("LandlordBusinessName__c"),
                registered_date=registered_date,
            )
        )
    return out


def fetch_exemptions(postcode_outward: set[str]) -> list[Exemption]:
    """Fetch and parse every exemption registered in each of ``postcode_
    outward``'s areas - the batch entry point callers should use (see
    scripts/run_openrent_pipeline.py's --fetch-exemptions). One real
    network round trip per postcode area (~0.2s each, verified) - cheap
    enough against the few hundred areas a typical run's listings touch,
    the same cost profile as this project's other per-postcode-area
    lookups (e.g. epc.load_epc_csv's own postcode pre-filter).
    """
    records: list[Exemption] = []
    for postcode in sorted(postcode_outward):
        raw = fetch_exemptions_by_postcode(postcode)
        records.extend(parse_exemption_records(raw))
    return records


def resolve_to_uprn(
    exemptions: list[Exemption], epc_index, epc_by_key: dict, *, min_posterior: float = 0.5,
) -> dict[str, Exemption]:
    """Resolve each exemption's own free-text address to a UPRN via the
    EPC address index already built for this run - exemption records
    carry no UPRN of their own (see module docstring), but EPC records do,
    and matching one free-text address against another is exactly the
    address-matching problem epc.best_match already solves, so this reuses
    it rather than building a second matcher.

    Returns {uprn: Exemption} for every exemption that resolved
    confidently (>=min_posterior, the same "confident match" bar used
    throughout this codebase) - an exemption whose address doesn't
    resolve is simply absent from the result, not an error; see
    triage.check_mees_street_level's own sparse-postcode fallback for how
    an unresolved-but-nearby exemption can still matter.
    """
    from .epc import best_match

    by_uprn: dict[str, Exemption] = {}
    for exemption in exemptions:
        record = best_match(epc_index, epc_by_key, exemption.address, min_posterior=min_posterior)
        if record is not None and record.uprn:
            by_uprn[record.uprn] = exemption
    return by_uprn
