"""Resolve a postcode to its local authority (council) and electoral ward.

This exists for CLAUDE.md backlog item 3: "Postcode to local authority via
ONS NSPL, and ward geometry for designations, replacing the postcode-outward
proxy." Two real gaps this closes:

1. ``store.review_queue``/``property_rollup``'s "council" column previously
   had no authoritative source - it showed whichever council's OWN loaded
   licences happened to share a postcode-outward code with the listing (see
   store.py's ``covering`` CTE), which is null for any postcode no loaded
   register mentions at all, and can show the wrong council at an outward
   code that straddles two authorities.

2. ``licensing.Designation.wards`` has existed since schemes.yaml's own
   design but was entirely inert - ``Designation.covers`` could not resolve
   an address to a ward, so any designation recorded with ``wards`` but no
   ``postcode_outward`` proxy covered nothing (see that docstring). Council
   designations are drawn by ward far more often than by postcode, so this
   was the harder half of the backlog item, and the reason the Manchester
   Miles Platting/Newton Heath and other ward-only designations researched
   for schemes.yaml were left as comments rather than entries.

Rather than downloading the full ONS National Statistics Postcode Lookup
(NSPL) - a ~2.7 million row national file, most of it irrelevant to whatever
postcodes this run's listings actually touch - this uses postcodes.io
(api.postcodes.io), a free, unauthenticated, open-source lookup service
built directly on that same ONS NSPL data (refreshed on the same quarterly
cadence as the source). Verified this session: no API key, no auth header,
plain JSON POST, ~batches of 100 in one round trip. Same acquisition/
parsing split as exemptions.py, and the same invariant 7 rule: fetch_
postcode_areas does real network I/O and is never called from a test.

Three real limitations:

1. postcodes.io returns ``null`` for a postcode it doesn't recognise
   (mistyped, or genuinely not yet allocated) - dropped silently, the same
   "no positive resolution beats a guess" convention every loader in this
   codebase follows, rather than falling back to a coarser guess.

2. Ward and local-authority BOUNDARIES are redrawn periodically (the most
   recent general review cycle). A designation notice's ward name is only
   guaranteed to match postcodes.io's current ``admin_ward`` when neither
   has been redrawn since the notice was published - this is not checked
   here. Treat a ward-name match as strong evidence, not certainty, exactly
   the same caveat schemes.yaml's own header already applies to the
   postcode-outward proxy this supersedes.

3. The full-postcode bulk lookup (``fetch_postcode_areas``) needs a house-
   number-grade postcode (outward AND inward parts). Verified this session
   against the real OpenRent scrape this pipeline actually runs against:
   0 of 4019 listings carry one - OpenRent's own location field is
   outward-code-only, structurally, not an occasional gap (the same fact
   street_level_discrepancy_flags' own docstring already records about
   house numbers). ``fetch_outcode_areas`` exists for exactly this case:
   the ``/outcodes/{code}`` endpoint resolves an OUTWARD code alone, at
   the cost of returning every admin_district/admin_ward the code's real
   postcodes fall under, as a list, rather than one answer - see its own
   docstring for how that's handled. It gives a real council for most
   outward codes (an outward code straddling two authorities, e.g. RM8
   spanning Barking and Dagenham and Redbridge - verified this session -
   correctly resolves to neither, not a guess) but never a ward, since an
   outward code routinely covers a dozen-plus wards.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

_POSTCODES_IO_BULK_URL = "https://api.postcodes.io/postcodes"
_POSTCODES_IO_OUTCODE_URL = "https://api.postcodes.io/outcodes/{}"

# postcodes.io's own documented cap on how many postcodes one bulk lookup
# request may carry - not a guess.
_BULK_BATCH_SIZE = 100


def normalise_postcode_key(postcode: str) -> str:
    """The join key used throughout this module and store.postcode_areas:
    upper-cased, spaces stripped, so "SW1A 1AA" and "sw1a1aa" hit the same
    cache row regardless of which form a caller happens to have."""
    return postcode.upper().replace(" ", "")


@dataclass(slots=True)
class PostcodeArea:
    """One postcode's council/ward resolution."""

    postcode: str  # normalise_postcode_key(...) form - the cache/lookup key
    council: str  # ONS "admin_district" - the local authority name
    council_code: str | None  # ONS GSS code, e.g. "E09000033"
    ward: str | None  # ONS "admin_ward"
    ward_code: str | None
    easting: float | None
    northing: float | None


def fetch_postcode_areas(postcodes: set[str]) -> list[PostcodeArea]:
    """Real network I/O against the live postcodes.io bulk lookup - see
    module docstring for what was verified about this service. Never called
    from a test (invariant 7); scripts/run_openrent_pipeline.py's
    --resolve-councils is the only real caller.

    Batches ``postcodes`` into groups of ``_BULK_BATCH_SIZE`` (postcodes.io's
    own per-request cap), one POST per batch. A postcode the service doesn't
    recognise is simply absent from the result - see module docstring.
    """
    out: list[PostcodeArea] = []
    ordered = sorted(postcodes)
    for start in range(0, len(ordered), _BULK_BATCH_SIZE):
        batch = ordered[start : start + _BULK_BATCH_SIZE]
        payload = {"postcodes": batch}
        req = urllib.request.Request(
            _POSTCODES_IO_BULK_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read())
        out.extend(parse_postcode_area_records(body.get("result", [])))
    return out


def parse_postcode_area_records(raw_results: list[dict]) -> list[PostcodeArea]:
    """Real field names verified this session against api.postcodes.io:
    each entry is ``{"query": <postcode as sent>, "result": {...} | null}``;
    ``result`` is null for an unrecognised postcode (dropped - see module
    docstring) and otherwise carries ``postcode``, ``admin_district``,
    ``admin_ward``, ``eastings``/``northings``, and a ``codes`` object with
    the ONS GSS codes for each. A recognised postcode with no admin_district
    at all (there is no known real case, but the field is technically
    optional in the schema) is also dropped rather than cached with an
    empty council name.
    """
    out: list[PostcodeArea] = []
    for entry in raw_results:
        result = entry.get("result")
        if not result:
            continue
        council = result.get("admin_district")
        if not council:
            continue
        codes = result.get("codes") or {}
        out.append(
            PostcodeArea(
                postcode=normalise_postcode_key(result["postcode"]),
                council=str(council),
                council_code=codes.get("admin_district"),
                ward=result.get("admin_ward"),
                ward_code=codes.get("admin_ward"),
                easting=result.get("eastings"),
                northing=result.get("northings"),
            )
        )
    return out


def fetch_outcode_areas(postcode_outward: set[str]) -> list[PostcodeArea]:
    """Council-only resolution keyed on an OUTWARD code alone - the
    fallback this module needs because real listings routinely carry no
    inward code at all (see module docstring's limitation 3). One GET per
    outward code (no bulk endpoint for outcodes) - the same per-postcode-
    area cost profile as exemptions.fetch_exemptions_by_postcode. Real
    network I/O: never called from a test (invariant 7).

    Returned ``PostcodeArea.postcode`` is the bare outward code (e.g.
    "RM8"), not a full postcode - store.postcode_areas doesn't distinguish
    the two key shapes (a full-postcode key is always strictly longer, so
    the two never collide), and store.load_postcode_areas/scripts/run_
    openrent_pipeline.py's own lookup tries the full-postcode key first,
    falling back to the outward-only one only when nothing more precise is
    cached - see that script's council/ward resolution section.
    """
    out: list[PostcodeArea] = []
    for outward in sorted(postcode_outward):
        req = urllib.request.Request(
            _POSTCODES_IO_OUTCODE_URL.format(outward.upper()),
            headers={"Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                body = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            if exc.code == 404:  # outward code not recognised at all
                continue
            raise
        area = parse_outcode_area_record(outward, body.get("result") or {})
        if area is not None:
            out.append(area)
    return out


def parse_outcode_area_record(outward: str, result: dict) -> PostcodeArea | None:
    """One /outcodes/{code} response - real field names verified this
    session: ``admin_district``/``admin_ward`` are LISTS (an outward code
    covers many real postcodes, potentially several authorities/wards), not
    single values like the full-postcode endpoint. Resolved to a council
    only when the list holds exactly one distinct value - two or more means
    this outward code genuinely straddles authorities (verified this
    session: RM8 spans Barking and Dagenham and Redbridge) and the honest
    answer is "not resolvable at this granularity", not a guess at one of
    them. ``ward`` is always None here - even a single-council outcode
    routinely covers a dozen-plus wards, so it is never safe to pick one.
    """
    districts = {d for d in (result.get("admin_district") or []) if d}
    if len(districts) != 1:
        return None
    return PostcodeArea(
        postcode=outward.upper(),
        council=next(iter(districts)),
        council_code=None,
        ward=None,
        ward_code=None,
        easting=result.get("eastings"),
        northing=result.get("northings"),
    )
