"""Live cross-check against GOV.UK's public "Find an energy certificate"
search service (find-energy-certificate.service.gov.uk) - not the bulk CSV
download epc.py loads (which is a periodic snapshot, potentially months
stale), but the live, per-search HTML lookup a human reviewer would use to
double-check one street or postcode right now.

Exists because check_no_epc/check_mees_epc/check_mees_street_level can only
ever be as fresh as whatever --epc-csv snapshot was last loaded - a
certificate lodged the week after that download looks identical, from the
local cache alone, to a property that never registered one at all. This
module answers "has anything changed since our snapshot" for exactly the
listings already flagged on that basis, not as a replacement for the bulk
load (this endpoint is not meant for, and would be far too slow for, bulk
ingestion of millions of rows).

IMPORTANT - robots.txt: verified this session that find-energy-certificate.
service.gov.uk's robots.txt disallows "/" for User-agent: * (only two
unrelated pages are allow-listed), unlike the PRS Exemptions Register
(exemptions.py), which explicitly allows all. This is used anyway, by
explicit user decision, on the understanding that calls are: (a) only ever
made for listings a check already flagged, never speculatively; (b) heavily
deduped by street/postcode before any request is made (see store.
live_epc_needing_fetch); (c) cached indefinitely-by-default in the store so
a re-run never repeats a check; and (d) capped per run (--live-epc-check-
limit in scripts/run_openrent_pipeline.py). Re-evaluate this trade-off if
that service's terms or robots.txt change, or if request volume ever grows
past "a handful of already-flagged streets per run."

Two search routes, most precise first:

1. ``search_epc_by_postcode`` - exact, full postcode only (verified this
   session: a bare outward code returns HTTP 400, not a district-wide
   result - the live service has no outcode-level search at all, unlike
   postcodes.io). Real listings essentially never carry an inward code
   (see councils.py's own module docstring on the same fact), so this only
   ever fires when a full postcode is available from elsewhere (e.g. a
   confidently geo-matched EPC/UPRN record's own real address).

2. ``search_epc_by_street`` - the fallback for everything else: a street
   name plus a town/locality. ``guess_town_from_address`` derives the town
   from a nearby real EPC address string (any record sharing this
   listing's postcode-outward area, regardless of street) when one is
   available - never from the listing's own text, which is exactly what a
   NO_EPC flag having fired means is untrustworthy/absent here.

Both return every row on the single results page verified this session
(up to 107 for a real, fairly long street - no pagination encountered).
Parsing is a plain regex over the (small, stable, GOV.UK Design System)
results table rather than a new HTML-parsing dependency - see _ROW_RE.
"""

from __future__ import annotations

import datetime as dt
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

_SEARCH_BY_POSTCODE_URL = "https://find-energy-certificate.service.gov.uk/find-a-certificate/search-by-postcode"
_SEARCH_BY_STREET_URL = (
    "https://find-energy-certificate.service.gov.uk/find-a-certificate/search-by-street-name-and-town"
)

# A real browser UA - verified this session that the service serves the
# same HTML regardless, but this keeps requests unremarkable rather than
# advertising a bare "Python-urllib" client string.
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/137.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html",
}

# One results-table row, real markup verified this session:
#   <tr class="govuk-table__row">
#     <th scope="row" class="govuk-table__header">
#       <a class="govuk-link" rel="nofollow" href="/energy-certificate/XXXX-...">
#         167, Prospect Road, Totley Rise, SHEFFIELD, S17 4HY
#       </a>
#     </th>
#     <td class="govuk-table__cell">D</td>
#     <td class="govuk-table__cell date">
#       <span>3 September 2019</span>
#       <br /><strong class="govuk-tag govuk-tag--red ...">Expired</strong>   (only when expired)
#     </td>
#   </tr>
_ROW_RE = re.compile(
    r'<tr class="govuk-table__row">\s*'
    r'<th[^>]*class="govuk-table__header">\s*'
    r'<a[^>]*href="(?P<href>/energy-certificate/[\w-]+)"[^>]*>\s*(?P<address>.*?)\s*</a>\s*'
    r'</th>\s*'
    r'<td class="govuk-table__cell">(?P<rating>[A-G])</td>\s*'
    r'<td class="govuk-table__cell date">(?P<date_cell>.*?)</td>\s*'
    r'</tr>',
    re.DOTALL,
)
_DATE_RE = re.compile(r"<span>\s*(.*?)\s*</span>", re.DOTALL)
_EXPIRED_MARKER = "govuk-tag--red"


@dataclass(slots=True)
class LiveEpcResult:
    """One row from a live find-energy-certificate.service.gov.uk search."""

    certificate_url: str
    address_raw: str
    rating: str
    valid_until: dt.date | None
    expired: bool


def _parse_date(raw: str) -> dt.date | None:
    try:
        return dt.datetime.strptime(raw.strip(), "%d %B %Y").date()
    except ValueError:
        return None


def parse_epc_search_html(html: str) -> list[LiveEpcResult]:
    """Real field names/markup verified this session - see _ROW_RE. A "No
    results for ..." page (also verified this session) simply has no
    matching rows, so this naturally returns [] for it without a separate
    branch."""
    out: list[LiveEpcResult] = []
    for m in _ROW_RE.finditer(html):
        date_cell = m.group("date_cell")
        date_match = _DATE_RE.search(date_cell)
        out.append(
            LiveEpcResult(
                certificate_url="https://find-energy-certificate.service.gov.uk" + m.group("href"),
                address_raw=" ".join(m.group("address").split()),
                rating=m.group("rating"),
                valid_until=_parse_date(date_match.group(1)) if date_match else None,
                expired=_EXPIRED_MARKER in date_cell,
            )
        )
    return out


def search_epc_by_postcode(postcode: str) -> list[LiveEpcResult]:
    """Real network I/O - see module docstring's robots.txt note. Never
    called from a test (invariant 7). Raises for anything other than a
    normal 200/400 (a malformed-postcode 400 is treated as "no results",
    the same as a genuinely empty search, rather than an error - callers
    only ever pass an already-parsed CanonAddress.postcode, but a postcode
    that parses locally can still be one the live service doesn't
    recognise as a real, currently-allocated one)."""
    url = f"{_SEARCH_BY_POSTCODE_URL}?{urllib.parse.urlencode({'postcode': postcode})}"
    req = urllib.request.Request(url, headers=_HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            html = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        if exc.code == 400:
            return []
        raise
    return parse_epc_search_html(html)


def search_epc_by_street(street_name: str, town: str) -> list[LiveEpcResult]:
    """Real network I/O - see module docstring's robots.txt note. Never
    called from a test (invariant 7)."""
    params = {"street_name": street_name, "town": town}
    url = f"{_SEARCH_BY_STREET_URL}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=15) as resp:
        html = resp.read().decode("utf-8", errors="replace")
    return parse_epc_search_html(html)


# A UK postcode (with or without the space) or a bare outward code alone -
# either shape can turn up as a trailing comma-segment in a real EPC address
# string, and neither is a town name.
_POSTCODE_LIKE_RE = re.compile(r"^[A-Z]{1,2}\d[A-Z0-9]?\s*(\d[A-Z]{2})?$")


def match_live_epc(address, results: list[LiveEpcResult], *, min_posterior: float = 0.5) -> LiveEpcResult | None:
    """The single best-matching live search result for ``address`` (a
    normalise.CanonAddress), or None if nothing clears ``min_posterior`` -
    reuses epc.build_epc_index/best_match (the same address-matching this
    codebase already applies to the bulk EPC cache) rather than a second
    matcher, by wrapping each LiveEpcResult in a throwaway EpcRecord keyed
    on its own certificate_url (unique, and never persisted as one - see
    store.upsert_live_epc_results for the real cache row shape)."""
    from .epc import best_match, build_epc_index
    from .normalise import normalise_address
    from .schema import EpcRecord

    if not results:
        return None
    by_url = {r.certificate_url: r for r in results}
    records = [
        EpcRecord(lmk_key=r.certificate_url, address=normalise_address(r.address_raw), current_band=r.rating)
        for r in results
    ]
    index, by_key = build_epc_index(records)
    matched = best_match(index, by_key, address, min_posterior=min_posterior)
    return by_url[matched.lmk_key] if matched is not None else None


def guess_town_from_address(raw_address: str) -> str | None:
    """Best-effort town/locality guess from a comma-separated real address
    string (typically another EPC record's own ``address.raw`` sharing this
    listing's postcode-outward area - see module docstring), for search_
    epc_by_street's ``town`` parameter, which wants a locality name, not a
    full address. Real EPC address strings verified this session put the
    town in the LAST comma segment that isn't itself postcode-shaped
    (".., Totley Rise, SHEFFIELD, S17 4HY" -> "SHEFFIELD"; a string with no
    postcode embedded falls back to its last segment). None for a string
    with no usable segment (e.g. empty, or postcode-only)."""
    segments = [s.strip() for s in raw_address.split(",") if s.strip()]
    for segment in reversed(segments):
        if _POSTCODE_LIKE_RE.match(segment.upper()):
            continue
        return segment
    return None
