"""Client and parser stub for PropertyData's national HMO register API.

This is acquisition code and is kept separate from parsing on purpose (see
CLAUDE.md invariant 7 and README's "Scraping" section): fetching hits the
network and needs an API key, parsing does not and can be unit tested with
synthetic inline fixtures.

This is a *licensed* data source, not scraping: ``/national-hmo-register``
is a documented, paid/metered PropertyData API endpoint
(https://propertydata.co.uk/api), requires an API key, and PropertyData's
own terms govern reuse - read those before relying on this for anything
beyond a spot-check. It complements, rather than replaces, the per-council
FOI registers already handled by :mod:`landlord_radar.ingest`: it can widen
geographic coverage beyond the councils you've made requests to, but it is
still register data. It says nothing about which properties are currently
advertised to let, which is the other half every discrepancy flag in
:mod:`landlord_radar.triage` needs and which this module does not provide.

STATUS: the fetch side is verified - the endpoint, its parameters, and its
error response shape were confirmed against the live API on 2026-09-07
(an unauthenticated call returns
``{"status": "error", "code": "X02", "message": "Missing input: key"}``).
The success response shape is NOT verified: PropertyData's public docs
describe the endpoint's purpose and parameters but do not publish field
names for a successful response, and no API key was available to check
one directly. ``_FIELD_CANDIDATES`` below is a best-effort guess based on
the shape of every other UK council HMO register this project has parsed.
Call :func:`fetch_national_hmo_register_raw`, save the raw JSON, and look
at it before trusting :func:`parse_national_hmo_register` on real data -
it raises :class:`PropertyDataSchemaError` naming the keys it actually saw
if none of its guesses match, specifically so that first real response can
be used to correct this table quickly rather than silently mis-parsing.
"""

from __future__ import annotations

import datetime as dt
import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .normalise import normalise_address
from .schema import Licence, SchemeType

API_BASE = "https://api.propertydata.co.uk/national-hmo-register"


class PropertyDataError(RuntimeError):
    """The API itself reported an error (bad key, bad postcode, etc.)."""


class PropertyDataSchemaError(RuntimeError):
    """A response record didn't match any guessed field name.

    Means the success schema differs from the guess in _FIELD_CANDIDATES -
    fix that table using the keys named in this error, not the parsing
    logic around it.
    """


def fetch_national_hmo_register_raw(
    *,
    api_key: str,
    postcode: str | None = None,
    location: str | None = None,
    w3w: str | None = None,
    results: int = 20,
    timeout: float = 15.0,
) -> dict:
    """Call PropertyData's national HMO register endpoint. Hits the network.

    Exactly one of ``postcode``, ``location`` (``"lat,lng"``) or ``w3w``
    must be given, matching the API's own requirement. ``results`` above 10
    consumes more than one API credit per PropertyData's pricing - check
    their docs before requesting large values in a loop.
    """
    location_params = {k: v for k, v in (("postcode", postcode), ("location", location), ("w3w", w3w)) if v}
    if len(location_params) != 1:
        raise ValueError("Exactly one of postcode, location, or w3w is required")

    params = {"key": api_key, "results": str(results), **location_params}
    url = f"{API_BASE}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))

    if raw.get("status") == "error":
        raise PropertyDataError(f"{raw.get('code', '?')}: {raw.get('message', 'unknown error')}")
    return raw


def save_raw_snapshot(raw: dict, out_dir: str | Path, *, label: str) -> Path:
    """Write a raw API response to the snapshot store, per README's
    acquisition/analysis split: parsing should read from this file, not
    re-fetch, so the corpus survives PropertyData changing or blocking."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"{label}_{stamp}.json"
    path.write_text(json.dumps(raw, indent=2))
    return path


# canonical Licence field -> candidate keys to look for in one raw record,
# in preference order. UNVERIFIED against a real payload - see module
# docstring. Extend/correct this once a real response is available.
_FIELD_CANDIDATES: dict[str, tuple[str, ...]] = {
    "address": ("address", "full_address", "property_address"),
    "postcode": ("postcode", "post_code"),
    "licence_id": ("licence_number", "licence_id", "licence_ref", "reference", "id"),
    "scheme": ("licence_type", "scheme", "type"),
    "max_persons": ("max_occupants", "max_persons", "maximum_occupants"),
    "max_households": ("max_households", "maximum_households"),
    "issued": ("start_date", "licence_start_date", "issued", "date_issued"),
    "expires": ("expiry_date", "licence_end_date", "expires", "end_date"),
    "licence_holder": ("licence_holder", "holder", "licence_holder_name"),
    "council": ("council", "local_authority", "authority"),
}

# Where the list of HMO records sits in the response envelope. UNVERIFIED -
# same caveat as above.
_RESULT_CONTAINER_CANDIDATES = ("hmos", "results", "data", "national_hmo_register")


def _first_present(record: dict, candidates: tuple[str, ...]) -> object | None:
    lowered = {str(k).lower(): v for k, v in record.items()}
    for key in candidates:
        if key in lowered:
            return lowered[key]
    return None


def _extract_records(raw: dict) -> list[dict]:
    for key in _RESULT_CONTAINER_CANDIDATES:
        if isinstance(raw.get(key), list):
            return raw[key]
    raise PropertyDataSchemaError(
        f"No result list found under any of {_RESULT_CONTAINER_CANDIDATES}. "
        f"Top-level keys in this response: {sorted(raw.keys())}. "
        "Update _RESULT_CONTAINER_CANDIDATES in propertydata.py to match."
    )


def _parse_date(value: object) -> dt.date | None:
    if not value:
        return None
    for fmt in ("%Y-%m-%d", "%d/%m/%Y"):
        try:
            return dt.datetime.strptime(str(value), fmt).date()
        except ValueError:
            continue
    return None


def _parse_int(value: object) -> int | None:
    try:
        return int(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def parse_national_hmo_register(
    raw: dict,
    *,
    snapshot_date: dt.date,
    default_council: str = "unknown (PropertyData)",
) -> list[Licence]:
    """Convert a raw national-hmo-register response into Licence records.

    ``snapshot_date`` should normally be the date this call was made:
    unlike the FOI registers in data/, this is a live per-query lookup, not
    a dated bulk export, so "when was this snapshot taken" is just "when
    was fetch_national_hmo_register_raw called" - see
    landlord_radar.linkage.absence_posterior for why that date matters.

    Raises PropertyDataSchemaError if a record doesn't contain a
    recognisable address field, since nothing downstream can use a licence
    record with no address - see the module docstring before trusting the
    other fields silently.
    """
    licences: list[Licence] = []
    for i, record in enumerate(_extract_records(raw)):
        raw_addr = _first_present(record, _FIELD_CANDIDATES["address"])
        if not raw_addr:
            raise PropertyDataSchemaError(
                f"Record {i} has no field matching {_FIELD_CANDIDATES['address']}. "
                f"Keys present: {sorted(record.keys())}. "
                "Update _FIELD_CANDIDATES['address'] in propertydata.py."
            )
        pc_hint = _first_present(record, _FIELD_CANDIDATES["postcode"])
        addr = normalise_address(str(raw_addr), postcode_hint=str(pc_hint) if pc_hint else None)

        council = _first_present(record, _FIELD_CANDIDATES["council"]) or default_council
        lid = _first_present(record, _FIELD_CANDIDATES["licence_id"])

        licences.append(
            Licence(
                licence_id=str(lid) if lid else f"propertydata-{i}",
                council=str(council),
                address=addr,
                # Left UNKNOWN rather than guessed from _FIELD_CANDIDATES["scheme"]
                # text: ingest.py's _parse_scheme only recognises the exact
                # words "mandatory"/"additional"/"selective"/"257", and this
                # module has no evidence yet of what PropertyData's licence_type
                # values actually look like.
                scheme=SchemeType.UNKNOWN,
                max_persons=_parse_int(_first_present(record, _FIELD_CANDIDATES["max_persons"])),
                max_households=_parse_int(_first_present(record, _FIELD_CANDIDATES["max_households"])),
                issued=_parse_date(_first_present(record, _FIELD_CANDIDATES["issued"])),
                expires=_parse_date(_first_present(record, _FIELD_CANDIDATES["expires"])),
                licence_holder=(
                    str(v) if (v := _first_present(record, _FIELD_CANDIDATES["licence_holder"])) else None
                ),
                source_row={},
            )
        )
    return licences


@dataclass(slots=True)
class PropertyDataLoad:
    licences: list[Licence]
    snapshot_date: dt.date
    n_records: int
