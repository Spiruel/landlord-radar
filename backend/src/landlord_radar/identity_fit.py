"""How often the house a finding names is the right one, measured, not assumed.

Every route to p_identity (the street sweep, an EPC record, a Street View match) is
capped here at the lower end of the 95% interval of how often that kind of finding
turned out to be about the right house when we could check:

- "licence": a "no licence" finding is about a street, and it is right when the house
  Street View lands on is not on the register (audits.identity_label);
- "house": a finding read off one home's records (an EPC room count or energy band) is
  right when that home is the advert's, checked against adverts whose house is known
  (data/vision_calibration/real_advert_labels.jsonl);
- "confirmed": a home Street View or a door number confirmed, checked the same way.

The lower end of the interval is used, so thin evidence gives a low cap: the landlord
gets the benefit of the doubt until the data says otherwise. Refit with
scripts/fit_identity.py (update_site.sh runs it).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

FIT_PATH = Path(__file__).resolve().parents[2] / "data" / "identity_fit.json"

# Only when no fit file exists (a fresh checkout). The last fitted lower bounds.
FALLBACK = {"licence": 0.85, "house": 0.0, "confirmed": 0.0}


@lru_cache(maxsize=1)
def load_fit(path: Path | None = None) -> dict[str, Any]:
    p = path or FIT_PATH
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def lower_bound(kind: str) -> float:
    """The fitted lower 95% bound for "licence", "house" or "confirmed"."""
    entry = (load_fit().get("routes") or {}).get(kind) or {}
    lo = entry.get("lo")
    return float(lo) if lo is not None else FALLBACK[kind]


def identity_cap(scope: str, *, confirmed: bool) -> float | None:
    """The most a finding of this scope can claim about which house it is. None for a
    finding about the advert's own words, whose identity is the advert itself."""
    if scope == "advert":
        return None
    if confirmed:
        return lower_bound("confirmed")
    return lower_bound("licence" if scope == "licence" else "house")


def identity_bounds(scope: str, *, confirmed: bool = False) -> tuple[float, float] | None:
    """95% Wilson (lo, hi) bounds for this finding's identity route, if measured."""
    if scope == "advert":
        return None
    kind = "confirmed" if confirmed else ("licence" if scope == "licence" else "house")
    entry = (load_fit().get("routes") or {}).get(kind) or {}
    if not entry.get("n") or entry.get("hi") is None or entry.get("lo") is None:
        return None
    return float(entry["lo"]), float(entry["hi"])


def p_street_known() -> float:
    """How sure a street-only advert can be before the street's homes are weighed: the
    measured licence-finding rate, not a hand-set value."""
    return lower_bound("licence")
