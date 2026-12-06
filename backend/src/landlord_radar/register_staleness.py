"""How likely a licence missing from our register copy is still missing when the advert was seen.

A register copy says which homes held a licence on the day it was exported. An advert
seen later may be a home licensed since: councils grant licences continuously. So "not
in the register" ages, and how fast depends on the council. Fitted per council from its
own register (scripts/fit_register_staleness.py -> data/register_staleness_fit.json):

  * effective date. A copy is often behind its stated date: the council's export lags
    its own issuing. Where the monthly count of licences issued collapses in the final
    months before the copy (against the council's own typical month), the copy is taken
    to reflect the last month that still reached EFFECTIVE_SHARE of a typical month.
  * grant hazard h, per month: licences issued per month over the year before the
    effective date, divided by the council's estimated licensable-but-unlicensed stock
    (its licence count x pi / (1 - pi), pi the national unlicensed share). Renewals that
    get a new issue date are counted as grants too, which makes h larger and so favours
    the landlord. Councils whose registers give no issue dates take the median h.

Then for a home not found in the copy and an advert first seen at t:

    P(still unlicensed at t | unlicensed at the effective date) = exp(-h * months)

with months from the effective date to t (zero if the advert was seen first). Checked
against the one council with two copies of its register (Sheffield, 3 Sept and 2 Nov
2026): homes newly licensed between the copies, per month, against h x stock.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

from .constants import NATIONAL_UNLICENSED_SHARE

FIT_PATH = Path(__file__).resolve().parents[2] / "data" / "register_staleness_fit.json"
EFFECTIVE_SHARE = 0.3  # a month issuing less than this share of a typical month is "not yet exported"
DEFAULT_HAZARD = 0.03  # per month, if nothing is fitted (about the median of the fitted councils)
DAYS_PER_MONTH = 30.44


def _month_index(d: dt.date) -> int:
    return d.year * 12 + d.month - 1


def fit_council(issued: list[dt.date], snapshot: dt.date, n_licences: int,
                unlicensed_share: float = NATIONAL_UNLICENSED_SHARE) -> dict[str, Any] | None:
    """Effective date and monthly grant hazard from one council's issue dates (HMO
    licences only). None when too few issue dates to say."""
    ds = [d for d in issued if d is not None and d <= snapshot]
    if len(ds) < 30 or n_licences <= 0:
        return None
    snap_m = _month_index(snapshot)
    counts: dict[int, int] = {}
    for d in ds:
        counts[_month_index(d)] = counts.get(_month_index(d), 0) + 1
    # A typical month: the median over months 7-36 before the copy (past any export lag).
    window = sorted(counts.get(snap_m - k, 0) for k in range(7, 37))
    typical = window[len(window) // 2]
    if typical <= 0:
        return None
    # Effective month: walk back from the copy's month to the first month that issued at
    # least EFFECTIVE_SHARE of a typical month (the snapshot month itself is partial).
    lag = 0
    for k in range(0, 25):
        if counts.get(snap_m - k, 0) >= EFFECTIVE_SHARE * typical:
            lag = k
            break
    else:
        lag = 24
    eff_m = snap_m - lag
    effective = dt.date(eff_m // 12, eff_m % 12 + 1, 1) + dt.timedelta(days=27) if lag else snapshot
    effective = min(effective, snapshot)
    grants = sum(counts.get(eff_m - k, 0) for k in range(0, 12)) / 12.0
    stock = n_licences * unlicensed_share / (1.0 - unlicensed_share)
    hazard = grants / stock if stock > 0 else None
    return {"effective_date": effective.isoformat(), "export_lag_months": lag, "typical_per_month": typical,
            "grants_per_month": round(grants, 2), "unlicensed_stock": round(stock, 1),
            "hazard_per_month": round(hazard, 5) if hazard is not None else None}


def load_fit(path: Path | None = None) -> dict[str, Any]:
    try:
        return json.loads((path or FIT_PATH).read_text())
    except (OSError, ValueError):
        return {}


def still_unlicensed(council: str | None, snapshot: dt.date | None, seen: dt.date | None,
                     fit: dict[str, Any] | None = None) -> tuple[float, float, dict[str, Any]]:
    """(P(still unlicensed when first seen), months since the copy's effective date, the
    council's fit used). 1.0 when the advert was seen before the copy's effective date or
    nothing is known about the dates."""
    fit = load_fit() if fit is None else fit
    councils = fit.get("councils") or {}
    c = councils.get(council or "") or {}
    h = c.get("hazard_per_month")
    if h is None:
        h = fit.get("median_hazard_per_month") or DEFAULT_HAZARD
    if seen is None or snapshot is None:
        return 1.0, 0.0, c
    eff = dt.date.fromisoformat(c["effective_date"]) if c.get("effective_date") else snapshot
    eff = min(eff, snapshot)
    months = max(0.0, (seen - eff).days / DAYS_PER_MONTH)
    return round(math.exp(-float(h) * months), 4), round(months, 2), c
