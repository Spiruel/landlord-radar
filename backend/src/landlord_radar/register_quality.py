"""How complete, and how current, is our copy of each council's licence register?

A "no licence on this street" finding is only as good as the register behind it, so each
register gets two measured completeness figures, and the lower one is used (the doubt
goes to the landlord):

* Official. Mandatory HMO licences in our copy divided by the number the council itself
  reports having issued (MHCLG Local Authority Housing Statistics 2024-25, section F,
  f10a, at 31 March 2025; data/lahs/). Capped at 1: councils keep issuing after March.
* Issue dates. Councils issue licences continuously and a licence lasts up to five
  years, so a complete copy shows issues in every month of the five years before it was
  taken. Missing months, and a fall-off before the snapshot (a file downloaded today
  that stops in August), are counted at the council's normal monthly rate:

      completeness = held / (held + missing recent months + missing empty months)

  over the 59 months before the snapshot month.

The register's real "as of" date (currency_date) is the end of the latest month in which
the council issued at least half its normal monthly number: a file can be freshly
downloaded yet months out of date, and the freshness rule uses this date, not the
download date.
"""

from __future__ import annotations

import datetime as dt
import functools
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

LAHS_FILE = Path(__file__).resolve().parents[2] / "data" / "lahs" / "Local_Authority_Housing_Statistics_2024_25.xlsx"
WALES_HMOS_FILE = Path(__file__).resolve().parents[2] / "data" / "lahs" / "wales_hmos_2024_25.json"
WINDOW_MONTHS = 59
CURRENT_SHARE = 0.5   # a month counts as "normal" at half the council's median monthly issues
EFFECTIVE_SHARE = 0.3
MIN_MEDIAN_FOR_HOLES = 3  # small councils legitimately issue nothing in some months


def _key(name: str) -> str:
    n = name.lower().replace("&", "and")
    n = re.sub(r"\b(city of|london borough of|royal borough of|council|the)\b", " ", n)
    return re.sub(r"[^a-z]", "", n)


def load_lahs(path: Path = LAHS_FILE) -> dict[str, dict[str, Any]]:
    """{normalised council name: {"name", "licensed", "estimated_licensable", "estimated_hmos"}} from section F."""
    if not path.exists():
        return {}
    import openpyxl

    ws = openpyxl.load_workbook(path, read_only=True)["F"]
    rows = list(ws.iter_rows(values_only=True))
    header = next(i for i, r in enumerate(rows) if r and "f10a" in [str(c) for c in r])
    cols = [str(c) for c in rows[header]]
    i_name, i_lic, i_est = cols.index("Local Authority"), cols.index("f10a"), cols.index("f9a")
    i_hmos = cols.index("f8a") if "f8a" in cols else None
    i_code = cols.index("Area code") if "Area code" in cols else None

    def num(v):
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return None

    out = {}
    for r in rows[header + 1:]:
        if not r or not r[i_name]:
            continue
        if i_code is not None:
            code = str(r[i_code] or "").strip()
            if not code.startswith(("E06", "E07", "E08", "E09")):
                continue
        out[_key(str(r[i_name]))] = {
            "name": str(r[i_name]),
            "licensed": num(r[i_lic]),
            "estimated_licensable": num(r[i_est]),
            "estimated_hmos": num(r[i_hmos]) if i_hmos is not None else None,
        }
    return out


@functools.lru_cache(maxsize=4)
def load_expected_hmos(lahs_path: Path = LAHS_FILE, wales_path: Path = WALES_HMOS_FILE) -> dict[str, Any]:
    """Expected total HMO counts across England (LAHS f8a) and Wales (StatsWales) housing authorities."""
    by_council: dict[str, dict[str, Any]] = {}
    england_total = 0
    for k, rec in load_lahs(lahs_path).items():
        est = rec.get("estimated_hmos")
        by_council[k] = {"name": rec["name"], "country": "England", "estimated_hmos": est}
        if isinstance(est, int):
            england_total += est

    wales_total = 0
    if wales_path.exists():
        wales_data = json.loads(wales_path.read_text(encoding="utf-8"))
        for name, raw_est in (wales_data.get("authorities") or {}).items():
            est = int(raw_est) if raw_est is not None else None
            by_council[_key(str(name))] = {"name": str(name), "country": "Wales", "estimated_hmos": est}
            if isinstance(est, int):
                wales_total += est

    return {
        "by_council": by_council,
        "england_total_hmos": england_total,
        "wales_total_hmos": wales_total,
        "total_ew_hmos": england_total + wales_total,
        "source": "MHCLG LAHS 2024-25 (England) & StatsWales 2024-25 (Wales)",
    }


def expected_hmos_for_council(council: str, expected_data: dict[str, Any] | None = None) -> int | None:
    """Return official expected HMO count for ``council``, or None if unavailable."""
    data = expected_data if expected_data is not None else load_expected_hmos()
    rec = (data.get("by_council") or {}).get(_key(council))
    return rec.get("estimated_hmos") if rec else None


def _months_back(end: dt.date, k: int) -> list[dt.date]:
    y, m, out = end.year, end.month, []
    for _ in range(k):
        m -= 1
        if m == 0:
            y, m = y - 1, 12
        out.append(dt.date(y, m, 1))
    return out


def date_quality(monthly: dict[dt.date, int], snapshot: dt.date) -> dict[str, Any] | None:
    """Completeness and currency from monthly issue counts (newest month first in the window)."""
    win = _months_back(dt.date(snapshot.year, snapshot.month, 1), WINDOW_MONTHS)
    counts = [monthly.get(m, 0) for m in win]
    if sum(counts) == 0:
        return None
    # Skip leading zero export-lag months when estimating normal issuance rate.
    first_nz = next((i for i, c in enumerate(counts) if c > 0), 0)
    med = statistics.median(counts[first_nz:first_nz + 30])
    if med <= 0:
        pos = [c for c in counts if c > 0]
        med = statistics.median(pos) if pos else 0
    if med <= 0:
        return None
    current_idx = next((i for i, c in enumerate(counts) if c >= CURRENT_SHARE * med), None)
    if current_idx is None:
        return None
    recent_missing = sum(max(0.0, med - c) for c in counts[:current_idx])
    holes = (sum(med for c in counts[current_idx + 1:] if c == 0) if med >= MIN_MEDIAN_FOR_HOLES else 0.0)
    held = sum(counts)
    # Spatial completeness up to the effective month (excluding post-effective lag months
    # already priced temporally by register_staleness.still_unlicensed).
    eff_idx = next((i for i, c in enumerate(counts) if c >= EFFECTIVE_SHARE * med), current_idx)
    held_eff = sum(counts[eff_idx:])
    holes_eff = (sum(med for c in counts[eff_idx + 1:] if c == 0) if med >= MIN_MEDIAN_FOR_HOLES else 0.0)
    spatial_comp = round(held_eff / (held_eff + holes_eff), 4) if (held_eff + holes_eff) > 0 else 1.0
    m = win[current_idx]
    nxt = dt.date(m.year + (m.month == 12), m.month % 12 + 1, 1)
    return {
        "median_per_month": med,
        "currency_date": (nxt - dt.timedelta(days=1)).isoformat(),
        "missing_recent": round(recent_missing),
        "missing_holes": round(holes),
        "empty_months": sum(1 for c in counts if c == 0),
        "completeness": round(held / (held + recent_missing + holes), 4),
        "spatial_completeness": spatial_comp,
    }


def register_quality(conn) -> dict[str, dict[str, Any]]:
    """Per council: official and issue-date completeness, the figure used, and currency."""
    lahs = load_lahs()
    snap = dict(conn.execute("SELECT council, max(snapshot_date) FROM licences GROUP BY 1").fetchall())
    monthly_hmo: dict[str, dict[dt.date, int]] = defaultdict(dict)
    monthly_all: dict[str, dict[dt.date, int]] = defaultdict(dict)
    for c, m, n, hmo in conn.execute("""
            SELECT council, CAST(date_trunc('month', issued) AS DATE), count(*),
                   (scheme IS NULL OR lower(scheme) IN ('mandatory', 'unknown'))
            FROM licences WHERE issued IS NOT NULL GROUP BY 1, 2, 4""").fetchall():
        monthly_all[c][m] = monthly_all[c].get(m, 0) + int(n)
        if hmo:
            monthly_hmo[c][m] = monthly_hmo[c].get(m, 0) + int(n)
    held_hmo = dict(conn.execute("""SELECT council, count(*) FROM licences
                                    WHERE scheme IS NULL OR lower(scheme) IN ('mandatory', 'unknown') GROUP BY 1""").fetchall())
    out = {}
    for council, s in snap.items():
        s = s.date() if hasattr(s, "date") else s
        official = None
        rec = lahs.get(_key(council))
        if rec and rec["licensed"]:
            official = round(min(1.0, held_hmo.get(council, 0) / rec["licensed"]), 4)
        d_hmo = date_quality(monthly_hmo.get(council, {}), s) if s else None
        d_all = date_quality(monthly_all.get(council, {}), s) if s else None
        # Use spatial_completeness (historical holes up to effective date) so trailing export lag
        # is priced once via register_staleness.still_unlicensed rather than double-counted.
        hmo_vals = [v for v in (official, d_hmo["spatial_completeness"] if d_hmo else None) if v is not None]
        out[council] = {
            "official": official,
            "official_licensed": rec["licensed"] if rec else None,
            "dates_hmo": d_hmo,
            "dates_all": d_all,
            "mandatory": min(hmo_vals) if hmo_vals else None,
            "other": d_all["spatial_completeness"] if d_all else None,
            "currency_date": (d_all or d_hmo or {}).get("currency_date"),
        }
    return out
