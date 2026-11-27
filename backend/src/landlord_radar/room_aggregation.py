"""Simultaneous room-advert aggregation across time-series scrapes.

Detects multiple separate "room in shared house" adverts posted by the same
landlord/operator at the same ~11 m coordinate cell within a rolling window.
Five simultaneous single-room adverts at one pin is an objective 5-occupant
mandatory HMO signature even when each individual listing states ``1 bedroom``.

Crucially excludes purpose-built student accommodation (PBSA) and registered
social landlords via ``text_rules.detect_hmo_statutory_exemption`` so exempt
Schedule 14 blocks are never misclassified as shadow HMOs.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from .openrent import extract_listing_id
from .text_rules import detect_hmo_statutory_exemption

_ROOM_HINT_RE = re.compile(
    r"\b(?:room\s+in\s+(?:a\s+)?shared|shared\s+house|shared\s+flat|double\s+room|single\s+room|en[\s-]?suite\s+room|studio\s+room|house\s+share)\b",
    re.IGNORECASE,
)


def _is_room_let(row: dict[str, Any]) -> bool:
    beds = row.get("bedrooms")
    try:
        b_val = float(beds) if beds is not None and not pd.isna(beds) else None
    except (TypeError, ValueError):
        b_val = None
    if b_val is not None and b_val <= 1.0:
        return True
    ptype = str(row.get("property_type") or "")
    title = str(row.get("title") or row.get("address_raw") or "")
    return bool("room" in ptype.lower() or _ROOM_HINT_RE.search(title))


def aggregate_simultaneous_room_ads(
    df: pd.DataFrame,
    *,
    window_days: int = 45,
    grid_decimals: int = 4,
    min_rooms: int = 3,
) -> pd.DataFrame:
    """Group concurrent room-let listings by normalised operator and coordinate cell.

    Returns a DataFrame indexed identically to ``df`` (with a ``listing_id`` column)
    containing ``simultaneous_room_count``, ``simultaneous_cluster_ids``,
    ``simultaneous_window_days``, ``simultaneous_hmo_tier``, and
    ``simultaneous_exempt_code``.
    """
    records = df.to_dict("records")
    out_rows: list[dict[str, Any]] = []
    eligible_groups: dict[tuple[str, float, float], list[tuple[int, str, pd.Timestamp | None]]] = {}

    for idx, row in enumerate(records):
        lid = str(row.get("listing_id") or "")
        if not lid and row.get("url"):
            lid = extract_listing_id(str(row["url"])) or f"row-{idx}"
        agent_raw = str(row.get("landlord_name") or row.get("agent") or "").strip()
        agent_norm = re.sub(r"\s+", " ", agent_raw).lower()
        lat = row.get("lat")
        lng = row.get("lng")
        title = str(row.get("title") or row.get("address_raw") or "")
        desc = str(row.get("description") or "")
        feats = str(row.get("features") or "")

        ex_code, _ = detect_hmo_statutory_exemption(
            title=title, description=desc, features=feats, agent_name=agent_raw
        )

        out_rows.append(
            {
                "listing_id": lid,
                "simultaneous_room_count": 0,
                "simultaneous_cluster_ids": [],
                "simultaneous_window_days": 0,
                "simultaneous_hmo_tier": None,
                "simultaneous_exempt_code": ex_code,
            }
        )

        if ex_code == "pbsa_or_social_landlord":
            continue
        if not agent_norm or agent_norm == "unattributed agent":
            continue
        if lat is None or lng is None or pd.isna(lat) or pd.isna(lng):
            continue
        if not _is_room_let(row):
            continue

        raw_ts = row.get("last_seen") or row.get("seen")
        ts: pd.Timestamp | None = None
        if raw_ts is not None and not (isinstance(raw_ts, float) and pd.isna(raw_ts)):
            try:
                ts = pd.Timestamp(raw_ts)
                if pd.isna(ts):
                    ts = None
            except Exception:
                ts = None

        cell = (agent_norm, round(float(lat), grid_decimals), round(float(lng), grid_decimals))
        eligible_groups.setdefault(cell, []).append((idx, lid, ts))

    for _cell, members in eligible_groups.items():
        dated = [(idx, lid, ts) for idx, lid, ts in members if ts is not None]
        if dated:
            max_ts = max(ts for _, _, ts in dated)
            cutoff = max_ts - pd.Timedelta(days=window_days)
            active = [(idx, lid, ts) for idx, lid, ts in members if ts is None or ts >= cutoff]
            active_dates = [ts for _, _, ts in active if ts is not None]
            span_days = int(max(0, (max(active_dates) - min(active_dates)).days)) if len(active_dates) >= 2 else 0
        else:
            active = members
            span_days = 0

        # Deduplicate distinct listing IDs at this operator+building cell.
        unique_lids = list(dict.fromkeys(lid for _, lid, _ in active))
        n_rooms = len(unique_lids)
        if n_rooms < min_rooms:
            continue
        tier = "mandatory_5plus" if n_rooms >= 5 else "additional_3_4"
        for idx, _lid, _ts in active:
            out_rows[idx]["simultaneous_room_count"] = n_rooms
            out_rows[idx]["simultaneous_cluster_ids"] = unique_lids
            out_rows[idx]["simultaneous_window_days"] = span_days
            out_rows[idx]["simultaneous_hmo_tier"] = tier

    return pd.DataFrame(out_rows, index=df.index)


def extract_simultaneous_room_signals(
    df: pd.DataFrame,
    *,
    window_days: int = 45,
    grid_decimals: int = 4,
    min_rooms: int = 3,
) -> dict[str, dict[str, Any]]:
    """Convenience mapping of ``listing_id -> simultaneous room cluster summary``."""
    agg = aggregate_simultaneous_room_ads(
        df, window_days=window_days, grid_decimals=grid_decimals, min_rooms=min_rooms
    )
    out: dict[str, dict[str, Any]] = {}
    for row in agg.to_dict("records"):
        if int(row.get("simultaneous_room_count") or 0) >= min_rooms:
            out[str(row["listing_id"])] = {
                "simultaneous_room_count": int(row["simultaneous_room_count"]),
                "simultaneous_cluster_ids": list(row["simultaneous_cluster_ids"]),
                "simultaneous_window_days": int(row["simultaneous_window_days"]),
                "simultaneous_hmo_tier": row["simultaneous_hmo_tier"],
            }
    return out
