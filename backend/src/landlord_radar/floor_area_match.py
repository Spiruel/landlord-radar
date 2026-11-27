"""Floor-area extraction and deterministic EPC floor-area cross-matching.

Parses internal floor areas from OpenRent descriptions (``m²``, ``sqm``,
``sq ft``, ``square metres``) to narrow candidate terraces on an EPC street list
and evaluate bedroom crowding against the mandatory 6.51 m² adult sleeping-room
standard (Licensing of HMOs (Mandatory Conditions) Regulations 2018).
"""

from __future__ import annotations

import math
import re
from typing import Any

_SQFT_TO_SQM = 0.09290304

_AREA_SQM_RE = re.compile(
    r"(?<!\d)(\d{2,4}(?:\.\d+)?)\s*(?:m2|m²|sq\.?\s*m(?:et(?:re|er)s?)?|square\s*met(?:re|er)s?)\b",
    re.IGNORECASE,
)
_AREA_SQFT_RE = re.compile(
    r"(?<!\d)(\d{3,5}(?:\.\d+)?)\s*(?:sq\.?\s*f(?:t|eet)|ft2|ft²|square\s*feet)\b",
    re.IGNORECASE,
)


def parse_advert_floor_area_sqm(text: str | None) -> float | None:
    """Extract a plausible dwelling floor area in m² from advert text, or ``None``."""
    if not text:
        return None
    s = str(text)
    m_sqm = _AREA_SQM_RE.search(s)
    if m_sqm:
        val = float(m_sqm.group(1))
        if 12.0 <= val <= 1500.0:
            return round(val, 1)
    m_sqft = _AREA_SQFT_RE.search(s)
    if m_sqft:
        val_sqm = float(m_sqft.group(1)) * _SQFT_TO_SQM
        if 12.0 <= val_sqm <= 1500.0:
            return round(val_sqm, 1)
    return None


def match_floor_area_to_epcs(
    advert_sqm: float | None,
    bedrooms: int | None,
    epc_candidates: list[dict[str, Any]],
    *,
    rel_tol: float = 0.08,
) -> dict[str, Any]:
    """Compare advert/EPC floor area against candidate EPC records and bedroom count."""
    if advert_sqm is not None and not math.isfinite(advert_sqm):
        advert_sqm = None
    valid_cands: list[tuple[float, dict[str, Any]]] = []
    for cand in epc_candidates:
        raw_tfa = cand.get("total_floor_area")
        try:
            tfa = float(raw_tfa) if raw_tfa is not None else None
        except (TypeError, ValueError):
            tfa = None
        # NaN/inf floor areas (missing EPC values) are not usable areas; drop them.
        if tfa is None or not math.isfinite(tfa) or tfa <= 0:
            continue
        if advert_sqm is not None and advert_sqm > 0:
            rel_err = abs(tfa - advert_sqm) / advert_sqm
            if rel_err <= rel_tol:
                valid_cands.append((rel_err, cand))
        else:
            valid_cands.append((0.0, cand))

    valid_cands.sort(key=lambda item: item[0])
    matched = [item[1] for item in valid_cands]

    matched_tfa: float | None = None
    if matched and matched[0].get("total_floor_area") is not None:
        matched_tfa = round(float(matched[0]["total_floor_area"]), 1)

    basis_sqm = advert_sqm if advert_sqm is not None else matched_tfa
    area_per_bed: float | None = None
    if basis_sqm is not None and bedrooms is not None and bedrooms > 0:
        area_per_bed = round(basis_sqm / float(bedrooms), 2)

    overcrowding_risk = "none"
    if area_per_bed is not None and bedrooms is not None and bedrooms >= 3:
        if area_per_bed < 6.51:
            overcrowding_risk = "statutory_below_6_51sqm"
        elif area_per_bed < 12.0:
            overcrowding_risk = "tight_subdivided_ratio"

    return {
        "advert_sqm": advert_sqm,
        "matched_epc_sqm": matched_tfa,
        "n_area_matches": len(matched) if advert_sqm is not None else 0,
        "matched_addresses": [
            str(m.get("address_raw") or m.get("epc_address") or "")
            for m in matched[:3]
            if (m.get("address_raw") or m.get("epc_address"))
        ],
        "matched_lmk_keys": [str(m["lmk_key"]) for m in matched[:3] if m.get("lmk_key")],
        "area_per_bedroom_sqm": area_per_bed,
        "overcrowding_risk": overcrowding_risk,
    }
