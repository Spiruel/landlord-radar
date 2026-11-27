"""Rigorous Bayesian probability calibration, survival freshness, and SV refutation fixes.

Provides deterministic, auditable calibration used both by live DuckDB exports
(`webapp.build_frontend_payload`) and standalone payload recalibration.
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

PRS_EXEMPTIONS_URL = "https://www.view-energy-efficiency-exemptions.service.gov.uk/"

# Statutory local housing authorities across England (296 lower-tier/unitary) and Wales (22 unitary).
ENGLAND_HOUSING_AUTHORITIES = 296
WALES_HOUSING_AUTHORITIES = 22
TOTAL_EW_HOUSING_AUTHORITIES = ENGLAND_HOUSING_AUTHORITIES + WALES_HOUSING_AUTHORITIES

_ANON_ADJECTIVES: tuple[str, ...] = (
    "Amber", "Azure", "Blue", "Bold", "Boreal", "Brazen", "Bright", "Brisk",
    "Bronze", "Calm", "Candid", "Clear", "Cobalt", "Copper", "Crisp", "Dawn",
    "Deep", "Dusk", "Fair", "Flint", "Frost", "Gale", "Golden", "Grand",
    "Green", "Iron", "Ivory", "Jade", "Mild", "Misty", "Mossy", "North",
    "Oaken", "Ochre", "Olive", "Opal", "Pale", "Plain", "Proud", "Quiet",
    "Red", "Royal", "Russet", "Sage", "Sandy", "Scarlet", "Shady", "Silken",
    "Silver", "Slate", "Soft", "Solar", "Sonic", "South", "Stark", "Stone",
    "Swift", "Tawny", "Teal", "Velvet", "Verdant", "Warm", "West", "Wild",
)

_ANON_NOUNS: tuple[str, ...] = (
    "Acorn", "Badger", "Barley", "Beacon", "Birch", "Bittern", "Blackbird", "Brook",
    "Bunting", "Cedar", "Chaffinch", "Clover", "Copse", "Cove", "Curlew", "Cygnet",
    "Dale", "Dell", "Dipper", "Downs", "Dunnock", "Egret", "Falcon", "Fallow",
    "Feather", "Fennel", "Field", "Finch", "Firth", "Gannet", "Glen", "Goldcrest",
    "Gorse", "Granite", "Harbour", "Harrier", "Hawthorn", "Hazel", "Heath", "Heron",
    "Hollow", "Kestrel", "Kingfisher", "Lapwing", "Larch", "Lark", "Linnet", "Mallard",
    "Maple", "Marsh", "Meadow", "Merlin", "Moor", "Osprey", "Otter", "Owlet",
    "Pebble", "Plover", "Puffin", "Quartz", "Reed", "Robin", "Rowan", "Sedge",
    "Shingle", "Skylark", "Sorrel", "Sparrow", "Spruce", "Starling", "Swift", "Tern",
    "Thistle", "Thrush", "Timber", "Upland", "Valley", "Vole", "Wagtail", "Wren",
)

# Exponential hazard rate for council-register snapshot decay (per day).
# S(0)=1.00, S(30)=0.947, S(90)=0.850, S(180)=0.723; >180d hard-gated to 0.0.
FRESHNESS_LAMBDA_PER_DAY = 0.0018

RULE_CATALOG: dict[str, dict[str, str]] = {
    "no_licence_mandatory": {
        "category": "statutory",
        "family": "licence",
        "scope": "licence",
        "label": "Unlicensed Large HMO (5+ Sharers)",
        "statute": "Housing Act 2004, Part 2 s.72",
        "plain_desc": (
            "Shared homes for 5+ people from 2+ households require a Mandatory HMO Licence. "
            "No valid licence was found on the council register."
        ),
    },
    "no_licence_additional": {
        "category": "statutory",
        "family": "licence",
        "scope": "licence",
        "label": "Unlicensed HMO (3–4 Sharers)",
        "statute": "Housing Act 2004, Part 2 s.72",
        "plain_desc": (
            "This council operates an Additional Licensing scheme covering 3–4 person shared homes. "
            "No valid licence was found."
        ),
    },
    "no_licence_selective": {
        "category": "statutory",
        "family": "licence",
        "scope": "licence",
        "label": "Unlicensed Rental (Selective Zone)",
        "statute": "Housing Act 2004, Part 3 s.95",
        "plain_desc": (
            "This property lies in a Selective Licensing designation where private rentals require "
            "a council licence. No matching licence was found."
        ),
    },
    "mees_breach": {
        "category": "statutory",
        "family": "mees",
        "scope": "door",
        "label": "Cold Home (EPC Band F/G)",
        "statute": "Energy Efficiency (Private Rented Property) Regs 2015, reg.23",
        "plain_desc": (
            "Private rentals must reach at least EPC Band E unless a valid exemption is registered "
            "on the GOV.UK PRS Exemptions Register."
        ),
    },
    "discriminatory_terms": {
        "category": "statutory",
        "family": "equality",
        "scope": "advert",
        "label": "Blanket Benefit Ban ('No DSS')",
        "statute": "Equality Act 2010, s.19",
        "plain_desc": (
            "Advert text applies a blanket refusal to Housing Benefit or Universal Credit claimants, "
            "which courts have ruled unlawful indirect discrimination."
        ),
    },
    "lapsed_licence": {
        "category": "statutory",
        "family": "licence_condition",
        "scope": "door",
        "label": "Expired HMO Licence",
        "statute": "Housing Act 2004, Part 2 s.72",
        "plain_desc": (
            "The council register shows an expired HMO licence for this address without a recorded renewal."
        ),
    },
    "over_occupancy": {
        "category": "statutory",
        "family": "licence_condition",
        "scope": "door",
        "label": "Over Licensed Occupancy Cap",
        "statute": "Housing Act 2004, s.72(2)",
        "plain_desc": (
            "Advertised bedrooms/occupants exceed the permitted maximum recorded on the property's HMO licence."
        ),
    },
    "room_count_inflation": {
        "category": "indicative",
        "family": "indicative_room",
        "scope": "door",
        "label": "Bedrooms Exceed EPC / <6.51 m² Risk",
        "statute": "Licensing of HMOs (Mandatory Conditions) Regs 2018",
        "plain_desc": (
            "Advert lists more bedrooms than the official EPC records as habitable rooms, "
            "or floor area implies rooms below the 6.51 m² legal minimum."
        ),
    },
    "undersized_room_indicator": {
        "category": "indicative",
        "family": "indicative_room",
        "scope": "advert",
        "label": "Sub-Market Room Price (<6.51 m² Risk)",
        "statute": "Licensing of HMOs (Mandatory Conditions) Regs 2018",
        "plain_desc": (
            "Rent is below 55% of the local postcode room median, an empirical marker for a partitioned box room."
        ),
    },
    "shadow_hmo_indicator": {
        "category": "indicative",
        "family": "indicative_evasion",
        "scope": "advert",
        "label": "Shadow HMO Evasion Signature",
        "statute": "Housing Act 2004, Parts 2–3 (Evasion Risk)",
        "plain_desc": (
            "Multi-factor risk signal combining single-room price distortion, compressed floor area "
            "(<11 m²/bed), hidden exterior, and communal amenities."
        ),
    },
}

COUNCIL_REGISTER_URLS: dict[str, str] = {
    "Barking and Dagenham": "https://www.lbbd.gov.uk/housing/private-landlords-and-letting-agents/property-licensing-register",
    "Birmingham": "https://www.birmingham.gov.uk/info/20175/private_housing/1025/houses_in_multiple_occupation_hmos/3",
    "Bristol, City of": "https://www.bristol.gov.uk/residents/housing/private-tenants/check-if-a-property-has-a-licence",
    "Coventry": "https://www.coventry.gov.uk/housing-enforcement-1/hmo-public-register",
    "Enfield": "https://www.enfield.gov.uk/services/housing/property-licensing/public-registers",
    "Havering": "https://www.havering.gov.uk/info/20030/private_housing/460/property_licensing",
    "Lambeth": "https://www.lambeth.gov.uk/housing/private-housing/houses-multiple-occupation-hmo-register",
    "Leeds": "https://www.leeds.gov.uk/housing/information-for-landlords/hmo-licensing",
    "Liverpool": "https://www.liverpool.gov.uk/housing/landlord-licensing/check-if-a-property-is-licensed/",
    "Manchester": "https://www.manchester.gov.uk/info/200075/private_landlords/7467/houses_in_multiple_occupation_register",
    "Newcastle upon Tyne": "https://www.newcastle.gov.uk/services/housing/private-landlords-and-letting-agents/hmo-register",
    "Newham": "https://www.newham.gov.uk/housing-homes-homelessness/check-property-licence",
    "Nottingham": "https://www.nottinghamcity.gov.uk/information-for-residents/housing/private-sector-housing/property-licensing-public-register/",
    "Portsmouth": "https://www.portsmouth.gov.uk/services/housing/housing-advice-and-standards/hmo-licensing/",
    "Redbridge": "https://www.redbridge.gov.uk/housing/private-rented-housing/property-licensing-register/",
    "Salford": "https://www.salford.gov.uk/housing/information-for-landlords/check-if-a-property-is-licensed/",
    "Sandwell": "https://www.sandwell.gov.uk/housing/houses-multiple-occupation-hmos",
    "Sheffield": "https://www.sheffield.gov.uk/housing/hmo-licensing-register",
    "Southwark": "https://www.southwark.gov.uk/housing/private-sector-housing/property-licensing/property-licensing-register",
    "Stockport": "https://www.stockport.gov.uk/houses-in-multiple-occupation/hmo-public-register",
    "Tower Hamlets": "https://www.towerhamlets.gov.uk/lgnl/housing/private_housing/Landlord_licensing/Public_register_of_licensed_properties.aspx",
    "Waltham Forest": "https://www.walthamforest.gov.uk/housing/private-rented-sector-licensing/check-if-property-licensed",
    "Wandsworth": "https://www.wandsworth.gov.uk/housing/private-housing/property-licensing/",
    "Wirral": "https://www.wirral.gov.uk/housing/private-landlords/selective-licensing",
}

TIER_RANK: dict[str, int] = {
    "likely_illegal": 3,
    "high_priority": 2,
    "needs_review": 1,
    "downgraded": 0,
}

TIER_META: dict[str, dict[str, str]] = {
    "likely_illegal": {
        "label": "Likely Illegal",
        "detail": "Direct statutory breach on an active/verified register with ≥75% calibrated certainty",
    },
    "high_priority": {
        "label": "High Priority",
        "detail": "Strong statutory breach or corroborated multi-signal breach (≥50% statutory or ≥60% multi-signal)",
    },
    "needs_review": {
        "label": "Needs Verification",
        "detail": "Potential compliance issue requiring door-number or register verification",
    },
    "downgraded": {
        "label": "Downgraded / Cleared",
        "detail": "Refuted by Street View verification or council register missing/stale (>180 days)",
    },
}

_SWEEP_CHECKED_RE = re.compile(r"Checked all (\d+) building", re.IGNORECASE)
_SWEEP_COMPLIANT_RE = re.compile(r"(\d+) address\(es\) on this street satisfy", re.IGNORECASE)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def register_freshness_survival(
    council: str | None,
    snapshot_date: str | None,
    age_days: int | None,
) -> tuple[float, str]:
    """Exponential hazard survival S(dt) = exp(-lambda * dt) for register freshness.

    Enforces the hard 180-day statutory snapshot gate (CLAUDE.md invariant 5).
    """
    if not council or council == "Unresolved" or not snapshot_date or age_days is None:
        return 0.0, "missing"
    age = max(0, int(age_days))
    if age > 180:
        return 0.0, "stale"
    survival = round(math.exp(-FRESHNESS_LAMBDA_PER_DAY * age), 4)
    if age <= 30:
        return survival, "fresh"
    if age <= 90:
        return survival, "aging"
    return survival, "old"


def bayesian_street_identity_posterior(
    p0: float,
    n_checked: int,
    k_compliant: int,
    *,
    scope: str = "licence",
    is_provisional: bool = False,
) -> tuple[float, str]:
    """Update address-identity certainty using street-level building evidence.

    - N == 0: vacuous sweep gives zero information -> return (p0, "neutral").
    - K == 0, N >= 1: Beta-Binomial Laplace coverage smoothing N/(N+1).
      Non-provisional checks elevate to max(p0, coverage); provisional checks
      are not promoted to >= 0.92.
    - K >= 1, N >= 1: smooth Bayesian odds shrinkage O1 = O0 / (1 + k_eff).
    """
    p0_clamped = _clamp(float(p0), 0.02, 0.99)
    if n_checked <= 0:
        return round(p0_clamped, 4), "neutral"

    if k_compliant <= 0:
        if is_provisional:
            return round(_clamp(p0_clamped * 0.85, 0.02, 0.95), 4), "stronger_match"
        coverage = min(0.99, float(n_checked) / (float(n_checked) + 1.0))
        return round(max(p0_clamped, coverage), 4), "stronger_match"

    p_prior = _clamp(p0_clamped, 0.02, 0.98)
    odds_prior = p_prior / (1.0 - p_prior)
    if scope == "licence":
        k_eff = float(k_compliant)
    else:
        k_eff = float(k_compliant) / max(1.0, float(n_checked) / 5.0)
    odds_post = odds_prior / (1.0 + k_eff)
    p_post = odds_post / (1.0 + odds_post)
    return round(_clamp(p_post, 0.02, 0.98), 4), "weaker_match"


def resolve_council_register_url(council: str | None) -> str | None:
    """Return official council HMO/licensing register URL for a council label."""
    if not council or council == "Unresolved":
        return None
    if council in COUNCIL_REGISTER_URLS:
        return COUNCIL_REGISTER_URLS[council]
    for part in council.split(","):
        cleaned = part.strip()
        if cleaned in COUNCIL_REGISTER_URLS:
            return COUNCIL_REGISTER_URLS[cleaned]
    return None


def _extract_sweep_counts(prop: dict[str, Any]) -> tuple[int | None, int]:
    note = str(prop.get("street_alternative_note") or "")
    m_checked = _SWEEP_CHECKED_RE.search(note)
    m_comp = _SWEEP_COMPLIANT_RE.search(note)
    n_checked = int(m_checked.group(1)) if m_checked else None
    k_comp = int(m_comp.group(1)) if m_comp else 0
    return n_checked, k_comp


def _recover_flag_p_breach(
    kind: str,
    qualifier: str,
    raw_score: float,
    top_p_identity: float,
    top_p_breach: float,
    max_p_joint: float,
    evasion_score: int | None = None,
) -> float:
    """Recover conditional breach probability p_breach for one parsed reason."""
    if kind == "shadow_hmo_indicator":
        score_val = float(evasion_score or 0)
        if score_val >= 80:
            return 0.65
        if score_val >= 60:
            return 0.50
        return 0.38
    if kind == "discriminatory_terms":
        return round(_clamp(raw_score, 0.65, 0.85), 4)
    if kind == "undersized_room_indicator":
        return round(_clamp(raw_score, 0.25, 0.45), 4)
    if abs(raw_score - max_p_joint) <= 0.025 and top_p_breach > 0 and qualifier != "provisional":
        return round(_clamp(top_p_breach, 0.15, 0.92), 4)
    if qualifier == "provisional":
        est = raw_score / max(top_p_identity, 0.60)
        return round(_clamp(est, 0.18, 0.68), 4)
    est = raw_score / max(top_p_identity, 0.35)
    return round(_clamp(est, 0.15, 0.92), 4)


def recalibrate_property(prop: dict[str, Any], audit_date: str) -> dict[str, Any]:
    """Recalibrate probabilities, SV refutations, and tier for one property record."""
    p = copy.deepcopy(prop)
    sv = p.get("sv_verification") or {}
    sv_status = sv.get("status")
    street_alt = p.get("street_alternative_status") or "neutral"
    top_p_id = float(p.get("top_p_identity") or 0.0)
    top_p_br = float(p.get("top_p_breach") or 0.0)
    max_p_joint = float(p.get("max_p_joint") or 0.0)
    has_blind_spot = bool(p.get("has_closer_non_epc_uprn"))
    council = p.get("council") or "Unresolved"
    evasion_score = p.get("evasion_score")

    n_checked, k_comp = _extract_sweep_counts(p)
    # Fix vacuous 0-building street-wide confirmation from legacy payloads
    if street_alt == "stronger_match" and n_checked == 0:
        street_alt = "neutral"
        p["street_alternative_status"] = "neutral"
        p["street_alternative_label"] = "No Street Buildings Indexed"

    freshness_factor, register_status = register_freshness_survival(
        council,
        p.get("register_snapshot_date"),
        p.get("register_age_days"),
    )

    best_by_kind: dict[str, dict[str, Any]] = {}
    for entry in p.get("reasons_parsed") or []:
        kind = entry.get("kind")
        if not kind:
            continue
        prev = best_by_kind.get(kind)
        if prev is None or float(entry.get("score") or 0.0) > float(prev.get("score") or 0.0):
            best_by_kind[kind] = entry

    for kind in p.get("flag_kinds") or []:
        if kind not in best_by_kind:
            best_by_kind[kind] = {"kind": kind, "qualifier": "", "score": max_p_joint}

    active_flags: list[dict[str, Any]] = []
    invalidated_flags: list[dict[str, Any]] = list(p.get("refuted_flags") or [])
    sv_refuted_any = False

    for kind, entry in best_by_kind.items():
        meta = RULE_CATALOG.get(
            kind,
            {
                "category": "indicative",
                "family": "other",
                "scope": "door",
                "label": kind,
                "statute": "Housing Act 2004",
                "plain_desc": "",
            },
        )
        scope = meta["scope"]
        category = meta["category"]
        family = meta["family"]
        qualifier = entry.get("qualifier") or ""
        raw_score = float(entry.get("score") or 0.0)
        is_prov_flag = "provisional" in qualifier.lower()

        p_breach = _recover_flag_p_breach(
            kind, qualifier, raw_score, top_p_id, top_p_br, max_p_joint, evasion_score
        )

        refuted_reason: str | None = None
        paused_reason: str | None = None
        flag_freshness = 1.0

        if scope == "advert":
            p_id_eff = 1.0
            if kind == "shadow_hmo_indicator" and sv_status == "refuted_wrong_uprn":
                p_breach = round(p_breach * 0.72, 4)
        elif scope == "licence":
            flag_freshness = freshness_factor
            solid_sweep = (
                street_alt == "stronger_match"
                and not is_prov_flag
                and (n_checked is None or n_checked > 0)
            )
            if solid_sweep:
                if n_checked is not None and n_checked > 0:
                    p_id_eff, _ = bayesian_street_identity_posterior(
                        top_p_id, n_checked, 0, scope="licence", is_provisional=False
                    )
                else:
                    p_id_eff = max(top_p_id, 0.92)
            elif sv_status == "confirmed_match":
                p_id_eff = max(top_p_id, 0.95)
            elif sv_status == "refuted_wrong_uprn":
                sv_after = sv.get("p_identity_after")
                p_id_eff = float(sv_after) if sv_after is not None else 0.15
            elif street_alt == "weaker_match":
                eff_n = n_checked if (n_checked is not None and n_checked > 0) else 20
                eff_k = k_comp if k_comp > 0 else 1
                p_id_eff, _ = bayesian_street_identity_posterior(
                    top_p_id, eff_n, eff_k, scope="licence", is_provisional=is_prov_flag
                )
            else:
                p_id_eff = top_p_id

            if is_prov_flag and not solid_sweep:
                p_id_eff *= 0.85

            if register_status == "missing":
                paused_reason = "Paused: council unresolved or no HMO register snapshot indexed yet."
            elif register_status == "stale":
                paused_reason = (
                    f"Paused: {council} register snapshot is {p.get('register_age_days')} days old (>180-day limit)."
                )
        else:  # scope == "door"
            if sv_status == "refuted_wrong_uprn":
                p_id_eff = 0.05
                sv_refuted_any = True
                sv_addr = sv.get("sv_reverse_address") or "another building"
                refuted_reason = (
                    f"Refuted by Street View: camera ray/photo showed the matched EPC/UPRN ({sv_addr}) "
                    "belongs to a different door."
                )
            elif sv_status == "confirmed_match":
                p_id_eff = max(top_p_id, 0.95)
            else:
                p_id_eff = top_p_id
                if has_blind_spot:
                    p_id_eff *= 0.88
                if street_alt == "weaker_match":
                    eff_n = n_checked if (n_checked is not None and n_checked > 0) else 20
                    eff_k = k_comp if k_comp > 0 else 1
                    p_id_eff, _ = bayesian_street_identity_posterior(
                        p_id_eff, eff_n, eff_k, scope="door", is_provisional=is_prov_flag
                    )

        p_id_eff = round(_clamp(p_id_eff, 0.0, 1.0), 4)
        p_joint_cal = round(_clamp(p_id_eff * p_breach * flag_freshness, 0.0, 0.98), 4)

        item = {
            "kind": kind,
            "label": meta["label"],
            "category": category,
            "family": family,
            "scope": scope,
            "statute": meta["statute"],
            "qualifier": qualifier,
            "p_identity": p_id_eff,
            "p_breach": p_breach,
            "freshness_factor": round(flag_freshness, 4),
            "p_joint": p_joint_cal,
            "raw_score": round(raw_score, 4),
            "status": "paused" if paused_reason else "active",
            "refuted_reason": refuted_reason or paused_reason,
        }

        if refuted_reason and sv_status == "refuted_wrong_uprn":
            already_listed = any(rf.get("kind") == kind for rf in invalidated_flags)
            if not already_listed:
                invalidated_flags.append({
                    "kind": kind,
                    "title": f"{meta['label']} — Refuted by Street View",
                    "badge": "Refuted via Door Verification",
                    "reason": refuted_reason,
                    "p_joint_before": round(raw_score, 4),
                })
        else:
            active_flags.append(item)

    # Revert wrong door address whenever Street View refuted the matched UPRN
    # (unless an exact ray-confirmed EPC door explicitly refuted an imputed MEES flag).
    has_ray_epc_door = bool(p.get("is_mees_refuted") and int(p.get("epc_match_rank") or 0) >= 2 and p.get("epc_address"))
    if sv_status == "refuted_wrong_uprn" and not has_ray_epc_door:
        if p.get("determined_address") and p.get("determined_address") != p.get("address"):
            sv["rejected_epc_address"] = p.get("determined_address")
        p["determined_address"] = p.get("address")
        p["determined_postcode_type"] = "street_district"
        if p.get("postcode_outward"):
            p["determined_postcode"] = p.get("postcode_outward")
        if sv_refuted_any:
            p["sv_refutation_fixed"] = True

    active_flags.sort(key=lambda f: (-f["p_joint"], 0 if f["category"] == "statutory" else 1))

    # Grouped Noisy-OR across independent statutory legal families
    # (prevents overlapping mandatory + additional + selective schemes inflating certainty).
    statutory_by_family: dict[str, float] = {}
    for f in active_flags:
        if f["category"] == "statutory" and f["p_joint"] > 0:
            fam = f["family"]
            statutory_by_family[fam] = max(statutory_by_family.get(fam, 0.0), f["p_joint"])

    if statutory_by_family:
        survival_none = 1.0
        for p_fam in statutory_by_family.values():
            survival_none *= (1.0 - _clamp(p_fam, 0.0, 0.98))
        p_statutory = round(min(0.98, 1.0 - survival_none), 4)
    else:
        p_statutory = 0.0

    p_indicative = round(
        max((f["p_joint"] for f in active_flags if f["category"] == "indicative"), default=0.0),
        4,
    )
    p_calibrated = round(max(p_statutory, p_indicative), 4)

    non_paused_active = [f for f in active_flags if f["status"] == "active" and f["p_joint"] > 0]
    top_active = active_flags[0] if active_flags else None
    p_id_top_active = top_active["p_identity"] if top_active else 0.0
    p_br_top_active = top_active["p_breach"] if top_active else 0.0

    active_licence_strong = any(
        f["category"] == "statutory"
        and f["scope"] == "licence"
        and f["freshness_factor"] > 0.0
        and f["p_joint"] >= 0.75
        for f in active_flags
    )
    active_non_licence_statutory_strong = any(
        f["category"] == "statutory"
        and f["scope"] != "licence"
        and f["p_joint"] >= 0.75
        for f in active_flags
    )

    if (
        p_statutory >= 0.75
        and (active_licence_strong or active_non_licence_statutory_strong)
        and street_alt in ("stronger_match", "exempt_sv_confirmed")
    ):
        verdict_tier = "likely_illegal"
    elif (
        p_statutory >= 0.50
        or (p_indicative >= 0.60 and p_id_top_active >= 0.85 and len(non_paused_active) >= 2)
    ):
        verdict_tier = "high_priority"
    elif p_calibrated >= 0.20 and len(non_paused_active) >= 1:
        verdict_tier = "needs_review"
    else:
        verdict_tier = "downgraded"

    p["raw_max_p_joint"] = max_p_joint
    p["raw_severity"] = prop.get("severity")
    p["flag_kinds"] = [f["kind"] for f in active_flags]
    p["n_distinct_flag_kinds"] = len(active_flags)
    p["calibrated_flags"] = active_flags
    p["refuted_flags"] = invalidated_flags
    p["p_statutory"] = p_statutory
    p["p_indicative"] = p_indicative
    p["p_calibrated"] = p_calibrated
    p["max_p_joint"] = p_calibrated
    p["top_p_identity"] = round(p_id_top_active, 4)
    p["top_p_breach"] = round(p_br_top_active, 4)
    p["verdict_tier"] = verdict_tier
    p["verdict_label"] = TIER_META[verdict_tier]["label"]
    p["severity"] = "strong" if verdict_tier in ("likely_illegal", "high_priority") else "review"
    p["detected_at"] = audit_date
    p["freshness_factor"] = freshness_factor
    p["register_status"] = register_status
    p["council_register_url"] = resolve_council_register_url(council)
    p["prs_exemptions_url"] = PRS_EXEMPTIONS_URL
    if sv:
        p["sv_verification"] = sv

    return p


def recalibrate_payload(raw_data: dict[str, Any]) -> dict[str, Any]:
    """Recalibrate a complete Landlord Radar payload and recompute rollups."""
    data = copy.deepcopy(raw_data)
    audit_date = str(data.get("generated_at") or dt.date.today().isoformat())[:10]

    recalibrated_props = [recalibrate_property(p, audit_date) for p in data.get("properties") or []]
    recalibrated_props.sort(
        key=lambda x: (
            -TIER_RANK.get(x["verdict_tier"], 0),
            -x["p_statutory"],
            -x["p_calibrated"],
            -(x.get("bedrooms") or 0),
        )
    )
    data["properties"] = recalibrated_props

    for reg in data.get("registers") or []:
        reg["register_url"] = resolve_council_register_url(reg.get("council") or "")

    props_by_agent: dict[str, list[dict[str, Any]]] = {}
    for p in recalibrated_props:
        agent = p.get("agent_name")
        if agent and agent != "Unattributed Agent":
            props_by_agent.setdefault(agent, []).append(p)

    for landlord in data.get("landlords") or []:
        agent = landlord.get("agent_name")
        l_props = props_by_agent.get(agent, [])
        landlord["n_likely_illegal"] = sum(1 for x in l_props if x["verdict_tier"] == "likely_illegal")
        landlord["n_high_priority"] = sum(1 for x in l_props if x["verdict_tier"] == "high_priority")
        landlord["n_strong"] = landlord["n_likely_illegal"] + landlord["n_high_priority"]
        landlord["max_p_statutory"] = round(max((x["p_statutory"] for x in l_props), default=0.0), 4)
        landlord["max_p_joint"] = round(max((x["p_calibrated"] for x in l_props), default=0.0), 4)
        landlord["flag_kinds"] = sorted({k for x in l_props for k in x.get("flag_kinds") or []})

    data["landlords"] = sorted(
        data.get("landlords") or [],
        key=lambda l: (-l.get("n_likely_illegal", 0), -l.get("n_high_priority", 0), -l.get("n_properties", 0)),
    )

    tier_counts = Counter(p["verdict_tier"] for p in recalibrated_props)
    sv_statuses = Counter(
        (p.get("sv_verification") or {}).get("status")
        for p in recalibrated_props
        if p.get("sv_verification")
    )
    sv_ext_count = sum(
        1 for p in recalibrated_props
        if (p.get("sv_verification") or {}).get("has_exterior_photo")
    )

    bins = []
    for i in range(10):
        lo, hi = round(i / 10, 1), round((i + 1) / 10, 1)
        count = sum(
            1 for p in recalibrated_props
            if (lo <= p["p_calibrated"] < hi) or (i == 9 and p["p_calibrated"] == 1.0)
        )
        bins.append({"range": f"{int(lo * 100)}-{int(hi * 100)}%", "count": count})

    stats = data.setdefault("stats", {})
    stats["flagged_properties"] = len(recalibrated_props)
    stats["likely_illegal"] = tier_counts["likely_illegal"]
    stats["high_priority"] = tier_counts["high_priority"]
    stats["needs_review"] = tier_counts["needs_review"]
    stats["downgraded"] = tier_counts["downgraded"]
    stats["strong_breaches"] = tier_counts["likely_illegal"] + tier_counts["high_priority"]
    stats["multi_breach_properties"] = sum(1 for p in recalibrated_props if p["n_distinct_flag_kinds"] >= 2)
    stats["sv_verified_count"] = sv_ext_count
    stats["sv_stats"] = {
        "checked": sum(sv_statuses.values()),
        "exterior_compared": sv_ext_count,
        "confirmed_match": sv_statuses.get("confirmed_match", 0),
        "refuted_wrong_uprn": sv_statuses.get("refuted_wrong_uprn", 0),
        "ambiguous_terrace": sv_statuses.get("ambiguous_terrace", 0),
        "no_exterior_photo": sv_statuses.get("ray_confirmed_no_exterior_photo", 0),
    }
    stats["calibration_summary"] = {
        "audit_date": audit_date,
        "sv_refutations_fixed": sum(1 for p in recalibrated_props if p.get("sv_refutation_fixed")),
        "unresolved_council_count": sum(1 for p in recalibrated_props if p.get("council") == "Unresolved"),
        "stale_or_missing_register_count": sum(
            1 for p in recalibrated_props if p.get("register_status") in ("stale", "missing")
        ),
        "histogram": bins,
    }
    stats["tier_counts"] = {
        k: tier_counts.get(k, 0)
        for k in ("likely_illegal", "high_priority", "needs_review", "downgraded")
    }
    data["rule_catalog"] = RULE_CATALOG
    data["tier_meta"] = TIER_META

    return data


def anonymise_landlord_name(
    real_name: str | None,
    name_map: dict[str, str],
    used_aliases: set[str],
) -> str:
    """Deterministically map a landlord/agent string to a unique `<Adjective> <Noun>` label."""
    cleaned = str(real_name or "").strip()
    if not cleaned or cleaned == "Unattributed Agent":
        return "Unattributed Agent"
    norm = re.sub(r"\s+", " ", cleaned)
    if norm in name_map:
        return name_map[norm]

    digest = hashlib.sha256(norm.encode("utf-8")).digest()
    n_adj = len(_ANON_ADJECTIVES)
    n_noun = len(_ANON_NOUNS)
    total = n_adj * n_noun
    idx = int.from_bytes(digest[:4], "big") % total
    for offset in range(total):
        cand_idx = (idx + offset) % total
        alias = f"{_ANON_ADJECTIVES[cand_idx // n_noun]} {_ANON_NOUNS[cand_idx % n_noun]}"
        if alias not in used_aliases:
            used_aliases.add(alias)
            name_map[norm] = alias
            return alias
    raise RuntimeError("Exhausted landlord anonymisation alias space")


def _compute_authority_coverage(
    registers: list[dict[str, Any]],
    all_properties: list[dict[str, Any]],
    audit_date: str,
    total_ew_authorities: int = TOTAL_EW_HOUSING_AUTHORITIES,
) -> dict[str, Any]:
    """Summarise indexed HMO register freshness and coverage vs England & Wales authorities."""
    try:
        ref_day = dt.date.fromisoformat(audit_date[:10])
    except ValueError:
        ref_day = dt.date.today()

    indexed_names: set[str] = set()
    active_councils = 0
    stale_councils = 0
    total_licences = 0

    for reg in registers:
        c_name = str(reg.get("council") or "").strip()
        if not c_name:
            continue
        indexed_names.add(c_name)
        total_licences += int(reg.get("n_licences") or 0)
        snap = str(reg.get("snapshot_date") or "")[:10]
        try:
            age = max(0, (ref_day - dt.date.fromisoformat(snap)).days)
        except ValueError:
            age = 9999
        if age <= 180:
            active_councils += 1
        else:
            stale_councils += 1

    unindexed_in_audit: set[str] = set()
    for p in all_properties:
        raw_c = str(p.get("council") or "").strip()
        if not raw_c or raw_c == "Unresolved":
            continue
        safe_c = raw_c.replace(", City of", "\x00City of")
        for part in safe_c.split(","):
            part_c = part.replace("\x00City of", ", City of").strip()
            if part_c and part_c != "Unresolved" and part_c not in indexed_names:
                unindexed_in_audit.add(part_c)

    n_indexed = len(indexed_names)
    return {
        "indexed_councils": n_indexed,
        "active_councils": active_councils,
        "stale_councils": stale_councils,
        "total_licences_indexed": total_licences,
        "total_ew_authorities": total_ew_authorities,
        "england_housing_authorities": ENGLAND_HOUSING_AUTHORITIES,
        "wales_housing_authorities": WALES_HOUSING_AUTHORITIES,
        "coverage_pct": round((n_indexed / max(1, total_ew_authorities)) * 100.0, 1),
        "unindexed_councils_in_audit": sorted(unindexed_in_audit),
    }


def sanitise_public_payload(
    raw_data: dict[str, Any],
    *,
    keep_tiers: tuple[str, ...] = ("definitely_illegal", "likely_illegal", "high_priority"),
    total_ew_authorities: int = TOTAL_EW_HOUSING_AUTHORITIES,
) -> dict[str, Any]:
    """Produce a public frontend payload:
    1. Removes all FOI / WhatDoTheyKnow fields.
    2. Excludes refuted, downgraded/cleared, and low-confidence review items,
       keeping only high-confidence active flags (`likely_illegal`, `high_priority`,
       or `definitely_illegal`).
    3. Deterministically anonymises landlord/agent names to `<Adjective> <Noun>` labels.
    4. Adds England & Wales housing authority coverage stats.
    """
    data = copy.deepcopy(raw_data)
    data.pop("foi_requests", None)

    audit_date = str(
        (data.get("stats") or {}).get("calibration_summary", {}).get("audit_date")
        or data.get("generated_at")
        or dt.date.today().isoformat()
    )[:10]

    all_props = data.get("properties") or []
    registers = data.get("registers") or []
    coverage = _compute_authority_coverage(
        registers, all_props, audit_date, total_ew_authorities=total_ew_authorities
    )

    # Build consistent pseudonym table across every name seen in properties/landlords/clusters.
    name_map: dict[str, str] = {}
    used_aliases: set[str] = set()
    for p in all_props:
        anonymise_landlord_name(p.get("agent_name"), name_map, used_aliases)
    for l in data.get("landlords") or []:
        anonymise_landlord_name(l.get("agent_name"), name_map, used_aliases)
    for c in data.get("clusters") or []:
        anonymise_landlord_name(c.get("canonical_name"), name_map, used_aliases)
        for member in str(c.get("member_names") or "").split(","):
            if member.strip():
                anonymise_landlord_name(member.strip(), name_map, used_aliases)

    # Longest names first so substring scrubbing handles full names before shorter fragments.
    scrub_names = sorted((n for n in name_map if len(n) >= 4), key=len, reverse=True)

    def _scrub_text(text: str) -> str:
        out = text
        for real in scrub_names:
            if real in out:
                out = out.replace(real, name_map[real])
        return out

    kept_props: list[dict[str, Any]] = []
    for p in all_props:
        active_flags = p.get("calibrated_flags") or []
        sv = p.get("sv_verification") or {}
        if not active_flags:
            continue
        if sv.get("status") == "refuted_wrong_uprn" and float(p.get("p_statutory") or 0.0) < 0.50:
            continue
        if p.get("verdict_tier") not in keep_tiers:
            continue

        p.pop("refuted_flags", None)
        if p.get("sv_refutation_fixed"):
            sv.pop("rejected_epc_address", None)
            p["epc_address"] = None
            p["epc_postcode"] = None
            p["epc_lmk_key"] = None
            p["epc_url"] = p.get("epc_search_url") or "https://www.gov.uk/find-energy-certificate"

        p["agent_name"] = anonymise_landlord_name(p.get("agent_name"), name_map, used_aliases)
        if p.get("evidence"):
            p["evidence"] = [_scrub_text(str(item)) for item in p["evidence"]]
        kept_props.append(p)

    # Rebuild landlords cleanly from kept high-confidence properties only.
    props_by_alias: dict[str, list[dict[str, Any]]] = {}
    for p in kept_props:
        alias = p.get("agent_name")
        if alias and alias != "Unattributed Agent":
            props_by_alias.setdefault(alias, []).append(p)

    rebuilt_landlords: list[dict[str, Any]] = []
    for alias, l_props in props_by_alias.items():
        if len(l_props) < 2:
            continue
        rents = [float(x["rent_pcm"]) for x in l_props if x.get("rent_pcm")]
        beds = [int(x["bedrooms"]) for x in l_props if x.get("bedrooms")]
        councils = sorted({str(x.get("council")) for x in l_props if x.get("council") and x.get("council") != "Unresolved"})
        streets = {str(x.get("street_key") or x.get("address") or "") for x in l_props}
        lats = [float(x["lat"]) for x in l_props if x.get("lat") is not None]
        lngs = [float(x["lng"]) for x in l_props if x.get("lng") is not None]
        n_li = sum(1 for x in l_props if x.get("verdict_tier") == "likely_illegal")
        n_hp = sum(1 for x in l_props if x.get("verdict_tier") == "high_priority")
        avg_rent = round(sum(rents) / len(rents), 1) if rents else 0.0
        total_rent = round(sum(rents), 1)
        shadow_cnt = sum(1 for x in l_props if "shadow_hmo_indicator" in (x.get("flag_kinds") or []))
        room_cnt = sum(1 for x in l_props if "room_count_inflation" in (x.get("flag_kinds") or []))
        mees_cnt = sum(1 for x in l_props if "mees_breach" in (x.get("flag_kinds") or []))

        max_span_km = 0.0
        for i in range(len(lats)):
            for j in range(i + 1, len(lats)):
                dlat = math.radians(lats[j] - lats[i])
                dlng = math.radians(lngs[j] - lngs[i])
                a_h = (
                    math.sin(dlat / 2) ** 2
                    + math.cos(math.radians(lats[i])) * math.cos(math.radians(lats[j])) * math.sin(dlng / 2) ** 2
                )
                max_span_km = max(max_span_km, 6371.0 * 2 * math.asin(min(1.0, math.sqrt(a_h))))

        rebuilt_landlords.append({
            "agent_name": alias,
            "n_properties": len(l_props),
            "n_streets": len(streets),
            "n_likely_illegal": n_li,
            "n_high_priority": n_hp,
            "n_strong": n_li + n_hp,
            "councils": councils,
            "is_multi_council": len(councils) >= 2,
            "flag_kinds": sorted({k for x in l_props for k in (x.get("flag_kinds") or [])}),
            "max_p_statutory": round(max((float(x.get("p_statutory") or 0.0) for x in l_props), default=0.0), 4),
            "max_p_joint": round(max((float(x.get("p_calibrated") or 0.0) for x in l_props), default=0.0), 4),
            "centroid_lat": round(sum(lats) / len(lats), 6) if lats else None,
            "centroid_lng": round(sum(lngs) / len(lngs), 6) if lngs else None,
            "total_rent_pcm": total_rent,
            "avg_rent_pcm": avg_rent,
            "annual_rent_roll": round(total_rent * 12, 1),
            "max_span_km": round(max_span_km, 1),
            "avg_bedrooms": round(sum(beds) / len(beds), 1) if beds else None,
            "shadow_hmo_pct": round((shadow_cnt / len(l_props)) * 100, 1),
            "room_inflation_pct": round((room_cnt / len(l_props)) * 100, 1),
            "mees_breach_pct": round((mees_cnt / len(l_props)) * 100, 1),
            "listing_ids": [x["listing_id"] for x in l_props],
        })

    rebuilt_landlords.sort(
        key=lambda l: (-l["n_likely_illegal"], -l["n_high_priority"], -l["n_properties"])
    )

    kept_aliases = {p["agent_name"] for p in kept_props if p.get("agent_name") != "Unattributed Agent"}
    public_clusters: list[dict[str, Any]] = []
    for c in data.get("clusters") or []:
        canon_alias = anonymise_landlord_name(c.get("canonical_name"), name_map, used_aliases)
        members = [
            anonymise_landlord_name(m.strip(), name_map, used_aliases)
            for m in str(c.get("member_names") or "").split(",")
            if m.strip()
        ]
        if canon_alias not in kept_aliases and not any(m in kept_aliases for m in members):
            continue
        c["canonical_name"] = canon_alias
        c["member_names"] = ", ".join(dict.fromkeys(members))
        public_clusters.append(c)

    data["properties"] = kept_props
    data["landlords"] = rebuilt_landlords
    data["clusters"] = public_clusters

    tier_counts = Counter(p["verdict_tier"] for p in kept_props)
    stats = data.setdefault("stats", {})
    stats["flagged_properties"] = len(kept_props)
    stats["excluded_low_or_refuted"] = len(all_props) - len(kept_props)
    stats["likely_illegal"] = tier_counts.get("likely_illegal", 0)
    stats["high_priority"] = tier_counts.get("high_priority", 0)
    stats["needs_review"] = 0
    stats["downgraded"] = 0
    stats["strong_breaches"] = len(kept_props)
    stats["multi_breach_properties"] = sum(1 for p in kept_props if (p.get("n_distinct_flag_kinds") or 0) >= 2)
    stats["repeat_landlords"] = len(rebuilt_landlords)
    stats["tier_counts"] = {
        "likely_illegal": tier_counts.get("likely_illegal", 0),
        "high_priority": tier_counts.get("high_priority", 0),
    }
    stats["authority_coverage"] = coverage
    if isinstance(stats.get("landlord_benchmarks"), dict):
        stats["landlord_benchmarks"]["total_annual_rro"] = round(
            sum(l["annual_rent_roll"] for l in rebuilt_landlords), 1
        )
        stats["landlord_benchmarks"]["repeat_landlords"] = len(rebuilt_landlords)

    return data


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Raw input JSON path")
    parser.add_argument("--output", type=Path, required=True, help="Calibrated output JSON path")
    parser.add_argument(
        "--public-frontend",
        action="store_true",
        help="Apply public frontend sanitisation (anonymise landlords, drop FOI/refuted/downgraded items, add authority coverage)",
    )
    args = parser.parse_args()

    raw = json.loads(args.input.read_text(encoding="utf-8"))
    calibrated = recalibrate_payload(raw)
    if args.public_frontend:
        calibrated = sanitise_public_payload(calibrated)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(calibrated, separators=(",", ":")), encoding="utf-8")

    s = calibrated["stats"]
    print(f"Calibrated {s['flagged_properties']} properties -> {args.output}")
    print(f"Tiers: {s['tier_counts']}")
    if args.public_frontend:
        cov = s["authority_coverage"]
        print(f"Coverage: {cov['indexed_councils']}/{cov['total_ew_authorities']} ({cov['coverage_pct']}%) | Repeat landlords: {s['repeat_landlords']}")
    else:
        print(f"SV stats: {s['sv_stats']} | refutations fixed: {s['calibration_summary']['sv_refutations_fixed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
