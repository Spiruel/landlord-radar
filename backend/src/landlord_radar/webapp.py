"""FastHTML map and network-graph web application for Landlord Radar.

Provides both:
1. A live FastHTML server (`create_app(store_path)`) with JSON/HTML routes, and
2. A static site exporter (`export_static_site(store_path, out_dir)`) that
   renders the FastHTML component tree with embedded JSON data so the entire
   interactive map (with shaded uncertainty halos and animated landlord arcs),
   in-browser force-directed graph cluster analyzer, rule-breach glossary, and
   splash screen modal run 100% interactively on GitHub Pages
   (`https://spiruel.github.io/landlord-radar/`).
"""

from __future__ import annotations

from collections import defaultdict
import datetime as dt
import json
import math
import re
import shutil
import statistics
import urllib.parse
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from .constants import DISTRICT_COUNCIL_MAJORITY, REGISTER_MAX_AGE_DAYS
from landlord_radar.address_checks import pin_agrees
from landlord_radar.sv_assets import (
    copy_published_assets,
    drop_unpublished_images,
    prune_unreferenced_assets,
    publish_evidence_assets,
)
from landlord_radar.view_set import door_licence_size, door_licence_status, refresh_candidate_licences, view_set

from fasthtml.common import (
    A,
    Aside,
    Body,
    Button,
    Details,
    Dialog,
    Div,
    FastHTML,
    H1,
    H2,
    H3,
    Head,
    Header,
    Html,
    Img,
    Input,
    Label,
    Link,
    Main,
    Meta,
    Nav,
    NotStr,
    Option,
    P,
    Script,
    Section,
    Select,
    Span,
    Style,
    Summary,
    Textarea,
    Title,
    to_xml,
)
from types import SimpleNamespace

from starlette.responses import JSONResponse

from .calibration import (
    EPC_TYPE_OF_PROPERTY_URL,
    bayesian_street_identity_posterior,
    build_epc_postcode_search_url,
    extract_full_postcode,
    recalibrate_payload,
    sanitise_public_payload,
)
from .normalise import normalise_address
from .advert_photos import load_hashes as load_photo_hashes
from .street_identity import (
    advert_text_hash,
    duplicate_homes,
    fitted_r, holder_matches_advertiser, licence_counts, street_alternatives, street_let_groups,
)
from .text_rules import detect_hmo_statutory_exemption
from .schema import Tenure
from .identity_fit import p_street_known
from .store import (
    connect,
    flagged_landlord_concentration,
    list_pipeline_runs,
    load_foi_requests,
    property_rollup,
)
from .triage import (
    StreetBuildingProfile,
    compute_shadow_hmo_evasion_score,
    licence_occupancy_test,
)


def _available_from_iso(c_info: dict[str, Any]) -> str | None:
    """The let's start date (openrent.available_from), anchored on the latest sighting."""
    from landlord_radar.openrent import available_from

    seen = c_info.get("advert_last_seen")
    if seen is None or not pd.notna(seen):
        return None
    d = available_from(str(c_info.get("description") or ""), pd.Timestamp(seen).date())
    return d.isoformat() if d else None


def _num(v: Any) -> float | None:
    """A float from a DataFrame cell, or None for missing values."""
    try:
        return None if v is None or pd.isna(v) else float(v)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Statutory & Methodological Glossary
# ---------------------------------------------------------------------------

GLOSSARY_ITEMS: list[dict[str, str]] = [
    {
        "key": "mees_breach",
        "label": "Cold Home (EPC Rated F or G)",
        "short_label": "EPC Rated F/G (Below Legal Minimum)",
        "badge_class": "tag-mees",
        "plain_summary": (
            "By law, rented homes in England and Wales must have an Energy Performance Certificate (EPC) "
            "rating of at least Band E. Homes rated F or G are legally too cold and expensive to heat to be "
            "let out, unless the landlord has registered a valid legal exemption on the national register."
        ),
        "tenant_guidance": (
            "Ask the landlord or agent for a copy of the current Energy Performance Certificate (must be given "
            "free of charge before moving in). If the rating is F or G and no exemption is registered, the local "
            "council's Trading Standards or Private Sector Housing team can require energy upgrades and issue fines. "
            "Anyone can search the official register for exemptions at: "
            "https://www.view-energy-efficiency-exemptions.service.gov.uk/"
        ),
        "statute": "Energy Efficiency (Private Rented Property) (England and Wales) Regulations 2015, reg 23",
        "summary": (
            "Domestic private rented properties in England and Wales must meet a minimum Energy Performance "
            "Certificate (EPC) rating of Band E before being let, unless a valid exemption is registered on the "
            "national PRS Exemptions Register (https://www.view-energy-efficiency-exemptions.service.gov.uk/)."
        ),
        "enforcement": (
            "Local authority civil financial penalties up to £5,000 per property under reg 40; confirmed via "
            "live cross-check against the GOV.UK PRS Exemptions Register."
        ),
    },
    {
        "key": "room_count_inflation",
        "label": "More Bedrooms Listed Than on Energy Certificate",
        "short_label": "Extra Bedrooms vs Official EPC",
        "badge_class": "tag-rooms",
        "plain_summary": (
            "The OpenRent advert lists significantly more bedrooms than the building's official Energy Performance "
            "Certificate records as habitable rooms (for example, 7 bedrooms advertised in a 3-room house), or the "
            "floor area per advertised bedroom is so small that some bedrooms are likely under the 6.51 m² minimum "
            "for an adult's sleeping room in a licensed HMO."
        ),
        "tenant_guidance": (
            "Check whether living rooms, kitchens, or loft spaces have been partitioned into small bedrooms without "
            "proper windows, fire doors, or heating. In a licensed HMO, a room under 6.51 m² can't be used as an adult's bedroom."
        ),
        "statute": "Housing Act 2004 ss.64–67 & Licensing of HMOs (Mandatory Conditions of Licences) (England) Regulations 2018",
        "summary": (
            "The OpenRent advert offers significantly more bedrooms than the property's EPC habitable room count "
            "(e.g. 7–10 advertised bedrooms in a 3-habitable-room dwelling), or the EPC floor area per advertised "
            "bedroom is small enough that some rooms are likely under the 6.51 m² minimum for one adult."
        ),
        "enforcement": (
            "A warning sign, not a measurement: it may point to rooms partitioned or reused as bedrooms. In a "
            "licensed HMO, letting a room below the minimum sizes breaches the licence conditions (Housing Act "
            "2004 s.72(3)); in an unlicensed one the offence to check is the missing licence."
        ),
    },
    {
        "key": "no_licence_mandatory",
        "label": "Unlicensed Large Shared House (5+ People)",
        "short_label": "No HMO Licence Found (5+ Sharers)",
        "badge_class": "tag-mandatory",
        "plain_summary": (
            "Any shared house or flat lived in by 5 or more people from 2 or more separate households who share "
            "a kitchen, bathroom, or toilet must have a Mandatory HMO Licence from the local council. No matching "
            "licence was found on the council's current public register."
        ),
        "tenant_guidance": (
            "If you live in an unlicensed HMO that legally requires a licence, you can apply to the First-tier "
            "Tribunal for a Rent Repayment Order to claim back up to 24 months' rent (Renters' Rights Act 2025)."
        ),
        "statute": "Housing Act 2004 Part 2, s.55(2)(a) & s.72(1); SI 2018/221",
        "summary": (
            "Any property occupied by 5 or more persons forming 2 or more separate households who share "
            "basic amenities (kitchen, bathroom, or WC) requires a Mandatory HMO Licence nationwide."
        ),
        "enforcement": (
            "Offence under s.72(1): unlimited fine or a council civil penalty of up to £40,000, and Rent "
            "Repayment Orders of up to 24 months' rent for tenants (Housing and Planning Act 2016 s.40, as "
            "amended by the Renters' Rights Act 2025). Paused automatically when a council's register copy is "
            "over 180 days old."
        ),
    },
    {
        "key": "no_licence_additional",
        "label": "Unlicensed Shared House (3–4 People)",
        "short_label": "No HMO Licence Found (3–4 Sharers)",
        "badge_class": "tag-additional",
        "plain_summary": (
            "Many councils require smaller shared houses (3 or 4 unrelated sharers) to hold an Additional HMO "
            "Licence to ensure fire safety and prevent overcrowding. This property is in an Additional Licensing "
            "council area, and no matching licence was found on the council register."
        ),
        "tenant_guidance": (
            "Ask the landlord to show the council HMO licence certificate (which must also be displayed in the "
            "common hallway). Unlicensed status carries the same Rent Repayment Order rights (up to 24 months' rent) "
            "as a larger shared house."
        ),
        "statute": "Housing Act 2004 Part 2, s.56 & s.72(1)",
        "summary": (
            "Local authorities may designate wards or the entire borough for Additional HMO Licensing, "
            "extending mandatory licensing to smaller 3–4 person shared houses and Section 257 converted blocks."
        ),
        "enforcement": (
            "Same penalties as Mandatory HMO breaches: up to £40,000 civil penalty and Rent Repayment Orders "
            "of up to 24 months' rent."
        ),
    },
    {
        "key": "no_licence_selective",
        "label": "Unlicensed Rental in Selective Licensing Area",
        "short_label": "No Selective Rental Licence Found",
        "badge_class": "tag-selective",
        "plain_summary": (
            "In designated areas (for example Barking & Dagenham and Waltham Forest borough-wide, and parts of "
            "Lambeth, Liverpool and Nottingham), private landlords must hold a council Selective Licence before "
            "renting out a home there."
        ),
        "tenant_guidance": (
            "Check your council's public register or ask the landlord for their Selective Licence number. "
            "Renting out an unlicensed home in a Selective Licensing area lets tenants apply for a Rent Repayment "
            "Order."
        ),
        "statute": "Housing Act 2004 Part 3, s.80 & s.95(1)",
        "summary": (
            "In designated Selective Licensing areas (those this index checks: Barking & Dagenham, Waltham "
            "Forest, and parts of Lambeth, Liverpool and Nottingham), private rented homes need a Part 3 licence "
            "whatever their occupancy, unless they are licensed as an HMO."
        ),
        "enforcement": (
            "Offence under s.95(1): civil penalty up to £40,000 and Rent Repayment Orders of up to 24 months' "
            "rent."
        ),
    },
    {
        "key": "discriminatory_terms",
        "label": "Refuses Tenants on Benefits or with Children",
        "short_label": "Refuses Benefits / Children",
        "badge_class": "tag-dss",
        "plain_summary": (
            "The advert turns away people who claim Universal Credit or Housing Benefit ('No DSS'), or "
            "families with children ('no children'). Since 1 May 2026 the Renters' Rights Act 2025 bans "
            "both. Before then, courts had ruled blanket benefit bans unlawful indirect discrimination."
        ),
        "tenant_guidance": (
            "Save a screenshot of the advert wording and report it to the council, which can fine a landlord "
            "or agent up to £7,000. Shelter and Citizens Advice can help."
        ),
        "statute": ("Renters' Rights Act 2025 s.33 (children), s.34 (benefits), civil penalty s.40, from "
                    "1 May 2026; Equality Act 2010 s.19 before then"),
        "summary": (
            "Advert text contains blanket exclusions of benefit claimants ('No DSS', 'No Universal Credit') "
            "or of children ('no children', 'adults only'). Children are checked only from 1 May 2026."
        ),
        "enforcement": "Council civil penalty up to £7,000 (RRA 2025 s.40); before May 2026, the Equality Act 2010.",
    },
    {
        "key": "rental_bidding",
        "label": "Invites Offers Above the Rent",
        "short_label": "Rental Bidding",
        "badge_class": "tag-dss",
        "plain_summary": (
            "The advert invites offers above its rent ('offers over £...', 'best offer'). Since 1 May 2026 "
            "a landlord or agent must state one rent and must not invite or accept more."
        ),
        "tenant_guidance": "You only have to pay the advertised rent. Report bidding to the council.",
        "statute": "Renters' Rights Act 2025 s.56(3)(a); civil penalty up to £7,000, s.57",
        "summary": "Advert text invites offers above the stated rent, in an advert seen from 1 May 2026.",
        "enforcement": "Council civil penalty up to £7,000 (s.57).",
    },
    {
        "key": "rent_in_advance",
        "label": "Asks for Months of Rent Up Front",
        "short_label": "Rent Up Front",
        "badge_class": "tag-dss",
        "plain_summary": (
            "The advert asks for two or more months' rent before the tenancy. Since 1 May 2026 rent paid "
            "before a tenancy starts is a prohibited payment, and terms making rent due in advance have no effect."
        ),
        "tenant_guidance": "Don't pay months up front. A prohibited payment can be recovered; the council enforces.",
        "statute": ("Renters' Rights Act 2025 s.8 (Housing Act 1988 s.4B) and s.9 (Tenant Fees Act 2019 s.5A, "
                    "Sch 1 para 1(1A))"),
        "summary": "Advert text asks for two or more months' rent in advance, in an advert seen from 1 May 2026.",
        "enforcement": "Tenant Fees Act 2019 enforcement by the council (ss.6-10 as amended).",
    },
    {
        "key": "undersized_room_indicator",
        "label": "Unusually Low Room Rent (Possible Box Room)",
        "short_label": "Unusually Cheap Room (Possible <6.51m²)",
        "badge_class": "tag-cheap",
        "plain_summary": (
            "This room is advertised at less than 55% of the typical room rent in the same postcode area, "
            "or the advert mentions dimensions smaller than 6.51 m². Extremely cheap rooms in shared houses "
            "frequently turn out to be converted box rooms, storage rooms, or partitioned spaces."
        ),
        "tenant_guidance": (
            "Measure the usable floor area (excluding areas where the ceiling height is under 1.5m). A licensed "
            "HMO's licence must require each room used for sleeping by one adult to be at least 6.51 m² "
            "(10.22 m² for two). The rule comes with the licence: in an unlicensed HMO the offence is having no "
            "licence, and the council can impose the minimum when it licenses the house."
        ),
        "statute": ("Housing Act 2004 Sch 4 para 1A (licence conditions, inserted by the Licensing of Houses in "
                    "Multiple Occupation (Mandatory Conditions of Licences) (England) Regulations 2018); a "
                    "price-based prioritisation signal, not a finding"),
        "summary": (
            "Room-only rent is priced below 55% of the local postcode-outward median (minimum 5 comparable "
            "room-lets) or advert text discloses box-room dimensions below 6.51m²."
        ),
        "enforcement": (
            "Prioritisation signal highlighting potential sub-6.51m² box rooms or unconsented loft/outbuilding lets."
        ),
    },
    {
        "key": "p_joint",
        "label": "How Confidence & Location Accuracy Work",
        "short_label": "Address Match & Evidence Score",
        "badge_class": "tag-method",
        "plain_summary": (
            "Because OpenRent hides exact door numbers on public adverts, we separate two questions: "
            "(1) 'How sure are we which exact building on the street this advert belongs to?' and "
            "(2) 'How strong is the evidence of a housing rule breach at that building?' "
            "The shaded circle round a selected pin is drawn at the advert's own map pin, which only directs the "
            "search: it shows roughly how far off that pin may be, not where the house is."
        ),
        "tenant_guidance": (
            "Read 'How we know the address' on each record. Unless Street View or a house number in the advert's "
            "photos settled the house, verify the exact door number before taking formal action."
        ),
        "statute": "Bayesian Identity & Regulatory Breach Model (p_identity × p_breach = p_joint)",
        "summary": (
            "Landlord Radar never conflates 'how sure are we WHICH building this advert refers to?' (p_identity) "
            "with 'given that building, how likely is it in breach?' (p_breach). The ranking score p_joint is "
            "their product, bounded by local OS Open UPRN spatial density and council register snapshot freshness."
        ),
        "enforcement": (
            "The circle is drawn at the advert's map pin (it never picks the house): tighter where Street View "
            "confirmed the house, wider where nearby homes compete with the pin."
        ),
    },
    {
        "key": "shadow_hmo_indicator",
        "label": "Shadow HMO Evasion Signature (Multi-Factor)",
        "short_label": "Shadow HMO Evasion Signature",
        "badge_class": "tag-shadow",
        "plain_summary": (
            "Empirical multi-factor evasion model combining single-room pricing artifacts "
            "(entering an individual room rent in the total rent field), official EPC floor area compression "
            "(subdivided box rooms < 11m² per bed), communal cleaning amenities, and front facade concealment."
        ),
        "tenant_guidance": (
            "A whole 4–6 bedroom house advertised at a room's rent, with no outside photo and a communal "
            "cleaner, reads like a house let room by room. That is a reason to look closer, never a finding on "
            "its own: check who lives there and whether the house holds a licence. If it is an HMO that needs a "
            "licence and has none, tenants can apply for a Rent Repayment Order."
        ),
        "statute": "Housing Act 2004 s.55 & s.72(1); Licensing of HMOs (Mandatory Conditions) Regs 2018",
        "summary": (
            "A model score for whole-house adverts that read like room-by-room lets. It is trained on the "
            "rule-based verdicts, so it shows agreement with them, not confirmed breaches."
        ),
        "enforcement": (
            "A lead for council HMO teams to check, never a finding on its own: it does not show intent, and "
            "it never raises a property to an alert."
        ),
    },
]

_CLOSER_UPRN_RE = re.compile(
    r"closer,\s*non-EPC-linked\s*UPRN\s*exists\s*(\d+(?:\.\d+)?)m\s*from\s*the\s*pin",
    re.IGNORECASE,
)
_REASON_TOKEN_RE = re.compile(r"([a-z_]+)(?:\s*\[([^\]]+)\])?\s*\(([0-9.]+)\)")
_UK_POSTCODE_RE = re.compile(
    r"\b([A-Z]{1,2}[0-9][A-Z0-9]?\s*[0-9][A-Z]{2})\b",
    re.IGNORECASE,
)


def _parse_reasons(reasons_str: str | None) -> list[dict[str, Any]]:
    if not reasons_str:
        return []
    # One entry per kind and qualifier, with its weakest score: the same flag can be
    # recorded with different scores by several passes or several adverts of one
    # property, and a home is judged on what all of them support, not the strongest.
    by_key: dict[str, dict[str, Any]] = {}
    for m in _REASON_TOKEN_RE.finditer(str(reasons_str)):
        kind = m.group(1)
        qualifier = m.group(2) or ""
        score = float(m.group(3))
        prev = by_key.setdefault(f"{kind}:{qualifier}", {"kind": kind, "qualifier": qualifier, "score": score})
        prev["score"] = min(prev["score"], score)
    return list(by_key.values())


def _compute_uncertainty_radius_m(
    p_identity: float,
    *,
    has_closer_non_epc_uprn: bool,
    closer_uprn_dist_m: float | None,
    is_street_level: bool,
    sv_status: str | None = None,
) -> float:
    """Compute an uncertainty halo radius (in metres) for the map's shaded
    uncertainty circle.
    """
    if sv_status == "confirmed_match":
        return 7.0
    if is_street_level:
        return 55.0
    base = 8.0 + (1.0 - max(0.0, min(1.0, p_identity))) * 48.0
    if has_closer_non_epc_uprn:
        base = max(base, 24.0 + (closer_uprn_dist_m or 5.0) * 0.8)
    return round(min(65.0, max(8.0, base)), 1)


def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)
    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlng / 2.0) ** 2
    )
    return 2.0 * r * math.asin(math.sqrt(max(0.0, min(1.0, a))))


def streetview_pano_url(
    lat: float | None, lng: float | None, heading: float | None = None, pitch: float | None = None,
) -> str | None:
    """Google Maps link that opens Street View at a camera pose, or None without a position."""
    if lat is None or lng is None:
        return None
    params = {"api": "1", "map_action": "pano", "viewpoint": f"{lat},{lng}"}
    if heading is not None:
        params["heading"] = f"{heading:.2f}"
    if pitch is not None:
        params["pitch"] = f"{pitch:.2f}"
    return f"https://www.google.com/maps/@?{urllib.parse.urlencode(params)}"


def build_frontend_payload(conn: duckdb.DuckDBPyConnection, *, calibrate: bool = True) -> dict[str, Any]:
    """Extract and structure the complete map, landlord-cluster, FOI,
    and Street View dataset from DuckDB for the FastHTML frontend.

    `calibrate=False` returns the payload before `recalibrate_payload`.
    """
    runs_df = list_pipeline_runs(conn)
    if runs_df.empty:
        return {
            "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "run_id": "none",
            "stats": {},
            "properties": [],
            "landlords": [],
            "clusters": [],
            "registers": [],
            "foi_requests": [],
            "glossary": GLOSSARY_ITEMS,
        }

    base_run = str(runs_df.iloc[0]["base_run_id"])
    run_ids_df = conn.execute(
        "SELECT DISTINCT run_id FROM flags WHERE run_id = ? OR run_id LIKE ?",
        [base_run, f"{base_run}-%"],
    ).fetchdf()
    run_ids = [str(r) for r in run_ids_df["run_id"].tolist()]
    if not run_ids:
        run_ids = [base_run]

    # Each flag's own identity and breach probability, as triage scored them, so
    # calibration never has to reconstruct one flag's numbers from another's.
    flag_probs_by_id: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    try:
        q = ",".join("?" * len(run_ids))
        for lid_, kind_, pid_, pbr_, ev_ in conn.execute(
            f"SELECT listing_id, kind, max_by(p_identity, p_joint), max_by(p_breach, p_joint), "
            f"max_by(evidence, p_joint) FROM flags WHERE run_id IN ({q}) GROUP BY 1, 2",
            run_ids,
        ).fetchall():
            if pid_ is not None and pbr_ is not None:
                entry: dict[str, Any] = {"p_identity": float(pid_), "p_breach": float(pbr_)}
                if kind_ == "mees_breach" and ev_:
                    # Its own evidence, for calibration's exemption and band checks.
                    try:
                        parsed = json.loads(ev_)
                        entry["evidence"] = [str(x) for x in parsed] if isinstance(parsed, list) else [str(ev_)]
                    except (TypeError, ValueError):
                        entry["evidence"] = [str(ev_)]
                flag_probs_by_id[str(lid_)][str(kind_)] = entry
    except Exception:
        flag_probs_by_id = defaultdict(dict)

    rollup_df = property_rollup(
        conn,
        run_ids=run_ids,
        min_score=0.15,
        top_n=1000,
        min_severity="review",
    )

    # Coordinate lookup per listing_id
    coords_df = conn.execute(
        """
        SELECT listing_id,
               max_by(lat, seen) AS lat,
               max_by(lng, seen) AS lng,
               max_by(postcode_outward, seen) AS postcode_outward,
               max_by(postcode_inward, seen) AS postcode_inward,
               max_by(street_key, seen) AS street_key,
               max_by(property_type, seen) AS property_type,
               max_by(tenure, seen) AS tenure,
               max_by(description, seen) AS description,
               max_by(street_pin_m, seen) AS street_pin_m,
               max(seen) AS advert_last_seen,
               min(seen) AS advert_first_seen
        FROM listings
        GROUP BY listing_id
        """
    ).fetchdf()
    coords_by_id = {
        str(r["listing_id"]): r for r in coords_df.to_dict("records")
    }

    # Street View verifications if table exists
    sv_by_id: dict[str, dict[str, Any]] = {}
    try:
        sv_rows = conn.execute("SELECT * FROM streetview_verifications ORDER BY listing_id").fetchdf()
        for r in sv_rows.to_dict("records"):
            sv = {
                k: (None if pd.isna(v) else (v.isoformat() if hasattr(v, "isoformat") else v))
                for k, v in r.items()
            }
            # The advert's Street View camera pose under the names the dashboard reads.
            sv["sv_lat"] = sv.get("openrent_sv_lat")
            sv["sv_lng"] = sv.get("openrent_sv_lng")
            sv["sv_heading"] = sv.get("openrent_sv_heading")
            sv_by_id[str(r["listing_id"])] = sv
    except Exception:
        sv_by_id = {}

    # Map agent_name -> cluster_id from Splink landlord_clusters table if present
    agent_to_cluster: dict[str, str] = {}
    cluster_meta: dict[str, dict[str, Any]] = {}
    try:
        cl_df = conn.execute(
            """
            SELECT cluster_id,
                   max_by(raw_name, (n_properties, raw_name)) FILTER (WHERE n_properties IS NOT NULL) AS canonical_name,
                   string_agg(DISTINCT raw_name, '; ' ORDER BY raw_name) AS member_names,
                   string_agg(DISTINCT council, ', ' ORDER BY council)
                       FILTER (WHERE council IS NOT NULL AND council != '') AS councils,
                   sum(CASE WHEN source_table = 'licences' THEN coalesce(n_properties, 0) ELSE 0 END) AS n_licences,
                   sum(CASE WHEN source_table = 'listings' THEN coalesce(n_properties, 0) ELSE 0 END) AS n_listings
            FROM landlord_clusters
            WHERE raw_name IS NOT NULL
            GROUP BY cluster_id
            ORDER BY cluster_id
            """
        ).fetchdf()
        for r in cl_df.to_dict("records"):
            cid = str(r["cluster_id"])
            members_str = str(r["member_names"] or "")
            cluster_meta[cid] = {
                "cluster_id": cid,
                "canonical_name": str(r["canonical_name"] or ""),
                "member_names": members_str,
                "councils": str(r["councils"] or "") if pd.notna(r.get("councils")) else "",
                "n_licences": int(r["n_licences"] or 0),
                "n_listings": int(r["n_listings"] or 0),
            }
            for name_part in members_str.split(";"):
                clean_name = name_part.strip()
                if clean_name:
                    agent_to_cluster[clean_name] = cid
    except Exception:
        agent_to_cluster = {}
        cluster_meta = {}

    # Map listing_id -> matched EPC record for direct official certificate links
    epc_by_id: dict[str, dict[str, Any]] = {}
    try:
        epc_query = """
        WITH target_doors AS (
            SELECT l.listing_id,
                   l.street_key,
                   l.postcode_outward,
                   -- A door or building from Street View counts only once the advert photo or a
                   -- house number in it confirmed it: the camera ray from the advert's own view
                   -- (like the map pin) only directs the search.
                   coalesce(CASE WHEN sv.status = 'confirmed_match' THEN sv.inferred_door_number END,
                            l.primary_number) AS door_num,
                   CASE WHEN sv.status = 'confirmed_match' THEN sv.ray_confirmed_uprn END AS ray_confirmed_uprn
            FROM (SELECT DISTINCT listing_id, street_key, postcode_outward, primary_number FROM listings) l
            LEFT JOIN streetview_verifications sv ON sv.listing_id = l.listing_id
        ),
        uprn_matches AS (
            SELECT t.listing_id,
                   e.lmk_key,
                   e.current_band,
                   e.address_raw AS epc_address,
                   NULLIF(trim(coalesce(e.postcode_outward, '') || ' ' || coalesce(e.postcode_inward, '')), '') AS epc_postcode,
                   coalesce(e.lodgement_date, DATE '1970-01-01') AS lodgement_date,
                   e.total_floor_area,
                   3 AS match_rank
            FROM target_doors t
            JOIN epc_records e ON e.uprn = t.ray_confirmed_uprn
            WHERE t.ray_confirmed_uprn IS NOT NULL
        ),
        door_matches AS (
            SELECT t.listing_id,
                   e.lmk_key,
                   e.current_band,
                   e.address_raw AS epc_address,
                   NULLIF(trim(coalesce(e.postcode_outward, '') || ' ' || coalesce(e.postcode_inward, '')), '') AS epc_postcode,
                   coalesce(e.lodgement_date, DATE '1970-01-01') AS lodgement_date,
                   e.total_floor_area,
                   2 AS match_rank
            FROM target_doors t
            JOIN epc_records e ON e.street_key = t.street_key 
                              AND e.postcode_outward = t.postcode_outward 
                              AND e.primary_number = t.door_num
            WHERE t.door_num IS NOT NULL
        ),
        street_matches AS (
            SELECT t.listing_id,
                   e.lmk_key,
                   e.current_band,
                   e.address_raw AS epc_address,
                   NULLIF(trim(coalesce(e.postcode_outward, '') || ' ' || coalesce(e.postcode_inward, '')), '') AS epc_postcode,
                   coalesce(e.lodgement_date, DATE '1970-01-01') AS lodgement_date,
                   e.total_floor_area,
                   1 AS match_rank
            FROM target_doors t
            JOIN epc_records e ON e.street_key = t.street_key 
                              AND e.postcode_outward = t.postcode_outward
            WHERE t.door_num IS NULL AND t.ray_confirmed_uprn IS NULL
        ),
        all_matches AS (
            SELECT * FROM uprn_matches
            UNION ALL
            SELECT * FROM door_matches
            UNION ALL
            SELECT * FROM street_matches
        )
        SELECT listing_id,
               max_by(lmk_key, (match_rank, lodgement_date, lmk_key)) AS lmk_key,
               max_by(current_band, (match_rank, lodgement_date, lmk_key)) AS current_band,
               max_by(epc_address, (match_rank, lodgement_date, lmk_key)) AS epc_address,
               max_by(epc_postcode, (match_rank, lodgement_date, lmk_key)) AS epc_postcode,
               max_by(total_floor_area, (match_rank, lodgement_date, lmk_key)) AS total_floor_area,
               max(match_rank) AS epc_match_rank
        FROM all_matches
        GROUP BY listing_id
        ORDER BY listing_id
        """
        epc_df = conn.execute(epc_query).fetchdf()
        for r in epc_df.to_dict("records"):
            epc_by_id[str(r["listing_id"])] = r
    except Exception:
        epc_by_id = {}

    # Aggregate street-level licence and EPC context across target streets
    street_buildings_by_key: dict[tuple[str, str], list[StreetBuildingProfile]] = defaultdict(list)
    try:
        doors_query = """
        WITH target_streets AS (
            SELECT DISTINCT street_key, postcode_outward
            FROM listings
            WHERE street_key IS NOT NULL AND street_key != ''
        ),
        target_epc AS (
            SELECT e.street_key, e.postcode_outward,
                   coalesce(cast(e.primary_number as varchar), e.building_name, e.uprn) as door_id,
                   max_by(e.current_band, (e.lodgement_date, e.lmk_key)) FILTER (WHERE e.lodgement_date IS NOT NULL) as current_band,
                   max_by(e.habitable_rooms, (e.lodgement_date, e.lmk_key)) FILTER (WHERE e.lodgement_date IS NOT NULL) as habitable_rooms,
                   max_by(e.total_floor_area, (e.lodgement_date, e.lmk_key)) FILTER (WHERE e.lodgement_date IS NOT NULL) as total_floor_area
            FROM epc_records e
            JOIN target_streets t ON t.street_key = e.street_key AND (t.postcode_outward = e.postcode_outward OR t.postcode_outward IS NULL)
            GROUP BY e.street_key, e.postcode_outward, door_id
        ),
        target_pc AS (
            -- Full postcodes of the EPC homes on each advert street: a licence sharing one
            -- is counted on the street (a building filed under its street address, or a
            -- spelling that differs between the register and the EPC record).
            SELECT DISTINCT e.street_key, e.postcode_outward, e.postcode_inward
            FROM epc_records e
            JOIN target_streets t ON t.street_key = e.street_key AND t.postcode_outward = e.postcode_outward
            WHERE e.postcode_inward IS NOT NULL
        ),
        lic_match AS (
            -- Licences counted on each advert street (linkage.LicenceIndex.on_street): the
            -- same key; a key that starts or ends with it in the same district (blocks of
            -- flats and district names are keyed differently by registers and adverts);
            -- or a full postcode shared with the street's EPC homes. Equality joins only:
            -- an OR join here is a cross product.
            SELECT t.street_key AS t_street, l.*
            FROM licences l
            JOIN target_streets t ON t.street_key = l.street_key
             AND (t.postcode_outward = l.postcode_outward OR t.postcode_outward IS NULL)
            UNION
            SELECT t.street_key AS t_street, l.*
            FROM licences l
            JOIN target_streets t ON t.postcode_outward = l.postcode_outward
            WHERE starts_with(l.street_key, t.street_key || ' ') OR ends_with(l.street_key, ' ' || t.street_key)
            UNION
            SELECT p.street_key AS t_street, l.*
            FROM licences l
            JOIN target_pc p ON p.postcode_outward = l.postcode_outward AND p.postcode_inward = l.postcode_inward
        ),
        target_lic AS (
            SELECT l.t_street AS street_key, l.postcode_outward,
                   coalesce(cast(l.primary_number as varchar), l.building_name, l.uprn) as door_id,
                   bool_or(l.scheme ILIKE '%mandatory%') as has_mandatory,
                   bool_or(l.scheme ILIKE '%additional%') as has_additional,
                   bool_or(l.scheme ILIKE '%selective%') as has_selective,
                   bool_or(lower(coalesce(l.scheme, '')) != 'selective') as has_hmo_licence,
                   coalesce(max(coalesce(l.max_persons, l.licensed_rooms, 0)) FILTER (WHERE lower(coalesce(l.scheme, '')) != 'selective'), 0) as max_lic_cap,
                   count(*) > 0 as has_any_licence,
                   max(l.max_persons) FILTER (WHERE lower(coalesce(l.scheme, '')) != 'selective') as lic_max_persons,
                   max(l.licensed_rooms) FILTER (WHERE lower(coalesce(l.scheme, '')) != 'selective') as lic_rooms,
                   count(DISTINCT coalesce(l.sub_building, '')) as n_licences,  -- separate units (flats); a renewal is the same unit
                   list(DISTINCT l.licence_holder) FILTER (WHERE l.licence_holder IS NOT NULL) as holders
            FROM lic_match l
            GROUP BY t_street, l.postcode_outward, door_id
        )
        SELECT coalesce(e.street_key, l.street_key) as street_key,
               coalesce(e.postcode_outward, l.postcode_outward) as postcode_outward,
               coalesce(e.door_id, l.door_id) as door_id,
               e.current_band,
               e.habitable_rooms,
               e.total_floor_area,
               coalesce(l.has_mandatory, false) as has_mandatory,
               coalesce(l.has_additional, false) as has_additional,
               coalesce(l.has_selective, false) as has_selective,
               coalesce(l.has_hmo_licence, false) as has_hmo_licence,
               coalesce(l.max_lic_cap, 0) as max_lic_cap,
               coalesce(l.has_any_licence, false) as has_any_licence,
               l.lic_max_persons, l.lic_rooms,
               coalesce(l.n_licences, 0) as n_licences,
               l.holders,
               e.door_id IS NOT NULL as on_epc
        FROM target_epc e
        FULL OUTER JOIN target_lic l
          ON e.street_key = l.street_key 
         AND (e.postcode_outward = l.postcode_outward OR (e.postcode_outward IS NULL AND l.postcode_outward IS NULL))
         AND e.door_id = l.door_id
        ORDER BY 1, 2 NULLS FIRST, 3
        """
        doors_df = conn.execute(doors_query).fetchdf()
        for r in doors_df.to_dict("records"):
            sk = str(r["street_key"] or "").strip().lower()
            pco = str(r["postcode_outward"] or "").strip().upper()
            did = str(r["door_id"] or "")
            mhr = int(r["habitable_rooms"]) if pd.notna(r.get("habitable_rooms")) else None
            tfa = float(r["total_floor_area"]) if pd.notna(r.get("total_floor_area")) else None
            prof = StreetBuildingProfile(
                door_id=did,
                current_band=str(r["current_band"] or "").upper() if pd.notna(r.get("current_band")) else None,
                habitable_rooms=mhr,
                total_floor_area=tfa,
                has_mandatory=bool(r["has_mandatory"]),
                has_additional=bool(r["has_additional"]),
                has_selective=bool(r["has_selective"]),
                max_lic_cap=int(r["max_lic_cap"] or 0),
                has_any_licence=bool(r["has_any_licence"]),
                lic_max_persons=int(r["lic_max_persons"]) if pd.notna(r.get("lic_max_persons")) else None,
                lic_rooms=int(r["lic_rooms"]) if pd.notna(r.get("lic_rooms")) else None,
                n_licences=int(r["n_licences"] or 0),
                on_epc=bool(r["on_epc"]),
                has_hmo_licence=bool(r["has_hmo_licence"]),
                holders=tuple(str(h) for h in (r.get("holders") if r.get("holders") is not None else []) if h),
            )
            street_buildings_by_key[(sk, pco)].append(prof)
    except duckdb.CatalogException:
        # A store without the EPC or licence tables (tests, a fresh install): no sweep.
        street_buildings_by_key = defaultdict(list)
    except Exception as exc:
        # Never publish with the street sweep silently switched off: without it every
        # unnumbered advert keeps its undiscounted confidence (seen when this query ran
        # out of memory and the export went on to publish 36 alerts instead of 17).
        raise RuntimeError(f"street sweep query failed; refusing to build the payload: {exc}") from exc

    council_resolver = _CouncilResolver(conn)
    today = dt.date.today()
    properties_list: list[dict[str, Any]] = []
    for row in rollup_df.to_dict("records"):
        lid = str(row["listing_id"])
        c_info = coords_by_id.get(lid, {})
        lat = c_info.get("lat")
        lng = c_info.get("lng")
        if lat is None or lng is None or pd.isna(lat) or pd.isna(lng):
            continue

        raw_ev = row.get("top_evidence")
        ev_list: list[str] = []
        if isinstance(raw_ev, str) and raw_ev.strip():
            try:
                parsed_ev = json.loads(raw_ev)
                if isinstance(parsed_ev, list):
                    ev_list = [str(x) for x in parsed_ev]
                else:
                    ev_list = [raw_ev]
            except Exception:
                ev_list = [s.strip() for s in raw_ev.split("|") if s.strip()]

        ev_joined = " | ".join(ev_list)
        m_closer = _CLOSER_UPRN_RE.search(ev_joined)
        has_closer = m_closer is not None
        closer_dist = float(m_closer.group(1)) if m_closer else None

        reasons_str = str(row.get("reasons") or "")
        parsed_reasons = _parse_reasons(reasons_str)
        flag_kinds = list(dict.fromkeys(r["kind"] for r in parsed_reasons))
        is_provisional = any("provisional" in r["qualifier"] for r in parsed_reasons)
        is_street_level = all("street" in r["qualifier"] for r in parsed_reasons) if parsed_reasons else False

        # Missing is nothing known, not a coin flip.
        p_id = float(row.get("top_p_identity") or 0.0) if pd.notna(row.get("top_p_identity")) else 0.0
        p_br = float(row.get("top_p_breach") or 0.0) if pd.notna(row.get("top_p_breach")) else 0.0
        p_jt = float(row.get("max_p_joint") or 0.0)

        sv_info = sv_by_id.get(lid)
        has_ext_photo = bool(sv_info.get("has_exterior_photo")) if sv_info else False
        sv_status = sv_info.get("status") if sv_info else None
        sv_p_after = (
            sv_info.get("p_identity_after")
            if (sv_info and sv_info.get("p_identity_after") is not None)
            else (sv_info.get("updated_p_identity") if sv_info else None)
        )
        if sv_info and sv_status in ("confirmed_match", "refuted_wrong_uprn") and sv_p_after is not None:
            p_id = float(sv_p_after)
            p_jt = round(p_id * p_br, 4)
        uncertainty_m = _compute_uncertainty_radius_m(
            p_id,
            has_closer_non_epc_uprn=has_closer,
            closer_uprn_dist_m=closer_dist,
            is_street_level=is_street_level,
            sv_status=sv_status,
        )

        agent = str(row.get("agent_name") or "").strip() or "Unattributed Agent"
        snap_val = row.get("register_snapshot_date")
        if snap_val is None or pd.isna(snap_val):
            snap_str = None
            snap_d = None
            reg_age_days = None
        else:
            snap_str = (
                snap_val.isoformat()
                if hasattr(snap_val, "isoformat")
                else str(snap_val)
            )
            snap_d = snap_val.date() if hasattr(snap_val, "date") else (
                dt.date.fromisoformat(str(snap_val)[:10])
                if isinstance(snap_val, str) and len(str(snap_val)) >= 10
                else (snap_val if isinstance(snap_val, dt.date) else None)
            )
            reg_age_days = (today - snap_d).days if (snap_d is not None and not pd.isna(snap_d) and isinstance(snap_d, dt.date)) else None

        f_lat = round(float(lat), 6)
        f_lng = round(float(lng), 6)
        sv_pano_url = (
            streetview_pano_url(
                sv_info.get("openrent_sv_lat"), sv_info.get("openrent_sv_lng"),
                sv_info.get("openrent_sv_heading"), sv_info.get("openrent_sv_pitch"),
            )
            if sv_info else None
        ) or f"https://www.google.com/maps/@?api=1&map_action=pano&viewpoint={f_lat},{f_lng}"

        epc_meta = epc_by_id.get(lid, {})
        epc_rank = int(epc_meta.get("epc_match_rank") or 0)
        lmk_key = str(epc_meta.get("lmk_key") or "") if pd.notna(epc_meta.get("lmk_key")) else ""
        cur_band = str(epc_meta.get("current_band") or "") if pd.notna(epc_meta.get("current_band")) else None
        epc_address_raw = str(epc_meta.get("epc_address") or "").strip() or None
        epc_postcode = str(epc_meta.get("epc_postcode") or "").strip() or None
        p_out = str(c_info.get("postcode_outward") or "")
        listing_in = str(c_info.get("postcode_inward") or "").strip()
        listing_pc = f"{p_out} {listing_in}".strip() if (p_out and listing_in) else (p_out if p_out else None)

        # Extract postcode from Street View reverse address if present (e.g. "..., Nottingham NG7 7EY, UK")
        sv_addr_str = str(sv_info.get("sv_reverse_address") or "") if sv_info else ""
        sv_pc_match = _UK_POSTCODE_RE.search(sv_addr_str)
        sv_extracted_pc = sv_pc_match.group(1).upper() if sv_pc_match else None

        # Determine determined address & determined postcode
        determined_address = None
        determined_postcode = None
        determined_postcode_type = "street_district"  # "exact_door" | "street_district"

        is_sv_refuted_uprn = sv_status == "refuted_wrong_uprn"
        if is_sv_refuted_uprn and not (epc_rank >= 2 and epc_address_raw and "REFUTED MEES BREACH" in str(sv_info.get("evidence_summary") or "")):
            # Never display a Street-View-refuted neighbour door as the determined property address.
            determined_address = str(row.get("address_raw") or lid)
            determined_postcode = listing_pc or (p_out if p_out else None)
            determined_postcode_type = "street_district"
        elif epc_rank >= 2 and epc_address_raw:
            # Door or raycast UPRN match from EPC
            determined_address = epc_address_raw
            determined_postcode = epc_postcode or sv_extracted_pc or listing_pc or (p_out if p_out else None)
            determined_postcode_type = "exact_door"
        elif (sv_status == "confirmed_match" and sv_info.get("sv_reverse_address")
              and sv_info.get("sv_reverse_address") != "Target Building"):
            determined_address = str(sv_info["sv_reverse_address"]).strip()
            determined_postcode = sv_extracted_pc or epc_postcode or listing_pc or (p_out if p_out else None)
            if sv_info.get("inferred_door_number") or sv_extracted_pc or epc_rank >= 2:
                determined_postcode_type = "exact_door"
        elif sv_status == "confirmed_match" and sv_info.get("inferred_door_number"):
            door_no = sv_info["inferred_door_number"]
            st_key = str(c_info.get("street_key") or "").title()
            determined_address = f"{door_no} {st_key}".strip()
            determined_postcode = epc_postcode or sv_extracted_pc or listing_pc or (p_out if p_out else None)
            determined_postcode_type = "exact_door"
        elif c_info.get("primary_number"):
            door_no = c_info["primary_number"]
            st_key = str(c_info.get("street_key") or "").title()
            determined_address = f"{door_no} {st_key}".strip()
            determined_postcode = epc_postcode or listing_pc or (p_out if p_out else None)
            determined_postcode_type = "exact_door"
        else:
            determined_address = str(row.get("address_raw") or lid)
            determined_postcode = listing_pc or (p_out if p_out else (epc_postcode or None))
            determined_postcode_type = "street_district"

        if not determined_postcode and p_out:
            determined_postcode = p_out
        full_postcode = extract_full_postcode(
            epc_postcode, sv_extracted_pc, listing_pc, determined_postcode
        )
        if full_postcode and determined_postcode_type == "exact_door":
            determined_postcode = full_postcode
        target_postcode = full_postcode or determined_postcode

        # Clear EPC link text and search URLs based on determined address and validated full postcode
        epc_search_url = build_epc_postcode_search_url(full_postcode)
        pc_display = full_postcode or determined_postcode
        if epc_rank >= 2 and lmk_key:
            epc_link = f"https://find-energy-certificate.service.gov.uk/energy-certificate/{lmk_key}"
            epc_link_text = f"Official GOV.UK EPC for {determined_address} ({pc_display}) ↗"
            epc_btn_text = f"Official EPC ({pc_display}) ↗"
            epc_match_label = "Confirmed Door Match"
        elif lmk_key:
            epc_link = f"https://find-energy-certificate.service.gov.uk/energy-certificate/{lmk_key}"
            epc_link_text = f"Sample Street EPC on {determined_address} ({pc_display}) ↗"
            epc_btn_text = f"Sample Street EPC ({pc_display}) ↗"
            epc_match_label = "Street Level Sample"
        elif full_postcode:
            epc_link = epc_search_url
            epc_link_text = f"Search GOV.UK EPC Register for Postcode {full_postcode} ↗"
            epc_btn_text = f"Search EPCs ({full_postcode}) ↗"
            epc_match_label = "Postcode Search"
        elif determined_postcode:
            epc_link = EPC_TYPE_OF_PROPERTY_URL
            epc_link_text = f"Search GOV.UK EPC Register ({determined_postcode}) ↗"
            epc_btn_text = f"Search EPCs ({determined_postcode}) ↗"
            epc_match_label = "Outward District Only"
        else:
            epc_link = EPC_TYPE_OF_PROPERTY_URL
            epc_link_text = "Search GOV.UK EPC Register ↗"
            epc_btn_text = "Search EPCs ↗"
            epc_match_label = "Unresolved"

        # Cross-reference Street View verification and confirmed door EPC band to refute false MEES flags
        is_mees_refuted = False
        refuted_flags: list[dict[str, Any]] = []
        if "mees_breach" in flag_kinds:
            door_epc_compliant = bool(cur_band and cur_band.upper() in ("A", "B", "C", "D", "E"))
            sv_evidence = str(sv_info.get("evidence_summary") or "") if sv_info else ""
            sv_refuted = bool(
                sv_info and (
                    sv_info.get("status") == "refuted_wrong_uprn"
                    or "REFUTED MEES BREACH" in sv_evidence
                )
            )
            if door_epc_compliant or sv_refuted:
                is_mees_refuted = True
                door_str = (
                    (sv_info.get("sv_reverse_address") if sv_info else None)
                    or (f"door {sv_info.get('inferred_door_number')}" if sv_info and sv_info.get("inferred_door_number") else None)
                    or epc_address_raw
                    or "confirmed door"
                )
                band_str = f"Band {cur_band.upper()}" if cur_band else "Band D/C (compliant >= Band E)"
                refuted_flags.append({
                    "kind": "mees_breach",
                    "title": "Imputed MEES Breach Refuted by Street View Verification",
                    "badge": "Refuted via Door Verification",
                    "reason": (
                        f"Initial automated triage imputed EPC Band G from a neighbouring building because the OpenRent advert omitted a door number. "
                        f"Street View facade verification and camera raycasting confirmed the listing corresponds to {door_str}, "
                        f"which holds an official Energy Performance Certificate rated {band_str} (satisfying the statutory MEES Band E floor). "
                        f"The cold home violation flag has therefore been refuted and cleared."
                    ),
                    "epc_band": cur_band.upper() if cur_band else None,
                    "epc_address": epc_address_raw or door_str,
                    "epc_postcode": determined_postcode,
                    "epc_url": epc_link,
                    "epc_link_text": epc_link_text,
                })

        active_flag_kinds = [k for k in flag_kinds if not (k == "mees_breach" and is_mees_refuted)]
        if not active_flag_kinds:
            # Drop properties where all issues have been refuted; only surface ones needing action
            continue

        active_reasons = [r for r in parsed_reasons if r["kind"] in active_flag_kinds]
        if not active_reasons:
            continue

        sev = str(row.get("top_severity") or "review")
        if is_mees_refuted and sev == "strong":
            has_other_strong = any(
                r["kind"] in active_flag_kinds and r["kind"] != "mees_breach" and "strong" in str(r.get("qualifier") or "").lower()
                for r in parsed_reasons
            )
            if not has_other_strong:
                sev = "review"
            active_scores = [r["score"] for r in active_reasons]
            if active_scores:
                p_jt = max(active_scores)

        # Multi-factor Shadow HMO Evasion metric
        b_val = int(row["bedrooms"]) if pd.notna(row.get("bedrooms")) else None
        r_val = float(row["rent_pcm"]) if pd.notna(row.get("rent_pcm")) else None
        ten_raw = str(c_info.get("tenure") or "")
        ten_enum = None
        try:
            if ten_raw and ten_raw in Tenure._value2member_map_:
                ten_enum = Tenure(ten_raw)
        except Exception:
            ten_enum = None
        desc_val = str(c_info.get("description") or "")
        tfa_raw = epc_meta.get("total_floor_area")
        tfa_val = float(tfa_raw) if (tfa_raw is not None and not pd.isna(tfa_raw)) else None

        dummy_l = SimpleNamespace(
            listing_id=lid,
            bedrooms=b_val,
            rent_pcm=r_val,
            tenure=ten_enum,
            description=desc_val,
        )
        dummy_e = SimpleNamespace(total_floor_area=tfa_val) if tfa_val is not None else None
        has_ext_val = sv_info.get("has_exterior_photo") if sv_info else None

        ev_score, ev_level, ev_signals = compute_shadow_hmo_evasion_score(
            dummy_l,  # type: ignore[arg-type]
            epc=dummy_e,  # type: ignore[arg-type]
            has_exterior_photo=has_ext_val,
        )
        if ev_score >= 50 and "shadow_hmo_indicator" not in active_flag_kinds:
            active_flag_kinds.append("shadow_hmo_indicator")
            active_reasons.append({
                "kind": "shadow_hmo_indicator",
                "qualifier": f"{ev_score}/100 {ev_level} Risk",
                "score": round(0.40 + ev_score / 200.0, 2),
            })

        # Combination-of-Flags Street Address Resolution
        sk_norm = str(c_info.get("street_key") or "").strip().lower()
        pco_norm = p_out.strip().upper()
        # The street in this advert's own district; a street of the same name in another
        # district is a different street, so an advert with no district gets no sweep.
        candidates = (street_buildings_by_key.get((sk_norm, pco_norm)) if pco_norm else None) or []
        is_sv_confirmed = bool(
            sv_info
            and sv_info.get("has_exterior_photo")
            and sv_info.get("status") == "confirmed_match"
        )

        street_alt_status = "neutral"
        street_alt_label = None
        street_alt_note = None
        street_over_licence = None
        street_sweep = None

        addr_flags = [
            k for k in active_flag_kinds
            if k in ("no_licence_mandatory", "no_licence_additional", "no_licence_selective", "mees_breach", "room_count_inflation")
        ]

        if is_sv_confirmed:
            street_alt_status = "exempt_sv_confirmed"
            street_alt_label = "Street View Confirmed (Exempt from Ambiguity Discount)"
            door_disp = (
                sv_info.get("sv_reverse_address")
                or (f"door {sv_info.get('inferred_door_number')}" if sv_info.get("inferred_door_number") else "exact door")
            )
            street_alt_note = (
                f"Street View check has confirmed the exact building address ({door_disp}). "
                "Exempt from street-level alternative ambiguity discounting."
            )
        elif addr_flags and pin_agrees(_num(c_info.get("street_pin_m"))) is False:
            # The map pin is far from the street the advert names (address_checks): the
            # street name may be wrong, so the street-wide check can't speak for this home.
            street_alt_status = "neutral"
            street_alt_label = "Map Pin Disagrees With The Street"
            street_alt_note = (
                f"The advert's map pin is {float(c_info['street_pin_m']):.0f} m from the nearest home on "
                f"'{sk_norm}', so the street-wide check can't be relied on for this advert."
            )
        elif addr_flags and candidates and not any(c.on_epc for c in candidates):
            # Not a street the EPC register knows in this district (a district or building
            # name, a misspelling): there is no street to sweep, so no claim either way.
            street_alt_status = "neutral"
            street_alt_label = "Street Not Found In This District"
            street_alt_note = (
                f"'{sk_norm}' isn't a street in the EPC register for {pco_norm or 'this area'}, so the "
                "street-wide check can't be made."
            )
        elif addr_flags and len(candidates) > 0:
            # A building is an alternative if the let could be it and at least one flag
            # would then be false (street_identity.street_alternatives, the one rule).
            plaus, fpec_doors = street_alternatives(candidates, addr_flags, b_val)
            holder_doors = [c.door_id for c in plaus if c.door_id in fpec_doors
                            and any(holder_matches_advertiser(h, agent) for h in c.holders)]
            # Where the sweep starts. For a street-only advert's licence finding, the only
            # question before the sweep is whether the street is right (p_street_known):
            # triage's own number there is a base rate of licensing, which the sweep's
            # weighing replaces. Otherwise, the address-dependent findings' own identity as
            # triage scored it, never the value after a Street View check (calibration
            # applies those itself).
            own_ids = [v["p_identity"] for k, v in flag_probs_by_id.get(lid, {}).items() if k in addr_flags]
            sweep_is_licence = any(k.startswith("no_licence_") for k in addr_flags)
            street_only = normalise_address(str(row.get("address_raw") or "")).is_street_only
            p_street_sweep = (p_street_known() if (sweep_is_licence and street_only)
                              else (max(own_ids) if own_ids else p_id))
            p_id = p_street_sweep
            street_sweep = {
                "p_street": round(p_street_sweep, 4),  # identity before the sweep: calibration starts here
                "n_buildings": len(candidates),
                "n_plausible": len(plaus),
                "n_compliant": len(fpec_doors),
                "compliant_doors": fpec_doors[:50],
                # Licences at each compliant door: a door with several holds that many lets.
                "compliant_capacity": {c.door_id: max(1, int(c.n_licences or 0)) for c in plaus
                                       if c.door_id in fpec_doors[:50] and (c.n_licences or 0) > 1},
                "n_holder_match": len(holder_doors),
                "holder_match_doors": holder_doors[:10],
                "scope": "licence" if any(k.startswith("no_licence_") for k in addr_flags) else "door",
                "r": fitted_r(),
            }
            has_hmo_flag = any(k in ("no_licence_mandatory", "no_licence_additional") for k in addr_flags)
            over_kind = "no_licence_mandatory" if has_hmo_flag else "no_licence_selective"
            over_licence = [
                cand for cand in candidates
                # Over a licence's limit: for an HMO finding only a licence that covers an
                # HMO has a limit to be over (a selective licence's cap is a household's).
                if (cand.has_effective_hmo_licence if has_hmo_flag else licence_counts(cand, over_kind))
                and cand.advert_fits_licence(b_val) is False
            ] if any(k.startswith("no_licence_") for k in addr_flags) else []

            combo_disp = " + ".join(sorted(addr_flags))
            sweep_scope = "licence" if any(k.startswith("no_licence_") for k in addr_flags) else "door"

            if fpec_doors:
                # Potential compliant alternative exists on the same street!
                # Bayesian odds update to hedge against address mismatch false positive.
                street_alt_status = "weaker_match"
                street_alt_label = "Weaker Match (Potential False Positive: Compliant Address on Street)"
                sample_str = ", ".join(fpec_doors[:3])
                street_alt_note = (
                    f"A different address on this street could mean this is a false positive: {len(fpec_doors)} address(es) "
                    f"on this street could clear at least one flagged criterion ({combo_disp}) (e.g. door(s) {sample_str}). "
                    f"Each of the {len(plaus)} home(s) that could hold the let is weighed, a licensed one counting "
                    f"{fitted_r():.1f} times as likely to be the advert (fitted from adverts whose house is known)."
                )
                p_id, _ = bayesian_street_identity_posterior(
                    p_id, len(plaus), len(fpec_doors), scope=sweep_scope, is_provisional=is_provisional,
                    holder_matches=len(holder_doors),
                )
                p_jt = round(p_id * p_br, 4)
                if sev == "strong":
                    sev = "review"
                ev_list.insert(0, f"CAVEAT: {street_alt_note}")
            else:
                # No address on the street could remove this false positive -> Laplace coverage update
                street_alt_status = "stronger_match"
                street_alt_label = "Stronger Match (Zero Compliant Addresses on Street - Worth Follow-Up)"
                street_alt_note = (
                    f"Checked all {len(plaus)} building(s) on {sk_norm or 'this street'}. "
                    f"0 buildings could clear any of the flagged criteria ({combo_disp}). "
                    "Because no address on the street could remove this potential breach, the match is even stronger and worth a follow-up."
                )
                p_id, _ = bayesian_street_identity_posterior(
                    p_id, len(plaus), 0, scope=sweep_scope, is_provisional=is_provisional
                )
                p_jt = round(p_id * p_br, 4)
                if over_licence:
                    tests = [
                        licence_occupancy_test(b_val, explicit_cap=False, max_persons=c.lic_max_persons,
                                               licensed_rooms=c.lic_rooms)
                        for c in over_licence
                    ]
                    street_over_licence = {
                        "doors": [c.door_id for c in over_licence][:12],
                        "n": len(over_licence),
                        "largest": max(t[2] for t in tests),
                        "basis": tests[0][3],
                        "p_breach": min(t[4] for t in tests),
                    }
                    street_alt_note += (
                        f" {len(over_licence)} of them hold a licence, but each for fewer people than this "
                        f"{b_val}-bedroom advert (largest: {street_over_licence['largest']} "
                        f"{street_over_licence['basis']}), so if the advert is one of those it is over its "
                        "licence (s.72(2)) rather than unlicensed (s.72(1))."
                    )
                if not is_provisional and not (is_mees_refuted and sev == "review") and p_jt >= 0.70:
                    sev = "strong"
                ev_list.insert(0, f"CONFIRMATION: {street_alt_note}")

        ex_code, ex_reason = detect_hmo_statutory_exemption(
            title=str(row.get("address_raw") or ""),
            description=desc_val,
            agent_name=str(agent or ""),
        )

        properties_list.append({
            "listing_id": lid,
            "address": str(row.get("address_raw") or lid),
            "determined_address": determined_address,
            "determined_postcode": determined_postcode,
            "determined_postcode_type": determined_postcode_type,
            "postcode_outward": p_out,
            "target_postcode": target_postcode,
            "street_key": str(c_info.get("street_key") or ""),
            # The council from the listing's own postcode or pin, never from whichever
            # register happens to cover its postcode district.
            "council": (
                (council_resolver.resolve(p_out, c_info.get("postcode_inward"), c_info.get("street_key")) or "Unresolved")
                if council_resolver.ok
                else (str(row.get("council") or "Unresolved") if pd.notna(row.get("council")) else "Unresolved")
            ),
            "register_snapshot_date": snap_str,
            "register_age_days": reg_age_days,
            "bedrooms": b_val,
            "rent_pcm": round(r_val, 0) if r_val is not None else None,
            "url": str(row.get("url") or ""),
            "advert_last_seen": (
                str(c_info.get("advert_last_seen"))[:10]
                if c_info.get("advert_last_seen") is not None and pd.notna(c_info.get("advert_last_seen"))
                else None
            ),
            "agent_name": agent,
            "cluster_id": agent_to_cluster.get(agent, f"agent:{agent}"),
            "lat": f_lat,
            "lng": f_lng,
            "max_p_joint": round(p_jt, 4),
            "top_p_identity": round(p_id, 4),
            "top_p_breach": round(p_br, 4),
            "severity": sev,
            "n_distinct_flag_kinds": len(active_flag_kinds),
            "flag_kinds": active_flag_kinds,
            "all_flag_kinds": active_flag_kinds,
            "refuted_flags": refuted_flags,
            "is_mees_refuted": is_mees_refuted,
            "street_alternative_status": street_alt_status,
            "street_alternative_label": street_alt_label,
            "street_alternative_note": street_alt_note,
            "street_over_licence": street_over_licence,
            "street_sweep": street_sweep,
            "advert_first_seen": (
                str(c_info.get("advert_first_seen"))[:10]
                if c_info.get("advert_first_seen") is not None and pd.notna(c_info.get("advert_first_seen"))
                else None
            ),
            "advert_available_from": _available_from_iso(c_info),
            "is_sv_confirmed": is_sv_confirmed,
            "reasons_parsed": active_reasons,
            "flag_probs": {k: v for k, v in flag_probs_by_id.get(lid, {}).items() if k in active_flag_kinds},
            "reasons_raw": "; ".join(
                (f"{r['kind']} [{r['qualifier']}]" if r.get("qualifier") else str(r["kind"]))
                + f" ({r['score']:.2f})"
                for r in active_reasons
            ),
            "evidence": ev_list[:5],
            "evasion_score": ev_score,
            "evasion_level": ev_level,
            "evasion_signals": ev_signals,
            "has_closer_non_epc_uprn": has_closer,
            "closer_uprn_dist_m": closer_dist,
            "is_provisional": is_provisional,
            "uncertainty_radius_m": uncertainty_m,
            "streetview_url": sv_pano_url,
            "sv_verification": sv_info,
            "epc_match_rank": epc_rank,
            "epc_match_label": epc_match_label,
            "epc_lmk_key": lmk_key or None,
            "epc_current_band": cur_band,
            "epc_address": epc_address_raw,
            "epc_postcode": epc_postcode or determined_postcode,
            "full_postcode": full_postcode,
            "epc_url": epc_link,
            "epc_search_url": epc_search_url,
            "epc_link_text": epc_link_text,
            "epc_btn_text": epc_btn_text,
            "hmo_exemption_code": ex_code,
            "hmo_exemption_reason": ex_reason,
            "advert_text_hash": advert_text_hash(desc_val),
        })

    # Separate lets on the same street at the same time (street_identity, scenario 3):
    # more lets than homes that could make them legal means some must be unlicensed.
    by_street: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    photo_hashes = load_photo_hashes(conn)
    for p in properties_list:
        sw = p.get("street_sweep")
        if not sw or sw.get("scope") != "licence" or not p.get("street_key") or not p.get("postcode_outward"):
            continue
        landlord = p.get("agent_name")
        holders = set(sw.get("holder_match_doors") or [])
        by_street[(p["street_key"], str(p["postcode_outward"]).upper())].append({
            "id": p["listing_id"],
            "landlord": None if landlord in (None, "", "Unattributed Agent") else landlord,
            "window": (p.get("advert_first_seen"), p.get("advert_last_seen")),
            "compliant": set(sw.get("compliant_doors") or []),
            "holder_homes": holders,
            "capacity": sw.get("compliant_capacity") or {},
            "bedrooms": p.get("bedrooms"),
            "photo_hashes": photo_hashes.get(str(p["listing_id"])),
            "text_hash": p.get("advert_text_hash"),
        })
    # One home advertised more than once (two accounts, copied words or photos): publish
    # it once, with the other adverts' ids, so it isn't counted as two homes or two
    # landlords' breaches (street_identity.duplicate_homes).
    dups = duplicate_homes([
        {"id": p["listing_id"], "street": (p.get("street_key"), str(p.get("postcode_outward") or "").upper()),
         "landlord": None if p.get("agent_name") in (None, "", "Unattributed Agent") else p.get("agent_name"),
         "bedrooms": p.get("bedrooms"), "photo_hashes": photo_hashes.get(str(p["listing_id"])),
         "text_hash": p.get("advert_text_hash"), "p": p.get("max_p_joint")}
        for p in properties_list if p.get("street_key")])
    dup_of = {other: kept for kept, others in dups.items() for other in others}
    for p in properties_list:
        if p["listing_id"] in dups:
            p["also_advertised_as"] = dups[p["listing_id"]]
        if p["listing_id"] in dup_of:
            p["duplicate_of"] = dup_of[p["listing_id"]]
    for lets in by_street.values():
        lets[:] = [x for x in lets if x["id"] not in dup_of]
        if len(lets) < 2:
            continue
        groups = street_let_groups(lets)
        for p in properties_list:
            g = groups.get(p["listing_id"])
            if g:
                p["street_lets"] = g

    # Build landlord portfolio summaries (2+ properties in properties_list)
    by_agent: dict[str, list[dict[str, Any]]] = {}
    for p in properties_list:
        if p["agent_name"] and p["agent_name"] != "Unattributed Agent":
            by_agent.setdefault(p["agent_name"], []).append(p)

    landlords_list: list[dict[str, Any]] = []
    for agent, props in by_agent.items():
        if len(props) < 2:
            continue
        lats = [p["lat"] for p in props]
        lngs = [p["lng"] for p in props]
        councils = sorted({p["council"] for p in props if p["council"] != "Unresolved"})
        kinds = sorted({k for p in props for k in p["flag_kinds"]})
        streets = sorted({p["street_key"] for p in props if p["street_key"]})
        strong_cnt = sum(1 for p in props if p["severity"] == "strong")
        max_p = max(p["max_p_joint"] for p in props)
        rent_vals = [p["rent_pcm"] for p in props if p.get("rent_pcm") is not None]
        total_rent = round(sum(rent_vals), 0) if rent_vals else 0
        avg_rent = round(total_rent / len(rent_vals), 0) if rent_vals else 0

        # Dynamic geographic & statistical portfolio metrics
        max_span_km = 0.0
        for i in range(len(props)):
            for j in range(i + 1, len(props)):
                dist = _haversine_km(props[i]["lat"], props[i]["lng"], props[j]["lat"], props[j]["lng"])
                if dist > max_span_km:
                    max_span_km = dist

        beds = [p.get("bedrooms") or 1 for p in props]
        avg_beds = round(sum(beds) / len(beds), 1)
        rent_per_bed = round(total_rent / sum(beds), 0) if sum(beds) > 0 and total_rent else 0
        annual_rent_roll = round(total_rent * 12, 0)

        inflated_cnt = sum(1 for p in props if "room_count_inflation" in p.get("flag_kinds", []))
        room_inflation_pct = round((inflated_cnt / len(props)) * 100, 1)

        shadow_cnt = sum(1 for p in props if "shadow_hmo_indicator" in p.get("flag_kinds", []))
        shadow_hmo_pct = round((shadow_cnt / len(props)) * 100, 1)

        mees_cnt = sum(1 for p in props if "mees_breach" in p.get("flag_kinds", []))
        mees_pct = round((mees_cnt / len(props)) * 100, 1)

        landlords_list.append({
            "agent_name": agent,
            "cluster_id": props[0]["cluster_id"],
            "n_properties": len(props),
            "n_streets": len(streets),
            "n_strong": strong_cnt,
            "councils": councils,
            "is_multi_council": len(councils) >= 2,
            "flag_kinds": kinds,
            "max_p_joint": round(max_p, 4),
            "centroid_lat": round(sum(lats) / len(lats), 6),
            "centroid_lng": round(sum(lngs) / len(lngs), 6),
            "total_rent_pcm": total_rent,
            "avg_rent_pcm": avg_rent,
            "annual_rent_roll": annual_rent_roll,
            "max_span_km": round(max_span_km, 1),
            "avg_bedrooms": avg_beds,
            "rent_per_bed": rent_per_bed,
            "room_inflation_pct": room_inflation_pct,
            "shadow_hmo_pct": shadow_hmo_pct,
            "mees_breach_pct": mees_pct,
            "listing_ids": [p["listing_id"] for p in props],
        })

    landlords_list.sort(key=lambda x: (-x["n_properties"], -x["max_p_joint"]))

    by_cluster: dict[str, list[dict[str, Any]]] = {}
    for p in properties_list:
        by_cluster.setdefault(p["cluster_id"], []).append(p)

    clusters_list: list[dict[str, Any]] = []
    for cid, cprops in by_cluster.items():
        if len(cprops) < 2 and cid not in cluster_meta:
            continue
        meta = cluster_meta.get(cid, {})
        c_councils = sorted(
            {p["council"] for p in cprops if p["council"] != "Unresolved"}
            | {c.strip() for c in str(meta.get("councils") or "").split(",") if c.strip()}
        )
        c_agents = sorted({p["agent_name"] for p in cprops if p["agent_name"] != "Unattributed Agent"})
        canonical = str(meta.get("canonical_name") or (c_agents[0] if c_agents else cid))
        members = str(meta.get("member_names") or "; ".join(c_agents))
        if len(cprops) < 2 and int(meta.get("n_licences") or 0) == 0:
            continue
        clusters_list.append({
            "cluster_id": cid,
            "canonical_name": canonical,
            "member_names": members,
            "councils": ", ".join(c_councils),
            "n_flagged_listings": len(cprops),
            "n_strong_flags": sum(1 for p in cprops if p["severity"] == "strong"),
            "n_licences": int(meta.get("n_licences") or 0),
            "max_p_joint": round(max((p["max_p_joint"] for p in cprops), default=0.0), 4),
        })
    clusters_list.sort(key=lambda x: (-x["n_flagged_listings"], -x["n_strong_flags"], -x["max_p_joint"]))
    clusters_list = clusters_list[:60]

    # Registers & WDTK FOI requests
    reg_df = conn.execute(
        """
        SELECT council,
               max(snapshot_date) AS snapshot_date,
               max_by(n_licences, snapshot_date) AS n_licences
        FROM registers
        GROUP BY council
        ORDER BY council
        """
    ).fetchdf()
    # Which licence schemes each council's loaded register actually lists: a register
    # of HMO licences can't show that a house lacks a selective licence.
    schemes_by_council: dict[str, list[str]] = defaultdict(list)
    scheme_counts_by_council: dict[str, dict[str, int]] = defaultdict(dict)
    for c_, sch_, n_ in conn.execute(
        "SELECT council, lower(scheme), count(*) FROM licences WHERE scheme IS NOT NULL GROUP BY 1, 2"
    ).fetchall():
        schemes_by_council[str(c_)].append(str(sch_))
        scheme_counts_by_council[str(c_)][str(sch_)] = int(n_)
    today = dt.date.today()
    from landlord_radar.register_quality import expected_hmos_for_council, load_expected_hmos, register_quality

    try:
        quality = register_quality(conn)
    except Exception:
        quality = {}
    try:
        expected_hmos_data = load_expected_hmos()
    except Exception:
        expected_hmos_data = {}
    registers_list: list[dict[str, Any]] = []
    for r in reg_df.to_dict("records"):
        snap = r.get("snapshot_date")
        snap_d = snap.date() if hasattr(snap, "date") else snap
        age_d = (today - snap_d).days if isinstance(snap_d, dt.date) else None
        council_name = str(r["council"])
        c_counts = scheme_counts_by_council.get(council_name, {})
        n_lic_total = int(r["n_licences"] or 0)
        n_hmo_lic = (
            sum(cnt for sch, cnt in c_counts.items() if sch != "selective")
            if c_counts
            else n_lic_total
        )
        registers_list.append({
            "council": council_name,
            "snapshot_date": snap_d.isoformat() if isinstance(snap_d, dt.date) else None,
            "n_licences": n_lic_total,
            "n_hmo_licences": n_hmo_lic,
            "age_days": age_d,
            "is_stale": bool(age_d is not None and age_d > REGISTER_MAX_AGE_DAYS),
            "schemes": sorted(schemes_by_council.get(council_name, [])),
            "scheme_counts": c_counts,
            "expected_hmos": expected_hmos_for_council(council_name, expected_hmos_data),
            # Measured completeness of our copy (official count and issue-date gaps) and
            # the newest month the council was issuing at its normal rate.
            "completeness": quality.get(council_name),
        })

    foi_df = load_foi_requests(conn)
    foi_list: list[dict[str, Any]] = []
    for r in foi_df.to_dict("records"):
        foi_list.append({
            "council": str(r["council"]),
            "authority_slug": str(r["authority_slug"]),
            "status": str(r["status"]),
            "wdtk_request_slug": str(r["wdtk_request_slug"] or ""),
            "url": str(r["prefilled_url"] or ""),
        })

    attach_register_extracts(conn, properties_list)
    sources = register_sources()
    for reg in registers_list:
        reg["source_url"] = sources.get(reg["council"])

    total_listings = int(conn.execute("SELECT count(DISTINCT listing_id) FROM listings").fetchone()[0])
    total_licences = int(conn.execute("SELECT count(*) FROM licences").fetchone()[0])
    strong_props = sum(1 for p in properties_list if p["severity"] == "strong")
    multi_breach_props = sum(1 for p in properties_list if p["n_distinct_flag_kinds"] >= 2)
    sv_verified_count = sum(
        1 for r in sv_by_id.values()
        if r.get("has_exterior_photo") and r.get("status") in ("confirmed_match", "refuted_wrong_uprn", "ambiguous_terrace")
    )

    corpus_counts_by_agent: dict[str, int] = {}
    try:
        for ag, cnt in conn.execute(
            "SELECT agent, count(DISTINCT coalesce(street_key, '') || '|' || coalesce(postcode_outward, '')) "
            "FROM listings WHERE agent IS NOT NULL GROUP BY 1"
        ).fetchall():
            if ag:
                corpus_counts_by_agent[str(ag)] = int(cnt)
    except Exception:
        corpus_counts_by_agent = {}

    raw_payload = {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "run_id": base_run,
        "stats": {
            "total_listings_audited": total_listings,
            "total_licences_indexed": total_licences,
            "scrape_coverage": scrape_coverage_by_council(conn, council_resolver),
            "flagged_properties": len(properties_list),
            "strong_breaches": strong_props,
            "multi_breach_properties": multi_breach_props,
            "repeat_landlords": len(landlords_list),
            "sv_verified_count": sv_verified_count,
            "landlord_benchmarks": {
                "total_repeat_landlords": len(landlords_list),
                "total_portfolio_properties": sum(l["n_properties"] for l in landlords_list),
                "total_annual_rro": sum(l["annual_rent_roll"] for l in landlords_list),
                "median_span_km": round(float(statistics.median([l["max_span_km"] for l in landlords_list])), 1) if landlords_list else 3.6,
                "multi_council_pct": round(sum(1 for l in landlords_list if l["is_multi_council"]) / len(landlords_list) * 100, 1) if landlords_list else 30.8,
                "cohort_room_inflation_pct": round(sum(1 for p in properties_list if "room_count_inflation" in p["flag_kinds"]) / len(properties_list) * 100, 1) if properties_list else None,
                "cohort_shadow_hmo_pct": round(sum(1 for p in properties_list if "shadow_hmo_indicator" in p["flag_kinds"]) / len(properties_list) * 100, 1) if properties_list else None,
                "cohort_median_rent_per_bed": round(float(statistics.median([p["rent_pcm"] / p["bedrooms"] for p in properties_list if p.get("rent_pcm") and p.get("bedrooms")])), 0) if properties_list else None,
                "cohort_mean_bedrooms": round(float(statistics.mean([p["bedrooms"] for p in properties_list if p.get("bedrooms")])), 1) if properties_list else 4.5,
            },
        },
        "properties": properties_list,
        "landlords": landlords_list,
        "clusters": clusters_list,
        "registers": registers_list,
        "foi_requests": foi_list,
        "glossary": GLOSSARY_ITEMS,
        "_corpus_counts_by_agent": corpus_counts_by_agent,
    }
    return recalibrate_payload(raw_payload) if calibrate else raw_payload


# ---------------------------------------------------------------------------
# FastHTML CSS & Client-Side Map + Force-Graph Engine
# ---------------------------------------------------------------------------

APP_CSS = """
:root {
  --bg-0: #f4f3ee;
  --bg-1: #ffffff;
  --bg-2: #eceae2;
  --bg-subtle: #f9f8f5;
  --bg-glass: rgba(255, 255, 255, 0.94);
  --border: #d5d2c8;
  --border-strong: #b8b4a8;
  --text-0: #111827;
  --text-1: #374151;
  --text-2: #5b6472;
  --accent: #1d4ed8;
  --accent-soft: #eff6ff;
  --accent-border: #93c5fd;
  --strong: #b91c1c;
  --strong-bg: #fef2f2;
  --strong-border: #fca5a5;
  --review: #b45309;
  --review-bg: #fffbeb;
  --review-border: #fcd34d;
  --confirmed: #047857;
  --confirmed-bg: #ecfdf5;
  --confirmed-border: #6ee7b7;
  --shadow-sm: 0 1px 2px rgba(17, 24, 39, 0.06);
  --shadow-md: 0 4px 12px rgba(17, 24, 39, 0.10);
}
html[data-theme="dark"] {
  --bg-0: #0f141c;
  --bg-1: #161d27;
  --bg-2: #212b38;
  --bg-subtle: #1b2430;
  --bg-glass: rgba(22, 29, 39, 0.94);
  --border: #2e3b4e;
  --border-strong: #43536b;
  --text-0: #f3f4f6;
  --text-1: #d1d5db;
  --text-2: #9ca3af;
  --accent: #60a5fa;
  --accent-soft: rgba(59, 130, 246, 0.14);
  --accent-border: rgba(96, 165, 250, 0.45);
  --strong: #f87171;
  --strong-bg: rgba(185, 28, 28, 0.20);
  --strong-border: rgba(248, 113, 113, 0.45);
  --review: #fbbf24;
  --review-bg: rgba(180, 83, 9, 0.20);
  --review-border: rgba(251, 191, 36, 0.45);
  --confirmed: #34d399;
  --confirmed-bg: rgba(4, 120, 87, 0.20);
  --confirmed-border: rgba(52, 211, 153, 0.45);
  --shadow-sm: 0 1px 3px rgba(0, 0, 0, 0.35);
  --shadow-md: 0 6px 20px rgba(0, 0, 0, 0.45);
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  background: var(--bg-0);
  color: var(--text-0);
  height: 100vh;
  height: 100dvh;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  line-height: 1.45;
  -webkit-font-smoothing: antialiased;
}
/* Top Navigation Bar — Civic / Editorial Masthead */
.topbar {
  min-height: 56px;
  background: var(--bg-1);
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 6px 16px;
  gap: 12px;
  z-index: 1000;
  flex-shrink: 0;
}
.brand {
  display: flex;
  align-items: baseline;
  gap: 10px;
  flex-wrap: wrap;
}
.brand-mark {
  display: inline-block;
  width: 10px;
  height: 10px;
  background: var(--strong);
  border-radius: 2px;
  flex-shrink: 0;
  align-self: center;
}
.brand h1 {
  font-size: 1.02rem;
  font-weight: 800;
  letter-spacing: 0.01em;
  color: var(--text-0);
}
.brand-sub {
  font-size: 0.76rem;
  color: var(--text-2);
  border-left: 1px solid var(--border);
  padding-left: 10px;
}
.kpi-strip {
  display: flex;
  gap: 8px;
  align-items: center;
}
.kpi-pill {
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 3px 9px;
  display: flex;
  flex-direction: column;
  align-items: flex-start;
}
.kpi-val {
  font-size: 0.86rem;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  color: var(--text-0);
}
.kpi-val.danger { color: var(--strong); }
.kpi-val.emerald { color: var(--confirmed); }
.kpi-lbl {
  font-size: 0.63rem;
  color: var(--text-2);
}
.nav-actions {
  display: flex;
  gap: 6px;
  align-items: center;
  flex-wrap: wrap;
}
.btn {
  background: var(--bg-1);
  color: var(--text-0);
  border: 1px solid var(--border-strong);
  border-radius: 4px;
  padding: 6px 11px;
  font-size: 0.76rem;
  font-weight: 600;
  cursor: pointer;
  transition: background 0.12s ease, border-color 0.12s ease;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  text-decoration: none;
  white-space: nowrap;
  line-height: 1.2;
}
.btn:hover {
  background: var(--bg-2);
  border-color: var(--text-1);
}
.btn.active, .btn.primary {
  background: var(--accent);
  border-color: var(--accent);
  color: #ffffff;
}
.btn.primary:hover {
  filter: brightness(0.95);
}
.btn.openrent-btn {
  background: #111827;
  color: #ffffff;
  border-color: #111827;
}
html[data-theme="dark"] .btn.openrent-btn {
  background: #f3f4f6;
  color: #111827;
  border-color: #f3f4f6;
}
.btn-sm {
  padding: 4px 8px;
  font-size: 0.71rem;
}
/* Workspace Layout */
.workspace {
  flex: 1;
  display: grid;
  grid-template-columns: 390px 1fr 400px;
  overflow: hidden;
  position: relative;
  min-height: 0;
}
.panel-left, .panel-right {
  background: var(--bg-1);
  border-right: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  overflow: hidden;
  z-index: 20;
  min-height: 0;
}
.panel-right {
  border-right: none;
  border-left: 1px solid var(--border);
}
.panel-header {
  padding: 10px 12px;
  background: var(--bg-subtle);
  border-bottom: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  gap: 7px;
  flex-shrink: 0;
}
.panel-title-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}
.panel-title {
  font-size: 0.79rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--text-1);
}
.filter-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px;
}
.filter-grid-3 {
  display: grid;
  grid-template-columns: 1fr 1fr 1fr;
  gap: 6px;
}
.input-ctrl, .select-ctrl {
  background: var(--bg-1);
  color: var(--text-0);
  border: 1px solid var(--border-strong);
  border-radius: 4px;
  padding: 6px 8px;
  font-size: 0.76rem;
  width: 100%;
}
.input-ctrl:focus, .select-ctrl:focus {
  outline: 2px solid var(--accent);
  outline-offset: -1px;
}
.rule-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  margin-top: 2px;
}
.chip {
  font-size: 0.69rem;
  font-weight: 600;
  padding: 2px 7px;
  border-radius: 3px;
  cursor: pointer;
  border: 1px solid var(--border);
  background: var(--bg-subtle);
  color: var(--text-1);
  transition: opacity 0.12s ease;
  user-select: none;
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
.chip.off {
  opacity: 0.42;
  text-decoration: line-through;
}
.tag-mees { background: var(--strong-bg); color: var(--strong); border-color: var(--strong-border); }
.tag-rooms { background: var(--review-bg); color: var(--review); border-color: var(--review-border); }
.tag-mandatory { background: #f3e8ff; color: #6b21a8; border-color: #d8b4fe; }
.tag-additional { background: var(--accent-soft); color: var(--accent); border-color: var(--accent-border); }
.tag-selective { background: #fef9c3; color: #854d0e; border-color: #fde047; }
.tag-dss { background: #fce7f3; color: #9d174d; border-color: #f9a8d4; }
.tag-cheap { background: #f0fdfa; color: #115e59; border-color: #99f6e4; }
.tag-shadow { background: #fff1f2; color: #be123c; border-color: #fda4af; }
.tag-method { background: var(--bg-2); color: var(--text-1); border-color: var(--border-strong); }
.tag-sv { background: var(--confirmed-bg); color: var(--confirmed); border-color: var(--confirmed-border); }

html[data-theme="dark"] .tag-mandatory { background: rgba(107, 33, 168, 0.28); color: #e9d5ff; border-color: rgba(216, 180, 254, 0.4); }
html[data-theme="dark"] .tag-selective { background: rgba(133, 77, 14, 0.28); color: #fef08a; border-color: rgba(253, 224, 71, 0.4); }
html[data-theme="dark"] .tag-dss { background: rgba(157, 23, 77, 0.28); color: #fbcfe8; border-color: rgba(249, 168, 212, 0.4); }
html[data-theme="dark"] .tag-cheap { background: rgba(17, 94, 89, 0.28); color: #99f6e4; border-color: rgba(153, 246, 228, 0.4); }
html[data-theme="dark"] .tag-shadow { background: rgba(190, 18, 60, 0.28); color: #fecdd3; border-color: rgba(253, 164, 175, 0.4); }

.scroll-list {
  flex: 1;
  overflow-y: auto;
  padding: 8px 10px;
  display: flex;
  flex-direction: column;
  gap: 7px;
  min-height: 0;
}
.prop-card {
  background: var(--bg-1);
  border: 1px solid var(--border);
  border-left: 4px solid var(--review);
  border-radius: 4px;
  padding: 9px 11px;
  cursor: pointer;
  transition: background 0.12s ease, border-color 0.12s ease;
  box-shadow: var(--shadow-sm);
}
.prop-card.strong { border-left-color: var(--strong); }
.prop-card.sv-confirmed { border-left-color: var(--confirmed); }
.prop-card:hover {
  background: var(--bg-subtle);
  border-color: var(--border-strong);
}
.prop-card.selected {
  background: var(--accent-soft);
  border-color: var(--accent);
}
.card-top {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 8px;
}
.card-addr {
  font-size: 0.85rem;
  font-weight: 700;
  color: var(--text-0);
}
.score-badge {
  font-size: 0.68rem;
  font-weight: 700;
  padding: 2px 6px;
  border-radius: 3px;
  background: var(--review-bg);
  color: var(--review);
  border: 1px solid var(--review-border);
  white-space: nowrap;
}
.score-badge.strong {
  background: var(--strong-bg);
  color: var(--strong);
  border-color: var(--strong-border);
}
.card-meta {
  font-size: 0.74rem;
  color: var(--text-2);
  margin-top: 4px;
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  font-variant-numeric: tabular-nums;
}
.card-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  margin-top: 6px;
}
.card-footer-links {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-top: 7px;
  padding-top: 6px;
  border-top: 1px solid var(--border);
  font-size: 0.72rem;
}
.direct-link {
  color: var(--accent);
  font-weight: 600;
  text-decoration: none;
}
.direct-link:hover {
  text-decoration: underline;
}
/* Center Stage: Map + Force Graph */
.center-stage {
  position: relative;
  display: flex;
  flex-direction: column;
  background: var(--bg-2);
  overflow: hidden;
  min-height: 0;
}
#map-container {
  flex: 1;
  width: 100%;
  height: 100%;
  z-index: 1;
}
#graph-container {
  position: absolute;
  inset: 0;
  background: var(--bg-0);
  z-index: 10;
  display: none;
  flex-direction: column;
}
#graph-container.visible {
  display: flex;
}
#graph-container.fullscreen-expanded {
  position: fixed !important;
  inset: 0 !important;
  z-index: 9999 !important;
  width: 100vw !important;
  height: 100vh !important;
}
#network-canvas {
  flex: 1;
  width: 100%;
  height: 100%;
  cursor: grab;
  touch-action: none;
}
#network-canvas:active { cursor: grabbing; }

.graph-top-bar {
  padding: 8px 12px;
  background: var(--bg-1);
  border-bottom: 1px solid var(--border);
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  z-index: 20;
}
.graph-trend-pills {
  display: flex;
  align-items: center;
  gap: 5px;
  flex-wrap: wrap;
}
.graph-floating-controls {
  position: absolute;
  top: 52px;
  right: 12px;
  z-index: 30;
  display: flex;
  flex-direction: column;
  gap: 5px;
  background: var(--bg-glass);
  border: 1px solid var(--border-strong);
  border-radius: 6px;
  padding: 4px;
  box-shadow: var(--shadow-md);
  backdrop-filter: blur(8px);
}
.graph-ctrl-btn {
  width: 32px;
  height: 32px;
  display: flex;
  align-items: center;
  justify-content: center;
  border-radius: 4px;
  font-size: 0.85rem;
  font-weight: 700;
  cursor: pointer;
  background: var(--bg-0);
  border: 1px solid var(--border);
  color: var(--text-0);
  transition: all 0.15s ease;
}
.graph-ctrl-btn:hover, .graph-ctrl-btn:active {
  background: var(--accent);
  color: #fff;
  border-color: var(--accent);
}
.graph-trend-drawer {
  position: absolute;
  bottom: 12px;
  left: 12px;
  max-width: 480px;
  width: calc(100% - 24px);
  max-height: calc(100% - 24px);
  overflow-y: auto;
  background: var(--bg-glass);
  border: 1px solid var(--border-strong);
  border-radius: 8px;
  padding: 12px 14px;
  box-shadow: var(--shadow-lg);
  backdrop-filter: blur(14px);
  z-index: 550;
  display: none;
}
.graph-trend-drawer.open {
  display: block;
}

/* Portfolio Comparative Benchmark Section */
.benchmark-box {
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 9px 11px;
  margin: 10px 0 8px 0;
}
.benchmark-header {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  margin-bottom: 7px;
  padding-bottom: 5px;
  border-bottom: 1px solid var(--border);
  gap: 8px;
}
.benchmark-title {
  font-size: 0.74rem;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  color: var(--accent);
}
.benchmark-sub {
  font-size: 0.65rem;
  color: var(--text-2);
  white-space: nowrap;
}
.benchmark-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 6px;
}
.benchmark-card {
  background: var(--bg-0);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 6px 8px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.benchmark-card.full-width {
  grid-column: span 2;
}
.benchmark-label {
  font-size: 0.65rem;
  font-weight: 700;
  text-transform: uppercase;
  color: var(--text-2);
}
.benchmark-val-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 6px;
}
.benchmark-val {
  font-size: 0.90rem;
  font-weight: 800;
  color: var(--text-0);
}
.benchmark-diff {
  font-size: 0.65rem;
  font-weight: 700;
  padding: 1px 5px;
  border-radius: 3px;
  white-space: nowrap;
}
.diff-alert {
  background: #fee2e2;
  color: #991b1b;
  border: 1px solid #fca5a5;
}
.diff-warn {
  background: #fef3c7;
  color: #92400e;
  border: 1px solid #fde68a;
}
.diff-neutral {
  background: #e0e7ff;
  color: #3730a3;
  border: 1px solid #c7d2fe;
}
.diff-good {
  background: #dcfce7;
  color: #166534;
  border: 1px solid #bbf7d0;
}
.benchmark-meta {
  font-size: 0.65rem;
  color: var(--text-2);
  line-height: 1.3;
  margin-top: 1px;
}
/* Map Floating Controls & Legend */
.map-overlay-top {
  position: absolute;
  top: 10px;
  left: 10px;
  right: 10px;
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  pointer-events: none;
  z-index: 500;
}
.map-ctrl-box {
  background: var(--bg-glass);
  border: 1px solid var(--border-strong);
  border-radius: 4px;
  padding: 6px 8px;
  pointer-events: auto;
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
  box-shadow: var(--shadow-md);
}
.legend-box {
  position: absolute;
  bottom: 16px;
  left: 10px;
  z-index: 500;
  background: var(--bg-glass);
  border: 1px solid var(--border-strong);
  border-radius: 4px;
  padding: 9px 12px;
  font-size: 0.72rem;
  color: var(--text-1);
  display: flex;
  flex-direction: column;
  gap: 4px;
  max-width: 340px;
  box-shadow: var(--shadow-md);
}
.legend-row {
  display: flex;
  align-items: center;
  gap: 8px;
}
.dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  display: inline-block;
  flex-shrink: 0;
}
.halo-sample {
  width: 14px;
  height: 14px;
  border-radius: 50%;
  background: rgba(185, 28, 28, 0.16);
  border: 1.5px dashed var(--strong);
  display: inline-block;
  flex-shrink: 0;
}
/* Right Panel: Selected Property Record + Landlord Portfolios */
.inspector-card-container {
  display: flex;
  flex-direction: column;
  min-height: 160px;
  height: 58%;
  overflow: hidden;
  border-bottom: 2px solid var(--border-strong);
  background: var(--bg-1);
}
.inspector-box {
  padding: 12px 14px;
  background: var(--bg-1);
  flex: 1;
  overflow-y: auto;
  min-height: 0;
}
.panel-split-divider {
  height: 9px;
  background: var(--bg-2);
  border-top: 1px solid var(--border-strong);
  border-bottom: 1px solid var(--border-strong);
  cursor: row-resize;
  user-select: none;
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 25;
  transition: background 0.15s ease;
  flex-shrink: 0;
}
.panel-split-divider:hover, .panel-split-divider.dragging {
  background: #cbd5e1;
}
.split-drag-handle {
  width: 38px;
  height: 3px;
  border-radius: 2px;
  background: var(--border-strong);
}
.landlord-card-container {
  display: flex;
  flex-direction: column;
  min-height: 140px;
  flex: 1;
  overflow: hidden;
  background: var(--bg-subtle);
  border-top: 2px solid #2563eb;
}
.staleness-card {
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 7px 10px;
  margin-top: 8px;
}
.resolution-how-it-works {
  margin-top: 10px;
}
.resolution-step-card {
  background: var(--bg-0);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 8px 10px;
  margin-bottom: 7px;
  position: relative;
}
.resolution-step-card:last-child {
  margin-bottom: 0;
}
.resolution-step-card.highlight {
  background: rgba(16, 185, 129, 0.05);
  border-color: rgba(16, 185, 129, 0.35);
}
.resolution-step-card.strong-border {
  border-left: 3px solid var(--strong);
}
.resolution-step-card.review-border {
  border-left: 3px solid var(--review);
}
.resolution-step-header {
  display: flex;
  align-items: center;
  gap: 7px;
  margin-bottom: 4px;
}
.resolution-step-badge {
  font-size: 0.65rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  padding: 1px 6px;
  border-radius: 3px;
  background: var(--bg-2);
  color: var(--text-1);
  border: 1px solid var(--border);
  flex-shrink: 0;
}
.resolution-step-title {
  font-size: 0.74rem;
  font-weight: 700;
  color: var(--text-0);
}
.resolution-step-content {
  font-size: 0.71rem;
  color: var(--text-1);
  line-height: 1.45;
}
.refuted-issue-card {
  background: #ecfdf5;
  border: 1px solid #a7f3d0;
  border-left: 3px solid #10b981;
  border-radius: 4px;
  padding: 8px 10px;
  margin-top: 8px;
}
.evasion-risk-card {
  background: var(--bg-1);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 8px 10px;
  margin-top: 8px;
}
.evasion-risk-card.high-risk {
  border-left: 3px solid #be123c;
  background: rgba(190, 18, 60, 0.04);
}
.evasion-risk-card.mod-risk {
  border-left: 3px solid #854d0e;
  background: rgba(133, 77, 14, 0.04);
}
.evasion-risk-card.low-risk {
  border-left: 3px solid var(--border-strong);
}
.street-alt-banner {
  padding: 6px 10px;
  border-radius: 4px;
  font-size: 0.71rem;
  line-height: 1.45;
  margin-top: 6px;
  border: 1px solid var(--border);
}
.street-alt-banner.exempt {
  background: rgba(16, 185, 129, 0.08);
  border-color: rgba(16, 185, 129, 0.4);
  color: #065f46;
}
html[data-theme="dark"] .street-alt-banner.exempt {
  background: rgba(16, 185, 129, 0.16);
  color: #a7f3d0;
}
.street-alt-banner.discounted {
  background: rgba(245, 158, 11, 0.08);
  border-color: rgba(245, 158, 11, 0.4);
  color: #92400e;
}
html[data-theme="dark"] .street-alt-banner.discounted {
  background: rgba(245, 158, 11, 0.16);
  color: #fde68a;
}
.street-alt-banner.strong {
  background: rgba(107, 33, 168, 0.08);
  border-color: rgba(107, 33, 168, 0.4);
  color: #6b21a8;
}
html[data-theme="dark"] .street-alt-banner.strong {
  background: rgba(107, 33, 168, 0.16);
  color: #e9d5ff;
}
/* OpenRent Listing Info Box */
.openrent-infobox {
  background: var(--bg-subtle);
  border: 1px solid var(--border-strong);
  border-radius: 4px;
  padding: 10px 12px;
  margin: 8px 0 10px 0;
}
.openrent-infobox-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
  padding-bottom: 6px;
  border-bottom: 1px solid var(--border);
}
.openrent-kv-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 6px 10px;
  font-size: 0.75rem;
  margin-bottom: 9px;
}
.openrent-kv-item {
  display: flex;
  flex-direction: column;
}
.openrent-kv-lbl {
  font-size: 0.65rem;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  color: var(--text-2);
}
.openrent-kv-val {
  font-weight: 700;
  color: var(--text-0);
  font-variant-numeric: tabular-nums;
}
.openrent-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
/* Plain-English Issue Cards & Collapsible Expandables */
.plain-issue-card {
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-left: 3px solid var(--strong);
  border-radius: 4px;
  padding: 8px 10px;
  margin-bottom: 7px;
}
.plain-issue-card.review {
  border-left-color: var(--review);
}
.plain-issue-title {
  font-size: 0.78rem;
  font-weight: 700;
  color: var(--text-0);
  margin-bottom: 3px;
}
.plain-issue-desc {
  font-size: 0.74rem;
  color: var(--text-1);
  line-height: 1.42;
}
details.expandable-box {
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: 4px;
  margin-top: 8px;
  overflow: hidden;
}
details.expandable-box > summary {
  padding: 7px 10px;
  font-size: 0.75rem;
  font-weight: 700;
  color: var(--text-1);
  cursor: pointer;
  list-style: none;
  display: flex;
  justify-content: space-between;
  align-items: center;
  user-select: none;
  background: var(--bg-2);
}
details.expandable-box > summary::-webkit-details-marker {
  display: none;
}
details.expandable-box > summary::after {
  content: "+ Show details";
  font-size: 0.68rem;
  font-weight: 600;
  color: var(--accent);
}
details.expandable-box[open] > summary::after {
  content: "− Hide details";
}
.expandable-body {
  padding: 9px 10px;
  border-top: 1px solid var(--border);
  font-size: 0.73rem;
  color: var(--text-1);
  background: var(--bg-1);
}
.prob-bars {
  display: grid;
  grid-template-columns: 1fr 1fr 1fr;
  gap: 6px;
  margin: 6px 0 8px 0;
}
.prob-cell {
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 5px 6px;
  text-align: center;
}
.prob-num {
  font-size: 0.86rem;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
  color: var(--text-0);
}
.prob-lbl {
  font-size: 0.63rem;
  color: var(--text-2);
}
.evidence-list {
  list-style: none;
  display: flex;
  flex-direction: column;
  gap: 5px;
  margin-top: 6px;
}
.evidence-list li {
  font-size: 0.72rem;
  color: var(--text-1);
  background: var(--bg-subtle);
  border-left: 2px solid var(--border-strong);
  padding: 5px 8px;
  line-height: 1.4;
}
/* Leaflet Popup Styling */
.leaflet-popup-content-wrapper {
  background: var(--bg-1) !important;
  color: var(--text-0) !important;
  border: 1px solid var(--border-strong);
  border-radius: 5px !important;
  box-shadow: var(--shadow-md) !important;
  padding: 2px;
}
.leaflet-popup-tip {
  background: var(--bg-1) !important;
}
.map-popup-box {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  min-width: 235px;
  max-width: 280px;
}
.map-popup-title {
  font-size: 0.85rem;
  font-weight: 700;
  color: var(--text-0);
  margin-bottom: 3px;
}
.map-popup-meta {
  font-size: 0.73rem;
  color: var(--text-2);
  margin-bottom: 6px;
}
.map-popup-actions {
  display: flex;
  gap: 6px;
  margin-top: 8px;
  padding-top: 7px;
  border-top: 1px solid var(--border);
}
/* Modals (Splash, Glossary, FOI) */
.modal-backdrop {
  position: fixed;
  inset: 0;
  background: rgba(17, 24, 39, 0.62);
  z-index: 2000;
  display: none;
  align-items: center;
  justify-content: center;
  padding: 16px;
}
.modal-backdrop.open { display: flex; }
.modal-card {
  background: var(--bg-1);
  color: var(--text-0);
  border: 1px solid var(--border-strong);
  border-radius: 6px;
  max-width: 820px;
  width: 100%;
  max-height: 90vh;
  max-height: 90dvh;
  overflow-y: auto;
  padding: 22px 24px;
  box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
}
.splash-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 12px;
  margin: 14px 0;
}
.splash-step {
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 12px;
}
.splash-step h3 {
  font-size: 0.84rem;
  color: var(--text-0);
  margin-bottom: 5px;
}
.splash-step p {
  font-size: 0.76rem;
  color: var(--text-1);
  line-height: 1.45;
}
.sv-compare-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
  margin-top: 8px;
}
.sv-img-card {
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: 4px;
  overflow: hidden;
  position: relative;
  cursor: pointer;
  transition: transform 0.12s ease, box-shadow 0.12s ease, border-color 0.12s ease;
}
.sv-img-card:hover {
  transform: translateY(-2px);
  border-color: var(--accent);
  box-shadow: var(--shadow-md);
}
.sv-img-card img {
  width: 100%;
  height: 110px;
  object-fit: cover;
  display: block;
}
.sv-expand-hint {
  position: absolute;
  top: 5px;
  right: 5px;
  background: rgba(17, 24, 39, 0.78);
  color: #ffffff;
  padding: 2px 6px;
  border-radius: 3px;
  font-size: 0.63rem;
  font-weight: 600;
  pointer-events: none;
}
.sv-img-cap {
  font-size: 0.66rem;
  color: var(--text-2);
  padding: 4px 6px;
  display: flex;
  justify-content: space-between;
  align-items: center;
}
/* Leaflet Tooltip High-Contrast Interactive Styling */
.leaflet-tooltip {
  background: var(--bg-1) !important;
  color: var(--text-0) !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: 4px !important;
  padding: 4px 8px !important;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
  font-size: 0.73rem !important;
  font-weight: 600 !important;
  box-shadow: var(--shadow-md) !important;
  pointer-events: auto !important;
  cursor: pointer !important;
  user-select: text !important;
}
.leaflet-tooltip-top:before { border-top-color: var(--border-strong) !important; }
.leaflet-tooltip-bottom:before { border-bottom-color: var(--border-strong) !important; }
.leaflet-tooltip-left:before { border-left-color: var(--border-strong) !important; }
.leaflet-tooltip-right:before { border-right-color: var(--border-strong) !important; }

/* Image Lightbox Modal */
#modal-image-lightbox .modal-card {
  max-width: 960px;
  width: 95%;
  padding: 0;
  overflow: hidden;
}
.lightbox-body {
  padding: 14px;
  display: flex;
  flex-direction: column;
  align-items: center;
  background: #0b0f17;
}
#lightbox-img {
  max-width: 100%;
  max-height: 78vh;
  max-height: 78dvh;
  object-fit: contain;
  display: block;
  border-radius: 4px;
}
#lightbox-caption {
  font-size: 0.78rem;
  color: #cbd5e1;
  margin-top: 10px;
  text-align: center;
  line-height: 1.4;
}
/* Mobile Bottom Tab Bar (Hidden on Desktop) */
.mobile-tabbar {
  display: none;
  background: var(--bg-1);
  border-top: 1px solid var(--border-strong);
  z-index: 1200;
  flex-shrink: 0;
}
.mobile-tab-btn {
  flex: 1;
  background: none;
  border: none;
  border-top: 3px solid transparent;
  padding: 9px 4px;
  font-size: 0.73rem;
  font-weight: 700;
  color: var(--text-2);
  cursor: pointer;
  text-align: center;
  min-height: 46px;
}
.mobile-tab-btn.active {
  color: var(--accent);
  border-top-color: var(--accent);
  background: var(--bg-subtle);
}
/* Mobile Drawer Backdrop & Sticky Action Bar */
.drawer-backdrop {
  display: none;
  position: fixed;
  inset: 0;
  background: rgba(17, 24, 39, 0.45);
  backdrop-filter: blur(4px);
  -webkit-backdrop-filter: blur(4px);
  z-index: 1400;
  opacity: 0;
  transition: opacity 0.25s ease;
  pointer-events: none;
}
.drawer-drag-handle {
  display: none;
}
.mobile-inspector-action-bar {
  display: none;
}
/* Responsive Tablet & Mobile Phone Breakpoints */
@media (max-width: 1180px) {
  .kpi-strip { display: none; }
  .workspace { grid-template-columns: 340px 1fr 340px; }
}
@media (max-width: 900px) {
  .topbar {
    padding: 8px 10px;
    flex-wrap: wrap;
    gap: 6px;
  }
  .brand-sub { display: none; }
  .nav-actions {
    width: 100%;
    overflow-x: auto;
    flex-wrap: nowrap;
    padding-bottom: 2px;
  }
  .workspace {
    display: flex;
    flex-direction: column;
    position: relative;
  }
  .panel-left, .center-stage, .panel-right {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    border: none;
    display: none;
  }
  .workspace[data-mobile-tab="list"] .panel-left {
    display: flex;
  }
  .workspace[data-mobile-tab="map"] .center-stage {
    display: flex;
  }
  .workspace[data-mobile-tab="inspector"] .panel-right {
    display: flex;
  }
  .workspace[data-mobile-tab="inspector"] #landlord-card-container,
  .workspace[data-mobile-tab="inspector"] #right-panel-divider {
    display: none !important;
  }
  .workspace[data-mobile-tab="inspector"] #inspector-card-container {
    display: flex !important;
    height: 100% !important;
    flex: 1 !important;
    border-bottom: none !important;
  }
  .workspace[data-mobile-tab="inspector"] .inspector-box {
    max-height: none;
    flex: 1;
  }
  .workspace[data-mobile-tab="landlords"] .panel-right {
    display: flex;
  }
  .workspace[data-mobile-tab="landlords"] #inspector-card-container,
  .workspace[data-mobile-tab="landlords"] #right-panel-divider {
    display: none !important;
  }
  .workspace[data-mobile-tab="landlords"] #landlord-card-container {
    display: flex !important;
    height: 100% !important;
    flex: 1 !important;
  }
  .mobile-tabbar {
    display: flex;
  }
  .legend-box {
    bottom: 10px;
    left: 8px;
    right: 8px;
    max-width: none;
    font-size: 0.68rem;
    padding: 7px 10px;
  }
  .splash-grid {
    grid-template-columns: 1fr;
  }
  .modal-card {
    padding: 16px;
  }
  .drawer-backdrop.open {
    display: block;
    opacity: 1;
    pointer-events: auto;
  }
  .graph-trend-drawer {
    position: fixed !important;
    bottom: 0 !important;
    left: 0 !important;
    right: 0 !important;
    top: auto !important;
    width: 100% !important;
    max-width: 100% !important;
    max-height: 85vh !important;
    border-radius: 18px 18px 0 0 !important;
    border-left: none !important;
    border-right: none !important;
    border-bottom: none !important;
    border-top: 2px solid var(--accent) !important;
    padding: 8px 16px calc(16px + env(safe-area-inset-bottom, 12px)) 16px !important;
    box-shadow: 0 -8px 30px rgba(0, 0, 0, 0.3) !important;
    transform: translateY(100%);
    transition: transform 0.28s cubic-bezier(0.16, 1, 0.3, 1);
    z-index: 1500 !important;
    display: block !important;
    pointer-events: none;
    visibility: hidden;
  }
  .graph-trend-drawer.open {
    transform: translateY(0);
    pointer-events: auto;
    visibility: visible;
  }
  .drawer-drag-handle {
    display: block;
    width: 44px;
    height: 4px;
    border-radius: 2px;
    background: var(--border-strong);
    margin: 2px auto 10px auto;
    cursor: pointer;
  }
  .mobile-inspector-action-bar {
    display: flex;
    position: sticky;
    bottom: 0;
    left: 0;
    right: 0;
    padding: 8px 10px;
    background: var(--bg-glass);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border-top: 1px solid var(--border-strong);
    gap: 6px;
    z-index: 100;
    box-shadow: 0 -4px 14px rgba(0, 0, 0, 0.1);
    margin-top: 12px;
  }
  .mobile-inspector-action-bar .btn {
    flex: 1;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 8px 6px;
    text-align: center;
    justify-content: center;
    white-space: nowrap;
    border-radius: 4px;
  }
  .workspace[data-mobile-tab="inspector"] .inspector-box {
    padding-bottom: 24px;
  }
}
"""

APP_JS = r"""
(function() {
  const DATA = window.__LANDLORD_RADAR_DATA__ || {properties: [], landlords: [], clusters: [], glossary: [], foi_requests: [], registers: [], stats: {}};
  const GLOSSARY_BY_KEY = {};
  (DATA.glossary || []).forEach(g => { GLOSSARY_BY_KEY[g.key] = g; });

  const PORTFOLIO_SIZE_BY_AGENT = {};
  (DATA.properties || []).forEach(p => {
    if (p.agent_name && p.agent_name !== "Unattributed Agent") {
      PORTFOLIO_SIZE_BY_AGENT[p.agent_name] = (PORTFOLIO_SIZE_BY_AGENT[p.agent_name] || 0) + 1;
    }
  });

  const RULE_META = {
    mees_breach: {
      label: "Cold Home (EPC F/G)",
      plainTitle: "Fails Minimum Energy Standard (EPC Rated F or G)",
      plainDesc: "Rented homes must reach at least Energy Band E. This building's matched Energy Performance Certificate is rated F or G, and no valid exemption was found on the national register.",
      cls: "tag-mees"
    },
    room_count_inflation: {
      label: "Extra Bedrooms vs EPC",
      plainTitle: "More Bedrooms Advertised Than Recorded on Official Energy Certificate",
      plainDesc: "The OpenRent advert lists more bedrooms than the building's official Energy Performance Certificate records as habitable rooms, or the floor area is too small for that many legal bedrooms (6.51 m² minimum).",
      cls: "tag-rooms"
    },
    no_licence_mandatory: {
      label: "Unlicensed HMO (5+ Sharers)",
      plainTitle: "No Mandatory HMO Licence Found on Council Register (5+ People)",
      plainDesc: "Shared homes with 5 or more people from 2+ households must hold a Mandatory HMO Licence. No matching licence was found at this location on the council's register.",
      cls: "tag-mandatory"
    },
    no_licence_additional: {
      label: "Unlicensed HMO (3–4 Sharers)",
      plainTitle: "No Council Additional HMO Licence Found (3–4 People)",
      plainDesc: "This council requires 3–4 person shared homes to hold an Additional HMO Licence. No matching licence was found on the council's register.",
      cls: "tag-additional"
    },
    no_licence_selective: {
      label: "Unlicensed Rental (Selective Area)",
      plainTitle: "No Selective Rental Licence Found in Designated Area",
      plainDesc: "This property sits in a council Selective Licensing zone where all private rentals require a council licence, and no matching licence was found.",
      cls: "tag-selective"
    },
    discriminatory_terms: {
      label: "Refuses Benefits ('No DSS')",
      plainTitle: "Advert Refuses Benefit Claimants ('No DSS' / 'No Universal Credit')",
      plainDesc: "The advert wording turns away people receiving Housing Benefit or Universal Credit. Blanket 'No DSS' exclusions have been ruled unlawful indirect discrimination.",
      cls: "tag-dss"
    },
    undersized_room_indicator: {
      label: "Unusually Cheap Room (<6.51m² Risk)",
      plainTitle: "Room Rent Far Below Local Average (Possible Box Room)",
      plainDesc: "Priced below 55% of the typical room rent in this postcode area, which is a common indicator of a partitioned room smaller than the 6.51 m² legal minimum.",
      cls: "tag-cheap"
    },
    shadow_hmo_indicator: {
      label: "Shadow HMO Evasion",
      plainTitle: "Shadow HMO Evasion Signature (Multi-Factor Model)",
      plainDesc: "Empirical evasion signature combining single-room price distortion (advertised rent covers 1 room rather than whole house), floor area compression (<11m²/bed), missing facade photos, and communal cleaning markers.",
      cls: "tag-shadow"
    }
  };

  const WATCHLIST_KEY = "lr_saved_watchlist_v1";
  let savedSet = new Set();
  try {
    const rawSaved = localStorage.getItem(WATCHLIST_KEY);
    if (rawSaved) {
      JSON.parse(rawSaved).forEach(id => savedSet.add(String(id)));
    }
  } catch (e) {}

  function persistWatchlist() {
    try {
      localStorage.setItem(WATCHLIST_KEY, JSON.stringify(Array.from(savedSet)));
    } catch (e) {}
  }

  let state = {
    search: "",
    council: "ALL",
    severity: "ALL",
    sortBy: "concern",
    onlyMultiLandlord: false,
    showUncertaintyHalos: true,
    showPortfolioArcs: true,
    activeRules: new Set(Object.keys(RULE_META)),
    selectedListingId: null,
    selectedAgent: null,
    viewMode: "map",     // "map" | "graph"
    mobileTab: "list",   // "list" | "map" | "inspector" | "landlords"
    theme: "light"       // "light" | "dark"
  };

  function openrentUrl(p) {
    if (p.url && p.url.startsWith("http")) return p.url;
    const numId = String(p.listing_id || "").replace(/^openrent-/, "");
    return `https://www.openrent.co.uk/${numId}`;
  }

  function plainAddressConfidence(p) {
    const sv = p.sv_verification;
    if (sv && sv.status === "confirmed_match") {
      return {
        badge: `Street View Confirmed (${sv.sv_reverse_address || "Exact Door"})`,
        summary: `Street View camera ray & door check confirmed ${sv.sv_reverse_address || "the exact building"} (${sv.evidence_summary || "matched"}).`,
        cls: "tag-sv"
      };
    }
    if (sv && sv.status === "refuted_wrong_uprn") {
      return {
        badge: `Street View Door Check (${sv.sv_reverse_address || "Neighbour Differs"})`,
        summary: `Street View resolved this pin to ${sv.sv_reverse_address || "the adjacent door"}, showing the cold EPC record belonged to a neighbour on the same street.`,
        cls: "tag-rooms"
      };
    }
    if (sv && sv.sv_reverse_address) {
      return {
        badge: `Street View Door: ${sv.sv_reverse_address}`,
        summary: `Street View camera angle points at ${sv.sv_reverse_address} (${sv.ray_lateral_offset_m != null ? sv.ray_lateral_offset_m + "m offset" : "on street"}).`,
        cls: "tag-sv"
      };
    }
    if (p.uncertainty_radius_m >= 50) {
      return {
        badge: "Street-Level Only",
        summary: "OpenRent only gave a street-level pin here. Exact door number on the street needs checking.",
        cls: "tag-method"
      };
    }
    if (p.has_closer_non_epc_uprn) {
      return {
        badge: `Nearby Building (±${p.uncertainty_radius_m}m)`,
        summary: `Matched to an EPC building near the advert pin, but another building without an EPC sits ${p.closer_uprn_dist_m || "a few "}m closer to the pin.`,
        cls: "tag-rooms"
      };
    }
    if (p.top_p_identity >= 0.90) {
      return {
        badge: `High Address Match (±${p.uncertainty_radius_m}m)`,
        summary: `The advert map pin closely matches the building's official Ordnance Survey point (±${p.uncertainty_radius_m}m).`,
        cls: "tag-sv"
      };
    }
    return {
      badge: `Approximate Pin (±${p.uncertainty_radius_m}m)`,
      summary: `Matched to the closest candidate building within ±${p.uncertainty_radius_m}m of the OpenRent map pin.`,
      cls: "tag-method"
    };
  }

  function plainConcernLevel(p) {
    if (p.severity === "strong") {
      return { label: "High Concern", detail: "Strong Evidence of Breach", isStrong: true };
    }
    return { label: "Needs Review", detail: "Potential Rule Issue", isStrong: false };
  }

  // --- Mobile Tab Switching ---
  const workspaceEl = document.getElementById("main-workspace");
  function setMobileTab(tabName) {
    state.mobileTab = tabName;
    if (workspaceEl) {
      workspaceEl.setAttribute("data-mobile-tab", tabName);
    }
    document.querySelectorAll(".mobile-tab-btn").forEach(btn => {
      btn.classList.toggle("active", btn.getAttribute("data-tab") === tabName);
    });
    if (tabName === "map") {
      setTimeout(() => map.invalidateSize(), 60);
    }
    if (tabName === "landlords" && state.viewMode === "graph") {
      drawGraph();
    }
  }
  window.__setMobileTab = setMobileTab;
  document.querySelectorAll(".mobile-tab-btn").forEach(btn => {
    btn.addEventListener("click", () => setMobileTab(btn.getAttribute("data-tab")));
  });

  // --- 1. Initialize Leaflet Map (Standard OpenStreetMap Only) ---
  const map = L.map("map-container", {
    center: [52.55, -1.15],
    zoom: 6,
    zoomControl: false,
    preferCanvas: true
  });
  L.control.zoom({ position: "bottomright" }).addTo(map);

  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    maxZoom: 19
  }).addTo(map);

  // Editorial Light / Dark Theme Toggle
  const btnTheme = document.getElementById("btn-theme");
  if (btnTheme) {
    btnTheme.addEventListener("click", () => {
      state.theme = state.theme === "light" ? "dark" : "light";
      if (state.theme === "dark") {
        document.documentElement.setAttribute("data-theme", "dark");
        btnTheme.textContent = "Light Theme";
      } else {
        document.documentElement.removeAttribute("data-theme");
        btnTheme.textContent = "Dark Theme";
      }
      drawGraph();
    });
  }

  const haloLayer = L.layerGroup().addTo(map);
  const arcLayer = L.layerGroup().addTo(map);
  const markerLayer = L.layerGroup().addTo(map);
  const markerById = {};

  function filteredProperties() {
    const list = (DATA.properties || []).filter(p => {
      if (state.council !== "ALL" && p.council !== state.council) return false;
      if (state.severity === "strong" && p.severity !== "strong") return false;
      if (state.severity === "sv" && (!p.sv_verification || !p.sv_verification.has_exterior_photo)) return false;
      if (state.severity === "sv_confirmed" && (!p.sv_verification || !p.sv_verification.has_exterior_photo || p.sv_verification.status !== "confirmed_match")) return false;
      if (state.severity === "saved" && !savedSet.has(p.listing_id)) return false;
      if (state.onlyMultiLandlord && state.selectedAgent && p.agent_name !== state.selectedAgent) return false;
      if (state.search) {
        const q = state.search.toLowerCase();
        const svAddr = (p.sv_verification && p.sv_verification.sv_reverse_address) ? p.sv_verification.sv_reverse_address : "";
        const hay = `${p.address} ${p.determined_address || ''} ${p.determined_postcode || ''} ${svAddr} ${p.agent_name} ${p.council} ${p.postcode_outward} ${p.listing_id}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      if (p.flag_kinds && p.flag_kinds.length > 0) {
        const anyMatch = p.flag_kinds.some(k => state.activeRules.has(k));
        if (!anyMatch) return false;
      }
      return true;
    });

    list.sort((a, b) => {
      if (state.sortBy === "address_match") {
        const svA = (a.sv_verification && a.sv_verification.status === "confirmed_match") ? 1 : 0;
        const svB = (b.sv_verification && b.sv_verification.status === "confirmed_match") ? 1 : 0;
        if (svB !== svA) return svB - svA;
        return (a.uncertainty_radius_m || 99) - (b.uncertainty_radius_m || 99);
      }
      if (state.sortBy === "rent_desc") {
        return (b.rent_pcm || 0) - (a.rent_pcm || 0);
      }
      if (state.sortBy === "rent_asc") {
        return (a.rent_pcm || 99999) - (b.rent_pcm || 99999);
      }
      if (state.sortBy === "bedrooms_desc") {
        return (b.bedrooms || 0) - (a.bedrooms || 0);
      }
      if (state.sortBy === "portfolio_desc") {
        const pA = PORTFOLIO_SIZE_BY_AGENT[a.agent_name] || 1;
        const pB = PORTFOLIO_SIZE_BY_AGENT[b.agent_name] || 1;
        if (pB !== pA) return pB - pA;
        return b.max_p_joint - a.max_p_joint;
      }
      const sA = a.severity === "strong" ? 1 : 0;
      const sB = b.severity === "strong" ? 1 : 0;
      if (sB !== sA) return sB - sA;
      return b.max_p_joint - a.max_p_joint;
    });

    return list;
  }

  function renderRuleChips() {
    const container = document.getElementById("rule-chips");
    container.innerHTML = "";
    Object.entries(RULE_META).forEach(([key, meta]) => {
      const span = document.createElement("span");
      const active = state.activeRules.has(key);
      span.className = `chip ${meta.cls} ${active ? "" : "off"}`;
      span.textContent = meta.label;
      span.title = "Click to filter by this issue; double-click for plain-English guide";
      span.addEventListener("click", () => {
        if (state.activeRules.has(key) && state.activeRules.size > 1) {
          state.activeRules.delete(key);
        } else if (!state.activeRules.has(key)) {
          state.activeRules.add(key);
        } else {
          Object.keys(RULE_META).forEach(k => state.activeRules.add(k));
        }
        renderRuleChips();
        refreshAll();
      });
      span.addEventListener("dblclick", (e) => {
        e.stopPropagation();
        openGlossaryModal(key);
      });
      container.appendChild(span);
    });
  }

  function drawPortfolioArcs(propsForAgent) {
    arcLayer.clearLayers();
    if (!state.showPortfolioArcs || !propsForAgent || propsForAgent.length < 2) return;

    const agentName = propsForAgent[0].agent_name || "Landlord";
    const n = propsForAgent.length;

    if (n === 2) {
      const p1 = propsForAgent[0];
      const p2 = propsForAgent[1];
      L.polyline([[p1.lat, p1.lng], [p2.lat, p2.lng]], {
        color: "#2563eb",
        weight: 2.5,
        opacity: 0.85
      }).bindTooltip(`Landlord Link: ${agentName} (2 properties)`, { sticky: true }).addTo(arcLayer);
      return;
    }

    if (n === 3) {
      for (let i = 0; i < 3; i++) {
        const p1 = propsForAgent[i];
        const p2 = propsForAgent[(i + 1) % 3];
        L.polyline([[p1.lat, p1.lng], [p2.lat, p2.lng]], {
          color: "#2563eb",
          weight: 2.5,
          opacity: 0.85
        }).bindTooltip(`Landlord Link: ${agentName} (${n} properties)`, { sticky: true }).addTo(arcLayer);
      }
      return;
    }

    // Connect properties directly using Minimum Spanning Tree (MST) straight lines
    const inTree = new Array(n).fill(false);
    const minDist = new Array(n).fill(Infinity);
    const parent = new Array(n).fill(-1);

    minDist[0] = 0;
    for (let count = 0; count < n; count++) {
      let u = -1;
      for (let i = 0; i < n; i++) {
        if (!inTree[i] && (u === -1 || minDist[i] < minDist[u])) {
          u = i;
        }
      }
      if (u === -1 || minDist[u] === Infinity) break;
      inTree[u] = true;
      if (parent[u] !== -1) {
        const p1 = propsForAgent[parent[u]];
        const p2 = propsForAgent[u];
        L.polyline([[p1.lat, p1.lng], [p2.lat, p2.lng]], {
          color: "#2563eb",
          weight: 2.5,
          opacity: 0.85
        }).bindTooltip(`Landlord Link: ${agentName} (${n} properties)`, { sticky: true }).addTo(arcLayer);
      }
      for (let v = 0; v < n; v++) {
        if (!inTree[v]) {
          const dist = Math.hypot(propsForAgent[u].lat - propsForAgent[v].lat, propsForAgent[u].lng - propsForAgent[v].lng);
          if (dist < minDist[v]) {
            minDist[v] = dist;
            parent[v] = u;
          }
        }
      }
    }
  }

  function buildMapPopupHtml(p) {
    const concern = plainConcernLevel(p);
    const addrConf = plainAddressConfidence(p);
    const url = openrentUrl(p);
    const issueLabels = (p.flag_kinds || []).map(k => (RULE_META[k] ? RULE_META[k].label : k)).join(" · ");
    const rentStr = p.rent_pcm ? `£${p.rent_pcm}/mo` : "Rent N/A";
    const bedStr = p.bedrooms ? `${p.bedrooms} bed` : "? bed";
    const dispAddr = p.determined_address || p.address;
    const dispPc = p.determined_postcode || p.postcode_outward || "";

    return `
      <div class="map-popup-box">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:6px;">
          <div class="map-popup-title">${dispAddr}</div>
          <span class="score-badge ${concern.isStrong ? "strong" : ""}">${concern.label}</span>
        </div>
        ${dispAddr !== p.address ? `<div style="font-size:0.68rem;color:var(--text-2);margin-top:1px;">Advert: "${p.address}"</div>` : ''}
        <div class="map-popup-meta">
          ${dispPc ? `Postcode: <strong style="color:var(--text-0);">${dispPc}</strong> · ` : ""}<strong>${rentStr}</strong> · ${bedStr} · ${p.council}<br/>
          Landlord/Agent: <strong>${p.agent_name}</strong>
        </div>
        <div style="font-size:0.72rem;margin-bottom:5px;">
          <strong>Flagged Issues:</strong> ${issueLabels || "Flagged for review"}
        </div>
        <div style="font-size:0.69rem;color:var(--text-2);display:flex;justify-content:space-between;align-items:center;gap:4px;flex-wrap:wrap;">
          <span><strong>Location Match:</strong> ${addrConf.badge}</span>
          <a class="direct-link" href="${p.epc_url}" target="_blank" rel="noopener" style="font-size:0.70rem;" title="${p.epc_link_text || ''}">${p.epc_btn_text || 'Official EPC ↗'}</a>
        </div>
        <div class="map-popup-actions">
          <a class="btn btn-sm openrent-btn" href="${url}" target="_blank" rel="noopener">OpenRent ↗</a>
          <button class="btn btn-sm primary" type="button" onclick="window.__inspectFromPopup('${p.listing_id}')">Full Record</button>
          <button class="btn btn-sm" type="button" onclick="window.__openReportModal('${p.listing_id}')">Draft Report</button>
        </div>
      </div>
    `;
  }

  function renderMapAndList() {
    const props = filteredProperties();
    const countText = `${props.length} propert${props.length === 1 ? "y" : "ies"}`;
    document.getElementById("filtered-count").textContent = countText;
    const mobCountEl = document.getElementById("mobile-list-count");
    if (mobCountEl) mobCountEl.textContent = props.length;

    haloLayer.clearLayers();
    markerLayer.clearLayers();
    Object.keys(markerById).forEach(k => delete markerById[k]);

    const listEl = document.getElementById("property-list");
    listEl.innerHTML = "";

    props.forEach(p => {
      const isStrong = p.severity === "strong";
      const isSvConfirmed = p.sv_verification && p.sv_verification.has_exterior_photo && p.sv_verification.status === "confirmed_match";
      const isSelected = p.listing_id === state.selectedListingId || (state.selectedAgent && p.agent_name === state.selectedAgent);
      const concern = plainConcernLevel(p);
      const addrConf = plainAddressConfidence(p);

      const pinColor = isSvConfirmed ? "#047857" : (isStrong ? "#b91c1c" : "#b45309");

      if (state.showUncertaintyHalos && (isSelected || map.getZoom() >= 13 || isStrong || isSvConfirmed)) {
        const haloColor = isSvConfirmed ? "#047857" : (p.has_closer_non_epc_uprn ? "#b91c1c" : "#b45309");
        const haloCircle = L.circle([p.lat, p.lng], {
          radius: p.uncertainty_radius_m || 22,
          color: haloColor,
          weight: isSelected ? 2.2 : 1.2,
          dashArray: isSvConfirmed ? null : "4, 4",
          fillColor: haloColor,
          fillOpacity: isSelected ? 0.24 : 0.12
        });
        haloCircle.bindTooltip(`Address Pin Uncertainty: ±${p.uncertainty_radius_m || 22}m (${addrConf.badge}) — Click to inspect`, { sticky: true, opacity: 0.95 });
        haloCircle.on("click", function(e) {
          L.DomEvent.stopPropagation(e);
          this.openTooltip();
          selectProperty(p.listing_id, false, false);
        });
        haloCircle.addTo(haloLayer);

        if (p.sv_verification && p.sv_verification.has_exterior_photo && p.sv_verification.sv_lat && p.sv_verification.sv_heading != null) {
          const svLat = p.sv_verification.sv_lat;
          const svLng = p.sv_verification.sv_lng;
          const hdgRad = (p.sv_verification.sv_heading * Math.PI) / 180.0;
          const rayLenDeg = 0.00022;
          const endLat = svLat + Math.cos(hdgRad) * rayLenDeg;
          const endLng = svLng + (Math.sin(hdgRad) * rayLenDeg) / Math.cos((svLat * Math.PI) / 180.0);
          const rayLine = L.polyline([[svLat, svLng], [endLat, endLng]], {
            color: "#047857",
            weight: 3,
            opacity: 0.9
          });
          rayLine.bindTooltip(`Street View Camera Angle (${Math.round(p.sv_verification.sv_heading)}° → ${p.sv_verification.sv_reverse_address || "Target"}) — Click to inspect`, { sticky: true, opacity: 0.95 });
          rayLine.on("click", function(e) {
            L.DomEvent.stopPropagation(e);
            this.openTooltip();
            selectProperty(p.listing_id, false, false);
          });
          rayLine.addTo(haloLayer);
        }
      }

      const marker = L.circleMarker([p.lat, p.lng], {
        radius: isSelected ? 8.5 : (isStrong ? 6.5 : 5.5),
        color: isSelected ? "#111827" : "#ffffff",
        fillColor: pinColor,
        fillOpacity: 0.92,
        weight: isSelected ? 2.5 : 1.4
      });
      marker.bindTooltip(`${p.determined_address || p.address} [${p.determined_postcode || p.postcode_outward || ''}] (${concern.label})`, { direction: "top", offset: [0, -6], opacity: 0.95 });
      marker.bindPopup(buildMapPopupHtml(p), { maxWidth: 300 });
      marker.on("click", function(e) {
        selectProperty(p.listing_id, false, false);
        this.openPopup();
      });
      marker.addTo(markerLayer);
      markerById[p.listing_id] = marker;
    });

    props.slice(0, 180).forEach(p => {
      const card = document.createElement("div");
      const isStrong = p.severity === "strong";
      const isSvConfirmed = p.sv_verification && p.sv_verification.has_exterior_photo && p.sv_verification.status === "confirmed_match";
      const isSaved = savedSet.has(p.listing_id);
      const concern = plainConcernLevel(p);
      const addrConf = plainAddressConfidence(p);
      const url = openrentUrl(p);
      const portfolioCount = PORTFOLIO_SIZE_BY_AGENT[p.agent_name] || 1;

      card.className = `prop-card ${isStrong ? "strong" : ""} ${isSvConfirmed ? "sv-confirmed" : ""} ${p.listing_id === state.selectedListingId ? "selected" : ""}`;

      const tagsHtml = (p.flag_kinds || []).map(k => {
        const m = RULE_META[k] || { label: k, cls: "tag-method" };
        return `<span class="chip ${m.cls}" data-rule="${k}">${m.label}</span>`;
      }).join("");

      const addrBadgeHtml = `<span class="chip ${addrConf.cls}">${addrConf.badge}</span>`;

      let streetAltBadgeHtml = "";
      if (p.street_alternative_status === "exempt_sv_confirmed") {
        streetAltBadgeHtml = `<span class="chip tag-sv" title="Exact door verified via Street View; exempt from street alternative ambiguity discount">SV Confirmed</span>`;
      } else if (p.street_alternative_status === "weaker_match" || p.street_alternative_status === "discounted_alternative_exists") {
        streetAltBadgeHtml = `<span class="chip tag-review" title="${p.street_alternative_note || ''}">Weaker Match (Street Alt)</span>`;
      } else if (p.street_alternative_status === "stronger_match" || p.street_alternative_status === "strong_no_alternatives") {
        streetAltBadgeHtml = `<span class="chip tag-mandatory" title="${p.street_alternative_note || ''}">Stronger Match (Worth Follow-Up)</span>`;
      }

      const isExactDoor = p.determined_postcode_type === "exact_door";
      const pc = p.determined_postcode || p.postcode_outward || "";
      const pcBadge = pc ? `<span class="chip" style="font-size:0.67rem;padding:1px 5px;font-weight:700;background:var(--bg-1);border:1px solid var(--border);color:var(--text-1);" title="${isExactDoor ? 'Postcode verified from confirmed door address' : 'Street postal district'}">📍 ${pc}</span>` : "";
      const displayTitle = (p.determined_address && p.determined_address !== p.address)
        ? `${p.determined_address}`
        : `${p.address}`;
      const subAdvert = (p.determined_address && p.determined_address !== p.address)
        ? `<div style="font-size:0.68rem;color:var(--text-2);margin-top:-2px;margin-bottom:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">Advert: "${p.address}"</div>`
        : "";

      card.innerHTML = `
        <div class="card-top">
          <div class="card-addr" style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
            <span>${displayTitle}</span>
            ${pcBadge}
          </div>
          <div style="display:flex;align-items:center;gap:4px;">
            <button type="button" class="btn btn-sm ${isSaved ? "active" : ""}" style="padding:1px 6px;font-size:0.68rem;" title="Save to shortlist" onclick="event.stopPropagation();window.__toggleWatchlist('${p.listing_id}')">${isSaved ? "★ Saved" : "☆ Save"}</button>
            <span class="score-badge ${concern.isStrong ? "strong" : ""}">${concern.label}</span>
          </div>
        </div>
        ${subAdvert}
        <div class="card-meta">
          <span><strong>${p.rent_pcm ? "£" + p.rent_pcm + "/mo" : "Rent N/A"}</strong></span>
          <span>${p.bedrooms ? p.bedrooms + " bedrooms" : "Room let"}</span>
          <span>${p.council}</span>
          <span>Postcode: <strong>${pc || 'N/A'}</strong></span>
          <span>Landlord: <strong>${p.agent_name}</strong>${portfolioCount > 1 ? ` (${portfolioCount} listings)` : ""}</span>
        </div>
        <div class="card-tags">${tagsHtml}${addrBadgeHtml}${streetAltBadgeHtml}</div>
        <div class="card-footer-links">
          <a class="direct-link" href="${url}" target="_blank" rel="noopener" onclick="event.stopPropagation();">View on OpenRent ↗</a>
          <a class="direct-link" href="${p.epc_url}" target="_blank" rel="noopener" onclick="event.stopPropagation();" title="${p.epc_link_text || ''}">${p.epc_btn_text || 'Official EPC ↗'}</a>
          <span style="color:var(--text-2);font-size:0.69rem;">Click card for details →</span>
        </div>
      `;
      card.addEventListener("click", () => {
        const isMobile = window.innerWidth <= 900;
        selectProperty(p.listing_id, !isMobile, isMobile);
      });
      listEl.appendChild(card);
    });

    if (state.selectedAgent) {
      const agentProps = (DATA.properties || []).filter(p => p.agent_name === state.selectedAgent);
      drawPortfolioArcs(agentProps);
    }
  }

  window.__toggleWatchlist = function(listingId) {
    if (savedSet.has(listingId)) {
      savedSet.delete(listingId);
    } else {
      savedSet.add(listingId);
    }
    persistWatchlist();
    renderMapAndList();
    if (state.selectedListingId === listingId) {
      const p = (DATA.properties || []).find(x => x.listing_id === listingId);
      if (p) renderInspector(p);
    }
  };

  function updateUrlParams(listingId, agentName) {
    try {
      const url = new URL(window.location.href);
      if (listingId) url.searchParams.set("listing", listingId);
      else url.searchParams.delete("listing");
      if (agentName && agentName !== "Unattributed Agent") url.searchParams.set("landlord", agentName);
      else url.searchParams.delete("landlord");
      window.history.replaceState({}, "", url.toString());
    } catch (e) {}
  }

  function selectProperty(listingId, flyTo, switchToInspectorOnMobile) {
    state.selectedListingId = listingId;
    const p = (DATA.properties || []).find(x => x.listing_id === listingId);
    if (!p) return;
    state.selectedAgent = p.agent_name !== "Unattributed Agent" ? p.agent_name : null;
    updateUrlParams(p.listing_id, state.selectedAgent);

    if (flyTo && state.viewMode === "map") {
      map.flyTo([p.lat, p.lng], Math.max(map.getZoom(), 16), { duration: 0.65 });
      setTimeout(() => {
        if (markerById[p.listing_id]) markerById[p.listing_id].openPopup();
      }, 450);
    }
    renderInspector(p);
    renderMapAndList();
    if (state.viewMode === "graph") {
      focusGraphNode(p.cluster_id || `agent:${p.agent_name}`);
    }
    if (switchToInspectorOnMobile && window.innerWidth <= 900) {
      setMobileTab("inspector");
    }
  }

  window.__inspectFromPopup = function(listingId) {
    selectProperty(listingId, false, true);
    if (window.innerWidth <= 900) {
      setMobileTab("inspector");
    }
  };

  window.__showOnMap = function(listingId) {
    const p = (DATA.properties || []).find(x => x.listing_id === listingId);
    if (!p) return;
    if (window.innerWidth <= 900) {
      setMobileTab("map");
    }
    setTimeout(() => {
      map.flyTo([p.lat, p.lng], 17, { duration: 0.6 });
      if (markerById[p.listing_id]) markerById[p.listing_id].openPopup();
    }, 100);
  };

  function selectLandlord(agentName, switchMobile) {
    state.selectedAgent = agentName;
    const agentProps = (DATA.properties || []).filter(p => p.agent_name === agentName);
    const landlordObj = (DATA.landlords || []).find(l => l.agent_name === agentName);
    if (landlordObj) {
      showLandlordTrendDrawer(landlordObj);
    }
    if (agentProps.length > 0) {
      state.selectedListingId = agentProps[0].listing_id;
      updateUrlParams(state.selectedListingId, agentName);
      renderInspector(agentProps[0]);
      if (state.viewMode === "map") {
        const bounds = L.latLngBounds(agentProps.map(p => [p.lat, p.lng]));
        map.flyToBounds(bounds.pad(0.28), { duration: 0.75, maxZoom: 15 });
      }
    }
    renderMapAndList();
    renderLandlordLeaderboard();
    if (switchMobile && window.innerWidth <= 900) {
      setMobileTab("map");
    }
  }

  // Plain-English Renter & Council Check Guide tailored to the property's flags
  function buildActionChecklistHtml(p) {
    const steps = [];
    const kinds = new Set(p.flag_kinds || []);
    if (kinds.has("no_licence_mandatory") || kinds.has("no_licence_additional") || kinds.has("no_licence_selective")) {
      steps.push(
        `<li><strong>Check the Council Licence:</strong> Ask the landlord or agent for the HMO/Selective licence number, or verify with <strong>${p.council}</strong> Private Sector Housing. Renting an unlicensed property that requires a licence lets tenants claim back up to 24 months' rent via a Rent Repayment Order.</li>`
      );
    }
    if (kinds.has("mees_breach")) {
      const pc = p.determined_postcode || p.target_postcode || p.postcode_outward || "";
      steps.push(
        `<li><strong>Request the Energy Performance Certificate (EPC):</strong> Landlords must provide a valid EPC free of charge. If the property is rated Band F or G without a registered exemption on the <a href="https://www.view-energy-efficiency-exemptions.service.gov.uk/" target="_blank" rel="noopener" style="color:var(--accent);text-decoration:underline;font-weight:600;">GOV.UK PRS Exemptions Register ↗</a>${pc ? ` (search using determined check postcode: <strong>${pc}</strong>)` : ""}, it cannot legally be let.</li>`
      );
    }
    if (kinds.has("room_count_inflation") || kinds.has("undersized_room_indicator")) {
      steps.push(
        `<li><strong>Check Bedroom Sizes & Fire Safety:</strong> Compare the number of bedrooms advertised (${p.bedrooms || "?"}) against the official EPC room count, and check that every single adult bedroom has at least <strong>6.51 m²</strong> of floor area with proper fire doors and escape routes.</li>`
      );
    }
    if (kinds.has("discriminatory_terms")) {
      steps.push(
        `<li><strong>Save Advert Evidence ('No DSS'):</strong> Keep a copy or screenshot of the OpenRent listing wording. Blanket refusals to rent to benefit recipients have been ruled unlawful indirect discrimination under the Equality Act 2010.</li>`
      );
    }
    if (p.has_closer_non_epc_uprn || p.uncertainty_radius_m >= 35) {
      steps.push(
        `<li><strong>Confirm the Exact Door Number First:</strong> Because OpenRent hides door numbers publicly, confirm the exact house number on the street before submitting a formal council report.</li>`
      );
    }
    return steps.join("");
  }

  // Statutory 12-Month Rent Repayment Order (RRO) Calculator Box
  function buildRroCalculatorHtml(p) {
    const kinds = new Set(p.flag_kinds || []);
    const isUnlicensed = kinds.has("no_licence_mandatory") || kinds.has("no_licence_additional") || kinds.has("no_licence_selective");
    if (!isUnlicensed || !p.rent_pcm) return "";
    const monthly = Math.round(Number(p.rent_pcm));
    const max24Mo = (monthly * 24).toLocaleString("en-GB");
    const schemeName = kinds.has("no_licence_mandatory")
      ? "Mandatory HMO Licence (5+ sharers)"
      : (kinds.has("no_licence_additional") ? "Additional HMO Licence (3–4 sharers)" : "Selective Rental Licence");
    return `
      <div style="margin-top:8px;padding:8px 10px;background:var(--accent-soft);border:1px solid var(--accent-border);border-radius:4px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
          <span style="font-size:0.74rem;font-weight:700;color:var(--accent);">Rent Repayment Order (RRO) Estimate</span>
          <span style="font-size:0.82rem;font-weight:800;color:var(--text-0);">Up to £${max24Mo} (24 months' rent)</span>
        </div>
        <div style="font-size:0.71rem;color:var(--text-1);margin-top:3px;line-height:1.4;">
          If this property requires a <strong>${schemeName}</strong> and is being let unlicensed, tenants can apply to the First-tier Tribunal (Housing &amp; Planning Act 2016 s.40, as amended by the Renters' Rights Act 2025) to reclaim up to 24 months' rent (£${monthly.toLocaleString("en-GB")}/mo × 24).
        </div>
      </div>
    `;
  }

  // Formal Council Enforcement & Renter Inquiry Report Generator
  function generateCouncilReportText(p) {
    const url = openrentUrl(p);
    const addrConf = plainAddressConfidence(p);
    const sv = p.sv_verification;
    const resolvedDoor = (sv && sv.sv_reverse_address) ? sv.sv_reverse_address : null;
    const dispDoor = p.determined_address || resolvedDoor || p.address;
    const dispPc = p.determined_postcode || p.target_postcode || p.postcode_outward || p.council;
    const isExactDoor = p.determined_postcode_type === "exact_door";
    const issuesLines = (p.flag_kinds || []).map(k => {
      const m = RULE_META[k];
      const g = GLOSSARY_BY_KEY[k];
      return `  - ${m ? m.plainTitle : k}${g && g.statute ? ` (${g.statute})` : ""}`;
    }).join("\n");
    const evLines = (p.evidence || []).map(e => `  * ${e}`).join("\n");
    const svLine = sv
      ? `Street View Verification: Status=${sv.status} | Door=${sv.sv_reverse_address || "N/A"} | Offset=${sv.ray_lateral_offset_m != null ? sv.ray_lateral_offset_m + "m" : "N/A"} | ${sv.evidence_summary || ""}`
      : `Location Pin Confidence: ${addrConf.badge} (${addrConf.summary})`;

    return [
      `To: Private Sector Housing / HMO Licensing Enforcement Team — ${p.council} Council`,
      `Subject: Request for Compliance / Licensing Review — ${dispDoor} (${dispPc})`,
      ``,
      `Dear Private Sector Housing Team,`,
      ``,
      `I am writing to share public-register compliance findings regarding a rental property currently or recently advertised on OpenRent within ${p.council}:`,
      ``,
      `1. PROPERTY & ADVERT SUMMARY`,
      `   - Advertised Location on OpenRent: ${p.address}`,
      `   - Determined Address: ${dispDoor}`,
      `   - Determined Postcode: ${dispPc} (${isExactDoor ? 'Confirmed Door Match' : 'Street Outward District'})`,
      `   - OpenRent Listing URL: ${url} (ID: ${p.listing_id})`,
      `   - Advertised Rent & Size: ${p.rent_pcm ? "£" + p.rent_pcm + "/month" : "Not stated"} | ${p.bedrooms ? p.bedrooms + " bedrooms" : "Room let"}`,
      `   - Advertised Landlord / Agent Name: ${p.agent_name}`,
      `   - Coordinates: ${p.lat}, ${p.lng}`,
      ``,
      `2. POTENTIAL HOUSING COMPLIANCE ISSUES IDENTIFIED`,
      issuesLines || `  - Flagged for statutory compliance review`,
      ``,
      `3. MATCHED PUBLIC REGISTER & EPC EVIDENCE`,
      `   - Matched Official EPC Address: ${p.epc_address || 'None'}`,
      `   - Matched EPC Postcode: ${p.epc_postcode || dispPc}`,
      `   - Official GOV.UK EPC Link: ${p.epc_url} (${p.epc_link_text || 'Official Certificate'})`,
      evLines,
      `   - ${svLine}`,
      ``,
      `Please could your team cross-check whether this property holds the required licence or valid Energy Performance Certificate exemption, and inspect if appropriate.`,
      ``,
      `Kind regards,`
    ].join("\n");
  }

  window.__openReportModal = function(listingId) {
    const p = (DATA.properties || []).find(x => x.listing_id === listingId);
    if (!p) return;
    const modal = document.getElementById("modal-report");
    const titleEl = document.getElementById("report-modal-title");
    const textareaEl = document.getElementById("report-modal-textarea");
    const mailtoEl = document.getElementById("btn-report-mailto");
    const reportText = generateCouncilReportText(p);

    if (titleEl) titleEl.textContent = `Draft Council Enforcement Report — ${p.address} (${p.council})`;
    if (textareaEl) textareaEl.value = reportText;
    if (mailtoEl) {
      const subj = encodeURIComponent(`Private Sector Housing Compliance Check: ${p.address} (${p.listing_id})`);
      const body = encodeURIComponent(reportText);
      mailtoEl.href = `mailto:?subject=${subj}&body=${body}`;
    }
    if (modal) modal.classList.add("open");
  };

  window.__copyCaseSummary = function(listingId, btnEl) {
    const p = (DATA.properties || []).find(x => x.listing_id === listingId);
    if (!p) return;
    const text = generateCouncilReportText(p);
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(() => {
        const orig = btnEl.textContent;
        btnEl.textContent = "Copied Summary ✓";
        setTimeout(() => { btnEl.textContent = orig; }, 2000);
      });
    }
  };

  window.__copyShareLink = function(listingId, btnEl) {
    const p = (DATA.properties || []).find(x => x.listing_id === listingId);
    if (!p) return;
    updateUrlParams(p.listing_id, p.agent_name);
    const shareUrl = window.location.href;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(shareUrl).then(() => {
        const orig = btnEl.textContent;
        btnEl.textContent = "Link Copied ✓";
        setTimeout(() => { btnEl.textContent = orig; }, 2000);
      });
    }
  };

  function renderInspector(p) {
    const box = document.getElementById("inspector-content");
    const sibs = (DATA.properties || []).filter(x => x.agent_name === p.agent_name && p.agent_name !== "Unattributed Agent");
    const concern = plainConcernLevel(p);
    const addrConf = plainAddressConfidence(p);
    const url = openrentUrl(p);
    const numId = String(p.listing_id || "").replace(/^openrent-/, "");
    const isSaved = savedSet.has(p.listing_id);
    const sv = p.sv_verification;
    const resolvedDoor = (sv && sv.sv_reverse_address) ? sv.sv_reverse_address : null;
    const dispDoor = p.determined_address || resolvedDoor || p.address;
    const isDoorDiff = dispDoor !== p.address;
    const isExactDoor = p.determined_postcode_type === "exact_door";
    const checkPostcode = p.determined_postcode || p.target_postcode || p.postcode_outward || "";

    // 1. Council Register Staleness Gauge
    let stalenessHtml = "";
    if (p.register_snapshot_date) {
      const ageDays = p.register_age_days != null ? p.register_age_days : 0;
      let badgeCls = "tag-sv";
      let badgeLabel = `Current (${ageDays}d old)`;
      let caveatText = `Licensing register snapshot for ${p.council} was captured on <strong>${p.register_snapshot_date}</strong> (${ageDays} days ago). Absence of a licence on this snapshot is confirmed.`;
      if (ageDays > 30 && ageDays <= 90) {
        badgeCls = "tag-review";
        badgeLabel = `Aging Snapshot (${ageDays}d old)`;
        caveatText = `<strong>Caveat:</strong> Council register snapshot is ${ageDays} days old (${p.register_snapshot_date}). Absence of a licence is provisional—a licence could have been applied for or granted recently.`;
      } else if (ageDays > 90) {
        badgeCls = "tag-stale";
        badgeLabel = `Stale Register (${ageDays}d old)`;
        caveatText = `<strong>Warning:</strong> Council register is ${ageDays} days old (${p.register_snapshot_date}). Licences issued since then are not captured; treat missing status as provisional.`;
      }
      stalenessHtml = `
        <div class="staleness-card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
            <span style="font-size:0.73rem;font-weight:700;color:var(--text-1);text-transform:uppercase;letter-spacing:0.02em;">Council Register Staleness</span>
            <span class="chip ${badgeCls}" style="font-weight:700;">${badgeLabel}</span>
          </div>
          <div style="font-size:0.71rem;color:var(--text-1);margin-top:4px;line-height:1.45;">${caveatText}</div>
        </div>
      `;
    } else {
      stalenessHtml = `
        <div class="staleness-card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
            <span style="font-size:0.73rem;font-weight:700;color:var(--text-1);text-transform:uppercase;letter-spacing:0.02em;">Council Register Status</span>
            <span class="chip tag-method" style="font-weight:700;">FOI Pending</span>
          </div>
          <div style="font-size:0.71rem;color:var(--text-1);margin-top:4px;line-height:1.45;">No public register snapshot available for ${p.council} yet. An automated FOI request is queued.</div>
        </div>
      `;
    }

    const epcAddrDisp = p.epc_address || (resolvedDoor ? resolvedDoor + ", " + checkPostcode : (checkPostcode ? "Properties in " + checkPostcode : "Official Register"));

    // 3. Active Issues Breakdown
    const activeIssuesHtml = (p.flag_kinds || []).map(k => {
      const m = RULE_META[k] || {
        label: k,
        plainTitle: k,
        plainDesc: "Flagged for compliance review.",
        cls: "tag-method"
      };
      const g = GLOSSARY_BY_KEY[k] || {};
      const epcBadge = (k === "mees_breach")
        ? `
          <div style="margin-top:6px;display:flex;flex-wrap:wrap;gap:8px;">
            <a class="direct-link" href="${p.epc_url}" target="_blank" rel="noopener" style="font-size:0.73rem;font-weight:700;">
              ${p.epc_link_text || `View Official GOV.UK Energy Performance Certificate (${checkPostcode}) ↗`}
            </a>
            <a class="direct-link" href="https://www.view-energy-efficiency-exemptions.service.gov.uk/" target="_blank" rel="noopener" style="font-size:0.73rem;font-weight:700;color:var(--text-1);">
              Search Official GOV.UK PRS Exemptions Register ↗ <span style="font-size:0.69rem;opacity:0.9;font-weight:600;">(Postcode: ${checkPostcode})</span>
            </a>
          </div>
          ${checkPostcode ? `<div style="font-size:0.68rem;color:var(--text-2);margin-top:4px;">Determined check postcode: <strong>${checkPostcode}</strong> (${isExactDoor ? 'exact door match' : 'street district'}) — enter this postcode on the search register.</div>` : ""}
        `
        : (k === "room_count_inflation")
        ? `
          <div style="margin-top:6px;">
            <a class="direct-link" href="${p.epc_url}" target="_blank" rel="noopener" style="font-size:0.73rem;font-weight:700;">
              ${p.epc_link_text || `View Official GOV.UK Energy Performance Certificate (${checkPostcode}) ↗`}
            </a>
          </div>
          ${checkPostcode ? `<div style="font-size:0.68rem;color:var(--text-2);margin-top:4px;">Official certificate recorded room count &amp; floor area for postcode <strong>${checkPostcode}</strong>.</div>` : ""}
        `
        : "";

      return `
        <div class="plain-issue-card ${concern.isStrong ? "" : "review"}">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:6px;">
            <div class="plain-issue-title">${m.plainTitle}</div>
            <button type="button" class="btn btn-sm" onclick="window.__openGlossary('${k}')">Rule Guide</button>
          </div>
          <div class="plain-issue-desc">${m.plainDesc}</div>
          ${epcBadge}
          ${g.statute ? `<div style="font-size:0.68rem;color:var(--text-2);margin-top:4px;">Legal reference: ${g.statute}</div>` : ""}
        </div>
      `;
    }).join("");

    // Refuted flags are suppressed from action view: only show issues needing action
    let refutedHtml = "";

    let svDetailsBlock = "";
    if (p.sv_verification && p.sv_verification.has_exterior_photo) {
      const sv = p.sv_verification;
      const svAddr = sv.sv_reverse_address || sv.sv_address || "Target Building";
      const rayOff = sv.ray_lateral_offset_m != null ? sv.ray_lateral_offset_m : sv.ray_dist_m;
      const svSum = sv.evidence_summary || sv.summary || "";
      const cards = [];
      if (sv.openrent_img_rel) {
        cards.push(`
          <div class="sv-img-card" onclick="window.__openImageLightbox('${sv.openrent_img_rel}', 'OpenRent Advert Photo', 'Advert exterior photo matched by visual inspection and computer vision.')" style="cursor:zoom-in;" title="Click to enlarge image">
            <img src="${sv.openrent_img_rel}" alt="OpenRent Exterior"/>
            <div class="sv-img-cap">OpenRent Advert Photo <span style="opacity:0.75;font-size:0.8rem;">⤢</span></div>
          </div>
        `);
      }
      if (sv.sv_target_img_rel) {
        cards.push(`
          <div class="sv-img-card" onclick="window.__openImageLightbox('${sv.sv_target_img_rel}', 'Street View Target (${svAddr})', 'Google Street View frontage at target door coordinates.')" style="cursor:zoom-in;" title="Click to enlarge image">
            <img src="${sv.sv_target_img_rel}" alt="Street View Target"/>
            <div class="sv-img-cap">Street View (${svAddr}) <span style="opacity:0.75;font-size:0.8rem;">⤢</span></div>
          </div>
        `);
      }
      if (sv.sv_contrast_img_rel) {
        cards.push(`
          <div class="sv-img-card" onclick="window.__openImageLightbox('${sv.sv_contrast_img_rel}', 'Neighbour Control (${sv.contrast_address || "Same Street"})', 'Down-street contrasting house used as negative baseline to confirm address specificity.')" style="cursor:zoom-in;" title="Click to enlarge image">
            <img src="${sv.sv_contrast_img_rel}" alt="Street View Contrast"/>
            <div class="sv-img-cap">Neighbour Control (${sv.contrast_address || "Same Street"}) <span style="opacity:0.75;font-size:0.8rem;">⤢</span></div>
          </div>
        `);
      }
      const imgsHtml = cards.length ? `<div class="sv-compare-grid">${cards.join("")}</div>` : "";
      svDetailsBlock = `
        <details class="expandable-box" open>
          <summary>Street View Frontage Verification (${sv.status.replace(/_/g, " ")})</summary>
          <div class="expandable-body">
            <div style="margin-bottom:5px;">
              <strong>Street View Target Frontage:</strong> ${svAddr}<br/>
              <strong>Camera Line-of-Sight Offset:</strong> ${rayOff != null ? rayOff + "m from building" : "N/A"} ·
              <strong>Frontage Match Score:</strong> ${sv.target_similarity != null ? (sv.target_similarity * 100).toFixed(0) + "%" : "N/A"}
              ${sv.contrast_margin != null ? ` (Margin vs neighbour down street: ${(sv.contrast_margin >= 0 ? "+" : "") + (sv.contrast_margin * 100).toFixed(1)}%)` : ""}
            </div>
            <div style="color:var(--text-1);font-size:0.72rem;background:var(--bg-subtle);padding:5px 7px;border-radius:4px;border:1px solid var(--border);">${svSum}</div>
            ${imgsHtml}
          </div>
        </details>
      `;
    } else {
      svDetailsBlock = `
        <details class="expandable-box">
          <summary>Street View Check: Unavailable (Interior Photos Only on Advert)</summary>
          <div class="expandable-body">
            <div style="font-size:0.75rem;color:var(--text-1);line-height:1.45;">
              A visual Street View frontage comparison cannot be performed for this property because the landlord uploaded interior photos only (bedrooms, kitchen, living room) to the advert.
            </div>
            <div style="margin-top:5px;font-size:0.71rem;color:var(--text-2);background:var(--bg-subtle);padding:5px 7px;border-radius:4px;border:1px solid var(--border);">
              <strong>How this is determined:</strong> The Hugging Face multi-modal vision model (CLIP zero-shot classifier) inspects every photo in the OpenRent advert gallery. If no exterior facade photo is present, Street View image matching is skipped to prevent invalid comparisons.
            </div>
          </div>
        </details>
      `;
    }

    const evItems = (p.evidence || []).map(e => {
      let linked = e;
      if (/epc/i.test(e) && p.epc_url) {
        linked = `${e} &nbsp;<a href="${p.epc_url}" target="_blank" rel="noopener" style="color:var(--accent);text-decoration:underline;font-weight:600;">[Official Certificate (${checkPostcode}) ↗]</a>`;
      }
      if (/exemption|mees/i.test(e)) {
        const pcStr = checkPostcode ? ` (Postcode: ${checkPostcode})` : "";
        linked = `${linked} &nbsp;<a href="https://www.view-energy-efficiency-exemptions.service.gov.uk/" target="_blank" rel="noopener" style="color:var(--accent);text-decoration:underline;font-weight:600;">[Search PRS Exemptions Register${pcStr} ↗]</a>`;
      }
      return `<li>${linked}</li>`;
    }).join("");
    const actionStepsHtml = buildActionChecklistHtml(p);
    const rroBoxHtml = buildRroCalculatorHtml(p);

    let evasionHtml = "";
    if (p.evasion_score != null && p.evasion_score > 0) {
      const isHigh = p.evasion_score >= 50;
      const isMod = p.evasion_score >= 25 && p.evasion_score < 50;
      const riskCls = isHigh ? "high-risk" : (isMod ? "mod-risk" : "low-risk");
      const tagCls = isHigh ? "tag-shadow" : (isMod ? "tag-selective" : "tag-method");
      const sigList = (p.evasion_signals || []).map(s => `<li style="margin-bottom:2px;">${s}</li>`).join("");
      evasionHtml = `
        <div class="evasion-risk-card ${riskCls}">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
            <span style="font-size:0.73rem;font-weight:700;color:var(--text-1);text-transform:uppercase;letter-spacing:0.02em;">
              Shadow HMO Evasion Index
            </span>
            <span class="chip ${tagCls}" style="font-weight:700;">
              ${p.evasion_score}/100 · ${p.evasion_level} Risk
            </span>
          </div>
          <div style="font-size:0.71rem;color:var(--text-1);margin-top:5px;line-height:1.45;">
            ${sigList ? `<ul style="margin:2px 0 0 16px;padding:0;">${sigList}</ul>` : "No individual evasion indicators triggered."}
          </div>
          <div style="font-size:0.68rem;color:var(--text-2);margin-top:4px;">
            Empirical evasion model detecting hidden room-by-room HMOs using rent distortion, floor compression (&lt;11m²/bed), interior-only galleries, and cleaner amenities.
          </div>
        </div>
      `;
    }

    let streetAltBannerHtml = "";
    if (p.street_alternative_status === "exempt_sv_confirmed") {
      streetAltBannerHtml = `
        <div class="street-alt-banner exempt" style="margin-top:8px;">
          <strong>Street View Verified:</strong> ${p.street_alternative_note}
        </div>
      `;
    } else if (p.street_alternative_status === "weaker_match" || p.street_alternative_status === "discounted_alternative_exists") {
      streetAltBannerHtml = `
        <div class="street-alt-banner discounted" style="margin-top:8px;">
          <strong>Potential False Positive Hedging:</strong> ${p.street_alternative_note}
        </div>
      `;
    } else if (p.street_alternative_status === "stronger_match" || p.street_alternative_status === "strong_no_alternatives") {
      streetAltBannerHtml = `
        <div class="street-alt-banner strong" style="margin-top:8px;">
          <strong>Priority Follow-Up Confirmed:</strong> ${p.street_alternative_note}
        </div>
      `;
    }

    const howItWasWorkedOutHtml = `
      <details class="expandable-box resolution-how-it-works" open>
        <summary style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
          <span>🔍 How This Was Worked Out: Address Resolution &amp; Technical &amp; Legal Evidence</span>
          <span class="chip ${addrConf.cls}" style="font-weight:700;">${addrConf.badge} (±${p.uncertainty_radius_m}m)</span>
        </summary>
        <div class="expandable-body" style="padding-top:10px;">
          <div style="font-size:0.72rem;color:var(--text-2);margin-bottom:8px;line-height:1.45;">
            Step-by-step audit of how Landlord Radar mapped the property, matched public registers, and verified street alternatives to hedge against false accusations:
          </div>

          <!-- Step 1: Advert Input Address -->
          <div class="resolution-step-card">
            <div class="resolution-step-header">
              <span class="resolution-step-badge">Step 1</span>
              <span class="resolution-step-title">Advert Input Address &amp; Door Omission</span>
            </div>
            <div class="resolution-step-content">
              Advertised by landlord on OpenRent as <strong>"${p.address}"</strong>.
              ${isDoorDiff
                ? `<div style="margin-top:2px;color:var(--text-2);">The listing omitted a door number, providing only the street name and postal district.</div>`
                : `<div style="margin-top:2px;color:var(--text-2);">The listing text specified or was linked to a specific building door.</div>`}
            </div>
          </div>

          <!-- Step 2: Geospatial Mapping & Radius -->
          <div class="resolution-step-card">
            <div class="resolution-step-header">
              <span class="resolution-step-badge">Step 2</span>
              <span class="resolution-step-title">Geospatial Mapping &amp; Search Radius</span>
            </div>
            <div class="resolution-step-content">
              Map pin placed at coordinates <code>${p.lat}, ${p.lng}</code> in postal district <strong>${p.postcode_outward || p.council}</strong> (enforcement area: <strong>${p.council}</strong>).
              Spatial building search radius is set to <strong>±${p.uncertainty_radius_m}m</strong>.
              ${p.has_closer_non_epc_uprn
                ? `<div style="margin-top:3px;color:var(--review);font-weight:600;">⚠️ Spatial Caveat: A closer, non-EPC-linked building UPRN exists ${p.closer_uprn_dist_m != null ? p.closer_uprn_dist_m + 'm' : 'nearby'} from the pin.</div>`
                : `<div style="margin-top:2px;color:var(--text-2);">No conflicting closer non-EPC buildings detected within immediate pin proximity.</div>`}
            </div>
          </div>

          <!-- Step 3: Street View Verification -->
          <div class="resolution-step-card ${sv && sv.has_exterior_photo ? 'highlight' : ''}">
            <div class="resolution-step-header">
              <span class="resolution-step-badge" ${sv && sv.has_exterior_photo ? 'style="background:#047857;color:#fff;border-color:#047857;"' : ''}>Step 3</span>
              <span class="resolution-step-title">Street View &amp; Computer Vision Verification (${sv ? sv.status.replace(/_/g, " ") : "Not Captured"})</span>
            </div>
            <div class="resolution-step-content">
              ${sv && sv.has_exterior_photo ? `
                Google Street View camera raycasting located building at <strong>${sv.sv_reverse_address || ("Door " + sv.inferred_door_number)}</strong> (Google panorama <code>${sv.panoid ? sv.panoid.slice(0, 10) + '…' : 'cached'}</code>).<br/>
                ${sv.ray_confirmed_uprn ? `Camera raycast hit confirmed building UPRN <code>${sv.ray_confirmed_uprn}</code> (lateral offset ${sv.ray_lateral_offset_m != null ? sv.ray_lateral_offset_m + 'm' : '0m'}).<br/>` : ''}
                ${sv.target_similarity != null ? `Multi-modal frontage similarity match: <strong>${(sv.target_similarity * 100).toFixed(0)}%</strong>.` : ''}
                ${sv.contrast_address ? ` Contrasting down-street neighbour control: <strong>${sv.contrast_address}</strong> (margin ${(sv.contrast_margin >= 0 ? '+' : '') + (sv.contrast_margin * 100).toFixed(1)}%).` : ''}
              ` : (sv && !sv.has_exterior_photo ? `
                Multi-modal vision model (CLIP zero-shot classifier) inspected all advert photos and determined only interior photos (bedrooms, kitchen, bathroom) were provided. Exterior Street View comparison was bypassed to avoid false facade matches.
              ` : `
                Automated Street View verification is pending or spatial matching relied on building polygon centroids.
              `)}
            </div>
          </div>

          <!-- Step 4: Official EPC & Register Match -->
          <div class="resolution-step-card">
            <div class="resolution-step-header">
              <span class="resolution-step-badge">Step 4</span>
              <span class="resolution-step-title">Official EPC Certificate &amp; Public Register Match (${p.epc_match_label || (p.epc_match_rank >= 2 ? "Door Match" : "Street Level")})</span>
            </div>
            <div class="resolution-step-content">
              Matched to <strong>${epcAddrDisp}</strong>
              ${checkPostcode ? ` · Determined Postcode: <strong style="color:var(--text-0);">${checkPostcode}</strong> (${isExactDoor ? 'Door Verified' : 'Street District'})` : ''}
              ${p.epc_current_band ? ` · <span class="chip tag-sv" style="padding:0 5px;font-weight:700;">Band ${p.epc_current_band}</span>` : ' · No EPC record found'}
              <div style="margin-top:5px;display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                <a class="direct-link" href="${p.epc_url}" target="_blank" rel="noopener" style="font-size:0.72rem;font-weight:700;">
                  [${p.epc_link_text || `Official GOV.UK Certificate (${checkPostcode}) ↗`}]
                </a>
                ${p.epc_search_url ? `<a class="direct-link" href="${p.epc_search_url}" target="_blank" rel="noopener" style="font-size:0.71rem;">[Search All Postcode EPCs ↗]</a>` : ''}
              </div>
            </div>
          </div>

          <!-- Step 5: Street-Level Candidate Disambiguation -->
          <div class="resolution-step-card ${p.street_alternative_status === 'stronger_match' ? 'strong-border' : (p.street_alternative_status === 'weaker_match' ? 'review-border' : '')}">
            <div class="resolution-step-header">
              <span class="resolution-step-badge">Step 5</span>
              <span class="resolution-step-title">Street-Level Alternative Checking (False Positive Hedging)</span>
            </div>
            <div class="resolution-step-content">
              ${p.street_alternative_note || `Every building on ${p.street_key || 'this street'} was evaluated against all flagged criteria to test whether an omitted door number could cause a false accusation.`}
            </div>
          </div>

          <!-- Step 6: Mathematical Confidence & Audit Log -->
          <div class="resolution-step-card highlight">
            <div class="resolution-step-header">
              <span class="resolution-step-badge">Step 6</span>
              <span class="resolution-step-title">Mathematical Confidence &amp; Scoring Audit Log</span>
            </div>
            <div class="resolution-step-content">
              <div style="font-size:0.70rem;color:var(--text-2);margin-bottom:6px;">
                Two-factor Bayesian model separating address identity probability from statutory breach probability:
              </div>
              <div class="prob-bars">
                <div class="prob-cell">
                  <div class="prob-num">${(p.top_p_identity * 100).toFixed(0)}%</div>
                  <div class="prob-lbl">Address Match (p_identity, ±${p.uncertainty_radius_m}m)</div>
                </div>
                <div class="prob-cell">
                  <div class="prob-num">${(p.top_p_breach * 100).toFixed(0)}%</div>
                  <div class="prob-lbl">Rule Breach (p_breach)</div>
                </div>
                <div class="prob-cell">
                  <div class="prob-num" style="color:var(--strong);">${(p.max_p_joint * 100).toFixed(1)}%</div>
                  <div class="prob-lbl">Combined Score (p_joint)</div>
                </div>
              </div>
              <div style="margin-top:6px;font-size:0.69rem;color:var(--text-2);line-height:1.4;">
                <strong>Confidence Summary:</strong> ${addrConf.summary}
              </div>
              <div style="font-weight:700;margin-top:8px;margin-bottom:4px;font-size:0.71rem;">Pipeline Audit Log:</div>
              <ul class="evidence-list" style="margin-top:2px;">${evItems}</ul>
              <div style="margin-top:6px;font-size:0.68rem;color:var(--text-2);">
                Coordinates: ${p.lat}, ${p.lng} · Cluster ID: <code>${p.cluster_id}</code> · Flag tokens: <code>${p.reasons_raw}</code>
              </div>
            </div>
          </div>
        </div>
      </details>
    `;

    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;">
        <div>
          <h3 style="font-size:0.98rem;font-weight:800;color:var(--text-0);">
            ${dispDoor}${isDoorDiff ? ` <span style="font-size:0.78rem;font-weight:500;color:var(--text-2);">(${p.address})</span>` : ''}
          </h3>
          <div style="font-size:0.74rem;color:var(--text-2);margin-top:3px;display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
            <span>Determined Postcode: <strong style="color:var(--text-0);background:var(--bg-1);padding:1px 6px;border-radius:3px;border:1px solid var(--border);">${checkPostcode}</strong></span>
            <span class="chip ${isExactDoor ? 'tag-sv' : 'tag-method'}" style="padding:0 5px;font-size:0.67rem;">${isExactDoor ? 'Door Verified' : 'Street District'}</span>
            <span>·</span>
            <span>${p.council}</span>
            <span>·</span>
            <span class="chip ${addrConf.cls}" style="padding:1px 6px;">${addrConf.badge}</span>
          </div>
        </div>
        <div style="display:flex;align-items:center;gap:5px;">
          <button type="button" class="btn btn-sm ${isSaved ? "active" : ""}" onclick="window.__toggleWatchlist('${p.listing_id}')">${isSaved ? "★ Saved" : "☆ Save"}</button>
          <span class="score-badge ${concern.isStrong ? "strong" : ""}">${concern.label}</span>
        </div>
      </div>

      <!-- Dedicated OpenRent Listing Info Box -->
      <div class="openrent-infobox">
        <div class="openrent-infobox-header">
          <span style="font-size:0.74rem;font-weight:700;text-transform:uppercase;letter-spacing:0.03em;color:var(--text-1);">
            OpenRent Listing #${numId}
          </span>
          <a class="direct-link" href="${url}" target="_blank" rel="noopener" style="font-size:0.75rem;">
            openrent.co.uk/${numId} ↗
          </a>
        </div>
        <div class="openrent-kv-grid">
          <div class="openrent-kv-item">
            <span class="openrent-kv-lbl">Determined Location &amp; Postcode</span>
            <span class="openrent-kv-val">
              <strong>${p.determined_address || p.address}</strong>
              ${checkPostcode ? `<span class="chip tag-sv" style="margin-left:4px;font-weight:700;">${checkPostcode}</span>` : ""}
              <span style="font-size:0.67rem;color:var(--text-2);display:block;margin-top:2px;">
                ${isExactDoor ? 'Confirmed Door Address &amp; Postcode' : 'Street District Estimated Postcode'}
              </span>
            </span>
          </div>
          <div class="openrent-kv-item">
            <span class="openrent-kv-lbl">Advertised Rent</span>
            <span class="openrent-kv-val">${p.rent_pcm ? "£" + p.rent_pcm + " / month" : "Not stated"}</span>
          </div>
          <div class="openrent-kv-item">
            <span class="openrent-kv-lbl">Advertised Bedrooms</span>
            <span class="openrent-kv-val">${p.bedrooms ? p.bedrooms + " bedrooms" : "Room let"}</span>
          </div>
          <div class="openrent-kv-item">
            <span class="openrent-kv-lbl">Landlord / Agent on Advert</span>
            <span class="openrent-kv-val" style="color:var(--accent);cursor:pointer;text-decoration:underline;" onclick="window.__selectLandlord('${p.agent_name.replace(/'/g, "\\'")}')">
              ${p.agent_name} (${sibs.length} flagged)
            </span>
          </div>
          <div class="openrent-kv-item">
            <span class="openrent-kv-lbl">Local Council Register</span>
            <span class="openrent-kv-val">${p.council}${p.register_snapshot_date ? ` (${p.register_snapshot_date})` : " (FOI pending)"}</span>
          </div>
          <div class="openrent-kv-item">
            <span class="openrent-kv-lbl">Energy Rating (EPC)</span>
            <span class="openrent-kv-val">
              ${p.epc_current_band ? `<span class="chip tag-sv" style="padding:1px 5px;font-weight:700;">Band ${p.epc_current_band}</span>` : '<span class="chip tag-review" style="padding:1px 5px;">No Door EPC</span>'}
              <a href="${p.epc_url}" target="_blank" rel="noopener" style="font-size:0.72rem;margin-left:4px;color:var(--accent);text-decoration:underline;" title="${p.epc_link_text || ''}">
                ${p.epc_match_rank >= 2 ? `Official Certificate (${checkPostcode}) ↗` : `Search Postcode "${checkPostcode}" ↗`}
              </a>
            </span>
          </div>
        </div>
        <div class="openrent-actions">
          <a class="btn openrent-btn btn-sm" href="${url}" target="_blank" rel="noopener">View Live Advert on OpenRent ↗</a>
          <button class="btn primary btn-sm" type="button" onclick="window.__openReportModal('${p.listing_id}')">Draft Council Report</button>
          <a class="btn btn-sm" href="${p.epc_url}" target="_blank" rel="noopener" title="${p.epc_link_text || ''}">
            ${p.epc_btn_text || `Official EPC (${checkPostcode}) ↗`}
          </a>
          ${(p.flag_kinds || []).includes("mees_breach") ? `<a class="btn btn-sm" href="https://www.view-energy-efficiency-exemptions.service.gov.uk/" target="_blank" rel="noopener" title="Search the PRS Exemptions Register with postcode ${checkPostcode}">Exemptions Register (${checkPostcode}) ↗</a>` : ""}
          <a class="btn btn-sm" href="${p.streetview_url}" target="_blank" rel="noopener">Google Street View ↗</a>
          <button class="btn btn-sm" type="button" onclick="window.__showOnMap('${p.listing_id}')">Locate on Map</button>
          <button class="btn btn-sm" type="button" onclick="window.__copyShareLink('${p.listing_id}', this)">Share Link</button>
        </div>
      </div>

      ${stalenessHtml}

      ${rroBoxHtml}

      ${evasionHtml}

      ${streetAltBannerHtml}

      <!-- Statutory Concerns: Active Violations & Refuted Imputations -->
      <div style="margin-top:8px;">
        <div style="font-size:0.75rem;font-weight:700;text-transform:uppercase;letter-spacing:0.03em;color:var(--text-2);margin-bottom:6px;">
          Statutory Compliance Breakdown
        </div>
        ${activeIssuesHtml || '<div style="font-size:0.73rem;color:var(--text-2);padding:6px 8px;background:var(--bg-subtle);border:1px solid var(--border);border-radius:4px;">No active statutory violations recorded.</div>'}
        ${refutedHtml}
      </div>

      <!-- Expandable 1: What Renters & Councils Can Do -->
      <details class="expandable-box" open>
        <summary>What Renters &amp; Council Officers Can Check</summary>
        <div class="expandable-body">
          <ul class="evidence-list" style="margin-top:0;">${actionStepsHtml}</ul>
        </div>
      </details>

      ${svDetailsBlock}

      <!-- Bottom Section: Broken-Down "How This Was Worked Out" Explanation -->
      ${howItWasWorkedOutHtml}

      <!-- Sticky Mobile Quick Action Bar (Visible only on mobile) -->
      <div class="mobile-inspector-action-bar">
        <a class="btn btn-primary" href="${url}" target="_blank" rel="noopener">OpenRent ↗</a>
        <a class="btn btn-secondary" href="${p.epc_url}" target="_blank" rel="noopener" title="${p.epc_link_text || ''}">${p.epc_btn_text || 'Official EPC ↗'}</a>
        <button type="button" class="btn btn-sm" onclick="__copyShareLink('${p.listing_id}', this)">🔗 Share</button>
        <button type="button" class="btn btn-sm" onclick="window.__openReportModal('${p.listing_id}')">📋 Report</button>
      </div>
    `;
  }

  function renderLandlordLeaderboard() {
    const el = document.getElementById("landlord-list");
    el.innerHTML = "";
    (DATA.landlords || []).slice(0, 40).forEach(l => {
      const row = document.createElement("div");
      row.className = `prop-card ${l.n_strong > 0 ? "strong" : ""} ${state.selectedAgent === l.agent_name ? "selected" : ""}`;
      row.innerHTML = `
        <div class="card-top">
          <div class="card-addr">${l.agent_name}</div>
          <span class="score-badge ${l.n_strong > 0 ? "strong" : ""}">${l.n_properties} flagged homes</span>
        </div>
        <div class="card-meta">
          <span>Councils: <strong>${l.councils.join(", ") || "Multi-area"}</strong></span>
          <span>${l.max_span_km ? `${l.max_span_km} km span` : `${l.n_streets} streets`}</span>
          <span>${l.total_rent_pcm ? `£${l.total_rent_pcm.toLocaleString()}/mo` : ''}</span>
        </div>
        <div style="font-size:0.68rem;color:var(--text-2);margin-top:4px;display:flex;gap:4px;flex-wrap:wrap;align-items:center;">
          ${l.room_inflation_pct > 0 ? `<span class="chip" style="font-size:0.63rem;background:#fef3c7;color:#92400e;padding:1px 4px;border:1px solid #fde68a;">${l.room_inflation_pct}% Inflated</span>` : ''}
          ${l.shadow_hmo_pct > 0 ? `<span class="chip" style="font-size:0.63rem;background:#fee2e2;color:#991b1b;padding:1px 4px;border:1px solid #fca5a5;">${l.shadow_hmo_pct}% Shadow HMO</span>` : ''}
          ${l.is_multi_council ? `<span class="chip" style="font-size:0.63rem;background:#e0e7ff;color:#3730a3;padding:1px 4px;border:1px solid #c7d2fe;">${l.councils.length} Boroughs</span>` : ''}
          <span style="font-size:0.63rem;color:var(--accent);font-weight:600;margin-left:auto;">Benchmark 📊 →</span>
        </div>
      `;
      row.addEventListener("click", () => selectLandlord(l.agent_name, true));
      el.appendChild(row);
    });
  }

  // Improvement #2: Export Filtered CSV
  const btnExportCsv = document.getElementById("btn-export-csv");
  if (btnExportCsv) {
    btnExportCsv.addEventListener("click", () => {
      const props = filteredProperties();
      const headers = [
        "listing_id", "advert_address", "determined_address", "determined_postcode", "council", "rent_pcm", "bedrooms",
        "agent_name", "concern_level", "flag_kinds", "uncertainty_radius_m",
        "p_identity", "p_breach", "p_joint", "openrent_url", "epc_url", "evidence"
      ];
      const esc = v => `"${String(v == null ? "" : v).replace(/"/g, '""')}"`;
      const rows = props.map(p => [
        p.listing_id,
        p.address,
        p.determined_address || p.address,
        p.determined_postcode || p.postcode_outward || "",
        p.council,
        p.rent_pcm || "",
        p.bedrooms || "",
        p.agent_name,
        p.severity === "strong" ? "High Concern" : "Needs Review",
        (p.flag_kinds || []).join("; "),
        p.uncertainty_radius_m,
        p.top_p_identity,
        p.top_p_breach,
        p.max_p_joint,
        openrentUrl(p),
        p.epc_url || "",
        (p.evidence || []).join(" | ")
      ].map(esc).join(","));

      const csvContent = [headers.join(","), ...rows].join("\n");
      const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = `landlord_radar_filtered_${props.length}_properties.csv`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    });
  }

  // --- 2. In-Browser Force-Directed Graph Cluster Engine (Mouse + Touch) ---
  const canvas = document.getElementById("network-canvas");
  const ctx = canvas.getContext("2d");
  let graphNodes = [];
  let graphEdges = [];
  let animTick = 0;
  let hoveredNode = null;
  let draggedNode = null;
  let cam = { x: 0, y: 0, k: 1.0 };
  let graphTrendMode = "all"; // "all" | "multi" | "strong" | "top"
  let isPanning = false;
  let panStart = { x: 0, y: 0 };
  let initialPinchDist = null;

  function closeTrendDrawer() {
    const drawer = document.getElementById("graph-trend-drawer");
    if (drawer) {
      drawer.classList.remove("open");
      drawer.innerHTML = "";
    }
    const bdrop = document.getElementById("graph-trend-drawer-backdrop");
    if (bdrop) bdrop.classList.remove("open");
  }

  function showLandlordTrendDrawer(l) {
    const drawer = document.getElementById("graph-trend-drawer");
    if (!drawer || !l) return;

    const propsByAgent = {};
    (DATA.properties || []).forEach(p => {
      propsByAgent[p.agent_name] = propsByAgent[p.agent_name] || [];
      propsByAgent[p.agent_name].push(p);
    });
    const agentProps = propsByAgent[l.agent_name] || [];

    const flagsBadges = (l.flag_kinds || []).map(k => {
      const g = (DATA.glossary || {})[k] || { label: k };
      return `<span class="chip chip-amber" style="font-size:0.68rem;">${g.label}</span>`;
    }).join(" ");

    const councilBadges = (l.councils || []).map(c => `
      <span class="chip" style="font-size:0.68rem;background:var(--bg-2);border:1px solid var(--border);">${c}</span>
    `).join(" ");

    const propRows = agentProps.map(p => `
      <div style="padding:6px 8px;background:var(--bg-0);border:1px solid var(--border);border-radius:4px;display:flex;justify-content:space-between;align-items:center;gap:6px;">
        <div style="min-width:0;flex:1;">
          <div style="font-weight:700;font-size:0.75rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${p.determined_address || p.address}</div>
          <div style="font-size:0.68rem;color:var(--text-2);">Postcode: <strong>${p.determined_postcode || p.target_postcode || p.postcode_outward || ""}</strong> · ${p.council}</div>
        </div>
        <div style="display:flex;align-items:center;gap:4px;flex-shrink:0;">
          ${p.rent_pcm ? `<span style="font-size:0.7rem;font-weight:700;color:var(--accent);">£${p.rent_pcm.toLocaleString()}/mo</span>` : ""}
          <button type="button" class="btn btn-xs" onclick="selectProperty('${p.listing_id}', false, true); if(window.innerWidth<=900){setMobileTab('record');}">Record</button>
        </div>
      </div>
    `).join("");

    const bench = (DATA.stats && DATA.stats.landlord_benchmarks) || {};
    const medianSpan = bench.median_span_km ?? null;
    const totalRro = bench.total_annual_rro ?? 0;
    const marketRoomInfl = bench.cohort_room_inflation_pct ?? null;
    const marketShadow = bench.cohort_shadow_hmo_pct ?? null;
    const medianRentBed = bench.cohort_median_rent_per_bed ?? null;
    const meanBeds = bench.cohort_mean_bedrooms ?? "—";

    const spanKm = l.max_span_km != null ? l.max_span_km : 0;
    let spanDiffText = "";
    let spanDiffClass = "diff-neutral";
    if (spanKm > 15 && medianSpan) {
      spanDiffText = `${(spanKm / medianSpan).toFixed(1)}× wider than median`;
      spanDiffClass = "diff-alert";
    } else if (medianSpan != null && spanKm > medianSpan) {
      spanDiffText = `+${(spanKm - medianSpan).toFixed(1)} km vs median`;
      spanDiffClass = "diff-warn";
    } else if (spanKm === 0) {
      spanDiffText = "Single street";
      spanDiffClass = "diff-good";
    } else {
      spanDiffText = `${spanKm} km (local)`;
      spanDiffClass = "diff-good";
    }

    const annualRent = l.annual_rent_roll || (l.total_rent_pcm ? l.total_rent_pcm * 12 : 0);
    const annualRentK = Math.round(annualRent / 1000);
    const rroSharePct = totalRro ? ((annualRent / totalRro) * 100).toFixed(1) : 0;

    const roomInfl = l.room_inflation_pct != null ? l.room_inflation_pct : 0;
    let roomDiffText = "";
    let roomDiffClass = "diff-neutral";
    if (marketRoomInfl != null && roomInfl > marketRoomInfl) {
      roomDiffText = `+${Math.round(roomInfl - marketRoomInfl)}% vs market`;
      roomDiffClass = "diff-alert";
    } else if (roomInfl > 0) {
      roomDiffText = `${roomInfl}% (below avg)`;
      roomDiffClass = "diff-warn";
    } else {
      roomDiffText = "0% (None)";
      roomDiffClass = "diff-good";
    }

    const shadowPct = l.shadow_hmo_pct != null ? l.shadow_hmo_pct : 0;
    let shadowDiffText = "";
    let shadowDiffClass = "diff-neutral";
    if (marketShadow != null && shadowPct > marketShadow) {
      shadowDiffText = `+${Math.round(shadowPct - marketShadow)}% vs market`;
      shadowDiffClass = "diff-alert";
    } else if (shadowPct > 0) {
      shadowDiffText = `${shadowPct}% (below avg)`;
      shadowDiffClass = "diff-warn";
    } else {
      shadowDiffText = "0% (Standard)";
      shadowDiffClass = "diff-good";
    }

    const rentBed = l.rent_per_bed != null ? l.rent_per_bed : 0;
    let bedDiffText = "";
    let bedDiffClass = "diff-neutral";
    if (rentBed > 0) {
      if (medianRentBed == null) {
        bedDiffText = "";
      } else if (rentBed < medianRentBed - 30) {
        bedDiffText = `£${Math.round(medianRentBed - rentBed)}/bed below median (box-room rate)`;
        bedDiffClass = "diff-warn";
      } else if (rentBed > medianRentBed + 50) {
        bedDiffText = `£${Math.round(rentBed - medianRentBed)}/bed above median (premium)`;
        bedDiffClass = "diff-neutral";
      } else {
        bedDiffText = `Within median range (~£${medianRentBed})`;
        bedDiffClass = "diff-good";
      }
    } else {
      bedDiffText = "Rent N/A";
    }

    const benchmarkHtml = `
      <div class="benchmark-box">
        <div class="benchmark-header">
          <span class="benchmark-title">📊 Cohort Statistical Benchmark</span>
          <span class="benchmark-sub">vs ${bench.total_repeat_landlords ?? "—"} Repeat Portfolios</span>
        </div>
        <div class="benchmark-grid">
          <div class="benchmark-card">
            <div class="benchmark-label">Operational Footprint</div>
            <div class="benchmark-val-row">
              <span class="benchmark-val">${spanKm} km</span>
              <span class="benchmark-diff ${spanDiffClass}">${spanDiffText}</span>
            </div>
            <div class="benchmark-meta">Cohort median: ${medianSpan ?? "—"} km · ${l.is_multi_council ? `Bridges ${l.councils.length} boroughs` : "Single borough focus"}</div>
          </div>

          <div class="benchmark-card">
            <div class="benchmark-label">Est. Rent at Risk (RRO)</div>
            <div class="benchmark-val-row">
              <span class="benchmark-val">£${annualRentK}k<span style="font-size:0.65rem;font-weight:500;">/yr</span></span>
              <span class="benchmark-diff diff-alert">${rroSharePct}% of total</span>
            </div>
            <div class="benchmark-meta">£${(l.total_rent_pcm || 0).toLocaleString()}/mo · Cohort total: £${(Math.round(totalRro / 100000) / 10).toFixed(1)}M/yr</div>
          </div>

          <div class="benchmark-card">
            <div class="benchmark-label">Room Count Inflation</div>
            <div class="benchmark-val-row">
              <span class="benchmark-val">${roomInfl}%</span>
              <span class="benchmark-diff ${roomDiffClass}">${roomDiffText}</span>
            </div>
            <div class="benchmark-meta">Cohort avg: ${marketRoomInfl ?? "—"}% · Official EPC habitable room mismatch</div>
          </div>

          <div class="benchmark-card">
            <div class="benchmark-label">Shadow HMO Evasion</div>
            <div class="benchmark-val-row">
              <span class="benchmark-val">${shadowPct}%</span>
              <span class="benchmark-diff ${shadowDiffClass}">${shadowDiffText}</span>
            </div>
            <div class="benchmark-meta">Cohort avg: ${marketShadow ?? "—"}% · Room-rate masking in whole ads</div>
          </div>

          <div class="benchmark-card full-width">
            <div class="benchmark-label">Density &amp; Average Room Rate</div>
            <div class="benchmark-val-row">
              <span class="benchmark-val">${l.avg_bedrooms || 0} beds · £${rentBed}/bed/mo</span>
              <span class="benchmark-diff ${bedDiffClass}">${bedDiffText}</span>
            </div>
            <div class="benchmark-meta">Cohort median: £${medianRentBed ?? "—"}/bed/mo · Avg ${meanBeds} advertised bedrooms</div>
          </div>
        </div>
      </div>
    `;

    drawer.innerHTML = `
      <div class="drawer-drag-handle" onclick="closeTrendDrawer()" title="Swipe or tap to close"></div>
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:8px;">
        <div>
          <div style="font-weight:800;font-size:0.88rem;color:var(--text-0);">${l.agent_name}</div>
          <div style="font-size:0.72rem;color:var(--text-2);margin-top:2px;">
            ${l.is_multi_council ? "Cross-Council Landlord Network" : "Single Authority Portfolio"}
          </div>
        </div>
        <button type="button" class="btn btn-xs" onclick="closeTrendDrawer()" style="padding:2px 7px;">✕</button>
      </div>

      <div style="display:flex;gap:5px;flex-wrap:wrap;margin-bottom:8px;">
        <span class="chip chip-blue" style="font-size:0.68rem;font-weight:700;">${l.n_properties} Active Homes</span>
        ${l.is_multi_council ? `<span class="chip" style="font-size:0.68rem;font-weight:700;background:#4f46e5;color:#fff;">Bridges ${l.councils.length} Councils</span>` : ""}
        ${l.n_strong > 0 ? `<span class="chip chip-red" style="font-size:0.68rem;font-weight:700;">${l.n_strong} High Severity</span>` : ""}
        ${l.total_rent_pcm ? `<span class="chip chip-green" style="font-size:0.68rem;font-weight:700;">Est. £${l.total_rent_pcm.toLocaleString()}/mo</span>` : ""}
      </div>

      <div style="font-size:0.72rem;color:var(--text-1);margin-bottom:6px;">
        <strong>Operating across:</strong> ${councilBadges || "Unresolved"}
      </div>

      <div style="font-size:0.72rem;color:var(--text-1);margin-bottom:8px;">
        <strong>Violations Needing Action:</strong> ${flagsBadges || "None"}
      </div>

      ${benchmarkHtml}

      <div style="font-size:0.72rem;font-weight:700;color:var(--text-0);margin-bottom:6px;">
        Flagged Homes in Portfolio (${agentProps.length}):
      </div>
      <div style="display:flex;flex-direction:column;gap:5px;max-height:130px;overflow-y:auto;padding-right:2px;">
        ${propRows}
      </div>

      <div style="margin-top:10px;display:flex;gap:6px;">
        <button type="button" class="btn btn-sm btn-primary" style="flex:1;" onclick="selectLandlord('${l.agent_name}', true); state.viewMode='map'; document.getElementById('btn-view-map').click();">
          View on Map
        </button>
        <button type="button" class="btn btn-sm" style="flex:1;" onclick="document.getElementById('input-search').value='${l.agent_name}'; state.search='${l.agent_name}'; renderMapAndList();">
          Filter Listings
        </button>
      </div>
    `;
    drawer.classList.add("open");
    const bdrop = document.getElementById("graph-trend-drawer-backdrop");
    if (bdrop) bdrop.classList.add("open");
  }

  function buildGraph() {
    graphNodes = [];
    graphEdges = [];
    const nodeById = {};

    let targetLandlords = (DATA.landlords || []);
    if (graphTrendMode === "multi") {
      targetLandlords = targetLandlords.filter(l => l.is_multi_council);
    } else if (graphTrendMode === "strong") {
      targetLandlords = targetLandlords.filter(l => l.n_strong > 0 || l.n_properties >= 3);
    } else if (graphTrendMode === "top") {
      targetLandlords = [...targetLandlords].sort((a, b) => b.n_properties - a.n_properties).slice(0, 24);
    } else {
      targetLandlords = targetLandlords.slice(0, 36);
    }

    const propsByAgent = {};
    (DATA.properties || []).forEach(p => {
      propsByAgent[p.agent_name] = propsByAgent[p.agent_name] || [];
      propsByAgent[p.agent_name].push(p);
    });

    const councilSet = new Set();
    targetLandlords.forEach(l => (l.councils || []).forEach(c => councilSet.add(c)));
    const councilArr = Array.from(councilSet);

    councilArr.forEach((cName, idx) => {
      const angle = (2 * Math.PI * idx) / Math.max(1, councilArr.length);
      const id = `council:${cName}`;
      const n = {
        id,
        label: cName,
        type: "council",
        r: 16,
        color: "#4f46e5",
        x: Math.cos(angle) * 260,
        y: Math.sin(angle) * 260,
        vx: 0,
        vy: 0
      };
      nodeById[id] = n;
      graphNodes.push(n);
    });

    targetLandlords.forEach((l, idx) => {
      const angle = (2 * Math.PI * idx) / Math.max(1, targetLandlords.length);
      const lid = `landlord:${l.agent_name}`;
      const lNode = {
        id: lid,
        label: `${l.agent_name} (${l.n_properties})`,
        agent_name: l.agent_name,
        type: "landlord",
        r: Math.min(22, 9 + Math.sqrt(l.n_properties) * 2.4),
        color: l.n_strong > 0 ? "#b91c1c" : (l.is_multi_council ? "#7c3aed" : "#1d4ed8"),
        x: Math.cos(angle) * 140,
        y: Math.sin(angle) * 140,
        vx: 0,
        vy: 0,
        meta: l
      };
      nodeById[lid] = lNode;
      graphNodes.push(lNode);

      (l.councils || []).forEach(cName => {
        const cid = `council:${cName}`;
        if (nodeById[cid]) {
          graphEdges.push({ source: lNode, target: nodeById[cid], kind: "council" });
        }
      });

      const lProps = (propsByAgent[l.agent_name] || []).slice(0, 10);
      lProps.forEach((p, pIdx) => {
        const pid = p.listing_id;
        const pAngle = angle + (pIdx - lProps.length / 2) * 0.18;
        const pNode = {
          id: pid,
          label: `${p.determined_address || p.address} (${p.determined_postcode || p.postcode_outward || ''})`,
          listing_id: p.listing_id,
          agent_name: p.agent_name,
          type: "property",
          r: p.severity === "strong" ? 6.5 : 5.0,
          color: p.severity === "strong" ? "#b91c1c" : "#b45309",
          x: lNode.x + Math.cos(pAngle) * 46,
          y: lNode.y + Math.sin(pAngle) * 46,
          vx: 0,
          vy: 0,
          meta: p
        };
        nodeById[pid] = pNode;
        graphNodes.push(pNode);
        graphEdges.push({ source: lNode, target: pNode, kind: "owns" });
      });
    });

    const multiCount = targetLandlords.filter(l => (l.councils || []).length >= 2).length;
    const totalRentSum = targetLandlords.reduce((acc, l) => acc + (l.total_rent_pcm || 0), 0);
    const rentK = totalRentSum > 0 ? ` · £${Math.round(totalRentSum / 1000)}k/mo portfolio rent` : "";
    document.getElementById("graph-stats").textContent =
      `${graphNodes.length} nodes · ${graphEdges.length} links · ${multiCount} multi-council landlords${rentK}`;
  }

  function stepGraphPhysics() {
    if (state.viewMode !== "graph") return;
    animTick++;

    for (let i = 0; i < graphNodes.length; i++) {
      const a = graphNodes[i];
      for (let j = i + 1; j < graphNodes.length; j++) {
        const b = graphNodes[j];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let d2 = dx * dx + dy * dy + 40;
        if (d2 > 90000) continue;
        let f = 400 / d2;
        a.vx -= dx * f;
        a.vy -= dy * f;
        b.vx += dx * f;
        b.vy += dy * f;
      }
    }

    graphEdges.forEach(e => {
      const dx = e.target.x - e.source.x;
      const dy = e.target.y - e.source.y;
      const dist = Math.sqrt(dx * dx + dy * dy) || 1;
      const targetLen = e.kind === "owns" ? 45 : 140;
      const k = e.kind === "owns" ? 0.045 : 0.015;
      const f = (dist - targetLen) * k;
      const fx = (dx / dist) * f;
      const fy = (dy / dist) * f;
      e.source.vx += fx;
      e.source.vy += fy;
      e.target.vx -= fx;
      e.target.vy -= fy;
    });

    graphNodes.forEach(n => {
      if (n === draggedNode) return;
      n.vx -= n.x * 0.0025;
      n.vy -= n.y * 0.0025;
      n.vx *= 0.82;
      n.vy *= 0.82;
      n.x += n.vx;
      n.y += n.vy;
    });

    drawGraph();
    requestAnimationFrame(stepGraphPhysics);
  }

  function drawGraph() {
    const w = canvas.width = canvas.clientWidth;
    const h = canvas.height = canvas.clientHeight;
    if (!w || !h) return;
    const isDark = state.theme === "dark";
    ctx.clearRect(0, 0, w, h);
    ctx.save();
    ctx.translate(w / 2 + cam.x, h / 2 + cam.y);
    ctx.scale(cam.k, cam.k);

    graphEdges.forEach(e => {
      const isHi = state.selectedAgent && (e.source.agent_name === state.selectedAgent || e.target.agent_name === state.selectedAgent);
      ctx.beginPath();
      ctx.moveTo(e.source.x, e.source.y);
      ctx.lineTo(e.target.x, e.target.y);
      ctx.strokeStyle = isHi
        ? "#1d4ed8"
        : (isDark ? "rgba(148, 163, 184, 0.24)" : "rgba(100, 116, 139, 0.28)");
      ctx.lineWidth = isHi ? 2.2 : 1.0;
      ctx.stroke();
    });

    graphNodes.forEach(n => {
      const isHi = (state.selectedAgent && n.agent_name === state.selectedAgent) || (state.selectedListingId && n.listing_id === state.selectedListingId);
      ctx.beginPath();
      ctx.arc(n.x, n.y, isHi ? n.r * 1.25 : n.r, 0, Math.PI * 2);
      ctx.fillStyle = n.color;
      ctx.fill();
      ctx.lineWidth = isHi ? 2.6 : 1.2;
      ctx.strokeStyle = isDark ? "#0f141c" : "#ffffff";
      ctx.stroke();

      if (n.type !== "property" || isHi || hoveredNode === n) {
        ctx.font = n.type === "council" ? "bold 11px sans-serif" : "600 10px sans-serif";
        ctx.fillStyle = isDark ? "#f3f4f6" : "#111827";
        ctx.fillText(n.label, n.x + n.r + 4, n.y + 3);
      }
    });

    ctx.restore();
  }

  function focusGraphNode(clusterId) {
    drawGraph();
  }

  function pointerToGraphCoords(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    return {
      mx: (clientX - rect.left - canvas.width / 2 - cam.x) / cam.k,
      my: (clientY - rect.top - canvas.height / 2 - cam.y) / cam.k
    };
  }

  function handleGraphPointerDown(clientX, clientY, isTouch) {
    const { mx, my } = pointerToGraphCoords(clientX, clientY);
    const hitRadiusPadding = isTouch ? 14 : 7;
    const hit = graphNodes.find(n => Math.hypot(n.x - mx, n.y - my) <= n.r + hitRadiusPadding);
    if (hit) {
      draggedNode = hit;
      if (hit.type === "landlord") {
        selectLandlord(hit.agent_name, false);
        showLandlordTrendDrawer(hit.meta);
      }
      if (hit.type === "property") {
        selectProperty(hit.listing_id, false, false);
      }
      if (hit.type === "council") {
        state.council = hit.label;
        document.getElementById("select-council").value = hit.label;
        refreshAll();
      }
    } else {
      isPanning = true;
      panStart = { x: clientX, y: clientY };
    }
  }

  canvas.addEventListener("mousedown", e => handleGraphPointerDown(e.clientX, e.clientY, false));
  window.addEventListener("mouseup", () => {
    draggedNode = null;
    isPanning = false;
  });
  canvas.addEventListener("mousemove", e => {
    if (draggedNode) {
      const { mx, my } = pointerToGraphCoords(e.clientX, e.clientY);
      draggedNode.x = mx;
      draggedNode.y = my;
    } else if (isPanning) {
      const dx = e.clientX - panStart.x;
      const dy = e.clientY - panStart.y;
      cam.x += dx;
      cam.y += dy;
      panStart = { x: e.clientX, y: e.clientY };
      drawGraph();
    } else {
      const { mx, my } = pointerToGraphCoords(e.clientX, e.clientY);
      hoveredNode = graphNodes.find(n => Math.hypot(n.x - mx, n.y - my) <= n.r + 5) || null;
    }
  });

  // Touch gestures for mobile phones (Pan, Drag, Pinch-to-Zoom)
  canvas.addEventListener("touchstart", e => {
    if (e.touches.length === 1) {
      handleGraphPointerDown(e.touches[0].clientX, e.touches[0].clientY, true);
    } else if (e.touches.length === 2) {
      draggedNode = null;
      isPanning = false;
      initialPinchDist = Math.hypot(
        e.touches[0].clientX - e.touches[1].clientX,
        e.touches[0].clientY - e.touches[1].clientY
      );
    }
  }, { passive: true });

  canvas.addEventListener("touchmove", e => {
    if (e.touches.length === 1) {
      if (draggedNode) {
        e.preventDefault();
        const { mx, my } = pointerToGraphCoords(e.touches[0].clientX, e.touches[0].clientY);
        draggedNode.x = mx;
        draggedNode.y = my;
      } else if (isPanning) {
        e.preventDefault();
        const dx = e.touches[0].clientX - panStart.x;
        const dy = e.touches[0].clientY - panStart.y;
        cam.x += dx;
        cam.y += dy;
        panStart = { x: e.touches[0].clientX, y: e.touches[0].clientY };
        drawGraph();
      }
    } else if (e.touches.length === 2 && initialPinchDist) {
      e.preventDefault();
      const currentDist = Math.hypot(
        e.touches[0].clientX - e.touches[1].clientX,
        e.touches[0].clientY - e.touches[1].clientY
      );
      if (initialPinchDist > 0 && currentDist > 0) {
        const scale = currentDist / initialPinchDist;
        cam.k = Math.min(3.8, Math.max(0.3, cam.k * (scale > 1 ? 1.025 : 0.975)));
        initialPinchDist = currentDist;
        drawGraph();
      }
    }
  }, { passive: false });

  canvas.addEventListener("touchend", () => {
    draggedNode = null;
    isPanning = false;
    initialPinchDist = null;
  });

  canvas.addEventListener("wheel", e => {
    e.preventDefault();
    cam.k = Math.min(3.8, Math.max(0.3, cam.k * (e.deltaY < 0 ? 1.12 : 0.88)));
    drawGraph();
  }, { passive: false });

  // Floating zoom & expand controls
  document.getElementById("btn-graph-zoom-in")?.addEventListener("click", () => {
    cam.k = Math.min(3.8, cam.k * 1.25);
    drawGraph();
  });
  document.getElementById("btn-graph-zoom-out")?.addEventListener("click", () => {
    cam.k = Math.max(0.25, cam.k * 0.8);
    drawGraph();
  });
  document.getElementById("btn-graph-reset")?.addEventListener("click", () => {
    cam.x = 0;
    cam.y = 0;
    cam.k = 1.0;
    drawGraph();
  });
  document.getElementById("btn-graph-expand")?.addEventListener("click", () => {
    const gc = document.getElementById("graph-container");
    const isExp = gc.classList.toggle("fullscreen-expanded");
    const btn = document.getElementById("btn-graph-expand");
    if (btn) btn.textContent = isExp ? "✕" : "⤢";
    setTimeout(() => drawGraph(), 100);
  });

  // Trend filter buttons
  ["all", "multi", "strong", "top"].forEach(mode => {
    document.getElementById(`btn-trend-${mode}`)?.addEventListener("click", e => {
      graphTrendMode = mode;
      document.querySelectorAll(".graph-trend-pills button").forEach(b => b.classList.remove("active"));
      e.currentTarget.classList.add("active");
      buildGraph();
      cam.x = 0;
      cam.y = 0;
      cam.k = 1.0;
      drawGraph();
    });
  });

  // --- 3. UI Controls & Modals ---
  document.getElementById("input-search").addEventListener("input", e => {
    state.search = e.target.value;
    renderMapAndList();
  });
  document.getElementById("select-council").addEventListener("change", e => {
    state.council = e.target.value;
    renderMapAndList();
  });
  document.getElementById("select-severity").addEventListener("change", e => {
    state.severity = e.target.value;
    renderMapAndList();
  });
  const selectSort = document.getElementById("select-sort");
  if (selectSort) {
    selectSort.addEventListener("change", e => {
      state.sortBy = e.target.value;
      renderMapAndList();
    });
  }
  document.getElementById("btn-halos").addEventListener("click", e => {
    state.showUncertaintyHalos = !state.showUncertaintyHalos;
    e.currentTarget.classList.toggle("active", state.showUncertaintyHalos);
    renderMapAndList();
  });
  document.getElementById("btn-arcs").addEventListener("click", e => {
    state.showPortfolioArcs = !state.showPortfolioArcs;
    e.currentTarget.classList.toggle("active", state.showPortfolioArcs);
    renderMapAndList();
  });
  const btnFitBounds = document.getElementById("btn-fit-bounds");
  if (btnFitBounds) {
    btnFitBounds.addEventListener("click", () => {
      const props = filteredProperties();
      if (props.length > 0) {
        const bounds = L.latLngBounds(props.map(p => [p.lat, p.lng]));
        map.flyToBounds(bounds.pad(0.18), { duration: 0.7, maxZoom: 16 });
      }
    });
  }

  const btnLocateMe = document.getElementById("btn-locate-me");
  if (btnLocateMe && navigator.geolocation) {
    btnLocateMe.addEventListener("click", () => {
      btnLocateMe.textContent = "📍 Locating...";
      navigator.geolocation.getCurrentPosition(
        pos => {
          const uLat = pos.coords.latitude;
          const uLng = pos.coords.longitude;
          btnLocateMe.textContent = "📍 Found ✓";
          setTimeout(() => { btnLocateMe.textContent = "📍 Locate Me"; }, 2500);

          map.flyTo([uLat, uLng], 15, { duration: 0.8 });

          if (window.__userLocMarker) {
            window.__userLocMarker.setLatLng([uLat, uLng]);
          } else {
            window.__userLocMarker = L.circleMarker([uLat, uLng], {
              radius: 9,
              color: "#ffffff",
              weight: 3,
              fillColor: "#0ea5e9",
              fillOpacity: 0.95,
            }).bindTooltip("Your Location", { permanent: false, direction: "top" }).addTo(map);
          }
        },
        err => {
          btnLocateMe.textContent = "GPS Unavailable";
          setTimeout(() => { btnLocateMe.textContent = "📍 Locate Me"; }, 2500);
        },
        { enableHighAccuracy: true, timeout: 8000 }
      );
    });
  }

  const drawerBackdrop = document.getElementById("graph-trend-drawer-backdrop");
  if (drawerBackdrop) {
    drawerBackdrop.addEventListener("click", () => closeTrendDrawer());
  }

  const btnMap = document.getElementById("btn-view-map");
  const btnGraph = document.getElementById("btn-view-graph");
  const graphContainer = document.getElementById("graph-container");

  btnMap.addEventListener("click", () => {
    state.viewMode = "map";
    btnMap.classList.add("active");
    btnGraph.classList.remove("active");
    graphContainer.classList.remove("visible");
    if (window.innerWidth <= 900) setMobileTab("map");
    setTimeout(() => map.invalidateSize(), 50);
  });
  btnGraph.addEventListener("click", () => {
    state.viewMode = "graph";
    btnGraph.classList.add("active");
    btnMap.classList.remove("active");
    graphContainer.classList.add("visible");
    if (window.innerWidth <= 900) setMobileTab("map");
    requestAnimationFrame(stepGraphPhysics);
  });

  window.__openGlossary = function(focusKey) {
    openGlossaryModal(focusKey);
  };
  window.__selectLandlord = function(agentName) {
    selectLandlord(agentName, false);
  };
  window.__filterByCouncil = function(councilName) {
    state.council = councilName;
    document.getElementById("select-council").value = councilName;
    document.getElementById("modal-foi").classList.remove("open");
    refreshAll();
    const props = filteredProperties();
    if (props.length > 0 && state.viewMode === "map") {
      const bounds = L.latLngBounds(props.map(p => [p.lat, p.lng]));
      map.flyToBounds(bounds.pad(0.2), { duration: 0.65, maxZoom: 15 });
    }
  };

  function openGlossaryModal(focusKey) {
    const modal = document.getElementById("modal-glossary");
    modal.classList.add("open");
    if (focusKey) {
      const el = document.getElementById(`gloss-${focusKey}`);
      if (el) el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  document.getElementById("btn-open-splash").addEventListener("click", () => {
    document.getElementById("modal-splash").classList.add("open");
  });
  document.getElementById("btn-close-splash").addEventListener("click", () => {
    document.getElementById("modal-splash").classList.remove("open");
  });
  document.getElementById("btn-open-glossary").addEventListener("click", () => openGlossaryModal());
  document.getElementById("btn-close-glossary").addEventListener("click", () => {
    document.getElementById("modal-glossary").classList.remove("open");
  });
  document.getElementById("btn-open-foi").addEventListener("click", () => {
    document.getElementById("modal-foi").classList.add("open");
  });
  document.getElementById("btn-close-foi").addEventListener("click", () => {
    document.getElementById("modal-foi").classList.remove("open");
  });
    const btnCloseReport = document.getElementById("btn-close-report");
  if (btnCloseReport) {
    btnCloseReport.addEventListener("click", () => {
      document.getElementById("modal-report").classList.remove("open");
    });
  }
  const btnCopyReport = document.getElementById("btn-copy-report");
  if (btnCopyReport) {
    btnCopyReport.addEventListener("click", () => {
      const textareaEl = document.getElementById("report-modal-textarea");
      if (textareaEl && navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(textareaEl.value).then(() => {
          const orig = btnCopyReport.textContent;
          btnCopyReport.textContent = "Copied Report Text ✓";
          setTimeout(() => { btnCopyReport.textContent = orig; }, 2000);
        });
      }
    });
  }

  window.__openImageLightbox = function(src, title, caption) {
    const modal = document.getElementById("modal-image-lightbox");
    const imgEl = document.getElementById("lightbox-img");
    const titleEl = document.getElementById("lightbox-modal-title");
    const capEl = document.getElementById("lightbox-caption");
    if (!modal || !imgEl) return;
    imgEl.src = src;
    if (titleEl) titleEl.textContent = title || "Image Preview";
    if (capEl) capEl.textContent = caption || "";
    modal.classList.add("open");
  };

  const btnCloseLightbox = document.getElementById("btn-close-lightbox");
  if (btnCloseLightbox) {
    btnCloseLightbox.addEventListener("click", () => {
      const modal = document.getElementById("modal-image-lightbox");
      if (modal) modal.classList.remove("open");
    });
  }

  // Close modals when clicking outside the card
  document.querySelectorAll(".modal-backdrop").forEach(backdrop => {
    backdrop.addEventListener("click", e => {
      if (e.target === backdrop) backdrop.classList.remove("open");
    });
  });

  function refreshAll() {
    renderMapAndList();
    renderLandlordLeaderboard();
  }

  map.on("zoomend", () => renderMapAndList());

  // Draggable Divider between Selected Property Record & Landlords leaderboard
  (function initPanelDivider() {
    const divider = document.getElementById("right-panel-divider");
    const topContainer = document.getElementById("inspector-card-container");
    const panelRight = document.querySelector(".panel-right");
    if (!divider || !topContainer || !panelRight) return;

    try {
      const savedHeight = localStorage.getItem("lr_inspector_height");
      if (savedHeight) {
        topContainer.style.height = savedHeight;
        topContainer.style.flex = "none";
      }
    } catch (e) {}

    let isDragging = false;
    let startY = 0;
    let startH = 0;

    divider.addEventListener("mousedown", (e) => {
      isDragging = true;
      startY = e.clientY;
      startH = topContainer.offsetHeight;
      divider.classList.add("dragging");
      document.body.style.cursor = "row-resize";
      document.body.style.userSelect = "none";
    });

    window.addEventListener("mousemove", (e) => {
      if (!isDragging) return;
      const totalH = panelRight.offsetHeight;
      const deltaY = e.clientY - startY;
      const newH = Math.max(140, Math.min(totalH - 130, startH + deltaY));
      topContainer.style.height = `${newH}px`;
      topContainer.style.flex = "none";
    });

    window.addEventListener("mouseup", () => {
      if (isDragging) {
        isDragging = false;
        divider.classList.remove("dragging");
        document.body.style.cursor = "";
        document.body.style.userSelect = "";
        try {
          localStorage.setItem("lr_inspector_height", topContainer.style.height);
        } catch (e) {}
      }
    });

    divider.addEventListener("touchstart", (e) => {
      if (e.touches.length === 1) {
        isDragging = true;
        startY = e.touches[0].clientY;
        startH = topContainer.offsetHeight;
        divider.classList.add("dragging");
      }
    }, { passive: true });

    window.addEventListener("touchmove", (e) => {
      if (!isDragging || e.touches.length !== 1) return;
      const totalH = panelRight.offsetHeight;
      const deltaY = e.touches[0].clientY - startY;
      const newH = Math.max(140, Math.min(totalH - 130, startH + deltaY));
      topContainer.style.height = `${newH}px`;
      topContainer.style.flex = "none";
    }, { passive: true });

    window.addEventListener("touchend", () => {
      if (isDragging) {
        isDragging = false;
        divider.classList.remove("dragging");
        try {
          localStorage.setItem("lr_inspector_height", topContainer.style.height);
        } catch (e) {}
      }
    });
  })();

  // Initial boot + URL Deep-Link Resolution
  renderRuleChips();
  buildGraph();
  refreshAll();

  const params = new URLSearchParams(window.location.search);
  const deepListing = params.get("listing");
  const deepLandlord = params.get("landlord");
  if (deepListing || deepLandlord) {
    document.getElementById("modal-splash").classList.remove("open");
  }
  if (deepListing && (DATA.properties || []).some(p => p.listing_id === deepListing)) {
    selectProperty(deepListing, true, window.innerWidth <= 900);
  } else if (deepLandlord) {
    selectLandlord(deepLandlord, false);
  } else if ((DATA.properties || []).length > 0) {
    selectProperty(DATA.properties[0].listing_id, false, false);
  }
})();
"""


def render_dashboard_html(payload: dict[str, Any]) -> str:
    """Render the full FastHTML document with embedded JSON state."""
    stats = payload.get("stats", {})
    councils = sorted({
        str(p.get("council"))
        for p in payload.get("properties", [])
        if p.get("council") and p.get("council") != "Unresolved"
    })

    glossary_cards = [
        Div(
            Div(
                Span(g["label"], cls=f"chip {g['badge_class']}"),
                Span(g.get("short_label", ""), style="font-size:0.72rem;color:var(--text-2);"),
                style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:6px;flex-wrap:wrap;",
            ),
            P(
                g.get("plain_summary") or g["summary"],
                style="font-size:0.79rem;color:var(--text-0);line-height:1.48;margin-bottom:6px;",
            ),
            P(
                f"What renters & councils can check: {g.get('tenant_guidance') or g['enforcement']}",
                style="font-size:0.75rem;color:var(--text-1);line-height:1.42;margin-bottom:4px;",
            ),
            Details(
                Summary("Legal & Technical Reference"),
                Div(
                    P(f"Statute: {g['statute']}", style="font-weight:700;margin-bottom:4px;"),
                    P(g["summary"], style="margin-bottom:4px;"),
                    P(f"Enforcement: {g['enforcement']}"),
                    cls="expandable-body",
                ),
                cls="expandable-box",
            ),
            id=f"gloss-{g['key']}",
            cls="splash-step",
            style="margin-bottom:10px;",
        )
        for g in payload.get("glossary", GLOSSARY_ITEMS)
    ]

    register_rows = [
        Div(
            Div(
                Span(r["council"], style="font-weight:700;font-size:0.82rem;"),
                Span(
                    "Stale (>180d) — Mandatory HMO Flags Paused"
                    if r.get("is_stale")
                    else f"Active ({r.get('n_licences', 0):,} licences)",
                    cls=f"chip {'tag-rooms' if r.get('is_stale') else 'tag-sv'}",
                ),
                style="display:flex;justify-content:space-between;align-items:center;gap:6px;",
            ),
            Div(
                Span(
                    f"Snapshot: {r.get('snapshot_date') or 'N/A'} ({r.get('age_days', '?')} days old)",
                    style="font-size:0.72rem;color:var(--text-2);",
                ),
                Button(
                    "Filter Council",
                    type="button",
                    cls="btn btn-sm",
                    onclick=f"window.__filterByCouncil('{r['council']}')",
                ),
                style="display:flex;justify-content:space-between;align-items:center;margin-top:6px;",
            ),
            cls="splash-step",
        )
        for r in payload.get("registers", [])
    ]

    foi_rows = [
        Div(
            Div(
                Span(f["council"], style="font-weight:700;font-size:0.82rem;"),
                Span(
                    f["status"].upper(),
                    cls=f"chip {'tag-sv' if f['status'] == 'submitted' else 'tag-additional'}",
                ),
                style="display:flex;justify-content:space-between;align-items:center;",
            ),
            Div(
                A(
                    f["wdtk_request_slug"] or f["url"],
                    href=f["url"],
                    target="_blank",
                    rel="noopener",
                    cls="direct-link",
                    style="font-size:0.74rem;",
                ),
                style="margin-top:4px;",
            ),
            cls="splash-step",
        )
        for f in payload.get("foi_requests", [])
    ]

    doc = Html(
        Head(
            Meta(charset="utf-8"),
            Meta(name="viewport", content="width=device-width, initial-scale=1, viewport-fit=cover"),
            Title("Landlord Radar — Public Register & Rental Compliance Audit"),
            Link(
                rel="stylesheet",
                href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css",
            ),
            Script(src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"),
            Style(NotStr(APP_CSS)),
        ),
        Body(
            # Top Header Bar
            Header(
                Div(
                    Span(cls="brand-mark"),
                    H1("LANDLORD RADAR"),
                    Span(
                        "Public Rental Compliance & HMO Register Audit",
                        cls="brand-sub",
                    ),
                    cls="brand",
                ),
                Div(
                    Div(
                        Span(f"{stats.get('total_listings_audited', 0):,}", cls="kpi-val"),
                        Span("Adverts Checked", cls="kpi-lbl"),
                        cls="kpi-pill",
                    ),
                    Div(
                        Span(str(stats.get("flagged_properties", 0)), cls="kpi-val"),
                        Span("Flagged Homes", cls="kpi-lbl"),
                        cls="kpi-pill",
                    ),
                    Div(
                        Span(str(stats.get("strong_breaches", 0)), cls="kpi-val danger"),
                        Span("High Concern", cls="kpi-lbl"),
                        cls="kpi-pill",
                    ),
                    Div(
                        Span(str(stats.get("repeat_landlords", 0)), cls="kpi-val"),
                        Span("Repeat Landlords", cls="kpi-lbl"),
                        cls="kpi-pill",
                    ),
                    Div(
                        Span(str(stats.get("sv_verified_count", 0)), cls="kpi-val emerald"),
                        Span("Street View Checked", cls="kpi-lbl"),
                        cls="kpi-pill",
                    ),
                    cls="kpi-strip",
                ),
                Nav(
                    Button("Map View", id="btn-view-map", cls="btn active"),
                    Button("Landlord Network", id="btn-view-graph", cls="btn"),
                    Button("Plain-English Guide", id="btn-open-glossary", cls="btn"),
                    Button("Councils & FOI", id="btn-open-foi", cls="btn"),
                    Button("Dark Theme", id="btn-theme", cls="btn"),
                    Button("About & Method", id="btn-open-splash", cls="btn primary"),
                    cls="nav-actions",
                ),
                cls="topbar",
            ),
            # Main 3-Column Workspace (or Tabbed Workspace on Mobile Phones)
            Main(
                # Left Sidebar: Filters + Property Directory
                Aside(
                    Div(
                        Div(
                            Span("Flagged Rental Properties", cls="panel-title"),
                            Div(
                                Span("0 properties", id="filtered-count", style="font-size:0.74rem;font-weight:700;color:var(--accent);"),
                                Button("Export CSV", id="btn-export-csv", cls="btn btn-sm", title="Download filtered properties as CSV"),
                                style="display:flex;align-items:center;gap:6px;",
                            ),
                            cls="panel-title-row",
                        ),
                        Input(
                            type="text",
                            id="input-search",
                            placeholder="Search street, door number, postcode, landlord, or OpenRent ID...",
                            cls="input-ctrl",
                        ),
                        Div(
                            Select(
                                Option("All Councils", value="ALL"),
                                *[Option(c, value=c) for c in councils],
                                id="select-council",
                                cls="select-ctrl",
                            ),
                            Select(
                                Option("All Flagged Homes", value="ALL"),
                                Option("High Concern Only", value="strong"),
                                Option("Street View Checked", value="sv"),
                                Option("Street View Confirmed Match", value="sv_confirmed"),
                                Option("Saved Shortlist (★)", value="saved"),
                                id="select-severity",
                                cls="select-ctrl",
                            ),
                            Select(
                                Option("Sort: Highest Concern", value="concern"),
                                Option("Sort: Best Address Match", value="address_match"),
                                Option("Sort: Largest Portfolio", value="portfolio_desc"),
                                Option("Sort: Rent (High → Low)", value="rent_desc"),
                                Option("Sort: Rent (Low → High)", value="rent_asc"),
                                Option("Sort: Most Bedrooms", value="bedrooms_desc"),
                                id="select-sort",
                                cls="select-ctrl",
                            ),
                            cls="filter-grid-3",
                        ),
                        Div(id="rule-chips", cls="rule-chips"),
                        cls="panel-header",
                    ),
                    Div(id="property-list", cls="scroll-list"),
                    cls="panel-left",
                ),
                # Center Stage: Map + Landlord Network Graph
                Section(
                    Div(
                        Div(
                            Button("Location Circles", id="btn-halos", cls="btn btn-sm active"),
                            Button("Landlord Links", id="btn-arcs", cls="btn btn-sm active"),
                            Button("Fit Map to Results", id="btn-fit-bounds", cls="btn btn-sm", title="Zoom map to show all currently filtered properties"),
                            Button("📍 Locate Me", id="btn-locate-me", cls="btn btn-sm", title="Find properties near your current GPS location"),
                            cls="map-ctrl-box",
                        ),
                        cls="map-overlay-top",
                    ),
                    Div(id="map-container"),
                    Div(
                        Div(
                            Div(
                                Span("Landlord & Council Connection Network", style="font-weight:700;font-size:0.84rem;color:var(--text-0);"),
                                Span("Reveal portfolio trends, multi-council expansion & repeat violators.", style="font-size:0.73rem;color:var(--text-2);margin-left:8px;"),
                                cls="graph-title-group",
                            ),
                            Div(
                                Button("All Portfolios", id="btn-trend-all", cls="btn btn-xs active"),
                                Button("Multi-Council Bridges", id="btn-trend-multi", cls="btn btn-xs", title="Landlords operating across 2+ local authority borders"),
                                Button("Repeat High Concern", id="btn-trend-strong", cls="btn btn-xs", title="Portfolios containing multiple high-concern violations"),
                                Button("Top Portfolios", id="btn-trend-top", cls="btn btn-xs", title="Ranked by total flagged properties"),
                                cls="graph-trend-pills",
                            ),
                            Span(id="graph-stats", style="font-size:0.73rem;color:var(--text-1);font-weight:600;"),
                            cls="graph-top-bar",
                        ),
                        Div(
                            Button("+", id="btn-graph-zoom-in", cls="graph-ctrl-btn", title="Zoom In (or pinch / scroll)"),
                            Button("−", id="btn-graph-zoom-out", cls="graph-ctrl-btn", title="Zoom Out (or pinch / scroll)"),
                            Button("↺", id="btn-graph-reset", cls="graph-ctrl-btn", title="Reset View & Center"),
                            Button("⤢", id="btn-graph-expand", cls="graph-ctrl-btn", title="Expand to Fullscreen View"),
                            cls="graph-floating-controls",
                        ),
                        NotStr('<canvas id="network-canvas"></canvas>'),
                        id="graph-container",
                    ),
                    Div(id="graph-trend-drawer", cls="graph-trend-drawer"),
                    Div(id="graph-trend-drawer-backdrop", cls="drawer-backdrop"),
                    Div(
                        Div(Span(cls="dot", style="background:#b91c1c;"), Span("High Concern (Cold EPC F/G or Multiple Issues)"), cls="legend-row"),
                        Div(Span(cls="dot", style="background:#b45309;"), Span("Needs Review (Unlicensed HMO, Extra Rooms, or 'No DSS')"), cls="legend-row"),
                        Div(Span(cls="dot", style="background:#047857;"), Span("Street View Confirmed Building Match"), cls="legend-row"),
                        Div(Span(cls="halo-sample"), Span("Dashed Circle = Approximate Street Pin Area (Smaller = More Exact)"), cls="legend-row"),
                        cls="legend-box",
                    ),
                    cls="center-stage",
                ),
                # Right Sidebar: Selected Property Record + Repeat Landlords (with resizable divider & distinct borders)
                Aside(
                    Div(
                        Div(
                            Div(
                                Span("Selected Property Record", cls="panel-title"),
                                Span("Plain-English Summary & Evidence", style="font-size:0.69rem;color:var(--text-2);"),
                                cls="panel-title-row",
                            ),
                            id="inspector-section-header",
                            cls="panel-header",
                        ),
                        Div(id="inspector-content", cls="inspector-box"),
                        id="inspector-card-container",
                        cls="inspector-card-container",
                    ),
                    Div(
                        Div(cls="split-drag-handle"),
                        id="right-panel-divider",
                        cls="panel-split-divider",
                        title="Drag to resize Selected Property / Landlords panels",
                    ),
                    Div(
                        Div(
                            Div(
                                Span("Landlords With Multiple Flagged Homes", cls="panel-title"),
                                Span("Click to view portfolio", style="font-size:0.68rem;color:var(--text-2);"),
                                cls="panel-title-row",
                            ),
                            id="landlord-section-header",
                            cls="panel-header",
                        ),
                        Div(id="landlord-list", cls="scroll-list"),
                        id="landlord-card-container",
                        cls="landlord-card-container",
                    ),
                    cls="panel-right",
                ),
                id="main-workspace",
                cls="workspace",
                **{"data-mobile-tab": "list"},
            ),
            # Sticky Mobile Bottom Navigation Bar (Visible on <= 900px viewports)
            Nav(
                Button(
                    NotStr('Properties (<span id="mobile-list-count">0</span>)'),
                    type="button",
                    cls="mobile-tab-btn active",
                    **{"data-tab": "list"},
                ),
                Button(
                    "Map",
                    type="button",
                    cls="mobile-tab-btn",
                    **{"data-tab": "map"},
                ),
                Button(
                    "Selected Record",
                    type="button",
                    cls="mobile-tab-btn",
                    **{"data-tab": "inspector"},
                ),
                Button(
                    "Landlords",
                    type="button",
                    cls="mobile-tab-btn",
                    **{"data-tab": "landlords"},
                ),
                id="mobile-nav",
                cls="mobile-tabbar",
            ),
            # 1. About & Methodology Modal (Open by default unless deep-linked)
            Div(
                Div(
                    Div(
                        Div(
                            Span(cls="brand-mark"),
                            H2("Why Landlord Radar Exists — Plain-English Overview", style="font-size:1.18rem;font-weight:800;"),
                            style="display:flex;align-items:center;gap:10px;",
                        ),
                        P(
                            "Rental websites like OpenRent hide house door numbers on public adverts. While that protects privacy, "
                            "it also makes it easy for non-compliant landlords to advertise unlicensed shared houses (HMOs), "
                            "cold homes with F or G energy ratings, overcrowded box rooms, and 'No DSS' benefit bans without tenants "
                            "or council officers being able to cross-check the property.",
                            style="font-size:0.84rem;color:var(--text-1);line-height:1.52;margin-top:8px;",
                        ),
                    ),
                    Div(
                        Div(
                            H3("1. Matching Adverts to Official Energy & Map Records"),
                            P(
                                "Each OpenRent advert contains a map pin. We compare that pin against official Ordnance Survey "
                                "building points and Energy Performance Certificates (EPCs). Dashed circles on the map show "
                                "how exact the location match is — a small circle means a tight match; a wider circle means neighbouring houses are also possible."
                            ),
                            cls="splash-step",
                        ),
                        Div(
                            H3("2. Up-to-Date Council HMO Registers (FOI Tracked)"),
                            P(
                                "We cross-check shared houses against local council HMO and Selective licence registers obtained via "
                                "Freedom of Information requests. If a council's register is more than 6 months old, we pause "
                                "unlicensed-HMO flags for that council so recently licensed homes are not unfairly flagged."
                            ),
                            cls="splash-step",
                        ),
                        Div(
                            H3("3. Street View House Frontage & Door-Number Checks"),
                            P(
                                "For high-priority properties, we check the Google Street View camera angle embedded in the advert, "
                                "cross-check the exact door number against EPC and HMO registers, and compare the house frontage against nearby buildings down the street."
                            ),
                            cls="splash-step",
                        ),
                        Div(
                            H3("4. Connecting Repeat Landlords Across Boroughs"),
                            P(
                                "Many rogue operators manage dozens of shared houses across multiple council areas under slightly "
                                "different agent names. Our landlord network groups these portfolios together so patterns are visible at a glance."
                            ),
                            cls="splash-step",
                        ),
                        cls="splash-grid",
                    ),
                    Details(
                        Summary("Technical & Statistical Architecture (For Researchers & Enforcement Teams)"),
                        Div(
                            P(
                                "Landlord Radar separates building identification probability (p_identity, derived from OSGB36 "
                                "UPRN spatial density, postcode outward code, and Street View camera ray-casting) from conditional "
                                "statutory breach probability (p_breach, derived from MEES reg 23, Housing Act 2004 Parts 2 & 3, "
                                "EPC habitable room delta, and Equality Act s.19). Entity resolution across OpenRent agents and "
                                "HMO licence holders is performed with Splink 4 Fellegi-Sunter linkage."
                            ),
                            cls="expandable-body",
                        ),
                        cls="expandable-box",
                        style="margin-bottom:14px;",
                    ),
                    Div(
                        Div(
                            Span("Current Audit Summary:", style="font-size:0.78rem;font-weight:700;color:var(--accent);"),
                            P(
                                f"Checked {stats.get('total_listings_audited', 0):,} OpenRent adverts against "
                                f"{stats.get('total_licences_indexed', 0):,} council licence records — identifying "
                                f"{stats.get('flagged_properties', 0)} flagged properties, {stats.get('strong_breaches', 0)} "
                                f"high-concern cases (including Band F/G energy breaches checked against the GOV.UK Exemptions Register), and "
                                f"{stats.get('repeat_landlords', 0)} repeat landlords.",
                                style="font-size:0.77rem;color:var(--text-1);margin-top:3px;line-height:1.45;",
                            ),
                        ),
                        Button("Browse Flagged Properties →", id="btn-close-splash", cls="btn primary", style="padding:9px 16px;font-size:0.84rem;"),
                        style="display:flex;justify-content:space-between;align-items:center;gap:14px;padding-top:12px;border-top:1px solid var(--border);flex-wrap:wrap;",
                    ),
                    cls="modal-card",
                ),
                id="modal-splash",
                cls="modal-backdrop open",
            ),
            # 2. Plain-English Rules & Statutory Glossary Modal
            Div(
                Div(
                    Div(
                        H2("Plain-English Guide to Flagged Housing Rules", style="font-size:1.08rem;font-weight:800;"),
                        Button("Close", id="btn-close-glossary", cls="btn btn-sm"),
                        style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;",
                    ),
                    P(
                        "Each tag on a property explains which housing standard may be affected. Click 'Legal & Technical Reference' on any card below to see the exact Act of Parliament and council enforcement powers.",
                        style="font-size:0.78rem;color:var(--text-1);margin-bottom:12px;",
                    ),
                    *glossary_cards,
                    cls="modal-card",
                ),
                id="modal-glossary",
                cls="modal-backdrop",
            ),
            # 3. Council Register Freshness & WhatDoTheyKnow FOI Modal
            Div(
                Div(
                    Div(
                        H2("Council HMO Registers & Freedom of Information Tracker", style="font-size:1.08rem;font-weight:800;"),
                        Button("Close", id="btn-close-foi", cls="btn btn-sm"),
                        style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;",
                    ),
                    P(
                        "Click 'Filter Council' on any authority below to view only properties in that borough. Where a council's HMO register is more than 180 days old, unlicensed-HMO flags are automatically paused until our Freedom of Information request returns a fresh register.",
                        style="font-size:0.78rem;color:var(--text-1);margin-bottom:10px;",
                    ),
                    H3("Indexed Council Register Snapshots", style="font-size:0.84rem;margin-bottom:6px;"),
                    Div(*register_rows, cls="splash-grid"),
                    H3("WhatDoTheyKnow FOI Requests", style="font-size:0.84rem;margin:12px 0 6px 0;"),
                    Div(*foi_rows, cls="splash-grid"),
                    cls="modal-card",
                ),
                id="modal-foi",
                cls="modal-backdrop",
            ),
            # 4. Council Enforcement & Renter Inquiry Report Generator Modal
            Div(
                Div(
                    Div(
                        H2("Draft Council Private Sector Housing Report", id="report-modal-title", style="font-size:1.04rem;font-weight:800;"),
                        Button("Close", id="btn-close-report", cls="btn btn-sm"),
                        style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;",
                    ),
                    P(
                        "This ready-to-send summary includes the OpenRent advert URL, Street View door check, matched EPC/HMO register records, and relevant housing statutes. You can edit the text below before copying or opening it in your email app.",
                        style="font-size:0.77rem;color:var(--text-1);margin-bottom:10px;line-height:1.45;",
                    ),
                    Textarea(
                        id="report-modal-textarea",
                        rows="15",
                        style="width:100%;font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;font-size:0.75rem;line-height:1.45;padding:10px;background:var(--bg-subtle);color:var(--text-0);border:1px solid var(--border-strong);border-radius:4px;resize:vertical;",
                    ),
                    Div(
                        Button("Copy Report Text", id="btn-copy-report", type="button", cls="btn primary"),
                        A("Open in Email App ↗", id="btn-report-mailto", href="mailto:", cls="btn"),
                        style="display:flex;gap:8px;margin-top:12px;flex-wrap:wrap;",
                    ),
                    cls="modal-card",
                ),
                id="modal-report",
                cls="modal-backdrop",
            ),
            # 5. Fullscreen Image Lightbox Modal
            Div(
                Div(
                    Div(
                        H3("Image Preview", id="lightbox-modal-title", style="font-size:0.95rem;font-weight:700;"),
                        Button("✕ Close", id="btn-close-lightbox", cls="btn btn-sm"),
                        style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;",
                    ),
                    Div(
                        Img(id="lightbox-img", src="", alt="Enlarged view", style="max-width:100%;max-height:75vh;object-fit:contain;border-radius:4px;display:block;margin:0 auto;box-shadow:var(--shadow-md);"),
                        style="background:#0a0d14;padding:8px;border-radius:4px;display:flex;align-items:center;justify-content:center;min-height:200px;",
                    ),
                    P(id="lightbox-caption", style="font-size:0.75rem;color:var(--text-1);margin-top:8px;line-height:1.4;text-align:center;"),
                    cls="modal-card",
                    style="max-width:850px;width:95vw;",
                ),
                id="modal-image-lightbox",
                cls="modal-backdrop",
            ),
            Script(NotStr(f"window.__LANDLORD_RADAR_DATA__ = {json.dumps(payload)};")),
            Script(NotStr(APP_JS)),
        ),
    )
    return "<!DOCTYPE html>\n" + to_xml(doc)


def create_app(store_path: str | Path = "data/landlord_radar.duckdb") -> FastHTML:
    """Create the live FastHTML ASGI application."""
    app = FastHTML()
    db_path = Path(store_path)

    @app.get("/")
    def index():
        conn = connect(db_path)
        try:
            payload = build_frontend_payload(conn)
        finally:
            conn.close()
        return NotStr(render_dashboard_html(payload))

    @app.get("/api/data")
    def api_data():
        conn = connect(db_path)
        try:
            payload = build_frontend_payload(conn)
        finally:
            conn.close()
        return JSONResponse(payload)

    @app.get("/api/glossary")
    def api_glossary():
        return JSONResponse({"glossary": GLOSSARY_ITEMS})

    return app


_SV_COMPARISON_IMAGES = (
    (("openrent_exterior.jpg", "openrent_ext.jpg"), "openrent_exterior.jpg", "openrent_img_rel"),
    (("target_sv.jpg", "sv_target.jpg"), "target_sv.jpg", "sv_target_img_rel"),
    (("contrast_sv.jpg", "sv_contrast.jpg"), "contrast_sv.jpg", "sv_contrast_img_rel"),
)


def attach_streetview_assets(payload: dict[str, Any], cache_dir: str | Path, assets_dir: str | Path) -> None:
    """Copy each verified listing's cached Street View photos into assets_dir/<listing_id>/
    and record their paths on its `sv_verification`.

    Covers the comparison images (advert photo, suggested house, neighbour) and the
    photos behind a door run or a house number read in the advert. A photo that isn't
    in the cache, or is too small to be an image, gets no path.
    """
    import shutil

    cache, assets = Path(cache_dir), Path(assets_dir)
    for p in payload.get("properties") or []:
        sv = p.get("sv_verification")
        lid = str(p.get("listing_id") or "")
        src_dir = cache / lid
        if not sv or not lid or not src_dir.is_dir():
            continue
        for names, dst_name, key in _SV_COMPARISON_IMAGES:
            src = next((src_dir / n for n in names if (src_dir / n).exists()), None)
            if src is None or src.stat().st_size < 256:
                continue
            (assets / lid).mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, assets / lid / dst_name)
            sv[key] = f"sv_assets/{lid}/{dst_name}"
        publish_evidence_assets(sv, lid, cache, assets)


def build_site_payload(
    store_path: str | Path,
    *,
    streetview_cache_dir: str | Path | None = None,
    scraper_db: str | Path | None = None,
    assets_dir: str | Path | None = None,
) -> dict[str, Any]:
    """The site's raw payload, built from the store alone and not yet calibrated.

    `recalibrate_payload` must run on it exactly once: it reads fields it also
    rewrites (top_p_identity, flag_kinds, refuted_flags, epc_address, ...), so a
    second pass gives different verdicts.

    With `scraper_db`, each property gets its Shadow HMO model score (the model is
    trained on this payload's calibrated verdicts). With `streetview_cache_dir` and
    `assets_dir`, the Street View photos are copied and their paths recorded.
    """
    conn = connect(Path(store_path))
    try:
        raw_payload = build_frontend_payload(conn, calibrate=False)
        for prop in raw_payload.get("properties", []):
            sv = prop.get("sv_verification")
            # verified_at is stored as UTC (store.upsert_streetview_verifications); say so.
            if sv and sv.get("verified_at") is not None:
                va = sv["verified_at"]
                va = va.isoformat() if hasattr(va, "isoformat") else str(va).replace(" ", "T")
                if not re.search(r"(Z|[+-]\d\d:\d\d)$", va):
                    va += "+00:00"
                sv["verified_at"] = va
            # Is the door Street View points at on the licence register? Looked up now,
            # against the current register keys (and the UPRN where the register gives one),
            # rather than trusted from when the check ran; None when there's no door to check.
            sel_only = bool(prop.get("flag_kinds")) and set(prop.get("flag_kinds")) <= {"no_licence_selective"}
            if sv and sv.get("inferred_door_number") is not None and prop.get("postcode_outward"):
                sv["door_licensed"] = door_licence_status(
                    conn, sv, prop.get("street_key"), prop.get("postcode_outward"),
                    include_selective=sel_only,
                )
                # Any council licence on that door, selective included: a home the council
                # has licensed is not published as having no licence, even when the let
                # looks like it needs an HMO licence instead (calibration).
                sv["door_any_licence"] = bool(sv["door_licensed"]) or (not sel_only and bool(door_licence_status(
                    conn, sv, prop.get("street_key"), prop.get("postcode_outward"), include_selective=True)))
                if sv["door_licensed"]:
                    sv["door_licence_size"] = door_licence_size(
                        conn, sv, prop.get("street_key"), prop.get("postcode_outward"),
                        include_selective=sel_only,
                    )
            # Every house Street View viewed, re-checked against the current register.
            # Selective licences included consistently with street_identity.licence_counts and door_any_licence.
            if sv and sv.get("candidate_cluster") and prop.get("postcode_outward"):
                refresh_candidate_licences(
                    conn, sv, prop.get("postcode_outward"), include_selective=True,
                )
            # Houses next door that a confirmed match's advert photo could also show.
            if sv and sv.get("status") == "confirmed_match":
                vs = view_set(
                    conn, sv, prop.get("street_key"), prop.get("postcode_outward"),
                    include_selective=True,
                )
                if vs:
                    sv["view_set"] = vs
    finally:
        conn.close()

    if scraper_db is not None and Path(scraper_db).exists():
        from .shadow_model import apply_shadow_model_to_payload

        sconn = duckdb.connect(str(scraper_db), read_only=True)
        try:
            scraper_df = sconn.execute("SELECT * EXCLUDE (is_hmo) FROM properties").fetchdf()
        finally:
            sconn.close()
        # Train on the calibrated verdicts, then copy the scores onto the raw records so the
        # published payload is calibrated exactly once.
        scored = apply_shadow_model_to_payload(
            recalibrate_payload(raw_payload),
            scraper_df,
            eval_out_path=Path(store_path).parent / "shadow_model_eval.json",
        )
        score_keys = ("shadow_model_prob", "shadow_model_signals", "shadow_model_threshold")
        scores_by_id = {
            p["listing_id"]: {k: p[k] for k in score_keys if k in p} for p in scored["properties"]
        }
        for p in raw_payload["properties"]:
            p.update(scores_by_id.get(p["listing_id"], {}))
        raw_payload["stats"]["shadow_model_eval"] = scored["stats"]["shadow_model_eval"]

    if streetview_cache_dir is not None and assets_dir is not None and Path(streetview_cache_dir).exists():
        attach_streetview_assets(raw_payload, streetview_cache_dir, assets_dir)

    # Through JSON, so every caller calibrates exactly what docs/data.json holds.
    return json.loads(json.dumps(raw_payload))


class _CouncilResolver:
    """Which council a listing is in, from EPC certificates' own local-authority labels.

    In order: the full postcode; the postcode district, if one council holds 97%+ of its
    certificates; the advert's street, if one council holds 97%+ of the certificates on
    that street in that district. Otherwise None: a district such as BS16, split between
    Bristol and South Gloucestershire, can't say which council's register applies. The
    map pin is never used: it only directs the search and isn't necessarily the home.
    """

    def __init__(self, conn: duckdb.DuckDBPyConnection):
        self.conn = conn
        try:
            conn.execute("SELECT 1 FROM epc_postcode_council LIMIT 1")
            self.ok = True
        except Exception:
            self.ok = False
        self._ow: dict[str, str | None] = {}

    def _postcode(self, pc: str) -> str | None:
        row = self.conn.execute(
            "SELECT council FROM epc_postcode_council WHERE postcode = ? ORDER BY n DESC LIMIT 1", [pc]
        ).fetchone()
        return str(row[0]) if row else None

    def street(self, street_key: str, ow: str) -> str | None:
        """The council of the advert's street, if one council holds 97%+ of its certificates."""
        rows = self.conn.execute(
            """
            SELECT c.council, sum(c.n) FROM (SELECT DISTINCT postcode_outward || ' ' || postcode_inward AS pc
                                              FROM epc_records WHERE street_key = ? AND postcode_outward = ?
                                                AND postcode_inward IS NOT NULL) s
            JOIN epc_postcode_council c ON c.postcode = s.pc GROUP BY 1 ORDER BY 2 DESC
            """,
            [street_key, ow],
        ).fetchall()
        total = sum(int(r[1]) for r in rows)
        return str(rows[0][0]) if rows and total and int(rows[0][1]) / total >= DISTRICT_COUNCIL_MAJORITY else None

    def _outward(self, ow: str) -> str | None:
        if ow not in self._ow:
            rows = self.conn.execute(
                "SELECT council, sum(n) FROM epc_postcode_council WHERE postcode LIKE ? GROUP BY 1 ORDER BY 2 DESC",
                [f"{ow} %"],
            ).fetchall()
            total = sum(int(r[1]) for r in rows)
            self._ow[ow] = str(rows[0][0]) if rows and total and int(rows[0][1]) / total >= DISTRICT_COUNCIL_MAJORITY else None
        return self._ow[ow]

    def resolve(self, outward: str | None, inward: str | None, street_key: str | None = None) -> str | None:
        if not self.ok:
            return None
        ow = (outward or "").strip().upper()
        if ow and inward and str(inward).strip():
            c = self._postcode(f"{ow} {str(inward).strip().upper()}")
            if c:
                return c
        if not ow:
            return None
        c = self._outward(ow)
        if c is None and street_key:
            c = self.street(str(street_key), ow)
        return c


REGISTER_EXTRACT_MAX = 30


def register_sources(manifest_path: Path | None = None) -> dict[str, str]:
    """{council: where our copy of its register came from} (a WhatDoTheyKnow response or
    the council's own download), from data/registers_manifest.yaml."""
    import yaml

    path = manifest_path or Path(__file__).resolve().parents[2] / "data" / "registers_manifest.yaml"
    try:
        rows = (yaml.safe_load(path.read_text()) or {}).get("registers") or []
    except OSError:
        return {}
    return {str(r["council"]): str(r["wdtk_source"]) for r in rows if r.get("council") and r.get("wdtk_source")}


def attach_register_extracts(conn: duckdb.DuckDBPyConnection, properties: list[dict[str, Any]]) -> None:
    """Give each property the licences in our copy of its council's register on the same
    street (`register_extract`), so a reader can see what the register holds rather than
    only being sent to the live one. Licence holders are pseudonymised on publishing."""
    pairs = {(p.get("council"), p.get("street_key")) for p in properties if p.get("council") and p.get("street_key")}
    if not pairs:
        return
    conn.register("_extract_pairs", pd.DataFrame(list(pairs), columns=["council", "street_key"]))
    try:
        rows = conn.execute(
            """
            SELECT l.council, l.street_key, l.licence_id, l.address_raw, l.primary_number, l.scheme,
                   l.max_persons, l.max_households, l.issued, l.expires, l.status, l.licence_holder,
                   l.snapshot_date
            FROM licences l JOIN _extract_pairs p ON p.council = l.council AND p.street_key = l.street_key
            ORDER BY l.council, l.street_key, l.primary_number NULLS LAST, l.address_raw
            """
        ).fetchall()
    finally:
        conn.unregister("_extract_pairs")
    by_street: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for (council, street, lic_id, addr, _num, scheme, persons, households, issued, expires, status,
         holder, snap) in rows:
        # Registers without reference numbers get row-index ids ("Nottingham-7"): not a licence number.
        ref = None if re.fullmatch(rf"{re.escape(str(council))}-\d+", str(lic_id)) else str(lic_id)
        by_street.setdefault((council, street), []).append({k: v for k, v in {
            "licence_ref": ref,
            "address": addr,
            "scheme": scheme,
            "max_persons": persons,
            "max_households": households,
            "issued": issued.isoformat() if issued is not None else None,
            "expires": expires.isoformat() if expires is not None else None,
            "status": status,
            "holder": holder,
            "snapshot_date": snap.isoformat() if snap is not None else None,
        }.items() if v is not None})
    for p in properties:
        found = by_street.get((p.get("council"), p.get("street_key")), [])
        p["register_extract"] = {
            "street_key": p.get("street_key"),
            "n_licences": len(found),
            "licences": found[:REGISTER_EXTRACT_MAX],
        }


def scrape_coverage_by_council(conn: duckdb.DuckDBPyConnection, resolver: _CouncilResolver) -> dict[str, Any]:
    """How many distinct scraped adverts fall in each council: where the scraper's effort lands.

    Each advert (its latest observation) gets a council the same way a published property
    does (_CouncilResolver: full postcode, then district, then street; never the map pin).
    Adverts it can't place are counted as unresolved, not guessed.
    """
    if not resolver.ok:
        return {"total_listings": 0, "unresolved_listings": 0, "by_council": []}
    # resolver.resolve's three steps (full postcode, then district, then street, each needing
    # one council to hold 97%+ of the certificates) done in bulk: one lookup per advert is
    # far too slow for every scraped advert.
    rows = conn.execute(
        """
        WITH latest AS (
            SELECT upper(trim(postcode_outward)) AS ow, upper(trim(postcode_inward)) AS iw, street_key
            FROM listings
            QUALIFY row_number() OVER (PARTITION BY listing_id ORDER BY seen DESC) = 1
        ),
        by_pc AS (SELECT postcode, arg_max(council, n) AS council FROM epc_postcode_council GROUP BY 1),
        ow_council AS (
            SELECT split_part(postcode, ' ', 1) AS ow, council, sum(n) AS n
            FROM epc_postcode_council GROUP BY 1, 2
        ),
        by_ow AS (
            SELECT ow, arg_max(council, n) AS council FROM ow_council GROUP BY ow
            HAVING max(n) >= 0.97 * sum(n)
        ),
        street_pc AS (
            SELECT DISTINCT e.street_key, e.postcode_outward AS ow,
                   e.postcode_outward || ' ' || e.postcode_inward AS pc
            FROM epc_records e
            JOIN (SELECT DISTINCT ow, street_key FROM latest) w
              ON w.ow = e.postcode_outward AND w.street_key = e.street_key
            WHERE e.postcode_inward IS NOT NULL
        ),
        street_council AS (
            SELECT s.street_key, s.ow, c.council, sum(c.n) AS n
            FROM street_pc s JOIN epc_postcode_council c ON c.postcode = s.pc GROUP BY 1, 2, 3
        ),
        by_street AS (
            SELECT street_key, ow, arg_max(council, n) AS council FROM street_council
            GROUP BY 1, 2 HAVING max(n) >= 0.97 * sum(n)
        )
        SELECT COALESCE(by_pc.council, by_ow.council, by_street.council) AS council, count(*) AS n
        FROM latest l
        LEFT JOIN by_pc ON by_pc.postcode = l.ow || ' ' || l.iw
        LEFT JOIN by_ow ON by_ow.ow = l.ow
        LEFT JOIN by_street ON by_street.ow = l.ow AND by_street.street_key = l.street_key
        GROUP BY 1
        """
    ).fetchall()
    counts = {str(c): int(n) for c, n in rows if c}
    unresolved = sum(int(n) for c, n in rows if not c)
    by_council = [{"council": c, "n_listings": n} for c, n in sorted(counts.items(), key=lambda kv: -kv[1])]
    return {
        "total_listings": sum(counts.values()) + unresolved,
        "unresolved_listings": unresolved,
        "by_council": by_council,
    }


def export_static_site(
    store_path: str | Path,
    out_dir: str | Path,
    *,
    streetview_cache_dir: str | Path | None = None,
    scraper_db: str | Path | None = None,
) -> Path:
    """Export the FastHTML application and embedded DuckDB payload to a
    self-contained static directory suitable for GitHub Pages (`spiruel.github.io`).

    out_dir/data.json is the raw payload (`build_site_payload`), to be calibrated
    once by whoever publishes it; index.html embeds the calibrated payload.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_payload = build_site_payload(
        store_path,
        streetview_cache_dir=streetview_cache_dir,
        scraper_db=scraper_db,
        assets_dir=out / "sv_assets",
    )
    html_str = render_dashboard_html(recalibrate_payload(raw_payload))
    index_path = out / "index.html"
    index_path.write_text(html_str, encoding="utf-8")
    (out / "data.json").write_text(json.dumps(raw_payload, indent=2), encoding="utf-8")
    return index_path


REGISTER_TABLE_COLUMNS = ("licence_ref", "address", "postcode", "scheme", "max_persons", "max_households",
                          "issued", "expires", "status", "holder")


def export_register_tables(
    store_path: str | Path,
    out_dir: Path,
    pub: dict[str, Any],
    name_map: dict[str, str],
    used_aliases: set[str],
    site_rel: str = "",
) -> None:
    """Write our copy of each council's register under out_dir/<council>/ for the site's
    register viewer: an index (columns, snapshot date, districts) and one file per
    postcode district, so the viewer loads a district at a time and no single file holds
    a whole register. Columnar rows to keep them small; licence holders get the same
    pseudonyms as the rest of the public data. Sets `table_path` on each register in
    `pub` to the index, relative to the site root."""
    from landlord_radar.calibration import anonymise_landlord_name
    from landlord_radar.site_api import slugify, write_register

    try:
        conn = duckdb.connect(str(store_path), read_only=True)
    except duckdb.Error as exc:  # another process holds the store: keep the last tables
        print(f"Register tables not refreshed: {exc}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    written: set[str] = set()
    try:
        for reg in pub.get("registers") or []:
            council = str(reg.get("council") or "")
            rows = conn.execute(
                """
                SELECT licence_id, address_raw,
                       CASE WHEN postcode_inward IS NOT NULL THEN postcode_outward || ' ' || postcode_inward
                            ELSE postcode_outward END,
                       scheme, max_persons, max_households, issued, expires, status, licence_holder
                FROM licences WHERE council = ?
                ORDER BY street_key NULLS LAST, primary_number NULLS LAST, address_raw
                """,
                [council],
            ).fetchall()
            if not rows:
                continue
            synthetic = re.compile(rf"{re.escape(council)}-\d+")
            table = []
            for ref, addr, pc, scheme, persons, households, issued, expires, status, holder in rows:
                table.append([
                    None if synthetic.fullmatch(str(ref)) else ref,
                    addr, pc, scheme, persons, households,
                    issued.isoformat() if issued is not None else None,
                    expires.isoformat() if expires is not None else None,
                    status,
                    anonymise_landlord_name(str(holder).strip(), name_map, used_aliases) if holder else None,
                ])
            slug = slugify(council)
            write_register(out_dir, slug, {
                "council": council,
                "snapshot_date": reg.get("snapshot_date"),
                "source_url": reg.get("source_url"),
            }, list(REGISTER_TABLE_COLUMNS), table)
            reg["table_path"] = f"{site_rel}/{slug}/index.json" if site_rel else f"{slug}/index.json"
            written.add(slug)
    finally:
        conn.close()
    for old in out_dir.iterdir():  # councils no longer published
        if old.name not in written:
            shutil.rmtree(old) if old.is_dir() else old.unlink()


def publish_site_from_store(
    store_path: str | Path,
    docs_dir: str | Path,
    public_path: str | Path,
    *,
    site_dir: str | Path | None = None,
    streetview_cache_dir: str | Path | None = None,
    scraper_db: str | Path | None = None,
) -> dict[str, Any]:
    """Re-export everything from the store and write the public data.

    The one way the public data is made (scripts/rebuild_site.py and the Street View
    batch both end here): docs_dir gets the raw payload and its photos, the payload is
    calibrated once and sanitised into public_path (the whole public payload in one
    file, for the audits and scripts; not served), and the site under site_dir (default:
    public_path's folder) gets it as the static API in api/v1/ (site_api), with the
    photos it refers to. Returns the public payload.
    """
    from landlord_radar.site_api import API_VERSION, write_static_api

    docs, public = Path(docs_dir), Path(public_path)
    site = Path(site_dir) if site_dir is not None else public.parent
    api = site / "api" / API_VERSION
    export_static_site(store_path, docs, streetview_cache_dir=streetview_cache_dir, scraper_db=scraper_db)
    raw = json.loads((docs / "data.json").read_text(encoding="utf-8"))
    name_map: dict[str, str] = {}
    used_aliases: set[str] = set()
    pub = sanitise_public_payload(recalibrate_payload(raw), name_map=name_map, used_aliases=used_aliases)
    from landlord_radar.constants import LAHS_YEAR, NATIONAL_UNLICENSED_SHARE
    from landlord_radar.street_identity import public_fit

    # Numbers the site's method text quotes, rendered from here rather than copied.
    pub["method_numbers"] = {"street_identity": public_fit(),
                             "national_unlicensed_share": NATIONAL_UNLICENSED_SHARE, "lahs_year": LAHS_YEAR}
    export_register_tables(store_path, api / "registers", pub, name_map, used_aliases,
                           site_rel=f"api/{API_VERSION}/registers")
    # Glow overlays marking where the advert photo and Street View look alike.
    from landlord_radar.similarity_map import add_match_regions
    from landlord_radar.evidence_archive import archive_public_evidence, file_sha256
    import yaml

    add_match_regions(pub, docs)
    backend_root = Path(__file__).resolve().parents[2]
    reg_hashes: dict[str, str] = {}
    manifest_path = backend_root / "data" / "registers_manifest.yaml"
    if docs.resolve().parent == backend_root.resolve() and manifest_path.exists():
        reg_rows = (yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}).get("registers") or []
        for row in reg_rows:
            c_name = row.get("council")
            rel_p = row.get("path")
            if c_name and rel_p:
                digest = file_sha256(backend_root / "data" / str(rel_p))
                if digest:
                    reg_hashes[str(c_name)] = digest
    archive_dir = (
        backend_root / "data" / "evidence_archive"
        if docs.resolve().parent == backend_root.resolve()
        else public.parent / "_evidence_archive"
    )
    raw_by_id: dict[str, dict[str, Any]] = {}
    import duckdb as _duckdb
    try:
        _sc = _duckdb.connect(str(store_path), read_only=True)
        try:
            _has_raw_sha = any(r[0] == "raw_html_sha256" for r in _sc.execute("DESCRIBE listings").fetchall())
            _sha_sel = "raw_html_sha256" if _has_raw_sha else "NULL AS raw_html_sha256"
            for r_lid, r_addr, r_desc, r_url, r_seen, r_sha in _sc.execute(
                f"""
                SELECT listing_id, address_raw, description, url, seen, {_sha_sel}
                FROM listings
                QUALIFY row_number() OVER (PARTITION BY listing_id ORDER BY seen DESC) = 1
                """
            ).fetchall():
                raw_by_id[str(r_lid)] = {
                    "title": r_addr or "",
                    "description": r_desc or "",
                    "features": "",
                    "last_seen": str(r_seen or ""),
                    "url": r_url,
                    **({"raw_html_sha256": r_sha} if r_sha else {}),
                }
        finally:
            _sc.close()
    except Exception:
        pass
    _scraper_path = Path(scraper_db) if scraper_db else (backend_root / "openrent_hmo_scraper" / "hmo_properties.db")
    if _scraper_path.exists():
        try:
            from landlord_radar.openrent import extract_listing_id
            _scr = _duckdb.connect(str(_scraper_path), read_only=True)
            try:
                _scr_cols = {r[0] for r in _scr.execute("DESCRIBE properties").fetchall()}
                _scr_sha = "raw_html_sha256" if "raw_html_sha256" in _scr_cols else "NULL AS raw_html_sha256"
                for s_url, s_title, s_desc, s_feats, s_seen, s_sha in _scr.execute(
                    f"SELECT url, title, description, features, last_seen, {_scr_sha} FROM properties"
                ).fetchall():
                    s_lid = extract_listing_id(s_url)
                    prev = raw_by_id.get(s_lid) or {}
                    raw_by_id[s_lid] = {
                        **prev,
                        "title": s_title or prev.get("title") or "",
                        "description": s_desc or prev.get("description") or "",
                        "features": s_feats or prev.get("features") or "",
                        "last_seen": str(s_seen or prev.get("last_seen") or ""),
                        "url": s_url or prev.get("url"),
                        **({"raw_html_sha256": s_sha} if s_sha else {}),
                    }
            finally:
                _scr.close()
        except Exception:
            pass
    for _p in raw.get("properties") or []:
        _lid = str(_p.get("listing_id") or "")
        if _lid and _lid not in raw_by_id:
            raw_by_id[_lid] = _p
    archive_public_evidence(
        pub.get("properties") or [],
        raw_by_id=raw_by_id,
        register_hashes=reg_hashes,
        out_dir=archive_dir,
        archived_at=pub.get("generated_at"),
    )
    public.parent.mkdir(parents=True, exist_ok=True)
    public.write_text(json.dumps(pub, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    write_static_api(pub, api)
    copy_published_assets(pub, docs, site)
    prune_unreferenced_assets(site, public)
    # docs keeps photos only for what the site shows: the alerts and held-back Street View
    # matches. Everything else Street View checked keeps its result, not its images.
    keep = {p["listing_id"] for p in pub.get("properties") or []}
    keep |= {h["listing_id"] for h in pub.get("held_back") or []
             if (h.get("sv_verification") or {}).get("status") == "confirmed_match"}
    raw = json.loads((docs / "data.json").read_text(encoding="utf-8"))  # re-read: calibration may mutate
    if drop_unpublished_images(raw, keep):
        (docs / "data.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
        (docs / "index.html").write_text(render_dashboard_html(recalibrate_payload(raw)), encoding="utf-8")
    prune_unreferenced_assets(docs, docs / "data.json", docs / "index.html", public)
    return pub
