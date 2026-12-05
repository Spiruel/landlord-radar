"""Zero-leakage trained Shadow HMO & illegal-let predictor with grouped CV and LOCO evaluation.

Trains calibrated classifiers strictly on operational, tenancy, pricing, spatial, and
leak-scrubbed text features *beyond* what determines whether a property is an HMO
(no licence register indicators, no `is_hmo` flag, no >=5 bedroom rules, and HMO/
licensing tokens scrubbed before TF-IDF). Evaluates using:
1. Landlord-grouped stratified K-fold cross-validation (`StratifiedGroupKFold`)
2. Leave-One-Council-Out cross-validation (`LeaveOneGroupOut`)
against the legacy 4-rule heuristic baseline.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import datetime as dt
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from scipy import sparse

from .constants import REGISTER_MAX_AGE_DAYS
from .normalise import normalise_address
from .openrent import extract_listing_id, parse_price
from .room_aggregation import aggregate_simultaneous_room_ads
from .schema import Listing
from .triage import compute_shadow_hmo_evasion_score

# Tokens directly encoding the target definition ("HMO", licensing, bedroom-count gates)
# MUST be stripped from title + description before NLP vectorisation to avoid target leakage.
_LEAK_SCRUB_RE = re.compile(
    r"\b(?:"
    r"hmos?|licen[cs][a-z]*|unlicen[cs][a-z]*|"
    r"shared\s+(?:house|home|flat|property|accommodation)|house\s+share|"
    r"room\s+in\s+a\s+shared|sharers?|multi[-\s]?let|"
    r"mandatory\s+licen[a-z]*|additional\s+licen[a-z]*|selective\s+licen[a-z]*|"
    r"article\s*4|\d+\s*-?\s*bed(?:room)?s?"
    r")\b",
    re.IGNORECASE,
)

_OUTWARD_RE = re.compile(r"\b([A-Z]{1,2}\d[A-Z\d]?)\b")
_GBP_RE = re.compile(r"£\s*([\d,]+(?:\.\d+)?)")
_MONTHS_RE = re.compile(r"(\d+)\s*month", re.IGNORECASE)
_BAND_MAP = {"A": 7.0, "B": 6.0, "C": 5.0, "D": 4.0, "E": 3.0, "F": 2.0, "G": 1.0}

_TEXT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("has_bills_included", re.compile(r"\b(all\s+bills\s+included|bills\s+included|inc\.?\s+bills)\b", re.I)),
    ("has_cleaner", re.compile(r"\b(cleaner|cleaning\s+included|weekly\s+clean|fortnightly\s+clean)\b", re.I)),
    ("has_ensuite", re.compile(r"\b(en[-\s]?suite)\b", re.I)),
    ("has_wifi", re.compile(r"\b(wifi|wi-fi|broadband|fibre)\b", re.I)),
    ("has_student", re.compile(r"\b(students?|academic\s+year)\b", re.I)),
    ("has_professional", re.compile(r"\b(professionals?|working\s+tenants?)\b", re.I)),
    ("has_short_let", re.compile(r"\b(short\s+let|flexible\s+stay|weekly\s+rent)\b", re.I)),
    ("has_lock_door", re.compile(r"\b(lock(?:able)?\s+(?:bedroom\s+)?door|key\s+lock|thumb\s+turn)\b", re.I)),
    ("has_company_let", re.compile(r"\b(company\s+let|rent[\s-]to[\s-]rent|corporate\s+let|r2r|serviced\s+accommodation)\b", re.I)),
    ("has_garden", re.compile(r"\b(garden|patio|yard)\b", re.I)),
    ("has_parking", re.compile(r"\b(parking|driveway|garage)\b", re.I)),
]

_COMPANY_AGENT_RE = re.compile(
    r"\b(ltd|limited|llp|properties|property|homes|lettings?|housing|student|management|estates?|group)\b",
    re.I,
)
_INITIAL_AGENT_RE = re.compile(r"^[A-Za-z][A-Za-z'-]+\s+[A-Z]\.?$")


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
    except Exception:
        pass
    return str(val).strip()


def scrub_hmo_definition_terms(text: str | None) -> str:
    """Strip explicit HMO/licensing/bedroom-count keywords before text vectorisation."""
    if not text:
        return ""
    cleaned = _LEAK_SCRUB_RE.sub(" ", str(text))
    return re.sub(r"\s+", " ", cleaned).strip()


_POSTCODE_TOKEN_RE = re.compile(r"\b[A-Z]{1,2}\d[A-Z\d]?(?:\s*\d[A-Z]{2})?\b", re.IGNORECASE)
_URL_PLACE_RE = re.compile(r"/property-to-rent/([a-z0-9-]+)/", re.IGNORECASE)


def scrub_location_terms(text: str, location: str | None, url: str | None) -> str:
    """Strip the advert's own place names and postcodes from its text.

    Town, street and postcode words describe where a listing is, not how it is let, and
    the register-derived labels are concentrated in a few councils. Left in, the model
    learns "Liverpool" or "L7" as a reason to suspect a house, which is not something
    we can show anyone as evidence about that property.
    """
    if not text:
        return ""
    words: set[str] = set()
    for src in (location or "",):
        words.update(w.lower() for w in re.findall(r"[A-Za-z]{2,}", src))
    m = _URL_PLACE_RE.search(url or "")
    if m:
        words.update(w.lower() for w in m.group(1).split("-") if len(w) >= 2)
    out = _POSTCODE_TOKEN_RE.sub(" ", text)
    if words:
        out = re.sub(
            r"\b(?:" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")\b",
            " ",
            out,
            flags=re.IGNORECASE,
        )
    return re.sub(r"\s+", " ", out).strip()


def _extract_outward(url: str | None, location: str | None) -> str:
    for src in (location or "", (url or "").replace("-", " ")):
        m = _OUTWARD_RE.findall(src.upper())
        if m:
            return m[-1]
    return ""


def parse_listing_features_json(features_raw: Any) -> dict[str, float]:
    """Parse structured key/value markers from OpenRent's `features` JSON list."""
    out: dict[str, float] = {
        "deposit_amount": math.nan,
        "feature_rent_pcm": math.nan,
        "min_tenancy_months": math.nan,
        "has_max_tenancy": 0.0,
        "furnishing_furnished": 0.0,
        "furnishing_unfurnished": 0.0,
        "available_immediately": 0.0,
        "epc_not_required": 0.0,
        "epc_declared_band_ord": 0.0,
    }
    if not features_raw:
        return out
    items: list[str]
    if isinstance(features_raw, list):
        items = [str(x) for x in features_raw]
    elif isinstance(features_raw, str):
        try:
            parsed = json.loads(features_raw)
            items = [str(x) for x in parsed] if isinstance(parsed, list) else [features_raw]
        except Exception:
            items = [features_raw]
    else:
        return out

    for item in items:
        low = item.lower().strip()
        if low.startswith("deposit:"):
            m = _GBP_RE.search(item)
            if m:
                out["deposit_amount"] = float(m.group(1).replace(",", ""))
        elif low.startswith("rent pcm:"):
            m = _GBP_RE.search(item)
            if m:
                out["feature_rent_pcm"] = float(m.group(1).replace(",", ""))
        elif "minimum tenancy" in low or "minimumtenancy" in low:
            m = _MONTHS_RE.search(item)
            if m:
                out["min_tenancy_months"] = float(m.group(1))
        elif low.startswith("maximum tenancy"):
            out["has_max_tenancy"] = 1.0
        elif low.startswith("furnishing:"):
            if "unfurnished" in low:
                out["furnishing_unfurnished"] = 1.0
            elif "furnished" in low:
                out["furnishing_furnished"] = 1.0
        elif low.startswith("available from:") and ("today" in low or "now" in low):
            out["available_immediately"] = 1.0
        elif "epc not required" in low:
            out["epc_not_required"] = 1.0
        elif low.startswith("epc rating:"):
            band = item.split(":", 1)[1].strip().upper()[:1]
            out["epc_declared_band_ord"] = _BAND_MAP.get(band, 0.0)
    return out


def compute_corpus_statistics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute strictly label-free corpus statistics (outward medians, spatial density, agent counts)."""
    rents_by_outward: dict[str, list[float]] = {}
    rpb_by_outward: dict[str, list[float]] = {}
    all_rents: list[float] = []
    all_rpb: list[float] = []
    agent_listings: Counter[str] = Counter()
    agent_outwards: dict[str, set[str]] = {}
    grid_counts: Counter[tuple[int, int]] = Counter()

    outwards: list[str] = []
    grids: list[tuple[int, int] | None] = []
    agents: list[str] = []

    for row in df.to_dict("records"):
        ow = _extract_outward(row.get("url"), row.get("location"))
        outwards.append(ow)
        rent = parse_price(row.get("price"))
        beds = row.get("bedrooms")
        if rent is not None and 50.0 <= rent <= 30000.0:
            all_rents.append(rent)
            if ow:
                rents_by_outward.setdefault(ow, []).append(rent)
            if beds is not None and pd.notna(beds) and float(beds) >= 1.0:
                rpb = rent / float(beds)
                all_rpb.append(rpb)
                if ow:
                    rpb_by_outward.setdefault(ow, []).append(rpb)
        agent = re.sub(r"\s+", " ", _clean_str(row.get("landlord_name")))
        agents.append(agent)
        if agent and agent != "Unattributed Agent":
            agent_listings[agent] += 1
            if ow:
                agent_outwards.setdefault(agent, set()).add(ow)
        lat = row.get("lat")
        lng = row.get("lng")
        if lat is not None and lng is not None and pd.notna(lat) and pd.notna(lng):
            cell = (int(round(float(lat) / 0.00225)), int(round(float(lng) / 0.0036)))
            grid_counts[cell] += 1
            grids.append(cell)
        else:
            grids.append(None)

    global_rent_med = float(np.median(all_rents)) if all_rents else 1200.0
    global_rpb_med = float(np.median(all_rpb)) if all_rpb else 550.0
    outward_rent_med = {k: float(np.median(v)) for k, v in rents_by_outward.items() if len(v) >= 5}
    outward_rpb_med = {k: float(np.median(v)) for k, v in rpb_by_outward.items() if len(v) >= 5}

    return {
        "global_rent_med": global_rent_med,
        "global_rpb_med": global_rpb_med,
        "outward_rent_med": outward_rent_med,
        "outward_rpb_med": outward_rpb_med,
        "agent_listings": agent_listings,
        "agent_outwards": {k: len(v) for k, v in agent_outwards.items()},
        "grid_counts": grid_counts,
        "_row_outwards": outwards,
        "_row_grids": grids,
        "_row_agents": agents,
    }


def extract_shadow_features(
    df: pd.DataFrame,
    *,
    corpus_stats: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Build numeric/structural DataFrame and leak-scrubbed text list for every row in `df`."""
    stats = corpus_stats if corpus_stats is not None else compute_corpus_statistics(df)
    global_rent_med = stats["global_rent_med"]
    global_rpb_med = stats["global_rpb_med"]
    outward_rent_med = stats["outward_rent_med"]
    outward_rpb_med = stats["outward_rpb_med"]
    agent_listings = stats["agent_listings"]
    agent_outwards = stats["agent_outwards"]
    grid_counts = stats["grid_counts"]

    records: list[dict[str, float]] = []
    scrubbed_texts: list[str] = []

    sim_agg = aggregate_simultaneous_room_ads(df, window_days=45, grid_decimals=4, min_rooms=3)
    sim_counts = [int(x or 0) for x in sim_agg["simultaneous_room_count"].tolist()]

    for row_idx, row in enumerate(df.to_dict("records")):
        ow = _extract_outward(row.get("url"), row.get("location"))
        fdict = parse_listing_features_json(row.get("features"))
        rent = parse_price(row.get("price"))
        feat_rent = fdict["feature_rent_pcm"]
        eff_rent = rent if rent is not None else (feat_rent if not math.isnan(feat_rent) else global_rent_med)

        beds_raw = row.get("bedrooms")
        beds = float(beds_raw) if (beds_raw is not None and pd.notna(beds_raw) and float(beds_raw) > 0) else 1.0
        baths_raw = row.get("bathrooms")
        baths = float(baths_raw) if (baths_raw is not None and pd.notna(baths_raw) and float(baths_raw) > 0) else 1.0

        dep = fdict["deposit_amount"]
        dep_missing = 1.0 if math.isnan(dep) else 0.0
        weekly_rent = max(eff_rent * 12.0 / 52.0, 1.0)
        dep_weeks = (dep / weekly_rent) if not math.isnan(dep) else 5.0
        dep_ratio = (dep / max(eff_rent, 1.0)) if not math.isnan(dep) else 1.15

        price_ratio = (
            (rent / max(feat_rent, 1.0))
            if (rent is not None and not math.isnan(feat_rent) and feat_rent > 0)
            else 1.0
        )

        ow_rent = outward_rent_med.get(ow, global_rent_med)
        ow_rpb = outward_rpb_med.get(ow, global_rpb_med)
        rpb = eff_rent / max(beds, 1.0)

        min_ten = fdict["min_tenancy_months"]
        min_ten_missing = 1.0 if math.isnan(min_ten) else 0.0
        eff_min_ten = min_ten if not math.isnan(min_ten) else 6.0

        epc_ord = fdict["epc_declared_band_ord"]
        if epc_ord == 0.0 and row.get("epc_rating"):
            epc_ord = _BAND_MAP.get(str(row["epc_rating"]).strip().upper()[:1], 0.0)

        ptype = str(row.get("property_type") or "").lower()
        lat = row.get("lat")
        lng = row.get("lng")
        if lat is not None and lng is not None and pd.notna(lat) and pd.notna(lng):
            cell = (int(round(float(lat) / 0.00225)), int(round(float(lng) / 0.0036)))
            density_250m = float(max(0, grid_counts.get(cell, 1) - 1))
        else:
            density_250m = 0.0

        agent = re.sub(r"\s+", " ", _clean_str(row.get("landlord_name")))
        n_agent = float(agent_listings.get(agent, 1)) if (agent and agent != "Unattributed Agent") else 1.0
        n_agent_ow = float(agent_outwards.get(agent, 1)) if (agent and agent != "Unattributed Agent") else 1.0

        raw_title = str(row.get("title") or "")
        raw_desc = str(row.get("description") or "")
        loc_raw = _clean_str(row.get("location"))
        url_raw = _clean_str(row.get("url"))
        scrub_title = scrub_location_terms(scrub_hmo_definition_terms(raw_title), loc_raw, url_raw)
        scrub_desc = scrub_location_terms(scrub_hmo_definition_terms(raw_desc), loc_raw, url_raw)
        full_scrub = f"{scrub_title} {scrub_desc}".strip()
        scrubbed_texts.append(full_scrub)

        desc_len = float(len(scrub_desc))
        n_alpha = max(1.0, float(sum(1 for ch in scrub_desc if ch.isalpha())))
        upper_ratio = float(sum(1 for ch in scrub_desc if ch.isupper())) / n_alpha
        digit_ratio = float(sum(1 for ch in scrub_desc if ch.isdigit())) / max(1.0, desc_len)

        feat_row: dict[str, float] = {
            "rent_pcm": float(eff_rent),
            "log_rent_pcm": math.log1p(max(0.0, eff_rent)),
            "price_vs_feature_rent_ratio": min(3.0, max(0.05, float(price_ratio))),
            "rent_vs_outward_median": min(4.0, max(0.05, float(eff_rent / max(ow_rent, 1.0)))),
            "rent_per_bed_vs_outward_median": min(4.0, max(0.05, float(rpb / max(ow_rpb, 1.0)))),
            "deposit_weeks": min(10.0, max(0.0, float(dep_weeks))),
            "deposit_to_rent_ratio": min(2.5, max(0.0, float(dep_ratio))),
            "deposit_missing": dep_missing,
            "is_tiny_deposit": 1.0 if (dep_missing == 0.0 and dep_weeks < 2.0) else 0.0,
            "is_over_cap_deposit": 1.0 if (dep_missing == 0.0 and dep_weeks > 5.2) else 0.0,
            "min_tenancy_months": min(36.0, max(0.0, float(eff_min_ten))),
            "min_tenancy_missing": min_ten_missing,
            "is_short_tenancy": 1.0 if (min_ten_missing == 0.0 and eff_min_ten <= 6.0) else 0.0,
            "has_max_tenancy": fdict["has_max_tenancy"],
            "furnishing_furnished": fdict["furnishing_furnished"],
            "furnishing_unfurnished": fdict["furnishing_unfurnished"],
            "available_immediately": fdict["available_immediately"],
            "epc_not_required": fdict["epc_not_required"],
            "epc_declared_band_ord": epc_ord,
            "bathrooms": min(12.0, baths),
            "beds_per_bathroom": min(10.0, beds / max(baths, 1.0)),
            "is_flat": 1.0 if "flat" in ptype or "studio" in ptype else 0.0,
            "is_house": 1.0 if "house" in ptype or "terraced" in ptype or "semi" in ptype or "detached" in ptype else 0.0,
            "local_listing_density_250m": math.log1p(density_250m),
            "log_agent_corpus_listings": math.log1p(n_agent),
            "agent_outward_count": min(30.0, n_agent_ow),
            "agent_name_is_initial": 1.0 if _INITIAL_AGENT_RE.match(agent) else 0.0,
            "agent_name_is_company": 1.0 if _COMPANY_AGENT_RE.search(agent) else 0.0,
            "desc_len_log": math.log1p(desc_len),
            "title_len": float(len(scrub_title)),
            "upper_ratio": min(1.0, upper_ratio),
            "digit_ratio": min(1.0, digit_ratio),
            "simultaneous_room_count": min(20.0, float(sim_counts[row_idx])),
            "has_simultaneous_room_cluster": 1.0 if sim_counts[row_idx] >= 3 else 0.0,
        }
        for fname, pat in _TEXT_PATTERNS:
            feat_row[fname] = 1.0 if pat.search(full_scrub) else 0.0

        records.append(feat_row)

    return pd.DataFrame(records), scrubbed_texts, stats


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error across uniformly spaced probability bins."""
    if len(y_true) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob <= hi if hi == 1.0 else y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return round(ece, 4)


def compute_precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    if len(y_true) == 0 or k <= 0:
        return 0.0
    order = np.argsort(-y_score)[: min(k, len(y_true))]
    return round(float(np.mean(y_true[order])), 4)


_FEATURE_PLAIN_DESCRIPTIONS: dict[str, tuple[str, bool]] = {
    "rent_per_bed_vs_outward_median": ("Room-equivalent rent well below local postcode median", False),
    "rent_vs_outward_median": ("Whole-advert rent distorts vs local postcode median", False),
    "price_vs_feature_rent_ratio": ("Advertised rent differs from stated Rent PCM field", False),
    "deposit_weeks": ("Short/low deposit (< 2–4 weeks of rent)", False),
    "is_tiny_deposit": ("Nominal tiny deposit (< 2 weeks' rent)", True),
    "is_over_cap_deposit": ("Deposit above 5-week Tenant Fees Act norm", True),
    "epc_not_required": ("Listing claims 'EPC Not Required'", True),
    "is_short_tenancy": ("Short minimum tenancy preference (<= 6 months)", True),
    "beds_per_bathroom": ("High bedrooms-to-bathrooms ratio", True),
    "has_cleaner": ("Advertises communal/weekly cleaner service", True),
    "has_bills_included": ("Bills-included room-let pricing pattern", True),
    "has_ensuite": ("En-suite / subdivided room phrasing", True),
    "has_lock_door": ("Individual bedroom lock phrasing", True),
    "has_student": ("Student multi-let target audience", True),
    "has_wifi": ("Included communal broadband/WiFi", True),
    "log_agent_corpus_listings": ("Operates a larger multi-listing portfolio", True),
    "agent_outward_count": ("Advertises across multiple postcode districts", True),
    "local_listing_density_250m": ("Located in high-density HMO corridor", True),
    "furnishing_furnished": ("Furnished let operational profile", True),
    "simultaneous_room_count": ("Multiple simultaneous room ads at same building pin", True),
    "has_simultaneous_room_cluster": ("Co-occurring single-room adverts by same operator", True),
}


@dataclass
class ShadowModelArtifacts:
    eval_report: dict[str, Any]
    scored_discoveries: list[dict[str, Any]] = field(default_factory=list)
    prob_by_listing_id: dict[str, float] = field(default_factory=dict)
    signals_by_listing_id: dict[str, list[str]] = field(default_factory=dict)


def _fit_and_predict_fold(
    X_num_train: pd.DataFrame,
    texts_train: list[str],
    y_train: np.ndarray,
    X_num_val: pd.DataFrame,
    texts_val: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, LogisticRegression, StandardScaler, TfidfVectorizer, np.ndarray]:
    scaler = StandardScaler()
    num_tr = scaler.fit_transform(X_num_train.to_numpy(dtype=np.float64))
    num_va = scaler.transform(X_num_val.to_numpy(dtype=np.float64))

    vec = TfidfVectorizer(
        max_features=260,
        ngram_range=(1, 2),
        min_df=max(2, min(5, len(texts_train) // 30)),
        sublinear_tf=True,
        stop_words="english",
    )
    tf_tr = vec.fit_transform(texts_train)
    tf_va = vec.transform(texts_val)

    X_tr_lr = sparse.hstack([sparse.csr_matrix(num_tr), tf_tr], format="csr")
    X_va_lr = sparse.hstack([sparse.csr_matrix(num_va), tf_va], format="csr")

    lr = LogisticRegression(C=0.45, class_weight="balanced", max_iter=1000, random_state=42)
    lr.fit(X_tr_lr, y_train)
    p_lr = lr.predict_proba(X_va_lr)[:, 1]

    n_svd = min(20, max(2, tf_tr.shape[1] - 1), max(2, tf_tr.shape[0] - 2))
    if tf_tr.shape[1] >= 4 and len(y_train) >= 30:
        svd = TruncatedSVD(n_components=n_svd, random_state=42)
        svd_tr = svd.fit_transform(tf_tr)
        svd_va = svd.transform(tf_va)
        X_tr_hgb = np.hstack([num_tr, svd_tr])
        X_va_hgb = np.hstack([num_va, svd_va])
    else:
        X_tr_hgb = num_tr
        X_va_hgb = num_va

    pos_frac = float(np.mean(y_train))
    sample_w = np.where(y_train == 1, (1.0 - pos_frac) / max(pos_frac, 1e-3), 1.0)
    hgb = HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.05,
        max_iter=150,
        min_samples_leaf=max(5, min(20, len(y_train) // 12)),
        random_state=42,
    )
    hgb.fit(X_tr_hgb, y_train, sample_weight=sample_w)
    p_hgb = hgb.predict_proba(X_va_hgb)[:, 1]

    p_blend = 0.55 * p_lr + 0.45 * p_hgb
    return p_lr, p_hgb, p_blend, lr, scaler, vec, num_va


def _heuristic_scores_for_df(df: pd.DataFrame) -> np.ndarray:
    scores = []
    for row in df.to_dict("records"):
        url = str(row.get("url") or "")
        lid = extract_listing_id(url)
        rent = parse_price(row.get("price"))
        beds = row.get("bedrooms")
        beds_int = int(beds) if (beds is not None and pd.notna(beds)) else None
        title = str(row.get("title") or "")
        desc = str(row.get("description") or "")
        agent_raw = _clean_str(row.get("landlord_name"))
        listing = Listing(
            listing_id=lid,
            address=normalise_address(_clean_str(row.get("location")) or title),
            rent_pcm=rent,
            bedrooms=beds_int,
            description=desc,
            url=url,
            agent=agent_raw or None,
            source="openrent",
            seen=dt.date.today(),
        )
        sc, _, _ = compute_shadow_hmo_evasion_score(listing)
        scores.append(sc / 100.0)
    return np.asarray(scores, dtype=np.float64)


def _explain_lr_contributions(
    lr: LogisticRegression,
    num_cols: list[str],
    vec: TfidfVectorizer,
    num_row_scaled: np.ndarray,
    tfidf_row: sparse.csr_matrix,
    raw_row: pd.Series,
    top_k: int = 4,
) -> list[str]:
    coefs = lr.coef_[0]
    n_num = len(num_cols)
    num_contribs = coefs[:n_num] * num_row_scaled

    explanations: list[tuple[float, str]] = []
    for idx, col in enumerate(num_cols):
        val = float(num_contribs[idx])
        if val <= 0.08:
            continue
        desc_info = _FEATURE_PLAIN_DESCRIPTIONS.get(col)
        if desc_info:
            label, _ = desc_info
            if col == "deposit_weeks" and not math.isnan(raw_row.get("deposit_weeks", math.nan)):
                label = f"Deposit ratio: {raw_row['deposit_weeks']:.1f} weeks of rent"
            elif col == "rent_per_bed_vs_outward_median":
                ratio = float(raw_row.get("rent_per_bed_vs_outward_median", 1.0))
                if ratio < 0.85:
                    label = f"Rent/bed {(1.0 - ratio) * 100:.0f}% below outward postcode median"
                else:
                    label = f"Rent/bed pattern differs ({ratio:.2f}x local median)"
            elif col == "beds_per_bathroom":
                label = f"High bedroom-to-bathroom crowding ({raw_row.get('beds_per_bathroom', 1.0):.1f} beds/bath)"
            explanations.append((val, label))

    vocab_rev = {idx: term for term, idx in vec.vocabulary_.items()}
    coo = tfidf_row.tocoo()
    text_terms: list[tuple[float, str]] = []
    for j, tval in zip(coo.col, coo.data):
        c = float(coefs[n_num + j] * tval)
        if c > 0.05 and j in vocab_rev:
            text_terms.append((c, f"Operational text clue: '{vocab_rev[j]}'"))
    text_terms.sort(reverse=True)
    # Single advert words ("beautiful", "high") still feed the model, but they are not an
    # explanation a reader can check, so only structured reasons are published.
    del text_terms
    explanations.sort(key=lambda x: -x[0])
    return [lbl for _, lbl in explanations[:top_k]]


def train_evaluate_and_score_shadow_model(
    scraper_df: pd.DataFrame,
    labelled_records: list[dict[str, Any]],
    *,
    active_councils: set[str],
    eval_out_path: Path | None = None,
    max_discoveries: int = 30,
) -> ShadowModelArtifacts:
    """Run zero-leakage grouped CV + LOCO evaluation, compare to 4-rule heuristic,
    fit final calibrated model, and surface high-confidence unindexed/flat discoveries.
    """
    if scraper_df.empty or not labelled_records:
        return ShadowModelArtifacts(eval_report={"status": "insufficient_data"})

    df = scraper_df.copy()
    df["listing_id"] = df["url"].map(extract_listing_id)
    df = df.drop_duplicates(subset=["listing_id"], keep="last").reset_index(drop=True)

    X_num_all, texts_all, _ = extract_shadow_features(df)
    num_cols = list(X_num_all.columns)

    by_lid = {str(p["listing_id"]): p for p in labelled_records}

    # Build labelled mask restricted to active-register councils (verified check ground truth)
    label_rows: list[int] = []
    y_vals: list[int] = []
    groups_landlord: list[str] = []
    groups_council: list[str] = []
    heur_list: list[float] = []

    for idx, row in enumerate(df.to_dict("records")):
        lid = str(row["listing_id"])
        rec = by_lid.get(lid)
        agent_raw = re.sub(r"\s+", " ", _clean_str(row.get("landlord_name")))
        street_grp = str((rec or {}).get("street_key") or (rec or {}).get("address") or lid).lower()
        grp_l = agent_raw.lower() if (agent_raw and agent_raw != "Unattributed Agent") else f"street:{street_grp}"

        if rec is not None:
            council_raw = str(rec.get("council") or "").strip()
            council_parts = [c.strip() for c in council_raw.replace(", City of", "\x00City of").split(",")]
            council_clean = next(
                (c.replace("\x00City of", ", City of") for c in council_parts if c.replace("\x00City of", ", City of") in active_councils),
                None,
            )
            if council_clean is None:
                continue
            tier = str(rec.get("verdict_tier") or "")
            p_stat = float(rec.get("p_statutory") or 0.0)
            flag_kinds = rec.get("flag_kinds") or []
            has_stat = any(
                k in ("no_licence_mandatory", "no_licence_additional", "no_licence_selective", "mees_breach", "lapsed_licence", "over_occupancy")
                for k in flag_kinds
            )
            has_hmo_or_mees = any(
                k in ("no_licence_mandatory", "no_licence_additional", "mees_breach", "lapsed_licence", "over_occupancy")
                for k in flag_kinds
            )
            reg_age = rec.get("register_age_days")
            active_reg = reg_age is None or int(reg_age) <= REGISTER_MAX_AGE_DAYS
            max_hmo_score = max(
                (
                    float(r.get("score") or 0.0)
                    for r in (rec.get("reasons_parsed") or [])
                    if r.get("kind") in ("no_licence_mandatory", "no_licence_additional", "mees_breach")
                ),
                default=0.0,
            )
            if (
                (tier in ("likely_illegal", "high_priority") and has_stat and p_stat >= 0.55)
                or (has_stat and p_stat >= 0.70)
                or (
                    active_reg
                    and has_hmo_or_mees
                    and council_clean != "Sheffield"
                    and rec.get("street_alternative_status") != "weaker_match"
                    and max_hmo_score >= 0.30
                )
            ):
                y = 1
            elif p_stat == 0.0 and tier in ("downgraded", "needs_review"):
                y = 0
            else:
                continue
        else:
            # Unflagged audited rows from covered postcodes -> negative (compliant / no statutory flag raised)
            # Only sample rows whose outward matches an active council already observed in labelled_records.
            continue

        label_rows.append(idx)
        y_vals.append(y)
        groups_landlord.append(grp_l)
        groups_council.append(council_clean)

    # Also add audited compliant listings from covered active councils present in hmo_properties.db
    # (match outward code to active council via known outward -> council map from labelled_records)
    ow_to_active_council: dict[str, str] = {}
    for p in labelled_records:
        ow = str(p.get("postcode_outward") or "").strip().upper()
        c_raw = str(p.get("council") or "").strip()
        if ow and c_raw in active_councils:
            ow_to_active_council.setdefault(ow, c_raw)

    flagged_ids = set(by_lid.keys())
    neg_candidates: list[tuple[int, str, str]] = []
    for idx, row in enumerate(df.to_dict("records")):
        lid = str(row["listing_id"])
        if lid in flagged_ids:
            continue
        ow = _extract_outward(row.get("url"), row.get("location"))
        ac = ow_to_active_council.get(ow)
        if not ac:
            continue
        agent_raw = re.sub(r"\s+", " ", _clean_str(row.get("landlord_name")))
        grp_l = agent_raw.lower() if (agent_raw and agent_raw != "Unattributed Agent") else f"row:{lid}"
        neg_candidates.append((idx, grp_l, ac))

    # Deterministic stride subsample of negatives to avoid drowning positives while keeping realistic prevalence
    if len(neg_candidates) > 1800:
        step = max(1, len(neg_candidates) // 1800)
        neg_candidates = neg_candidates[::step][:1800]

    for idx, grp_l, ac in neg_candidates:
        label_rows.append(idx)
        y_vals.append(0)
        groups_landlord.append(grp_l)
        groups_council.append(ac)

    if len(label_rows) < 40 or sum(y_vals) < 10:
        return ShadowModelArtifacts(eval_report={"status": "insufficient_positives", "n_pos": sum(y_vals), "n_total": len(y_vals)})

    df_lab = df.iloc[label_rows].reset_index(drop=True)
    X_lab_num = X_num_all.iloc[label_rows].reset_index(drop=True)
    texts_lab = [texts_all[i] for i in label_rows]
    y_arr = np.asarray(y_vals, dtype=np.int32)
    grp_l_arr = np.asarray(groups_landlord)
    grp_c_arr = np.asarray(groups_council)
    heur_probs = _heuristic_scores_for_df(df_lab)

    # 1. Landlord-Grouped Stratified K-Fold CV (zero landlord overlap across folds)
    n_unique_pos_groups = len(set(grp_l_arr[y_arr == 1]))
    n_splits = min(5, max(2, n_unique_pos_groups))
    sgkf = StratifiedGroupKFold(n_splits=n_splits)

    oof_lr = np.zeros(len(y_arr), dtype=np.float64)
    oof_hgb = np.zeros(len(y_arr), dtype=np.float64)
    oof_blend = np.zeros(len(y_arr), dtype=np.float64)
    fold_of = np.full(len(y_arr), -1, dtype=np.int64)

    for fold_no, (tr_idx, va_idx) in enumerate(sgkf.split(X_lab_num, y_arr, grp_l_arr)):
        if len(np.unique(y_arr[tr_idx])) < 2:
            continue
        fold_of[va_idx] = fold_no
        # Zero landlord leakage verified by construction
        assert set(grp_l_arr[tr_idx]).isdisjoint(set(grp_l_arr[va_idx]))
        p_lr, p_hgb, p_blend, _, _, _, _ = _fit_and_predict_fold(
            X_lab_num.iloc[tr_idx],
            [texts_lab[i] for i in tr_idx],
            y_arr[tr_idx],
            X_lab_num.iloc[va_idx],
            [texts_lab[i] for i in va_idx],
        )
        oof_lr[va_idx] = p_lr
        oof_hgb[va_idx] = p_hgb
        oof_blend[va_idx] = p_blend

    # Platt calibration on clipped logit(oof_blend)
    oof_clipped = np.clip(oof_blend, 1e-4, 1.0 - 1e-4)
    oof_logits = np.log(oof_clipped / (1.0 - oof_clipped)).reshape(-1, 1)
    platt = LogisticRegression(C=1.0, max_iter=500)
    platt.fit(oof_logits, y_arr)  # for scoring unlabelled listings
    # The reported calibration (Brier, ECE) and the labelled listings' own scores use a
    # Platt fitted without their fold: fitting it on every out-of-fold score and then
    # scoring those same rows would make the calibration look better than it is.
    oof_cal = platt.predict_proba(oof_logits)[:, 1]
    for f in np.unique(fold_of[fold_of >= 0]):
        held, rest = fold_of == f, (fold_of >= 0) & (fold_of != f)
        if len(np.unique(y_arr[rest])) < 2:
            continue
        pf = LogisticRegression(C=1.0, max_iter=500).fit(oof_logits[rest], y_arr[rest])
        oof_cal[held] = pf.predict_proba(oof_logits[held])[:, 1]
    # Labelled listings are scored out-of-fold: the final model has seen their labels,
    # so its in-sample score would just echo the verdict it was trained on.
    oof_by_lid = {
        str(df_lab.iloc[i]["listing_id"]): round(float(oof_cal[i]), 4) for i in range(len(oof_cal))
    }

    # 2. Leave-One-Council-Out CV across councils having both positives & negatives
    logo = LeaveOneGroupOut()
    loco_probs = np.full(len(y_arr), np.nan, dtype=np.float64)
    per_council_loco: list[dict[str, Any]] = []
    for tr_idx, va_idx in logo.split(X_lab_num, y_arr, grp_c_arr):
        if len(np.unique(y_arr[va_idx])) < 2 or len(np.unique(y_arr[tr_idx])) < 2:
            continue
        _, _, p_bl, _, _, _, _ = _fit_and_predict_fold(
            X_lab_num.iloc[tr_idx],
            [texts_lab[i] for i in tr_idx],
            y_arr[tr_idx],
            X_lab_num.iloc[va_idx],
            [texts_lab[i] for i in va_idx],
        )
        loco_probs[va_idx] = p_bl
        c_name = str(grp_c_arr[va_idx[0]])
        per_council_loco.append({
            "council": c_name,
            "n_pos": int(np.sum(y_arr[va_idx])),
            "n_total": int(len(va_idx)),
            "pr_auc": round(float(average_precision_score(y_arr[va_idx], p_bl)), 4),
            "roc_auc": round(float(roc_auc_score(y_arr[va_idx], p_bl)), 4),
        })

    loco_mask = ~np.isnan(loco_probs)
    loco_pr_auc = round(float(average_precision_score(y_arr[loco_mask], loco_probs[loco_mask])), 4) if np.any(loco_mask) else None
    loco_roc_auc = round(float(roc_auc_score(y_arr[loco_mask], loco_probs[loco_mask])), 4) if np.any(loco_mask) else None

    # Operating threshold targeting >= 0.70 held-out precision
    operating_thresh = 0.75
    best_recall_at_p70 = 0.0
    total_pos = max(1, int(np.sum(y_arr)))
    for thr in sorted(set(np.round(oof_cal, 2))):
        pred = oof_cal >= thr
        if np.sum(pred) >= 3:
            prec = float(np.mean(y_arr[pred]))
            rec = float(np.sum(y_arr[pred])) / total_pos
            if prec >= 0.70 and rec >= best_recall_at_p70:
                best_recall_at_p70 = rec
                operating_thresh = max(0.65, float(thr))
                break

    # Fit final model on ALL labelled rows to extract global top weights + score entire corpus
    _, _, _, final_lr, final_scaler, final_vec, _ = _fit_and_predict_fold(
        X_lab_num, texts_lab, y_arr, X_lab_num, texts_lab
    )
    num_all_scaled = final_scaler.transform(X_num_all.to_numpy(dtype=np.float64))
    tf_all = final_vec.transform(texts_all)
    X_all_lr = sparse.hstack([sparse.csr_matrix(num_all_scaled), tf_all], format="csr")
    raw_p_lr_all = final_lr.predict_proba(X_all_lr)[:, 1]

    # Also compute final HGB over full labelled set
    n_svd_full = min(20, max(2, tf_all.shape[1] - 1), max(2, len(texts_lab) - 2))
    if tf_all.shape[1] >= 4:
        svd_full = TruncatedSVD(n_components=n_svd_full, random_state=42)
        svd_full.fit(final_vec.transform(texts_lab))
        num_lab_scaled = final_scaler.transform(X_lab_num.to_numpy(dtype=np.float64))
        X_lab_hgb = np.hstack([num_lab_scaled, svd_full.transform(final_vec.transform(texts_lab))])
        X_all_hgb = np.hstack([num_all_scaled, svd_full.transform(tf_all)])
    else:
        num_lab_scaled = final_scaler.transform(X_lab_num.to_numpy(dtype=np.float64))
        X_lab_hgb = num_lab_scaled
        X_all_hgb = num_all_scaled

    pos_frac_full = float(np.mean(y_arr))
    sample_w_full = np.where(y_arr == 1, (1.0 - pos_frac_full) / max(pos_frac_full, 1e-3), 1.0)
    final_hgb = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.05, max_iter=150, min_samples_leaf=20, random_state=42
    )
    final_hgb.fit(X_lab_hgb, y_arr, sample_weight=sample_w_full)
    raw_p_hgb_all = final_hgb.predict_proba(X_all_hgb)[:, 1]

    raw_blend_all = np.clip(0.55 * raw_p_lr_all + 0.45 * raw_p_hgb_all, 1e-4, 1.0 - 1e-4)
    logits_all = np.log(raw_blend_all / (1.0 - raw_blend_all)).reshape(-1, 1)
    cal_probs_all = platt.predict_proba(logits_all)[:, 1]

    prob_by_lid: dict[str, float] = {}
    signals_by_lid: dict[str, list[str]] = {}
    scored_discoveries: list[dict[str, Any]] = []

    coefs = final_lr.coef_[0]
    top_feat_idx = np.argsort(-np.abs(coefs[: len(num_cols)]))[:8]
    top_global_features = [
        {"feature": num_cols[i], "weight": round(float(coefs[i]), 3)}
        for i in top_feat_idx
    ]

    for idx, row in enumerate(df.to_dict("records")):
        lid = str(row["listing_id"])
        p_val = oof_by_lid.get(lid, round(float(cal_probs_all[idx]), 4))
        prob_by_lid[lid] = p_val
        signals = _explain_lr_contributions(
            final_lr,
            num_cols,
            final_vec,
            num_all_scaled[idx],
            tf_all[idx],
            X_num_all.iloc[idx],
            top_k=4,
        )
        signals_by_lid[lid] = signals

        # Identify high-precision discoveries outside active-register flags (e.g., unindexed councils or flats)
        rec = by_lid.get(lid)
        is_already_strong = rec is not None and rec.get("verdict_tier") in ("likely_illegal", "high_priority")
        if not is_already_strong and p_val >= operating_thresh and len(signals) >= 2:
            lat = row.get("lat")
            lng = row.get("lng")
            if lat is None or lng is None or pd.isna(lat) or pd.isna(lng):
                continue
            beds_val = row.get("bedrooms")
            rent_val = parse_price(row.get("price"))
            ow = _extract_outward(row.get("url"), row.get("location"))
            addr_obj = normalise_address(str(row.get("location") or row.get("title") or ""))
            scored_discoveries.append({
                "listing_id": lid,
                "url": str(row.get("url") or ""),
                "address": str(row.get("location") or row.get("title") or addr_obj.raw),
                "postcode_outward": ow or addr_obj.postcode_outward or "",
                "street_key": addr_obj.street_key or "",
                "bedrooms": int(beds_val) if (beds_val is not None and pd.notna(beds_val)) else None,
                "rent_pcm": float(rent_val) if rent_val is not None else None,
                "agent_name": re.sub(r"\s+", " ", _clean_str(row.get("landlord_name"))) or "Unattributed Agent",
                "lat": round(float(lat), 6),
                "lng": round(float(lng), 6),
                "property_type": str(row.get("property_type") or ""),
                "shadow_model_prob": p_val,
                "shadow_model_signals": signals,
            })

    scored_discoveries.sort(key=lambda x: -x["shadow_model_prob"])
    scored_discoveries = scored_discoveries[:max_discoveries]

    at_thr = oof_cal >= operating_thresh
    precision_at_thr = round(float(np.mean(y_arr[at_thr])), 4) if np.any(at_thr) else None

    eval_report = {
        "status": "trained_and_evaluated",
        "model_family": "Platt-calibrated HistGradientBoosting + Leak-Scrubbed Logistic Regression + TF-IDF",
        "validation_protocols": ["5-fold Landlord-Grouped Stratified CV", "Leave-One-Council-Out CV"],
        "n_corpus": int(len(df)),
        "n_labelled": int(len(y_arr)),
        "n_positives": int(np.sum(y_arr)),
        "n_negatives": int(len(y_arr) - np.sum(y_arr)),
        "prevalence": round(float(np.mean(y_arr)), 4),
        "n_unique_landlord_groups": int(len(set(grp_l_arr))),
        "grouped_cv": {
            "n_splits": int(n_splits),
            "pr_auc": round(float(average_precision_score(y_arr, oof_cal)), 4),
            "roc_auc": round(float(roc_auc_score(y_arr, oof_cal)), 4),
            "brier_score": round(float(brier_score_loss(y_arr, oof_cal)), 4),
            "ece": compute_ece(y_arr, oof_cal),
            "precision_at_20": compute_precision_at_k(y_arr, oof_cal, 20),
            "precision_at_50": compute_precision_at_k(y_arr, oof_cal, 50),
            "recall_at_p70": round(best_recall_at_p70, 4),
            "lr_pr_auc": round(float(average_precision_score(y_arr, oof_lr)), 4),
            "hgb_pr_auc": round(float(average_precision_score(y_arr, oof_hgb)), 4),
        },
        "heuristic_baseline": {
            "pr_auc": round(float(average_precision_score(y_arr, heur_probs)), 4),
            "roc_auc": round(float(roc_auc_score(y_arr, heur_probs)), 4),
            "brier_score": round(float(brier_score_loss(y_arr, heur_probs)), 4),
            "precision_at_20": compute_precision_at_k(y_arr, heur_probs, 20),
            "precision_at_50": compute_precision_at_k(y_arr, heur_probs, 50),
        },
        "leave_one_council_out": {
            "pr_auc": loco_pr_auc,
            "roc_auc": loco_roc_auc,
            "councils": per_council_loco,
        },
        "operating_threshold": round(operating_thresh, 3),
        "precision_at_operating_threshold": precision_at_thr,
        "n_labelled_above_threshold": int(np.sum(at_thr)),
        "n_discoveries_surfaced": len(scored_discoveries),
        "top_global_features": top_global_features,
    }

    if eval_out_path is not None:
        eval_out_path.parent.mkdir(parents=True, exist_ok=True)
        eval_out_path.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")

    return ShadowModelArtifacts(
        eval_report=eval_report,
        scored_discoveries=scored_discoveries,
        prob_by_listing_id=prob_by_lid,
        signals_by_listing_id=signals_by_lid,
    )


def apply_shadow_model_to_payload(
    payload: dict[str, Any],
    scraper_df: pd.DataFrame,
    *,
    eval_out_path: Path | None = None,
) -> dict[str, Any]:
    """Train on this payload's verdicts and attach each property's Shadow HMO model score.

    Labels come from councils with a current register. Every property gets
    `shadow_model_prob` (out-of-fold for labelled ones), `shadow_model_signals` and the
    operating threshold, and the evaluation goes to `stats.shadow_model_eval`.
    Calibration decides what the score is allowed to do.
    """
    props = payload.get("properties") or []
    active = {str(r["council"]) for r in payload.get("registers") or [] if r.get("council") and not r.get("is_stale")}
    art = train_evaluate_and_score_shadow_model(
        scraper_df, props, active_councils=active, eval_out_path=eval_out_path
    )
    payload.setdefault("stats", {})["shadow_model_eval"] = art.eval_report
    if art.eval_report.get("status") != "trained_and_evaluated":
        return payload
    thr = float(art.eval_report["operating_threshold"])
    for p in props:
        lid = str(p.get("listing_id"))
        if lid in art.prob_by_listing_id:
            p["shadow_model_prob"] = art.prob_by_listing_id[lid]
            p["shadow_model_signals"] = art.signals_by_listing_id.get(lid) or []
            p["shadow_model_threshold"] = thr
    return payload
