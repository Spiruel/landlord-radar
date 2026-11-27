"""GOV.UK First-tier Tribunal (Property Chamber) Rent Repayment Order validation.

Fetches adjudicated residential property tribunal decisions from GOV.UK's official
public search API (`residential_property_tribunal_decision`), extracts property
postcodes, street keys, case references, and dates, and evaluates whether our
OpenRent corpus & Shadow HMO predictions enrich real adjudicated RRO streets.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

from .normalise import normalise_address

_GOVUK_SEARCH_URL = "https://www.gov.uk/api/search.json"
_UK_FULL_PC_RE = re.compile(r"\b([A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2})\b", re.IGNORECASE)
_CASE_REF_RE = re.compile(r"\b([A-Z]{3}/[A-Z0-9]+/[A-Z]+/\d{4}/\d+(?:/\d+)?)\b")


def parse_ftt_decision_record(item: dict[str, Any]) -> dict[str, Any] | None:
    """Parse one GOV.UK `search.json` tribunal result into a normalised street/postcode row."""
    title = str(item.get("title") or "").strip()
    link = str(item.get("link") or "").strip()
    if not title:
        return None

    case_m = _CASE_REF_RE.search(title)
    case_ref = case_m.group(1).upper() if case_m else None

    pc_m = _UK_FULL_PC_RE.search(title)
    postcode_full: str | None = None
    postcode_outward: str | None = None
    if pc_m:
        raw_pc = re.sub(r"\s+", "", pc_m.group(1).upper())
        postcode_full = f"{raw_pc[:-3]} {raw_pc[-3:]}"
        postcode_outward = raw_pc[:-3]

    # Strip case reference and trailing postcode fragments before normalising address
    addr_part = _CASE_REF_RE.split(title)[0].strip(" :,-")
    norm = normalise_address(addr_part)
    street_key = (norm.street_key or "").strip().lower()
    if not postcode_outward and norm.postcode_outward:
        postcode_outward = norm.postcode_outward

    if not postcode_full and not street_key:
        return None

    pub = str(item.get("public_timestamp") or "")[:10]
    url = f"https://www.gov.uk{link}" if link.startswith("/") else link
    return {
        "case_ref": case_ref,
        "title": title,
        "street_key": street_key,
        "postcode_full": postcode_full,
        "postcode_outward": postcode_outward,
        "public_timestamp": pub or None,
        "url": url,
    }


def fetch_ftt_rro_decisions(
    *,
    query: str = "rent repayment order unlicensed HMO",
    max_records: int = 1200,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch RRO tribunal decisions via GOV.UK's documented public JSON search API."""
    sess = session or requests.Session()
    own_sess = session is None
    rows: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    start = 0
    page_size = 100
    try:
        while start < max_records:
            params = {
                "filter_document_type": "residential_property_tribunal_decision",
                "q": query,
                "count": min(page_size, max_records - start),
                "start": start,
                "order": "-public_timestamp",
            }
            resp = sess.get(_GOVUK_SEARCH_URL, params=params, timeout=20)
            resp.raise_for_status()
            data = resp.json()
            results = data.get("results") or []
            if not results:
                break
            for item in results:
                parsed = parse_ftt_decision_record(item)
                if parsed and parsed["url"] not in seen_urls:
                    seen_urls.add(parsed["url"])
                    rows.append(parsed)
            start += len(results)
            if len(results) < page_size:
                break
    finally:
        if own_sess:
            sess.close()

    return pd.DataFrame(rows)


def evaluate_openrent_against_ftt(
    listings_df: pd.DataFrame,
    shadow_probs: np.ndarray | list[float],
    ftt_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compare OpenRent listings and Shadow HMO probabilities against adjudicated FTT RRO locations.

    Note: Matching is performed at the normalised street + outward postcode level (and
    exact full postcode when known); a street match represents historical tribunal
    precedent on that street rather than proof that a specific advert shares the same landlord.
    """
    probs = np.asarray(shadow_probs, dtype=float)
    n_listings = int(len(listings_df))
    if n_listings == 0 or len(probs) != n_listings or ftt_df.empty:
        return {
            "n_ftt_decisions": int(len(ftt_df)),
            "n_unique_ftt_postcodes": 0,
            "n_unique_ftt_streets": 0,
            "matched_street_listings": 0,
            "matched_postcode_listings": 0,
            "mean_prob_ftt_street": None,
            "mean_prob_other": round(float(np.mean(probs)), 4) if n_listings else None,
            "top_decile_enrichment": None,
            "street_roc_auc": None,
        }

    ftt_postcodes = {
        str(pc).strip().upper()
        for pc in ftt_df.get("postcode_full", pd.Series(dtype=object)).dropna().tolist()
        if str(pc).strip()
    }
    ftt_streets = {
        (str(sk).strip().lower(), str(po).strip().upper())
        for sk, po in zip(
            ftt_df.get("street_key", pd.Series(dtype=object)),
            ftt_df.get("postcode_outward", pd.Series(dtype=object)),
        )
        if sk and po and str(sk).strip() and str(po).strip()
    }

    street_hit = np.zeros(n_listings, dtype=bool)
    postcode_hit = np.zeros(n_listings, dtype=bool)

    records = listings_df.to_dict("records")
    for idx, row in enumerate(records):
        full_pc = str(row.get("full_postcode") or row.get("epc_postcode") or "").strip().upper()
        if full_pc and full_pc in ftt_postcodes:
            postcode_hit[idx] = True

        norm = normalise_address(str(row.get("location") or row.get("address") or ""))
        sk = str(row.get("street_key") or norm.street_key or "").strip().lower()
        po = str(row.get("postcode_outward") or norm.postcode_outward or "").strip().upper()
        if sk and po and (sk, po) in ftt_streets:
            street_hit[idx] = True
        elif postcode_hit[idx]:
            street_hit[idx] = True

    n_hit = int(street_hit.sum())
    mean_hit = float(np.mean(probs[street_hit])) if n_hit > 0 else None
    mean_other = float(np.mean(probs[~street_hit])) if int((~street_hit).sum()) > 0 else None

    enrichment: float | None = None
    auc: float | None = None
    if 0 < n_hit < n_listings:
        base_rate = n_hit / n_listings
        thresh = float(np.quantile(probs, 0.90))
        top_mask = probs >= thresh
        top_rate = float(np.mean(street_hit[top_mask])) if np.any(top_mask) else 0.0
        enrichment = round(top_rate / base_rate, 2) if base_rate > 0 else None
        auc = round(float(roc_auc_score(street_hit.astype(int), probs)), 4)

    return {
        "n_ftt_decisions": int(len(ftt_df)),
        "n_unique_ftt_postcodes": len(ftt_postcodes),
        "n_unique_ftt_streets": len(ftt_streets),
        "matched_street_listings": n_hit,
        "matched_postcode_listings": int(postcode_hit.sum()),
        "mean_prob_ftt_street": round(mean_hit, 4) if mean_hit is not None else None,
        "mean_prob_other": round(mean_other, 4) if mean_other is not None else None,
        "top_decile_enrichment": enrichment,
        "street_roc_auc": auc,
    }
