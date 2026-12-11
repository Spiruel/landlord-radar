"""Statistical audits of what the pipeline flags: placebo tests, negative controls,
expected rates and confounders. Run regularly (scripts/run_audits.py); each check
returns a dict with its numbers and, where there is a limit, "ok".

The question each one answers:

* Landlord placebo (stratified permutation). Do one advertiser's homes get flagged
  together more often than chance? Flags are shuffled among homes that share a
  confounder (same council, same postcode district and size, same street and size),
  keeping each landlord's portfolio fixed. If the clustering survives the shuffle,
  it is about the landlord; if it vanishes at street level, it was about the street
  (an incomplete register, a zero-licence street), not the landlord. The same
  shuffle counts "clean" landlords (3+ homes, none flagged) against chance.
* Negative controls. Findings that must never appear: a mandatory HMO finding on a
  1-2 bedroom let, a "no licence" finding on a home matched to a licence.
* Register parse quality. Share of each register's licences whose street appears in
  the EPC register for that postcode district. A register misread (the Liverpool
  town-suffix bug) shows up as a collapse here before it shows up as false alerts.
* Licensed-address placebo. Real licensed houses, written the way an advert writes
  them ("Empress Road, Liverpool, L7" from the house's EPC address), run through
  the same address parser and street lookup. Any that land on a "street with no
  licences" would be falsely called unlicensed.
* Expected rates. The share of large lets flagged, per council and overall, against
  the national estimate of unlicensed licensable HMOs (MHCLG LAHS 2024-25: 28%; landlord_radar.constants).
  The published share must sit below it (we publish only the confident ones); a
  council far above it points at a register problem, not a crime wave.
* Confounders. Flag rates by street size, house-number knowledge, bedrooms, register
  age and landlord portfolio size, with Wilson intervals.
"""

from __future__ import annotations

import datetime as dt
import math
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from .constants import (
    DISTRICT_COUNCIL_MAJORITY, LAHS_YEAR, NATIONAL_UNLICENSED_SHARE, REGISTER_MAX_AGE_DAYS,
    p_unlicensed_given_not_found,
)


LIMITS = {
    "negative_control_max_rate": 0.0,        # findings that must never happen
    "register_street_match_min": 0.90,       # licences an advert's street lookup can reach
    "licensed_placebo_false_strong_max": 0.02,
    "council_strong_rate_max": 0.60,         # above this, suspect the register first
    "published_rate_max": NATIONAL_UNLICENSED_SHARE,
}

STATUTORY_KINDS = (
    "no_licence_mandatory", "no_licence_additional", "no_licence_selective", "over_occupancy",
    "lapsed_licence", "mees_breach", "prohibited_fee", "excessive_deposit", "excessive_holding_deposit",
    "discriminatory_terms", "rental_bidding", "rent_in_advance",
)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def latest_run_id(conn) -> str | None:
    """The latest pipeline run's base id. Its street-count, room-count, cheap-room and
    secondpass passes are stored under "<id>-<pass>" and read with it."""
    row = conn.execute(
        "SELECT run_id FROM flags WHERE run_id NOT LIKE 'run-%-%' ORDER BY run_at DESC LIMIT 1").fetchone()
    return row[0] if row else None


def load_listing_frame(conn, run_id: str | None = None) -> pd.DataFrame:
    """One row per advert (its latest sighting) with its flags from one pipeline run."""
    run_id = run_id or latest_run_id(conn)
    df = conn.execute(
        """
        WITH l AS (
            SELECT * FROM listings QUALIFY row_number() OVER (PARTITION BY listing_id ORDER BY seen DESC) = 1
        ),
        f AS (
            SELECT listing_id,
                   list(DISTINCT kind) FILTER (WHERE p_joint >= 0.30 AND kind != 'shadow_hmo_indicator') AS kinds,
                   max(p_joint) FILTER (WHERE kind != 'shadow_hmo_indicator') AS max_p,
                   bool_or(severity = 'strong' AND kind LIKE 'no_licence_%') AS licence_strong,
                   bool_or(kind LIKE 'no_licence_%') AS licence_any,
                   bool_or(kind = 'no_licence_mandatory') AS mandatory_any,
                   bool_or(kind = 'no_licence_mandatory' AND severity = 'strong') AS mandatory_strong,
                   bool_or(kind = 'no_licence_additional') AS additional_any,
                   bool_or(matched_licence_id IS NOT NULL AND kind != 'lapsed_licence') AS matched_licence,
                   bool_or(severity = 'strong' AND kind LIKE 'no_licence_%' AND NOT coalesce(geo_matched, false))
                       AS licence_strong_text
            FROM flags WHERE (run_id = ? OR run_id IN (? || '-streetcount', ? || '-roomcount', ? || '-cheaproom', ? || '-secondpass'))
            GROUP BY listing_id
        ),
        street AS (
            SELECT street_key, postcode_outward, count(DISTINCT coalesce(uprn, address_raw)) AS street_dwellings
            FROM epc_records GROUP BY 1, 2
        ),
        numbered AS (
            -- Adverts whose house number, street and district are those of an HMO licence
            -- in force when the advert was seen: independent of the pipeline's own match.
            SELECT DISTINCT l2.listing_id
            FROM (SELECT * FROM listings QUALIFY row_number() OVER (PARTITION BY listing_id ORDER BY seen DESC) = 1) l2
            JOIN licences x ON x.street_key = l2.street_key AND x.postcode_outward = l2.postcode_outward
                 AND x.primary_number = l2.primary_number
                 AND coalesce(x.number_suffix, '') = coalesce(l2.number_suffix, '')
            WHERE l2.primary_number IS NOT NULL AND lower(coalesce(x.scheme, '')) != 'selective'
              AND (x.expires IS NULL OR x.expires >= CAST(l2.seen AS DATE))
        ),
        sv AS (
            -- A Street View photo or door number confirmed the house, and it holds a
            -- licence. Adverts withhold numbers, so this is now most of the population.
            SELECT DISTINCT listing_id FROM streetview_verifications
            WHERE status = 'confirmed_match' AND door_licensed
        ),
        lic AS (
            SELECT street_key, postcode_outward, count(*) AS street_licences
            FROM licences
            WHERE lower(coalesce(scheme, '')) != 'selective'
            GROUP BY 1, 2
        )
        SELECT l.listing_id, l.street_key, l.postcode_outward, l.postcode_inward, l.primary_number,
               l.bedrooms, l.max_tenants, l.tenure, l.property_type, l.agent, l.agent_phone, l.landlord_id,
               l.rent_pcm, l.lat, l.lng, l.seen, l.street_pin_m,
               coalesce(f.kinds, []) AS kinds, coalesce(f.max_p, 0) AS max_p,
               coalesce(f.licence_strong, false) AS licence_strong,
               coalesce(f.licence_any, false) AS licence_any,
               coalesce(f.mandatory_any, false) AS mandatory_any,
               coalesce(f.mandatory_strong, false) AS mandatory_strong,
               coalesce(f.additional_any, false) AS additional_any,
               coalesce(f.matched_licence, false) OR (n.listing_id IS NOT NULL) AS matched_licence,
               v.listing_id IS NOT NULL AS sv_licensed,
               coalesce(f.licence_strong_text, false) AS licence_strong_text,
               coalesce(s.street_dwellings, 0) AS street_dwellings,
               coalesce(c.street_licences, 0) AS street_licences
        FROM l
        LEFT JOIN f USING (listing_id)
        LEFT JOIN numbered n ON n.listing_id = l.listing_id
        LEFT JOIN sv v ON v.listing_id = l.listing_id
        LEFT JOIN street s ON s.street_key = l.street_key AND s.postcode_outward = l.postcode_outward
        LEFT JOIN lic c ON c.street_key = l.street_key AND c.postcode_outward = l.postcode_outward
        """,
        [run_id] * 5,
    ).fetchdf()
    df["kinds"] = df["kinds"].apply(lambda x: [k for k in (list(x) if x is not None else []) if k in STATUTORY_KINDS])
    df["flagged"] = df["max_p"] >= 0.5
    df["n_kinds"] = df["kinds"].apply(len)
    df["bed_band"] = pd.cut(df["bedrooms"].fillna(-1), [-2, 0, 2, 4, 6, 99],
                            labels=["unknown", "1-2", "3-4", "5-6", "7+"]).astype(str)
    df["door_known"] = df["primary_number"].notna()
    df.attrs["run_id"] = run_id
    return df


def attach_council(conn, df: pd.DataFrame) -> pd.DataFrame:
    """Each advert's council, by the published resolver's order: full postcode, then the
    postcode district where one council holds 97%+ of it (both in bulk), then the
    advert's street (cached per street). The map pin is never used."""
    from landlord_radar.webapp import _CouncilResolver

    df = df.copy()
    pc = conn.execute("SELECT postcode, arg_max(council, n) FROM epc_postcode_council GROUP BY 1").fetchall()
    by_pc = dict(pc)
    ow = conn.execute(
        """
        WITH t AS (SELECT split_part(postcode, ' ', 1) AS ow, council, sum(n) AS n FROM epc_postcode_council GROUP BY 1, 2)
        SELECT ow, arg_max(council, n), max(n) / sum(n) FROM t GROUP BY 1
        """
    ).fetchall()
    by_ow = {o: c for o, c, share in ow if share >= DISTRICT_COUNCIL_MAJORITY}
    res = _CouncilResolver(conn)
    cache: dict[tuple, str | None] = {}
    out = []
    for o, i, sk in zip(df["postcode_outward"], df["postcode_inward"], df["street_key"]):
        c = by_pc.get(f"{o} {i}") if o and i else None
        c = c or (by_ow.get(o) if o else None)
        if c is None and res.ok and o and isinstance(sk, str) and sk:
            key = (sk, o)
            if key not in cache:
                cache[key] = res.street(sk, o)
            c = cache[key]
        out.append(c or "Unresolved")
    df["council"] = out
    return df


def landlord_key(df: pd.DataFrame, how: str = "name_council") -> pd.Series:
    """Who advertised it. OpenRent shows only a display name ("Chi Z."), which collides
    between different people, so the name is tied to the council by default
    ("name_council"); "name_district" ties it to the postcode district (fewer
    collisions, but splits a landlord working several districts); "name" alone merges
    every "Richard S." in the country. The scraped landlord_id is per listing, not per
    landlord, so it can't be used."""
    name = df["agent"].fillna("").str.strip().str.lower()
    if how == "name":
        key = name
    elif how == "name_district":
        key = name + "|" + df["postcode_outward"].astype(str)
    else:
        key = name + "|" + df.get("council", pd.Series("", index=df.index)).astype(str)
    return key.where(name != "", None)


def dedupe_properties(df: pd.DataFrame, landlord: pd.Series) -> pd.DataFrame:
    """One row per advertised home: re-posts and room-by-room adverts of the same house
    would otherwise count one home's flag several times for its landlord."""
    d = df.assign(landlord=landlord).dropna(subset=["landlord"])
    key = (d["postcode_outward"].astype(str) + "|" + d["street_key"].astype(str) + "|" + d["landlord"]
           + "|" + d["bedrooms"].astype(str) + "|" + d["property_type"].astype(str))
    d = d.assign(prop_key=key)
    agg = d.groupby("prop_key").agg(
        landlord=("landlord", "first"), council=("council", "first"), postcode_outward=("postcode_outward", "first"),
        street_key=("street_key", "first"), bed_band=("bed_band", "first"), flagged=("flagged", "max"),
        licence_strong=("licence_strong", "max"), n_adverts=("listing_id", "count"),
        kinds=("kinds", lambda s: sorted({k for ks in s for k in ks})),
    ).reset_index()
    agg["n_kinds"] = agg["kinds"].apply(len)
    return agg


# ---------------------------------------------------------------------------
# Placebo: landlord clustering under a stratified shuffle
# ---------------------------------------------------------------------------

def _prepare_strata_perm(strata: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Precompute sorted order and multi-element slice bounds once for repeated within-stratum shuffles."""
    n = len(strata)
    if n == 0:
        return np.empty(0, dtype=np.int64), []
    order = np.argsort(strata, kind="stable")
    s_sorted = strata[order]
    breaks = np.flatnonzero(s_sorted[1:] != s_sorted[:-1]) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, n]
    multi = [(int(s), int(e)) for s, e in zip(starts, ends) if e - s >= 2]
    return order, multi


def _permute_within_prepared(order: np.ndarray, multi_slices: list[tuple[int, int]],
                             rng: np.random.Generator) -> np.ndarray:
    """Shuffle row indices inside each precomputed multi-element stratum slice."""
    vals = order.copy()
    for s, e in multi_slices:
        rng.shuffle(vals[s:e])
    out = np.empty(len(order), dtype=np.int64)
    out[order] = vals
    return out


def _permute_within(strata: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A permutation of row indices that only swaps rows within the same stratum."""
    order, multi = _prepare_strata_perm(strata)
    return _permute_within_prepared(order, multi, rng)


def _landlord_stats(y: np.ndarray, kinds_multi: np.ndarray, g: np.ndarray, n_g: np.ndarray) -> dict[str, float]:
    k = np.bincount(g, weights=y, minlength=len(n_g))
    multi_kinds = np.bincount(g, weights=kinds_multi, minlength=len(n_g))
    port = n_g >= 2
    return {
        "flagged_pairs": float((k * (k - 1) / 2)[port].sum()),
        "landlords_2plus_flagged": float(((k >= 2) & port).sum()),
        "clean_landlords_3plus": float(((k == 0) & (n_g >= 3)).sum()),
        "all_flagged_landlords_3plus": float(((k == n_g) & (n_g >= 3)).sum()),
        "landlords_2plus_offence_homes": float(((multi_kinds >= 2) & port).sum()),
    }


def landlord_placebo(props: pd.DataFrame, strata_cols: list[str], *, outcome: str = "flagged",
                     n_perm: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Observed landlord clustering against flags shuffled within strata.

    Statistics: pairs of flagged homes under one landlord; landlords with 2+ flagged
    homes; clean landlords (3+ homes, none flagged); landlords whose every home (3+) is
    flagged; landlords with 2+ homes each carrying 2+ kinds of finding. Each gets the
    placebo mean, 95% range, z and a one-sided p (upper for clustering counts, and for
    clean landlords too: more clean portfolios than chance means consistently good
    landlords exist).
    """
    p = props.reset_index(drop=True)
    codes, uniq = pd.factorize(p["landlord"])
    n_g = np.bincount(codes)
    y = p[outcome].astype(float).to_numpy()
    km = (p["n_kinds"] >= 2).astype(float).to_numpy()
    strata = (pd.factorize(p[strata_cols].astype(str).agg("|".join, axis=1))[0]
              if strata_cols else np.zeros(len(p), dtype=int))
    obs = _landlord_stats(y, km, codes, n_g)
    rng = np.random.default_rng(seed)
    null: dict[str, list[float]] = defaultdict(list)
    order, multi_slices = _prepare_strata_perm(strata)
    for _ in range(n_perm):
        perm = _permute_within_prepared(order, multi_slices, rng)
        for k2, v in _landlord_stats(y[perm], km[perm], codes, n_g).items():
            null[k2].append(v)
    out: dict[str, Any] = {"strata": strata_cols or ["none"], "n_homes": int(len(p)),
                           "n_landlords_2plus": int((n_g >= 2).sum()), "base_rate": round(float(y.mean()), 4),
                           "n_strata": int(strata.max() + 1) if len(strata) else 0, "stats": {}}
    for k2, v in obs.items():
        arr = np.asarray(null[k2])
        sd = float(arr.std(ddof=1)) or float("nan")
        out["stats"][k2] = {
            "observed": v, "placebo_mean": round(float(arr.mean()), 2),
            "placebo_95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
            "ratio": round(v / arr.mean(), 3) if arr.mean() > 0 else None,
            "z": round((v - arr.mean()) / sd, 2) if sd == sd else None,
            "p_upper": round((1 + int((arr >= v).sum())) / (1 + n_perm), 4),
        }
    # Power: a shuffle can only move a flag between landlords inside a stratum holding
    # homes of two or more landlords. Where almost every stratum is one landlord's (street
    # x size), the shuffle barely moves anything and its "no effect" says nothing.
    lpos = pd.Series(codes).groupby(strata).nunique()
    mixed = set(lpos[lpos >= 2].index)
    in_mixed = np.isin(strata, list(mixed))
    fp = out["stats"]["flagged_pairs"]
    width = fp["placebo_95"][1] - fp["placebo_95"][0]
    share_mixed = float(in_mixed.mean()) if len(p) else 0.0
    out["power"] = {
        "n_strata_mixed": int(len(mixed)),
        "share_homes_in_mixed_strata": round(share_mixed, 4),
        "share_flagged_in_mixed_strata": round(float(in_mixed[y > 0].mean()), 4) if (y > 0).any() else None,
        "placebo_95_width": round(float(width), 2),
        # Powerless when the shuffled range is narrower than ~10% of what is observed,
        # or fewer than a fifth of flagged homes could be moved at all.
        "powered": bool(width >= max(2.0, 0.1 * fp["observed"])
                        and (in_mixed[y > 0].mean() if (y > 0).any() else 0) >= 0.2),
    }
    # Lift: chance a home is flagged given another home of the same landlord is.
    port = n_g[codes] >= 2
    k = np.bincount(codes, weights=y)[codes]
    others = np.where(port, (k - y) / np.maximum(n_g[codes] - 1, 1), np.nan)
    sel = port & (others > 0)
    out["p_flag_given_other_flagged"] = round(float(y[sel].mean()), 4) if sel.any() else None
    out["p_flag_given_others_clean"] = round(float(y[port & (others == 0)].mean()), 4) if (port & (others == 0)).any() else None
    return out


# ---------------------------------------------------------------------------
# Negative controls, register parsing, licensed-address placebo
# ---------------------------------------------------------------------------

def negative_controls(df: pd.DataFrame) -> dict[str, Any]:
    small = df["bedrooms"].le(2) & (df["max_tenants"].isna() | df["max_tenants"].le(4))
    one = df["bedrooms"].le(1) & (df["max_tenants"].isna() | df["max_tenants"].le(2))
    checks = {
        "mandatory_on_1_2_bed": (small, df["mandatory_any"]),
        "additional_on_1_bed": (one, df["additional_any"]),
        "no_licence_on_licence_matched_home": (df["matched_licence"], df["licence_any"]),
        # "No licence on this street" from the advert's text, where the street isn't
        # one the EPC register knows in that district (a district, building or typo).
        "strong_street_claim_on_unknown_street": (df["street_dwellings"].eq(0), df["licence_strong_text"]),
        # The map pin is more than 150 m from the street the advert names (address_checks).
        "strong_street_claim_when_pin_disagrees": (df["street_pin_m"].gt(150).fillna(False) if "street_pin_m" in df
                                                   else pd.Series(False, index=df.index), df["licence_strong_text"]),
    }
    out = {}
    for name, (pop, hit) in checks.items():
        n, k = int(pop.sum()), int((pop & hit).sum())
        out[name] = {"n": n, "hits": k, "rate": round(k / n, 4) if n else None,
                     "examples": df.loc[pop & hit, "listing_id"].head(5).tolist(),
                     "ok": k / n <= LIMITS["negative_control_max_rate"] if n else True}
    return out


def register_parse_quality(conn) -> list[dict[str, Any]]:
    """Per register: the share of licences in districts we hold EPC data for
    ("epc_coverage"); among those, the share whose street key is exactly an EPC street
    there ("street_in_epc", reported), and the share an advert can reach at all
    ("reachable", gated): by that exact key, by a key that starts or ends with an EPC
    street ("Key House Bowling Green Street"), or by sharing a full postcode with EPC
    homes. Judged only where coverage is at least half: elsewhere a low match says we
    lack EPC data, not that the register is misread."""
    rows = conn.execute(
        """
        WITH gaz AS (SELECT DISTINCT street_key, postcode_outward FROM epc_records WHERE street_key IS NOT NULL),
             ow AS (SELECT DISTINCT postcode_outward FROM epc_records),
             pc AS (SELECT DISTINCT postcode_outward, postcode_inward FROM epc_records WHERE postcode_inward IS NOT NULL),
             l AS (SELECT council, licence_id, street_key, postcode_outward, postcode_inward, primary_number,
                          building_name FROM licences),
             exact AS (SELECT DISTINCT l.council, l.licence_id FROM l
                       JOIN gaz g ON g.street_key = l.street_key AND g.postcode_outward = l.postcode_outward),
             part AS (SELECT DISTINCT l.council, l.licence_id FROM l
                      JOIN gaz g ON g.postcode_outward = l.postcode_outward
                       AND (starts_with(l.street_key, g.street_key || ' ') OR ends_with(l.street_key, ' ' || g.street_key))),
             bypc AS (SELECT DISTINCT l.council, l.licence_id FROM l
                      JOIN pc ON pc.postcode_outward = l.postcode_outward AND pc.postcode_inward = l.postcode_inward)
        SELECT l.council, count(*) AS n,
               avg(CASE WHEN o.postcode_outward IS NOT NULL THEN 1.0 ELSE 0.0 END) AS coverage,
               avg(CASE WHEN e.licence_id IS NOT NULL THEN 1.0 ELSE 0.0 END)
                   FILTER (WHERE o.postcode_outward IS NOT NULL) AS street_in_epc,
               avg(CASE WHEN e.licence_id IS NOT NULL OR pt.licence_id IS NOT NULL OR b.licence_id IS NOT NULL
                        THEN 1.0 ELSE 0.0 END) FILTER (WHERE o.postcode_outward IS NOT NULL) AS reachable,
               avg(CASE WHEN l.primary_number IS NOT NULL OR l.building_name IS NOT NULL THEN 1.0 ELSE 0.0 END) AS has_house
        FROM l
        LEFT JOIN ow o ON o.postcode_outward = l.postcode_outward
        LEFT JOIN exact e ON e.council = l.council AND e.licence_id = l.licence_id
        LEFT JOIN part pt ON pt.council = l.council AND pt.licence_id = l.licence_id
        LEFT JOIN bypc b ON b.council = l.council AND b.licence_id = l.licence_id
        GROUP BY 1 ORDER BY n DESC
        """
    ).fetchall()
    out = []
    for c, n, cov, sm, reach, hh in rows:
        measurable = cov >= 0.5 and reach is not None
        out.append({"council": c, "n": int(n), "epc_coverage": round(cov, 4),
                    "street_in_epc": round(sm, 4) if sm is not None else None,
                    "reachable": round(reach, 4) if reach is not None else None, "has_house": round(hh, 4),
                    "measurable": measurable,
                    "ok": (reach >= LIMITS["register_street_match_min"]) if measurable else True})
    return out


def licence_uprn_validity(conn) -> list[dict[str, Any]]:
    """Share of each register's UPRN links that point inside the licence's own postcode
    district. A link to another city is wrong, and would lend a licence (and its size)
    to the wrong house wherever licences are looked up by UPRN."""
    rows = conn.execute(
        """
        WITH e AS (SELECT uprn, list(DISTINCT postcode_outward) AS ows FROM epc_records WHERE uprn IS NOT NULL GROUP BY 1)
        SELECT l.council, count(*) AS n, avg(CASE WHEN list_contains(e.ows, l.postcode_outward) THEN 1.0 ELSE 0.0 END)
        FROM licences l JOIN e ON e.uprn = l.uprn GROUP BY 1 ORDER BY 2 DESC
        """
    ).fetchall()
    return [{"council": c, "n_linked": int(n), "in_own_district": round(v, 4), "ok": v >= 0.98}
            for c, n, v in rows]


def licensed_address_placebo(conn, *, per_council: int = 400, seed: int = 0) -> dict[str, Any]:
    """Licensed houses written the way an OpenRent advert writes them ("Upney Lane, IG11":
    the street as the house's own EPC address spells it, and the district), run through
    the same parser and the register's street lookup. A miss would be a false "no
    licences on this street". Also reports whether the EPC address and the licence put
    the house on the same street key. Uses UPRN links inside the licence's district only.
    """
    import re as _re

    from landlord_radar.linkage import LicenceIndex
    from landlord_radar.normalise import CanonAddress, normalise_address

    lic = conn.execute(
        "SELECT licence_id, street_key, postcode_outward, postcode_inward FROM licences "
        "WHERE lower(coalesce(scheme, '')) != 'selective'"
    ).fetchdf()
    idx = LicenceIndex()
    for r in lic.itertuples():
        if isinstance(r.street_key, str) and r.street_key:
            idx.add(str(r.licence_id), CanonAddress(
                street_key=r.street_key, primary_number=None, number_suffix=None, sub_building=None,
                postcode_outward=r.postcode_outward if isinstance(r.postcode_outward, str) else None,
                postcode_inward=r.postcode_inward if isinstance(r.postcode_inward, str) else None))
    street_pcs: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    for sk, ow, iw in conn.execute(
            "SELECT DISTINCT street_key, postcode_outward, postcode_inward FROM epc_records "
            "WHERE street_key IS NOT NULL AND postcode_inward IS NOT NULL").fetchall():
        street_pcs[(sk, ow)].add((ow, iw))
    pairs = conn.execute(
        """
        SELECT l.council, l.street_key AS lic_street, e.address_raw, e.postcode_outward, e.postcode_inward
        FROM licences l JOIN epc_records e ON e.uprn = l.uprn AND e.postcode_outward = l.postcode_outward
        WHERE l.uprn IS NOT NULL AND e.address_raw IS NOT NULL
          AND lower(coalesce(l.scheme, '')) != 'selective'
        QUALIFY row_number() OVER (PARTITION BY l.council, l.licence_id ORDER BY e.lodgement_date DESC) = 1
        """
    ).fetchdf()
    known = {(sk, ow) for sk, ow in conn.execute(
        "SELECT DISTINCT street_key, postcode_outward FROM epc_records WHERE street_key IS NOT NULL").fetchall()}
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {"by_council": []}
    tot = {"n": 0, "miss": 0, "agree": 0, "lookup_miss": 0}
    n_licences = dict(conn.execute("SELECT council, count(*) FROM licences GROUP BY 1").fetchall())
    hard_tot = hard_miss_tot = 0
    for council, g in pairs.groupby("council"):
        g = g.iloc[rng.permutation(len(g))[:per_council]]
        n = miss = agree = lookup_miss = hard = hard_miss = 0
        miss_ex, disagree_ex = [], []
        for r in g.itertuples():
            ow = r.postcode_outward
            full = normalise_address(f"{r.address_raw}, {ow} {r.postcode_inward or ''}".strip())
            if not full.street_key:
                continue
            seg_text = first = None
            for seg in str(r.address_raw).split(","):
                seg = _re.sub(r"^\s*(flat|apartment|room)\s+\S+\s*", "", seg.strip(), flags=_re.I)
                seg = _re.sub(r"^[0-9]+[a-z]?(-[0-9]+[a-z]?)?\s+", "", seg, flags=_re.I).strip()
                if first is None and _re.search(r"[A-Za-z]{3}", seg or ""):
                    first = seg
                if seg and normalise_address(f"{seg}, {ow}").street_key == full.street_key:
                    seg_text = seg
                    break
            if seg_text is None:
                # The EPC address's street can't be isolated by itself (a building name
                # first, a flat block): an advert would most likely write its first named
                # part, so that is tested too rather than left out as a hard case.
                if first is None:
                    continue
                seg_text = first
                hard += 1
                a = normalise_address(f"{seg_text}, {ow}")
                if (not idx.on_street(a, street_pcs.get((a.street_key, a.postcode_outward)))
                        and (a.street_key, a.postcode_outward) in known):
                    hard_miss += 1
                continue  # reported apart from the gated sample
            n += 1
            if full.street_key == r.lic_street:
                agree += 1
            elif len(disagree_ex) < 3:
                disagree_ex.append(f"EPC '{full.street_key}' vs licence '{r.lic_street}'")
            advert = f"{seg_text}, {ow}"
            a = normalise_address(advert)
            if not idx.on_street(a, street_pcs.get((a.street_key, a.postcode_outward))):
                lookup_miss += 1
                # The pipeline calls it unlicensed only if the street is a known one.
                if (a.street_key, a.postcode_outward) in known:
                    miss += 1
                    if len(miss_ex) < 3:
                        miss_ex.append(advert)
        tot["n"] += n
        tot["miss"] += miss
        tot["agree"] += agree
        tot["lookup_miss"] += lookup_miss
        hard_tot += hard
        hard_miss_tot += hard_miss
        out["by_council"].append({"council": council, "n": n, "false_strong": miss, "lookup_miss": lookup_miss,
                                  "n_hard_spellings": hard, "hard_false_strong": hard_miss, "n_licences": int(n_licences.get(council, 0)),
                                  "n_uprn_linked": int(len(pairs[pairs["council"] == council])),
                                  "rate": round(miss / n, 4) if n else None,
                                  "street_key_agreement": round(agree / n, 4) if n else None,
                                  "false_strong_examples": miss_ex, "disagreement_examples": disagree_ex})
    n = tot["n"]
    out.update({"n": n, "false_strong_rate": round(tot["miss"] / n, 4) if n else None,
                "lookup_miss_rate": round(tot["lookup_miss"] / n, 4) if n else None,
                "street_key_agreement": round(tot["agree"] / n, 4) if n else None,
                "ok": (tot["miss"] / n) <= LIMITS["licensed_placebo_false_strong_max"] if n else True,
                "n_hard_spellings": hard_tot, "hard_false_strong": hard_miss_tot,
                "hard_false_strong_rate": round(hard_miss_tot / hard_tot, 4) if hard_tot else None,
                "share_licences_uprn_linked": round(len(pairs) / max(1, sum(n_licences.values())), 4),
                "note": "Covers licences that link to an EPC UPRN in the same district (share_licences_uprn_linked "
                        "of all licences). Where the EPC address's street can't be isolated, its first named "
                        "part is tested as an advert would write it, reported apart and not gated "
                        "(n_hard_spellings, hard_false_strong)."})
    return out


def _title(street_key: str) -> str:
    from landlord_radar.normalise import display_street

    try:
        return display_street(street_key)
    except Exception:
        return street_key.title()


# ---------------------------------------------------------------------------
# Rates and confounders
# ---------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def rate_table(df: pd.DataFrame, by: str, hit: str) -> list[dict[str, Any]]:
    out = []
    for key, g in df.groupby(by, observed=True):
        n, k = len(g), int(g[hit].sum())
        out.append({by: str(key), "n": n, "hits": k, "rate": round(k / n, 4), "ci95": wilson(k, n)})
    return out


def expected_rates(df: pd.DataFrame, published: pd.DataFrame | None = None) -> dict[str, Any]:
    """Large lets (5+ bedrooms or a stated 5+ tenant cap), as a stand-in for adverts
    that need a mandatory HMO licence."""
    big = df[(df["bedrooms"].ge(5)) | (df["max_tenants"].ge(5))]
    out: dict[str, Any] = {"national_unlicensed_share": NATIONAL_UNLICENSED_SHARE, "n_large_lets": int(len(big))}
    for col in ("mandatory_any", "mandatory_strong"):
        k = int(big[col].sum())
        out[col] = {"hits": k, "rate": round(k / len(big), 4) if len(big) else None, "ci95": wilson(k, len(big))}
    by_council = []
    for c, g in big.groupby("council"):
        n, k = len(g), int(g["mandatory_strong"].sum())
        by_council.append({"council": c, "n": n, "strong": k, "rate": round(k / n, 4), "ci95": wilson(k, n),
                           "ok": not (n >= 20 and k / n > LIMITS["council_strong_rate_max"])})
    out["by_council"] = sorted(by_council, key=lambda r: -r["n"])
    if published is not None and len(big):
        # The national share is of HMOs that need a licence, so the published share is
        # taken over the large lets our rules say need one, not over every large let
        # (most of which are family lets): the looser denominator made the gate easy.
        need = big[big["mandatory_any"]]
        ids_all, ids_need = set(big["listing_id"]), set(need["listing_id"])
        k_all = int(published["listing_id"].isin(ids_all).sum())
        k = int(published["listing_id"].isin(ids_need).sum())
        n = len(need)
        out["published"] = {"hits": k, "n_needing_licence": n, "rate": round(k / n, 4) if n else None,
                            "strong_of_need_rate": round(float(need["mandatory_strong"].mean()), 4) if n else None,
                            "ci95": wilson(k, n), "rate_of_all_large_lets": round(k_all / len(big), 4),
                            "ok": (k / n <= LIMITS["published_rate_max"]) if n else True}
    return out


def confounders(df: pd.DataFrame, props: pd.DataFrame) -> dict[str, Any]:
    d = df.copy()
    d["street_size"] = pd.cut(d["street_dwellings"], [-1, 0, 10, 30, 80, 10**6],
                              labels=["not in EPC", "1-10", "11-30", "31-80", "81+"]).astype(str)
    d["street_licences_band"] = pd.cut(d["street_licences"], [-1, 0, 2, 10, 10**6],
                                       labels=["0", "1-2", "3-10", "11+"]).astype(str)
    big = d[d["bedrooms"].ge(5)]
    port = props.groupby("landlord")["prop_key"].transform("count")
    p2 = props.assign(portfolio=pd.cut(port, [0, 1, 2, 5, 10**6], labels=["1", "2", "3-5", "6+"]).astype(str))
    return {
        "strong_licence_by_street_size_5plus_beds": rate_table(big, "street_size", "licence_strong"),
        "strong_licence_by_street_licences_5plus_beds": rate_table(big, "street_licences_band", "licence_strong"),
        "flagged_by_door_known": rate_table(d, "door_known", "flagged"),
        "flagged_by_bedrooms": rate_table(d, "bed_band", "flagged"),
        "flagged_by_portfolio_size": rate_table(p2, "portfolio", "flagged"),
        "strong_on_streets_not_in_epc": int(((d["street_dwellings"] == 0) & d["licence_strong"]).sum()),
        "adverts_per_home": round(float(props["n_adverts"].mean()), 3),
    }


# ---------------------------------------------------------------------------
# Stress, robustness, reliability and fairness tests
# ---------------------------------------------------------------------------

LIMITS.update({
    "address_variant_false_strong_max": 0.02,   # a harmless rewrite must not call a licensed house unlicensed
    "wording_flip_max": 0.02,                   # a harmless edit must not change the licence requirement
})

_LONDON = {"Barking and Dagenham", "Camden", "Greenwich", "Hackney", "Kensington and Chelsea", "Lambeth",
           "Newham", "Redbridge", "Southwark", "Waltham Forest", "Westminster", "Haringey", "Wandsworth"}


def _licensed_house_sample(conn, per_council: int, seed: int) -> pd.DataFrame:
    """Licensed houses with an EPC address in the same district (UPRN link), one row
    each: council, licence id, the street as the EPC address spells it, district."""
    import re as _re

    from landlord_radar.normalise import normalise_address

    pairs = conn.execute(
        """
        SELECT l.council, l.licence_id, e.address_raw, e.postcode_outward, e.postcode_inward
        FROM licences l JOIN epc_records e ON e.uprn = l.uprn AND e.postcode_outward = l.postcode_outward
        WHERE l.uprn IS NOT NULL AND e.address_raw IS NOT NULL
          AND lower(coalesce(l.scheme, '')) != 'selective'
        QUALIFY row_number() OVER (PARTITION BY l.council, l.licence_id ORDER BY e.lodgement_date DESC) = 1
        """
    ).fetchdf()
    rng = np.random.default_rng(seed)
    rows = []
    for council, g in pairs.groupby("council"):
        for r in g.iloc[rng.permutation(len(g))[:per_council]].itertuples():
            ow = r.postcode_outward
            full = normalise_address(f"{r.address_raw}, {ow} {r.postcode_inward or ''}".strip())
            if not full.street_key:
                continue
            for seg in str(r.address_raw).split(","):
                seg = _re.sub(r"^\s*(flat|apartment|room)\s+\S+\s*", "", seg.strip(), flags=_re.I)
                seg = _re.sub(r"^[0-9]+[a-z]?(-[0-9]+[a-z]?)?\s+", "", seg, flags=_re.I).strip()
                if seg and normalise_address(f"{seg}, {ow}").street_key == full.street_key:
                    rows.append({"council": council, "licence_id": str(r.licence_id), "street": seg, "ow": ow})
                    break
    return pd.DataFrame(rows)


def _licence_index(conn, drop: set[str] | None = None):
    from landlord_radar.linkage import LicenceIndex
    from landlord_radar.normalise import CanonAddress

    idx = LicenceIndex()
    lic = conn.execute(
        "SELECT licence_id, street_key, postcode_outward, postcode_inward FROM licences "
        "WHERE lower(coalesce(scheme, '')) != 'selective'"
    ).fetchdf()
    for r in lic.itertuples():
        if drop and str(r.licence_id) in drop:
            continue
        if isinstance(r.street_key, str) and r.street_key:
            idx.add(str(r.licence_id), CanonAddress(
                street_key=r.street_key, primary_number=None, number_suffix=None, sub_building=None,
                postcode_outward=r.postcode_outward if isinstance(r.postcode_outward, str) else None,
                postcode_inward=r.postcode_inward if isinstance(r.postcode_inward, str) else None))
    return idx, lic


def _epc_streets(conn):
    known = set()
    pcs: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    for sk, ow, iw in conn.execute(
            "SELECT DISTINCT street_key, postcode_outward, postcode_inward FROM epc_records WHERE street_key IS NOT NULL"
    ).fetchall():
        known.add((sk, ow))
        if iw:
            pcs[(sk, ow)].add((ow, iw))
    return known, pcs


def _verdict(advert: str, idx, known, pcs) -> str:
    """What the pipeline would conclude about a street-only advert: 'strong' (no licence
    on a known street), 'abstain' (not a street it knows there) or 'ok' (licences found)."""
    from landlord_radar.normalise import normalise_address

    a = normalise_address(advert)
    if idx.on_street(a, pcs.get((a.street_key, a.postcode_outward))):
        return "ok"
    return "strong" if (a.street_key, a.postcode_outward) in known else "abstain"


def register_loss_stress(conn, *, drop_rates=(0.1, 0.25, 0.5), per_council: int = 200, seed: int = 0) -> dict[str, Any]:
    """Licensed houses whose own licence is missing from our copy of the register, with
    other licences also missing at random. How often would the street check then call
    a genuinely licensed house unlicensed? The overall false-accusation rate from a
    register missing a share p of its licences is p times the conditional rate."""
    sample = _licensed_house_sample(conn, per_council, seed)
    known, pcs = _epc_streets(conn)
    all_ids = conn.execute("SELECT licence_id FROM licences").fetchdf()["licence_id"].astype(str).to_numpy()
    rng = np.random.default_rng(seed + 1)
    out: dict[str, Any] = {"n_houses": int(len(sample)), "by_rate": []}
    # One at a time: each house loses only its own licence, everything else stays. (The
    # rates below also drop the whole sample's own licences together, so houses in the
    # sample on the same street knock each other out; this one doesn't.)
    from landlord_radar.normalise import normalise_address

    idx_all, _ = _licence_index(conn)
    one = []
    for r in sample.itertuples():
        a = normalise_address(f"{r.street}, {r.ow}")
        others = set(idx_all.on_street(a, pcs.get((a.street_key, a.postcode_outward)))) - {r.licence_id}
        one.append(not others and (a.street_key, a.postcode_outward) in known)
    k1 = sum(one)
    out["only_own_missing"] = {"false_strong": k1, "rate": round(k1 / len(one), 4) if one else None,
                               "ci95": wilson(k1, len(one))}
    own = set(sample["licence_id"])
    for p in drop_rates:
        drop = set(all_ids[rng.random(len(all_ids)) < p]) | own
        idx, _ = _licence_index(conn, drop)
        v = [_verdict(f"{r.street}, {r.ow}", idx, known, pcs) for r in sample.itertuples()]
        k = sum(x == "strong" for x in v)
        by_c = (pd.DataFrame({"council": sample["council"], "strong": [x == "strong" for x in v]})
                .groupby("council")["strong"].mean().round(4).to_dict())
        out["by_rate"].append({
            "drop_rate": p, "false_strong_given_own_missing": round(k / len(v), 4) if v else None,
            "ci95": wilson(k, len(v)), "expected_false_accusations_per_licensed_house": round(p * k / len(v), 4) if v else None,
            "by_council": by_c})
    return out


def address_variant_robustness(conn, *, per_council: int = 150, seed: int = 0) -> dict[str, Any]:
    """Licensed houses written in harmless variants of the advert form. None of these
    should turn "licences on this street" into "no licence on this street"."""
    import re as _re

    sample = _licensed_house_sample(conn, per_council, seed)
    known, pcs = _epc_streets(conn)
    idx, _ = _licence_index(conn)
    rng = np.random.default_rng(seed + 2)
    abbr = [(r"\bRoad\b", "Rd"), (r"\bStreet\b", "St"), (r"\bAvenue\b", "Ave"), (r"\bLane\b", "Ln"),
            (r"\bRd\b", "Road"), (r"\bSt\b", "Street"), (r"\bAve\b", "Avenue")]

    def town(c):
        return "London" if c in _LONDON else c.split(",")[0]

    def typo(s):
        letters = [i for i in range(1, len(s) - 2) if s[i].isalpha() and s[i + 1].isalpha()]
        if not letters:
            return s
        i = int(rng.choice(letters))
        return s[:i] + s[i + 1] + s[i] + s[i + 2:]

    def abbreviate(s):
        for pat, rep in abbr:
            if _re.search(pat, s):
                return _re.sub(pat, rep, s)
        return s

    variants = {
        "as_written": lambda r: f"{r.street}, {r.ow}",
        "abbreviation": lambda r: f"{abbreviate(r.street)}, {r.ow}",
        "town_with_comma": lambda r: f"{r.street}, {town(r.council)}, {r.ow}",
        "town_no_comma": lambda r: f"{r.street} {town(r.council)}, {r.ow}",
        "upper_case": lambda r: f"{r.street.upper()}, {r.ow}",
        "no_apostrophes": lambda r: f"{r.street.replace(chr(39), '')}, {r.ow}",
        "leading_the": lambda r: f"The {r.street}, {r.ow}",
        "one_letter_typo": lambda r: f"{typo(r.street)}, {r.ow}",
    }
    harmless = {"abbreviation", "town_with_comma", "town_no_comma", "upper_case", "no_apostrophes", "leading_the"}
    out: dict[str, Any] = {"n_houses": int(len(sample)), "variants": {}}
    base = [_verdict(variants["as_written"](r), idx, known, pcs) for r in sample.itertuples()]
    for name, f in variants.items():
        v = [_verdict(f(r), idx, known, pcs) for r in sample.itertuples()] if name != "as_written" else base
        n = len(v)
        k = sum(x == "strong" for x in v)
        # Against the same address as written: any change of verdict (abstaining included),
        # and the harmful one, to "no licence on this street", which the gate holds.
        flips = sum(a != b for a, b in zip(v, base))
        to_strong = sum(a == "strong" and b != "strong" for a, b in zip(v, base))
        ex = [f(r) for r, x, b0 in zip(sample.itertuples(), v, base) if x == "strong" and b0 != "strong"][:3]
        out["variants"][name] = {
            "false_strong": k, "flips": flips, "flip_rate": round(flips / n, 4) if n else None,
            "flips_to_strong": to_strong, "rate": round(to_strong / n, 4) if n else None,
            "abstain_rate": round(sum(x == "abstain" for x in v) / n, 4) if n else None, "examples": ex,
            "ok": (to_strong / n <= LIMITS["address_variant_false_strong_max"]) if (n and name in harmless) else True}
    return out


def _listing_from_row(r) -> "Any":
    from landlord_radar.normalise import CanonAddress
    from landlord_radar.schema import Listing, Tenure

    try:
        tenure = Tenure(r.tenure) if isinstance(r.tenure, str) else Tenure.UNKNOWN
    except ValueError:
        tenure = Tenure.UNKNOWN
    return Listing(
        listing_id=r.listing_id, source="openrent", seen=r.seen,
        address=CanonAddress(street_key=r.street_key, primary_number=None, number_suffix=None, sub_building=None,
                             postcode_outward=r.postcode_outward, postcode_inward=None),
        bedrooms=int(r.bedrooms) if pd.notna(r.bedrooms) else None,
        max_tenants=int(r.max_tenants) if pd.notna(r.max_tenants) else None,
        tenure=tenure, rent_pcm=float(r.rent_pcm) if pd.notna(r.rent_pcm) else None,
        description=r.description if isinstance(r.description, str) else "",
        property_type=r.property_type if isinstance(r.property_type, str) else None,
    )


def wording_robustness(conn, *, n: int = 600, seed: int = 0) -> dict[str, Any]:
    """Does a harmless rewrite of the advert change whether it needs an HMO licence?
    And how much does deleting the sharing cues hide (the evasion gap)?"""
    import re as _re

    from landlord_radar.licensing import required_licences
    from landlord_radar.schema import SchemeType

    df = conn.execute(
        """
        SELECT listing_id, seen, street_key, postcode_outward, bedrooms, max_tenants, tenure, rent_pcm,
               description, property_type
        FROM listings WHERE bedrooms >= 5 AND description IS NOT NULL AND length(description) > 80
        QUALIFY row_number() OVER (PARTITION BY listing_id ORDER BY seen DESC) = 1
        """
    ).fetchdf()
    df = df.sample(min(n, len(df)), random_state=seed) if len(df) else df

    def mandatory(listing) -> bool:
        return any(r.scheme is SchemeType.MANDATORY for r in required_licences(listing, [], council=None))

    def sentences(t):
        return [x for x in _re.split(r"(?<=[.!?])\s+|\n+", t) if x.strip()]

    share_cue = _re.compile(r"shar|per room|students?\b|room(s)? (to|for) (let|rent)|professionals|housemate|flatmate|pppw|bills? (are )?included", _re.I)
    edits = {
        "lower_case": lambda t: t.lower(),
        "upper_case": lambda t: t.upper(),
        "no_punctuation": lambda t: _re.sub(r"[^\w\s£]", " ", t),
        "sentences_reversed": lambda t: " ".join(reversed(sentences(t))),
        "neutral_boilerplate": lambda t: t + " Close to local shops, parks and transport links. Viewings available.",
    }
    base_rows, flips, examples = 0, defaultdict(int), defaultdict(list)
    evaded = still = 0
    for r in df.itertuples():
        lst = _listing_from_row(r)
        base = mandatory(lst)
        base_rows += 1
        for name, f in edits.items():
            if mandatory(lst.model_copy(update={"description": f(lst.description)})) != base:
                flips[name] += 1
                if len(examples[name]) < 3:
                    examples[name].append(r.listing_id)
        if base:
            stripped = " ".join(s for s in sentences(lst.description) if not share_cue.search(s))
            if mandatory(lst.model_copy(update={"description": stripped})):
                still += 1
            else:
                evaded += 1
    out = {"n_adverts": base_rows, "harmless_edits": {}}
    for name in edits:
        k = flips[name]
        out["harmless_edits"][name] = {"flips": k, "rate": round(k / base_rows, 4) if base_rows else None,
                                       "examples": examples[name],
                                       "ok": (k / base_rows <= LIMITS["wording_flip_max"]) if base_rows else True}
    n_m = evaded + still
    out["evasion"] = {"needing_mandatory": n_m, "still_caught_after_deleting_sharing_cues": still,
                      "hidden_by_deleting_sharing_cues": evaded,
                      "hidden_share": round(evaded / n_m, 4) if n_m else None}
    return out


def same_home_consistency(df: pd.DataFrame, *, n_perm: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Adverts that are the same home (re-posts, room-by-room adverts) should get the same
    verdict. Agreement is compared with chance agreement for random pairs in the same
    council and size (a kappa-style statistic)."""
    d = df.copy()
    d["landlord"] = landlord_key(d)
    d = d.dropna(subset=["landlord"])
    d["prop_key"] = (d["postcode_outward"].astype(str) + "|" + d["street_key"].astype(str) + "|" + d["landlord"]
                     + "|" + d["bedrooms"].astype(str) + "|" + d["property_type"].astype(str))
    groups = d.groupby("prop_key").filter(lambda g: len(g) >= 2)
    out: dict[str, Any] = {"n_homes_with_2plus_adverts": int(groups["prop_key"].nunique()),
                           "n_adverts": int(len(groups)), "outcomes": {}}
    rng = np.random.default_rng(seed)
    strata_sh = d[["council", "bed_band"]].astype(str).agg("|".join, axis=1).to_numpy()
    order_sh, multi_sh = _prepare_strata_perm(strata_sh)
    codes_sh = pd.factorize(d["prop_key"])[0]
    in_multi = d["prop_key"].isin(groups["prop_key"]).to_numpy()
    codes_multi = codes_sh[in_multi]
    c_multi = np.bincount(codes_multi)
    sel_multi = c_multi > 0
    for col in ("flagged", "licence_strong", "mandatory_any"):
        g = groups.groupby("prop_key")[col]
        mixed = int((g.nunique() > 1).sum())
        any_pos = int(g.max().sum())
        # Chance: the same number of adverts per home, drawn at random within council x size.
        y = d[col].astype(int).to_numpy()
        null_mixed = []
        for _ in range(n_perm):
            yp = y[_permute_within_prepared(order_sh, multi_sh, rng)]
            s = np.bincount(codes_multi, weights=yp[in_multi], minlength=len(c_multi))
            null_mixed.append(int(((s[sel_multi] > 0) & (s[sel_multi] < c_multi[sel_multi])).sum()))
        nm = float(np.mean(null_mixed))
        out["outcomes"][col] = {
            "homes_with_any_positive": any_pos, "homes_with_mixed_verdicts": mixed,
            "disagreement_among_positive_homes": round(mixed / any_pos, 4) if any_pos else None,
            "chance_mixed": round(nm, 1),
            "kappa_like": round(1 - mixed / nm, 3) if nm > 0 else None,
            "examples": g.nunique()[g.nunique() > 1].index[:3].tolist(),
        }
    return out


def fairness_by_rent(df: pd.DataFrame, *, n_perm: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Are cheaper lets flagged more, within the same council and size? Rent quintile
    within council x size band stands in for area deprivation (no deprivation index is
    held). Alongside the flag rates, the data-quality gradient: a gap in EPC coverage or
    register reach by rent level would mean cheaper lets are judged on worse data."""
    d = df.dropna(subset=["rent_pcm"]).copy()
    d = d[(d["rent_pcm"] > 100) & (d["rent_pcm"] < 30000)]
    d["stratum"] = d[["council", "bed_band"]].astype(str).agg("|".join, axis=1)
    d = d.groupby("stratum").filter(lambda g: len(g) >= 25)
    d["rent_q"] = d.groupby("stratum")["rent_pcm"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int))
    d["street_in_epc"] = d["street_dwellings"] > 0
    out: dict[str, Any] = {"n_adverts": int(len(d)), "n_strata": int(d["stratum"].nunique()), "by_quintile": [],
                           "note": "Quintile 1 = cheapest fifth of lets of that size in that council."}
    for q, g in d.groupby("rent_q"):
        n = len(g)
        out["by_quintile"].append({
            "rent_quintile": int(q), "n": n,
            "flagged": round(float(g["flagged"].mean()), 4), "flagged_ci95": wilson(int(g["flagged"].sum()), n),
            "licence_strong": round(float(g["licence_strong"].mean()), 4),
            "street_in_epc": round(float(g["street_in_epc"].mean()), 4),
            "street_has_licences": round(float((g["street_licences"] > 0).mean()), 4)})
    rng = np.random.default_rng(seed)
    strata = pd.factorize(d["stratum"])[0]
    order_fr, multi_fr = _prepare_strata_perm(strata)
    q = d["rent_q"].to_numpy().astype(float)
    q_c = q - q.mean()
    q_norm = math.sqrt(float((q_c * q_c).sum()))
    for col in ("flagged", "licence_strong", "street_in_epc"):
        y = d[col].astype(float).to_numpy()
        y_c = y - y.mean()
        y_norm = math.sqrt(float((y_c * y_c).sum()))
        denom = q_norm * y_norm
        obs = float((q_c * y_c).sum() / denom) if denom > 0 else 0.0
        null = []
        for _ in range(n_perm):
            yp = y[_permute_within_prepared(order_fr, multi_fr, rng)]
            null.append(float((q_c * (yp - y.mean())).sum() / denom) if denom > 0 else 0.0)
        null = np.asarray(null)
        out[f"trend_{col}"] = {"corr_with_rent_quintile": round(obs, 4),
                               "p_two_sided": round((1 + int((np.abs(null) >= abs(obs)).sum())) / (1 + n_perm), 4)}
    return out


# ---------------------------------------------------------------------------
# Confounder placebos: is a flag about the home, or about the data behind it?
# ---------------------------------------------------------------------------

def _large_lets(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["bedrooms"].ge(5)) | (df["max_tenants"].ge(5))]


def landlord_test_calibration(props: pd.DataFrame, strata_cols: list[str], *, n_outcomes: int = 100,
                              n_perm: int = 200, seed: int = 0) -> dict[str, Any]:
    """Does the landlord placebo cry wolf? Outcomes drawn at random, with each stratum's
    real flag rate but independent of who the landlord is, are run through the same
    test. A well-calibrated test gives p < 0.05 for about 5% of them; many more would
    mean its "landlord effect" can appear from nothing."""
    p = props.reset_index(drop=True)
    strata = (pd.factorize(p[strata_cols].astype(str).agg("|".join, axis=1))[0]
              if strata_cols else np.zeros(len(p), dtype=int))
    rate = pd.Series(p["flagged"].astype(float).to_numpy()).groupby(strata).transform("mean").to_numpy()
    rng = np.random.default_rng(seed)
    pvals = []
    for i in range(n_outcomes):
        fake = p.assign(fake=rng.random(len(p)) < rate)
        r = landlord_placebo(fake, strata_cols, outcome="fake", n_perm=n_perm, seed=seed + 1 + i)
        pvals.append(r["stats"]["flagged_pairs"]["p_upper"])
    pv = np.asarray(pvals)
    share = float((pv < 0.05).mean())
    # With n_outcomes draws, a fair test lands above 5% + 2 s.e. only rarely.
    limit = 0.05 + 2 * math.sqrt(0.05 * 0.95 / n_outcomes)
    return {"strata": strata_cols or ["none"], "n_outcomes": n_outcomes, "n_perm": n_perm,
            "share_p_below_005": round(share, 3), "expected": 0.05, "limit": round(limit, 3),
            "ok": share <= limit}


def register_signal_placebo(conn, df: pd.DataFrame, *, n_rep: int = 200, seed: int = 0) -> dict[str, Any]:
    """Does our copy of the register know where HMOs are? For each advert, the share
    whose street has an HMO licence on it, against the same share when each advert is
    given a random street of the same size in the same postcode district. A register
    that carries real information puts licences on the streets where large lets are
    advertised more often than chance (lift above 1), and more so than for 1-2 bed lets.
    A lift near 1 would mean "no licence on this street" says little about the street."""
    streets = conn.execute(
        """
        WITH s AS (SELECT street_key, postcode_outward, count(DISTINCT coalesce(uprn, address_raw)) AS n
                   FROM epc_records GROUP BY 1, 2),
             l AS (SELECT street_key, postcode_outward, count(*) AS k FROM licences
                   WHERE lower(coalesce(scheme, '')) != 'selective' GROUP BY 1, 2)
        SELECT s.postcode_outward, s.n, coalesce(l.k, 0) > 0 AS has_lic
        FROM s LEFT JOIN l USING (street_key, postcode_outward)
        WHERE s.postcode_outward IN (SELECT DISTINCT postcode_outward FROM licences)
        """
    ).fetchdf()
    bands = [0, 10, 30, 80, 10**6]
    streets["band"] = pd.cut(streets["n"], bands, labels=False)
    pools = {k: g["has_lic"].to_numpy() for k, g in streets.groupby(["postcode_outward", "band"])}
    rng = np.random.default_rng(seed)
    d = df[df["street_dwellings"].gt(0) & df["postcode_outward"].isin(streets["postcode_outward"].unique())].copy()
    d["band"] = pd.cut(d["street_dwellings"], bands, labels=False)
    out: dict[str, Any] = {"groups": {}}
    for name, sel in (("large_lets", d["bedrooms"].ge(5) | d["max_tenants"].ge(5)),
                      ("small_lets_1_2_bed", d["bedrooms"].le(2))):
        g = d[sel]
        keys = list(zip(g["postcode_outward"], g["band"]))
        keys = [k for k in keys if k in pools and len(pools[k])]
        if not keys:
            continue
        g = g[[k in pools and len(pools[k]) > 0 for k in zip(g["postcode_outward"], g["band"])]]
        obs = float((g["street_licences"] > 0).mean())
        null = np.array([np.mean([pools[k][rng.integers(len(pools[k]))] for k in keys]) for _ in range(n_rep)])
        out["groups"][name] = {
            "n": int(len(g)), "observed": round(obs, 4), "placebo_mean": round(float(null.mean()), 4),
            "placebo_95": [round(float(np.percentile(null, 2.5)), 4), round(float(np.percentile(null, 97.5)), 4)],
            "lift": round(obs / null.mean(), 3) if null.mean() > 0 else None,
            "p_upper": round((1 + int((null >= obs).sum())) / (1 + n_rep), 4),
        }
    lg, sm = out["groups"].get("large_lets"), out["groups"].get("small_lets_1_2_bed")
    out["ok"] = bool(lg and lg["lift"] and lg["lift"] > 1 and lg["p_upper"] < 0.05
                     and (not sm or not sm["lift"] or lg["lift"] > sm["lift"]))
    return out


def register_lag_confounder(conn, df: pd.DataFrame, *, n_perm: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Are flags piling up in adverts seen long after our copy of the register was
    taken? A licence granted since the copy is missing from it, so if the "no licence"
    rate climbs with that gap, part of what we flag is licences we haven't seen yet.
    Large lets, within council (each council has one copy date).

    The outcome is the raw register signal, not the published finding: whether the
    advert's street (one the EPC register knows) has no HMO licence in our copy. The
    strong finding itself is gated on the copy's date, so testing it against the gap
    would only show the gate working."""
    snap = dict(conn.execute("SELECT council, max(snapshot_date) FROM registers GROUP BY 1").fetchall())
    d = _large_lets(df).copy()
    d = d[d["council"].isin(snap) & d["street_dwellings"].gt(0)]
    d["no_licence_on_street"] = d["street_licences"].eq(0)
    d["lag"] = (pd.to_datetime(d["seen"]) - pd.to_datetime(d["council"].map(snap))).dt.days
    d["lag_band"] = pd.cut(d["lag"], [-10**5, 0, 60, 120, 10**5],
                           labels=["before copy", "0-60 days after", "61-120 days after", "121+ days after"]).astype(str)
    d["within_delta"] = d["no_licence_on_street"].astype(float) - d.groupby("council")["no_licence_on_street"].transform("mean")
    by_lag_within = [
        {
            "lag_band": str(band),
            "n": int(len(g)),
            "delta": round(float(g["within_delta"].mean()), 4),
            "adjusted_rate": round(float(d["no_licence_on_street"].mean() + g["within_delta"].mean()), 4),
        }
        for band, g in d.groupby("lag_band", observed=False)
    ]
    out: dict[str, Any] = {"n_large_lets": int(len(d)), "outcome": "no_licence_on_street",
                           "by_lag": rate_table(d, "lag_band", "no_licence_on_street"),
                           "by_lag_within_council": by_lag_within}
    if len(d) > 30 and d["lag"].std() > 0:
        rng = np.random.default_rng(seed)
        strata = pd.factorize(d["council"])[0]
        order_lag, multi_lag = _prepare_strata_perm(strata)
        x = d["lag"].to_numpy(float)
        y = d["no_licence_on_street"].astype(float).to_numpy()
        # Demean within council so cross-council baseline differences don't create a spurious trend.
        x_dm = x - d.groupby("council")["lag"].transform("mean").to_numpy(float)
        y_mean_c = d.groupby("council")["no_licence_on_street"].transform("mean").to_numpy(float)
        y_dm = y - y_mean_c
        x_sd, y_sd = float(x_dm.std()), float(y_dm.std())
        denom = float(len(d)) * x_sd * y_sd
        obs = float((x_dm * y_dm).sum() / denom) if denom > 0 else 0.0
        if denom > 0:
            null = np.empty(n_perm, dtype=float)
            for idx_p in range(n_perm):
                yp_dm = y[_permute_within_prepared(order_lag, multi_lag, rng)] - y_mean_c
                null[idx_p] = float((x_dm * yp_dm).sum() / denom)
        else:
            null = np.zeros(n_perm, dtype=float)
        p = (1 + int((null >= obs).sum())) / (1 + n_perm)
        out["trend"] = {"corr_lag_with_strong": round(obs, 4), "p_upper": round(p, 4)}
        out["ok"] = not (obs > 0 and p < 0.01)
    else:
        out["ok"] = True
    return out


def completeness_confounder(df: pd.DataFrame, registers: list[dict[str, Any]],
                            published_ids: set[str] | None = None) -> dict[str, Any]:
    """Do councils with patchier copies of their register get flagged more? Each
    council's strong "no licence" rate on large lets against how complete our copy is
    (official licensed count and issue-date gaps). A strong negative link would mean the
    flags track holes in the register rather than unlicensed homes. Councils with 20+
    large lets."""
    comp = {r["council"]: (r.get("completeness") or {}).get("mandatory") for r in registers}
    rows = []
    for c, g in _large_lets(df).groupby("council"):
        if c in comp and comp[c] is not None and len(g) >= 20:
            k = int(g["licence_strong"].sum())
            pub = int(g["listing_id"].isin(published_ids).sum()) if published_ids is not None else None
            rows.append({"council": c, "n": int(len(g)), "completeness": round(float(comp[c]), 3),
                         "strong": k, "strong_rate": round(k / len(g), 4), "ci95": wilson(k, len(g)),
                         "published": pub})
    out: dict[str, Any] = {"councils": sorted(rows, key=lambda r: r["completeness"])}
    if len(rows) >= 5:
        r = pd.DataFrame(rows)
        rho = float(r["completeness"].rank().corr(r["strong_rate"].rank()))
        out["spearman"] = round(rho, 3)
        out["ok"] = not (rho < -0.6)
    else:
        out["ok"] = True
    return out


def register_staleness_backtest(
    conn,
    fit: dict[str, Any] | None = None,
    *,
    horizons_months: tuple[int, ...] = (2, 4, 6),
) -> dict[str, Any]:
    """Temporal backtest of register_staleness.still_unlicensed() across councils with issue dates.

    Holds out the last 2, 4, and 6 months before each council's effective copy date T1 (cutoff T0)
    and measures how often 5+ bed adverts on streets unlicensed at T0 received a licence in (T0, T1],
    comparing observed survival (1 - newly_licensed_rate) against exp(-h * months).
    Also tracks how many grants in (T0, T1] fell on already-licensed streets (renewals vs new streets).
    """
    import landlord_radar.register_staleness as rs

    fit = rs.load_fit() if fit is None else fit
    councils = {
        c: info
        for c, info in sorted((fit.get("councils") or {}).items())
        if isinstance(info, dict) and info.get("effective_date") and info.get("hazard_per_month") is not None
    }
    if not councils:
        return {"horizons": [], "ok": True, "note": "No fitted council hazard rates available."}

    # Map each postcode_outward cleanly to its primary council by licence count.
    outward_rows = conn.execute(
        """
        SELECT postcode_outward, council
        FROM (
            SELECT postcode_outward, council, count(*) AS n,
                   row_number() OVER (PARTITION BY postcode_outward ORDER BY count(*) DESC, council) AS rn
            FROM licences
            WHERE postcode_outward IS NOT NULL AND trim(postcode_outward) != ''
            GROUP BY 1, 2
        )
        WHERE rn = 1
        """
    ).fetchall()
    outwards_by_council: dict[str, list[str]] = defaultdict(list)
    for ow, c in outward_rows:
        outwards_by_council[str(c)].append(str(ow))

    horizons: list[dict[str, Any]] = []
    any_worst_optimistic = False
    ok_overall = True
    for delta_m in horizons_months:
        tot_n = 0
        tot_got = 0
        pred_sum = 0.0
        tot_grants = 0
        tot_new_st_grants = 0
        by_council = []
        for council, info in councils.items():
            ows = outwards_by_council.get(council)
            if not ows:
                continue
            try:
                eff = dt.date.fromisoformat(str(info["effective_date"])[:10])
                h = float(info["hazard_per_month"])
            except (TypeError, ValueError):
                continue
            t0 = eff - dt.timedelta(days=int(round(delta_m * rs.DAYS_PER_MONTH)))
            grant_row = conn.execute(
                """
                WITH before_st AS (
                    SELECT DISTINCT street_key FROM licences WHERE council = ? AND (issued IS NULL OR issued <= ?)
                )
                SELECT count(*), coalesce(sum(CASE WHEN b.street_key IS NULL THEN 1 ELSE 0 END), 0)
                FROM licences l
                LEFT JOIN before_st b ON b.street_key = l.street_key
                WHERE l.council = ? AND l.issued > ? AND l.issued <= ?
                """,
                [council, t0, council, t0, eff],
            ).fetchone()
            grants_win = int(grant_row[0] or 0)
            new_st_win = int(grant_row[1] or 0)
            tot_grants += grants_win
            tot_new_st_grants += new_st_win

            ph = ",".join("?" for _ in ows)
            row = conn.execute(
                f"""
                WITH lic_t0 AS (
                    SELECT DISTINCT street_key FROM licences WHERE council = ? AND (issued IS NULL OR issued <= ?)
                ),
                lic_after AS (
                    SELECT DISTINCT street_key FROM licences WHERE council = ? AND issued > ? AND issued <= ?
                )
                SELECT count(*), count(la.street_key)
                FROM listings l
                LEFT JOIN lic_t0 lb ON lb.street_key = l.street_key
                LEFT JOIN lic_after la ON la.street_key = l.street_key
                WHERE l.bedrooms >= 5
                  AND l.street_key IS NOT NULL
                  AND l.postcode_outward IN ({ph})
                  AND lb.street_key IS NULL
                """,
                [council, t0, council, t0, eff, *ows],
            ).fetchone()
            n = int(row[0] or 0)
            got = int(row[1] or 0)
            if n == 0:
                continue
            obs = 1.0 - got / n
            pred = math.exp(-h * delta_m)
            diff = obs - pred
            tot_n += n
            tot_got += got
            pred_sum += pred * n
            if n >= 20 and diff < -0.05:
                any_worst_optimistic = True
            by_council.append({
                "council": council,
                "n": n,
                "got_street_licence": got,
                "observed_still_unlicensed": round(obs, 4),
                "predicted_still_unlicensed": round(pred, 4),
                "diff_obs_minus_pred": round(diff, 4),
                "grants_in_window": grants_win,
                "grants_on_new_streets": new_st_win,
            })
        if tot_n:
            obs_all = 1.0 - tot_got / tot_n
            pred_all = pred_sum / tot_n
            diff_all = obs_all - pred_all
            if delta_m == horizons_months[0] and tot_n >= 100 and diff_all < -0.10:
                ok_overall = False
            worst = min(
                (r for r in by_council if r["n"] >= 20),
                key=lambda r: r["diff_obs_minus_pred"],
                default=None,
            )
            horizons.append({
                "months": delta_m,
                "n_adverts": tot_n,
                "got_street_licence": tot_got,
                "observed_still_unlicensed": round(obs_all, 4),
                "predicted_still_unlicensed": round(pred_all, 4),
                "diff_obs_minus_pred": round(diff_all, 4),
                "total_grants_in_window": tot_grants,
                "grants_on_new_streets": tot_new_st_grants,
                "share_grants_on_new_streets": round(tot_new_st_grants / tot_grants, 4) if tot_grants else None,
                "worst_optimistic": worst if (worst and worst["diff_obs_minus_pred"] < 0) else None,
            })
    return {
        "horizons": horizons,
        "any_optimistic_council": any_worst_optimistic,
        "ok": ok_overall,
        "note": (
            "Temporal backtest comparing exp(-h * months) against held-out licence issue dates. "
            "Because grants_per_month includes renewals on already-licensed homes, the formula is "
            "conservative on average, though individual student-turnover councils can run lower, "
            "and pending applications never show in register exports."
        ),
    }



# ---------------------------------------------------------------------------
# Public summary: the checks, in plain words, for the site's About page
# ---------------------------------------------------------------------------

RELIABILITY_BANDS = ((0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 1.0001))


def _top_active_flag(flags: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    from landlord_radar.site_api import top_flag

    return top_flag(flags)


def _reliability_bins(pairs: list[tuple[float, bool]]) -> list[dict[str, Any]]:
    out = []
    for lo, hi in RELIABILITY_BANDS:
        b = [(p, y) for p, y in pairs if lo <= p < hi]
        if not b:
            continue
        k = sum(1 for _p, y in b if y)
        out.append({"band": f"{lo:.2f}-{min(hi, 1.0):.2f}", "n": len(b),
                    "mean_predicted": round(sum(p for p, _y in b) / len(b), 3),
                    "observed": round(k / len(b), 3), "ci95": wilson(k, len(b))})
    return out


def identity_label(p: dict[str, Any]) -> tuple[float, bool, str] | None:
    """(predicted identity, was it right, "licence" | "house") from a Street View photo
    check, or None when the check can't say.

    What "right" means depends on the finding. A licence finding says the advert is one
    of the unlicensed homes on the street, so it is right when the house Street View
    lands on (by photo, or a house number read in the advert's photos) isn't on the
    register (door_licensed is False) and wrong when it is; a confirmed match to a
    different unlicensed house still counts as right. A finding from one house's records
    (EPC band, room count) is right only when Street View confirms that same house."""
    sv = p.get("sv_verification") or {}
    st, before = sv.get("status"), sv.get("p_identity_before")
    if st not in ("confirmed_match", "refuted_wrong_uprn") or not sv.get("has_exterior_photo") or before is None:
        return None
    # Held-back rows carry no flag_kinds, and a refuted finding has no active flag: fall
    # back to the strongest flag of any status, struck ones included, so a licence finding
    # Street View refuted is still judged as a licence finding.
    every = [*(p.get("calibrated_flags") or []), *(p.get("struck_flags") or [])]
    f = (_top_active_flag(p.get("calibrated_flags"))
         or max(every, key=lambda x: x.get("p_joint") or 0, default=None) or {})
    kinds = p.get("flag_kinds") or p.get("all_flag_kinds") or ([f["kind"]] if f.get("kind") else [])
    if f.get("scope") == "licence" or any(str(k).startswith("no_licence_") for k in kinds[:1]):
        if st != "confirmed_match":
            return None
        dl = sv.get("door_licensed")
        if dl is None:
            return None
        return float(before), dl is False, "licence"
    same_house = st == "confirmed_match" and sv.get("match_source") not in ("street_sweep", "door_number")
    return float(before), same_house, "house"


def reliability(payload: dict[str, Any], outcomes: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Do the published probabilities mean what they say? Predicted against observed, in
    bands, for each half of a finding (invariant 1: they are checked separately).

    Identity (right house): the labels available today are Street View photo checks with
    an outside photo from the advert, which either matched the suggested house
    (confirmed_match) or didn't (refuted_wrong_uprn), set against p_identity before the
    check. A photo can fail to match the right house (angle, season, a gallery with no
    clear front), so the observed share is a lower bound on how often the house was
    right. What matters most is whether it rises with the prediction.

    Breach (rule broken, if it is that house): no labels yet. `outcomes` takes reviewer
    or council outcomes (listing_id, outcome: breach / no_breach / wrong_house) as they
    arrive; until then the check reports how coarse the breach scores are: they come
    from a few hand-set values per kind of evidence (licensing.infer_households), which
    is what draws the horizontal bands on the site's chart."""
    items = list(payload.get("properties") or []) + list(payload.get("held_back") or [])
    id_pairs: list[tuple[float, bool]] = []
    pairs_by_scope: dict[str, list[tuple[float, bool]]] = {"licence": [], "house": []}
    by_scope = {"licence": 0, "house": 0}
    for p in items:
        label = identity_label(p)
        if label is not None:
            id_pairs.append(label[:2])
            pairs_by_scope[label[2]].append(label[:2])
            by_scope[label[2]] += 1
    id_bins = _reliability_bins(id_pairs)
    bins_by_scope = {s: _reliability_bins(ps) for s, ps in pairs_by_scope.items() if ps}
    rising = None
    solid = [b for b in id_bins if b["n"] >= 5]  # bands too thin to read are left out
    if len(solid) >= 2:
        rising = solid[-1]["observed"] - solid[0]["observed"]
    rise_by_scope: dict[str, float] = {}
    for s_name, s_bins in bins_by_scope.items():
        s_solid = [b for b in s_bins if b["n"] >= 5]
        if len(s_solid) >= 2:
            rise_by_scope[s_name] = round(s_solid[-1]["observed"] - s_solid[0]["observed"], 3)

    breach_values: dict[float, int] = {}
    by_id: dict[str, dict[str, Any]] = {}
    for p in items:
        f = _top_active_flag(p.get("calibrated_flags"))
        if f is None:
            continue
        v = round(float(f["p_breach"]), 3)
        breach_values[v] = breach_values.get(v, 0) + 1
        by_id[str(p.get("listing_id"))] = f
    n_findings = sum(breach_values.values())
    top = sorted(breach_values.items(), key=lambda kv: -kv[1])[:5]
    breach_pairs = []
    for o in outcomes or []:
        f = by_id.get(str(o.get("listing_id")))
        if f is not None and o.get("outcome") in ("breach", "no_breach"):
            breach_pairs.append((float(f["p_breach"]), o["outcome"] == "breach"))
    return {
        "identity": {"source": "street_view_photo_check", "n": len(id_pairs), "by_scope": by_scope,
                     "n_matched": sum(1 for _p, y in id_pairs if y), "bins": id_bins,
                     "bins_by_scope": bins_by_scope,
                     "rise_by_scope": rise_by_scope,
                     "rise_low_to_high_band": None if rising is None else round(rising, 3)},
        "breach": {"n_findings": n_findings, "n_distinct_values": len(breach_values),
                   "top_values": [{"p_breach": v, "n": n} for v, n in top],
                   "share_in_top5": round(sum(n for _v, n in top) / n_findings, 3) if n_findings else None,
                   "n_outcomes": len(breach_pairs), "bins": _reliability_bins(breach_pairs)},
    }


def _pct(x: float | None, nd: int = 1) -> str:
    if x is None:
        return "n/a"
    v = 100 * x
    return f"{v:.{nd}f}%" if v < 10 and nd else f"{v:.0f}%"


def _bar(label: str, value: float | None, tone: str = "accent", display: str | None = None) -> dict[str, Any]:
    return {"label": label, "value": float(value or 0.0), "display": display or _pct(value), "tone": tone}


def scheme_expiry_check(schemes_path: Path, today: dt.date | None = None, *, warn_days: int = 14) -> dict[str, Any]:
    """Check schemes.yaml designations for expired or soon-expiring statutory periods."""
    from landlord_radar.licensing import load_designations

    ref_day = today or dt.date.today()
    expiring: list[dict[str, Any]] = []
    expired: list[dict[str, Any]] = []
    lapsed: list[dict[str, Any]] = []
    for d in load_designations(schemes_path):
        if d.end is None:
            continue
        days_left = (d.end - ref_day).days
        rec = {
            "council": d.council,
            "scheme": d.scheme.value,
            "end": d.end.isoformat(),
            "days_remaining": days_left,
        }
        if days_left < 0 and d.lapse_verified is not None and d.lapse_verified >= d.end:
            # Confirmed ended without renewal; in_force_on already stops it applying.
            lapsed.append({**rec, "lapse_verified": d.lapse_verified.isoformat()})
        elif days_left < 0:
            expired.append(rec)
        elif days_left <= warn_days:
            expiring.append(rec)
    return {
        "checked_on": ref_day.isoformat(),
        "expired": expired,
        "expiring_soon": expiring,
        "lapsed_verified": lapsed,
        "ok": not expired,
    }


def public_summary(
    report: dict[str, Any],
    pin: dict[str, Any] | None = None,
    placebo_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The audit as cards for the About page: what each check asks, how, what it found,
    and the rule it is held to. Numbers only; no listing ids, addresses or names."""
    cards: list[dict[str, Any]] = []

    def card(group, key, title, question, how, result, rule, status, *, gate=False, bars=None, items=None):
        cards.append({"group": group, "id": key, "title": title, "question": question, "how": how,
                      "result": result, "rule": rule, "status": status, "gate": gate,
                      "bars": bars or [], "items": items or []})

    G1, G2, G3 = "Does it find the right homes?", "Could something other than a breach explain the flags?", "Hard limits"

    # --- Group 1: right homes -------------------------------------------------------
    lap = report.get("licensed_address_placebo") or {}
    if lap:
        n, k = lap.get("n_houses") or sum(r["n"] for r in lap.get("by_council", [])), lap.get("false_strong")
        if k is None:
            k = sum(r["false_strong"] for r in lap.get("by_council", []))
        rate = (k / n) if n else None
        card(G1, "licensed_address", "Licensed homes written like adverts",
             "If a home is licensed, do we find its licence?",
             "Real licensed homes from each register are written the way an advert writes them "
             "(\"Upney Lane, IG11\": street and district, no house number) and run through the same "
             "address matching. None of them should come out as unlicensed.",
             f"{k:,} of {n:,} licensed homes ({_pct(rate, 2)}) were wrongly called unlicensed."
             + (f" The test covers the {_pct(lap.get('share_licences_uprn_linked'), 0)} of licences that link to an "
                "energy certificate, which is where an advert-style spelling can be taken from; "
                f"{lap.get('n_hard_spellings', 0):,} more homes have awkward addresses (a building name first, a "
                "block of flats); written as an advert most likely would, "
                f"{_pct(lap.get('hard_false_strong_rate'), 1)} of those would be called unlicensed. They are "
                "reported, not held to the limit."
                if lap.get("share_licences_uprn_linked") is not None else ""),
             "Publishing stops above 2%.", "pass" if lap.get("ok", True) else "fail", gate=True,
             bars=[_bar("Wrongly called unlicensed", rate, "illegal", _pct(rate, 2)), _bar("Limit", 0.02, "muted")])
    av, wr = report.get("address_variant_robustness") or {}, report.get("wording_robustness") or {}
    if av or wr:
        harmless_v = {k: v for k, v in (av.get("variants") or {}).items() if k not in ("as_written", "one_letter_typo")}
        vmax = max((v["rate"] for v in harmless_v.values()), default=0.0)
        vflip = max((v.get("flip_rate") or 0.0 for v in harmless_v.values()), default=0.0)
        wmax = max((v["rate"] for v in (wr.get("harmless_edits") or {}).values()), default=0.0)
        ok = all(v.get("ok", True) for v in (av.get("variants") or {}).values()) and \
            all(v.get("ok", True) for v in (wr.get("harmless_edits") or {}).values())
        ev = wr.get("evasion") or {}
        card(G1, "rewrites", "Harmless rewrites",
             "Does the answer change if the same advert is written differently?",
             f"{av.get('n_houses', 0):,} licensed addresses are rewritten (Road/Rd, with or without the town, "
             f"commas) and {wr.get('n_adverts', 0):,} adverts are reworded (capitals, punctuation, sentence "
             "order, stock phrases). None of these should change the outcome.",
             f"Against the same address as written, at most {_pct(vmax, 2)} of address rewrites turned a licence "
             f"found into \"no licence on this street\" (any change of answer, including holding back: "
             f"{_pct(vflip, 2)}), and {_pct(wmax, 2)} of advert rewrites changed whether it needs a licence."
             + (f" Deleting every mention of sharing hides {ev.get('hidden_by_deleting_sharing_cues', 0)} of "
                f"{ev.get('needing_mandatory', 0)} adverts that need a licence: a landlord can evade the "
                "text check, so missing ones are expected." if ev else ""),
             "Publishing stops if more than 2% of any rewrite turn into \"no licence\", or change the licence "
             "requirement.", "pass" if ok else "fail", gate=True,
             bars=[_bar("Address rewrites (worst)", vmax, "accent", _pct(vmax, 2)),
                   _bar("Advert rewrites (worst)", wmax, "accent", _pct(wmax, 2)), _bar("Limit", 0.02, "muted")])
    shc = report.get("same_home_consistency") or {}
    outs = shc.get("outcomes") or {}
    if outs:
        names = {"flagged": "Flagged at all", "licence_strong": "Strong \"no licence\"",
                 "mandatory_any": "Needs a mandatory licence"}
        parts, bars = [], []
        for key, lab in names.items():
            o = outs.get(key)
            if not o:
                continue
            parts.append(f"{lab.lower()}: {o['homes_with_mixed_verdicts']} of {o['homes_with_any_positive']} homes "
                         f"had adverts that disagreed, against about {o['chance_mixed']:.0f} by chance (agreement "
                         f"{o['kappa_like']})")
            if o.get("kappa_like") is not None:
                bars.append(_bar(lab, o["kappa_like"], "ok", f"{o['kappa_like']}"))
        # Held to the finding that matters most, the licence one, not the loosest outcome.
        k = (outs.get("licence_strong") or {}).get("kappa_like")
        card(G1, "same_home", "Same home, same answer",
             "Do two adverts for the same home get the same verdict?",
             f"{shc['n_homes_with_2plus_adverts']:,} homes were advertised more than once (re-posts, one advert "
             "per room). Their verdicts are compared, against how often random pairs of adverts in the same "
             "council and size would disagree. An agreement score of 1 is perfect, 0 is no better than chance.",
             ("; ".join(parts) + ".")[:1].upper() + ("; ".join(parts) + ".")[1:],
             "Reported, not a limit; read as passing when the strong \"no licence\" finding agrees at 0.8 or more.",
             "pass" if k is not None and k >= 0.8 else "watch", bars=bars)

    rel = report.get("reliability") or {}
    if rel:
        idr, br = rel.get("identity") or {}, rel.get("breach") or {}
        bins = idr.get("bins") or []
        solid = [b for b in bins if b["n"] >= 5]
        rise_by_scope = idr.get("rise_by_scope") or {}
        bins_by_scope = idr.get("bins_by_scope") or {}
        rise = idr.get("rise_low_to_high_band")
        scope_notes = []
        for s_name, s_label in (("licence", "licence checks"), ("house", "single-house checks")):
            s_solid = [b for b in bins_by_scope.get(s_name, []) if b["n"] >= 5]
            if len(s_solid) >= 2:
                scope_notes.append(
                    f"for {s_label}, agreement moves from {_pct(s_solid[0]['observed'], 0)} "
                    f"to {_pct(s_solid[-1]['observed'], 0)}"
                )
        if scope_notes:
            flat = bool(rise_by_scope) and all(v < 0.1 for v in rise_by_scope.values())
            prefix = (
                "The agreement rate barely rises with how sure we said we were: "
                if flat else
                "The agreement rate rises with how sure we said we were: "
            )
            trend_txt = (
                prefix
                + f"within each finding type, {'; '.join(scope_notes)}. "
                + ("Either the right-house scores don't yet separate right houses from wrong ones, or the photo "
                   "check misses too many right houses to tell; this check can't yet say which. "
                   if flat else "")
            )
        else:
            flat = rise is not None and rise < 0.1
            trend_txt = (
                "Too few in each band to read a trend yet. " if rise is None else
                "The agreement rate barely rises with how sure we said we were "
                f"({_pct(solid[0]['observed'], 0)} at the low end, {_pct(solid[-1]['observed'], 0)} at the high end). "
                "Either the right-house scores don't yet separate right houses from wrong ones, or the photo "
                "check misses too many right houses to tell; this check can't yet say which. "
                if flat else
                f"The agreement rate rises with how sure we said we were ({_pct(solid[0]['observed'], 0)} at the low "
                f"end, {_pct(solid[-1]['observed'], 0)} at the high end). "
            )
        id_txt = (f"Of {idr['n']:,} adverts whose outside photo Street View could compare and settle, Street View "
                  f"agreed with the finding for {idr['n_matched']:,} (for a missing licence: the confirmed house isn't "
                  "licensed; for a finding from one house's records: it is that house). " + trend_txt
                  if idr.get("n") else "No Street View photo checks yet. ")
        tops = ", ".join(f"{_pct(t['p_breach'], 0)} ({t['n']:,})" for t in (br.get("top_values") or [])[:3])
        if br.get("n_findings", 0) > 0 and tops:
            br_prefix = (
                f"The rule-breached scores take only {br.get('n_distinct_values', 0)} distinct values across "
                f"{br.get('n_findings', 0):,} findings; the commonest are {tops}. Each is a fixed value for one "
                "kind of evidence in the advert (a room let in a shared house, two or more separate sharing cues, "
                "one cue), scaled by how sure we are of the council area and, for a missing licence, by how "
                "complete that council's register copy is: that's what draws the horizontal bands on "
                "the chart. The values were set by hand. "
            )
        else:
            br_prefix = (
                "The rule-breached scores come from a few fixed values set by hand for each kind of evidence in "
                "the advert (a room let in a shared house, two or more separate sharing cues, one cue), scaled by "
                "how sure we are of the council area and, for a missing licence, by how complete that council's "
                "register copy is: that's what draws the horizontal bands on the chart. "
            )
        br_txt = (
            br_prefix
            + (f"{br['n_outcomes']:,} reviewed outcomes so far." if br.get("n_outcomes") else
               "No reviewer or council outcomes have come back yet to check them against; this card fills in "
               "as they do, and the values will be refitted from them.")
        )
        scope_bars = []
        for s_name, s_label in (("licence", "Licence"), ("house", "House")):
            for b in (idr.get("bins_by_scope") or {}).get(s_name, []):
                if b["n"] >= 3:
                    scope_bars.append(
                        _bar(f"{s_label}: said {_pct(b['mean_predicted'], 0)} (n={b['n']:,})",
                             b["observed"], "accent", f"{_pct(b['observed'], 0)} agreed")
                    )
        if not scope_bars:
            scope_bars = [_bar(f"Said {_pct(b['mean_predicted'], 0)} (n={b['n']:,})", b["observed"], "accent",
                               f"{_pct(b['observed'], 0)} agreed") for b in solid]
        card(G1, "reliability", "Do the percentages mean what they say?",
             "When we say 80%, are we right about 80% of the time?",
             "Each finding has two numbers, checked separately: how sure we are it's the right house, and how sure "
             "we are a rule is broken if it is. For the first, our score from before the check is set against "
             "what Street View found when it compared the advert's outside photo with the houses (split by finding "
             "type: licence checks vs. single-house record checks). For the second, the checks are "
             "reviewers' and councils' outcomes, once they arrive.",
             id_txt + br_txt,
             "Reported, not a limit, until there are enough outcomes to fit the values from.",
             "watch" if (flat or rise is None or not br.get("n_outcomes")) else "pass",
             bars=scope_bars)

    # --- Group 2: confounders and placebos -----------------------------------------
    # Prose here is itemised: one short sentence per line, shown as bullets on the site.
    def _lines(*parts):
        return "\n".join(p for p in parts if p)

    def _r(x, nd):
        return "n/a" if x is None else f"{x:.{nd}f}"

    rs = report.get("register_signal_placebo") or {}
    if rs.get("groups"):
        lg, sm = rs["groups"].get("large_lets"), rs["groups"].get("small_lets_1_2_bed")
        bars = []
        if lg:
            bars += [_bar("Large lets: real register", lg["observed"], "accent"),
                     _bar("Large lets: shuffled register", lg["placebo_mean"], "muted")]
        if sm:
            bars += [_bar("1–2 bed lets: real register", sm["observed"], "accent"),
                     _bar("1–2 bed lets: shuffled register", sm["placebo_mean"], "muted")]
        card(G2, "register_signal", "Random streets test",
             "Does our copy of the register really show where shared houses are?",
             _lines("We check if each advert's street has an HMO licence.",
                    "Then we swap in a random street of the same size in the same area. We do this 200 times.",
                    "If the register were just noise, real streets would do no better than random ones."),
             _lines(f"Large lets are on a licensed street {_pct(lg['observed'])} of the time.",
                    f"Random streets: {_pct(lg['placebo_mean'])}. That is {lg['lift']:.1f}× chance.",
                    (f"For 1–2 bed lets it is {sm['lift']:.1f}× chance. So the register points to large shared "
                     "homes, not homes in general.") if sm else "") if lg else "Not enough adverts.",
             "Publishing stops if large lets do no better than chance, or no better than small lets.",
             "pass" if rs.get("ok") else "fail", gate=True, bars=bars)
    lp = ((report.get("landlord_placebo") or {}).get("name_council") or {})
    if lp:
        bars, lines = [], []
        names = {"none": "Shuffled anywhere", "council": "Within council",
                 "district_x_size": "Within area and size", "street_x_size": "Within street and size"}
        for sname, lab in names.items():
            r = lp.get(f"flagged|{sname}")
            if r:
                st = r["stats"]["flagged_pairs"]
                lines.append((lab, st["observed"], st["placebo_mean"], st["p_upper"]))
        if lines:
            obs = lines[0][1]
            bars = [_bar("Observed", 1.0, "accent", f"{obs:.0f} pairs")] + [
                _bar(lab, (m / obs) if obs else 0, "muted", f"{m:.0f}") for lab, _o, m, _p in lines]
        cal = report.get("landlord_test_calibration") or {}
        cal_lines = []
        c_co, c_st = (cal.get("council") or {}), (cal.get("street_x_size") or {})
        if c_co.get("share_p_below_005") is not None:
            cal_lines += ["We also tested the test, on 100 sets of made-up flags that ignore the landlord.",
                          f"Within councils it gave a false alarm {_pct(c_co['share_p_below_005'], 0)} of the time. "
                          "A fair test does this about 5% of the time."]
            if c_st.get("share_p_below_005") is not None:
                cal_lines.append(f"Within street and size it did so {_pct(c_st['share_p_below_005'], 0)} of the time. "
                                 "That strict version is cautious, so it could miss a weak landlord effect.")
        verdict = []
        if lines:
            strict = {k: lp.get(f"flagged|{k}") for k in ("district_x_size", "street_x_size")}
            pw = {k: ((v or {}).get("power") or {}) for k, v in strict.items()}
            verdict.append(f"Landlords have {obs:.0f} pairs of flagged homes.")
            verdict.append(f"Shuffled anywhere: {lines[0][2]:.0f} pairs.")
            for lab, _o, m, pv in lines[1:]:
                verdict.append(f"{lab}: {m:.0f} pairs (p = {pv}).")
            ds, ss = strict["district_x_size"], strict["street_x_size"]
            ds_p = ds["stats"]["flagged_pairs"]["p_upper"] if ds else None
            ss_p = ss["stats"]["flagged_pairs"]["p_upper"] if ss else None
            if ss and not pw["street_x_size"].get("powered", True):
                verdict.append(f"The street-and-size shuffle tells us nothing. Only "
                               f"{_pct(pw['street_x_size'].get('share_flagged_in_mixed_strata'), 0)} of flagged homes "
                               "share a street and size with another landlord's home, so there is little to swap.")
                if ds_p is not None and ds_p < 0.05 and pw["district_x_size"].get("powered", True):
                    verdict.append("Within area and size the pattern is still more than chance. So a landlord "
                                   "effect is possible but not proven. It could also be the streets landlords work in.")
                else:
                    verdict.append("Within area and size it is no more than chance.")
            elif ss_p is not None and ss_p < 0.05:
                verdict.append("It survives even the street-and-size shuffle. That points to the landlords themselves.")
            elif ss_p is not None:
                verdict.append("It goes away under the street-and-size shuffle. So it is about the streets, not the landlords.")
            verdict.append("Either way, the site does not rank landlords. A landlord's other homes never raise a finding.")
        card(G2, "landlord_placebo", "Is it the landlord, or the street?",
             "When one landlord has several flagged homes, is that down to the landlord?",
             _lines("We shuffle the flags between homes. Each landlord keeps the same homes.",
                    "First we shuffle anywhere. Then only between homes in the same council, the same area and "
                    "size, or the same street and size.",
                    "A real landlord effect would survive the strictest shuffle.",
                    "If it is about the area, such as a patchy register, it goes away."),
             _lines(*verdict, *cal_lines) or "Not enough data.",
             "Reported, not a limit. Read it before claiming anything about landlords.",
             "watch", bars=bars)
    lag = report.get("register_lag_confounder") or {}
    if lag.get("by_lag"):
        order = ["before copy", "0-60 days after", "61-120 days after", "121+ days after"]
        lag_rows = lag.get("by_lag_within_council") or lag["by_lag"]
        rows = sorted(lag_rows, key=lambda r: order.index(r["lag_band"]) if r["lag_band"] in order else 9)
        tr = lag.get("trend") or {}
        trend_txt = f"p = {_r(tr.get('p_upper'), 2)}"
        card(G2, "register_lag", "Licences granted since our copy",
             "Are we flagging homes whose licence is just newer than our copy of the register?",
             _lines("A licence granted after we copied the register is not in our copy.",
                    "If that mattered, adverts seen long after the copy would more often be on a street with no licence.",
                    "We compare this rate by how long after the copy the advert was seen.",
                    "We adjust for differences between councils."),
             _lines(*((f"Within each council, it rises no more than chance would ({trend_txt}).",
                       "The bars show the rate over time, adjusted for council.") if lag.get("ok", True) else
                      (f"It rises as the gap grows ({trend_txt}).",
                       "So newer licences are likely being missed. The oldest copies need refreshing.")),
                    f"All claims for a council pause once its copy is over {REGISTER_MAX_AGE_DAYS} days old."),
             "Reported, not a limit.", "pass" if lag.get("ok", True) else "watch",
             bars=[_bar(f"{r['lag_band'][:1].upper()}{r['lag_band'][1:]} (n={r['n']:,})",
                        r.get("adjusted_rate", r.get("rate")), "accent",
                        _pct(r.get("adjusted_rate", r.get("rate")))) for r in rows])
    rsb = report.get("register_staleness_backtest") or {}
    if rsb.get("horizons"):
        hs = rsb["horizons"]
        parts = [
            f"After {h['months']} months, {_pct(h['observed_still_unlicensed'], 1)} stayed unlicensed. "
            f"We predicted {_pct(h['predicted_still_unlicensed'], 1)}."
            for h in hs
        ]
        new_shares = [h["share_grants_on_new_streets"] for h in hs if h.get("share_grants_on_new_streets") is not None]
        new_share_txt = (
            f"Only {_pct(new_shares[-1], 0)} of logged licences were on streets with no licence before. "
            "Many are renewals. So on average the formula is cautious."
            if new_shares else ""
        )
        worsts = [h["worst_optimistic"] for h in hs if h.get("worst_optimistic")]
        worst = min(worsts, key=lambda w: w["diff_obs_minus_pred"], default=None)
        worst_txt = (
            f"But in {worst['council']} it was too hopeful: {_pct(worst['observed_still_unlicensed'], 0)} actual, "
            f"against {_pct(worst['predicted_still_unlicensed'], 0)} predicted (n={worst['n']})."
            if worst and worst["diff_obs_minus_pred"] < -0.05 else ""
        )
        bars_rsb = []
        for h in hs:
            bars_rsb.append(_bar(f"{h['months']}m actual", h["observed_still_unlicensed"], "accent"))
            bars_rsb.append(_bar(f"{h['months']}m model", h["predicted_still_unlicensed"], "muted"))
        card(G2, "register_staleness_backtest", "Checking the register-age discount",
             "Does our register-age formula predict well whether a home stays unlicensed?",
             _lines("We take councils whose licences have dates.",
                    "We hide the last 2, 4 and 6 months of licences before each copy's date.",
                    "Then we check how many large lets on unlicensed streets stayed unlicensed.",
                    "We compare that with what our formula, exp(−h × months), predicted.",
                    "Pending applications never show on registers."),
             _lines(f"We checked {hs[-1]['n_adverts']:,} large lets.", *parts, new_share_txt, worst_txt,
                    "So this discount is a rough safeguard, not a proven probability."),
             "Reported. We watch it if any council falls more than 5 points below the prediction.",
             "watch" if rsb.get("any_optimistic_council") else "pass", bars=bars_rsb)
    cc = report.get("completeness_confounder") or {}
    if cc.get("councils"):
        bands = [("Under 60% complete", 0, 0.6), ("60–90% complete", 0.6, 0.9), ("90%+ complete", 0.9, 1.01)]
        bars, pub_low = [], 0
        for lab, lo, hi in bands:
            rows = [r for r in cc["councils"] if lo <= r["completeness"] < hi]
            n, k = sum(r["n"] for r in rows), sum(r["strong"] for r in rows)
            if n:
                bars.append(_bar(f"{lab} (n={n:,})", k / n, "priority", _pct(k / n)))
            if hi <= 0.6:
                pub_low = sum((r.get("published") or 0) for r in rows)
        worst = max(cc["councils"], key=lambda r: r["strong_rate"])
        card(G2, "completeness", "Patchy registers",
             "Do councils with gaps in our register copy get flagged more?",
             _lines("We measure each copy against the council's own count of licensed HMOs.",
                    "We also look for gaps in licence issue dates.",
                    "Then we compare strong \"no licence\" rates on large lets by how complete each copy is."),
             _lines(f"Before adjusting, yes in places. {worst['council']} ({_pct(worst['completeness'], 0)} complete) "
                    f"has a {_pct(worst['strong_rate'])} strong rate.",
                    "We then scale each finding by the chance that a home missing from that copy is really unlicensed.",
                    f"About {NATIONAL_UNLICENSED_SHARE:.0%} of licensable HMOs are unlicensed nationally. So with a copy "
                    f"holding 60% of licences, a missing home is unlicensed about "
                    f"{p_unlicensed_given_not_found(0.6):.0%} of the time.",
                    f"{pub_low} published alerts come from councils whose copy is under 60% complete.",
                    f"Rank correlation across councils: {cc.get('spearman', 'n/a')}."),
             "Reported, not a limit. A strong negative link (below −0.6) would be flagged.",
             "pass" if cc.get("ok", True) else "watch", bars=bars)
    fr = report.get("fairness_by_rent") or {}
    if fr.get("by_quintile"):
        labs = {1: "Cheapest fifth", 2: "2nd", 3: "3rd", 4: "4th", 5: "Dearest fifth"}
        q = fr["by_quintile"]
        lo, hi = min(r["flagged"] for r in q), max(r["flagged"] for r in q)
        tr = fr.get("trend_flagged") or {}
        cov = [r["street_in_epc"] for r in q]
        cheaper_more = ((tr.get("p_two_sided") or 1) < 0.01 and q[0]["flagged"] > q[-1]["flagged"]
                        and max(cov) - min(cov) < 0.05)
        card(G2, "rent", "Cheaper lets",
             "Are cheaper lets flagged more because of poor data rather than the homes?",
             _lines("Within each council and size, we split lets into fifths by rent.",
                    "We compare flag rates across the fifths.",
                    "We also check how often each fifth's street is in the address data. "
                    "Worse data could mean worse calls for cheaper homes."),
             _lines(f"Flag rates run from {_pct(lo)} to {_pct(hi)} across the fifths (trend p = {tr.get('p_two_sided', 'n/a')}).",
                    f"{_pct(min(cov), 0)}–{_pct(max(cov), 0)} of each fifth's streets are in the address data.",
                    *(("Cheaper lets are flagged more. The address data is just as good for them, so poor data is "
                       "not the cause.",
                       "The likely reason is that cheaper lets of a given size are more often let by the room, "
                       "which needs a licence. We have not tested this yet.") if cheaper_more else ())),
             "Reported, not a limit.", "pass" if (tr.get("p_two_sided") or 1) >= 0.01 else "watch",
             bars=[_bar(labs.get(r["rent_quintile"], str(r["rent_quintile"])), r["flagged"]) for r in q])
    rl = report.get("register_loss_stress") or {}
    if rl.get("by_rate"):
        r10 = next((r for r in rl["by_rate"] if abs(r["drop_rate"] - 0.1) < 1e-9), rl["by_rate"][0])
        card(G2, "register_loss", "If the register missed a licence",
             "What happens to a licensed home that is missing from our register copy?",
             _lines(f"We take {rl['n_houses']:,} licensed homes and delete each one's licence from our copy.",
                    "We do this one at a time, then with some other licences missing too.",
                    "Then we check each home again, as an advert would describe it."),
             _lines((f"With only its own licence missing, {_pct((rl.get('only_own_missing') or {}).get('rate'))} "
                     "would be called unlicensed.") if rl.get("only_own_missing") else "",
                    f"With {_pct(r10['drop_rate'], 0)} of other licences missing too, "
                    f"{_pct(r10['false_strong_given_own_missing'])} would be called unlicensed.",
                    "The rest are saved by other licences on the street, or we hold back.",
                    "This is why findings are scaled down by how complete each copy is.",
                    "It is also why every alert says to check the live register."),
             "Reported, not a limit.", "watch",
             bars=[_bar(f"{_pct(r['drop_rate'], 0)} of licences missing", r["false_strong_given_own_missing"], "priority")
                   for r in rl["by_rate"]])

    if placebo_report and placebo_report.get("classes"):
        cls = placebo_report["classes"]
        items_pl = []
        n_placebo_total = sum(c["n"] for c in cls.values() if c["role"] == "placebo")
        n_pub_placebo = sum(c["published"] for c in cls.values() if c["role"] == "placebo")
        for cname, cdata in cls.items():
            ci = cdata.get("published_ci95")
            ci_str = f" (95% CI ≤{_pct(ci[1], 1)})" if ci else ""
            if cdata.get("role") == "placebo":
                items_pl.append({
                    "label": f"{cname.replace('_', ' ').capitalize()} published{ci_str}",
                    "hits": cdata["published"], "n": cdata["n"],
                    "ok": cdata["published"] == 0, "tested": cdata["n"] > 0,
                })
        pow_num = cls.get("unlicensed_numbered") or {}
        pow_st = cls.get("unlicensed_street_only") or {}
        sep = placebo_report.get("separation_auc") or {}
        card(G2, "end_to_end_placebos", "Innocent adverts, start to finish",
             "If we send innocent adverts through the whole system, do any get published?",
             _lines("We write fake adverts in the style of OpenRent listings. All of them are innocent.",
                    "They include licensed shared houses (by street or door number), selective lets, family homes, "
                    "live-in landlords, 1–2 bed flats, and councils we don't cover.",
                    "They go through every step, up to what the public sees.",
                    "We also send truly unlicensed adverts, to check we still catch real cases."),
             _lines(f"{n_pub_placebo} accusations published across {n_placebo_total:,} innocent adverts.",
                    f"Real cases caught: {_pct(pow_num.get('licence_finding_rate'), 0)} with a door number, "
                    f"{_pct(pow_st.get('licence_finding_rate'), 0)} with only a street.",
                    f"How well it tells innocent from guilty (AUC, where 1 is perfect): "
                    f"{_r(sep.get('numbered'), 2)} with a door number, {_r(sep.get('street_only'), 2)} with only a street."),
             "Publishing stops if any innocent advert is published or accused. It also stops if over 2% of named "
             "licensed homes miss their licence, or if we catch under 50% of numbered or 45% of street-only real cases.",
             "pass" if placebo_report.get("ok") else "fail", gate=True, items=items_pl)

    # --- Group 3: hard limits ------------------------------------------------------
    rpq = report.get("register_parse_quality") or []
    luv = report.get("licence_uprn_validity") or []
    if rpq or luv:
        bad_rpq = [r for r in rpq if not r.get("ok")]
        bad_luv = [r for r in luv if not r.get("ok")]
        measurable_rpq = [r for r in rpq if r.get("measurable", True)]
        unmeasurable_rpq = len(rpq) - len(measurable_rpq)
        min_reach = min((r["reachable"] for r in measurable_rpq if r.get("reachable") is not None), default=None)
        min_dist = min((r["in_own_district"] for r in luv if r.get("n_linked")), default=None)
        meas_note = f" ({unmeasurable_rpq} below 50% EPC coverage)" if unmeasurable_rpq else ""
        card(G3, "register_integrity", "Register address & UPRN quality",
             "Can our copies of council registers actually be matched to streets and districts?",
             "Every indexed council register is checked for how many licences resolve to an EPC street in that district "
             "and how many linked UPRNs stay inside the council's postcode districts.",
             f"{len(measurable_rpq) - len(bad_rpq)}/{len(measurable_rpq)} measurable registers pass street reachability "
             f"(lowest measurable: {_pct(min_reach, 1)}){meas_note}; "
             f"{len(luv) - len(bad_luv)}/{len(luv)} pass district UPRN consistency (lowest: {_pct(min_dist, 1)}).",
             "Publishing stops if measurable street reachability <90% or district UPRN agreement <98%.",
             "pass" if (not bad_rpq and not bad_luv) else "fail", gate=True)

    se = report.get("scheme_expiry") or {}
    if se.get("expired") or se.get("expiring_soon") or se.get("lapsed_verified"):
        se_items = [
            {"label": f"{r['council']} ({r['scheme']}): EXPIRED {r['end']}", "hits": 1, "n": 1, "ok": False, "tested": True, "display_only": True}
            for r in se.get("expired", [])
        ] + [
            {"label": f"{r['council']} ({r['scheme']}): expires {r['end']} ({r['days_remaining']}d remaining)", "hits": 0, "n": 1, "ok": True, "tested": True, "display_only": True}
            for r in se.get("expiring_soon", [])
        ] + [
            {"label": f"{r['council']} ({r['scheme']}): ended {r['end']}, no renewal (checked {r['lapse_verified']})", "hits": 0, "n": 1, "ok": True, "tested": True, "display_only": True}
            for r in se.get("lapsed_verified", [])
        ]
        card(G3, "scheme_expiry", "Council licensing scheme expiry",
             "Are any local Additional or Selective schemes expired or expiring within 14 days?",
             "Local Housing Act 2004 designations expire after at most 5 years unless renewed.",
             f"{len(se.get('expired', []))} expired, {len(se.get('expiring_soon', []))} expiring within 14 days, {len(se.get('lapsed_verified', []))} confirmed ended.",
             "Review schemes.yaml before relying on additional or selective flags after end dates.",
             "fail" if se.get("expired") else "watch", gate=True, items=se_items)

    nc = report.get("negative_controls") or {}
    if nc:
        labels = {
            "mandatory_on_1_2_bed": "A mandatory HMO finding on a 1–2 bedroom let",
            "additional_on_1_bed": "An additional HMO finding on a 1-bedroom let",
            "no_licence_on_licence_matched_home": "\"No licence\" on a home matched to a licence",
            "strong_street_claim_on_unknown_street": "A street-wide claim on a street not in the address data",
            "strong_street_claim_when_pin_disagrees": "A street-wide claim when the map pin is 150 m+ from the street",
            "published_licence_finding_without_own_register": "A published licence alert without that council's own register",
            "published_no_licence_on_street_view_licensed_home": "A published \"no licence\" alert on a house Street View showed is licensed",
        }
        items = [{"label": labels.get(k, k) + ("" if v["n"] else " (not tested: no such adverts this run)"),
                  "hits": v["hits"], "n": v["n"], "ok": v["ok"], "tested": bool(v["n"])} for k, v in nc.items()]
        bad = sum(i["hits"] for i in items)
        untested = sum(1 for i in items if not i["tested"])
        card(G3, "negative_controls", "Impossible findings",
             "Does it ever produce a finding that can't be right?",
             "Some findings are impossible by definition. Every advert is checked for them on every run.",
             f"{bad} impossible findings across {sum(i['n'] for i in items):,} checks."
             + (f" {untested} of the {len(items)} checks had nothing to test this run." if untested else ""),
             "Publishing stops if any appears.", "pass" if not bad else "fail", gate=True, items=items)
    er = report.get("expected_rates") or {}
    if er.get("mandatory_strong"):
        pub = er.get("published") or {}
        strong_rate_same_denom = pub.get("strong_of_need_rate") if pub.get("strong_of_need_rate") is not None else er["mandatory_strong"]["rate"]
        card(G3, "national_rate", "Alert rate against the national gap",
             "Is the share of homes we flag believable?",
             f"About {NATIONAL_UNLICENSED_SHARE:.0%} of licensable HMOs in England are thought to be unlicensed "
             f"(MHCLG local authority housing statistics, {LAHS_YEAR}). We publish only confident findings, so our share must sit well below that. "
             "A council far above it points at a broken register, not a crime wave.",
             f"{_pct(pub.get('rate'))} of the {pub.get('n_needing_licence', 0):,} large lets needing a mandatory licence "
             f"({ _pct(pub.get('rate_of_all_large_lets')) } of all large lets) are published as alerts, compared with "
             f"{_pct(strong_rate_same_denom)} holding a strong internal signal (using the same denominator).",
             f"Publishing stops if the published share passes {NATIONAL_UNLICENSED_SHARE:.0%}, or one council's strong share passes 60%.",
             "pass" if pub.get("ok", True) and all(r.get("ok", True) for r in er.get("by_council", [])) else "fail",
             gate=True, bars=[_bar("Unlicensed (England, estimate)", er["national_unlicensed_share"], "muted", f"≈{NATIONAL_UNLICENSED_SHARE:.0%}"),
                              _bar("Strong internal signal (of needing licence)", strong_rate_same_denom, "priority"),
                              _bar("Published alerts (of needing licence)", pub.get("rate"), "illegal")])
    if pin:
        card(G3, "pin", "Map pins",
             "Can the advert's map pin say which house it is?",
             f"For {pin.get('n_adverts', 0)} adverts whose photos show a readable house number, the pin is "
             "compared with that house.",
             f"The pin is on the right house {_pct(pin.get('true_house_nearest_share') or pin.get('pi'), 0)} of the "
             f"time (median {pin.get('median_dist_m', 0):.0f} m away), so a pin only directs where Street View "
             "looks first; it never decides the house.",
             "A design rule, not a limit.", "pass",
             bars=[_bar("Nearest house is the right one", pin.get("true_house_nearest_share"), "ok"),
                   _bar("By chance", pin.get("chance_nearest_share"), "muted")])

    return {"generated": report.get("generated"), "n_adverts": report.get("n_adverts"),
            "failures": len(report.get("failures") or []), "cards": cards}
