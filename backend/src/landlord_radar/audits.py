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
  the national estimate of unlicensed licensable HMOs (MHCLG LAHS 2023-24: ~29%).
  The published share must sit below it (we publish only the confident ones); a
  council far above it points at a register problem, not a crime wave.
* Confounders. Flag rates by street size, house-number knowledge, bedrooms, register
  age and landlord portfolio size, with Wilson intervals.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

NATIONAL_UNLICENSED_SHARE = 0.29  # LAHS 2023-24: licensable HMOs without a licence (283 councils)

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
    "discriminatory_terms",
)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def latest_run_id(conn) -> str | None:
    """The latest pipeline run's base id. Its street-count, room-count and cheap-room
    passes are stored under "<id>-<pass>" and are read with it; the "-secondpass" flags
    (which assume a stale register is still right) are left out."""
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
            FROM flags WHERE (run_id = ? OR run_id IN (? || '-streetcount', ? || '-roomcount', ? || '-cheaproom'))
            GROUP BY listing_id
        ),
        street AS (
            SELECT street_key, postcode_outward, count(DISTINCT coalesce(uprn, address_raw)) AS street_dwellings
            FROM epc_records GROUP BY 1, 2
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
               coalesce(f.matched_licence, false) AS matched_licence,
               coalesce(f.licence_strong_text, false) AS licence_strong_text,
               coalesce(s.street_dwellings, 0) AS street_dwellings,
               coalesce(c.street_licences, 0) AS street_licences
        FROM l
        LEFT JOIN f USING (listing_id)
        LEFT JOIN street s ON s.street_key = l.street_key AND s.postcode_outward = l.postcode_outward
        LEFT JOIN lic c ON c.street_key = l.street_key AND c.postcode_outward = l.postcode_outward
        """,
        [run_id] * 4,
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
    by_ow = {o: c for o, c, share in ow if share >= 0.97}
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

def _permute_within(strata: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A permutation of row indices that only swaps rows within the same stratum.

    Rows sorted by stratum, and rows sorted by stratum then a random key, list the same
    blocks in the same order; pairing them up shuffles each block in one vectorised step.
    """
    base = np.argsort(strata, kind="stable")
    shuffled = np.lexsort((rng.random(len(strata)), strata))
    out = np.empty(len(strata), dtype=np.int64)
    out[base] = shuffled
    return out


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
    for _ in range(n_perm):
        perm = _permute_within(strata, rng)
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

    lic = conn.execute("SELECT licence_id, street_key, postcode_outward, postcode_inward FROM licences").fetchdf()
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
        QUALIFY row_number() OVER (PARTITION BY l.council, l.licence_id ORDER BY e.lodgement_date DESC) = 1
        """
    ).fetchdf()
    known = {(sk, ow) for sk, ow in conn.execute(
        "SELECT DISTINCT street_key, postcode_outward FROM epc_records WHERE street_key IS NOT NULL").fetchall()}
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {"by_council": []}
    tot = {"n": 0, "miss": 0, "agree": 0, "lookup_miss": 0}
    for council, g in pairs.groupby("council"):
        g = g.iloc[rng.permutation(len(g))[:per_council]]
        n = miss = agree = lookup_miss = 0
        miss_ex, disagree_ex = [], []
        for r in g.itertuples():
            ow = r.postcode_outward
            full = normalise_address(f"{r.address_raw}, {ow} {r.postcode_inward or ''}".strip())
            if not full.street_key:
                continue
            seg_text = None
            for seg in str(r.address_raw).split(","):
                seg = _re.sub(r"^\s*(flat|apartment|room)\s+\S+\s*", "", seg.strip(), flags=_re.I)
                seg = _re.sub(r"^[0-9]+[a-z]?(-[0-9]+[a-z]?)?\s+", "", seg, flags=_re.I).strip()
                if seg and normalise_address(f"{seg}, {ow}").street_key == full.street_key:
                    seg_text = seg
                    break
            if seg_text is None:
                continue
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
        out["by_council"].append({"council": council, "n": n, "false_strong": miss, "lookup_miss": lookup_miss,
                                  "rate": round(miss / n, 4) if n else None,
                                  "street_key_agreement": round(agree / n, 4) if n else None,
                                  "false_strong_examples": miss_ex, "disagreement_examples": disagree_ex})
    n = tot["n"]
    out.update({"n": n, "false_strong_rate": round(tot["miss"] / n, 4) if n else None,
                "lookup_miss_rate": round(tot["lookup_miss"] / n, 4) if n else None,
                "street_key_agreement": round(tot["agree"] / n, 4) if n else None,
                "ok": (tot["miss"] / n) <= LIMITS["licensed_placebo_false_strong_max"] if n else True,
                "note": "Covers registers whose licences link to an EPC UPRN in the same district."})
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
    return [round(c - h, 4), round(c + h, 4)]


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
        ids = set(big["listing_id"])
        k = int(published["listing_id"].isin(ids).sum())
        out["published"] = {"hits": k, "rate": round(k / len(big), 4), "ci95": wilson(k, len(big)),
                            "ok": k / len(big) <= LIMITS["published_rate_max"]}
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
    lic = conn.execute("SELECT licence_id, street_key, postcode_outward, postcode_inward FROM licences").fetchdf()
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
    for name, f in variants.items():
        v = [_verdict(f(r), idx, known, pcs) for r in sample.itertuples()]
        n = len(v)
        k = sum(x == "strong" for x in v)
        ex = [f(r) for r, x in zip(sample.itertuples(), v) if x == "strong"][:3]
        out["variants"][name] = {
            "false_strong": k, "rate": round(k / n, 4) if n else None,
            "abstain_rate": round(sum(x == "abstain" for x in v) / n, 4) if n else None, "examples": ex,
            "ok": (k / n <= LIMITS["address_variant_false_strong_max"]) if (n and name in harmless) else True}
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
    for col in ("flagged", "licence_strong", "mandatory_any"):
        g = groups.groupby("prop_key")[col]
        mixed = int((g.nunique() > 1).sum())
        any_pos = int(g.max().sum())
        # Chance: the same number of adverts per home, drawn at random within council x size.
        strata = d[["council", "bed_band"]].astype(str).agg("|".join, axis=1).to_numpy()
        y = d[col].astype(int).to_numpy()
        codes = pd.factorize(d["prop_key"])[0]
        in_multi = d["prop_key"].isin(groups["prop_key"]).to_numpy()
        null_mixed = []
        for _ in range(n_perm):
            yp = y[_permute_within(strata, rng)]
            s = np.bincount(codes[in_multi], weights=yp[in_multi])
            c = np.bincount(codes[in_multi])
            sel = c > 0
            null_mixed.append(int(((s[sel] > 0) & (s[sel] < c[sel])).sum()))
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
    q = d["rent_q"].to_numpy().astype(float)
    for col in ("flagged", "licence_strong", "street_in_epc"):
        y = d[col].astype(float).to_numpy()
        obs = float(np.corrcoef(q, y)[0, 1]) if y.std() > 0 else 0.0
        null = []
        for _ in range(n_perm):
            yp = y[_permute_within(strata, rng)]
            null.append(float(np.corrcoef(q, yp)[0, 1]) if yp.std() > 0 else 0.0)
        null = np.asarray(null)
        out[f"trend_{col}"] = {"corr_with_rent_quintile": round(obs, 4),
                               "p_two_sided": round((1 + int((np.abs(null) >= abs(obs)).sum())) / (1 + n_perm), 4)}
    return out
