"""Landlord-level probabilistic entity resolution in DuckDB via ``splink``.

Implements CLAUDE.md Backlog #1 ("Landlord-level entity resolution"):

1. :func:`cluster_licence_holders` resolves orthographic, punctuation, honorific,
   and corporate-suffix variants across council HMO register ``licence_holder``
   entries (e.g. ``"Katch Homes Ltd"`` vs ``"KATCH HOMES LIMITED"``, or
   ``"Mr J. Smith"`` vs ``"J Smith"`` in the same postcode area).
2. :func:`cluster_landlord_entities` links OpenRent advertiser profiles
   (``agent``, ``agent_phone``, ``postcode_outward``) and council register
   ``licence_holder`` records into unified landlord clusters using Splink 4's
   ``DuckDBAPI`` backend, and persists the result in ``store.landlord_clusters``.
"""

from __future__ import annotations

import re

import duckdb
import pandas as pd
import splink.comparison_library as cl
from splink import DuckDBAPI, Linker, SettingsCreator, block_on

_HONORIFICS_RE = re.compile(
    r"^\b(?:mr|mrs|ms|miss|mx|dr|prof|professor|sir|dame|lord|lady|rev)\b\.?\s+",
    re.IGNORECASE,
)
_CORP_SUFFIX_RE = re.compile(
    r"\b(?:limited|ltd|llp|plc|inc|incorporated|corp|corporation)\b\.?",
    re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_MULTISPACE_RE = re.compile(r"\s+")
# OpenRent anonymises personal landlords as "FirstName L." (e.g. "John S.").
# Two "John S." adverts in different cities with no phone number are almost
# certainly different people, whereas "John S." within the same postcode
# outward area (or sharing a phone number) is a genuine portfolio candidate.
_FIRSTNAME_INITIAL_RE = re.compile(r"^[a-z]{2,15}\s+[a-z]$")


def clean_landlord_name(
    raw_name: str | None,
    *,
    postcode_outward: str | None = None,
    has_phone: bool = False,
) -> str | None:
    """Normalise a licence holder or OpenRent agent display name for Splink.

    Strips honorifics (``Mr``, ``Mrs``, ``Dr``), removes corporate suffixes
    (``Ltd``, ``Limited``, ``LLP``, ``PLC``), normalises whitespace and
    punctuation, and scopes ambiguous OpenRent ``"FirstName X."`` strings by
    ``postcode_outward`` when no phone number is present so common given names
    do not falsely merge across unrelated cities.
    """
    if not raw_name or pd.isna(raw_name):
        return None
    s = str(raw_name).strip()
    if not s or s.lower() in {"nan", "none", "redacted", "withheld", "n/a", "unknown"}:
        return None
    # Strip repeated leading honorifics ("Mr & Mrs" -> "&").
    while True:
        nxt = _HONORIFICS_RE.sub("", s).strip()
        if nxt == s:
            break
        s = nxt
    s = s.replace("&", " and ")
    s = _CORP_SUFFIX_RE.sub(" ", s)
    s = _NON_ALNUM_RE.sub(" ", s.lower())
    s = _MULTISPACE_RE.sub(" ", s).strip()
    if not s:
        return None
    if _FIRSTNAME_INITIAL_RE.match(s) and not has_phone and postcode_outward:
        s = f"{s} {postcode_outward.lower().strip()}"
    return s


def _normalise_phone(phone: str | None) -> str | None:
    if not phone or pd.isna(phone):
        return None
    digits = re.sub(r"\D+", "", str(phone))
    if digits.startswith("44") and len(digits) >= 11:
        digits = "0" + digits[2:]
    return digits if len(digits) >= 7 else None


def _run_splink_clustering(
    records_df: pd.DataFrame,
    *,
    threshold_match_probability: float = 0.80,
) -> pd.DataFrame:
    """Run Splink 4 deduplication and graph clustering in an isolated in-memory
    DuckDB workspace over ``records_df``.
    """
    if len(records_df) <= 1:
        out = records_df.copy()
        out["cluster_id"] = out["unique_id"].astype(str)
        return out

    settings = SettingsCreator(
        link_type="dedupe_only",
        probability_two_random_records_match=0.005,
        blocking_rules_to_generate_predictions=[
            block_on("clean_name"),
            block_on("phone_digits"),
            block_on("first_token", "postcode_outward"),
            block_on("last_token", "postcode_outward"),
        ],
        comparisons=[
            cl.JaroWinklerAtThresholds("clean_name", [0.95, 0.88]).configure(
                m_probabilities=[0.60, 0.25, 0.10, 0.05],
                u_probabilities=[0.0001, 0.0015, 0.0084, 0.99],
            ),
            cl.ExactMatch("phone_digits").configure(
                m_probabilities=[0.90, 0.10],
                u_probabilities=[0.0001, 0.9999],
            ),
            cl.ExactMatch("postcode_outward").configure(
                m_probabilities=[0.55, 0.45],
                u_probabilities=[0.015, 0.985],
            ),
        ],
    )
    splink_con = duckdb.connect(":memory:")
    try:
        linker = Linker(records_df, settings, db_api=DuckDBAPI(connection=splink_con))
        preds = linker.inference.predict(
            threshold_match_probability=threshold_match_probability
        )
        clusters = linker.clustering.cluster_pairwise_predictions_at_threshold(
            preds, threshold_match_probability=threshold_match_probability
        )
        clustered_df = clusters.as_pandas_dataframe()
    finally:
        splink_con.close()

    clustered_df["cluster_id"] = clustered_df["cluster_id"].astype(str)
    clustered_df["unique_id"] = clustered_df["unique_id"].astype(str)
    return clustered_df


def cluster_licence_holders(
    conn: duckdb.DuckDBPyConnection,
    *,
    threshold_match_probability: float = 0.80,
    top_n: int = 50,
) -> pd.DataFrame:
    """Cluster ``licences.licence_holder`` entries across councils using Splink.

    Groups orthographic and corporate-suffix variants (e.g. ``"Katch Homes"``
    and ``"Katch Homes Ltd"``) so portfolio concentration reflects real
    operating entities rather than exact string equality.

    Returns a DataFrame with columns ``[cluster_id, canonical_holder,
    member_names, n_licences, n_councils, councils, postcode_outwards]``.
    """
    empty_cols = [
        "cluster_id", "canonical_holder", "member_names",
        "n_licences", "n_councils", "councils", "postcode_outwards",
    ]
    raw_df = conn.execute(
        """
        SELECT council,
               licence_holder AS raw_name,
               postcode_outward,
               count(*) AS n_licences
        FROM licences
        WHERE licence_holder IS NOT NULL
          AND trim(licence_holder) != ''
        GROUP BY council, licence_holder, postcode_outward
        """
    ).fetchdf()

    if raw_df.empty:
        return pd.DataFrame(columns=empty_cols)

    records: list[dict] = []
    for idx, row in enumerate(raw_df.to_dict("records")):
        cname = clean_landlord_name(
            row["raw_name"],
            postcode_outward=row["postcode_outward"],
            has_phone=False,
        )
        if not cname:
            continue
        tokens = cname.split()
        records.append({
            "unique_id": f"lic_{idx}",
            "council": str(row["council"]),
            "raw_name": str(row["raw_name"]),
            "clean_name": cname,
            "first_token": tokens[0] if tokens else None,
            "last_token": tokens[-1] if tokens else None,
            "phone_digits": None,
            "postcode_outward": (
                str(row["postcode_outward"]) if pd.notna(row["postcode_outward"]) else None
            ),
            "n_licences": int(row["n_licences"]),
        })

    if not records:
        return pd.DataFrame(columns=empty_cols)

    rec_df = pd.DataFrame(records)
    clustered = _run_splink_clustering(
        rec_df, threshold_match_probability=threshold_match_probability
    )

    rows: list[dict] = []
    for cid, grp in clustered.groupby("cluster_id"):
        grp_sorted = grp.sort_values("n_licences", ascending=False)
        canonical = str(grp_sorted.iloc[0]["raw_name"])
        members = sorted({str(x) for x in grp["raw_name"].dropna().unique()})
        councils = sorted({str(x) for x in grp["council"].dropna().unique()})
        outwards = sorted({str(x) for x in grp["postcode_outward"].dropna().unique() if str(x)})
        rows.append({
            "cluster_id": str(cid),
            "canonical_holder": canonical,
            "member_names": "; ".join(members),
            "n_licences": int(grp["n_licences"].sum()),
            "n_councils": len(councils),
            "councils": ", ".join(councils),
            "postcode_outwards": ", ".join(outwards),
        })

    out = pd.DataFrame(rows).sort_values(
        ["n_licences", "n_councils", "canonical_holder"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    return out.head(top_n)


def cluster_landlord_entities(
    conn: duckdb.DuckDBPyConnection,
    *,
    threshold_match_probability: float = 0.80,
    persist: bool = True,
) -> pd.DataFrame:
    """Resolve landlord/agent identities across both ``licences`` and
    ``listings`` (with flag counts from the latest triage run per listing)
    using Splink 4, and optionally persist the entity mapping into
    ``store.landlord_clusters``.

    Returns one row per resolved landlord cluster ordered by
    ``n_flagged_listings DESC, n_strong_flags DESC, n_listings DESC``.
    """
    empty_cols = [
        "cluster_id", "canonical_name", "member_names", "phones",
        "councils", "postcode_outwards", "n_licences", "n_listings",
        "n_flagged_listings", "n_strong_flags", "max_p_joint",
    ]
    lic_df = conn.execute(
        """
        SELECT council,
               licence_holder AS raw_name,
               postcode_outward,
               count(*) AS n_properties
        FROM licences
        WHERE licence_holder IS NOT NULL AND trim(licence_holder) != ''
        GROUP BY council, licence_holder, postcode_outward
        """
    ).fetchdf()

    list_df = conn.execute(
        """
        WITH latest_listing AS (
            SELECT * FROM listings
            QUALIFY row_number() OVER (PARTITION BY listing_id ORDER BY seen DESC) = 1
        ),
        latest_flags AS (
            SELECT listing_id,
                   max(p_joint) AS max_p_joint,
                   max(CASE WHEN severity = 'strong' THEN 1 ELSE 0 END) AS has_strong
            FROM flags
            GROUP BY listing_id
        ),
        resolved_council AS (
            SELECT l.listing_id,
                   l.agent,
                   l.agent_phone,
                   l.postcode_outward,
                   COALESCE(pa.council, pa_ow.council) AS council,
                   CASE WHEN lf.listing_id IS NOT NULL THEN 1 ELSE 0 END AS is_flagged,
                   COALESCE(lf.has_strong, 0) AS is_strong,
                   COALESCE(lf.max_p_joint, 0.0) AS max_p_joint
            FROM latest_listing l
            LEFT JOIN postcode_areas pa
                ON pa.postcode = upper(COALESCE(l.postcode_outward, '') || COALESCE(l.postcode_inward, ''))
            LEFT JOIN postcode_areas pa_ow
                ON pa_ow.postcode = upper(COALESCE(l.postcode_outward, ''))
            LEFT JOIN latest_flags lf
                ON lf.listing_id = l.listing_id
            WHERE (l.agent IS NOT NULL AND trim(l.agent) != '')
               OR (l.agent_phone IS NOT NULL AND trim(l.agent_phone) != '')
        )
        SELECT council,
               agent AS raw_name,
               agent_phone,
               postcode_outward,
               count(DISTINCT listing_id) AS n_listings,
               sum(is_flagged) AS n_flagged_listings,
               sum(is_strong) AS n_strong_flags,
               max(max_p_joint) AS max_p_joint
        FROM resolved_council
        GROUP BY council, agent, agent_phone, postcode_outward
        """
    ).fetchdf()

    records: list[dict] = []
    for idx, row in enumerate(lic_df.to_dict("records")):
        outward = str(row["postcode_outward"]) if pd.notna(row["postcode_outward"]) else None
        cname = clean_landlord_name(row["raw_name"], postcode_outward=outward, has_phone=False)
        if not cname:
            continue
        tokens = cname.split()
        records.append({
            "unique_id": f"licence:{idx}",
            "source_table": "licences",
            "council": str(row["council"]) if pd.notna(row["council"]) else None,
            "raw_name": str(row["raw_name"]),
            "clean_name": cname,
            "first_token": tokens[0] if tokens else None,
            "last_token": tokens[-1] if tokens else None,
            "phone_digits": None,
            "postcode_outward": outward,
            "n_licences": int(row["n_properties"]),
            "n_listings": 0,
            "n_flagged_listings": 0,
            "n_strong_flags": 0,
            "max_p_joint": 0.0,
        })

    for idx, row in enumerate(list_df.to_dict("records")):
        outward = str(row["postcode_outward"]) if pd.notna(row["postcode_outward"]) else None
        phone = _normalise_phone(row["agent_phone"])
        raw_name = str(row["raw_name"]) if pd.notna(row["raw_name"]) and str(row["raw_name"]).strip() else None
        cname = clean_landlord_name(
            raw_name,
            postcode_outward=outward,
            has_phone=bool(phone),
        )
        if not cname and not phone:
            continue
        tokens = cname.split() if cname else []
        records.append({
            "unique_id": f"listing:{idx}",
            "source_table": "listings",
            "council": str(row["council"]) if pd.notna(row["council"]) else None,
            "raw_name": raw_name or f"Phone {phone}",
            "clean_name": cname,
            "first_token": tokens[0] if tokens else None,
            "last_token": tokens[-1] if tokens else None,
            "phone_digits": phone,
            "postcode_outward": outward,
            "n_licences": 0,
            "n_listings": int(row["n_listings"]),
            "n_flagged_listings": int(row["n_flagged_listings"] or 0),
            "n_strong_flags": int(row["n_strong_flags"] or 0),
            "max_p_joint": float(row["max_p_joint"] or 0.0),
        })

    if not records:
        return pd.DataFrame(columns=empty_cols)

    rec_df = pd.DataFrame(records)
    clustered = _run_splink_clustering(
        rec_df, threshold_match_probability=threshold_match_probability
    )

    if persist:
        store_df = clustered[[
            "unique_id", "cluster_id", "source_table", "council",
            "raw_name", "clean_name", "phone_digits", "postcode_outward",
        ]].copy()
        store_df["n_properties"] = (
            clustered["n_licences"].fillna(0).astype(int)
            + clustered["n_listings"].fillna(0).astype(int)
        )
        conn.execute("DELETE FROM landlord_clusters")
        conn.register("_landlord_cluster_rows", store_df)
        conn.execute(
            """
            INSERT INTO landlord_clusters (
                unique_id, cluster_id, source_table, council,
                raw_name, clean_name, phone_digits, postcode_outward, n_properties
            )
            SELECT unique_id, cluster_id, source_table, council,
                   raw_name, clean_name, phone_digits, postcode_outward, n_properties
            FROM _landlord_cluster_rows
            """
        )
        conn.unregister("_landlord_cluster_rows")

    summary_rows: list[dict] = []
    for cid, grp in clustered.groupby("cluster_id"):
        grp_sorted = grp.sort_values(
            ["n_flagged_listings", "n_listings", "n_licences"],
            ascending=[False, False, False],
        )
        canonical = str(grp_sorted.iloc[0]["raw_name"])
        members = sorted({str(x) for x in grp["raw_name"].dropna().unique() if str(x)})
        phones = sorted({str(x) for x in grp["phone_digits"].dropna().unique() if str(x)})
        councils = sorted({str(x) for x in grp["council"].dropna().unique() if str(x) and str(x) != "None"})
        outwards = sorted({str(x) for x in grp["postcode_outward"].dropna().unique() if str(x) and str(x) != "None"})
        summary_rows.append({
            "cluster_id": str(cid),
            "canonical_name": canonical,
            "member_names": "; ".join(members),
            "phones": ", ".join(phones),
            "councils": ", ".join(councils),
            "postcode_outwards": ", ".join(outwards),
            "n_licences": int(grp["n_licences"].sum()),
            "n_listings": int(grp["n_listings"].sum()),
            "n_flagged_listings": int(grp["n_flagged_listings"].sum()),
            "n_strong_flags": int(grp["n_strong_flags"].sum()),
            "max_p_joint": round(float(grp["max_p_joint"].max()), 4),
        })

    return pd.DataFrame(summary_rows).sort_values(
        ["n_flagged_listings", "n_strong_flags", "n_listings", "n_licences"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
