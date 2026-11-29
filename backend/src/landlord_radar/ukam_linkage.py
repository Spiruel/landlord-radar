"""Building-to-building address linkage in DuckDB via ``uk_address_matcher``.

Why this module exists alongside :mod:`landlord_radar.linkage` rather than
replacing it:

* **OpenRent listings have no house number.** ``linkage.py``'s 4-field
  Fellegi-Sunter scorer is calibrated specifically for street-only OpenRent
  adverts (where ``primary_number`` is almost always ``None``) and enforces
  CLAUDE.md Invariants 1, 2, and 5 (conditioned ``u`` probabilities on the
  blocked street population, ``p_identity`` vs ``p_breach`` separation, and
  ``absence_posterior`` snapshot-date gating).
* **Council HMO registers, PRS Exemptions, and EPC certificates are full
  building addresses.** Matching ``licences`` and ``exemptions`` to
  ``epc_records.uprn`` is a classic UK building-to-building problem where
  both sides have house numbers, flat designators, and postcodes, and where
  ``uk_address_matcher``'s three-stage DuckDB pipeline (``ExactMatchStage``,
  ``PeeledAddressStage``, and ``SplinkStage``) resolves UPRNs directly inside
  DuckDB.
"""

from __future__ import annotations

import duckdb
import pandas as pd
import uk_address_matcher as ukam


def link_licences_to_uprn(
    conn: duckdb.DuckDBPyConnection,
    *,
    council: str | None = None,
    min_match_weight: float = 5.0,
    only_missing: bool = False,
) -> pd.DataFrame:
    """Resolve ``licences`` rows to ``epc_records.uprn`` using
    ``uk_address_matcher.AddressMatcher`` and persist ``licences.uprn`` in DuckDB.

    Only canonical EPC rows sharing a ``postcode_outward`` with the target
    licences are fed into ``AddressMatcher`` so we never scan out-of-area
    national EPC rows unnecessarily.

    Returns a DataFrame with columns ``[council, licence_id, uprn,
    match_reason, match_weight, distinguishability]``.
    """
    empty_cols = [
        "council", "licence_id", "uprn", "match_reason",
        "match_weight", "distinguishability",
    ]
    where_clause = "WHERE address_raw IS NOT NULL AND trim(address_raw) != ''"
    if only_missing:
        where_clause += " AND uprn IS NULL"
    params: list[object] = []
    if council is not None:
        where_clause += " AND council = ?"
        params.append(council)

    lic_df = conn.execute(
        f"""
        SELECT council || '||' || licence_id AS unique_id,
               council,
               licence_id,
               address_raw AS address_concat,
               CASE
                   WHEN postcode_outward IS NOT NULL AND postcode_inward IS NOT NULL
                   THEN upper(trim(postcode_outward) || ' ' || trim(postcode_inward))
                   ELSE upper(COALESCE(postcode_outward, ''))
               END AS postcode,
               postcode_outward
        FROM licences
        {where_clause}
        """,
        params,
    ).fetchdf()

    if lic_df.empty:
        return pd.DataFrame(columns=empty_cols)

    outwards = sorted({str(x) for x in lic_df["postcode_outward"].dropna().unique() if str(x)})
    if not outwards:
        return pd.DataFrame(columns=empty_cols)

    placeholders = ", ".join("?" for _ in outwards)
    canon_df = conn.execute(
        f"""
        SELECT uprn AS unique_id,
               address_raw AS address_concat,
               CASE
                   WHEN postcode_outward IS NOT NULL AND postcode_inward IS NOT NULL
                   THEN upper(trim(postcode_outward) || ' ' || trim(postcode_inward))
                   ELSE upper(COALESCE(postcode_outward, ''))
               END AS postcode,
               postcode_outward
        FROM epc_records
        WHERE uprn IS NOT NULL
          AND trim(uprn) != ''
          AND address_raw IS NOT NULL
          AND postcode_outward IN ({placeholders})
        QUALIFY row_number() OVER (
            PARTITION BY uprn ORDER BY lodgement_date DESC NULLS LAST, lmk_key DESC
        ) = 1
        """,
        outwards,
    ).fetchdf()

    if canon_df.empty:
        return pd.DataFrame(columns=empty_cols)

    work_con = duckdb.connect(":memory:")
    try:
        work_con.register("_ukam_canon_df", canon_df)
        work_con.register(
            "_ukam_messy_df",
            lic_df[["unique_id", "address_concat", "postcode"]],
        )
        canon_rel = work_con.sql("SELECT unique_id, address_concat, postcode FROM _ukam_canon_df")
        messy_rel = work_con.sql("SELECT unique_id, address_concat, postcode FROM _ukam_messy_df")

        matcher = ukam.AddressMatcher(
            canonical_addresses=canon_rel,
            addresses_to_match=messy_rel,
            con=work_con,
            stages=[
                ukam.ExactMatchStage(),
                ukam.PeeledAddressStage(),
                ukam.SplinkStage(),
            ],
            show_progress=False,
        )
        result = matcher.match()
        matched_df = result.matches().df()
    finally:
        work_con.close()

    if matched_df.empty:
        return pd.DataFrame(columns=empty_cols)

    matched_df = matched_df[matched_df["resolved_canonical_id"].notna()].copy()
    if matched_df.empty:
        return pd.DataFrame(columns=empty_cols)

    keep_mask = matched_df["match_weight"].isna() | (matched_df["match_weight"] >= min_match_weight)
    matched_df = matched_df[keep_mask].copy()
    if matched_df.empty:
        return pd.DataFrame(columns=empty_cols)

    parts = matched_df["unique_id"].astype(str).str.split(r"\|\|", n=1, expand=True)
    matched_df["council"] = parts[0]
    matched_df["licence_id"] = parts[1]
    matched_df["uprn"] = matched_df["resolved_canonical_id"].astype(str)
    # The matcher sees every district's EPC addresses at once, so a licence without a
    # full postcode can match a same-named building in another city ("Chamberlain
    # House", Camden -> B16). A match only stands inside the licence's own district.
    lic_ow = dict(zip(lic_df["unique_id"].astype(str), lic_df["postcode_outward"]))
    epc_ow = dict(zip(canon_df["unique_id"].astype(str), canon_df["postcode_outward"]))
    same = [
        bool(lic_ow.get(u)) and lic_ow.get(u) == epc_ow.get(c)
        for u, c in zip(matched_df["unique_id"].astype(str), matched_df["uprn"])
    ]
    matched_df = matched_df[same].copy()
    if matched_df.empty:
        return pd.DataFrame(columns=empty_cols)

    out = matched_df[empty_cols].reset_index(drop=True)

    conn.register("_matched_licence_uprns", out[["council", "licence_id", "uprn"]])
    conn.execute(
        """
        UPDATE licences
        SET uprn = m.uprn
        FROM _matched_licence_uprns m
        WHERE licences.council = m.council
          AND licences.licence_id = m.licence_id
        """
    )
    conn.unregister("_matched_licence_uprns")
    return out


def link_exemptions_to_uprn(
    conn: duckdb.DuckDBPyConnection,
    *,
    min_match_weight: float = 5.0,
) -> pd.DataFrame:
    """Resolve ``exemptions`` rows to ``epc_records.uprn`` via
    ``uk_address_matcher.AddressMatcher``.

    Returns a DataFrame with columns ``[exemption_id, uprn, match_reason,
    match_weight, distinguishability]``.
    """
    empty_cols = [
        "exemption_id", "uprn", "match_reason",
        "match_weight", "distinguishability",
    ]
    ex_df = conn.execute(
        """
        SELECT exemption_id AS unique_id,
               address_raw AS address_concat,
               CASE
                   WHEN postcode_outward IS NOT NULL AND postcode_inward IS NOT NULL
                   THEN upper(trim(postcode_outward) || ' ' || trim(postcode_inward))
                   ELSE upper(COALESCE(postcode_outward, ''))
               END AS postcode,
               postcode_outward
        FROM exemptions
        WHERE address_raw IS NOT NULL AND trim(address_raw) != ''
        """
    ).fetchdf()

    if ex_df.empty:
        return pd.DataFrame(columns=empty_cols)

    outwards = sorted({str(x) for x in ex_df["postcode_outward"].dropna().unique() if str(x)})
    if not outwards:
        return pd.DataFrame(columns=empty_cols)

    placeholders = ", ".join("?" for _ in outwards)
    canon_df = conn.execute(
        f"""
        SELECT uprn AS unique_id,
               address_raw AS address_concat,
               CASE
                   WHEN postcode_outward IS NOT NULL AND postcode_inward IS NOT NULL
                   THEN upper(trim(postcode_outward) || ' ' || trim(postcode_inward))
                   ELSE upper(COALESCE(postcode_outward, ''))
               END AS postcode
        FROM epc_records
        WHERE uprn IS NOT NULL
          AND trim(uprn) != ''
          AND address_raw IS NOT NULL
          AND postcode_outward IN ({placeholders})
        QUALIFY row_number() OVER (
            PARTITION BY uprn ORDER BY lodgement_date DESC NULLS LAST, lmk_key DESC
        ) = 1
        """,
        outwards,
    ).fetchdf()

    if canon_df.empty:
        return pd.DataFrame(columns=empty_cols)

    work_con = duckdb.connect(":memory:")
    try:
        work_con.register("_ukam_canon_df", canon_df)
        work_con.register(
            "_ukam_messy_df",
            ex_df[["unique_id", "address_concat", "postcode"]],
        )
        canon_rel = work_con.sql("SELECT unique_id, address_concat, postcode FROM _ukam_canon_df")
        messy_rel = work_con.sql("SELECT unique_id, address_concat, postcode FROM _ukam_messy_df")

        matcher = ukam.AddressMatcher(
            canonical_addresses=canon_rel,
            addresses_to_match=messy_rel,
            con=work_con,
            stages=[
                ukam.ExactMatchStage(),
                ukam.PeeledAddressStage(),
                ukam.SplinkStage(),
            ],
            show_progress=False,
        )
        result = matcher.match()
        matched_df = result.matches().df()
    finally:
        work_con.close()

    if matched_df.empty:
        return pd.DataFrame(columns=empty_cols)

    matched_df = matched_df[matched_df["resolved_canonical_id"].notna()].copy()
    keep_mask = matched_df["match_weight"].isna() | (matched_df["match_weight"] >= min_match_weight)
    matched_df = matched_df[keep_mask].copy()
    if matched_df.empty:
        return pd.DataFrame(columns=empty_cols)

    matched_df["exemption_id"] = matched_df["unique_id"].astype(str)
    matched_df["uprn"] = matched_df["resolved_canonical_id"].astype(str)
    return matched_df[empty_cols].reset_index(drop=True)


def clear_cross_district_uprns(conn: duckdb.DuckDBPyConnection) -> int:
    """Clear licence UPRNs that provably belong to another postcode district.

    A UPRN whose EPC certificates all sit outside the licence's own district is not
    this licence's building: some registers export a property reference in their UPRN
    column (every Camden, Cheltenham and Bath & NE Somerset "UPRN" lands in another
    city), and an address match can stray. Left in place, the licence (and its size)
    would be lent to a stranger's house wherever licences are looked up by UPRN.
    UPRNs with no EPC at all can't be checked this way and are kept.
    """
    n = conn.execute(
        """
        WITH e AS (SELECT uprn, list(DISTINCT postcode_outward) AS ows FROM epc_records
                   WHERE uprn IS NOT NULL GROUP BY 1)
        SELECT count(*) FROM licences l JOIN e ON e.uprn = l.uprn
        WHERE l.postcode_outward IS NOT NULL AND NOT list_contains(e.ows, l.postcode_outward)
        """
    ).fetchone()[0]
    if n:
        conn.execute(
            """
            UPDATE licences SET uprn = NULL
            WHERE uprn IN (
                SELECT l.uprn FROM licences l
                JOIN (SELECT uprn, list(DISTINCT postcode_outward) AS ows FROM epc_records
                      WHERE uprn IS NOT NULL GROUP BY 1) e ON e.uprn = l.uprn
                WHERE l.postcode_outward IS NOT NULL AND NOT list_contains(e.ows, l.postcode_outward)
            )
            AND NOT EXISTS (
                SELECT 1 FROM epc_records x WHERE x.uprn = licences.uprn AND x.postcode_outward = licences.postcode_outward
            )
            """
        )
    return int(n)
