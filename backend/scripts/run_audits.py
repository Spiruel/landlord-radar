#!/usr/bin/env python3
"""Statistical audit of the current database (landlord_radar.audits).

    uv run python scripts/run_audits.py [--store data/landlord_radar.duckdb] [--perms 1000] [--strict]

Writes data/audits/audit-<date>.json and prints a summary. With --strict, exits 1 when
any check with a limit fails (negative controls, register parsing, the licensed-address
placebo, council and published rates), so it can gate a release.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import duckdb
import pandas as pd

from landlord_radar import audits as A

ROOT = Path(__file__).resolve().parent.parent

STRATA = {
    "none": [],
    "council": ["council"],
    "district_x_size": ["postcode_outward", "bed_band"],
    "street_x_size": ["postcode_outward", "street_key", "bed_band"],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=str(ROOT / "data" / "landlord_radar.duckdb"))
    ap.add_argument("--published", default=str(ROOT / "docs" / "public.json"))
    ap.add_argument("--data", default=str(ROOT / "docs" / "data.json"))
    ap.add_argument("--perms", type=int, default=1000)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--skip-placebo-merge", action="store_true",
                    help="Compute audit-<date>.json and exit without reading placebo-<date>.json or writing frontend/audits.json.")
    ap.add_argument("--merge-placebo-only", action="store_true",
                    help="Merge existing audit-<date>.json + placebo-<date>.json into frontend/audits.json and enforce gates.")
    args = ap.parse_args()

    out = ROOT / "data" / "audits" / f"audit-{dt.date.today().isoformat()}.json"
    pin_path = ROOT / "data" / "audits" / "pin_precision.json"
    placebo_path = ROOT / "data" / "audits" / f"placebo-{dt.date.today().isoformat()}.json"
    public_out = ROOT.parent / "frontend" / "audits.json"

    if args.merge_placebo_only:
        report = json.loads(out.read_text())
        pin = json.loads(pin_path.read_text()) if pin_path.exists() else None
        placebo_report = json.loads(placebo_path.read_text()) if placebo_path.exists() else None
        fails = [f for f in (report.get("failures") or []) if f != "end-to-end placebos failed"]
        if placebo_report is not None and not placebo_report.get("ok", True):
            fails.append("end-to-end placebos failed")
        report["failures"] = fails
        out.write_text(json.dumps(report, indent=1, default=str))
        public_out.write_text(
            json.dumps(A.public_summary(report, pin, placebo_report=placebo_report), separators=(",", ":"), default=str)
        )
        print("merged failures:", fails or "none")
        return 1 if (args.strict and fails) else 0

    conn = duckdb.connect(args.store, read_only=True)
    df = A.attach_council(conn, A.load_listing_frame(conn))
    report: dict = {"generated": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                    "run_id": df.attrs.get("run_id"), "n_adverts": int(len(df))}

    published = None
    if Path(args.published).exists():
        published = pd.DataFrame(json.loads(Path(args.published).read_text()).get("properties") or [])

    # Landlord placebo, for three ways of telling advertisers apart.
    report["landlord_placebo"] = {}
    for how in ("name_council", "name_district", "name"):
        props = A.dedupe_properties(df, A.landlord_key(df, how))
        res = {}
        for sname, cols in STRATA.items():
            for outcome in ("flagged", "licence_strong"):
                res[f"{outcome}|{sname}"] = A.landlord_placebo(props, cols, outcome=outcome, n_perm=args.perms)
        report["landlord_placebo"][how] = res
    props = A.dedupe_properties(df, A.landlord_key(df))

    report["negative_controls"] = A.negative_controls(df)
    # A published licence finding needs its own council's register: triage can't tell councils
    # apart (South Gloucestershire homes in BS16 meet Bristol's register there), so the
    # publication gate must catch every one.
    own = {c for (c,) in conn.execute("SELECT DISTINCT council FROM licences").fetchall()}
    # Before publication: strong licence findings triage made in councils whose own register
    # we don't hold (they rest on a neighbour's register). Expected inside the pipeline,
    # reported so a rise is visible; calibration must pause every one (gated above/below).
    outside = df[~df["council"].isin(own)]
    report["strong_without_own_register"] = {
        "n": int(len(outside)), "hits": int(outside["licence_strong"].sum()),
        "rate": round(float(outside["licence_strong"].mean()), 4) if len(outside) else None}
    if published is not None and len(published):
        lic = published["calibrated_flags"].apply(
            lambda fs: any(f.get("scope") == "licence" and f.get("status") == "active" for f in (fs or [])))
        bad = published[lic & ~published["council"].isin(own)]["listing_id"].tolist()
        report["negative_controls"]["published_licence_finding_without_own_register"] = {
            "n": int(len(published)), "hits": len(bad), "rate": round(len(bad) / len(published), 4),
            "examples": bad[:5], "ok": not bad}
        # Adverts carry no house numbers, so the homes known to hold a licence are the ones
        # Street View confirmed (photo or door number). Triage never sees Street View, so
        # the check is on what is published, after calibration.
        known = set(df.loc[df["sv_licensed"], "listing_id"])
        pop = published["listing_id"].isin(known)
        hit = published[pop & lic]["listing_id"].tolist()
        report["negative_controls"]["published_no_licence_on_street_view_licensed_home"] = {
            "n": len(known), "hits": len(hit), "rate": round(len(hit) / len(known), 4) if known else None,
            "examples": hit[:5], "ok": not hit}
    report["register_parse_quality"] = A.register_parse_quality(conn)
    report["licence_uprn_validity"] = A.licence_uprn_validity(conn)
    report["licensed_address_placebo"] = A.licensed_address_placebo(conn)
    report["expected_rates"] = A.expected_rates(df, published)
    report["confounders"] = A.confounders(df, props)
    report["register_loss_stress"] = A.register_loss_stress(conn)
    report["address_variant_robustness"] = A.address_variant_robustness(conn)
    report["wording_robustness"] = A.wording_robustness(conn)
    report["same_home_consistency"] = A.same_home_consistency(df, n_perm=args.perms)
    report["fairness_by_rent"] = A.fairness_by_rent(df, n_perm=args.perms)
    # Confounder placebos: is a flag about the home, or about the data behind it?
    report["landlord_test_calibration"] = {
        name: A.landlord_test_calibration(props, STRATA[name]) for name in ("council", "street_x_size")}
    report["register_signal_placebo"] = A.register_signal_placebo(conn, df)
    report["register_lag_confounder"] = A.register_lag_confounder(conn, df, n_perm=args.perms)
    report["register_staleness_backtest"] = A.register_staleness_backtest(conn)
    regs = []
    if Path(args.published).exists():
        regs = json.loads(Path(args.published).read_text()).get("registers") or []
    pub_ids = set(published["listing_id"]) if published is not None and len(published) else set()
    report["completeness_confounder"] = A.completeness_confounder(df, regs, pub_ids)
    # Predicted against observed, for p_identity and p_breach separately. Reviewer and
    # council outcomes go in data/review_outcomes.csv (listing_id, outcome) as they arrive.
    outcomes_csv = ROOT / "data" / "review_outcomes.csv"
    outcomes = pd.read_csv(outcomes_csv, dtype=str).to_dict("records") if outcomes_csv.exists() else []
    rel_path = Path(args.data) if Path(args.data).exists() else Path(args.published)
    if rel_path.exists():
        report["reliability"] = A.reliability(json.loads(rel_path.read_text()), outcomes)
    schemes_path = ROOT / "data" / "schemes.yaml"
    if schemes_path.exists():
        report["scheme_expiry"] = A.scheme_expiry_check(schemes_path)
    ftt_parquet = ROOT / "data" / "parquet" / "ftt_rro_decisions.parquet"
    if ftt_parquet.exists() and len(df):
        try:
            from landlord_radar.ftt_validation import evaluate_openrent_against_ftt

            ftt_df = conn.execute("SELECT * FROM read_parquet(?)", [str(ftt_parquet)]).fetchdf()
            report["ftt_validation"] = evaluate_openrent_against_ftt(
                df, pd.to_numeric(df["max_p"], errors="coerce").fillna(0.0).tolist(), ftt_df,
            )
        except Exception as exc:
            report["ftt_validation"] = {"error": str(exc)}
    conn.close()

    fails = []
    for k, v in report["negative_controls"].items():
        if not v["ok"]:
            fails.append(f"negative control {k}: {v['hits']}/{v['n']}")
    fails += [f"register {r['council']}: only {r['reachable']:.0%} of licences reachable from an advert's street"
              for r in report["register_parse_quality"] if not r["ok"]]
    fails += [f"register {r['council']}: {1 - r['in_own_district']:.0%} of UPRN links point outside its district"
              for r in report["licence_uprn_validity"] if not r["ok"]]
    if not report["licensed_address_placebo"]["ok"]:
        fails.append(f"licensed-address placebo: {report['licensed_address_placebo']['false_strong_rate']:.1%} false strong")
    fails += [f"council {r['council']}: {r['rate']:.0%} of large lets strongly flagged"
              for r in report["expected_rates"]["by_council"] if not r["ok"]]
    pub = report["expected_rates"].get("published")
    if pub is None:
        # The site is rebuilt before the audits run, so a missing payload means the
        # published share (and the published negative controls) went unchecked.
        fails.append(f"published share not checked: no published payload at {args.published}")
    elif not pub["ok"]:
        fails.append(f"published share {pub['rate']:.1%} above national unlicensed share")
    fails += [f"address variant {k}: {v['rate']:.1%} of licensed houses called unlicensed"
              for k, v in report["address_variant_robustness"]["variants"].items() if not v["ok"]]
    fails += [f"wording edit {k}: {v['rate']:.1%} of adverts change licence requirement"
              for k, v in report["wording_robustness"]["harmless_edits"].items() if not v["ok"]]
    if not report["register_signal_placebo"]["ok"]:
        fails.append("shuffled-register placebo: our register copy does no better than random streets")
    se = report.get("scheme_expiry") or {}
    if se and not se.get("ok", True):
        exp_councils = ", ".join(r["council"] for r in se.get("expired", []))
        fails.append(f"expired licensing scheme(s) in schemes.yaml: {exp_councils}")

    placebo_report = json.loads(placebo_path.read_text()) if (not args.skip_placebo_merge and placebo_path.exists()) else None
    if placebo_report is not None and not placebo_report.get("ok", True):
        fails.append("end-to-end placebos failed")
    report["failures"] = fails

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    if not args.skip_placebo_merge:
        # The plain-words version for the site's About page (merging latest end-to-end placebo report if present).
        pin = json.loads(pin_path.read_text()) if pin_path.exists() else None
        public_out.write_text(json.dumps(A.public_summary(report, pin, placebo_report=placebo_report), separators=(",", ":"), default=str))

    lp = report["landlord_placebo"]["name_council"]
    print(f"adverts {report['n_adverts']}, homes {lp['flagged|none']['n_homes']}, "
          f"landlords with 2+ homes {lp['flagged|none']['n_landlords_2plus']}")
    for key, r in lp.items():
        s = r["stats"]
        print(f"  {key:28s} pairs {s['flagged_pairs']['observed']:.0f} vs {s['flagged_pairs']['placebo_mean']:.0f} "
              f"(z {s['flagged_pairs']['z']}, p {s['flagged_pairs']['p_upper']}) | clean 3+ "
              f"{s['clean_landlords_3plus']['observed']:.0f} vs {s['clean_landlords_3plus']['placebo_mean']:.0f} "
              f"(p {s['clean_landlords_3plus']['p_upper']})")
    print("failures:", fails or "none")
    print(f"-> {out}")
    return 1 if (args.strict and fails) else 0


if __name__ == "__main__":
    sys.exit(main())
