#!/usr/bin/env python3
"""Test bench for address double-checks: which ones stop false accusations without
switching detection off?

    uv run python scripts/address_checks_eval.py [--per-council 200]

Ground truth comes from cases where the answer is known:

  licensed    a licensed house (licence linked to an EPC UPRN in the same district),
              written the way OpenRent writes it ("Upney Lane, IG11"), with a pin placed
              on its street using the measured pin error of real adverts. Right answer:
              not "no licence on this street".
  unlicensed  a house on a street (in a council whose register we hold) with no licence
              on the street or in any of the street's postcodes. Right answer: "no licence
              on this street" (strong).
  *_typo      the same with a one-letter typo in the street name, the way adverts
              misspell streets.
  *_wrongpin  licensed houses whose advert names a different real street in the same
              district (a wrong or mis-parsed street): right answer is not strong.

Each check changes the pipeline's verdict for a street-only advert (strong / ok /
abstain). Reported per check: false strong on the licensed sets, strong kept on the
unlicensed sets, and the effect on the real adverts' strong claims.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np
from rapidfuzz import fuzz, process

from landlord_radar.normalise import normalise_address
from landlord_radar.audits import _licence_index, _licensed_house_sample

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "audits" / "address_checks_eval.json"
M_LAT = 110574.0

TOWNS = {"liverpool", "london", "nottingham", "bristol", "birmingham", "manchester", "sheffield", "leicester",
         "bath", "ilford", "barking", "dagenham", "stockport", "cheltenham", "leeds", "newcastle", "coventry",
         "portsmouth", "salford", "clifton", "cotham", "redland", "fishponds", "easton", "wavertree"}
BUILDING = {"house", "court", "ct", "mansions", "tower", "point", "apartments", "lodge", "hall", "works",
            "heights", "buildings", "bldgs", "block", "villas"}
TYPE_WORDS = {"rd", "st", "ave", "ln", "cl", "dr", "gdns", "gv", "pl", "sq", "ter", "cres", "way", "wlk", "hl",
              "pk", "ct", "vale", "rise", "row", "mews", "pde", "grn", "bdwy", "hill", "view", "side", "end"}


def m_dist(lat1, lng1, lat2, lng2):
    return math.hypot((lat2 - lat1) * M_LAT, (lng2 - lng1) * 111320.0 * math.cos(math.radians(lat1)))


class Geo:
    """EPC homes with points, by district: street points, a ~100 m grid, licence points."""

    def __init__(self, conn, districts):
        q = ",".join("?" * len(districts))
        rows = conn.execute(f"""
            SELECT DISTINCT e.street_key, e.postcode_outward, e.postcode_inward, u.lat, u.lng
            FROM epc_records e JOIN uprn_points u USING (uprn)
            WHERE e.postcode_outward IN ({q}) AND e.street_key IS NOT NULL""", list(districts)).fetchall()
        self.street_pts = defaultdict(list)
        self.grid = defaultdict(list)
        for sk, ow, iw, la, ln in rows:
            self.street_pts[(sk, ow)].append((la, ln))
            self.grid[(round(la, 3), round(ln, 3))].append((sk, ow, la, ln))
        lic = conn.execute(f"""
            SELECT l.licence_id, u.lat, u.lng FROM licences l JOIN uprn_points u ON u.uprn = l.uprn
            WHERE l.postcode_outward IN ({q})""", list(districts)).fetchall()
        self.lic_grid = defaultdict(list)
        for lid, la, ln in lic:
            self.lic_grid[(round(la, 3), round(ln, 3))].append((la, ln))
        self.street_keys_by_ow = defaultdict(set)
        for (sk, ow) in self.street_pts:
            self.street_keys_by_ow[ow].add(sk)

    def near(self, la, ln, radius):
        k = math.ceil(radius / 100) + 1
        out = []
        for i in range(-k, k + 1):
            for j in range(-k, k + 1):
                for sk, ow, pla, pln in self.grid.get((round(la + i * 0.001, 3), round(ln + j * 0.001, 3)), ()):
                    d = m_dist(la, ln, pla, pln)
                    if d <= radius:
                        out.append((d, sk, ow))
        return sorted(out)

    def licences_near(self, la, ln, radius):
        n = 0
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for pla, pln in self.lic_grid.get((round(la + i * 0.001, 3), round(ln + j * 0.001, 3)), ()):
                    n += m_dist(la, ln, pla, pln) <= radius
        return n

    def street_dist(self, sk, ow, la, ln):
        pts = self.street_pts.get((sk, ow))
        if not pts:
            return None
        return min(m_dist(la, ln, a, b) for a, b in pts)


def typo(s, rng):
    idx = [i for i in range(1, len(s) - 2) if s[i].isalpha() and s[i + 1].isalpha()]
    if not idx:
        return s
    i = int(rng.choice(idx))
    return s[:i] + s[i + 1] + s[i] + s[i + 2:]


def build_cases(conn, per_council, rng):
    lic_sample = _licensed_house_sample(conn, per_council, 0)
    # Pin error model: distance from real pins to the nearest home on their own street.
    pin_err = np.array([r[0] for r in conn.execute("""
        WITH l AS (SELECT listing_id, street_key, postcode_outward ow, lat, lng FROM listings WHERE lat IS NOT NULL
                   QUALIFY row_number() OVER (PARTITION BY listing_id ORDER BY seen DESC) = 1),
        s AS (SELECT DISTINCT e.street_key, e.postcode_outward ow, u.lat, u.lng FROM epc_records e JOIN uprn_points u USING (uprn))
        SELECT min(sqrt(power((s.lat-l.lat)*110574,2)+power((s.lng-l.lng)*111320*cos(radians(l.lat)),2)))
        FROM l JOIN s ON s.street_key = l.street_key AND s.ow = l.ow GROUP BY l.listing_id""").fetchall()])
    # Unlicensed streets: EPC streets in a council's districts with no licence by key or postcode.
    unl = conn.execute("""
        WITH own AS (SELECT DISTINCT council, postcode_outward FROM licences WHERE postcode_outward IS NOT NULL),
        lic_pc AS (SELECT DISTINCT postcode_outward, postcode_inward FROM licences WHERE postcode_inward IS NOT NULL),
        lic_st AS (SELECT DISTINCT street_key, postcode_outward FROM licences),
        st AS (SELECT e.street_key, e.postcode_outward, any_value(e.address_raw) AS addr,
                      bool_or(lp.postcode_inward IS NOT NULL) AS pc_lic
               FROM epc_records e
               LEFT JOIN lic_pc lp ON lp.postcode_outward = e.postcode_outward AND lp.postcode_inward = e.postcode_inward
               WHERE e.street_key IS NOT NULL GROUP BY 1, 2)
        SELECT o.council, st.street_key, st.postcode_outward, st.addr
        FROM st JOIN own o USING (postcode_outward)
        LEFT JOIN lic_st ls ON ls.street_key = st.street_key AND ls.postcode_outward = st.postcode_outward
        WHERE ls.street_key IS NULL AND NOT st.pc_lic
        QUALIFY row_number() OVER (PARTITION BY o.council ORDER BY hash(st.street_key || st.postcode_outward)) <= ?
    """, [per_council]).fetchdf()
    return lic_sample, unl, pin_err


def street_text(addr_raw, key, ow):
    for seg in str(addr_raw).split(","):
        seg = re.sub(r"^\s*(flat|apartment|room)\s+\S+\s*", "", seg.strip(), flags=re.I)
        seg = re.sub(r"^[0-9]+[a-z]?(-[0-9]+[a-z]?)?\s+", "", seg, flags=re.I).strip()
        if seg and normalise_address(f"{seg}, {ow}").street_key == key:
            return seg
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-council", type=int, default=200)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    conn = duckdb.connect(str(ROOT / "data" / "landlord_radar.duckdb"), read_only=True)
    idx, lic_df = _licence_index(conn)
    known, pcs = set(), defaultdict(set)
    for sk, ow, iw in conn.execute(
            "SELECT DISTINCT street_key, postcode_outward, postcode_inward FROM epc_records WHERE street_key IS NOT NULL").fetchall():
        known.add((sk, ow))
        if iw:
            pcs[(sk, ow)].add((ow, iw))
    district_streets = defaultdict(set)
    for sk, ow in known:
        district_streets[ow].add(sk)
    lic_keys_by_ow = defaultdict(set)
    for r in lic_df.itertuples():
        if isinstance(r.street_key, str) and isinstance(r.postcode_outward, str):
            lic_keys_by_ow[r.postcode_outward].add(r.street_key)

    lic_sample, unl, pin_err = build_cases(conn, args.per_council, rng)
    districts = set(lic_sample["ow"]) | set(unl["postcode_outward"])
    print(f"licensed {len(lic_sample)}, unlicensed streets {len(unl)}, districts {len(districts)}; "
          f"pin error p50 {np.median(pin_err):.0f} m p90 {np.percentile(pin_err, 90):.0f} m", flush=True)
    geo = Geo(conn, districts)

    # Idea 7 (register key repair): a licence street that isn't an EPC street in its district
    # takes the one EPC street of its own postcode.
    pc_streets = defaultdict(set)
    for (sk, ow), s in pcs.items():
        for pc in s:
            pc_streets[pc].add(sk)
    repaired = {}
    for r in lic_df.itertuples():
        if not (isinstance(r.street_key, str) and isinstance(r.postcode_outward, str) and isinstance(r.postcode_inward, str)):
            continue
        if (r.street_key, r.postcode_outward) in known:
            continue
        cands = pc_streets.get((r.postcode_outward, r.postcode_inward), set())
        if len(cands) == 1:
            repaired[str(r.licence_id)] = (next(iter(cands)), r.postcode_outward)
    repaired_by_street = defaultdict(int)
    for k in repaired.values():
        repaired_by_street[k] += 1

    def pin_for(sk, ow):
        pts = geo.street_pts.get((sk, ow))
        if not pts:
            return None
        la, ln = pts[int(rng.integers(len(pts)))]
        d = float(rng.choice(pin_err))
        th = float(rng.uniform(0, 2 * math.pi))
        return la + d * math.sin(th) / M_LAT, ln + d * math.cos(th) / (111320.0 * math.cos(math.radians(la)))

    cases = []  # (set, advert text, district, pin, true street key)
    for r in lic_sample.itertuples():
        a = normalise_address(f"{r.street}, {r.ow}")
        pin = pin_for(a.street_key, r.ow)
        if pin is None:
            continue
        cases.append(("licensed", f"{r.street}, {r.ow}", r.ow, pin, a.street_key))
        cases.append(("licensed_typo", f"{typo(r.street, rng)}, {r.ow}", r.ow, pin, a.street_key))
        # Wrong street: the advert names another real street in the district, pin stays at the house.
        others = [s for s in geo.street_keys_by_ow[r.ow] if s != a.street_key]
        if others:
            wrong = others[int(rng.integers(len(others)))]
            cases.append(("licensed_wrongstreet", f"{wrong.title()}, {r.ow}", r.ow, pin, a.street_key))
    for r in unl.itertuples():
        txt = street_text(r.addr, r.street_key, r.postcode_outward)
        pin = pin_for(r.street_key, r.postcode_outward)
        if txt is None or pin is None:
            continue
        cases.append(("unlicensed", f"{txt}, {r.postcode_outward}", r.postcode_outward, pin, r.street_key))
        cases.append(("unlicensed_typo", f"{typo(txt, rng)}, {r.postcode_outward}", r.postcode_outward, pin, r.street_key))

    # Real adverts with pins.
    real = conn.execute("""
        SELECT listing_id, address_raw, postcode_outward, lat, lng FROM listings
        WHERE lat IS NOT NULL AND address_raw IS NOT NULL AND postcode_outward IN (SELECT DISTINCT postcode_outward FROM licences)
        QUALIFY row_number() OVER (PARTITION BY listing_id ORDER BY seen DESC) = 1""").fetchall()
    real_geo = Geo(conn, {r[2] for r in real}) if real else None

    def licences_found(a, use_fuzzy=False, use_repair=False):
        n = len(idx.on_street(a, pcs.get((a.street_key, a.postcode_outward))))
        if use_repair:
            n += repaired_by_street.get((a.street_key, a.postcode_outward), 0)
        if n == 0 and use_fuzzy and a.street_key:
            cand = process.extractOne(a.street_key, lic_keys_by_ow.get(a.postcode_outward, ()), scorer=fuzz.ratio)
            if cand and cand[1] >= 90:
                n = 1
        return n

    def verdict(text, ow, pin, ideas, g):
        a = normalise_address(text)
        la, ln = pin
        if "fuzzy_repair_district" in ideas and (a.street_key, a.postcode_outward) not in known and a.street_key:
            # The whole district, no pin: only an unambiguous close spelling.
            cands = process.extract(a.street_key, district_streets.get(a.postcode_outward, ()), scorer=fuzz.ratio, limit=2)
            if cands and cands[0][1] >= 85 and (len(cands) < 2 or cands[1][1] < cands[0][1] - 5):
                a = normalise_address(f"{cands[0][0]}, {a.postcode_outward}")
        repair = next((x for x in ideas if x.startswith("fuzzy_repair") and x != "fuzzy_repair_district"), None)
        if repair and (a.street_key, a.postcode_outward) not in known and a.street_key:
            thr, rad = (90, 60) if repair == "fuzzy_repair_strict" else (85, 200)
            near = {sk for _, sk, o in g.near(la, ln, rad) if o == a.postcode_outward}
            cand = process.extractOne(a.street_key, near, scorer=fuzz.ratio) if near else None
            if cand and cand[1] >= thr:
                a = normalise_address(f"{cand[0]}, {a.postcode_outward}")
        sk_known = (a.street_key, a.postcode_outward) in known
        if not sk_known:
            return "abstain"
        if "lint" in ideas:
            toks = a.street_key.split()
            if (toks[-1] in TOWNS or any(t.isdigit() for t in toks)
                    or (toks[-1] in BUILDING and not any(t in TYPE_WORDS for t in toks[:-1]))):
                return "abstain"
        if licences_found(a, "fuzzy_licence" in ideas, "register_repair" in ideas):
            return "ok"
        if "pin_street" in ideas:
            d = g.street_dist(a.street_key, a.postcode_outward, la, ln)
            if d is None or d > 150:
                return "abstain"
        if "district" in ideas:
            near = g.near(la, ln, 300)
            if near and near[0][2] != a.postcode_outward:
                return "abstain"
        if "nearest_street" in ideas:
            near = g.near(la, ln, 300)
            if not near or near[0][1] != a.street_key:
                return "abstain"
        if "licence_radius" in ideas and g.licences_near(la, ln, 50):
            return "ok"
        return "strong"

    ideas = {
        "baseline": set(),
        "1_pin_street_150m": {"pin_street"},
        "2_district_agreement": {"district"},
        "3_parse_lint": {"lint"},
        "4a_fuzzy_licence_pass": {"fuzzy_licence"},
        "4b_fuzzy_street_repair_near_pin": {"fuzzy_repair"},
        "5_licence_within_50m_of_pin": {"licence_radius"},
        "6_nearest_street_vote": {"nearest_street"},
        "7_register_key_repair": {"register_repair"},
        "keep_1+4b": {"pin_street", "fuzzy_repair"},
        "1+repair_district_no_pin": {"pin_street", "fuzzy_repair_district"},
        "keep_1+4b_strict": {"pin_street", "fuzzy_repair_strict"},
        "all_cheap_1+2+4a+4b_strict": {"pin_street", "district", "fuzzy_licence", "fuzzy_repair_strict"},
    }
    sets = ["licensed", "licensed_typo", "licensed_wrongstreet", "unlicensed", "unlicensed_typo"]
    report = {"pin_error_m": {"p50": float(np.median(pin_err)), "p90": float(np.percentile(pin_err, 90)),
                              "p99": float(np.percentile(pin_err, 99))},
              "n": {s: sum(c[0] == s for c in cases) for s in sets},
              "register_keys_repaired": len(repaired), "ideas": {}}
    base_real = None
    for name, ids in ideas.items():
        res = {}
        for s in sets:
            v = [verdict(t, ow, pin, ids, geo) for st, t, ow, pin, _ in cases if st == s]
            n = len(v) or 1
            res[s] = {"strong": round(sum(x == "strong" for x in v) / n, 4),
                      "abstain": round(sum(x == "abstain" for x in v) / n, 4)}
        rv = {r[0]: verdict(r[1], r[2], (r[3], r[4]), ids, real_geo) for r in real}
        if base_real is None:
            base_real = rv
        res["real_strong"] = sum(x == "strong" for x in rv.values())
        res["real_changed"] = [k for k in rv if rv[k] != base_real[k]][:12]
        res["real_n_changed"] = sum(rv[k] != base_real[k] for k in rv)
        report["ideas"][name] = res
        print(name, json.dumps({k: (v if not isinstance(v, dict) else v["strong"]) for k, v in res.items()
                                if k != "real_changed"}), flush=True)
    OUT.write_text(json.dumps(report, indent=1))
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
