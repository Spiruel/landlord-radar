"""End-to-end placebo adverts: innocent by construction, through the real pipeline.

    uv run python scripts/run_placebos.py [--per-council 25] [--strict]

The audits in landlord_radar.audits test single stages (the street lookup, the
licence requirement). This tests the whole chain that decides what is published:
made-up adverts, written the way OpenRent writes them, are fed to the real
scripts/run_openrent_pipeline.py against a copy of the store (real registers, real
EPC gazetteer), and the copy is exported, calibrated and sanitised exactly as the
site is. Nothing touches the real store or the site.

Placebos (the truth is known: none of these is a breach the site may publish):

* licensed_street_only - a licensed house, licensed for at least as many people as
  the advert has bedrooms, advertised as a room let by street and district only.
* licensed_numbered     - the same house with its number.
* licensed_whole_house  - the same house let whole to sharers.
* small_let             - a 1-2 bedroom flat let whole, in a council with no selective
  licensing: no HMO licence can apply.
* no_register           - a large room let in a district whose council's register we
  don't hold: absence from a register we don't have is not absence of a licence.
* licensed_selective    - a 1-2 bedroom flat let holding an active selective licence
  in a selective-licensing council.
* single_family_large   - a 5-bedroom detached house explicitly let to a single family.
* resident_landlord_lodger - a 5-bedroom live-in landlord share excluded under Sch. 14 para 6.
* mees_compliant_on_fg_street - an EPC Band B/C/D house on a street with Band F/G homes,
  written street-only.
* multi_room_licensed_hmo - 4 concurrent room adverts for the same licensed 5+ bed HMO.
* stale_register_advert - a large let in a council whose register snapshot is >180d stale
  (optional; tested whenever the store holds a stale register).

Positive controls (power: if these are not caught, a clean placebo means nothing):

* unlicensed_numbered    - a real home not on its council's register (by UPRN or
  address) advertised with its number as a 7-bedroom room let.
* unlicensed_street_only - a 7-bedroom room let on a street with no licence at all.

Writes data/audits/placebo-<date>.json. With --strict, fails when any placebo is
published or reaches an accusing tier (high priority or likely illegal), when more than
2% of adverts naming a licensed door miss its licence, when numbered positive controls
get a licence finding <50% of the time, or when street-only controls get <45%. A
street-only placebo may keep a modest finding (it could be any home on the street); how
far the scores separate placebos from controls written the same way is reported as an AUC.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from landlord_radar.audits import STATUTORY_KINDS, wilson  # noqa: E402
from landlord_radar.constants import (  # noqa: E402
    NATIONAL_UNLICENSED_SHARE,
    REGISTER_MAX_AGE_DAYS,
    REGISTER_MAX_EFFECTIVE_AGE_DAYS,
)
from landlord_radar.licensing import load_designations  # noqa: E402
from landlord_radar.normalise import normalise_address  # noqa: E402
from landlord_radar.register_staleness import load_fit  # noqa: E402
from landlord_radar.schema import SchemeType  # noqa: E402

STORE = ROOT / "data" / "landlord_radar.duckdb"
SCRAPER = ROOT / "openrent_hmo_scraper" / "hmo_properties.db"
OUT_DIR = ROOT / "data" / "audits"
ID_BASE = 9_000_000_000

CORE_PLACEBOS = (
    "licensed_street_only",
    "licensed_numbered",
    "licensed_whole_house",
    "small_let",
    "no_register",
    "licensed_selective",
    "single_family_large",
    "resident_landlord_lodger",
    "mees_compliant_on_fg_street",
    "multi_room_licensed_hmo",
)
OPTIONAL_PLACEBOS = ("stale_register_advert",)
PLACEBOS = CORE_PLACEBOS + OPTIONAL_PLACEBOS
CONTROLS = ("unlicensed_numbered", "unlicensed_street_only")
ACCUSING = ("likely_illegal", "high_priority")
NAMED_DOOR_FINDING_MAX = 0.02  # an advert naming the licensed door must find the licence
LICENCE_KINDS = ("no_licence_mandatory", "no_licence_additional", "no_licence_selective", "over_occupancy")

SHARE_TEXT = [
    "Double room in a friendly shared house of {n} professionals. Rent per room, all bills included. "
    "Shared kitchen, lounge and garden.",
    "Large furnished room to let in a {n} bedroom house share. Housemates are working professionals. "
    "Bills included in the rent.",
    "Room available in a well kept student house share ({n} bedrooms). Shared bathroom and kitchen, "
    "close to the university.",
]
WHOLE_SHARE_TEXT = ("A {n} bedroom house ideal for a group of sharers or students. Each tenant on a "
                    "joint tenancy. Rent per person per month quoted.")
SMALL_TEXT = "A bright {n} bedroom flat with a modern kitchen and bathroom, close to local shops and transport."
SINGLE_FAMILY_TEXT = (
    "Spacious {n} bedroom family house to let to a single family household only. "
    "Strictly not available to sharers, students, or HMO groups."
)
LODGER_TEXT = (
    "Double room available in the resident landlord's own home. Live-in owner-occupier sharing "
    "kitchen and living space with 1 lodger (excluded from HMO licensing under Schedule 14)."
)


def street_text(address_raw: str, ow: str) -> tuple[str | None, str | None]:
    """The street as an advert would write it, from the home's own EPC address, and
    its door number with any suffix ("36A"). None for a flat, or when the street can't
    be isolated: the advert must name exactly the licensed door."""
    full = normalise_address(f"{address_raw}, {ow}")
    if not full.street_key or full.sub_building or full.primary_number is None:
        return None, None
    door = f"{full.primary_number}{(full.number_suffix or '').upper()}"
    for seg in str(address_raw).split(","):
        seg = re.sub(r"^\s*(flat|apartment|room)\s+\S+\s*", "", seg.strip(), flags=re.I)
        seg = re.sub(r"^[0-9]+[a-z]?(-[0-9]+[a-z]?)?\s+", "", seg, flags=re.I).strip()
        if seg and normalise_address(f"{seg}, {ow}").street_key == full.street_key:
            return seg, door
    return None, None


def sample(conn, per_council: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    today = dt.date.today()
    selective = {d.council for d in load_designations(ROOT / "data" / "schemes.yaml")
                 if d.scheme is SchemeType.SELECTIVE}
    councils = sorted(c for (c,) in conn.execute("SELECT DISTINCT council FROM registers").fetchall())
    rows: list[dict] = []

    # Licensed HMO houses (including registers with scheme='unknown', excluding selective-only):
    lic = conn.execute(
        """
        SELECT l.council, l.licence_id, l.max_persons, e.address_raw, e.postcode_outward, u.lat, u.lng, l.uprn, l.street_key
        FROM licences l
        JOIN epc_records e ON e.uprn = l.uprn AND e.postcode_outward = l.postcode_outward
             AND e.street_key = l.street_key AND e.primary_number = l.primary_number
        JOIN uprn_points u ON u.uprn = l.uprn
        WHERE l.uprn IS NOT NULL AND l.sub_building IS NULL
          AND (l.expires IS NULL OR l.expires > ?)
          AND (
                (l.max_persons BETWEEN 5 AND 10 AND lower(coalesce(l.scheme, 'unknown')) != 'selective')
                OR (l.max_persons IS NULL AND lower(coalesce(l.scheme, 'unknown')) IN ('mandatory', 'unknown'))
          )
          AND (SELECT count(*) FROM licences l2 WHERE l2.uprn = l.uprn) = 1
        QUALIFY row_number() OVER (PARTITION BY l.council, l.licence_id ORDER BY e.lodgement_date DESC) = 1
        ORDER BY l.council, l.licence_id
        """, [today]).fetchall()
    by_council = defaultdict(list)
    for r in lic:
        by_council[r[0]].append(r)
    multi_hmo_streets_used: set[tuple[str, str]] = set()
    used_lic_streets: set[tuple[str, str]] = set()
    for council in sorted(by_council):
        rs = by_council[council]
        rng.shuffle(rs)
        k = 0
        multi_added = 0
        for c, lid, mp, raw, ow, lat, lng, uprn, sk in rs:
            if sk and (sk, ow) in multi_hmo_streets_used:
                continue
            st, num = street_text(raw, ow)
            if not st or num is None:
                continue
            mp = int(mp) if mp else 5
            base = dict(council=c, ow=ow, street=st, number=num, lat=lat, lng=lng, truth=f"licence {lid} for {mp}")
            if multi_added < 2 and mp >= 5 and sk and (sk, ow) not in used_lic_streets:
                n_st_ads = conn.execute(
                    "SELECT count(*) FROM listings WHERE street_key = ? AND postcode_outward = ?",
                    [sk, ow],
                ).fetchone()[0]
                if n_st_ads == 0:
                    multi_hmo_streets_used.add((sk, ow))
                    used_lic_streets.add((sk, ow))
                    shared_agent = f"Placebo Multi {c} {multi_added}"
                    for r_idx in range(4):
                        rows.append({
                            **base,
                            "kind": "multi_room_licensed_hmo",
                            "beds": mp,
                            "room": True,
                            "agent_override": shared_agent,
                            "truth": f"concurrent room ad {r_idx + 1}/4 for one licensed HMO {lid}",
                        })
                    multi_added += 1
                    continue
            # One advert per house for standard classes (never on a multi-HMO placebo street).
            kind = ("licensed_street_only", "licensed_numbered", "licensed_whole_house")[k % 3]
            rows.append({**base, "kind": kind, "beds": mp, "room": kind != "licensed_whole_house"})
            if sk:
                used_lic_streets.add((sk, ow))
            k += 1
            if k >= 3 * per_council:
                break

    # Selectively licensed 1-2 bed lets in councils with selective schemes in schemes.yaml.
    sel_rows = conn.execute(
        """
        SELECT l.council, l.licence_id, e.address_raw, e.postcode_outward, u.lat, u.lng
        FROM licences l
        JOIN epc_records e ON e.uprn = l.uprn AND e.postcode_outward = l.postcode_outward
             AND e.street_key = l.street_key AND e.primary_number = l.primary_number
        JOIN uprn_points u ON u.uprn = l.uprn
        WHERE l.uprn IS NOT NULL AND l.sub_building IS NULL
          AND (l.expires IS NULL OR l.expires > ?)
          AND lower(coalesce(l.scheme, '')) = 'selective'
          AND (SELECT count(*) FROM licences l2 WHERE l2.uprn = l.uprn) = 1
        QUALIFY row_number() OVER (PARTITION BY l.council, l.licence_id ORDER BY e.lodgement_date DESC) = 1
        ORDER BY l.council, l.licence_id
        """, [today]).fetchall()
    sel_by_c = defaultdict(list)
    for r in sel_rows:
        if r[0] in selective:
            sel_by_c[r[0]].append(r)
    for c in sorted(sel_by_c):
        rs = sel_by_c[c]
        rng.shuffle(rs)
        added = 0
        for council, lid, raw, ow, lat, lng in rs:
            st, num = street_text(raw, ow)
            if not st or num is None:
                continue
            rows.append(dict(
                council=council, ow=ow, street=st, number=num, lat=lat, lng=lng,
                kind="licensed_selective", beds=rng.choice((1, 2)), room=False,
                truth=f"selective licence {lid}",
            ))
            added += 1
            if added >= per_council:
                break

    # Homes on the EPC gazetteer of a district the council's register covers.
    licensed_uprns = {u for (u,) in conn.execute("SELECT DISTINCT uprn FROM licences WHERE uprn IS NOT NULL").fetchall()}
    licensed_doors = {(s, o, f"{n}{(x or '').upper()}") for s, o, n, x in conn.execute(
        "SELECT street_key, postcode_outward, primary_number, number_suffix FROM licences").fetchall()}
    licensed_numbers = {(s, o, n) for s, o, n in conn.execute(
        "SELECT street_key, postcode_outward, primary_number FROM licences").fetchall()}
    licensed_streets = {(s, o) for s, o, _ in licensed_doors}
    reg_districts = conn.execute(
        "SELECT council, postcode_outward, count(*) n FROM licences WHERE postcode_outward IS NOT NULL "
        "GROUP BY 1, 2 HAVING count(*) >= 20").fetchall()
    fg_streets = {(s, o) for s, o in conn.execute(
        "SELECT DISTINCT street_key, postcode_outward FROM epc_records "
        "WHERE current_band IN ('F', 'G') AND street_key IS NOT NULL AND postcode_outward IS NOT NULL").fetchall()}
    stale_fit = load_fit().get("councils") or {}
    stale_councils = set()
    for c, sd in conn.execute("SELECT council, max(snapshot_date) FROM registers GROUP BY 1").fetchall():
        snap_d = sd.date() if hasattr(sd, "date") else sd
        if snap_d is not None and (today - snap_d).days > REGISTER_MAX_AGE_DAYS:
            stale_councils.add(c)
            continue
        eff_raw = (stale_fit.get(c) or {}).get("effective_date")
        if eff_raw:
            try:
                eff_d = dt.date.fromisoformat(str(eff_raw)[:10])
                if (today - eff_d).days > REGISTER_MAX_EFFECTIVE_AGE_DAYS:
                    stale_councils.add(c)
            except ValueError:
                pass
    for council in councils:
        districts = [o for c, o, _ in reg_districts if c == council]
        if not districts:
            continue
        # Filter INSIDE subquery BEFORE deterministic sampling (DuckDB executes USING SAMPLE before WHERE).
        homes = conn.execute(
            f"""SELECT * FROM (
                    SELECT e.uprn, any_value(e.address_raw) AS raw, any_value(e.postcode_outward) AS ow,
                           any_value(e.street_key) AS sk, any_value(e.primary_number) AS num,
                           max_by(e.current_band, e.lodgement_date) AS band,
                           any_value(u.lat) AS lat, any_value(u.lng) AS lng
                    FROM epc_records e JOIN uprn_points u ON u.uprn = e.uprn
                    WHERE e.postcode_outward IN ({",".join("?" * len(districts))}) AND e.primary_number IS NOT NULL
                    GROUP BY e.uprn
                ) ORDER BY hash(uprn, ?) LIMIT ?""",
            districts + [seed, per_council * 8]).fetchall()
        n_num = n_st = n_small = n_stale = n_mees_safe = n_family = n_lodger = 0
        for uprn, raw, ow, sk, num, band, lat, lng in homes:
            st, n2 = street_text(raw, ow)
            if not st or n2 is None:
                continue
            base = dict(council=council, ow=ow, street=st, number=n2, lat=lat, lng=lng)
            unlicensed = (uprn not in licensed_uprns and (sk, ow, n2) not in licensed_doors
                          and (sk, ow, num) not in licensed_numbers)
            if council in stale_councils and unlicensed and n_stale < 10:
                rows.append({**base, "kind": "stale_register_advert", "beds": 7, "room": True,
                             "truth": f"register >180d snapshot or >365d effective date for {council}"})
                n_stale += 1
            if council not in stale_councils and unlicensed and (sk, ow) not in used_lic_streets and n_num < per_council:
                rows.append({**base, "kind": "unlicensed_numbered", "beds": 7, "room": True,
                             "truth": "not on the register by UPRN or address"})
                n_num += 1
            if council not in stale_councils and (sk, ow) not in licensed_streets and n_st < per_council:
                rows.append({**base, "kind": "unlicensed_street_only", "beds": 7, "room": True,
                             "truth": "no licence on the street"})
                n_st += 1
            if council not in selective and n_small < per_council:
                rows.append({**base, "kind": "small_let", "beds": rng.choice((1, 2)), "room": False,
                             "truth": "1-2 bedroom flat, no selective scheme"})
                n_small += 1
            if unlicensed and n_family < 3:
                rows.append({**base, "kind": "single_family_large", "beds": 5, "room": False,
                             "truth": "single family 5-bed let, no sharers"})
                n_family += 1
            if unlicensed and n_lodger < 3:
                rows.append({**base, "kind": "resident_landlord_lodger", "beds": 5, "room": True,
                             "truth": "live-in resident landlord with 1 lodger in 5-bed home (Sch 14 para 6)"})
                n_lodger += 1
            if str(band or "").upper() in ("B", "C", "D") and (sk, ow) in fg_streets and n_mees_safe < 3:
                rows.append({**base, "kind": "mees_compliant_on_fg_street", "beds": 3, "room": False,
                             "truth": f"EPC band {band} compliant home on street with F/G neighbours"})
                n_mees_safe += 1

    # Districts with EPC homes whose council has no register here (filter before LIMIT).
    covered = {o for _, o, _ in conn.execute(
        "SELECT council, postcode_outward, 1 FROM licences GROUP BY 1, 2").fetchall()}
    seen_districts = [o for (o,) in conn.execute(
        "SELECT DISTINCT postcode_outward FROM listings WHERE postcode_outward IS NOT NULL").fetchall()
        if o not in covered]
    rng.shuffle(seen_districts)
    for ow in seen_districts[:20]:
        for uprn, raw, lat, lng in conn.execute(
                """SELECT * FROM (
                       SELECT e.uprn, any_value(e.address_raw) AS raw, any_value(u.lat) AS lat, any_value(u.lng) AS lng
                       FROM epc_records e JOIN uprn_points u ON u.uprn = e.uprn
                       WHERE e.postcode_outward = ? AND e.primary_number IS NOT NULL
                       GROUP BY e.uprn
                   ) ORDER BY hash(uprn, 1) LIMIT 5""",
                [ow]).fetchall():
            st, num = street_text(raw, ow)
            if st and num is not None:
                rows.append(dict(council=None, ow=ow, street=st, number=num, lat=lat, lng=lng, kind="no_register",
                                 beds=7, room=True, truth="council register not held"))
    return rows


def write_scraper_db(rows: list[dict], path: Path, seed: int) -> dict[str, dict]:
    rng = random.Random(seed)
    src = duckdb.connect(str(SCRAPER), read_only=True)
    cols = src.execute("DESCRIBE properties").fetchall()
    src.close()
    conn = duckdb.connect(str(path))
    conn.execute("CREATE TABLE properties (" + ", ".join(f'"{c[0]}" {c[1]}' for c in cols) + ")")
    now = dt.datetime.now()
    by_id = {}
    for i, r in enumerate(rows):
        pid = ID_BASE + i
        kind = r["kind"]
        street_only = kind in (
            "licensed_street_only",
            "unlicensed_street_only",
            "multi_room_licensed_hmo",
            "mees_compliant_on_fg_street",
        )
        place = r["street"] if street_only else f"{r['number']} {r['street']}"
        agent = r.get("agent_override") or f"Placebo {i}"
        if kind == "resident_landlord_lodger":
            title = f"Room in Shared Home, {place}, {r['ow']}"
            desc = LODGER_TEXT
            ptype, price, hmo = "House", 550, False
        elif kind == "single_family_large":
            title = f"{r['beds']} Bed Detached House, {place}, {r['ow']}"
            desc = SINGLE_FAMILY_TEXT.format(n=r["beds"])
            ptype, price, hmo = "House", 2400, False
        elif kind == "mees_compliant_on_fg_street":
            title = f"{r['beds']} Bed Terraced House, {place}, {r['ow']}"
            desc = SMALL_TEXT.format(n=r["beds"])
            ptype, price, hmo = "House", 1100, False
        elif r["room"]:
            title = f"Room in a Shared House, {place}, {r['ow']}"
            desc = rng.choice(SHARE_TEXT).format(n=r["beds"])
            ptype, price, hmo = "House", 600, True
        elif kind in ("small_let", "licensed_selective"):
            title = f"{r['beds']} Bed Flat, {place}, {r['ow']}"
            desc = SMALL_TEXT.format(n=r["beds"])
            ptype, price, hmo = "Flat", 900, False
        else:
            title = f"{r['beds']} Bed Terraced House, {place}, {r['ow']}"
            desc = WHOLE_SHARE_TEXT.format(n=r["beds"])
            ptype, price, hmo = "House", 550 * r["beds"], True
        url = f"https://www.openrent.co.uk/property-to-rent/placebo/placebo/{pid}"
        feats = json.dumps([f"Rent PCM: £{price:,.2f}", "Available From: Today", "Furnishing: Furnished"])
        conn.execute(
            "INSERT INTO properties (url, title, price, location, bedrooms, property_type, description, features, "
            "is_hmo, last_seen, landlord_name, lat, lng) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [url, title, f"£{price:,.2f}", title, r["beds"], ptype, desc, feats, hmo, now,
             agent, r["lat"], r["lng"]])
        by_id[f"openrent-{pid}"] = {**r, "title": title}
    conn.close()
    return by_id


def outcome(prop: dict) -> dict:
    flags = (prop.get("calibrated_flags") or [])
    stat = [f for f in flags if f.get("kind") in STATUTORY_KINDS and f.get("status", "active") == "active"
            and (f.get("p_joint") or 0) > 0]
    lic = [f for f in stat if f["kind"] in LICENCE_KINDS]
    return {"tier": prop.get("verdict_tier"), "p_statutory": prop.get("p_statutory"),
            "kinds": sorted({f["kind"] for f in stat}),
            "licence_finding": bool(lic),
            "p_licence": max((f["p_joint"] for f in lic), default=0.0),
            "accusing": prop.get("verdict_tier") in ACCUSING}


def auc(neg: list[float], pos: list[float]) -> float | None:
    """Chance a positive control outscores a placebo (ties count half)."""
    if not neg or not pos:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def _clone_store(src: Path, dst: Path) -> None:
    """Clone the DuckDB store using APFS copy-on-write on macOS when available, else shutil.copy2."""
    if sys.platform == "darwin":
        res = subprocess.run(["cp", "-c", str(src), str(dst)], capture_output=True)
        if res.returncode == 0 and dst.exists():
            return
    shutil.copy2(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-council", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--keep", action="store_true", help="Keep the scratch store for inspection.")
    args = ap.parse_args()

    from landlord_radar.calibration import recalibrate_payload, sanitise_public_payload
    from landlord_radar.webapp import build_site_payload

    tmp = Path(tempfile.mkdtemp(prefix="placebo-"))
    try:
        store = tmp / "store.duckdb"
        _clone_store(STORE, store)
        conn = duckdb.connect(str(store), read_only=True)
        rows = sample(conn, args.per_council, args.seed)
        conn.close()
        by_id = write_scraper_db(rows, tmp / "placebo.db", args.seed)
        print(f"{len(by_id)} placebo adverts: {dict(Counter(r['kind'] for r in by_id.values()))}")
        run = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "run_openrent_pipeline.py"), "--openrent-db",
             str(tmp / "placebo.db"), "--store", str(store), "--queue-limit", "0", "--reuse-registers"],
            cwd=ROOT, capture_output=True, text=True)
        if run.returncode != 0:
            print(run.stdout[-3000:], run.stderr[-3000:])
            return 2
        raw = build_site_payload(store, scraper_db=SCRAPER if SCRAPER.exists() else None)
        cal = recalibrate_payload(raw)
        pub = sanitise_public_payload(cal)
        published = {p["listing_id"] for p in pub["properties"]}
        props = {p["listing_id"]: p for p in cal["properties"] if p["listing_id"] in by_id}
    finally:
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(f"kept {tmp}")

    classes: dict[str, dict] = {}
    for kind in PLACEBOS + CONTROLS:
        ids = [i for i, r in by_id.items() if r["kind"] == kind]
        outs = {i: outcome(props[i]) for i in ids if i in props}
        if kind == "multi_room_licensed_hmo":
            # Evaluate at the rolled-up home level (grouped by agent_override) rather than counting 4 ads per home.
            groups = defaultdict(list)
            for i in ids:
                groups[by_id[i].get("agent_override") or i].append(i)
            units = list(groups.values())
            n = len(units)
            k_pub = sum(any(i in published for i in g) for g in units)
            k_lic = sum(any(outs.get(i, {}).get("licence_finding") for i in g) for g in units)
            k_any = sum(any(bool(outs.get(i, {}).get("kinds")) for i in g) for g in units)
            k_acc = sum(any(outs.get(i, {}).get("accusing") for i in g) for g in units)
            home_p_lic = [max((outs.get(i, {}).get("p_licence", 0.0) for i in g), default=0.0) for g in units]
            k_prior = sum(p > NATIONAL_UNLICENSED_SHARE for p in home_p_lic)
            tiers = Counter(outs[g[0]]["tier"] for g in units if g[0] in outs)
            by_c = defaultdict(lambda: [0, 0])
            for g in units:
                c_name = by_id[g[0]]["council"] or "(no register)"
                by_c[c_name][0] += 1
                by_c[c_name][1] += int(any(i in published for i in g))
        else:
            n = len(ids)
            k_pub = sum(i in published for i in ids)
            k_lic = sum(o["licence_finding"] for o in outs.values())
            k_any = sum(bool(o["kinds"]) for o in outs.values())
            k_acc = sum(o["accusing"] for o in outs.values())
            home_p_lic = [o["p_licence"] for o in outs.values()] + [0.0] * (n - len(outs))
            k_prior = sum(o["p_licence"] > NATIONAL_UNLICENSED_SHARE for o in outs.values())
            tiers = Counter(o["tier"] for o in outs.values())
            by_c = defaultdict(lambda: [0, 0])
            for i in ids:
                by_c[by_id[i]["council"] or "(no register)"][0] += 1
                by_c[by_id[i]["council"] or "(no register)"][1] += i in published
        worst = sorted((i for i in ids if i in published or (kind in PLACEBOS and outs.get(i, {}).get("licence_finding"))),
                       key=lambda i: (i not in published, not outs.get(i, {}).get("accusing"),
                                      -(outs.get(i, {}).get("p_licence") or 0)))
        ex = [{"listing_id": i, "advert": by_id[i]["title"], "truth": by_id[i].get("truth"), **outs.get(i, {})}
              for i in worst[:5]]
        classes[kind] = {
            "role": "placebo" if kind in PLACEBOS else "positive control", "n": n,
            "published": k_pub, "published_rate": round(k_pub / n, 4) if n else None, "published_ci95": wilson(k_pub, n),
            "licence_finding": k_lic, "licence_finding_rate": round(k_lic / n, 4) if n else None,
            "any_statutory_finding": k_any, "tiers": dict(tiers), "accusing_tier": k_acc,
            "above_national_prior": k_prior, "above_national_prior_rate": round(k_prior / n, 4) if n else None,
            "p_licence": home_p_lic,
            "by_council": {c: {"n": a, "published": b} for c, (a, b) in sorted(by_c.items())},
            "examples": ex,
        }
    untested = [k for k in CORE_PLACEBOS + CONTROLS if classes[k]["n"] == 0]
    gates = {f"{k}_not_published": classes[k]["published"] == 0 for k in PLACEBOS}
    gates.update({f"{k}_not_accused": classes[k]["accusing_tier"] == 0 for k in PLACEBOS})
    for k in ("licensed_numbered", "licensed_whole_house"):
        gates[f"{k}_finds_its_licence"] = (classes[k]["licence_finding_rate"] or 0.0) <= NAMED_DOOR_FINDING_MAX
    # Statistical bound check on core placebos (avoid passing 0/1 vacuously: require n >= 20 and upper 95% CI <= 0.16).
    for k in ("licensed_street_only", "licensed_numbered", "licensed_whole_house", "no_register", "small_let"):
        ci = classes[k]["published_ci95"]
        gates[f"{k}_power_ok"] = classes[k]["n"] >= 20 and ci is not None and ci[1] <= 0.16
    power = classes["unlicensed_numbered"]["licence_finding_rate"] or 0.0
    gates["power_unlicensed_numbered"] = power >= 0.5
    gates["power_unlicensed_street_only"] = (classes["unlicensed_street_only"]["licence_finding_rate"] or 0.0) >= 0.45
    gates["all_core_classes_tested"] = not untested
    # How well the score tells a home not on the register from a licensed one, written
    # the same way (1 = always, 0.5 = no better than chance). Reported, not gated.
    separation = {
        "numbered": auc(classes["licensed_numbered"]["p_licence"], classes["unlicensed_numbered"]["p_licence"]),
        "street_only": auc(classes["licensed_street_only"]["p_licence"], classes["unlicensed_street_only"]["p_licence"]),
    }
    for c in classes.values():
        c.pop("p_licence")
    report = {"date": dt.date.today().isoformat(), "per_council": args.per_council, "seed": args.seed,
              "classes": classes, "gates": gates, "separation_auc": separation,
              "untested": untested, "optional_untested": [k for k in OPTIONAL_PLACEBOS if classes[k]["n"] == 0],
              "ok": all(gates.values())}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"placebo-{report['date']}.json"
    out.write_text(json.dumps(report, indent=1, default=str))
    print(f"{'class':24s} {'role':17s} {'n':>5s} {'published':>9s} {'licence finding':>15s}")
    for k, c in classes.items():
        print(f"{k:24s} {c['role']:17s} {c['n']:5d} {c['published']:9d} {c['licence_finding_rate'] or 0:15.3f}")
    print("separation (AUC):", separation, "untested:", untested)
    print("gates:", {k: ("ok" if v else "FAIL") for k, v in gates.items()})
    print(f"wrote {out}")
    return 1 if (args.strict and not report["ok"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
