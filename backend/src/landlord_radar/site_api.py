"""Write the public payload as a small static API under the site's api/v1/.

The site used to fetch one data.json holding every alert, every held-back property
with its full check record, and links to whole-council register tables. Here the
same payload is split so each page view fetches only what it shows:

    api/v1/index.json                    stats, registers (metadata), rule catalogue,
                                         glossary, tier notes, landlords, clusters
    api/v1/alerts.json                   the published alerts, with their dossiers
    api/v1/held-back/index.json          one lean row per held-back property: enough
                                         for the list, the map and the scatter chart
    api/v1/held-back/<listing_id>.json   that property's full check record, fetched
                                         when its panel is opened
    api/v1/registers/<council>/index.json      columns, snapshot date and the postcode
                                               districts the copy covers, with counts
    api/v1/registers/<council>/<district>.json the licences in one district

This is static hosting: anything the browser can fetch, a script can fetch too. The
split raises the effort of bulk copying (no single file holds everything, registers
come a district at a time) and gives the frontend one interface (frontend/api.js) to
code against; it is not access control.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

API_VERSION = "v1"

# Fields of a held-back property the list, map, filters and scatter need. Everything
# else (flags with their notes, struck findings, Street View detail, dates) is in its
# own file.
HELD_BACK_INDEX_FIELDS = (
    "listing_id", "address", "council", "postcode_outward", "agent_name", "url", "lat", "lng",
    "reason", "p_calibrated", "findings", "rent_pcm", "bedrooms",
)


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def _dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False, default=str), encoding="utf-8")


def top_flag(flags: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """The finding a property is placed by on the scatter chart: the active rule-based
    flag with the highest p_joint. Paused flags (no register, or too old) and the
    model's advert-level signal are left out: neither is a finding that stands."""
    best = None
    for f in flags or []:
        if f.get("p_identity") is None or f.get("p_breach") is None:
            continue
        if f.get("status") == "paused" or not (f.get("p_joint") or 0) > 0:
            continue
        if f.get("kind") == "shadow_hmo_indicator":
            continue
        if best is None or (f.get("p_joint") or 0) > (best.get("p_joint") or 0):
            best = f
    return best


def held_back_row(h: dict[str, Any]) -> dict[str, Any]:
    row = {k: h.get(k) for k in HELD_BACK_INDEX_FIELDS if h.get(k) is not None}
    sv = h.get("sv_verification") or {}
    if sv.get("status"):
        row["sv"] = {"status": sv["status"], "has_exterior_photo": bool(sv.get("has_exterior_photo"))}
    f = top_flag(h.get("calibrated_flags"))
    if f:
        row["top"] = {k: f.get(k) for k in ("kind", "p_identity", "p_breach", "p_joint")}  # label: rule_catalog
    return row


def write_static_api(pub: dict[str, Any], api_dir: Path) -> dict[str, int]:
    """Write pub (the sanitised public payload) as the api/v1 tree; return file counts.

    Register tables are written separately (webapp.export_register_tables), into
    api_dir/registers, and are left alone here."""
    api_dir = Path(api_dir)
    api_dir.mkdir(parents=True, exist_ok=True)
    held = pub.get("held_back") or []
    index = {k: v for k, v in pub.items() if k not in ("properties", "held_back")}
    index["api_version"] = API_VERSION
    index["counts"] = {"alerts": len(pub.get("properties") or []), "held_back": len(held)}
    _dump(api_dir / "index.json", index)
    _dump(api_dir / "alerts.json", {"generated_at": pub.get("generated_at"), "properties": pub.get("properties") or []})

    hb_dir = api_dir / "held-back"
    hb_dir.mkdir(parents=True, exist_ok=True)
    rows, written = [], {"index.json"}
    for h in held:
        lid = str(h.get("listing_id") or "")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", lid):
            continue
        rows.append(held_back_row(h))
        _dump(hb_dir / f"{lid}.json", h)
        written.add(f"{lid}.json")
    _dump(hb_dir / "index.json", {"generated_at": pub.get("generated_at"), "properties": rows})
    for old in hb_dir.glob("*.json"):  # properties no longer held back
        if old.name not in written:
            old.unlink()
    return {"held_back": len(rows)}


def register_shards(rows: list[list[Any]], postcode_col: int) -> dict[str, list[list[Any]]]:
    """Group register rows by postcode district (the outward code); rows without a
    postcode go under "other"."""
    out: dict[str, list[list[Any]]] = {}
    for r in rows:
        pc = str(r[postcode_col] or "").strip().upper()
        district = pc.split()[0] if pc else ""
        if not re.fullmatch(r"[A-Z]{1,2}\d[A-Z\d]?", district):
            district = "other"
        out.setdefault(district, []).append(r)
    return out


def write_register(out_dir: Path, slug: str, meta: dict[str, Any], columns: list[str],
                   rows: list[list[Any]]) -> None:
    """One council's register as registers/<slug>/index.json plus a file per district."""
    reg_dir = Path(out_dir) / slug
    if reg_dir.exists():
        shutil.rmtree(reg_dir)
    shards = register_shards(rows, columns.index("postcode"))
    order = sorted(shards, key=lambda d: (d == "other", re.sub(r"\d.*", "", d), int(re.sub(r"\D", "", d) or 0), d))
    for d in order:
        _dump(reg_dir / f"{d.lower()}.json", {"district": d, "rows": shards[d]})
    _dump(reg_dir / "index.json", {
        **meta,
        "columns": columns,
        "n_licences": len(rows),
        "districts": [{"district": d, "n": len(shards[d])} for d in order],
    })
