"""Publish the photos behind a Street View finding next to its comparison images.

The comparison images (advert photo, Street View of the suggested house, a neighbour)
are copied by the exporters. Two findings rest on other photos, which this copies too:

* a door run ("Street View narrows the advert photo to 6-10 Ullet Road"): the Street
  View of each house in the run, from the sweep (sweep_house_<uprn>.jpg);
* a house number read in the advert: the advert photo it was read in.

Each is copied into <dst>/<listing_id>/ for every destination and its path recorded on
the verification dict (`run_img_rels`, `door_number_img_rel`, `door_number_read`).
calibration.sanitise_public_payload publishes the run's photos only when the run
carries a finding.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

_NUMBER_EVIDENCE_RE = re.compile(r"ADVERT SHOWS DOOR NUMBER: (\d+[A-Za-z]?) read in (openrent_photo_\d+\.jpg)")


def run_members(sv: dict[str, Any]) -> list[dict[str, Any]]:
    """The candidates in Street View's best run of next-door houses, in door order."""
    raw = sv.get("candidate_cluster")
    if not raw:
        return []
    try:
        info = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except (TypeError, ValueError):
        return []
    c = info.get("cluster") or {}
    doors = [int(d) for d in c.get("doors") or []]
    street = c.get("street_key")
    out = []
    for d in doors:
        m = next((x for x in info.get("candidates") or []
                  if x.get("door") == d and (street is None or x.get("street_key") == street)), None)
        if m is not None:
            out.append(m)
    return out


def _copy(src: Path, listing_id: str, name: str, dst_roots: tuple[Path, ...]) -> str | None:
    if not src.exists() or src.stat().st_size < 256:
        return None
    for root in dst_roots:
        d = root / listing_id
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, d / name)
    return f"sv_assets/{listing_id}/{name}"


def publish_evidence_assets(sv: dict[str, Any], listing_id: str, cache_dir: Path, *dst_roots: Path) -> None:
    """Copy the door run's Street View photos and the house-number photo; record their paths on `sv`."""
    src_dir = Path(cache_dir) / listing_id
    rels = {}
    for m in run_members(sv):
        uprn = str(m.get("uprn") or "")
        if uprn:
            rel = _copy(src_dir / f"sweep_house_{uprn}.jpg", listing_id, f"house_{uprn}.jpg", dst_roots)
            if rel:
                rels[uprn] = rel
    if rels:
        sv["run_img_rels"] = rels
    m = _NUMBER_EVIDENCE_RE.search(str(sv.get("evidence_summary") or ""))
    if m:
        rel = _copy(src_dir / m.group(2), listing_id, "number_photo.jpg", dst_roots)
        if rel:
            sv["door_number_img_rel"] = rel
            sv["door_number_read"] = m.group(1)


def short_house_label(door: Any, street_key: str | None, address: str | None) -> str | None:
    """'8 Ullet Road' rather than 'Flat 4, 8 Ullet Road, Princes Park': the building, not the flat."""
    from landlord_radar.normalise import display_address, display_street

    if door is None:
        return display_address(address)
    street = display_street(street_key, address) if street_key else None
    return f"{door} {street}" if street else display_address(address)


def public_door_run(sv: dict[str, Any], note: str) -> dict[str, Any] | None:
    """The door run as published: its houses with their Street View photos and probabilities."""
    members = run_members(sv)
    rels = sv.get("run_img_rels") or {}
    if not members:
        return None
    info = sv["candidate_cluster"]
    info = json.loads(info) if isinstance(info, str) else info
    return {
        "note": note,
        "n_candidates": int(info.get("n_candidates") or 0),
        "mass": float((info.get("cluster") or {}).get("mass") or 0.0),
        "houses": [
            {"door": m.get("door"), "address": short_house_label(m.get("door"), m.get("street_key"), m.get("address")),
             "posterior": m.get("posterior"), "img_rel": rels.get(str(m.get("uprn") or ""))}
            for m in members
        ],
    }


def published_image_rels(pub: dict[str, Any]) -> set[str]:
    """Every Street View image path the public data refers to."""
    rels = set()
    for p in pub.get("properties") or []:
        sv = p.get("sv_verification") or {}
        for k in ("openrent_img_rel", "sv_target_img_rel", "sv_contrast_img_rel", "door_number_img_rel"):
            if sv.get(k):
                rels.add(sv[k])
        rels |= {h["img_rel"] for h in (sv.get("door_run") or {}).get("houses", []) if h.get("img_rel")}
        mr = sv.get("match_regions") or {}
        rels |= {mr[k] for k in ("advert", "target") if mr.get(k)}
    for h in pub.get("held_back") or []:  # only Street View matches carry photos
        sv = h.get("sv_verification") or {}
        rels |= {sv[k] for k in ("openrent_img_rel", "sv_target_img_rel", "sv_contrast_img_rel", "door_number_img_rel")
                 if sv.get(k)}
    return rels


def drop_unpublished_images(raw: Any, keep_listing_ids: set[str]) -> int:
    """Remove from raw every reference to a Street View image of a listing outside
    keep_listing_ids, in place; return how many were removed.

    The raw payload refers to photos for every listing Street View checked, published or
    not. Dropping the references lets prune_unreferenced_assets delete the files, so the
    repo only carries the photos the site shows. The checks' results stay in the store.
    """
    n = 0

    def unpublished(v: Any) -> bool:
        if not (isinstance(v, str) and v.startswith("sv_assets/")):
            return False
        return v.split("/")[1] not in keep_listing_ids

    def walk(node: Any) -> None:
        nonlocal n
        if isinstance(node, dict):
            for k in [k for k, v in node.items() if unpublished(v)]:
                del node[k]
                n += 1
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(raw)
    return n


def copy_published_assets(pub: dict[str, Any], src_root: Path, dst_root: Path) -> int:
    """Copy the images the public data refers to from src_root to dst_root (both hold sv_assets/...)."""
    n = 0
    for rel in published_image_rels(pub):
        src, dst = Path(src_root) / rel, Path(dst_root) / rel
        if src.exists() and (not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime):
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            n += 1
    return n


_ASSET_REL_RE = re.compile(r"sv_assets/[^\"'\\\s)]+")


def prune_unreferenced_assets(root: Path, *ref_files: Path) -> int:
    """Delete images under root/sv_assets that none of ref_files mentions; return how many.

    Copying only ever adds images, so photos for listings that have dropped out of the
    data (relisted, recalibrated below the bar, refuted) would otherwise pile up in git.
    Directories left empty are removed too.
    """
    assets = Path(root) / "sv_assets"
    if not assets.is_dir():
        return 0
    keep: set[str] = set()
    for f in ref_files:
        if Path(f).exists():
            keep |= set(_ASSET_REL_RE.findall(Path(f).read_text(encoding="utf-8")))
    n = 0
    for img in assets.rglob("*"):
        if img.is_file() and img.relative_to(root).as_posix() not in keep:
            img.unlink()
            n += 1
    for d in sorted((d for d in assets.rglob("*") if d.is_dir()), key=lambda d: len(d.parts), reverse=True):
        if not any(d.iterdir()):
            d.rmdir()
    return n
