"""Where the advert photo and the Street View image look alike, for the site's photo evidence.

DINOv2 (the same `facebook/dinov2-small` the frontage matcher uses) describes every
14 x 14 pixel patch of an image, not just the whole picture. Comparing the advert
photo's patches with the Street View image's shows which regions it finds alike:

* patches that are mostly sky (landlord_radar.sky) are left out: clouds are never evidence;
* each patch is paired with its most similar patch in the other image, and a pair is
  kept only when the choice is mutual (each is the other's best match);
* a pair must also stand out: its similarity is compared with the patch's *average*
  similarity to the other image, so sky, road and plain brick, which resemble
  everything a little, don't light up;
* the pairs must agree on one perspective mapping from one photo to the other
  (RANSAC), as the same facade seen from two spots does; a look-alike in the wrong
  place (sky against a pale wall) is dropped, and with fewer than MIN_INLIERS
  consistent pairs no overlay is made;
* the strongest pairs, spread out across the image, are numbered, so the same number
  marks the same feature in both images.

The result is a transparent PNG per image (a soft amber glow plus the numbers), the
same size as the photo, which the site lays over it. It shows the DINOv2 part of the
comparison only; the published similarity also weighs CLIP, colour, window layout
and ORB keypoints, which this doesn't break down.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

PATCH = 14
LONG_SIDE = 448            # model input: 32 patches on the long side
OVERLAY_LONG_SIDE = 640    # overlay PNG size (displayed scaled to the photo)
MIN_INLIERS = 8           # fewer geometrically consistent pairs than this: no overlay
RANSAC_PATCHES = 1.5      # a pair fits the mapping within 1.5 patches
MAX_KEEP = 60
SKY_PATCH_MAX = 0.3       # a patch more than 30% sky (SegFormer) is left out
N_NUMBERED = 5
GLOW_RGB = (255, 176, 32)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
VERSION = 4

_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        from transformers import AutoModel

        _MODEL = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    return _MODEL


def _patch_grid(img: Image.Image) -> tuple[np.ndarray, int, int]:
    """Normalised patch features (h*w, d) for the whole frame, and the grid size."""
    import torch

    w, h = img.size
    s = LONG_SIDE / max(w, h)
    gw, gh = max(1, round(w * s / PATCH)), max(1, round(h * s / PATCH))
    x = np.asarray(img.convert("RGB").resize((gw * PATCH, gh * PATCH), Image.BICUBIC), dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    t = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        tok = _model()(pixel_values=t).last_hidden_state[0, 1:].numpy()
    tok = tok / np.clip(np.linalg.norm(tok, axis=1, keepdims=True), 1e-8, None)
    return tok, gw, gh


def match_regions(img_a: Image.Image, img_b: Image.Image) -> dict[str, Any]:
    """Mutual, distinctive patch matches between two images.

    Returns {"grid_a": (w, h), "grid_b": (w, h), "pairs": [(ia, ib, sim, score)], "numbered": [...]}
    with patch indices row-major, kept pairs strongest first.
    """
    fa, gwa, gha = _patch_grid(img_a)
    fb, gwb, ghb = _patch_grid(img_b)
    s = fa @ fb.T
    # Sky and clouds are never evidence: patches that are mostly sky take no part.
    from landlord_radar.sky import sky_fraction_grid

    sky_a = sky_fraction_grid(img_a, gwa, gha).ravel() > SKY_PATCH_MAX
    sky_b = sky_fraction_grid(img_b, gwb, ghb).ravel() > SKY_PATCH_MAX
    if sky_a.all() or sky_b.all():
        return {"grid_a": (gwa, gha), "grid_b": (gwb, ghb), "pairs": [], "numbered": []}
    s[sky_a, :] = -1.0
    s[:, sky_b] = -1.0
    best_ab, best_ba = s.argmax(1), s.argmax(0)
    pairs = []
    for i, j in enumerate(best_ab):
        if best_ba[j] != i or sky_a[i] or sky_b[j]:
            continue
        sim = float(s[i, j])
        # How far this match stands above the patch's typical similarity, both ways.
        lift = min(sim - float(s[i, ~sky_b].mean()), sim - float(s[~sky_a, j].mean()))
        pairs.append((i, int(j), sim, sim * lift))
    # Both photos show the same facade from different spots, so true matches agree on one
    # perspective mapping between them; RANSAC keeps the pairs that fit it (and drops
    # look-alikes in the wrong place, such as sky against a pale wall).
    if len(pairs) < MIN_INLIERS:
        return {"grid_a": (gwa, gha), "grid_b": (gwb, ghb), "pairs": [], "numbered": []}
    import cv2

    pa = np.float32([[(i % gwa) + 0.5, (i // gwa) + 0.5] for i, _, _, _ in pairs])
    pb = np.float32([[(j % gwb) + 0.5, (j // gwb) + 0.5] for _, j, _, _ in pairs])
    _h, mask = cv2.findHomography(pa, pb, cv2.RANSAC, RANSAC_PATCHES)
    if mask is None or int(mask.sum()) < MIN_INLIERS:
        return {"grid_a": (gwa, gha), "grid_b": (gwb, ghb), "pairs": [], "numbered": []}
    pairs = [p for p, ok in zip(pairs, mask.ravel()) if ok]
    pairs.sort(key=lambda p: -p[3])
    pairs = pairs[:MAX_KEEP]
    numbered = []
    for p in pairs:
        ya, xa = divmod(p[0], gwa)
        yb, xb = divmod(p[1], gwb)
        # Spread the numbers out: at least 4 patches from any numbered one, in both images.
        if all(max(abs(xa - q[0]), abs(ya - q[1])) >= 4 and max(abs(xb - q[2]), abs(yb - q[3])) >= 4 for q in numbered):
            numbered.append((xa, ya, xb, yb))
        if len(numbered) == N_NUMBERED:
            break
    return {"grid_a": (gwa, gha), "grid_b": (gwb, ghb), "pairs": pairs, "numbered": numbered}


def _overlay(size: tuple[int, int], grid: tuple[int, int], points: list[tuple[int, int, float]],
             numbers: list[tuple[int, int]]) -> Image.Image:
    """Transparent glow at the matched patches (weights 0-1), plus numbered markers."""
    w, h = size
    s = OVERLAY_LONG_SIDE / max(w, h)
    ow, oh = max(1, round(w * s)), max(1, round(h * s))
    gw, gh = grid
    heat = np.zeros((gh, gw), dtype=np.float32)
    for x, y, v in points:
        heat[y, x] = max(heat[y, x], v)
    hm = Image.fromarray((heat * 255).astype(np.uint8), "L").resize((ow, oh), Image.BILINEAR)
    hm = hm.filter(ImageFilter.GaussianBlur(radius=max(ow / gw, oh / gh) * 0.7))
    a = np.asarray(hm, dtype=np.float32) / 255.0
    a = a / a.max() if a.max() > 0 else a
    rgba = np.zeros((oh, ow, 4), dtype=np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = GLOW_RGB
    rgba[..., 3] = (np.power(a, 0.6) * 225).astype(np.uint8)
    out = Image.fromarray(rgba, "RGBA")
    d = ImageDraw.Draw(out)
    r = max(12, round(ow / 24))
    try:
        font = ImageFont.load_default(size=round(r * 1.25))
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    for k, (x, y) in enumerate(numbers, 1):
        cx, cy = (x + 0.5) * ow / gw, (y + 0.5) * oh / gh
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(20, 20, 20, 210), outline=GLOW_RGB + (255,), width=max(2, r // 5))
        d.text((cx, cy), str(k), fill=(255, 255, 255, 255), font=font, anchor="mm")
    return out


def write_overlays(advert: Path, target: Path, out_dir: Path) -> dict[str, Any] | None:
    """Overlays for one advert/Street View pair (cached while the photos are unchanged)."""
    meta_path = out_dir / "match_regions.json"
    stamp = {"v": VERSION, "advert": advert.stat().st_mtime, "target": target.stat().st_mtime}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
            if meta.get("stamp") == stamp and (out_dir / "glow_advert.png").exists() and (out_dir / "glow_target.png").exists():
                return meta
        except (ValueError, OSError):
            pass
    a, b = Image.open(advert).convert("RGB"), Image.open(target).convert("RGB")
    m = match_regions(a, b)
    if not m["pairs"]:
        return None
    top = m["pairs"][0][3]
    pts_a, pts_b = [], []
    for i, j, _sim, score in m["pairs"]:
        v = math.sqrt(max(score, 0.0) / top) if top > 0 else 0.0
        ya, xa = divmod(i, m["grid_a"][0])
        yb, xb = divmod(j, m["grid_b"][0])
        pts_a.append((xa, ya, v))
        pts_b.append((xb, yb, v))
    _overlay(a.size, m["grid_a"], pts_a, [(q[0], q[1]) for q in m["numbered"]]).save(out_dir / "glow_advert.png", optimize=True)
    _overlay(b.size, m["grid_b"], pts_b, [(q[2], q[3]) for q in m["numbered"]]).save(out_dir / "glow_target.png", optimize=True)
    meta = {"stamp": stamp, "n_pairs": len(m["pairs"]), "n_numbered": len(m["numbered"]),
            "mean_similarity": round(float(np.mean([p[2] for p in m["pairs"]])), 3)}
    meta_path.write_text(json.dumps(meta))
    return meta


def add_match_regions(pub: dict[str, Any], assets_root: Path) -> int:
    """Overlays for every published listing that shows the advert / Street View comparison.

    assets_root holds sv_assets/<listing>/...; sets sv["match_regions"]. Skipped quietly
    where the model can't load (no torch, e.g. on the Pi).
    """
    try:
        _model()
    except Exception:
        return 0
    n = 0
    for p in pub.get("properties") or []:
        sv = p.get("sv_verification") or {}
        a_rel, b_rel = sv.get("openrent_img_rel"), sv.get("sv_target_img_rel")
        if not (a_rel and b_rel and sv.get("has_exterior_photo") and sv.get("target_similarity") is not None):
            continue
        a, b = Path(assets_root) / a_rel, Path(assets_root) / b_rel
        if not (a.exists() and b.exists()):
            continue
        try:
            meta = write_overlays(a, b, a.parent)
        except Exception:
            continue
        if meta:
            base = a_rel.rsplit("/", 1)[0]
            sv["match_regions"] = {"advert": f"{base}/glow_advert.png", "target": f"{base}/glow_target.png",
                                   "numbered": meta["n_numbered"]}
            n += 1
    return n
