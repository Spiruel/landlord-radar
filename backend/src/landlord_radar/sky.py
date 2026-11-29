"""Find the sky in a photo, so frontage matching compares buildings rather than clouds.

Two photos with blue sky (or the same grey overcast) agree on their top rows whatever
house is underneath: the colour-layout descriptor compares a 4 x 4 grid of cells, and
DINOv2's whole-image feature sees the sky too. A small semantic segmentation model
(SegFormer-B0 trained on ADE20K, ~15 MB, class 2 = sky) marks the sky pixels:

* `crop_below_sky` cuts the photo below the rows that are mostly sky, before the
  frontage descriptors are computed;
* `sky_fraction_grid` gives the sky share of each patch, so the matching-region
  overlay can leave sky patches out.

Colour rules can't do this reliably: a white-rendered wall looks like overcast sky.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image

MODEL = "nvidia/segformer-b0-finetuned-ade-512-512"
SKY_CLASS = 2
SEG_SIZE = 512
ROW_SKY_MAX = 0.35   # a row with more than this share of sky is cut off the top
MAX_CUT = 0.50       # never cut more than half the photo
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@lru_cache(maxsize=1)
def _model():
    from transformers import SegformerForSemanticSegmentation

    return SegformerForSemanticSegmentation.from_pretrained(MODEL).eval()


def sky_mask(img: Image.Image) -> np.ndarray:
    """Boolean (h, w) mask of sky pixels at the photo's own size."""
    import torch

    rgb = img.convert("RGB")
    x = (np.asarray(rgb.resize((SEG_SIZE, SEG_SIZE), Image.BILINEAR), dtype=np.float32) / 255.0 - _MEAN) / _STD
    with torch.no_grad():
        logits = _model()(pixel_values=torch.from_numpy(x).permute(2, 0, 1)[None]).logits
    lab = logits.argmax(1)[0].numpy().astype(np.uint8)
    small = Image.fromarray((lab == SKY_CLASS).astype(np.uint8) * 255, "L")
    return np.asarray(small.resize(rgb.size, Image.NEAREST)) > 127


def sky_cut_row(mask: np.ndarray) -> int:
    """The first row below which no row is mostly sky (capped at MAX_CUT of the height)."""
    h = mask.shape[0]
    rows = mask.mean(1)
    sky_rows = np.nonzero(rows > ROW_SKY_MAX)[0]
    if sky_rows.size == 0:
        return 0
    return int(min(sky_rows.max() + 1, h * MAX_CUT))


def crop_below_sky(img: Image.Image, mask: np.ndarray | None = None) -> Image.Image:
    """The photo with the mostly-sky rows at the top cut off."""
    m = sky_mask(img) if mask is None else mask
    cut = sky_cut_row(m)
    return img.crop((0, cut, img.width, img.height)) if cut > 0 else img


def sky_fraction_grid(img: Image.Image, grid_w: int, grid_h: int, mask: np.ndarray | None = None) -> np.ndarray:
    """Sky share of each cell of a grid_w x grid_h grid over the photo, shape (grid_h, grid_w)."""
    m = sky_mask(img) if mask is None else mask
    cells = Image.fromarray(m.astype(np.uint8) * 255, "L").resize((grid_w, grid_h), Image.BOX)
    return np.asarray(cells, dtype=np.float32) / 255.0
