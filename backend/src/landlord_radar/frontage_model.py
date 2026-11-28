"""The trained frontage matcher: a fine-tuned DINOv2 that scores how alike two house fronts are.

Trained by scripts/finetune_frontage_backbone.py on the blind Street View trials
(data/vision_calibration/trials.jsonl) to pick the true house out of its same-side
neighbours. Only the trained part is saved (the last few transformer blocks, the
final layer norm and a projection), in half precision; the rest is the public
pretrained backbone, downloaded by `transformers` as usual.

    scorer = load_frontage_scorer()          # None when no trained weights are present
    sims = scorer.similarities(advert_photo, [view_a, view_b, ...])

Similarities are cosines in [-1, 1]. They are not on the scale of the hand-weighted
matcher's `total_similarity`, so decisions use the thresholds fitted for this model
(stored with the weights, see `FrontageScorer.calibration`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

H, W = 224, 308  # multiples of the 14 px patch, landscape like a Street View frame
DEFAULT_WEIGHTS = Path(__file__).resolve().parents[2] / "models" / "frontage_matcher.pt"
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(img: Image.Image):
    import torch

    x = np.asarray(img.convert("RGB").resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0
    return torch.from_numpy(((x - _MEAN) / _STD).transpose(2, 0, 1).copy())


def build_net(backbone: str = "facebook/dinov2-small", blocks: int = 4):
    """The backbone with its last `blocks` blocks (and final layer norm) trainable, plus a projection."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel

    class FrontageNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone_name, self.blocks = backbone, blocks
            self.bb = AutoModel.from_pretrained(backbone)
            for p in self.bb.parameters():
                p.requires_grad = False
            for blk in (self.bb.encoder.layer[-blocks:] if blocks else []):
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.bb.layernorm.parameters():
                p.requires_grad = blocks > 0
            hidden = int(self.bb.config.hidden_size)
            self.proj = torch.nn.Linear(2 * hidden, 256, bias=False)
            self.log_scale = torch.nn.Parameter(torch.tensor(float(np.log(10.0))))

        def forward(self, x):
            tok = self.bb(pixel_values=x).last_hidden_state
            return F.normalize(self.proj(torch.cat([tok[:, 0], tok[:, 1:].mean(1)], -1)), dim=-1)

        def trained_state(self) -> dict[str, Any]:
            names = {n for n, p in self.named_parameters() if p.requires_grad}
            return {n: t.detach().half().cpu() for n, t in self.state_dict().items() if n in names}

    return FrontageNet()


def save_trained(net, path: Path, *, meta: dict[str, Any]) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"backbone": net.backbone_name, "blocks": net.blocks, "state": net.trained_state(), "meta": meta}, path)


class FrontageScorer:
    def __init__(self, net, calibration: dict[str, Any], meta: dict[str, Any]) -> None:
        import torch

        self.dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.net = net.to(self.dev).eval()
        self.calibration = calibration
        self.meta = meta

    def embed(self, images: list[Image.Image]):
        import torch

        with torch.no_grad():
            return self.net(torch.stack([preprocess(i) for i in images]).to(self.dev)).float().cpu()

    def similarities(self, query: Image.Image, candidates: list[Image.Image]) -> list[float]:
        if not candidates:
            return []
        e = self.embed([query] + list(candidates))
        return [float(x) for x in (e[1:] @ e[0]).tolist()]


_SCORER: FrontageScorer | None = None
_LOADED = False


def load_frontage_scorer(path: Path | None = None) -> FrontageScorer | None:
    """The trained matcher, or None if its weights (or calibration) are missing."""
    global _SCORER, _LOADED
    if _LOADED and path is None:
        return _SCORER
    import torch

    p = path or DEFAULT_WEIGHTS
    cal_path = p.with_suffix(".calibration.json")
    if not p.exists() or not cal_path.exists():
        _LOADED, _SCORER = path is None, None
        return None
    blob = torch.load(p, map_location="cpu")
    net = build_net(blob["backbone"], int(blob["blocks"]))
    missing = net.load_state_dict({k: v.float() for k, v in blob["state"].items()}, strict=False)
    if missing.unexpected_keys:
        raise ValueError(f"unexpected keys in {p}: {missing.unexpected_keys[:3]}")
    scorer = FrontageScorer(net, json.loads(cal_path.read_text()), blob.get("meta") or {})
    if path is None:
        _SCORER, _LOADED = scorer, True
    return scorer
