#!/usr/bin/env python3
"""Compare off-the-shelf image backbones at picking the advertised house from its neighbours.

    uv run python scripts/compare_backbones.py [--models facebook/dinov2-small ...]

No training: each backbone embeds the advert (or query) photo and every candidate
house's Street View, and candidates are ranked by cosine similarity, using either the
class token or the mean of the patch tokens. The current hand-weighted matcher
(LocalFrontageVisionModel) is scored alongside. Three test sets:

  synthetic  - data/vision_calibration/trials.jsonl: a Street View crop of a house from a
               different panorama, against that house and its same-side neighbours
               (scored within 2 doors and over every neighbour saved);
  adverts    - real_advert_labels.jsonl: real advert photos with the right house picked by eye;
  numbers    - door_number_labels.jsonl: real advert photos whose house number was read by OCR.

Every backbone gets the same preprocessing (whole frame at 224 x 224, ImageNet\nnormalisation). Writes data/vision_model/backbone_comparison.json after each model.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_frontage_matcher as T  # noqa: E402
from landlord_radar.streetview import LocalFrontageVisionModel  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CAL = ROOT / "data" / "vision_calibration"
CACHE = ROOT / "data" / "streetview_cache"
OUT = ROOT / "data" / "vision_model" / "backbone_comparison.json"
MODELS = ["facebook/dinov2-small", "facebook/dinov2-base",
          "facebook/dinov3-vits16-pretrain-lvd1689m", "facebook/dinov3-vitb16-pretrain-lvd1689m"]


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Embedder:
    def __init__(self, name: str, dev: torch.device) -> None:
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(name).to(dev).eval()
        self.skip = 1 + int(getattr(self.model.config, "num_register_tokens", 0) or 0)
        self.dev = dev

    @torch.no_grad()
    def __call__(self, imgs: list[Image.Image]) -> dict[str, torch.Tensor]:
        # The same preprocessing for every backbone: the whole frame at 224 x 224 (no
        # centre crop, which can cut off the facade), ImageNet mean and spread.
        x = torch.stack([torch.from_numpy(np.asarray(i.resize((224, 224), Image.BICUBIC), dtype=np.float32) / 255.0)
                         .permute(2, 0, 1) for i in imgs])
        x = ((x - MEAN) / STD).to(self.dev)
        h = self.model(pixel_values=x).last_hidden_state
        return {"cls": F.normalize(h[:, 0], dim=-1).cpu(), "patch": F.normalize(h[:, self.skip:].mean(1), dim=-1).cpu()}


def real_sets() -> dict[str, list[tuple[Path, list[Path], list[bool]]]]:
    """Per labelled listing: advert photo, distinct candidate views, which are right."""
    out = {}
    for name, f in (("adverts", CAL / "real_advert_labels.jsonl"), ("numbers", CAL / "door_number_labels.jsonl")):
        rows = []
        for lab in (json.loads(x) for x in f.read_text().splitlines() if x.strip()):
            if lab["verdict"] != "match":
                continue
            d = CACHE / lab["listing_id"]
            adv = d / lab.get("advert_photo", "openrent_exterior.jpg")
            prefix = lab.get("view_prefix", "sweep_house_")
            paths, right, seen = [], [], {}
            for c in lab["candidates"]:
                p = d / f"{prefix}{c['uprn']}.jpg"
                if not p.exists():
                    continue
                key = p.read_bytes()[:4096]
                ok = c["uprn"] in lab["label_uprns"]
                if key in seen:  # the same building viewed twice
                    right[seen[key]] = right[seen[key]] or ok
                    continue
                seen[key] = len(paths)
                paths.append(p)
                right.append(ok)
            if len(paths) >= 2 and adv.exists() and any(right):
                rows.append((adv, paths, right))
        out[name] = rows
    return out


def real_report(scores: list[tuple[list[float], list[bool]]]) -> dict:
    n = len(scores)
    top1 = sum(r[max(range(len(s)), key=lambda i: s[i])] for s, r in scores) / n

    def mass(tau: float) -> float:
        tot = 0.0
        for s, r in scores:
            m = max(s)
            w = [math.exp((v - m) / tau) for v in s]
            tot += sum(x for x, ok in zip(w, r) if ok) / sum(w)
        return tot / n

    taus = [0.002 * 1.25 ** k for k in range(45)]
    return {"n": n, "top1": round(top1, 3), "best_mean_p_right": round(max(mass(t) for t in taus), 3),
            "even_share": round(sum(sum(r) / len(r) for _, r in scores) / n, 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    args = ap.parse_args()
    dev = T.device()
    trials = T.load_trials()
    reals = real_sets()
    print(f"{len(trials)} synthetic trials, {len(reals['adverts'])} advert labels, {len(reals['numbers'])} number labels",
          flush=True)
    report: dict[str, dict] = {}

    old = LocalFrontageVisionModel()
    cur: dict[str, dict] = {}
    syn = [(t["_old_pos"], t["_old_negs"] or [], t["_gaps"]) for t in trials if t["_old_negs"]]
    cur["synthetic_window2"] = T.evaluate(syn, window=2)
    cur["synthetic_all"] = T.evaluate(syn, window=None)
    for name, rows in reals.items():
        sc = []
        for adv, paths, right in rows:
            a = Image.open(adv).convert("RGB")
            s = [old.compare_frontages(a, Image.open(p).convert("RGB")).total_similarity for p in paths]
            ok = [x for x in s if x == x]
            sc.append(([x if x == x else min(ok, default=0.0) for x in s], right))
        cur[name] = real_report(sc)
    report["current matcher"] = cur
    print("current matcher", json.dumps(cur), flush=True)
    OUT.write_text(json.dumps(report, indent=1))

    for m in args.models:
        emb = Embedder(m, dev)
        res: dict[str, dict] = {}
        for pool in ("cls", "patch"):
            syn = []
            for t in trials:
                q = Image.open(t["_dir"] / "query.jpg").convert("RGB")
                c = [Image.open(t["_dir"] / "label.jpg").convert("RGB")] + [Image.open(p).convert("RGB") for p in t["_negs"]]
                f = emb([q] + c)[pool]
                s = (f[1:] @ f[0]).tolist()
                syn.append((s[0], s[1:], t["_gaps"]))
            res[f"{pool}/synthetic_window2"] = T.evaluate(syn, window=2)
            res[f"{pool}/synthetic_all"] = T.evaluate(syn, window=None)
            for name, rows in reals.items():
                sc = []
                for adv, paths, right in rows:
                    f = emb([Image.open(adv).convert("RGB")] + [Image.open(p).convert("RGB") for p in paths])[pool]
                    sc.append(((f[1:] @ f[0]).tolist(), right))
                res[f"{pool}/{name}"] = real_report(sc)
        report[m] = res
        print(m, json.dumps(res), flush=True)
        OUT.write_text(json.dumps(report, indent=1))
        del emb
    OUT.write_text(json.dumps(report, indent=1))
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
