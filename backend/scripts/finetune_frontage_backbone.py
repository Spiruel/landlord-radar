#!/usr/bin/env python3
"""Fine-tune DINOv2-small's last blocks to pick the true house out of its neighbours.

    uv run python scripts/finetune_frontage_backbone.py --blocks 2 --epochs 6

Same task and trials as train_frontage_matcher.py, but the backbone's last `--blocks`
transformer blocks are trained too. Trials are split 80/20 by house (one street per
trial); the held-out fifth is scored against the current matcher. Writes
data/vision_model/finetune_report.json and, with --save, the weights.
"""

from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import train_frontage_matcher as T


class Net(torch.nn.Module):
    def __init__(self, blocks: int) -> None:
        super().__init__()
        from transformers import AutoModel

        self.bb = AutoModel.from_pretrained("facebook/dinov2-small")
        for p in self.bb.parameters():
            p.requires_grad = False
        for blk in self.bb.encoder.layer[-blocks:] if blocks else []:
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.bb.layernorm.parameters():
            p.requires_grad = blocks > 0
        self.proj = torch.nn.Linear(768, 256, bias=False)
        self.log_scale = torch.nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.bb(pixel_values=x).last_hidden_state
        return F.normalize(self.proj(torch.cat([tok[:, 0], tok[:, 1:].mean(1)], -1)), dim=-1)


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def tensor(img: Image.Image) -> torch.Tensor:
    x = torch.from_numpy(np.asarray(img.convert("RGB").resize((T.W, T.H), Image.BILINEAR), dtype=np.float32) / 255.0)
    return (x.permute(2, 0, 1) - MEAN) / STD


def trial_images(t: dict) -> tuple[Image.Image, list[Image.Image]]:
    q = Image.open(t["_dir"] / "query.jpg").convert("RGB")
    c = [Image.open(t["_dir"] / "label.jpg").convert("RGB")] + [Image.open(p).convert("RGB") for p in t["_negs"]]
    return q, c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--cv", action="store_true", help="5-fold cross-validation instead of one 80/20 split")
    args = ap.parse_args()
    dev = T.device()
    trials = T.load_trials()
    rng = random.Random(7)
    order = list(range(len(trials)))
    rng.shuffle(order)
    n_test = len(order) // 5
    test, train = [trials[i] for i in order[:n_test]], [trials[i] for i in order[n_test:]]
    print(f"train {len(train)}  test {len(test)}", flush=True)
    imgs = {t["uprn"]: trial_images(t) for t in trials}

    if args.cv:
        folds = [order[k::5] for k in range(5)]
        pooled, pooled_old = [], []
        for k, f in enumerate(folds):
            fs = set(f)
            te = [trials[i] for i in f]
            tr = [trials[i] for i in order if i not in fs]
            sc = fit_and_score(args, tr, te, imgs, dev, rng, verbose=False)
            pooled += sc
            pooled_old += [(t["_old_pos"], t["_old_negs"], t["_gaps"]) for t in te if t["_old_negs"] is not None]
            print(f"fold {k + 1}/5", flush=True)
        report = {"current_matcher": {"window_3_houses": T.evaluate(pooled_old, window=T.WINDOW_GAP),
                                      "all_neighbours": T.evaluate(pooled_old, window=None)},
                  "finetuned_cv": {"window_3_houses": T.evaluate(pooled, window=T.WINDOW_GAP),
                                   "all_neighbours": T.evaluate(pooled, window=None)},
                  "blocks": args.blocks, "epochs": args.epochs, "n_trials": len(trials)}
        print(json.dumps(report, indent=1))
        T.OUT.mkdir(parents=True, exist_ok=True)
        (T.OUT / f"finetune_cv_b{args.blocks}_e{args.epochs}.json").write_text(json.dumps(report, indent=2))
        return 0
    fit_and_score(args, train, test, imgs, dev, rng, verbose=True)
    return 0


def fit_and_score(args, train, test, imgs, dev, rng, *, verbose: bool):
    """Train a fresh network on `train`; return held-out (target, neighbours, gaps) scores for `test`."""
    net = Net(args.blocks).to(dev)
    head_params = list(net.proj.parameters()) + [net.log_scale]
    bb_params = [p for p in net.bb.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": head_params, "lr": 1e-3}, {"params": bb_params, "lr": args.lr}],
                            weight_decay=1e-4)

    def scores(t: dict) -> list[float]:
        q, c = imgs[t["uprn"]]
        with torch.no_grad():
            e = net(torch.stack([tensor(q)] + [tensor(x) for x in c]).to(dev))
        return (e[1:] @ e[0]).tolist()

    def held_scores() -> list:
        net.eval()
        sc = []
        for t in test:
            s = scores(t)
            sc.append((s[0], s[1:], t["_gaps"]))
        net.train()
        return sc

    def held_out() -> dict:
        sc = held_scores()
        return {"window_3_houses": T.evaluate(sc, window=T.WINDOW_GAP), "all_neighbours": T.evaluate(sc, window=None)}

    if verbose:
        print("epoch 0", json.dumps(held_out()), flush=True)
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        rng.shuffle(train)
        net.train()
        for b in range(0, len(train), 4):
            batch = train[b:b + 4]
            loss = torch.tensor(0.0, device=dev)
            for t in batch:
                q, c = imgs[t["uprn"]]
                x = torch.stack([tensor(T.augment(q, rng))] + [tensor(im) for im in c]).to(dev)
                e = net(x)
                logits = net.log_scale.exp() * (e[1:] @ e[0])
                loss = loss + F.cross_entropy(logits.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=dev))
            opt.zero_grad()
            (loss / len(batch)).backward()
            opt.step()
        if verbose:
            print(f"epoch {ep} ({time.time() - t0:.0f}s)", json.dumps(held_out()), flush=True)
    if args.save:
        torch.save(net.state_dict(), T.OUT / f"finetuned_b{args.blocks}.pt")
    return held_scores()


if __name__ == "__main__":
    raise SystemExit(main())
