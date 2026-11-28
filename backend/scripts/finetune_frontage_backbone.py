#!/usr/bin/env python3
"""Fine-tune DINOv2's last blocks to pick the true house out of its neighbours.

    uv run python scripts/finetune_frontage_backbone.py --cv                 # 5-fold, held-out scores saved
    uv run python scripts/finetune_frontage_backbone.py --fit-all            # train on every trial, save weights
    uv run python scripts/finetune_frontage_backbone.py --cv --backbone facebook/dinov2-base --blocks 2

Same task and trials as train_frontage_matcher.py (one street per trial; the target
plus its same-side neighbours), but the backbone's last `--blocks` transformer blocks
are trained too, with a softmax loss over each trial's candidates and augmented
queries standing in for advert photos.

--cv writes data/vision_model/cv_<tag>.json: the pooled report and every trial's
held-out scores, which scripts/calibrate_frontage_model.py turns into decision
thresholds. --fit-all writes the trained weights to models/frontage_matcher.pt
(or --out). `--max-trials` fixes the dataset to the first N trials in the file so
results are reproducible while more trials are being generated.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

import train_frontage_matcher as T
from landlord_radar.frontage_model import DEFAULT_WEIGHTS, build_net, preprocess, save_trained


def trial_images(t: dict) -> tuple[Image.Image, list[Image.Image]]:
    q = Image.open(t["_dir"] / "query.jpg").convert("RGB")
    c = [Image.open(t["_dir"] / "label.jpg").convert("RGB")] + [Image.open(p).convert("RGB") for p in t["_negs"]]
    return q, c


def fit(args, train: list[dict], imgs, dev, rng: random.Random, *, seed: int):
    torch.manual_seed(seed)
    net = build_net(args.backbone, args.blocks).to(dev)
    head = list(net.proj.parameters()) + [net.log_scale]
    bb = [p for p in net.bb.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": head, "lr": 1e-3}, {"params": bb, "lr": args.lr}], weight_decay=1e-4)
    train = list(train)
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        rng.shuffle(train)
        net.train()
        for b in range(0, len(train), 4):
            batch = train[b:b + 4]
            loss = torch.tensor(0.0, device=dev)
            for t in batch:
                q, c = imgs[t["uprn"]]
                x = torch.stack([preprocess(T.augment(q, rng))] + [preprocess(im) for im in c]).to(dev)
                e = net(x)
                logits = net.log_scale.exp() * (e[1:] @ e[0])
                loss = loss + F.cross_entropy(logits.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=dev))
            opt.zero_grad()
            (loss / len(batch)).backward()
            opt.step()
        print(f"    epoch {ep} ({time.time() - t0:.0f}s)", flush=True)
    return net.eval()


def score(net, test: list[dict], imgs, dev) -> list[dict]:
    out = []
    with torch.no_grad():
        for t in test:
            q, c = imgs[t["uprn"]]
            e = net(torch.stack([preprocess(q)] + [preprocess(im) for im in c]).to(dev))
            s = (e[1:] @ e[0]).float().cpu().tolist()
            out.append({"uprn": t["uprn"], "target": s[0], "negs": s[1:], "gaps": t["_gaps"],
                        "old_target": t["_old_pos"], "old_negs": t["_old_negs"]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", default="facebook/dinov2-small")
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-trials", type=int, default=0)
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--fit-all", action="store_true")
    ap.add_argument("--out", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--seed", type=int, default=0, help="training seed for --fit-all")
    args = ap.parse_args()
    dev = T.device()
    trials = T.load_trials()
    if args.max_trials:
        trials = trials[:args.max_trials]
    tag = f"{args.backbone.split('/')[-1]}_b{args.blocks}_e{args.epochs}_n{len(trials)}"
    print(f"{len(trials)} trials, {tag}", flush=True)
    imgs = {t["uprn"]: trial_images(t) for t in trials}
    rng = random.Random(7 + args.seed)

    if args.cv:
        order = list(range(len(trials)))
        rng.shuffle(order)
        rows: list[dict] = []
        for k in range(5):
            test_idx = set(order[k::5])
            net = fit(args, [trials[i] for i in order if i not in test_idx], imgs, dev, rng, seed=k)
            rows += score(net, [trials[i] for i in order[k::5]], imgs, dev)
            print(f"  fold {k + 1}/5", flush=True)
            del net
        new = [(r["target"], r["negs"], r["gaps"]) for r in rows]
        old = [(r["old_target"], r["old_negs"], r["gaps"]) for r in rows if r["old_negs"] is not None]
        report = {"tag": tag, "n_trials": len(trials),
                  "current_matcher": {"window_3_houses": T.evaluate(old, window=T.WINDOW_GAP),
                                      "all_neighbours": T.evaluate(old, window=None)},
                  "finetuned_cv": {"window_3_houses": T.evaluate(new, window=T.WINDOW_GAP),
                                   "all_neighbours": T.evaluate(new, window=None)}}
        print(json.dumps({k: v for k, v in report.items()}, indent=1), flush=True)
        T.OUT.mkdir(parents=True, exist_ok=True)
        (T.OUT / f"cv_{tag}.json").write_text(json.dumps({**report, "rows": rows}))

    if args.fit_all:
        net = fit(args, trials, imgs, dev, rng, seed=args.seed)
        save_trained(net, args.out, meta={"tag": tag, "n_trials": len(trials), "epochs": args.epochs, "seed": args.seed,
                                          "lr": args.lr, "trained_on": "data/vision_calibration/trials.jsonl"})
        print(f"Saved {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
