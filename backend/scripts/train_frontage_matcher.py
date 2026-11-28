#!/usr/bin/env python3
"""Train the frontage matcher on the blind Street View trials.

    uv run python scripts/train_frontage_matcher.py            # cross-validate, then fit on everything
    uv run python scripts/train_frontage_matcher.py --cv-only

Each trial in data/vision_calibration/trials.jsonl (calibrate_frontage_vision.py) holds a
query image (the target house from another panorama, standing in for the advert photo),
the target's own view (label.jpg) and views of its same-side neighbours (neg_*.jpg). The
task is the pipeline's: pick the target out of the target plus its neighbours.

Features are frozen DINOv2-small tokens pooled into a summary (CLS, mean patch) and a
coarse 2x2 layout grid. A linear projection on top is trained with a softmax
(InfoNCE) loss over each trial's candidates, so its scores are directly the "which
of these houses" probabilities the calibration needs. Queries are augmented (crops,
colour, small rotations) to stand in for advert photos taken on other days.

Evaluation is cross-validated with whole trials held out (one street per trial), against
the current hand-weighted matcher's scores recorded in the same trials. Writes
data/vision_model/frontage_head.pt and report.json.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance

ROOT = pathlib.Path(__file__).resolve().parent.parent
CAL = ROOT / "data" / "vision_calibration"
OUT = ROOT / "data" / "vision_model"
FEAT_CACHE = OUT / "features.pt"
H, W = 224, 308  # multiples of DINOv2's 14 px patch, landscape like a Street View frame
N_QUERY_AUG = 6
WINDOW_GAP = 6  # same-side neighbours up to 3 houses away, as the pipeline compares


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_trials() -> list[dict]:
    out = []
    for line in (CAL / "trials.jsonl").read_text().splitlines():
        t = json.loads(line)
        if t.get("status") != "ok":
            continue
        d = CAL / "images" / t["uprn"]
        negs = sorted(d.glob("neg_[0-9]*.jpg"), key=lambda p: int(p.stem.split("_")[1]))
        if not (d / "query.jpg").exists() or not (d / "label.jpg").exists() or len(negs) < 2:
            continue
        t["_dir"] = d
        t["_negs"] = negs
        # Door gaps are known only when every neighbour's image was saved in order.
        t["_gaps"] = [g["door_gap"] for g in t["negatives"]] if len(negs) == len(t["negatives"]) else None
        olds = [t["positive"]["total_similarity"]] + [g["total_similarity"] for g in t["negatives"]]
        ok = [x for x in olds if x is not None and x == x]
        olds = [x if (x is not None and x == x) else (min(ok) if ok else 0.0) for x in olds]  # NaN: failed comparison
        t["_old_pos"] = olds[0]
        t["_old_negs"] = olds[1:] if t["_gaps"] else None
        out.append(t)
    # One trial per house; later runs may repeat a house.
    seen, uniq = set(), []
    for t in out:
        if t["uprn"] not in seen:
            seen.add(t["uprn"])
            uniq.append(t)
    return uniq


def augment(img: Image.Image, rng: random.Random) -> Image.Image:
    w, h = img.size
    s = rng.uniform(0.70, 1.0)
    cw, ch = int(w * s), int(h * s)
    x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
    img = img.crop((x0, y0, x0 + cw, y0 + ch)).rotate(rng.uniform(-4, 4), resample=Image.BILINEAR)
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.7, 1.3))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.7, 1.3))
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.6, 1.4))
    return img


class Backbone:
    def __init__(self) -> None:
        from transformers import AutoModel

        self.dev = device()
        self.model = AutoModel.from_pretrained("facebook/dinov2-small").to(self.dev).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    @torch.no_grad()
    def features(self, imgs: list[Image.Image]) -> torch.Tensor:
        x = torch.stack([
            torch.from_numpy(np.asarray(i.convert("RGB").resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0)
            .permute(2, 0, 1) for i in imgs
        ])
        x = ((x - self.mean) / self.std).to(self.dev)
        tok = self.model(pixel_values=x).last_hidden_state  # (B, 1 + 16*22, 384)
        self.last_patches = F.normalize(tok[:, 1:], dim=-1)
        cls, patches = tok[:, 0], tok[:, 1:]
        grid = patches.reshape(len(imgs), H // 14, W // 14, -1).permute(0, 3, 1, 2)
        g2 = F.adaptive_avg_pool2d(grid, (2, 2)).flatten(1)
        feat = torch.cat([F.normalize(cls, dim=-1), F.normalize(patches.mean(1), dim=-1),
                          F.normalize(g2, dim=-1)], dim=-1)
        return feat.float().cpu()


def build_features(trials: list[dict], seed: int = 0) -> dict[str, dict[str, torch.Tensor]]:
    cache: dict[str, dict[str, torch.Tensor]] = torch.load(FEAT_CACHE) if FEAT_CACHE.exists() else {}
    todo = [t for t in trials if t["uprn"] not in cache]
    if not todo:
        return cache
    bb = Backbone()
    rng = random.Random(seed)
    for k, t in enumerate(todo, 1):
        q = Image.open(t["_dir"] / "query.jpg").convert("RGB")
        cands = [Image.open(t["_dir"] / "label.jpg").convert("RGB")] + [Image.open(p).convert("RGB") for p in t["_negs"]]
        query = bb.features([q] + [augment(q, rng) for _ in range(N_QUERY_AUG)])
        q_patches = bb.last_patches[0]
        cand_feats = bb.features(cands)  # row 0 is the target
        cache[t["uprn"]] = {"query": query, "cands": cand_feats,
                            "mnn": torch.tensor([mutual_matches(q_patches, c) for c in bb.last_patches])}
        if k % 25 == 0:
            print(f"  features {k}/{len(todo)}", flush=True)
            OUT.mkdir(parents=True, exist_ok=True)
            torch.save(cache, FEAT_CACHE)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(cache, FEAT_CACHE)
    return cache


def mutual_matches(a: torch.Tensor, b: torch.Tensor, thr: float = 0.7) -> tuple[float, float]:
    """Patch tokens matched both ways: (count above `thr`, summed similarity), per 100 patches."""
    s = a @ b.T
    ab, ba = s.argmax(1), s.argmax(0)
    mutual = ba[ab] == torch.arange(len(a), device=a.device)
    v = s.max(1).values
    return float(((v > thr) & mutual).sum()) / 100.0, float(v[mutual].sum()) / 100.0


OLD_COMPONENTS = ("lab_pyramid_similarity", "fenestration_hog_similarity", "orb_ransac_similarity",
                  "deep_embedding_similarity", "total_similarity")
COMBINER_FEATURES = OLD_COMPONENTS + ("log_orb_inliers", "dino_cls", "dino_mean", "dino_grid", "mnn_count", "mnn_sum")


def combiner_features(t: dict, f: dict[str, torch.Tensor]) -> torch.Tensor | None:
    """One row per candidate (target first): the current matcher's components plus DINOv2 scores."""
    if t["_gaps"] is None:
        return None
    comps = [t["positive"]] + t["negatives"]
    q = f["query"][0]
    rows = []
    for i, c in enumerate(comps):
        v = f["cands"][i]
        rows.append([float(c[k]) for k in OLD_COMPONENTS] + [
            math.log1p(float(c.get("orb_inliers") or 0)),
            float(v[:384] @ q[:384]), float(v[384:768] @ q[384:768]),
            float(F.normalize(v[768:], dim=0) @ F.normalize(q[768:], dim=0)),
            float(f["mnn"][i][0]), float(f["mnn"][i][1]),
        ])
    return torch.tensor(rows)


def train_combiner(X: list[torch.Tensor], *, l2: float = 1e-2, steps: int = 400) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Conditional logit: softmax over each trial's candidates of w . standardised features."""
    allx = torch.cat(X)
    mu, sd = allx.mean(0), allx.std(0).clamp_min(1e-6)
    w = torch.zeros(allx.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=0.5, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = sum(F.cross_entropy((((x - mu) / sd) @ w).unsqueeze(0), torch.tensor([0])) for x in X) / len(X)
        loss = loss + l2 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), mu, sd


class Head(torch.nn.Module):
    def __init__(self, dim_in: int, dim_out: int = 256) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(dim_in, dim_out, bias=False)
        torch.nn.init.orthogonal_(self.proj.weight)
        self.log_scale = torch.nn.Parameter(torch.tensor(math.log(10.0)))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(x), dim=-1)

    def logits(self, q: torch.Tensor, cands: torch.Tensor) -> torch.Tensor:
        return self.log_scale.exp() * (self.embed(cands) @ self.embed(q))


def train_head(feats: list[dict[str, torch.Tensor]], *, epochs: int = 60, lr: float = 3e-3, wd: float = 1e-3,
               seed: int = 0) -> Head:
    torch.manual_seed(seed)
    head = Head(feats[0]["cands"].shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    rng = random.Random(seed)
    for _ in range(epochs):
        order = list(range(len(feats)))
        rng.shuffle(order)
        for b in range(0, len(order), 16):
            loss = torch.tensor(0.0)
            for i in order[b:b + 16]:
                f = feats[i]
                q = f["query"][rng.randrange(1, f["query"].shape[0])]  # an augmented query
                loss = loss + F.cross_entropy(head.logits(q, f["cands"]).unsqueeze(0), torch.tensor([0]))
            opt.zero_grad()
            (loss / len(order[b:b + 16])).backward()
            opt.step()
    return head


def evaluate(scores: list[tuple[float, list[float], list[int] | None]], *, window: int | None) -> dict:
    """scores: (target score, neighbour scores, neighbour door gaps). Softmax temperature
    is fitted for the log-likelihood so methods on different scales compare fairly."""
    rows = []
    for pos, negs, gaps in scores:
        if window is not None:
            if gaps is None:
                continue
            negs = [s for s, g in zip(negs, gaps) if g <= window]
        if negs:
            rows.append((pos, negs))
    if not rows:
        return {}
    top1 = sum(pos > max(negs) for pos, negs in rows) / len(rows)

    def ll(tau: float) -> float:
        tot = 0.0
        for pos, negs in rows:
            allv = [pos] + negs
            m = max(allv)
            tot += (pos - m) / tau - math.log(sum(math.exp((v - m) / tau) for v in allv))
        return tot / len(rows)

    taus = [0.002 * 1.25 ** k for k in range(45)]
    best_tau = max(taus, key=ll)
    pairs = [(pos, n) for pos, negs in rows for n in negs]
    auc = sum((p > n) + 0.5 * (p == n) for p, n in pairs) / len(pairs)
    return {"n": len(rows), "top1": round(top1, 3), "mean_ll": round(ll(best_tau), 4),
            "uniform_ll": round(sum(-math.log(1 + len(n)) for _, n in rows) / len(rows), 4),
            "pair_auc": round(auc, 3), "tau": round(best_tau, 4)}


def head_scores(head: Head, f: dict[str, torch.Tensor]) -> list[float]:
    with torch.no_grad():
        return head.logits(f["query"][0], f["cands"]).tolist()  # the un-augmented query


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--cv-only", action="store_true")
    args = ap.parse_args()

    trials = load_trials()
    print(f"{len(trials)} usable trials", flush=True)
    cache = build_features(trials)
    feats = [cache[t["uprn"]] for t in trials]

    # Baselines: the current matcher, and raw DINOv2 cosine on the same features.
    old = [(t["_old_pos"], t["_old_negs"], t["_gaps"]) for t in trials if t["_old_negs"] is not None]
    raw = []
    for t, f in zip(trials, feats):
        s = (F.normalize(f["cands"], dim=-1) @ F.normalize(f["query"][0], dim=-1)).tolist()
        raw.append((s[0], s[1:], t["_gaps"]))

    rng = random.Random(7)
    idx = list(range(len(trials)))
    rng.shuffle(idx)
    folds = [idx[k::args.folds] for k in range(args.folds)]
    learned: list[tuple[float, list[float], list[int] | None]] = [None] * len(trials)  # type: ignore[list-item]
    for k, test in enumerate(folds):
        train = [feats[i] for i in idx if i not in set(test)]
        head = train_head(train, epochs=args.epochs, seed=k)
        for i in test:
            s = head_scores(head, feats[i])
            learned[i] = (s[0], s[1:], trials[i]["_gaps"])
        print(f"  fold {k + 1}/{args.folds} done", flush=True)

    comb: list = [None] * len(trials)
    Xall = [combiner_features(t, f) for t, f in zip(trials, feats)]
    for k, test in enumerate(folds):
        tset = set(test)
        Xtr = [Xall[i] for i in idx if i not in tset and Xall[i] is not None]
        w, mu, sd = train_combiner(Xtr)
        for i in test:
            if Xall[i] is not None:
                s = (((Xall[i] - mu) / sd) @ w).tolist()
                comb[i] = (s[0], s[1:], trials[i]["_gaps"])
    comb = [c for c in comb if c is not None]
    learned = [c for c in learned if c is not None]

    report = {}
    for name, sc in (("current_matcher", old), ("dinov2_raw_cosine", raw), ("trained_head_cv", learned),
                     ("trained_combiner_cv", comb)):
        report[name] = {"window_3_houses": evaluate(sc, window=WINDOW_GAP), "all_neighbours": evaluate(sc, window=None)}
        print(name, json.dumps(report[name]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps({"n_trials": len(trials), **report}, indent=2))

    if not args.cv_only:
        head = train_head(feats, epochs=args.epochs, seed=0)
        torch.save({"state_dict": head.state_dict(), "dim_in": feats[0]["cands"].shape[1], "size": [H, W],
                    "n_trials": len(trials)}, OUT / "frontage_head.pt")
        print(f"Saved {OUT / 'frontage_head.pt'}")
        w, mu, sd = train_combiner([x for x in Xall if x is not None])
        (OUT / "combiner.json").write_text(json.dumps({
            "features": list(COMBINER_FEATURES), "weights": w.tolist(), "mean": mu.tolist(), "std": sd.tolist(),
            "n_trials": sum(x is not None for x in Xall)}, indent=2))
        print("combiner weights:", {k: round(v, 3) for k, v in zip(COMBINER_FEATURES, w.tolist())})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
