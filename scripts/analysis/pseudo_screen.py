"""Screen transductive pseudo-labels on val half B (run on gpu-box, ~10 min).

The pre-ft base predicts all of val; half B gets pseudo-labels (its top-k candidates). Three fine-tunes from the
same checkpoint, all evaluated on the TRUE labels of B after every epoch:
  control — fine-tune on half A only (the honest baseline the pseudo arm must beat);
  pseudo  — fine-tune on A + pseudo-B (the transductive arm);
  oracle  — fine-tune on all val with true labels (optimistic ceiling: B was seen in training).

    python scripts/analysis/pseudo_screen.py --run nn_s57_d128_gru_h256_s42 [--topk 1] [--margin 0.5] [--epochs 6]
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from avito.data import WORK_DIR, item_embeddings, part_files
from avito.finetune_nn import train_epochs
from avito.metric import ndcg
from avito.nn_data import Part, eval_batches
from avito.nn_model import Ranker
from avito.pseudo import apply_pseudo, feed_gaps, top_items
from avito.splits import half_a
from avito.train_nn import extra_of, predict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="nn_s57_d128_gru_h256_s42", help="base run (pre-ft) with best.pt")
    ap.add_argument("--topk", type=int, default=1, help="pseudo-positives per feed")
    ap.add_argument("--margin", type=float, default=0.0, help="min z-gap top1-top2 to accept a pseudo-feed")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arms", nargs="+", default=["control", "pseudo", "oracle"])
    a = ap.parse_args()

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    runs = WORK_DIR.parent / "runs"
    ck = torch.load(runs / a.run / "best.pt", map_location=device)
    cfg, state = ck["cfg"], ck["ema"]
    extra = extra_of(cfg)
    va = eval_batches("val", cfg["max_hist"], extra=extra)
    parts = [Part(f, cfg["max_hist"], extra) for f in part_files("val")]
    mm = item_embeddings("val")

    t0 = time.time()
    base = Ranker(cfg).to(device)
    base.load_state_dict(state)
    df = predict(base, va, device)
    del base
    fid, tgt = df["feed_id"].to_numpy(), df["target"].to_numpy()
    half = half_a(df["user_id"].to_numpy())
    b = ~half
    print(f"base {a.run} step {ck['step']}: B {ndcg(fid[b], df['score'].to_numpy()[b], tgt[b]):.5f}", flush=True)

    top = top_items(df, a.topk)
    gaps = feed_gaps(df) if a.margin > 0 else {}
    pseudo_parts, keep_pseudo = apply_pseudo(parts, top, gaps, a.margin)
    n_pseudo = sum(int(k.sum()) for k in keep_pseudo) - sum(int(half_a(p.user_id).sum()) for p in parts)
    print(f"pseudo feeds accepted: {n_pseudo} of {int(b.sum())} half-B feeds", flush=True)

    keep_a = [half_a(p.user_id) for p in parts]
    keep_all = [np.ones(p.n, dtype=bool) for p in parts]
    arms = {"control": (parts, keep_a), "pseudo": (pseudo_parts, keep_pseudo), "oracle": (parts, keep_all)}
    ns = SimpleNamespace(lr=a.lr, epochs=a.epochs, batch_size=32, warmup=50, ema=0.99, train_mix=0.0, sam=0.0,
                         ft_lr=1e-3)
    res = {"run": a.run, "topk": a.topk, "margin": a.margin, "lr": a.lr, "seed": a.seed,
           "base_B": ndcg(fid[b], df["score"].to_numpy()[b], tgt[b]), "pseudo_feeds": n_pseudo, "arms": {}}
    for name in a.arms:
        ps, keep = arms[name]
        cb, ca = [], []
        for e, ema in enumerate(train_epochs(state, cfg, ps, mm, keep, ns, device, a.seed)):
            s = predict(ema, va, device)["score"].to_numpy()
            nb, na = ndcg(fid[b], s[b], tgt[b]), ndcg(fid[half], s[half], tgt[half])
            cb.append(nb)
            ca.append(na)
            print(f"{name} ep{e + 1}: B {nb:.5f}  A {na:.5f}  ({time.time() - t0:.0f}s)", flush=True)
        res["arms"][name] = {"B_by_epoch": cb, "A_by_epoch": ca, "best_B": max(cb)}
    out = runs / f"{Path(a.run).name}_pseudo_screen.json"
    out.write_text(json.dumps(res, indent=2))
    print("best B:", {k: round(v["best_B"], 5) for k, v in res["arms"].items()}, f"-> {out}", flush=True)


if __name__ == "__main__":
    main()