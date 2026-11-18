"""Screen transductive pseudo-labels on val half B (run on gpu-box, ~10 min).

The pre-ft base predicts all of val; half B gets pseudo-labels (its top-k candidates). Fine-tunes from the
same checkpoint, all evaluated on the TRUE labels of B after every epoch:
  control — fine-tune on half A only (the honest baseline the pseudo arm must beat);
  pseudo  — fine-tune on A + pseudo-B (the transductive arm);
  oracle  — fine-tune on all val with true labels (optimistic ceiling: B was seen in training);
  tent    — entropy minimization on B without labels (TENT, Wang et al. ICLR 2021), full-model update.

--teacher-runs replaces the base as the pseudo-label source with the equal-weight z-mean of the runs'
oof_val.parquet (e.g. the mean5 members): a stronger teacher should give cleaner top-1 labels.

    python scripts/analysis/pseudo_screen.py --run nn_s57_d128_gru_h256_s42 [--topk 1] [--margin 0.5] [--epochs 6]
    python scripts/analysis/pseudo_screen.py --teacher-runs r1 r2 ... --margin 0.5 --arms control pseudo tent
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
import polars as pl
import torch

from avito.blend_z import zmean
from avito.data import WORK_DIR, item_embeddings, part_files
from avito.finetune_nn import train_epochs
from avito.metric import ndcg
from avito.nn_data import Part, collate, eval_batches
from avito.nn_model import Ranker
from avito.pseudo import apply_pseudo, feed_gaps, top_items
from avito.splits import half_a
from avito.train_nn import extra_of, predict, to_device


def tent_epochs(state: dict, cfg: dict, parts: list[Part], mm, keep: list[np.ndarray], a, device, seed: int):
    """TENT: minimize the mean within-feed softmax entropy on the kept (unlabeled) feeds, yield the model each epoch."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = Ranker(cfg).to(device)
    model.load_state_dict(state)
    if model.id_emb is not None:
        model.id_emb.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=cfg["weight_decay"], fused=True)
    step = 0
    for _ in range(a.epochs):
        chunks = []
        for i, m in enumerate(keep):
            ids = rng.permutation(np.flatnonzero(m))
            chunks += [(i, ids[s:s + a.batch_size]) for s in range(0, len(ids), a.batch_size)]
        model.train()
        for j in rng.permutation(len(chunks)):
            for g in opt.param_groups:
                g["lr"] = a.lr * min(1.0, (step + 1) / a.warmup)
            i, ids = chunks[j]
            d = to_device(collate(parts[i], ids, mm, cfg["max_cands"], rng), device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = model(d).float().masked_fill(~d["c_mask"], -1e4)
                logp = torch.log_softmax(s, dim=1)
                loss = -(logp.exp() * logp).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.get("grad_clip", 1.0))
            opt.step()
            step += 1
        yield model.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="nn_s57_d128_gru_h256_s42", help="base run (pre-ft) with best.pt")
    ap.add_argument("--topk", type=int, default=1, help="pseudo-positives per feed")
    ap.add_argument("--margin", type=float, default=0.0, help="min z-gap top1-top2 to accept a pseudo-feed")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arms", nargs="+", default=["control", "pseudo", "oracle"])
    ap.add_argument("--teacher-runs", nargs="*", default=[], help="z-mean of their oof_val.parquet as pseudo-label teacher")
    ap.add_argument("--tag", default="", help="suffix for the result json (several runs with the same margin)")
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

    if a.teacher_runs:
        tdf = zmean([pl.read_parquet(runs / r / "oof_val.parquet").select("feed_id", "item_id", "score")
                     for r in a.teacher_runs])
        ts = df.select("feed_id", "item_id").join(tdf, on=["feed_id", "item_id"], how="left", validate="1:1")["score"]
        print(f"teacher: z-mean of {len(a.teacher_runs)} runs, B {ndcg(fid[b], ts.to_numpy()[b], tgt[b]):.5f}", flush=True)
    else:
        tdf = df
    top = top_items(tdf, a.topk)
    gaps = feed_gaps(tdf) if a.margin > 0 else {}
    pseudo_parts, keep_pseudo = apply_pseudo(parts, top, gaps, a.margin)
    n_pseudo = sum(int(k.sum()) for k in keep_pseudo) - sum(int(half_a(p.user_id).sum()) for p in parts)
    print(f"pseudo feeds accepted: {n_pseudo} of {int(b.sum())} half-B feeds", flush=True)

    keep_a = [half_a(p.user_id) for p in parts]
    keep_b = [~half_a(p.user_id) for p in parts]
    keep_all = [np.ones(p.n, dtype=bool) for p in parts]
    arms = {"control": (parts, keep_a), "pseudo": (pseudo_parts, keep_pseudo), "oracle": (parts, keep_all),
            "tent": (parts, keep_b)}
    ns = SimpleNamespace(lr=a.lr, epochs=a.epochs, batch_size=32, warmup=50, ema=0.99, train_mix=0.0, sam=0.0,
                         ft_lr=1e-3)
    res = {"run": a.run, "topk": a.topk, "margin": a.margin, "lr": a.lr, "seed": a.seed,
           "teacher_runs": a.teacher_runs, "tag": a.tag,
           "base_B": ndcg(fid[b], df["score"].to_numpy()[b], tgt[b]), "pseudo_feeds": n_pseudo, "arms": {}}
    for name in a.arms:
        ps, keep = arms[name]
        cb, ca = [], []
        it = tent_epochs(state, cfg, ps, mm, keep, ns, device, a.seed) if name == "tent" \
            else train_epochs(state, cfg, ps, mm, keep, ns, device, a.seed)
        for e, ema in enumerate(it):
            s = predict(ema, va, device)["score"].to_numpy()
            nb, na = ndcg(fid[b], s[b], tgt[b]), ndcg(fid[half], s[half], tgt[half])
            cb.append(nb)
            ca.append(na)
            print(f"{name} ep{e + 1}: B {nb:.5f}  A {na:.5f}  ({time.time() - t0:.0f}s)", flush=True)
        res["arms"][name] = {"B_by_epoch": cb, "A_by_epoch": ca, "best_B": max(cb)}
    suffix = "_teacher" if a.teacher_runs else ""
    out = runs / f"{Path(a.run).name}_pseudo_screen{suffix}_m{a.margin}{a.tag}.json"
    out.write_text(json.dumps(res, indent=2))
    print("best B:", {k: round(v["best_B"], 5) for k, v in res["arms"].items()}, f"-> {out}", flush=True)


if __name__ == "__main__":
    main()