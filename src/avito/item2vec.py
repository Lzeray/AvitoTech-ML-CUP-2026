"""Pretrained item vectors from user histories: own skip-gram with negative sampling over item ids.

Sources are earlier splits only (val <- train, test <- train val), as in avito.covis. Each user contributes the longest
known history once, because the histories of one user's feeds overlap. Candidates are then scored against the newest
events of the feed's history; candidates without a vector get zeros, so the coverage is part of the result.

    python -m avito.item2vec --split val --sources train
    python -m avito.item2vec --split test --sources train val
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import argparse
import time

import numpy as np
import polars as pl
import torch

from avito.data import WORK_DIR, flat_list, part_files


def sequences(splits: list[str]) -> pl.DataFrame:
    """user_id, history (newest first): the longest history per user, the latest one on equal length."""
    best = None
    for s in splits:
        for f in part_files(s):
            d = pl.read_parquet(f, columns=["user_id", "timestamp", "history__item_id"]).with_columns(
                pl.col("history__item_id").list.len().alias("n")).filter(pl.col("n") >= 2)
            best = d if best is None else pl.concat([best, d])
            best = best.sort("n", "timestamp").unique("user_id", keep="last")
    return best.select("user_id", "history__item_id")


def make_pairs(v: np.ndarray, offs: np.ndarray, window: int, keep: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(center, context) in both directions at lag <= window. Frequent items are subsampled, consecutive repeats dropped."""
    feed = np.repeat(np.arange(len(offs) - 1), np.diff(offs))
    m = (v >= 0) & (rng.random(len(v)) < keep[np.maximum(v, 0)])
    v, feed = v[m], feed[m]
    new = np.r_[True, (v[1:] != v[:-1]) | (feed[1:] != feed[:-1])]
    v, feed = v[new], feed[new]
    out = []
    for lag in range(1, window + 1):
        ok = (feed[:-lag] == feed[lag:]) & (v[:-lag] != v[lag:])
        out.append(np.stack([v[:-lag][ok], v[lag:][ok]]))
    p = np.concatenate(out, axis=1)
    return np.concatenate([p, p[::-1]], axis=1).astype(np.int32)


def train_sgns(v: np.ndarray, offs: np.ndarray, n: int, a: argparse.Namespace, device: str) -> np.ndarray:
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    cnt = np.bincount(v[v >= 0], minlength=n).astype(np.float64)
    freq = cnt / cnt.sum()
    keep = np.minimum(1.0, np.sqrt(a.subsample / np.maximum(freq, 1e-12)))
    cum = torch.tensor(np.cumsum(cnt ** 0.75 / (cnt ** 0.75).sum()), dtype=torch.float32, device=device)

    inp = torch.nn.Embedding(n, a.dim, sparse=True, device=device)
    out = torch.nn.Embedding(n, a.dim, sparse=True, device=device)
    torch.nn.init.normal_(inp.weight, std=0.1 / a.dim ** 0.5)
    torch.nn.init.zeros_(out.weight)
    params = [*inp.parameters(), *out.parameters()]
    opt = torch.optim.SparseAdam(params, lr=a.lr)
    t0 = time.time()
    for ep in range(a.epochs):
        p = make_pairs(v, offs, a.window, keep, rng)
        p = p[:, rng.permutation(p.shape[1])]
        total, seen = 0.0, 0
        for g in opt.param_groups:
            g["lr"] = a.lr * (1 - ep / a.epochs)
        for s in range(0, p.shape[1], a.batch):
            c = torch.from_numpy(p[0, s:s + a.batch].astype(np.int64)).to(device)
            x = torch.from_numpy(p[1, s:s + a.batch].astype(np.int64)).to(device)
            neg = torch.searchsorted(cum, torch.rand(len(c), a.neg, device=device)).clamp_max(n - 1)
            e = inp(c)
            pos = (e * out(x)).sum(-1)
            bad = (e.unsqueeze(1) * out(neg)).sum(-1)
            loss = -torch.nn.functional.logsigmoid(pos).mean() - torch.nn.functional.logsigmoid(-bad).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss) * len(c)
            seen += len(c)
        print(f"epoch {ep + 1}/{a.epochs}: {p.shape[1]} pairs, loss {total / seen:.4f}, {time.time() - t0:.0f}s", flush=True)
    return inp.weight.detach().cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--sources", nargs="+", default=["train"])
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--neg", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1 << 16)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--subsample", type=float, default=1e-5)
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--top", type=int, default=64, help="newest history events a candidate is compared with")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    t0 = time.time()
    seq = sequences(a.sources)
    raw, offs = flat_list(seq["history__item_id"])
    print(f"{seq.height} users, {len(raw)} events, {time.time() - t0:.0f}s", flush=True)
    ids, inv, cnt = np.unique(raw, return_inverse=True, return_counts=True)
    ok = (cnt >= a.min_count) & (ids > 0)
    dense = np.full(len(ids), -1, dtype=np.int64)
    dense[ok] = np.arange(int(ok.sum()))
    v = dense[inv]
    kept = ids[ok]
    print(f"vocabulary {len(kept)} of {len(ids)} items, events kept {(v >= 0).mean():.3f}", flush=True)
    del seq, raw, inv

    vec = train_sgns(v, offs, len(kept), a, a.device).astype(np.float32)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9

    rows = []
    seen_c = total_c = 0
    for f in part_files(a.split):
        d = pl.read_parquet(f, columns=["feed_id", "item_id", "history__item_id"])
        cv, co = flat_list(d["item_id"])
        hv, ho = flat_list(d["history__item_id"])
        ci, hi = np.searchsorted(kept, cv).clip(max=len(kept) - 1), np.searchsorted(kept, hv).clip(max=len(kept) - 1)
        ci = np.where(kept[ci] == cv, ci, -1)
        hi = np.where(kept[hi] == hv, hi, -1)
        seen_c += int((ci >= 0).sum())
        total_c += len(ci)
        fid = d["feed_id"].to_numpy()
        for i in range(d.height):
            c, cm = ci[co[i]:co[i + 1]], cv[co[i]:co[i + 1]]
            h = hi[ho[i]:min(ho[i] + a.top, ho[i + 1])]
            age = np.flatnonzero(h >= 0)
            feats = np.zeros((len(c), 4), dtype=np.float32)
            known = c >= 0
            if len(age) and known.any():
                hv_i = vec[h[age]]
                sim = vec[c[known]] @ hv_i.T
                w = 0.95 ** age.astype(np.float32)
                feats[known, 0] = (sim * w).sum(1) / w.sum()
                feats[known, 1] = sim.max(1)
                feats[known, 2] = np.sort(sim, axis=1)[:, -min(5, sim.shape[1]):].mean(1)
                feats[known, 3] = sim[:, np.argmin(age)]
            rows.append(pl.DataFrame({"feed_id": np.repeat(fid[i], len(c)), "item_id": cm}).hstack(
                pl.DataFrame(feats, schema=["iv_mean", "iv_max", "iv_top5", "iv_last"])))
    out = WORK_DIR / "item2vec"
    out.mkdir(parents=True, exist_ok=True)
    pl.concat(rows).write_parquet(out / f"{a.split}.parquet")
    print(f"candidates with a vector {seen_c / total_c:.3f}; saved, {time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
