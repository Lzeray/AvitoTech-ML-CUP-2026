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
from pathlib import Path

import numpy as np
import polars as pl
import torch

from avito.data import WORK_DIR, flat_list, part_files


def sequences(splits: list[str], cache: Path) -> tuple[np.ndarray, np.ndarray]:
    """Flat item ids (newest first) and offsets: the longest history per user, the latest one on equal length."""
    if cache.exists():
        z = np.load(cache)
        return z["raw"], z["offs"]
    files = [f for s in splits for f in part_files(s)]
    meta = []
    for i, f in enumerate(files):
        meta.append(pl.scan_parquet(f).select("user_id", "timestamp", pl.col("history__item_id").list.len().alias("n"))
                    .with_row_index("row").with_columns(pl.lit(i).alias("part")).filter(pl.col("n") >= 2).collect())
    best = pl.concat(meta).sort("n", "timestamp").unique("user_id", keep="last").sort("part", "row")
    del meta
    vals, lens = [], []
    for i, g in best.group_by("part", maintain_order=True):
        h = pl.read_parquet(files[i[0]], columns=["history__item_id"])[g["row"].to_numpy()]["history__item_id"]
        v, o = flat_list(h)
        vals.append(v.astype(np.int32))
        lens.append(np.diff(o))
    raw = np.concatenate(vals)
    offs = np.r_[0, np.cumsum(np.concatenate(lens))]
    np.savez(cache, raw=raw, offs=offs)
    return raw, offs


def make_pairs(v: np.ndarray, offs: np.ndarray, window: int, keep: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(center, context) in both directions at lag <= window. Frequent items are subsampled, consecutive repeats dropped."""
    feed = np.repeat(np.arange(len(offs) - 1, dtype=np.int32), np.diff(offs))
    m = v >= 0
    v, feed = v[m], feed[m]
    m = rng.random(len(v)) < keep[v]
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
    keep = np.minimum(1.0, np.sqrt(a.subsample / np.maximum(freq, 1e-12))).astype(np.float32)
    cum = torch.tensor(np.cumsum(cnt ** 0.75 / (cnt ** 0.75).sum()), dtype=torch.float32, device=device)

    inp = torch.nn.Embedding(n, a.dim, sparse=True, device=device)
    out = torch.nn.Embedding(n, a.dim, sparse=True, device=device)
    torch.nn.init.normal_(inp.weight, std=0.1 / a.dim ** 0.5)
    torch.nn.init.zeros_(out.weight)
    opt = torch.optim.SparseAdam([*inp.parameters(), *out.parameters()], lr=a.lr)
    n_users = len(offs) - 1
    starts = np.arange(0, n_users, a.chunk_users)
    total_chunks = a.epochs * len(starts)
    t0 = time.time()
    done = 0
    for ep in range(a.epochs):
        total, seen = 0.0, 0
        for s0 in rng.permutation(starts):  # chunks instead of one shuffle: all pairs of an epoch would not fit in RAM
            s1 = min(s0 + a.chunk_users, n_users)
            p = make_pairs(v[offs[s0]:offs[s1]], offs[s0:s1 + 1] - offs[s0], a.window, keep, rng)
            p = p[:, rng.permutation(p.shape[1])]
            for g in opt.param_groups:
                g["lr"] = a.lr * max(0.05, 1 - done / total_chunks)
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
            done += 1
            if done % 5 == 0:
                print(f"chunk {done}/{total_chunks}: pairs {seen}, loss {total / seen:.4f}, {time.time() - t0:.0f}s", flush=True)
        print(f"epoch {ep + 1}/{a.epochs}: pairs {seen}, loss {total / seen:.4f}, {time.time() - t0:.0f}s", flush=True)
    return inp.weight.detach().cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--sources", nargs="+", default=["train"])
    ap.add_argument("--dim", type=int, default=48)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--neg", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--chunk-users", type=int, default=100_000)
    ap.add_argument("--max-vocab", type=int, default=3_000_000)
    ap.add_argument("--batch", type=int, default=1 << 16)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--subsample", type=float, default=1e-5)
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--top", type=int, default=64, help="newest history events a candidate is compared with")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    t0 = time.time()
    out_dir = WORK_DIR / "item2vec"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw, offs = sequences(a.sources, out_dir / f"seq_{'_'.join(a.sources)}.npz")
    print(f"{len(offs) - 1} users, {len(raw)} events, {time.time() - t0:.0f}s", flush=True)

    target = [pl.read_parquet(f, columns=["item_id", "history__item_id"]) for f in part_files(a.split)]
    cand = np.unique(np.concatenate([flat_list(d["item_id"])[0] for d in target]))
    hist = np.unique(np.concatenate([flat_list(d["history__item_id"])[0] for d in target]))
    del target
    size = int(max(raw.max(), cand.max(), hist.max())) + 1
    cnt = np.bincount(raw, minlength=size)
    print(f"items: {(cnt > 0).sum()} in sources; val candidates {len(cand)}, of them in sources {(cnt[cand] > 0).mean():.3f}, "
          f"with min count {(cnt[cand] >= a.min_count).mean():.3f}", flush=True)
    # the items of the target split first, then the most frequent ones; the tables and Adam states must fit in VRAM
    score = cnt.astype(np.float64)
    score[np.r_[cand, hist]] += 1e12
    score[(cnt < a.min_count) | (np.arange(size) == 0)] = 0
    top = np.argpartition(-score, min(a.max_vocab, size - 1))[:a.max_vocab]
    kept = np.sort(top[score[top] > 0])
    lut = np.full(size, -1, dtype=np.int32)
    lut[kept] = np.arange(len(kept), dtype=np.int32)
    v = lut[raw]
    print(f"vocabulary {len(kept)}, events kept {(v >= 0).mean():.3f}, {time.time() - t0:.0f}s", flush=True)
    del raw, cnt, score, top, lut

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
    pl.concat(rows).write_parquet(out_dir / f"{a.split}.parquet")
    print(f"candidates with a vector {seen_c / total_c:.3f}; saved, {time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
