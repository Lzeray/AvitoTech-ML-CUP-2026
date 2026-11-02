"""Candidate-level features (v1): raw f1–f5, user/item embedding sims, history sims, category-history stats,
in-feed context and in-feed ranks.

Usage (one output parquet per input part, parallel over parts):
    python -m avito.features --split val --workers 8
    python -m avito.features --split train --max-parts 64 --workers 8
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa

from avito.data import WORK_DIR, item_embeddings, part_files

N_EVENT_TYPES = 10          # history__event_type codes 1..10 (0 = unknown)
SOURCE_GROUPS = (0, 1, 2, 3)  # frequent event sources; the rest -> "other"
DECAY = 0.95
RANK_COLS = ["f1", "f2", "f3", "f4", "f5", "u_cos", "u_dot", "s_max", "s_mean", "s_top5", "s_decay",
             "s_last1", "s_max10", "cat_cnt", "cat_first", "c_central"]

_EMB: np.memmap | None = None


def _flat(s: pl.Series) -> tuple[np.ndarray, np.ndarray]:
    """List column -> (flat values, offsets) without polars' null-on-empty explode semantics."""
    arr = s.to_arrow()
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    lengths = arr.value_lengths().fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    values = arr.flatten().to_numpy(zero_copy_only=False)
    return values, offsets


def _lookup(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Embedding rows for indices (-1 = missing) -> (L2-normalized float32 [n,128], missing mask)."""
    missing = idx < 0
    vec = np.asarray(_EMB[np.maximum(idx, 0)], dtype=np.float32)
    vec[missing] = 0.0
    norm = np.linalg.norm(vec, axis=1, keepdims=True)
    np.divide(vec, norm, out=vec, where=norm > 0)
    return vec, missing | (norm[:, 0] == 0)


def feed_features(df: pl.DataFrame) -> pl.DataFrame:
    n_feeds = df.height
    c_item, c_off = _flat(df["item_id"])
    c_cat, _ = _flat(df["category_id"])
    c_emb_idx, _ = _flat(df["item_id__embedding_idx"])
    h_cat, h_off = _flat(df["history__category_id"])
    h_type, _ = _flat(df["history__event_type"])
    h_src, _ = _flat(df["history__event_source"])
    h_emb_idx, _ = _flat(df["history__item_id__embedding_idx"])
    users = np.asarray(_flat(df["user_embedding"])[0], dtype=np.float32).reshape(n_feeds, 128)
    unorm = np.linalg.norm(users, axis=1, keepdims=True)
    users_n = np.divide(users, unorm, out=np.zeros_like(users), where=unorm > 0)

    n = len(c_item)
    out: dict[str, np.ndarray] = {}
    names_f = ["u_dot", "u_cos", "s_max", "s_mean", "s_top5", "s_last1", "s_max10", "s_max50", "s_decay",
               "s_argmax", "c_central", "c_maxsim", "cat_cnt", "cat_cnt20", "cat_share", "cat_first",
               "feed_cat_cnt", "n_cand", "hist_len"]
    names_f += [f"s_type{t}" for t in range(1, N_EVENT_TYPES + 1)]
    names_f += [f"s_src{g}" for g in SOURCE_GROUPS] + ["s_src_other"]
    names_f += [f"cat_type{t}" for t in range(1, N_EVENT_TYPES + 1)]
    for k in names_f:
        out[k] = np.full(n, np.nan, dtype=np.float32)
    out["emb_missing"] = np.zeros(n, dtype=np.float32)

    c_vec_all, c_miss_all = _lookup(c_emb_idx.astype(np.int64))
    out["emb_missing"][:] = c_miss_all
    h_vec_all, h_miss_all = _lookup(h_emb_idx.astype(np.int64))
    c_cat16 = c_cat.astype(np.int16) + 128
    h_cat16 = h_cat.astype(np.int16) + 128
    h_type = h_type.astype(np.int64)
    h_src = h_src.astype(np.int64)

    for i in range(n_feeds):
        cs, ce = c_off[i], c_off[i + 1]
        hs, he = h_off[i], h_off[i + 1]
        m, hl = ce - cs, he - hs
        rows = slice(cs, ce)
        cv = c_vec_all[cs:ce]
        cmiss = c_miss_all[cs:ce]
        cc = c_cat16[cs:ce]
        out["n_cand"][rows] = m
        out["hist_len"][rows] = hl

        # user embedding
        raw_c = cv  # normalized; dot on raw int8 scale is proportional per item norm, keep both
        out["u_cos"][rows] = np.where(cmiss, np.nan, raw_c @ users_n[i])
        out["u_dot"][rows] = np.where(cmiss, np.nan, (raw_c @ users[i]) / 128.0)

        # candidate-candidate context
        if m > 1:
            cc_sim = cv @ cv.T
            np.fill_diagonal(cc_sim, np.nan)
            valid = ~cmiss
            cc_sim[:, ~valid] = np.nan
            with np.errstate(all="ignore"):
                out["c_central"][rows] = np.where(cmiss, np.nan, np.nanmean(cc_sim, axis=1))
                out["c_maxsim"][rows] = np.where(cmiss, np.nan, np.nanmax(np.nan_to_num(cc_sim, nan=-2.0), axis=1))

        # in-feed category counts
        _, inv, cnt = np.unique(cc, return_inverse=True, return_counts=True)
        out["feed_cat_cnt"][rows] = cnt[inv]

        if hl == 0:
            continue
        hc = h_cat16[hs:he]
        ht = h_type[hs:he]
        hsrc = h_src[hs:he]

        # category history stats (history is ordered newest -> oldest)
        cat_cnt = np.bincount(hc, minlength=256)
        cat_cnt20 = np.bincount(hc[:20], minlength=256)
        first = np.full(256, 999.0, dtype=np.float32)
        first[hc[::-1]] = np.arange(hl - 1, -1, -1, dtype=np.float32)
        tab = np.zeros((256, N_EVENT_TYPES + 1), dtype=np.float32)
        np.add.at(tab, (hc, np.clip(ht, 0, N_EVENT_TYPES)), 1.0)
        out["cat_cnt"][rows] = cat_cnt[cc]
        out["cat_cnt20"][rows] = cat_cnt20[cc]
        out["cat_share"][rows] = cat_cnt[cc] / hl
        out["cat_first"][rows] = first[cc]
        for t in range(1, N_EVENT_TYPES + 1):
            out[f"cat_type{t}"][rows] = tab[cc, t]

        # history embedding sims
        hmiss = h_miss_all[hs:he]
        hv_idx = np.flatnonzero(~hmiss)
        if len(hv_idx) == 0:
            continue
        hv = h_vec_all[hs:he][hv_idx]
        S = cv @ hv.T                                   # [m, hv]
        S[cmiss] = np.nan
        out["s_max"][rows] = S.max(axis=1)
        out["s_mean"][rows] = S.mean(axis=1)
        k = min(5, S.shape[1])
        out["s_top5"][rows] = np.partition(S, -k, axis=1)[:, -k:].mean(axis=1) if not cmiss.all() else np.nan
        out["s_last1"][rows] = S[:, 0]
        out["s_argmax"][rows] = np.where(cmiss, np.nan, hv_idx[np.argmax(np.nan_to_num(S, nan=-2), axis=1)])
        w = DECAY ** hv_idx.astype(np.float32)
        out["s_decay"][rows] = (S @ w) / w.sum()
        sel10 = hv_idx < 10
        if sel10.any():
            out["s_max10"][rows] = S[:, sel10].max(axis=1)
        sel50 = hv_idx < 50
        if sel50.any():
            out["s_max50"][rows] = S[:, sel50].max(axis=1)
        ht_v = ht[hv_idx]
        for t in range(1, N_EVENT_TYPES + 1):
            sel = ht_v == t
            if sel.any():
                out[f"s_type{t}"][rows] = S[:, sel].max(axis=1)
        hs_v = hsrc[hv_idx]
        other = np.ones(len(hv_idx), dtype=bool)
        for g in SOURCE_GROUPS:
            sel = hs_v == g
            other &= ~sel
            if sel.any():
                out[f"s_src{g}"][rows] = S[:, sel].max(axis=1)
        if other.any():
            out["s_src_other"][rows] = S[:, other].max(axis=1)

    feed_id = np.repeat(df["feed_id"].to_numpy(), np.diff(c_off))
    base = {
        "feed_id": feed_id.astype(np.int32),
        "item_id": c_item.astype(np.int32),
        "user_id": np.repeat(df["user_id"].to_numpy(), np.diff(c_off)).astype(np.int32),
        "timestamp": np.repeat(df["timestamp"].to_numpy(), np.diff(c_off)).astype(np.int32),
        "category_id": c_cat.astype(np.int16),
    }
    for f in ("f1", "f2", "f3", "f4", "f5"):
        base[f] = _flat(df[f])[0].astype(np.float32)
    if "target" in df.columns:
        base["target"] = _flat(df["target"])[0].astype(np.int8)
    if "pos" in df.columns:
        pos = df["pos"].to_arrow()
        if isinstance(pos, pa.ChunkedArray):
            pos = pos.combine_chunks()
        base["pos"] = pos.flatten().to_numpy(zero_copy_only=False).astype(np.float32)  # nulls -> nan
    res = pl.DataFrame({**base, **out})
    res = res.with_columns(cat_share_feed=pl.col("feed_cat_cnt") / pl.col("n_cand"))
    # NaN -> null so that missing values neither get the top rank nor poison the feed mean
    res = res.with_columns([
        pl.col(c).fill_nan(None).rank(method="average").over("feed_id").truediv(pl.col("n_cand"))
        .cast(pl.Float32).alias(f"r_{c}")
        for c in RANK_COLS
    ] + [
        (pl.col(c) - pl.col(c).fill_nan(None).mean().over("feed_id")).cast(pl.Float32).alias(f"d_{c}")
        for c in ("u_cos", "s_max", "s_top5", "s_decay", "f1", "f3")
    ])
    return res


def _init(split: str) -> None:
    global _EMB
    _EMB = item_embeddings(split)


def _process(args: tuple[str, Path, Path]) -> tuple[str, int, float]:
    split, src, dst = args
    t0 = time.time()
    if dst.exists():
        return dst.name, -1, 0.0
    df = pl.read_parquet(src)
    feats = feed_features(df)
    tmp = dst.with_suffix(".tmp")
    feats.write_parquet(tmp, compression="zstd")
    tmp.rename(dst)
    return dst.name, feats.height, time.time() - t0


def build(split: str, max_parts: int = 0, workers: int = 8) -> Path:
    files = part_files(split)
    if max_parts:
        files = files[:max_parts]
    out_dir = WORK_DIR / "features_v1" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(split, f, out_dir / f"{f.name.split('-')[1]}.parquet") for f in files]
    t0 = time.time()
    with Pool(workers, initializer=_init, initargs=(split,)) as pool:
        for k, (name, rows, dt) in enumerate(pool.imap_unordered(_process, jobs), 1):
            print(f"[{split}] {k}/{len(jobs)} {name} rows={rows} {dt:.1f}s (elapsed {time.time() - t0:.0f}s)", flush=True)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "test"], required=True)
    ap.add_argument("--max-parts", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    build(a.split, a.max_parts, a.workers)


if __name__ == "__main__":
    main()
