"""Who clicks this item: item and category profiles built from the user embeddings of earlier train feeds.

An item profile is the mean embedding of the users who clicked it, minus the mean of the users it was shown to. The
models see the item and user embeddings, but cannot remember this per item. Train only, like avito.item_recent; see
there for --drop-last-days.

    python -m avito.item_profile --split val
    python -m avito.item_profile --split val --drop-last-days 5 --name val_gap
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import argparse
import time

import numpy as np
import polars as pl

from avito.data import WORK_DIR, flat_list, part_files

DIM = 128
SHRINK = 10.0  # clicks at which an item profile gets half of its weight


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def add_rows(tot: np.ndarray, idx: np.ndarray, vec: np.ndarray) -> None:
    for j in range(DIM):
        tot[:, j] += np.bincount(idx, weights=vec[:, j], minlength=len(tot)).astype(np.float32)


def profile_score(u: np.ndarray, clicks: np.ndarray, shows: np.ndarray, n_clicks: np.ndarray, n_shows: np.ndarray) -> np.ndarray:
    """Dot of a centered user with (clicker mean - shown mean), shrunk towards zero for items with few clicks."""
    delta = clicks / np.maximum(n_clicks[:, None], 1) - shows / np.maximum(n_shows[:, None], 1)
    return (u * delta).sum(1) * (n_clicks / (n_clicks + SHRINK)) * (n_clicks > 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--name", default=None)
    ap.add_argument("--step", type=int, default=1, help="use every n-th train part")
    ap.add_argument("--drop-last-days", type=int, default=0)
    a = ap.parse_args()

    meta = ["feed_id", "user_id", "timestamp", "item_id", "category_id", "user_embedding"]
    has_target = a.split == "val"
    frames = [pl.read_parquet(f, columns=meta + (["target"] if has_target else [])) for f in part_files(a.split)]
    feeds = pl.concat(frames)
    users = unit(np.stack(feeds["user_embedding"].to_list()).astype(np.float32))
    feed_row = np.repeat(np.arange(feeds.height), feeds["item_id"].list.len().to_numpy())
    va = feeds.drop("user_embedding").explode("item_id", "category_id", *(["target"] if has_target else []))
    ids = va["item_id"].unique().sort().to_numpy()
    lut = np.full(int(ids.max()) + 2, -1, np.int32)
    lut[ids] = np.arange(len(ids), dtype=np.int32)

    files = part_files("train")[:: a.step]
    t0 = time.time()
    days = np.concatenate([pl.read_parquet(f, columns=["timestamp"])["timestamp"].to_numpy() // 86400 for f in files])
    cutoff = int(days.max()) - a.drop_last_days

    n = len(ids)
    i_cl, i_sh = np.zeros((n, DIM), np.float32), np.zeros((n, DIM), np.float32)
    i_ncl, i_nsh = np.zeros(n), np.zeros(n)
    c_cl, c_sh = np.zeros((256, DIM), np.float64), np.zeros((256, DIM), np.float64)
    c_ncl, c_nsh = np.zeros(256), np.zeros(256)
    glob, n_glob = np.zeros(DIM), 0

    for k, f in enumerate(files):
        df = pl.read_parquet(f, columns=["timestamp", "item_id", "category_id", "target", "user_embedding"])
        df = df.filter(pl.col("timestamp") // 86400 <= cutoff)
        if not df.height:
            continue
        u = unit(flat_list(df["user_embedding"])[0].reshape(-1, DIM).astype(np.float32))
        glob += u.sum(0)
        n_glob += len(u)
        iv, off = flat_list(df["item_id"])
        row = np.repeat(np.arange(df.height), np.diff(off))
        tv = flat_list(df["target"])[0] > 0
        cv = flat_list(df["category_id"])[0].astype(np.int64) + 128
        for j in range(DIM):  # both sums per category, weighted by shows of this feed in the category
            c_sh[:, j] += np.bincount(cv, weights=u[row, j], minlength=256)
            c_cl[:, j] += np.bincount(cv[tv], weights=u[row[tv], j], minlength=256)
        c_nsh += np.bincount(cv, minlength=256)
        c_ncl += np.bincount(cv[tv], minlength=256)
        ok = iv < len(lut)
        idx = np.where(ok, lut[np.where(ok, iv, 0)], -1)
        q = idx >= 0
        add_rows(i_sh, idx[q], u[row[q]])
        i_nsh += np.bincount(idx[q], minlength=n)
        q &= tv
        add_rows(i_cl, idx[q], u[row[q]])
        i_ncl += np.bincount(idx[q], minlength=n)
        if k % 64 == 0:
            print(f"{k}/{len(files)} {time.time() - t0:.0f}s", flush=True)

    mean = glob / max(n_glob, 1)
    u = users[feed_row] - mean.astype(np.float32)
    item = lut[va["item_id"].to_numpy()]
    cat = va["category_id"].to_numpy().astype(np.int64) + 128
    p_item = profile_score(u, i_cl[item], i_sh[item], i_ncl[item], i_nsh[item])
    p_cat = profile_score(u, c_cl[cat], c_sh[cat], c_ncl[cat], c_nsh[cat])
    feats = {"p_item": p_item, "p_cat": p_cat, "p_item_rel": p_item - p_cat * (p_item != 0), "p_clicks": np.log1p(i_ncl[item])}
    print(f"candidates with clicks in train: {float((i_ncl[item] > 0).mean()):.3f}", flush=True)
    keys = ["feed_id", "item_id", "user_id", "timestamp"] + (["target"] if has_target else [])
    res = va.select(keys).with_columns(*[pl.Series(k, v.astype(np.float32)) for k, v in feats.items()])
    out = WORK_DIR / "item_recent"
    out.mkdir(parents=True, exist_ok=True)
    res.write_parquet(out / f"{a.name or 'profile_' + a.split}.parquet")
    print(res.shape, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
