"""leaky_* features: how often a candidate was shown in EARLIER feeds of the same split, from impressions only.

No labels are read and only feeds with a smaller timestamp count, so nothing comes from the future of a feed. They do
use the impressions of the target split itself (val for val, test for test), which CLAUDE.md marks as `leaky_*`: keep
them out of a submission unless that was decided (approved by the user on 2026-11-07, causal only).

Counts depend on how densely the split was sampled (test has more feeds per hour than val), so besides raw counts there
are shares of all impressions in the same window and ranks within the feed.

    python -m avito.split_shows --split val
    python -m avito.split_shows --split test

Output: WORK_DIR/item_recent/leaky_shows_<split>.parquet (feed_id, item_id, user_id, target, p_* features), the format
avito.residual reads (`--feats leaky_shows_val --sets shows=p_`).
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "8")

import argparse

import numpy as np
import polars as pl

from avito.data import WORK_DIR, part_files

WINDOWS = {"1h": 3600, "6h": 6 * 3600, "24h": 24 * 3600}


def earlier_count(key: np.ndarray, t: np.ndarray, width: int | None) -> np.ndarray:
    """For each row: rows with the same key and time in [t - width, t) (width None: all earlier)."""
    span = int(t.max() - t.min()) + 2
    k = key.astype(np.int64) * span + (t - t.min()).astype(np.int64)
    s = np.sort(k)
    right = np.searchsorted(s, k, "left")
    base = key.astype(np.int64) * span
    lo = base if width is None else np.maximum(k - width, base)  # never reach into the previous key
    return right - np.searchsorted(s, lo, "left")


def first_seen(key: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Time of the first row with the same key strictly before t; NaN when there is none."""
    o = np.lexsort((t, key))
    ks, ts = key[o], t[o]
    start = np.r_[True, ks[1:] != ks[:-1]]
    first = np.maximum.accumulate(np.where(start, np.arange(len(ks)), 0))
    f = ts[first].astype(np.float64)
    f[ts[first] >= ts] = np.nan  # the first sighting itself (or a tie with it) has no earlier one
    out = np.empty(len(key))
    out[o] = f
    return out


def build(split: str) -> pl.DataFrame:
    cols = ["feed_id", "timestamp", "user_id", "item_id"] + (["target"] if split != "test" else [])
    df = pl.concat([pl.read_parquet(f, columns=cols) for f in part_files(split)])
    if "target" not in df.columns:
        df = df.with_columns(target=pl.col("item_id").list.eval(pl.element() * 0).cast(pl.List(pl.Int8)))
    x = df.explode("item_id", "target").sort("feed_id", maintain_order=True)
    t = x["timestamp"].to_numpy().astype(np.int64)
    item = x["item_id"].to_numpy().astype(np.int64)
    user = x["user_id"].to_numpy().astype(np.int64)
    ui = pl.DataFrame({"u": user, "i": item}).select(pl.struct("u", "i").rank("dense")).to_series().to_numpy()
    zero = np.zeros(len(t), np.int64)

    f: dict[str, np.ndarray] = {}
    tot24 = earlier_count(zero, t, WINDOWS["24h"]).astype(np.float64)
    for nm, w in WINDOWS.items():
        f[f"p_n{nm}"] = earlier_count(item, t, w).astype(np.float32)
    f["p_nall"] = earlier_count(item, t, None).astype(np.float32)
    f["p_share24h"] = (f["p_n24h"] / np.maximum(tot24, 1) * 1e4).astype(np.float32)
    f["p_age_h"] = ((t - first_seen(item, t)) / 3600).astype(np.float32)
    f["p_user_seen"] = earlier_count(ui, t, None).astype(np.float32)
    f["p_user_seen24h"] = earlier_count(ui, t, WINDOWS["24h"]).astype(np.float32)
    feeds = df.select("feed_id", "timestamp", "user_id").sort("feed_id")
    uf = earlier_count(feeds["user_id"].to_numpy().astype(np.int64), feeds["timestamp"].to_numpy().astype(np.int64), None)
    out = x.select("feed_id", "item_id", "user_id", "target").with_columns(**{k: pl.Series(v) for k, v in f.items()})
    out = out.join(feeds.select("feed_id", p_user_feeds=pl.Series(uf.astype(np.float32))), on="feed_id", how="left")
    out = out.with_columns(
        p_r24h=(pl.col("p_n24h").rank("average").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32),
        p_rall=(pl.col("p_nall").rank("average").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32),
        p_split_h=pl.Series(((t - t.min()) / 3600).astype(np.float32)),
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    a = ap.parse_args()
    out = build(a.split)
    path = WORK_DIR / "item_recent" / f"leaky_shows_{a.split}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(path)
    p = [c for c in out.columns if c.startswith("p_")]
    for c in p:
        v = out[c].to_numpy()
        print(f"{c:16s} mean {np.nanmean(v):9.3f} p50 {np.nanquantile(v, .5):9.3f} p90 {np.nanquantile(v, .9):9.3f} "
              f"nan {np.isnan(v).mean():.3f}", flush=True)
    if a.split == "val":
        print("CTR by earlier shows to the same user:",
              out.group_by(pl.col("p_user_seen").clip(0, 3)).agg(pl.len(), pl.col("target").mean()).sort("p_user_seen").rows(),
              flush=True)
        print("CTR by item shows in the last 24h:",
              out.group_by(pl.col("p_n24h").clip(0, 5)).agg(pl.len(), pl.col("target").mean()).sort("p_n24h").rows(),
              flush=True)
    print(f"saved {path} {out.shape}", flush=True)


if __name__ == "__main__":
    main()
