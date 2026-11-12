"""Causal label statistics of the candidate item as neural-network inputs (sidecars like avito.diffusion).

Diffusion over histories gave +0.0035 as a network input against +0.0009 as a blend term; item statistics from train
labels were only ever tried as a correction on top of a blend (docs/EXPERIMENTS.md, 2026-11-02..04). Here, per
candidate: how often the item was shown before (ls_shows), clicked (ls_clicks), and clicked against the clicks expected
at its positions (ls_ratio = (clicks + K) / (expected + K), shrunk to 1). Expected clicks of a train impression = the
train click rate at its position; of a val impression (random order) = the val click rate.

Cutoffs as in avito.diffusion: train feeds of day d use impressions of days before d - GAP_DAYS (their own labels and
the future never enter), val uses all of train, test uses train and val. No time windows (a window before test would
hold only the small val split).

    python -m avito.item_label_stats --split val      # then train, test
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "8")

import argparse
import time

import numpy as np
import polars as pl

from avito.data import WORK_DIR, flat_list, part_files
from avito.diffusion import DAY, GAP_DAYS, MSK
from avito.metric import ndcg

FEATS_L = ["ls_shows", "ls_clicks", "ls_ratio"]
K = 2.0


def daily(split: str, ctr_pos: np.ndarray | None, val_ctr: float | None) -> pl.DataFrame:
    """(item, day) -> shows, clicks, expected clicks of the split's impressions."""
    out = []
    for f in part_files(split):
        cols = ["timestamp", "item_id", "target"] + (["pos"] if split == "train" else [])
        d = pl.read_parquet(f, columns=cols).explode([c for c in cols if c != "timestamp"])
        d = d.with_columns(((pl.col("timestamp") + MSK) // DAY).alias("day"))
        if split == "train":
            d = d.with_columns(pl.Series("exp", ctr_pos[np.clip(d["pos"].fill_null(299).to_numpy(), 0, 299)]))
        else:
            d = d.with_columns(pl.lit(val_ctr).alias("exp"))
        out.append(d.group_by("item_id", "day").agg(pl.len().cast(pl.Int32).alias("shows"),
                                                    pl.col("target").sum().cast(pl.Int32).alias("clicks"),
                                                    pl.col("exp").sum().cast(pl.Float32)).with_columns(pl.col("day").cast(pl.Int16)))
    # ~200M (item, day) rows for train: merge in item buckets so that one group-by never holds them all
    e = pl.concat(out)
    del out
    res = []
    for b in range(8):
        res.append(e.filter(pl.col("item_id") % 8 == b).group_by("item_id", "day")
                   .agg(pl.col("shows").sum(), pl.col("clicks").sum(), pl.col("exp").sum()))
    return pl.concat(res)


def position_ctr() -> np.ndarray:
    parts = []
    for f in part_files("train")[::8]:
        d = pl.read_parquet(f, columns=["pos", "target"]).explode("pos", "target")
        parts.append(d.group_by("pos").agg(pl.col("target").sum().alias("c"), pl.len().alias("n")))
    t = pl.concat(parts).group_by("pos").agg(pl.col("c").sum(), pl.col("n").sum()).sort("pos")
    ctr = np.zeros(300)
    p = t["pos"].to_numpy()
    ok = (p >= 0) & (p < 300)
    ctr[p[ok]] = (t["c"].to_numpy() / t["n"].to_numpy())[ok]
    return ctr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    t0 = time.time()
    ctr_pos = position_ctr()
    print(f"position CTR: pos0 {ctr_pos[0]:.4f}, pos10 {ctr_pos[10]:.4f}, pos100 {ctr_pos[100]:.4f}", flush=True)
    stats = daily("train", ctr_pos, None)
    if a.split == "test":
        vt = pl.concat([pl.read_parquet(f, columns=["target"]).explode("target") for f in part_files("val")])["target"].mean()
        stats = pl.concat([stats, daily("val", None, float(vt))])
    print(f"daily stats {stats.height} rows, {time.time() - t0:.0f}s", flush=True)
    files = part_files(a.split)
    dfs = [pl.read_parquet(f, columns=["feed_id", "timestamp", "item_id"]) for f in files]
    keep = ["feed_id"] if a.split != "train" else []  # train: only what the joins need (246M rows)
    cand = pl.concat([d.select(*keep, ((pl.col("timestamp") + MSK) // DAY).cast(pl.Int32).alias("day"), "item_id") for d in dfs]) \
        .explode("item_id").with_row_index("row")
    res = []
    if a.split == "train":
        for dd in cand["day"].unique().sort().to_list():
            cutoff_day = dd - GAP_DAYS  # days strictly before dd - GAP_DAYS
            agg = stats.filter(pl.col("day") < cutoff_day).group_by("item_id").agg(pl.col("shows").sum(), pl.col("clicks").sum(), pl.col("exp").sum())
            res.append(cand.filter(pl.col("day") == dd).select("row", "item_id").join(agg, on="item_id", how="left"))
            print(f"  day {np.datetime64(int(dd), 'D')}: items with stats {agg.height}", flush=True)
    else:
        agg = stats.group_by("item_id").agg(pl.col("shows").sum(), pl.col("clicks").sum(), pl.col("exp").sum())
        res.append(cand.select("row", "item_id").join(agg, on="item_id", how="left"))
    n_cand = cand.height
    if a.split == "train":
        del cand
    r = pl.concat(res).sort("row").fill_null(0)
    del res
    assert r.height == n_cand
    shows, clicks, exp = (r[c].to_numpy().astype(np.float32) for c in ("shows", "clicks", "exp"))
    del r
    out = {"ls_shows": shows, "ls_clicks": clicks, "ls_ratio": ((clicks + K) / (exp + K)).astype(np.float32)}
    # sidecars, one row per feed in the order of the part
    _, c_off = flat_list(pl.concat([d["item_id"] for d in dfs]))
    d_out = WORK_DIR / "itemstats" / a.split
    d_out.mkdir(parents=True, exist_ok=True)
    start = 0
    for f, df in zip(files, dfs):
        n = df.height
        o = c_off[start:start + n + 1]
        cols = {k: pl.Series(k, np.split(out[k][o[0]:o[-1]], o[1:-1] - o[0]), dtype=pl.List(pl.Float32)) for k in FEATS_L}
        pl.DataFrame({"feed_id": df["feed_id"], **cols}).write_parquet(d_out / (f.name.split(".")[0] + ".parquet"))
        start += n
    print(f"sidecars written; shown before: {(shows > 0).mean():.3f}, clicked before: {(clicks > 0).mean():.3f}, "
          f"{time.time() - t0:.0f}s", flush=True)
    if a.split in ("val", "test"):
        flat = cand.select("feed_id", "item_id").with_columns(**{k: pl.Series(v) for k, v in out.items()})
        flat.write_parquet(WORK_DIR / "covis" / f"{a.split}_itemstats.parquet")
        if a.split == "val":
            t = pl.concat([pl.read_parquet(f, columns=["feed_id", "item_id", "target"]).explode("item_id", "target") for f in files])
            d = flat.join(t, on=["feed_id", "item_id"]).sort("feed_id", maintain_order=True)
            fid, y = d["feed_id"].to_numpy(), d["target"].to_numpy()
            jit = 1e-7 * np.random.default_rng(0).random(d.height)
            for k in FEATS_L:
                x = np.log1p(d[k].to_numpy().astype(np.float64))
                print(f"single {k:9s} NDCG {ndcg(fid, x + jit, y):.5f}  reversed {ndcg(fid, -x + jit, y):.5f}", flush=True)
    print(f"DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
