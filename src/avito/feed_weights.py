"""Importance weights for train feeds, so that the train stream looks like val (randomized, like test).

A LightGBM classifier tells val feeds from train feeds by order-free feed-level features. The weight of a train feed is
the odds p(val) / p(train), normalized to mean 1 and clipped. Day of week is left out on purpose: val and test fall on
different days, so matching val there would not move train towards test.

    python -m avito.feed_weights --sample 300000 --procs 6 [--no-npos]
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np
import polars as pl

from avito.data import WORK_DIR, part_files

FEATS = ["n_c", "n_pos", "hist_len", "hour", "n_cat", "f1", "f2", "f3", "f4", "f5"]


def feed_features(path: str) -> pl.DataFrame:
    df = pl.read_parquet(path, columns=["feed_id", "timestamp", "category_id", "target", "history__item_id",
                                        "f1", "f2", "f3", "f4", "f5"])
    return df.select(
        "feed_id",
        pl.col("category_id").list.len().alias("n_c"),
        pl.col("target").list.sum().cast(pl.Int32).alias("n_pos"),
        pl.col("history__item_id").list.len().alias("hist_len"),
        ((pl.col("timestamp") % 86400) // 3600).alias("hour"),
        pl.col("category_id").list.n_unique().alias("n_cat"),
        *[pl.col(c).list.mean().alias(c) for c in ("f1", "f2", "f3", "f4", "f5")],
    )


def auc(y: np.ndarray, p: np.ndarray) -> float:
    r = np.argsort(np.argsort(p)) + 1
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=300000, help="train feeds for the classifier")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--no-npos", action="store_true", help="leave the positive count out of the classifier")
    ap.add_argument("--name", default="train")
    a = ap.parse_args()
    feats = [f for f in FEATS if not (a.no_npos and f == "n_pos")]

    with ProcessPoolExecutor(a.procs, mp_context=mp.get_context("spawn")) as ex:
        va = pl.concat(list(ex.map(feed_features, [str(f) for f in part_files("val")])))
        tr = pl.concat(list(ex.map(feed_features, [str(f) for f in part_files("train")])))
    print(f"feeds: train {tr.height}, val {va.height}", flush=True)

    rng = np.random.default_rng(0)
    smp = tr[np.sort(rng.choice(tr.height, min(a.sample, tr.height), replace=False))]
    x = np.concatenate([smp.select(feats).to_numpy(), va.select(feats).to_numpy()]).astype(np.float32)
    y = np.concatenate([np.zeros(smp.height), np.ones(va.height)])
    fold = rng.integers(0, 2, len(y))
    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 200,
              "feature_fraction": 0.9, "verbose": -1, "seed": 0}
    p_oof = np.zeros(len(y))
    for k in (0, 1):  # two-fold check of how separable the splits are
        m = lgb.train(params, lgb.Dataset(x[fold != k], y[fold != k]), num_boost_round=300)
        p_oof[fold == k] = m.predict(x[fold == k])
    print(f"classifier AUC train vs val (2-fold): {auc(y, p_oof):.4f}", flush=True)
    m = lgb.train(params, lgb.Dataset(x, y), num_boost_round=300)
    imp = dict(zip(feats, m.feature_importance("gain").round(0).tolist()))
    print("gain", json.dumps(imp), flush=True)

    p = m.predict(tr.select(feats).to_numpy().astype(np.float32))
    w = p / np.maximum(1 - p, 1e-6)
    w = w / w.mean()
    w = np.clip(w, 1 / a.clip, a.clip)
    w = w / w.mean()
    ess = w.sum() ** 2 / (w ** 2).sum() / len(w)
    print(f"weights: min {w.min():.3f} p10 {np.quantile(w, .1):.3f} median {np.median(w):.3f} p90 {np.quantile(w, .9):.3f} "
          f"max {w.max():.3f}, effective sample share {ess:.3f}", flush=True)
    tw = tr.with_columns(w=pl.Series(w.astype(np.float32)))
    for c in ("n_pos", "n_c"):
        b = (pl.col(c).clip(0, 5) if c == "n_pos" else (pl.col(c) // 50 * 50).clip(0, 300)).alias("b")
        s = (tw.group_by(b).agg(pl.len().alias("n"), pl.col("w").sum().alias("sw")).sort("b")
             .with_columns((pl.col("n") / pl.col("n").sum()).alias("train"), (pl.col("sw") / pl.col("sw").sum()).alias("weighted")))
        v = va.group_by(b).agg(pl.len().alias("nv")).with_columns((pl.col("nv") / pl.col("nv").sum()).alias("val"))
        print(c, s.join(v, on="b", how="left").select("b", "train", "weighted", "val").to_dicts(), flush=True)

    out = WORK_DIR / "feed_weights"
    out.mkdir(parents=True, exist_ok=True)
    tw.select("feed_id", "w").write_parquet(out / f"{a.name}.parquet")
    print(f"saved {out / (a.name + '.parquet')}", flush=True)


if __name__ == "__main__":
    main()
