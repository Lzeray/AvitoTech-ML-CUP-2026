"""Rank-average blend of runs (per-feed percentile ranks), weights picked on val by grid, then submission.

    python -m avito.blend --runs cb_v1 lgb_val_v1 --name blend_v1 [--save]
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np
import polars as pl

from avito.data import WORK_DIR
from avito.metric import ndcg
from avito.submission import save

KEYS = ["feed_id", "item_id"]


TIE_EPS = 1e-6


def ranked(df: pl.DataFrame, name: str) -> pl.DataFrame:
    return df.select(*KEYS, (pl.col("score").rank("average").over("feed_id") /
                             pl.col("score").count().over("feed_id")).alias(name),
                     ((pl.col("score") - pl.col("score").mean().over("feed_id")) /
                      (pl.col("score").std().over("feed_id") + 1e-9)).alias(f"{name}__z"))


def blend(df: pl.DataFrame, runs: list[str], weights) -> np.ndarray:
    """Weighted rank average. Ties are scored pessimistically by the metric and equal weights create many of them,
    so the same z-score tie-breaker is applied on val and test."""
    rank = sum(w * df[r].to_numpy().astype(np.float64) for w, r in zip(weights, runs))
    z = sum(w * df[f"{r}__z"].to_numpy().astype(np.float64) for w, r in zip(weights, runs))
    return rank + TIE_EPS * z


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()

    runs_dir = WORK_DIR.parent / "runs"
    val = test = None
    for r in a.runs:
        v = ranked(pl.read_parquet(runs_dir / r / "oof_val.parquet"), r)
        t = ranked(pl.read_parquet(runs_dir / r / "pred_test.parquet"), r)
        if val is None:
            val = pl.read_parquet(runs_dir / r / "oof_val.parquet").select(*KEYS, "target").join(v, on=KEYS)
            test = t
        else:
            val = val.join(v, on=KEYS)
            test = test.join(t, on=KEYS)
    fid, tgt = val["feed_id"].to_numpy(), val["target"].to_numpy()
    for r in a.runs:
        print(f"{r:20s} val NDCG {ndcg(fid, blend(val, [r], [1.0]), tgt):.5f}")

    grid = np.round(np.arange(0, 1.01, 0.1), 2)
    best = (None, -1.0)
    for w in itertools.product(grid, repeat=len(a.runs)):
        if abs(sum(w) - 1) > 1e-9:
            continue
        sc = ndcg(fid, blend(val, a.runs, w), tgt)
        if len(a.runs) == 2:
            print(f"  weights {w}: {sc:.5f}")
        if sc > best[1]:
            best = (w, sc)
    w = best[0]
    print(f"best weights {dict(zip(a.runs, w))} val NDCG {best[1]:.5f}")

    sub = test.select(*KEYS).with_columns(score=pl.Series(blend(test, a.runs, w), dtype=pl.Float32))
    if a.save:
        save(sub, a.name)


if __name__ == "__main__":
    main()
