"""Weighted sum of within-feed z-scores of runs and covis features, with explicit weights. Val score, then submission.

    python -m avito.blend_z --runs nn_v1_ft1=1 cb_v1=0.1 --covis cv_log=0.05 pos_log=0.05 --name ft_cb_covis [--save]
"""

from __future__ import annotations

import argparse

import numpy as np
import polars as pl

from avito.data import WORK_DIR, part_files
from avito.metric import ndcg
from avito.splits import half_a
from avito.submission import save

KEYS = ["feed_id", "item_id"]


def parse(items: list[str]) -> dict[str, float]:
    return {k: float(v) for k, v in (x.split("=") for x in items)}


def z(col: str) -> pl.Expr:
    return (pl.col(col) - pl.col(col).mean().over("feed_id")) / (pl.col(col).std().over("feed_id") + 1e-9)


def zmean(dfs: list[pl.DataFrame]) -> pl.DataFrame:
    """Mean of within-feed z-scores of several predictions covering the same (feed_id, item_id) pairs."""
    zs = [df.select(*KEYS, z("score").alias("score")) for df in dfs]
    return (pl.concat(zs).group_by(KEYS).agg(pl.col("score").mean())
            .select(*KEYS, pl.col("score").cast(pl.Float32)))


def combine(base: pl.DataFrame, runs: dict[str, float], covis: dict[str, float], fname: str, covis_file: str) -> pl.DataFrame:
    df = base
    for r in runs:
        p = pl.read_parquet(WORK_DIR.parent / "runs" / r / fname).select(*KEYS, pl.col("score").alias(r))
        df = df.join(p, on=KEYS, how="left", validate="1:1")
    if covis:
        c = pl.read_parquet(WORK_DIR / "covis" / covis_file).select(*KEYS, *covis)
        df = df.join(c, on=KEYS, how="left", validate="1:1")
    weights = {**runs, **covis}
    if df.select(pl.col(*weights).null_count()).sum_horizontal().item():
        raise ValueError(f"missing scores in {fname}: inputs do not cover all pairs")
    s = sum(w * df.select(z(c).cast(pl.Float64)).to_series().to_numpy() for c, w in weights.items())
    return df.with_columns(score=pl.Series(s))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run=weight")
    ap.add_argument("--covis", nargs="*", default=[], help="feature=weight")
    ap.add_argument("--covis-val", default="val_all_w5.parquet")
    ap.add_argument("--covis-test", default="test_all_w5.parquet")
    ap.add_argument("--name", required=True)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    runs, covis = parse(a.runs), parse(a.covis)
    runs_dir = WORK_DIR.parent / "runs"

    first = next(iter(runs))
    val = pl.read_parquet(runs_dir / first / "oof_val.parquet").select(*KEYS, "target")
    v = combine(val, runs, covis, "oof_val.parquet", a.covis_val)
    f, y = v["feed_id"].to_numpy(), v["target"].to_numpy()
    fu = pl.concat([pl.read_parquet(p, columns=["feed_id", "user_id"]) for p in part_files("val")]).sort("feed_id")
    fids = fu["feed_id"].to_numpy()
    half = half_a(fu["user_id"].to_numpy()[np.searchsorted(fids, f)])
    s = v["score"].to_numpy()
    print(f"val NDCG {ndcg(f, s, y):.5f} (A {ndcg(f[half], s[half], y[half]):.5f}, B {ndcg(f[~half], s[~half], y[~half]):.5f})")
    print("inputs alone:", {r: round(ndcg(f, v[r].to_numpy().astype(np.float64), y), 5) for r in runs})

    if a.save:
        test = pl.read_parquet(runs_dir / first / "pred_test.parquet").select(*KEYS)
        t = combine(test, runs, covis, "pred_test.parquet", a.covis_test)
        save(t.select(*KEYS, "score"), a.name)


if __name__ == "__main__":
    main()
