"""Paired comparison of runs on the same val feeds: the bootstrap goes over feeds, so shared feed noise cancels out.

Also reports slices: warm/cold candidates (seen as a candidate in train or not), number of positives, feed size.

    python -m avito.compare --base nn_v1 --runs nn_v1_ft1 cb_v1 [--half B]
"""

from __future__ import annotations

import argparse

import numpy as np
import polars as pl

from avito.data import WORK_DIR, part_files
from avito.metric import ndcg_per_feed
from avito.splits import half_a

KEYS = ["feed_id", "item_id"]


def paired(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of b - a with a 95% bootstrap interval over feeds."""
    d = b - a
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def per_feed(df: pl.DataFrame, col: str) -> np.ndarray:
    return ndcg_per_feed(df["feed_id"].to_numpy(), df[col].to_numpy(), df["target"].to_numpy())[1]


def only_with_positives(df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(pl.col("target").sum().over("feed_id") > 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--half", choices=["A", "B"], default=None, help="only this half of val users")
    a = ap.parse_args()

    runs_dir = WORK_DIR.parent / "runs"
    names = [a.base, *a.runs]
    df = pl.read_parquet(runs_dir / a.base / "oof_val.parquet").select(*KEYS, "target")
    for r in names:
        df = df.join(pl.read_parquet(runs_dir / r / "oof_val.parquet").select(*KEYS, pl.col("score").alias(r)), on=KEYS, validate="1:1")
    if a.half:
        users = pl.concat([pl.read_parquet(f, columns=["feed_id", "user_id"]) for f in part_files("val")])
        keep = users.filter(pl.Series(half_a(users["user_id"]) == (a.half == "A")))["feed_id"]
        df = df.filter(pl.col("feed_id").is_in(keep))
    df = df.join(pl.read_parquet(WORK_DIR / "item_stats" / "val.parquet").select(*KEYS, "st_shows"), on=KEYS, validate="1:1")
    df = df.sort("feed_id", maintain_order=True).with_columns(
        pl.col("target").sum().over("feed_id").alias("_pos"), pl.len().over("feed_id").alias("_n"))

    feeds = df.group_by("feed_id", maintain_order=True).agg(pl.col("_pos").first(), pl.col("_n").first()).sort("feed_id")
    full = {r: per_feed(df, r) for r in names}
    print(f"{feeds.height} feeds{' (half ' + a.half + ')' if a.half else ''}; base {a.base} = {full[a.base].mean():.5f}")
    for r in a.runs:
        m, lo, hi = paired(full[a.base], full[r])
        sure = "значимо" if lo > 0 or hi < 0 else "в пределах шума"
        print(f"  {r:22s} {full[r].mean():.5f}  разница {m:+.5f}  95% [{lo:+.5f}, {hi:+.5f}]  {sure}")

    slices = {
        "warm": only_with_positives(df.filter(pl.col("st_shows") > 0)),
        "cold": only_with_positives(df.filter(pl.col("st_shows") == 0)),
    }
    print("\nсрез по кандидатам (только кандидаты среза, ленты с позитивом в нём):")
    for name, sub in slices.items():
        vals = "  ".join(f"{r} {per_feed(sub, r).mean():.5f}" for r in names)
        print(f"  {name}: {sub['feed_id'].n_unique()} лент, доля позитивов {sub['target'].mean():.4f}; {vals}")

    print("\nсрез по лентам:")
    pos, n = feeds["_pos"].to_numpy(), feeds["_n"].to_numpy()
    groups = {"1 позитив": pos == 1, "2+ позитива": pos >= 2, "до 60 кандидатов": n < 60, "60-119": (n >= 60) & (n < 120), "120+": n >= 120}
    for name, m in groups.items():
        vals = "  ".join(f"{r} {full[r][m].mean():.5f}" for r in names)
        print(f"  {name}: {int(m.sum())} лент; {vals}")


if __name__ == "__main__":
    main()
