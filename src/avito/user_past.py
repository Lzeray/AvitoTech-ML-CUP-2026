"""Negative feedback: what the same user was already shown in earlier splits, and how they reacted.

The history column only holds the user's actions. Their earlier feeds also say what they were shown and skipped.
Sources end before the target split, so there is no future information: val <- train, test <- train + val.

    python -m avito.user_past --split val --sources train --blend nn_v1_ft1=1 cb_v1=0.1
    python -m avito.user_past --split test --sources train val
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import argparse

import numpy as np
import polars as pl

from avito.data import WORK_DIR, part_files
from avito.metric import ndcg

KEYS = ["feed_id", "item_id"]


def z(col: str) -> pl.Expr:
    return (pl.col(col) - pl.col(col).mean().over("feed_id")) / (pl.col(col).std().over("feed_id") + 1e-9)


def past_shows(sources: list[str], users: pl.Series) -> pl.DataFrame:
    """One row per (user, item) from earlier feeds of the target users."""
    frames = []
    for s in sources:
        for f in part_files(s):
            has_pos = "pos" in pl.read_parquet_schema(f)
            cols = ["user_id", "timestamp", "item_id", "target"] + (["pos"] if has_pos else [])
            d = pl.read_parquet(f, columns=cols).filter(pl.col("user_id").is_in(users))
            if d.height == 0:
                continue
            ex = ["item_id", "target"] + (["pos"] if has_pos else [])
            d = d.explode(ex)
            # val/test positions are unknown to us: treat them as unknown rather than as deep
            d = d.with_columns(pl.col("pos").cast(pl.Int32) if has_pos else pl.lit(None, dtype=pl.Int32).alias("pos"))
            frames.append(d.select(pl.col("user_id"), pl.col("item_id"), pl.col("target").cast(pl.Int8), "pos", pl.col("timestamp")))
    all_ = pl.concat(frames)
    return all_.group_by("user_id", "item_id").agg(
        pl.len().alias("up_shown"),
        pl.col("target").sum().cast(pl.Int32).alias("up_clicked"),
        pl.col("pos").min().alias("up_minpos"),
        (pl.col("pos") < 10).sum().alias("up_top10"),
        (pl.col("pos") < 30).sum().alias("up_top30"),
        pl.col("timestamp").max().alias("up_last_ts"),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--sources", nargs="+", default=["train"])
    ap.add_argument("--blend", nargs="*", default=[])
    a = ap.parse_args()

    cols = ["feed_id", "user_id", "timestamp", "item_id"] + (["target"] if a.split == "val" else [])
    cur = pl.concat([pl.read_parquet(f, columns=cols) for f in part_files(a.split)])
    ex = ["item_id"] + (["target"] if a.split == "val" else [])
    long = cur.explode(ex)
    users = cur["user_id"].unique()
    print(f"{cur.height} feeds, {users.len()} users, {long.height} candidates", flush=True)

    past = past_shows(a.sources, users)
    n_past_users = past["user_id"].n_unique()
    print(f"past rows {past.height}, users with past feeds {n_past_users} ({n_past_users / users.len():.3f})", flush=True)

    j = long.join(past, on=["user_id", "item_id"], how="left").with_columns(
        pl.col("up_shown").fill_null(0), pl.col("up_clicked").fill_null(0), pl.col("up_top10").fill_null(0), pl.col("up_top30").fill_null(0),
        pl.col("up_minpos").fill_null(300),
        ((pl.col("timestamp") - pl.col("up_last_ts")) / 86400).fill_null(30.0).alias("up_days"),
    )
    (WORK_DIR / "user_past").mkdir(parents=True, exist_ok=True)
    names = ["up_shown", "up_clicked", "up_top10", "up_top30", "up_minpos", "up_days"]
    j.select(*KEYS, *[pl.col(c).cast(pl.Float32) for c in names]).write_parquet(WORK_DIR / "user_past" / f"{a.split}.parquet")
    seen = (j["up_shown"] > 0)
    print(f"candidates already shown to this user: {seen.mean():.4f}; "
          f"feeds with at least one: {j.group_by('feed_id').agg((pl.col('up_shown') > 0).max().alias('x'))['x'].mean():.4f}", flush=True)
    if a.split != "val":
        return

    print("positive rate by earlier exposure:")
    print(j.with_columns(pl.when(pl.col("up_shown") == 0).then(pl.lit("0 not shown"))
                         .when(pl.col("up_clicked") > 0).then(pl.lit("3 shown, clicked"))
                         .when(pl.col("up_top10") > 0).then(pl.lit("2 shown top10, skipped"))
                         .otherwise(pl.lit("1 shown deeper, no click")).alias("group"))
          .group_by("group").agg(pl.len().alias("rows"), pl.col("target").mean().round(5).alias("rate")).sort("group"), flush=True)

    weights = {k: float(v) for k, v in (x.split("=") for x in a.blend)}
    if not weights:
        return
    m = j.select(*KEYS, "target", *names)
    for r in weights:
        m = m.join(pl.read_parquet(WORK_DIR.parent / "runs" / r / "oof_val.parquet").select(*KEYS, pl.col("score").alias(r)), on=KEYS)
    m = m.join(pl.read_parquet(WORK_DIR / "covis" / "val_all_w5.parquet").select(*KEYS, "cv_log", "pos_log"), on=KEYS)
    m = m.with_columns(pl.col(c).cast(pl.Float64).log1p().alias(c) for c in ["up_shown", "up_clicked", "up_top10", "up_top30", "up_minpos"])
    m = m.with_columns(*[z(c).fill_nan(0.0).alias(c) for c in [*weights, "cv_log", "pos_log", *names]])
    f, y = m["feed_id"].to_numpy(), m["target"].to_numpy()
    base = sum(w * m[r].to_numpy().astype(np.float64) for r, w in weights.items())
    base = base + 0.05 * m["cv_log"].to_numpy() + 0.05 * m["pos_log"].to_numpy()
    b0 = ndcg(f, base, y)
    print(f"blend {b0:.5f}", flush=True)
    for c in names:
        x = m[c].to_numpy().astype(np.float64)
        res = {w: ndcg(f, base + w * x, y) for w in (-0.8, -0.4, -0.2, -0.1, -0.05, -0.02, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8)}
        w = max(res, key=res.get)
        print(f"{c:12s} blend w={w}: {res[w]:.5f} ({res[w] - b0:+.5f})", flush=True)


if __name__ == "__main__":
    main()
