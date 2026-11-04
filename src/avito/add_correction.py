"""Add a saved avito.residual correction to an existing test ranking, which then goes to a submission.

The ranking is z-scored within each feed and brought to the scale of the base that the correction was trained on.

    python -m avito.add_correction --ranking submissions/X.parquet --corr-test runs/item_recent_corr/pred_test.parquet \
        --base-std 1.2 --name x_item_recent
"""

from __future__ import annotations

import argparse

import polars as pl

from avito.submission import save

KEYS = ["feed_id", "item_id"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranking", required=True)
    ap.add_argument("--corr-test", required=True)
    ap.add_argument("--base-std", type=float, required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()

    r = pl.read_parquet(a.ranking).select(*KEYS, pl.col("score").cast(pl.Float64))
    c = pl.read_parquet(a.corr_test).select(*KEYS, pl.col("score").cast(pl.Float64).alias("corr"))
    j = r.join(c, on=KEYS, how="left", validate="1:1")
    if j["corr"].null_count():
        raise ValueError("correction does not cover all pairs")
    z = (pl.col("score") - pl.col("score").mean().over("feed_id")) / (pl.col("score").std().over("feed_id") + 1e-9)
    j = j.with_columns(score=z * a.base_std + pl.col("corr"))
    print("corr with ranking:", round(j.select(pl.corr("score", "corr")).item(), 4))
    save(j.select(*KEYS, pl.col("score")), a.name)


if __name__ == "__main__":
    main()
