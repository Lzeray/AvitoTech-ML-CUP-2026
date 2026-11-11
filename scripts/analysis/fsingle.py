# Single-feature NDCG of f1..f5 (both signs) on val, on train random feeds and on train prod feeds (48 feature parts).
import numpy as np, polars as pl
from avito.metric import ndcg_per_feed
W = "/mnt/data/avito-mlcup/work/"
cols = ["feed_id", "target", "f1", "f2", "f3", "f4", "f5", "u_cos", "s_max"]
va = pl.read_parquet(W + "features_v1/val", columns=cols)
tr = pl.scan_parquet(W + "features_v1/train/*.parquet").select(cols + ["pos"]).collect()
rf = pl.read_parquet(W + "random_feeds/train.parquet").select("feed_id", "p_random")
tr = tr.join(rf, on="feed_id", how="left")
def nd(d, c):
    d = d.sort("feed_id", maintain_order=True)
    jit = 1e-7 * np.random.default_rng(0).random(d.height)
    return ndcg_per_feed(d["feed_id"].to_numpy(), np.nan_to_num(d[c].to_numpy().astype(np.float64), nan=-9.0) + jit, d["target"].to_numpy())[1].mean()
sets = {"val": va, "train random p>0.8": tr.filter(pl.col("p_random") > 0.8), "train prod p<0.2": tr.filter(pl.col("p_random") < 0.2)}
for name, d in sets.items():
    d = d.filter(pl.col("target").sum().over("feed_id") > 0)
    d = d.with_columns(pl.lit(0.0).alias("const"))
    out = {c: round(nd(d, c), 4) for c in ["const", "f1", "f2", "f3", "f4", "f5", "u_cos", "s_max"]}
    out.update({"-" + c: round(nd(d.with_columns((-pl.col(c)).alias(c)), c), 4) for c in ["f2", "f4"]})
    print(f"{name:20s} feeds {d['feed_id'].n_unique():7d}", out, flush=True)
