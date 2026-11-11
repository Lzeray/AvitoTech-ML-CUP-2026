# f4 flips sign between train and val: single-feature NDCG lift over random per day (train random feeds, train prod
# feeds, val days). Lift = NDCG(f4) - NDCG(random); also -f4.
import numpy as np, polars as pl
from avito.metric import ndcg_per_feed
W = "/mnt/data/avito-mlcup/work/"
cols = ["feed_id", "timestamp", "target", "f1", "f4", "f5"]
va = pl.read_parquet(W + "features_v1/val", columns=cols)
tr = pl.scan_parquet(W + "features_v1/train/*.parquet").select(cols).collect()
rf = pl.read_parquet(W + "random_feeds/train.parquet").select("feed_id", "p_random")
tr = tr.join(rf, on="feed_id", how="left")
def nd(d, c, sign=1.0):
    d = d.sort("feed_id", maintain_order=True)
    x = np.nan_to_num(d[c].to_numpy().astype(np.float64), nan=-9.0) * sign if c != "rnd" else np.zeros(d.height)
    x = x + 1e-7 * np.random.default_rng(0).random(d.height)
    return ndcg_per_feed(d["feed_id"].to_numpy(), x, d["target"].to_numpy())[1]
def by_day(name, d):
    d = d.filter(pl.col("target").sum().over("feed_id") > 0).with_columns(((pl.col("timestamp") + 3 * 3600) // 86400).alias("day"))
    for day in sorted(d["day"].unique().to_list()):
        x = d.filter(pl.col("day") == day)
        r = nd(x, "rnd")
        l4, l1, l5 = nd(x, "f4") - r, nd(x, "f1") - r, nd(x, "f5") - r
        dd = __import__("datetime").date.fromtimestamp(day * 86400 + 43200)
        print(f"{name:12s} {dd} feeds {len(r):6d}  f4 {l4.mean():+.4f} ±{1.96 * l4.std() / np.sqrt(len(l4)):.4f}  f1 {l1.mean():+.4f}  f5 {l5.mean():+.4f}", flush=True)
by_day("val", va)
by_day("train rnd", tr.filter(pl.col("p_random") > 0.8))
by_day("train prod", tr.filter(pl.col("p_random") < 0.2))
