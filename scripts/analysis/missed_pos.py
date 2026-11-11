# Where are the positives the record misses? Within-feed percentile of key features for positives by record rank.
import numpy as np, polars as pl
K = ["feed_id", "item_id"]; R = "/mnt/data/avito-mlcup/runs/"; W = "/mnt/data/avito-mlcup/work/"
B = [f"nn_s14_d64_b64_s{s}_ft" for s in (42, 43, 44)]; D = [f"nn_s23_d128_b64_lr5e4_s{s}_ft" for s in (42, 43, 44)]
S = [f"nn_s23_d128_b64_lr5e4_s{s}_ft2e5" for s in (45, 46, 47, 48)]
pool = B + D + S + ["cb_v1"]
d = pl.read_parquet(W + "features_v1/val")
for r in pool:
    d = d.join(pl.read_parquet(R + r + "/oof_val.parquet").select(*K, pl.col("score").alias(r)), on=K, validate="1:1")
d = d.join(pl.read_parquet(W + "covis/val_all_w5.parquet").select(*K, "cv_log", "pos_log"), on=K, validate="1:1")
z = lambda c: ((pl.col(c) - pl.col(c).mean().over("feed_id")) / (pl.col(c).std().over("feed_id") + 1e-9)).fill_nan(0)
d = d.with_columns((sum(z(x) for x in pool[:-1]) / 10 + .1 * z("cb_v1") + .05 * z("cv_log") + .05 * z("pos_log")).alias("rec"))
d = d.with_columns(pl.col("rec").rank("ordinal", descending=True).over("feed_id").alias("rk"))
feats = ["f1", "f2", "f3", "f4", "f5", "u_cos", "s_max", "s_decay", "s_last1", "s_src1", "s_src0", "cat_cnt", "cat_share", "c_central", "cv_log", "cb_v1"]
d = d.with_columns([((pl.col(c).rank("average").over("feed_id") - 1) / (pl.len().over("feed_id") - 1)).alias("p_" + c) for c in feeds] if False else
                   [((pl.col(c).rank("average").over("feed_id") - 1) / (pl.len().over("feed_id") - 1).clip(1)).alias("p_" + c) for c in feats])
d = d.with_columns(pl.when(pl.col("rk") <= 5).then(pl.lit("1-5")).when(pl.col("rk") <= 30).then(pl.lit("6-30")).otherwise(pl.lit("31+")).alias("b"))
pos = d.filter(pl.col("target") > 0)
print("positives by bucket", pos.group_by("b").len().sort("b").rows())
print("mean within-feed percentile (0 = lowest in feed, 1 = highest); negatives for reference")
t = pos.group_by("b").agg([pl.col("p_" + c).mean().round(3) for c in feats] + [(pl.col("cat_cnt") == 0).mean().round(3).alias("no_cat"),
    pl.col("emb_missing").mean().round(3).alias("emb_miss"), (pl.col("cv_log") > 0).mean().round(3).alias("cv_cov"), pl.col("hist_len").mean().round(0).alias("hlen"),
    pl.col("n_cand").mean().round(0).alias("ncand")]).sort("b")
neg = d.filter(pl.col("target") == 0).select([pl.col("p_" + c).mean().round(3) for c in feats] + [(pl.col("cat_cnt") == 0).mean().round(3).alias("no_cat"),
    pl.col("emb_missing").mean().round(3).alias("emb_miss"), (pl.col("cv_log") > 0).mean().round(3).alias("cv_cov"), pl.col("hist_len").mean().round(0).alias("hlen"), pl.col("n_cand").mean().round(0).alias("ncand")])
pl.Config.set_tbl_rows(60); pl.Config.set_tbl_cols(40); pl.Config.set_tbl_width_chars(400)
print(t.transpose(include_header=True, column_names="b")); print("negatives"); print(neg.transpose(include_header=True))
# among missed positives (31+), how many beat the feed median on NOTHING among the similarity features
sim = ["p_s_max", "p_s_decay", "p_s_last1", "p_u_cos", "p_cat_share"]
m = pos.filter(pl.col("b") == "31+")
print("missed positives with all similarity percentiles < 0.5:", round(float(m.select(pl.all_horizontal([pl.col(c) < 0.5 for c in sim])).to_series().mean()), 3))
print("top-5 positives with all similarity percentiles < 0.5:", round(float(pos.filter(pl.col("b") == "1-5").select(pl.all_horizontal([pl.col(c) < 0.5 for c in sim])).to_series().mean()), 3))
print("negatives with all similarity percentiles < 0.5:", round(float(d.filter(pl.col("target") == 0).select(pl.all_horizontal([pl.col(c) < 0.5 for c in sim])).to_series().mean()), 3))
