# Leak probe (analysis only, never for submissions): how often the candidate is shown in OTHER feeds of the same split,
# before and after this feed (the "future impressions" feature of RecSys Challenge 2024 winners). CTR by bucket and the
# record + w * z(log1p(count)) on val.
import numpy as np, polars as pl
from avito.metric import ndcg_per_feed
from avito.data import part_files
from avito.splits import half_a
K = ["feed_id", "item_id"]; R = "/mnt/data/avito-mlcup/runs/"; W = "/mnt/data/avito-mlcup/work/"
c = pl.concat([pl.read_parquet(f, columns=["feed_id", "user_id", "timestamp", "item_id", "target"]) for f in part_files("val")]) \
    .explode("item_id", "target")
c = c.with_columns(pl.len().over("item_id").alias("n_all"), pl.col("user_id").n_unique().over("item_id").alias("u_all"))
c = c.sort("timestamp").with_columns((pl.int_range(pl.len()).over("item_id")).alias("n_before"))
c = c.with_columns((pl.col("n_all") - 1 - pl.col("n_before")).alias("n_after"), (pl.col("n_all") - 1).alias("n_other"))
for k in ("n_other", "n_before", "n_after"):
    t = c.group_by(pl.col(k).clip(0, 6)).agg(pl.col("target").gt(0).mean().alias("ctr"), pl.len()).sort(k)
    print(k, [(int(a), round(b, 4), n) for a, b, n in t.iter_rows()])
B = [f"nn_s14_d64_b64_s{s}" for s in (42, 43, 44)]; D = [f"nn_s23_d128_b64_lr5e4_s{s}" for s in (42, 43, 44)]
pool = [x + "_ft" for x in B + D] + [f"nn_s23_d128_b64_lr5e4_s{s}_ft2e5" for s in (45, 46, 47, 48)] + ["cb_v1"]
d = c.select(*K, "target", "user_id", "n_other", "n_before", "n_after")
for r in pool:
    d = d.join(pl.read_parquet(R + r + "/oof_val.parquet").select(*K, pl.col("score").alias(r)), on=K, validate="1:1")
d = d.join(pl.read_parquet(W + "covis/val_all_w5.parquet").select(*K, "cv_log", "pos_log"), on=K, validate="1:1").sort("feed_id", maintain_order=True)
d = d.with_columns([pl.col(k).log1p().alias(k) for k in ("n_other", "n_before", "n_after")])
cols = pool + ["cv_log", "pos_log", "n_other", "n_before", "n_after"]
d = d.with_columns([((pl.col(x) - pl.col(x).mean().over("feed_id")) / (pl.col(x).std().over("feed_id") + 1e-9)).fill_nan(0).alias("z_" + x) for x in cols])
f, y = d["feed_id"].to_numpy(), d["target"].to_numpy(); uf = np.unique(f)
u = d.group_by("feed_id").agg(pl.col("user_id").first()).sort("feed_id")
half = half_a(u["user_id"].to_numpy())
Z = {x: d["z_" + x].to_numpy().astype(float) for x in cols}
pf = lambda s: ndcg_per_feed(f, s, y)[1]
rec = sum(Z[x] for x in pool[:-1]) / 10 + .1 * Z["cb_v1"] + .05 * Z["cv_log"] + .05 * Z["pos_log"]
rp = pf(rec); print(f"record {rp.mean():.5f}")
for k in ("n_other", "n_before", "n_after"):
    print(k, "single", round(float(pf(Z[k] + 1e-7 * np.random.default_rng(0).random(len(f))).mean()), 5))
    for w in (-0.2, -0.1, -0.05, 0.05, 0.1, 0.2):
        e = pf(rec + w * Z[k]) - rp
        ci = e[np.random.default_rng(0).integers(0, len(e), (1000, len(e)))].mean(1)
        print(f"  w {w:+.2f} d {e.mean():+.5f} [{np.quantile(ci, .025):+.5f},{np.quantile(ci, .975):+.5f}] A {e[half].mean():+.5f} B {e[~half].mean():+.5f}", flush=True)
