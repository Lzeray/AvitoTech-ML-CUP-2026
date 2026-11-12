# Robust transforms of the sparse diffusion score before adding it to the record.
import numpy as np, polars as pl
from avito.metric import ndcg_per_feed
from avito.splits import half_a
K = ["feed_id", "item_id"]; R = "/mnt/data/avito-mlcup/runs/"; W = "/mnt/data/avito-mlcup/work/"
B = [f"nn_s14_d64_b64_s{s}_ft" for s in (42, 43, 44)]; D = [f"nn_s23_d128_b64_lr5e4_s{s}_ft" for s in (42, 43, 44)]
S = [f"nn_s23_d128_b64_lr5e4_s{s}_ft2e5" for s in (45, 46, 47, 48)]
pool = B + D + S + ["cb_v1"]
DF = ["df_u_ps", "df_u_hy", "df_d_ps"]
d = pl.read_parquet(W + "features_v1/val", columns=["feed_id", "item_id", "user_id", "target"])
for r in pool:
    d = d.join(pl.read_parquet(R + r + "/oof_val.parquet").select(*K, pl.col("score").alias(r)), on=K, validate="1:1")
d = d.join(pl.read_parquet(W + "covis/val_all_w5.parquet").select(*K, "cv_log", "pos_log"), on=K, validate="1:1")
dfe = pl.read_parquet(W + "covis/val_diffusion.parquet")
dfe = dfe.with_columns([(pl.col(c) / pl.col(c).filter(pl.col(c) > 0).median()).log1p().alias(c) for c in DF])
d = d.join(dfe.select(*K, *DF), on=K, validate="1:1").sort("feed_id", maintain_order=True)
zf = lambda c: ((pl.col(c) - pl.col(c).mean().over("feed_id")) / (pl.col(c).std().over("feed_id") + 1e-9)).fill_nan(0)
d = d.with_columns([zf(c).alias("z_" + c) for c in pool + ["cv_log", "pos_log"] + DF] +
                   [((pl.col(c).rank("average").over("feed_id") - 0.5) / pl.len().over("feed_id") - 0.5).alias("r_" + c) for c in DF] +
                   [(pl.col(c) - pl.col(c).mean().over("feed_id")).alias("c_" + c) for c in DF])
f, y = d["feed_id"].to_numpy(), d["target"].to_numpy()
uf, start = np.unique(f, return_index=True)
half = half_a(d["user_id"].to_numpy()[start])
col = lambda c: d[c].to_numpy().astype(float)
Z = {c: col("z_" + c) for c in pool + ["cv_log", "pos_log"]}
pf = lambda s: ndcg_per_feed(f, s, y)[1]
rec = sum(Z[x] for x in B + D + S) / 10 + .1 * Z["cb_v1"] + .05 * Z["cv_log"] + .05 * Z["pos_log"]
rp = pf(rec); print(f"record {rp.mean():.5f}", flush=True)
def rep(name, s):
    e = pf(s) - rp; ci = e[np.random.default_rng(0).integers(0, len(e), (500, len(e)))].mean(1)
    print(f"{name:44s} d {e.mean():+.5f} [{np.quantile(ci,.025):+.5f},{np.quantile(ci,.975):+.5f}] A {e[half].mean():+.5f} B {e[~half].mean():+.5f}", flush=True)
for c in DF:
    z = col("z_" + c); r = col("r_" + c); g = col("c_" + c); g = g / g.std()
    for w in (0.03, 0.05, 0.08):
        rep(f"+{w} clip2 z({c})", rec + w * np.clip(z, -2, 2))
    for w in (0.1, 0.2, 0.4):
        rep(f"+{w} rank({c})", rec + w * r)
    for w in (0.03, 0.05, 0.1):
        rep(f"+{w} centred log({c})", rec + w * g)
z = col("z_df_u_ps")
rec_nocv = sum(Z[x] for x in B + D + S) / 10 + .1 * Z["cb_v1"] + .05 * Z["pos_log"]
for w in (0.05, 0.08):
    rep(f"cv_log replaced by {w} z(df_u_ps)", rec_nocv + w * z)
