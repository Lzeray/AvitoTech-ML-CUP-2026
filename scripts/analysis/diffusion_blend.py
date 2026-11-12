# Diffusion features on top of the record: record + w * z(log1p(score)), paired bootstrap, halves.
import numpy as np, polars as pl
from avito.metric import ndcg_per_feed
from avito.splits import half_a
K = ["feed_id", "item_id"]; R = "/mnt/data/avito-mlcup/runs/"; W = "/mnt/data/avito-mlcup/work/"
B = [f"nn_s14_d64_b64_s{s}_ft" for s in (42, 43, 44)]; D = [f"nn_s23_d128_b64_lr5e4_s{s}_ft" for s in (42, 43, 44)]
S = [f"nn_s23_d128_b64_lr5e4_s{s}_ft2e5" for s in (45, 46, 47, 48)]
pool = B + D + S + ["cb_v1"]
DF = ["df_u_ps", "df_u_hy", "df_u_hs", "df_d_ps", "df_d_hy", "df_d_hs"]
d = pl.read_parquet(W + "features_v1/val", columns=["feed_id", "item_id", "user_id", "target", "s_max", "u_cos"])
for r in pool:
    d = d.join(pl.read_parquet(R + r + "/oof_val.parquet").select(*K, pl.col("score").alias(r)), on=K, validate="1:1")
d = d.join(pl.read_parquet(W + "covis/val_all_w5.parquet").select(*K, "cv_log", "pos_log"), on=K, validate="1:1")
dfe = pl.read_parquet(W + "covis/val_diffusion.parquet")
# scale so that log1p separates small values: the median non-zero value -> 1
dfe = dfe.with_columns([(pl.col(c) / pl.col(c).filter(pl.col(c) > 0).median()).log1p().alias(c) for c in DF])
d = d.join(dfe, on=K, validate="1:1").sort("feed_id", maintain_order=True)
cols = pool + ["cv_log", "pos_log"] + DF
d = d.with_columns([((pl.col(c) - pl.col(c).mean().over("feed_id")) / (pl.col(c).std().over("feed_id") + 1e-9)).fill_nan(0).alias("z_" + c) for c in cols])
f, y = d["feed_id"].to_numpy(), d["target"].to_numpy()
uf, start = np.unique(f, return_index=True)
half = half_a(d["user_id"].to_numpy()[start])
Z = {c: d["z_" + c].to_numpy().astype(float) for c in cols}
pf = lambda s: ndcg_per_feed(f, s, y)[1]
rec = sum(Z[x] for x in B + D + S) / 10 + .1 * Z["cb_v1"] + .05 * Z["cv_log"] + .05 * Z["pos_log"]
rp = pf(rec); print(f"record {rp.mean():.5f}", flush=True)
for c in DF:
    print(f"{c}: corr with record {np.corrcoef(Z[c], rec)[0, 1]:+.3f}, with z(cv_log) {np.corrcoef(Z[c], Z['cv_log'])[0, 1]:+.3f}, with z(s_max)-proxy n/a", flush=True)
def rep(name, s):
    e = pf(s) - rp; ci = e[np.random.default_rng(0).integers(0, len(e), (1000, len(e)))].mean(1)
    print(f"{name:40s} d {e.mean():+.5f} [{np.quantile(ci,.025):+.5f},{np.quantile(ci,.975):+.5f}] A {e[half].mean():+.5f} B {e[~half].mean():+.5f}", flush=True)
for c in DF:
    for w in (0.02, 0.05, 0.1, 0.2):
        rep(f"+{w} z({c})", rec + w * Z[c])
