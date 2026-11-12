# Second-generation features on top of s51 (d128 + diffusion inputs): s51 + w * z(log1p(feature)).
import numpy as np, polars as pl
from avito.metric import ndcg_per_feed
from avito.splits import half_a
K = ["feed_id", "item_id"]; R = "/mnt/data/avito-mlcup/runs/"; W = "/mnt/data/avito-mlcup/work/"
s51, s52 = "nn_s51_d128_diff_s42_ft2e5", "nn_s52_d64_diff_s42_ft2e5"
F2 = ["df_c_ps", "it_pop7", "it_trend", "it_age"]
d = pl.read_parquet(W + "features_v1/val", columns=["feed_id", "item_id", "user_id", "target"])
for r in (s51, s52):
    d = d.join(pl.read_parquet(R + r + "/oof_val.parquet").select(*K, pl.col("score").alias(r)), on=K, validate="1:1")
d = d.join(pl.read_parquet(W + "covis/val_diffusion2.parquet"), on=K, validate="1:1")
d = d.join(pl.read_parquet(W + "covis/val_diffusion.parquet").select(*K, "df_u_ps", "df_pop"), on=K, validate="1:1").sort("feed_id", maintain_order=True)
d = d.with_columns([(pl.col(c) / pl.col(c).filter(pl.col(c) > 0).median()).log1p().alias(c) for c in F2 + ["df_u_ps", "df_pop"]])
cols = [s51, s52] + F2 + ["df_u_ps", "df_pop"]
d = d.with_columns([((pl.col(c) - pl.col(c).mean().over("feed_id")) / (pl.col(c).std().over("feed_id") + 1e-9)).fill_nan(0).alias("z_" + c) for c in cols])
f, y = d["feed_id"].to_numpy(), d["target"].to_numpy()
uf, start = np.unique(f, return_index=True); half = half_a(d["user_id"].to_numpy()[start])
Z = {c: d["z_" + c].to_numpy().astype(float) for c in cols}
pf = lambda s: ndcg_per_feed(f, s, y)[1]
for name, base in (("s51", Z[s51]), ("mean(s51,s52)", (Z[s51] + Z[s52]) / 2)):
    bp = pf(base); print(f"{name} {bp.mean():.5f}")
    for c in F2 + ["df_u_ps", "df_pop"]:
        print(f"  {c:9s} corr {np.corrcoef(Z[c], base)[0,1]:+.3f}", end="")
        for w in (-0.05, 0.03, 0.06, 0.1):
            e = pf(base + w * Z[c]) - bp
            print(f" | w {w:+.2f} {e.mean():+.5f} (A {e[half].mean():+.5f} B {e[~half].mean():+.5f})", end="")
        print(flush=True)
