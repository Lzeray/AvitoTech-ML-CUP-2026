# Code-level diffusion on top of the diffusion NNs: all candidates, and only where item-level diffusion is zero.
import numpy as np, polars as pl
from avito.metric import ndcg_per_feed
from avito.splits import half_a
K = ["feed_id", "item_id"]; R = "/mnt/data/avito-mlcup/runs/"; W = "/mnt/data/avito-mlcup/work/"
DIFF = ["nn_s51_d128_diff_s42_ft2e5", "nn_s51_d128_diff_s43_ft2e5", "nn_s52_d64_diff_s42_ft2e5", "nn_s52_d64_diff_s43_ft2e5"]
d = pl.read_parquet(W + "features_v1/val", columns=["feed_id", "item_id", "user_id", "target"])
for r in DIFF:
    d = d.join(pl.read_parquet(R + r + "/oof_val.parquet").select(*K, pl.col("score").alias(r)), on=K, validate="1:1")
d = d.join(pl.read_parquet(W + "covis/val_code_diffusion.parquet"), on=K, validate="1:1")
d = d.join(pl.read_parquet(W + "covis/val_diffusion.parquet").select(*K, "df_u_ps"), on=K, validate="1:1").sort("feed_id", maintain_order=True)
d = d.with_columns((pl.col("dc_u_ps") / pl.col("dc_u_ps").filter(pl.col("dc_u_ps") > 0).median()).log1p(),
                   (pl.col("dc_pop") / pl.col("dc_pop").filter(pl.col("dc_pop") > 0).median()).log1p())
d = d.with_columns(pl.when(pl.col("df_u_ps") == 0).then(pl.col("dc_u_ps")).otherwise(0.0).alias("dc_only_uncov"))
cols = DIFF + ["dc_u_ps", "dc_pop", "dc_only_uncov"]
d = d.with_columns([((pl.col(c) - pl.col(c).mean().over("feed_id")) / (pl.col(c).std().over("feed_id") + 1e-9)).fill_nan(0).alias("z_" + c) for c in cols])
f, y = d["feed_id"].to_numpy(), d["target"].to_numpy()
uf, start = np.unique(f, return_index=True); half = half_a(d["user_id"].to_numpy()[start])
Z = {c: d["z_" + c].to_numpy().astype(float) for c in cols}
pf = lambda s: ndcg_per_feed(f, s, y)[1]
base = sum(Z[x] for x in DIFF) / len(DIFF)
bp = pf(base); print(f"mean of 4 diffusion NNs {bp.mean():.5f}")
unc = (d["df_u_ps"] == 0).to_numpy()
yy = d["target"].to_numpy()
print(f"uncovered by item diffusion: {unc.mean():.3f} of candidates, CTR {yy[unc].mean():.4f} vs covered {yy[~unc].mean():.4f}")
for c in ("dc_u_ps", "dc_pop", "dc_only_uncov"):
    print(f"{c:14s} corr {np.corrcoef(Z[c], base)[0,1]:+.3f}", end="")
    for w in (-0.03, 0.02, 0.04, 0.08):
        e = pf(base + w * Z[c]) - bp
        print(f" | {w:+.2f} {e.mean():+.5f} (A {e[half].mean():+.5f} B {e[~half].mean():+.5f})", end="")
    print(flush=True)
