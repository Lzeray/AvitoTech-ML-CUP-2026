# Diffusion-NN seeds: singles, means, and blends with the old NN10, cb_df, covis, linear diffusion.
import sys, numpy as np, polars as pl
from pathlib import Path
from avito.metric import ndcg_per_feed
from avito.splits import half_a
K = ["feed_id", "item_id"]; R = "/mnt/data/avito-mlcup/runs/"; W = "/mnt/data/avito-mlcup/work/"
B = [f"nn_s14_d64_b64_s{s}_ft" for s in (42, 43, 44)]; D = [f"nn_s23_d128_b64_lr5e4_s{s}_ft" for s in (42, 43, 44)]
S = [f"nn_s23_d128_b64_lr5e4_s{s}_ft2e5" for s in (45, 46, 47, 48)]
NN = B + D + S
D128 = [f"nn_s51_d128_diff_s{s}_ft2e5" for s in range(42, 50) if Path(R + f"nn_s51_d128_diff_s{s}_ft2e5/oof_val.parquet").exists()]
D64 = [f"nn_s52_d64_diff_s{s}_ft2e5" for s in range(42, 50) if Path(R + f"nn_s52_d64_diff_s{s}_ft2e5/oof_val.parquet").exists()]
print("d128 diff:", D128, "\nd64 diff:", D64)
pool = NN + D128 + D64 + ["cb_v1", "cb_v1_df"]
d = pl.read_parquet(W + "features_v1/val", columns=["feed_id", "item_id", "user_id", "target"])
for r in pool:
    d = d.join(pl.read_parquet(R + r + "/oof_val.parquet").select(*K, pl.col("score").alias(r)), on=K, validate="1:1")
d = d.join(pl.read_parquet(W + "covis/val_all_w5_df.parquet").select(*K, "cv_log", "pos_log", "df_u_ps"), on=K, validate="1:1").sort("feed_id", maintain_order=True)
cols = pool + ["cv_log", "pos_log", "df_u_ps"]
d = d.with_columns([((pl.col(c) - pl.col(c).mean().over("feed_id")) / (pl.col(c).std().over("feed_id") + 1e-9)).fill_nan(0).alias("z_" + c) for c in cols])
f, y = d["feed_id"].to_numpy(), d["target"].to_numpy()
uf, start = np.unique(f, return_index=True); half = half_a(d["user_id"].to_numpy()[start])
Z = {c: d["z_" + c].to_numpy().astype(float) for c in cols}
pf = lambda s: ndcg_per_feed(f, s, y)[1]
m = lambda xs: sum(Z[x] for x in xs) / len(xs)
cov = .05 * Z["cv_log"] + .05 * Z["pos_log"]
sub = .5 * m(NN) + .5 * Z[D128[0]] + .1 * Z["cb_v1_df"] + cov + .05 * Z["df_u_ps"]
sp_ = pf(sub); print(f"submitted blend (public 0.38376) {sp_.mean():.5f} A {sp_[half].mean():.5f} B {sp_[~half].mean():.5f}")
def rep(name, s):
    p = pf(s); e = p - sp_; ci = e[np.random.default_rng(0).integers(0, len(e), (1000, len(e)))].mean(1)
    print(f"{name:60s} {p.mean():.5f} A {p[half].mean():.5f} B {p[~half].mean():.5f}  vs sub {e.mean():+.5f} [{np.quantile(ci,.025):+.5f},{np.quantile(ci,.975):+.5f}]", flush=True)
for x in D128 + D64:
    print(f"single {x:36s} {pf(Z[x]).mean():.5f}")
if len(D128) > 1: print("corr d128 seeds", round(float(np.corrcoef(Z[D128[0]], Z[D128[1]])[0, 1]), 4))
DIFF = D128 + D64
rep("mean d128 diff", m(D128))
rep("mean all diff", m(DIFF))
base6 = m(DIFF); bp6 = pf(base6)
def rep6(name, sc):
    p = pf(sc); e = p - bp6; ci = e[np.random.default_rng(0).integers(0, len(e), (1000, len(e)))].mean(1)
    print(f"{name:62s} {p.mean():.5f} A {p[half].mean():.5f} B {p[~half].mean():.5f}  vs mean6 {e.mean():+.5f} [{np.quantile(ci,.025):+.5f},{np.quantile(ci,.975):+.5f}]", flush=True)
print(f"mean of 6 diffusion NNs (public 0.38397) {bp6.mean():.5f}")
for wn in (0.0, 0.2, 0.35):
    for wcv in (0.0, 0.03, 0.05):
        for wcb in (0.0, 0.05):
            rep6(f"{1-wn:.2f} diff6 + {wn} NN10 + {wcv}x2 covis + {wcb} cb_df", (1 - wn) * base6 + wn * m(NN) + wcv * (Z["cv_log"] + Z["pos_log"]) + wcb * Z["cb_v1_df"])
