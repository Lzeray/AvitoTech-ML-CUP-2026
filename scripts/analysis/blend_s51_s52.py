# s51 (d128 + diffusion inputs) and cb_v1_df in blends, against the record and the record + diffusion submission.
import numpy as np, polars as pl
from avito.metric import ndcg_per_feed
from avito.splits import half_a
K = ["feed_id", "item_id"]; R = "/mnt/data/avito-mlcup/runs/"; W = "/mnt/data/avito-mlcup/work/"
B = [f"nn_s14_d64_b64_s{s}_ft" for s in (42, 43, 44)]; D = [f"nn_s23_d128_b64_lr5e4_s{s}_ft" for s in (42, 43, 44)]
S = [f"nn_s23_d128_b64_lr5e4_s{s}_ft2e5" for s in (45, 46, 47, 48)]
NN = B + D + S
N51 = ["nn_s51_d128_diff_s42_ft2e5", "nn_s52_d64_diff_s42_ft2e5", "nn_s52_d64_diff_s42"]
pool = NN + N51 + ["cb_v1", "cb_v1_df", "nn_s23_d128_b64_lr5e4_s42_ft2e5"]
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
rec = m(NN) + .1 * Z["cb_v1"] + cov
recd = rec + .05 * Z["df_u_ps"]
rp, rdp = pf(rec), pf(recd)
print(f"record {rp.mean():.5f}, record + diffusion (public 0.38125) {rdp.mean():.5f}")
def rep(name, s):
    p = pf(s)
    out = [f"{name:58s} {p.mean():.5f} A {p[half].mean():.5f} B {p[~half].mean():.5f}"]
    for tag, base in (("vs rec", rp), ("vs rec+df", rdp)):
        e = p - base; ci = e[np.random.default_rng(0).integers(0, len(e), (1000, len(e)))].mean(1)
        out.append(f"{tag} {e.mean():+.5f} [{np.quantile(ci,.025):+.5f},{np.quantile(ci,.975):+.5f}] A {e[half].mean():+.5f} B {e[~half].mean():+.5f}")
    print("  ".join(out), flush=True)
s51 = "nn_s51_d128_diff_s42_ft2e5"
for x in N51 + ["cb_v1_df"]:
    print(f"single {x:40s} {pf(Z[x]).mean():.5f}, corr with base d128 ft2e5 {np.corrcoef(Z[x], Z['nn_s23_d128_b64_lr5e4_s42_ft2e5'])[0,1]:.4f}, with record {np.corrcoef(Z[x], rec)[0,1]:.4f}")
s52 = "nn_s52_d64_diff_s42_ft2e5"
print(f"d64 base s42 _ft single {pf(Z['nn_s14_d64_b64_s42_ft']).mean():.5f}; corr s51-s52 {np.corrcoef(Z[s51], Z[s52])[0,1]:.4f}")
rep("s51_ft alone", Z[s51])
rep("s52_ft alone", Z[s52])
rep("mean(s51, s52)", m([s51, s52]))
rep("mean(s51, s52) + 0.1 cb_df + covis + 0.05 df", m([s51, s52]) + .1 * Z["cb_v1_df"] + cov + .05 * Z["df_u_ps"])
rep("submitted: 0.5 NN10 + 0.5 s51 + 0.1 cb_df + covis + 0.05 df", .5 * m(NN) + .5 * Z[s51] + .1 * Z["cb_v1_df"] + cov + .05 * Z["df_u_ps"])
for k in (0.5, 0.7):
    rep(f"{1-k:.1f} NN10 + {k} mean(s51, s52) + 0.1 cb_df + covis + 0.05 df", (1 - k) * m(NN) + k * m([s51, s52]) + .1 * Z["cb_v1_df"] + cov + .05 * Z["df_u_ps"])
