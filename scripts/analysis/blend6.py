# s54 x3 + GRU x3: means and weights against the submitted s54x2_gru (public 0.38455), paired bootstrap, halves.
import numpy as np, polars as pl
from avito.metric import ndcg_per_feed
from avito.splits import half_a
K = ["feed_id", "item_id"]; R = "/mnt/data/avito-mlcup/runs/"; W = "/mnt/data/avito-mlcup/work/"
LS = [f"nn_s54_d128_diff_ls_s{s}_ft2e5" for s in (42, 43, 44)]
GRU = [f"nn_s55_d128_gru_s{s}_ft2e5" for s in (42, 43, 44)]
pool = LS + GRU
d = pl.read_parquet(W + "features_v1/val", columns=["feed_id", "item_id", "user_id", "target"])
for r in pool:
    d = d.join(pl.read_parquet(R + r + "/oof_val.parquet").select(*K, pl.col("score").alias(r)), on=K, validate="1:1")
d = d.sort("feed_id", maintain_order=True)
d = d.with_columns([((pl.col(c) - pl.col(c).mean().over("feed_id")) / (pl.col(c).std().over("feed_id") + 1e-9)).fill_nan(0).alias("z_" + c) for c in pool])
f, y = d["feed_id"].to_numpy(), d["target"].to_numpy()
uf, start = np.unique(f, return_index=True); half = half_a(d["user_id"].to_numpy()[start])
Z = {c: d["z_" + c].to_numpy().astype(float) for c in pool}
pf = lambda s: ndcg_per_feed(f, s, y)[1]
m = lambda xs: sum(Z[x] for x in xs) / len(xs)
sub = pf(0.5 * m(LS[:2]) + 0.5 * Z[GRU[0]])
print(f"submitted s54x2_gru (public 0.38455) {sub.mean():.5f} A {sub[half].mean():.5f} B {sub[~half].mean():.5f}")
def rep(name, s):
    p = pf(s); e = p - sub; b = e[np.random.default_rng(0).integers(0, len(e), (1000, len(e)))].mean(1)
    print(f"{name:36s} {p.mean():.5f} A {p[half].mean():.5f} B {p[~half].mean():.5f}  vs sub {e.mean():+.5f} [{np.quantile(b,.025):+.5f},{np.quantile(b,.975):+.5f}]", flush=True)
c = np.corrcoef(np.stack([Z[x] for x in pool]))
print("corr within s54", np.round(c[:3, :3][np.triu_indices(3, 1)], 4), "within GRU", np.round(c[3:, 3:][np.triu_indices(3, 1)], 4),
      "s54 vs GRU mean", round(float(c[:3, 3:].mean()), 4))
rep("mean s54 x3", m(LS))
rep("mean GRU x3", m(GRU))
for w in (0.3, 0.4, 0.5, 0.6, 0.7):
    rep(f"{1-w:.1f} s54 x3 + {w:.1f} GRU x3", (1 - w) * m(LS) + w * m(GRU))
print("--- with the hybrid GRU + attention (s56) and d64 s45")
from pathlib import Path
EXTRA = [r for r in ("nn_s56_d128_gru_attn_s42_ft2e5", "nn_s57_d128_gru_h256_s42_ft2e5") if Path(R + r + "/oof_val.parquet").exists()]
for r in EXTRA:
    d2 = d.join(pl.read_parquet(R + r + "/oof_val.parquet").select(*K, pl.col("score").alias(r)), on=K, validate="1:1").sort("feed_id", maintain_order=True)
    Z[r] = d2.select(((pl.col(r) - pl.col(r).mean().over("feed_id")) / (pl.col(r).std().over("feed_id") + 1e-9)).fill_nan(0)).to_series().to_numpy().astype(float)
six = m(pool)
s6 = pf(six); print(f"mean of six (public 0.38492) {s6.mean():.5f}")
for r in EXTRA:
    print(r, "single", round(float(pf(Z[r]).mean()), 5), "corr with mean of six", round(float(np.corrcoef(Z[r], six)[0, 1]), 4),
          "with GRU s42", round(float(np.corrcoef(Z[r], Z[GRU[0]])[0, 1]), 4))
    for w in (1 / 7, 0.25, 0.4):
        p = pf((1 - w) * six + w * Z[r]); e = p - s6; b = e[np.random.default_rng(0).integers(0, len(e), (1000, len(e)))].mean(1)
        print(f"  {1-w:.2f} six + {w:.2f} {r[:24]} {p.mean():.5f} vs six {e.mean():+.5f} [{np.quantile(b,.025):+.5f},{np.quantile(b,.975):+.5f}]")
print("--- equal means")
H, Y = "nn_s57_d128_gru_h256_s42_ft2e5", "nn_s56_d128_gru_attn_s42_ft2e5"
for name, xs in (("six + h256 (7)", pool + [H]), ("six + h256 + hybrid (8)", pool + [H, Y])):
    p = pf(sum(Z[x] for x in xs) / len(xs)); e = p - s6; b = e[np.random.default_rng(0).integers(0, len(e), (1000, len(e)))].mean(1)
    print(f"  {name:28s} {p.mean():.5f} A {p[half].mean():.5f} B {p[~half].mean():.5f} vs six {e.mean():+.5f} [{np.quantile(b,.025):+.5f},{np.quantile(b,.975):+.5f}]")
