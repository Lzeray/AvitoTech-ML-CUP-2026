# BiGRU history encoder (s55) against the attention models: singles, correlations, blends with paired bootstrap.
import numpy as np, polars as pl
from pathlib import Path
from avito.metric import ndcg_per_feed
from avito.splits import half_a
K = ["feed_id", "item_id"]; R = "/mnt/data/avito-mlcup/runs/"; W = "/mnt/data/avito-mlcup/work/"
ok = lambda r: Path(R + r + "/oof_val.parquet").exists()
D8 = [f"nn_s51_d128_diff_s{s}_ft2e5" for s in range(42, 47)] + [f"nn_s52_d64_diff_s{s}_ft2e5" for s in (42, 43, 44)]
LS = [r for r in (f"nn_s54_d128_diff_ls_s{s}_ft2e5" for s in range(42, 50)) if ok(r)]
GRU = [r for r in (f"nn_s55_d128_gru_s{s}_ft2e5" for s in range(42, 50)) if ok(r)]
print("ls:", LS, "gru:", GRU)
pool = D8 + LS + GRU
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
sub = pf(0.65 * m(D8) + 0.35 * Z[LS[0]])
print(f"submitted diffnn8_s54 (public 0.38428) {sub.mean():.5f}")
def rep(name, s):
    p = pf(s); e = p - sub; b = e[np.random.default_rng(0).integers(0, len(e), (1000, len(e)))].mean(1)
    print(f"{name:48s} {p.mean():.5f} A {p[half].mean():.5f} B {p[~half].mean():.5f}  vs sub {e.mean():+.5f} [{np.quantile(b,.025):+.5f},{np.quantile(b,.975):+.5f}]", flush=True)
for x in LS + GRU:
    print(f"single {x:34s} {pf(Z[x]).mean():.5f}")
for g in GRU:
    print("corr", g, "vs s54 s42", round(float(np.corrcoef(Z[g], Z[LS[0]])[0, 1]), 4), "vs s51 s42", round(float(np.corrcoef(Z[g], Z[D8[0]])[0, 1]), 4))
print("corr s54 s42 vs s54 s43", round(float(np.corrcoef(Z[LS[0]], Z[LS[-1]])[0, 1]), 4))
rep("0.65 D8 + 0.35 mean(s54)", 0.65 * m(D8) + 0.35 * m(LS))
for wl in (0.25, 0.35, 0.5):
    for wg in (0.1, 0.2, 0.3, 0.4):
        if wl + wg < 0.95:
            rep(f"{1-wl-wg:.2f} D8 + {wl} s54 + {wg} gru", (1 - wl - wg) * m(D8) + wl * m(LS) + wg * m(GRU))
rep("0.5 s54 + 0.5 gru", 0.5 * m(LS) + 0.5 * m(GRU))
print("--- simple weights")
S3 = LS + GRU
rep("mean(s54 x2)", m(LS))
rep(f"equal mean of {len(S3)} strong (s54 x2 + gru)", m(S3))
rep("0.5 mean(s54) + 0.5 gru", 0.5 * m(LS) + 0.5 * m(GRU))
rep("0.1 D8 + 0.9 equal mean strong", 0.1 * m(D8) + 0.9 * m(S3))
rep("0.2 D8 + 0.8 equal mean strong", 0.2 * m(D8) + 0.8 * m(S3))
D5 = D8[:5]
rep("0.2 d128 s51 x5 + 0.8 equal mean strong", 0.2 * m(D5) + 0.8 * m(S3))
rep("equal mean of all 11", m(D8 + S3))
