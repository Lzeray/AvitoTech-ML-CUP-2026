# s54 (diffusion + item click stats) against the diffusion-NN seeds: singles, means, s54 weight, paired bootstrap.
import numpy as np, polars as pl
from pathlib import Path
from avito.metric import ndcg_per_feed
from avito.splits import half_a
K = ["feed_id", "item_id"]; R = "/mnt/data/avito-mlcup/runs/"; W = "/mnt/data/avito-mlcup/work/"
ok = lambda r: Path(R + r + "/oof_val.parquet").exists()
D6 = [f"nn_s51_d128_diff_s{s}_ft2e5" for s in (42, 43, 44)] + [f"nn_s52_d64_diff_s{s}_ft2e5" for s in (42, 43, 44)]
EXTRA = [r for r in [f"nn_s51_d128_diff_s{s}_ft2e5" for s in range(45, 50)] + [f"nn_s52_d64_diff_s{s}_ft2e5" for s in range(45, 50)] if ok(r)]
LS = [r for r in [f"nn_s54_d128_diff_ls_s{s}_ft2e5" for s in range(42, 50)] if ok(r)]
print("extra diff:", EXTRA, "\nls:", LS)
pool = D6 + EXTRA + LS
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
base = pf(m(D6)); print(f"diffnn6_mean (public 0.38397) {base.mean():.5f} A {base[half].mean():.5f} B {base[~half].mean():.5f}")
def rep(name, s):
    p = pf(s); e = p - base; ci = e[np.random.default_rng(0).integers(0, len(e), (1000, len(e)))].mean(1)
    print(f"{name:52s} {p.mean():.5f} A {p[half].mean():.5f} B {p[~half].mean():.5f}  vs d6 {e.mean():+.5f} [{np.quantile(ci,.025):+.5f},{np.quantile(ci,.975):+.5f}]", flush=True)
for x in pool:
    print(f"single {x:40s} {pf(Z[x]).mean():.5f}")
for x in LS:
    print("corr", x, "vs d128 s42", round(float(np.corrcoef(Z[x], Z[D6[0]])[0, 1]), 4))
ALL = D6 + EXTRA
rep(f"mean all diff ({len(ALL)})", m(ALL))
for x in LS:
    for w in (0.15, 0.25, 0.35, 0.5):
        rep(f"{1-w:.2f} mean all diff + {w} {x[:22]}", (1 - w) * m(ALL) + w * Z[x])
    rep(f"equal mean all diff + ls ({len(ALL)+len(LS)})", m(ALL + LS))
