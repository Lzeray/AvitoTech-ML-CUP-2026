# Screening fine-tunes against a control: per-feed paired bootstrap of OOF val NDCG, halves A/B, and the effect on the
# blend (0.65 mean of the 8 diffusion NNs + 0.35 run).  python ftx_compare.py <control run> <run>...
import sys, numpy as np, polars as pl
from pathlib import Path
from avito.metric import ndcg_per_feed
from avito.splits import half_a
K = ["feed_id", "item_id"]; R = "/mnt/data/avito-mlcup/runs/"; W = "/mnt/data/avito-mlcup/work/"
ctrl, runs = sys.argv[1], [r for r in sys.argv[2:] if Path(R + r + "/oof_val.parquet").exists()]
D8 = [f"nn_s51_d128_diff_s{s}_ft2e5" for s in range(42, 47)] + [f"nn_s52_d64_diff_s{s}_ft2e5" for s in (42, 43, 44)]
pool = [ctrl] + runs + D8
d = pl.read_parquet(W + "features_v1/val", columns=["feed_id", "item_id", "user_id", "target"])
for r in pool:
    d = d.join(pl.read_parquet(R + r + "/oof_val.parquet").select(*K, pl.col("score").alias(r)), on=K, validate="1:1")
d = d.sort("feed_id", maintain_order=True)
d = d.with_columns([((pl.col(c) - pl.col(c).mean().over("feed_id")) / (pl.col(c).std().over("feed_id") + 1e-9)).fill_nan(0).alias("z_" + c) for c in pool])
f, y = d["feed_id"].to_numpy(), d["target"].to_numpy()
uf, start = np.unique(f, return_index=True); half = half_a(d["user_id"].to_numpy()[start])
Z = {c: d["z_" + c].to_numpy().astype(float) for c in pool}
pf = lambda s: ndcg_per_feed(f, s, y)[1]
m8 = sum(Z[x] for x in D8) / len(D8)
base, bblend = pf(Z[ctrl]), pf(0.65 * m8 + 0.35 * Z[ctrl])
print(f"control {ctrl}: {base.mean():.5f}, in blend {bblend.mean():.5f}")
def ci(e):
    b = e[np.random.default_rng(0).integers(0, len(e), (1000, len(e)))].mean(1)
    return f"{e.mean():+.5f} [{np.quantile(b, .025):+.5f},{np.quantile(b, .975):+.5f}] A {e[half].mean():+.5f} B {e[~half].mean():+.5f}"
for r in runs:
    p, pb = pf(Z[r]), pf(0.65 * m8 + 0.35 * Z[r])
    print(f"{r:28s} single {p.mean():.5f} vs control {ci(p - base)} | blend {pb.mean():.5f} vs control {ci(pb - bblend)}", flush=True)
