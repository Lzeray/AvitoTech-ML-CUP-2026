# Log-linear pooling vs per-feed z-scores. NN members are listwise logits, so centred raw logits are comparable across
# feeds (log-odds); per-feed z throws away how confident a model is in this feed. covis: raw log1p count vs per-feed z
# (with one covered candidate in 96 its z is ~10, whatever the count).
import numpy as np, polars as pl
from avito.metric import ndcg_per_feed
from avito.splits import half_a
K = ["feed_id", "item_id"]; R = "/mnt/data/avito-mlcup/runs/"; W = "/mnt/data/avito-mlcup/work/"
B = [f"nn_s14_d64_b64_s{s}_ft" for s in (42, 43, 44)]; D = [f"nn_s23_d128_b64_lr5e4_s{s}_ft" for s in (42, 43, 44)]
S = [f"nn_s23_d128_b64_lr5e4_s{s}_ft2e5" for s in (45, 46, 47, 48)]
NN = B + D + S
d = pl.read_parquet(R + "cb_v1/oof_val.parquet").select(*K, "target", pl.col("score").alias("cb_v1"))
for r in NN:
    d = d.join(pl.read_parquet(R + r + "/oof_val.parquet").select(*K, pl.col("score").alias(r)), on=K, validate="1:1")
d = d.join(pl.read_parquet(W + "covis/val_all_w5.parquet").select(*K, "cv_log", "pos_log"), on=K, validate="1:1").sort("feed_id", maintain_order=True)
d = d.join(pl.read_parquet(W + "features_v1/val", columns=["feed_id", "item_id", "user_id"]), on=K)
d = d.sort("feed_id", maintain_order=True)
cols = NN + ["cb_v1", "cv_log", "pos_log"]
d = d.with_columns([((pl.col(c) - pl.col(c).mean().over("feed_id")) / (pl.col(c).std().over("feed_id") + 1e-9)).fill_nan(0).alias("z_" + c) for c in cols] +
                   [(pl.col(c) - pl.col(c).mean().over("feed_id")).alias("c_" + c) for c in cols])
f, y = d["feed_id"].to_numpy(), d["target"].to_numpy()
uf, start = np.unique(f, return_index=True)
half = half_a(d["user_id"].to_numpy()[start])
Z = {c: d["z_" + c].to_numpy().astype(float) for c in cols}
C = {c: d["c_" + c].to_numpy().astype(float) for c in cols}
# one global scale per model: mean within-feed std, so a centred logit has unit spread on average
G = {c: C[c] / d.group_by("feed_id").agg(pl.col(c).std()).select(pl.col(c).fill_nan(0).mean()).item() for c in cols}
pf = lambda s: ndcg_per_feed(f, s, y)[1]
def rep(name, s, base):
    p = pf(s); e = p - base; ci = e[np.random.default_rng(0).integers(0, len(e), (1000, len(e)))].mean(1)
    print(f"{name:52s} {p.mean():.5f}  d {e.mean():+.5f} [{np.quantile(ci,.025):+.5f},{np.quantile(ci,.975):+.5f}] A {e[half].mean():+.5f} B {e[~half].mean():+.5f}", flush=True)
mz = sum(Z[x] for x in NN) / 10; mg = sum(G[x] for x in NN) / 10
ex_z = .1 * Z["cb_v1"] + .05 * Z["cv_log"] + .05 * Z["pos_log"]
rec = pf(mz + ex_z); print(f"record (z everywhere) {rec.mean():.5f}")
rep("NN z-sum only", mz, rec)
rep("NN global-scaled logits only", mg, rec)
rep("NN logits + z extras (record weights)", mg + ex_z, rec)
for wc in (0.1, 0.2, 0.3):
    for wv in (0.1, 0.2, 0.3, 0.5):
        rep(f"NN logits + {wc} z(cb) + {wv}*(raw cv_log + raw pos_log)", mg + wc * Z["cb_v1"] + wv * (C["cv_log"] + C["pos_log"]), rec)
for wv in (0.1, 0.2, 0.3, 0.5):
    rep(f"NN z + 0.1 z(cb) + {wv}*(raw cv_log + raw pos_log)", mz + .1 * Z["cb_v1"] + wv * (C["cv_log"] + C["pos_log"]), rec)
rep("NN logits + 0.1 cb global + z covis", mg + .1 * G["cb_v1"] + .05 * Z["cv_log"] + .05 * Z["pos_log"], rec)
