# Residual LightGBM over the record on val: init_score = record (scaled), all v1 features + covis, 5 user folds.
# Which features does it use, and does OOF beat the record in both halves?
import numpy as np, polars as pl, lightgbm as lgb
from avito.metric import ndcg_per_feed
from avito.splits import half_a
K = ["feed_id", "item_id"]; R = "/mnt/data/avito-mlcup/runs/"; W = "/mnt/data/avito-mlcup/work/"
B = [f"nn_s14_d64_b64_s{s}_ft" for s in (42, 43, 44)]; D = [f"nn_s23_d128_b64_lr5e4_s{s}_ft" for s in (42, 43, 44)]
S = [f"nn_s23_d128_b64_lr5e4_s{s}_ft2e5" for s in (45, 46, 47, 48)]
pool = B + D + S + ["cb_v1"]
d = pl.read_parquet(W + "features_v1/val")
for r in pool:
    d = d.join(pl.read_parquet(R + r + "/oof_val.parquet").select(*K, pl.col("score").alias(r)), on=K, validate="1:1")
d = d.join(pl.read_parquet(W + "covis/val_all_w5.parquet"), on=K, validate="1:1").sort("feed_id", maintain_order=True)
z = lambda c: ((pl.col(c) - pl.col(c).mean().over("feed_id")) / (pl.col(c).std().over("feed_id") + 1e-9)).fill_nan(0)
d = d.with_columns((sum(z(x) for x in pool[:-1]) / 10 + .1 * z("cb_v1") + .05 * z("cv_log") + .05 * z("pos_log")).alias("rec"))
drop = set(K + ["user_id", "timestamp", "target", "rec"] + pool)
feats = [c for c in d.columns if c not in drop]
X = d.select(feats).to_numpy().astype(np.float32)
f, y = d["feed_id"].to_numpy(), d["target"].to_numpy()
rec = d["rec"].to_numpy()
uf, start, cnt = np.unique(f, return_index=True, return_counts=True)
user = d["user_id"].to_numpy()[start]
fold_feed = (user.astype(np.int64) * 2654435761 % 2**32) % 5
fold = np.repeat(fold_feed, cnt)
half = half_a(user)
base = ndcg_per_feed(f, rec, y)[1]
print(f"record {base.mean():.5f}; {len(feats)} features", flush=True)
P = {"objective": "lambdarank", "lambdarank_truncation_level": 30, "learning_rate": 0.03, "num_leaves": 7, "min_data_in_leaf": 500,
     "feature_fraction": 0.5, "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 20, "num_threads": 8, "verbose": -1, "seed": 17}
for scale in (1.0, 3.0):
    oof = {r: np.zeros(len(y)) for r in (25, 50, 100, 200, 400)}
    imp = np.zeros(len(feats))
    for k in range(5):
        tr, te = fold != k, fold == k
        gtr = np.unique(f[tr], return_counts=True)[1]
        ds = lgb.Dataset(X[tr], y[tr], group=gtr, init_score=scale * rec[tr], free_raw_data=False)
        m = lgb.train(P, ds, num_boost_round=400)
        imp += m.feature_importance("gain")
        for r in oof:
            oof[r][te] = scale * rec[te] + m.predict(X[te], num_iteration=r)
    for r, s in oof.items():
        e = ndcg_per_feed(f, s, y)[1] - base
        ci = e[np.random.default_rng(0).integers(0, len(e), (1000, len(e)))].mean(1)
        print(f"scale {scale} rounds {r:3d}: d {e.mean():+.5f} [{np.quantile(ci,.025):+.5f},{np.quantile(ci,.975):+.5f}] A {e[half].mean():+.5f} B {e[~half].mean():+.5f}", flush=True)
    top = np.argsort(-imp)[:15]
    print("top gain:", [(feats[i], round(imp[i] / imp.sum(), 3)) for i in top], flush=True)
