import numpy as np, polars as pl
K = ["feed_id", "item_id"]; R = "/mnt/data/avito-mlcup/runs/"; W = "/mnt/data/avito-mlcup/work/"
B = [f"nn_s14_d64_b64_s{s}_ft" for s in (42, 43, 44)]; D = [f"nn_s23_d128_b64_lr5e4_s{s}_ft" for s in (42, 43, 44)]
S = [f"nn_s23_d128_b64_lr5e4_s{s}_ft2e5" for s in (45, 46, 47, 48)]
P = ["nn_s23_d128_b64_lr5e4_s42", "nn_s14_d64_b64_s42"]  # before fine-tune
pool = B + D + S + P + ["cb_v1"]
def load(kind):
    f = "oof_val.parquet" if kind == "val" else "pred_test.parquet"
    d = pl.read_parquet(R + "cb_v1/" + f).select(K)
    for r in pool:
        d = d.join(pl.read_parquet(R + r + "/" + f).select(*K, pl.col("score").alias(r)), on=K, validate="1:1")
    cv = W + ("covis/val_all_w5.parquet" if kind == "val" else "covis/test_all_w5.parquet")
    d = d.join(pl.read_parquet(cv).select(*K, "cv_log", "pos_log"), on=K, validate="1:1")
    cols = pool + ["cv_log", "pos_log"]
    d = d.with_columns([((pl.col(c) - pl.col(c).mean().over("feed_id")) / (pl.col(c).std().over("feed_id") + 1e-9)).fill_nan(0) for c in cols])
    return d, cols
for kind in ("val", "test"):
    d, cols = load(kind)
    Z = d.select(cols).to_numpy()
    C = np.corrcoef(Z.T)
    i = {c: k for k, c in enumerate(cols)}
    pair = lambda a, b: C[i[a], i[b]]
    nn = B + D + S
    print(kind, d.height, "rows")
    print(f"  d64 seeds {np.mean([pair(a,b) for a in B for b in B if a<b]):.4f}  d128 ft seeds {np.mean([pair(a,b) for a in D for b in D if a<b]):.4f}  d128 ft2e5 seeds {np.mean([pair(a,b) for a in S for b in S if a<b]):.4f}")
    print(f"  d64 vs d128 {np.mean([pair(a,b) for a in B for b in D]):.4f}  ft vs pre (d128 s42) {pair(D[0], P[0]):.4f}  (d64 s42) {pair(B[0], P[1]):.4f}")
    print(f"  cb vs NN {np.mean([pair('cb_v1', a) for a in nn]):.4f}  cv_log vs NN {np.mean([pair('cv_log', a) for a in nn]):.4f}  pos_log vs NN {np.mean([pair('pos_log', a) for a in nn]):.4f}  cv share nonzero {(d['cv_log'] != 0).mean():.3f}")
