# Does fine-tuning on weekday val transfer to weekends? Score the randomized train feeds (p_random > 0.8) with d128 s42
# before (best.pt) and after (refit.pt = fine-tuned on all val) and compare the gain by day of week.
import sys, numpy as np, polars as pl, torch
from avito.data import part_files, item_embeddings, WORK_DIR
from avito.nn_data import Part, collate
from avito.nn_model import Ranker
from avito.train_nn import predict
from avito.metric import ndcg_per_feed
R = WORK_DIR.parent / "runs"
dev = torch.device("cuda")
rf = pl.read_parquet(WORK_DIR / "random_feeds" / "train.parquet").filter(pl.col("p_random") > 0.8)
want = set(rf["feed_id"].to_list())
mm = item_embeddings("train")
batches, ts = [], {}
for f in part_files("train"):
    fid = pl.read_parquet(f, columns=["feed_id"])["feed_id"].to_numpy()
    sel = np.flatnonzero(np.isin(fid, rf["feed_id"].to_numpy()))
    if not len(sel):
        continue
    p = Part(f, 256)
    n_c = p.c_off[sel + 1] - p.c_off[sel]
    sel = sel[np.argsort(-n_c, kind="stable")]
    for s in range(0, len(sel), 16):
        batches.append(collate(p, sel[s:s + 16], mm))
    for i in sel:
        ts[int(p.feed_id[i])] = int(p.timestamp[i])
print("feeds", len(ts), "batches", len(batches), flush=True)
out = {}
PRE, FT = sys.argv[1], sys.argv[2]
for tag, path in (("pre", R / PRE / "best.pt"), ("ft", R / FT / "refit.pt")):
    ck = torch.load(path, map_location=dev)
    cfg = dict(ck["cfg"], head_fp32=True)
    m = Ranker(cfg).to(dev); m.load_state_dict(ck["ema"])
    out[tag] = predict(m, batches, dev)
d = out["pre"].select("feed_id", "item_id", "target", pl.col("score").alias("pre")).with_columns(out["ft"]["score"].alias("ft"))
f, y = d["feed_id"].to_numpy(), d["target"].to_numpy()
uf, a = ndcg_per_feed(f, d["pre"].to_numpy(), y)
_, b = ndcg_per_feed(f, d["ft"].to_numpy(), y)
t = pl.DataFrame({"feed_id": uf, "pre": a, "ft": b}).with_columns(pl.col("feed_id").replace_strict(ts, return_dtype=pl.Int64).alias("ts"))
t = t.with_columns(pl.from_epoch(pl.col("ts") + 3 * 3600).alias("t")).with_columns(pl.col("t").dt.weekday().alias("wd"), pl.col("t").dt.date().alias("day"))
t = t.with_columns((pl.col("ft") - pl.col("pre")).alias("gain"), (pl.col("wd") >= 6).alias("weekend"))
def ci(x):
    bs = x[np.random.default_rng(0).integers(0, len(x), (2000, len(x)))].mean(1); return f"{x.mean():+.5f} [{np.quantile(bs,.025):+.5f}, {np.quantile(bs,.975):+.5f}]"
for g, sub in t.group_by("weekend", maintain_order=True):
    print("weekend" if g[0] else "weekday", sub.height, f"pre {sub['pre'].mean():.5f} ft {sub['ft'].mean():.5f} gain {ci(sub['gain'].to_numpy())}")
print(PRE, FT); print(t.group_by("day", "wd").agg(pl.len(), pl.col("pre").mean(), pl.col("ft").mean(), pl.col("gain").mean()).sort("day"))
w, k = t.filter(pl.col("weekend"))["gain"].to_numpy(), t.filter(~pl.col("weekend"))["gain"].to_numpy()
rng = np.random.default_rng(1)
diff = np.array([w[rng.integers(0, len(w), len(w))].mean() - k[rng.integers(0, len(k), len(k))].mean() for _ in range(2000)])
print(f"weekend gain - weekday gain {w.mean() - k.mean():+.5f} [{np.quantile(diff,.025):+.5f}, {np.quantile(diff,.975):+.5f}]")
