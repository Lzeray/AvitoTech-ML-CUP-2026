import numpy as np, polars as pl
from avito.data import part_files, item_embeddings, flat_list, WORK_DIR
from avito.metric import ndcg
rf = pl.read_parquet(WORK_DIR / "random_feeds" / "train.parquet").select("feed_id", "p_random")
def load(split, files):
    mm = item_embeddings(split); out = []
    for f in files:
        df = pl.read_parquet(f, columns=["feed_id", "timestamp", "user_id", "user_embedding", "item_id__embedding_idx", "target"])
        u = np.asarray(flat_list(df["user_embedding"])[0], dtype=np.float32).reshape(df.height, 128)
        un = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
        ci, co = flat_list(df["item_id__embedding_idx"]); y, _ = flat_list(df["target"])
        ok = ci >= 0
        e = np.zeros((len(ci), 128), np.float32)
        uq, inv = np.unique(ci[ok], return_inverse=True); e[ok] = np.asarray(mm[uq], np.float32)[inv]
        e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-6)
        row = np.repeat(np.arange(df.height), np.diff(co))
        cos = (e * un[row]).sum(1); cos[~ok] = np.nan
        out.append(pl.DataFrame({"feed_id": df["feed_id"].to_numpy()[row], "user_id": df["user_id"].to_numpy()[row], "ts": df["timestamp"].to_numpy()[row], "cos": cos, "y": y}))
        out[-1] = out[-1].with_columns(pl.lit(0).alias("k"))
    return pl.concat(out), [u, df]
def auc_within(d):
    # mean over feeds of P(cos_pos > cos_neg)
    d = d.drop_nulls("cos").filter(pl.col("cos").is_not_nan()).with_columns(pl.col("cos").rank().over("feed_id").alias("r"), pl.len().over("feed_id").alias("n"), (pl.col("y") > 0).sum().over("feed_id").alias("np"))
    g = d.filter((pl.col("y") > 0) & (pl.col("np") < pl.col("n"))).group_by("feed_id").agg(((pl.col("r").sum() - pl.col("np").first() * (pl.col("np").first() + 1) / 2) / (pl.col("np").first() * (pl.col("n").first() - pl.col("np").first()))).alias("auc"))
    return g["auc"].mean(), g.height
va, _ = load("val", part_files("val"))
f, s, y = va["feed_id"].to_numpy(), np.nan_to_num(va["cos"].to_numpy(), nan=-1), va["y"].to_numpy()
print("val  u_cos NDCG", round(ndcg(f, s, y), 5), "AUC", auc_within(va))
tr, _ = load("train", part_files("train")[:24])
tr = tr.join(rf, on="feed_id", how="left")
for name, sub in (("train all", tr), ("train random p>0.8", tr.filter(pl.col("p_random") > 0.8)), ("train prod p<0.2", tr.filter(pl.col("p_random") < 0.2))):
    f, s, y = sub["feed_id"].to_numpy(), np.nan_to_num(sub["cos"].to_numpy(), nan=-1), sub["y"].to_numpy()
    print(name, sub["feed_id"].n_unique(), "u_cos NDCG", round(ndcg(f, s, y), 5), "AUC", auc_within(sub))
# by train day
t = tr.with_columns(pl.from_epoch(pl.col("ts") + 3 * 3600).dt.date().alias("day"))
for (day,), sub in sorted(t.group_by("day"), key=lambda x: x[0]):
    print(day, "AUC", round(auc_within(sub)[0], 4), sub["feed_id"].n_unique())
