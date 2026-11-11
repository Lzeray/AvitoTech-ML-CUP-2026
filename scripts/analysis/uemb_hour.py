# When is the user embedding computed? If it were a snapshot taken after the feed (e.g. end of day), feeds earlier in
# the day would get an embedding that already saw their clicks: u_cos would rank better in the morning than in the
# evening. f1 is the control. Also: are embeddings of one user identical within a day, and when do they change?
import numpy as np, polars as pl
from avito.metric import ndcg_per_feed
from avito.data import part_files, item_embeddings, flat_list
W = "/mnt/data/avito-mlcup/work/"
def load(split, feeds=None):
    mm = item_embeddings(split); rows = []
    for f in part_files(split):
        d = pl.read_parquet(f, columns=["feed_id", "user_id", "timestamp", "user_embedding", "item_id__embedding_idx", "target", "f1"])
        if feeds is not None:
            d = d.filter(pl.col("feed_id").is_in(feeds))
        if not d.height:
            continue
        U = np.asarray(flat_list(d["user_embedding"])[0], dtype=np.float32).reshape(d.height, 128)
        U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-6)
        ci, co = flat_list(d["item_id__embedding_idx"])
        E = np.zeros((len(ci), 128), np.float32); ok = ci >= 0
        E[ok] = np.asarray(mm[ci[ok]], dtype=np.float32)
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-6)
        fi = np.repeat(np.arange(d.height), np.diff(co))
        rows.append(pl.DataFrame({"feed_id": d["feed_id"].to_numpy()[fi], "user_id": d["user_id"].to_numpy()[fi],
                                  "timestamp": d["timestamp"].to_numpy()[fi], "u_cos": (E * U[fi]).sum(1),
                                  "target": flat_list(d["target"])[0], "f1": flat_list(d["f1"])[0]}))
    return pl.concat(rows)
def report(name, d):
    d = d.sort("feed_id", maintain_order=True)
    jit = 1e-7 * np.random.default_rng(0).random(d.height)
    f, y = d["feed_id"].to_numpy(), d["target"].to_numpy()
    fd = d.group_by("feed_id", maintain_order=True).agg(pl.col("timestamp").first())
    fd = fd.with_columns(((pl.col("timestamp") + 3 * 3600) % 86400 // 3600).alias("hour"))
    for c in ("u_cos", "f1"):
        u, v = ndcg_per_feed(f, d[c].to_numpy() + jit, y)
        assert (u == fd["feed_id"].to_numpy()).all()
        fd = fd.with_columns(pl.Series(c, v))
    fd = fd.with_columns(pl.col("hour").cut([5, 9, 13, 17, 21]).alias("hb"))
    print(name, fd.height, "feeds")
    print(fd.group_by("hb").agg(pl.len(), pl.col("u_cos").mean().round(4), pl.col("f1").mean().round(4)).sort("hb"))
va = load("val"); report("val", va)
rf = pl.read_parquet(W + "random_feeds/train.parquet").filter(pl.col("p_random") > 0.8)["feed_id"]
tr = load("train", rf); report("train random p>0.8", tr)
# identity of one user's embeddings within val
e = []
for f in part_files("val"):
    d = pl.read_parquet(f, columns=["user_id", "timestamp", "user_embedding"]).filter(pl.col("user_id") != 0)
    e.append(d)
e = pl.concat(e).with_columns(((pl.col("timestamp") + 3 * 3600) // 86400).alias("day")).sort("user_id", "timestamp")
m = e.filter(pl.len().over("user_id") > 1)
U = np.asarray(flat_list(m["user_embedding"])[0], dtype=np.float32).reshape(m.height, 128)
uid, day, ts = m["user_id"].to_numpy(), m["day"].to_numpy(), m["timestamp"].to_numpy()
same = uid[1:] == uid[:-1]
eq = (U[1:] == U[:-1]).all(1)
sd = same & (day[1:] == day[:-1])
print("consecutive feeds of one user:", same.sum(), "same day", sd.sum(), "identical embedding same day", (eq & sd).sum(),
      "different days", (same & ~sd).sum(), "identical across days", (eq & same & ~sd).sum())
gap = (ts[1:] - ts[:-1])[sd]
print("same-day gap minutes, identical vs changed:", np.median(gap[eq[sd]]) / 60 if (eq & sd).any() else None, np.median(gap[~eq[sd]]) / 60 if (~eq & sd).any() else None)
