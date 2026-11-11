# Probe: train negatives that show up in the histories of the same user's LATER train feeds ("soft positives").
# 20% of users (user_id % 5 == 0). Rate, event type/source of the later event, position dependence, random feeds.
import time, numpy as np, polars as pl
from avito.data import part_files, WORK_DIR
t0 = time.time()
files = part_files("train")
H, C = [], []
for i, f in enumerate(files):
    d = pl.read_parquet(f, columns=["feed_id", "user_id", "timestamp", "item_id", "target", "pos", "history__item_id",
                                    "history__event_type", "history__event_source"]).filter((pl.col("user_id") % 5 == 0) & (pl.col("user_id") != 0))
    C.append(d.select("feed_id", "user_id", "timestamp", "item_id", "target", "pos").explode("item_id", "target", "pos"))
    h = d.select("user_id", "timestamp", "history__item_id", "history__event_type", "history__event_source") \
        .explode("history__item_id", "history__event_type", "history__event_source")
    H.append(h.group_by("user_id", "history__item_id").agg(pl.col("timestamp").max().alias("ts_max"),
             pl.col("history__event_type").sort_by("timestamp").last().alias("et"),
             pl.col("history__event_source").sort_by("timestamp").last().alias("es")))
    if i % 100 == 0:
        print(i, len(files), f"{time.time()-t0:.0f}s", flush=True)
h = pl.concat(H).sort("ts_max").group_by("user_id", "history__item_id").agg(pl.col("ts_max").last(), pl.col("et").last(), pl.col("es").last()) \
    .rename({"history__item_id": "item_id"})
c = pl.concat(C).join(h, on=["user_id", "item_id"], how="left")
c = c.with_columns((pl.col("ts_max").is_not_null() & (pl.col("ts_max") > pl.col("timestamp"))).alias("later"))
rf = pl.read_parquet(WORK_DIR / "random_feeds" / "train.parquet").select("feed_id", "p_random")
c = c.join(rf, on="feed_id", how="left")
print(f"rows {c.height}, feeds {c['feed_id'].n_unique()}, {time.time()-t0:.0f}s", flush=True)
# does the user have any later feed at all?
last_ts = c.group_by("user_id").agg(pl.col("timestamp").max().alias("u_last"))
c = c.join(last_ts, on="user_id").with_columns((pl.col("u_last") > pl.col("timestamp")).alias("has_later_feed"))
s = c.filter(pl.col("has_later_feed"))
print("rows with a later feed of the user", s.height, round(s.height / c.height, 3))
print(s.group_by("target").agg(pl.col("later").mean().alias("later_rate"), pl.len()).sort("target"))
neg = s.filter(pl.col("target") == 0)
pos = s.filter(pl.col("target") == 1)
print("soft positives per real positive", round(neg["later"].sum() / max(pos.height, 1), 3))
for nm, x in (("neg later", neg.filter(pl.col("later"))), ("pos later", pos.filter(pl.col("later")))):
    print(nm, "event_source", x.group_by("es").len().sort("len", descending=True).head(8).rows())
    print(nm, "event_type", x.group_by("et").len().sort("len", descending=True).head(8).rows())
for nm, x in (("all", s), ("random p>0.8", s.filter(pl.col("p_random") > 0.8))):
    t = x.with_columns(pl.col("pos").cut([0, 2, 5, 10, 20, 40, 80]).alias("b")).group_by("b").agg(
        pl.col("target").mean().alias("ctr"), (pl.col("later") & (pl.col("target") == 0)).mean().alias("soft"), pl.len()).sort("b")
    print(nm); print(t)
print(f"DONE {time.time()-t0:.0f}s")
