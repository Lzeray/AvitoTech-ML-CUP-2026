# Probe: is the candidate in the user's OLDER history (histories of the same user's train feeds), which a 256-event
# history may have cut off? Coverage and click rate on val; coverage on test (sources train + val).
import time, numpy as np, polars as pl
from avito.data import part_files
t0 = time.time()
TG = [0, 1, 3, 10]
def cands(split):
    return pl.concat([pl.read_parquet(f, columns=["feed_id", "user_id", "timestamp", "item_id"] + (["target"] if split == "val" else []))
                      for f in part_files(split)])
def hist_of(split, users):
    out = []
    for f in part_files(split):
        d = pl.read_parquet(f, columns=["user_id", "timestamp", "history__item_id", "history__event_source"]).filter(
            pl.col("user_id").is_in(users) & (pl.col("user_id") != 0))
        if d.height:
            d = d.explode("history__item_id", "history__event_source")
            out.append(d.group_by("user_id", "history__item_id").agg(
                pl.len().alias("n"), pl.col("history__event_source").is_in(TG).sum().alias("ntg"),
                pl.col("timestamp").max().alias("ts")))
    return pl.concat(out).group_by("user_id", "history__item_id").agg(pl.col("n").sum(), pl.col("ntg").sum(), pl.col("ts").max()) \
        .rename({"history__item_id": "item_id"})
for split, srcs in (("val", ["train"]), ("test", ["train", "val"])):
    c = cands(split)
    users = c["user_id"].unique().to_list()
    h = pl.concat([hist_of(s, users) for s in srcs]).group_by("user_id", "item_id").agg(pl.col("n").sum(), pl.col("ntg").sum(), pl.col("ts").max())
    print(split, "old history rows", h.height, f"{time.time()-t0:.0f}s", flush=True)
    own = pl.concat([pl.read_parquet(f, columns=["feed_id", "history__item_id"]) for f in part_files(split)]).explode("history__item_id") \
        .rename({"history__item_id": "item_id"}).unique().with_columns(pl.lit(1).alias("own"))
    e = c.explode(*(["item_id", "target"] if split == "val" else ["item_id"])).join(h, on=["user_id", "item_id"], how="left") \
        .join(own, on=["feed_id", "item_id"], how="left")
    e = e.with_columns(pl.col("n").fill_null(0), pl.col("ntg").fill_null(0), pl.col("own").fill_null(0))
    print(split, "candidates", e.height, "in own history", e["own"].sum(), "in old history", (e["n"] > 0).sum(),
          f"({(e['n'] > 0).mean():.4f}); with target-like old event {(e['ntg'] > 0).sum()}; feeds touched",
          e.filter(pl.col("n") > 0)["feed_id"].n_unique(), flush=True)
    if split == "val":
        for name, m in (("not in old", e["n"] == 0), ("in old", e["n"] > 0), ("in old, target-like", e["ntg"] > 0),
                        ("in old, other only", (e["n"] > 0) & (e["ntg"] == 0)), ("old n>=3", e["n"] >= 3)):
            s = e.filter(m)
            print(f"  {name:22s} rows {s.height:8d} CTR {s['target'].gt(0).mean() if s.height else float('nan'):.4f}", flush=True)
        pos = e.filter(pl.col("target") > 0)
        print("  share of positives covered", round(float((pos["n"] > 0).mean()), 4), flush=True)
print(f"DONE {time.time()-t0:.0f}s")
