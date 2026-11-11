import numpy as np, polars as pl
from avito.data import part_files
for split, files in (("val", part_files("val")), ("test", part_files("test")), ("train", part_files("train")[:64])):
    df = pl.concat([pl.read_parquet(f, columns=["feed_id", "user_id", "timestamp", "history__item_id", "item_id"]) for f in files])
    vc = df.group_by("user_id").len().sort("len", descending=True)
    print(split, "feeds", df.height, "users", vc.height, "user_id==0 feeds", df.filter(pl.col("user_id") == 0).height, "top user counts", vc.head(5).rows())
    d = df.sort("user_id", "timestamp").with_columns(pl.col("user_id").shift(1).alias("pu"), pl.col("timestamp").shift(1).alias("pt"), pl.col("history__item_id").shift(1).alias("ph"), pl.col("item_id").shift(1).alias("pc"))
    d = d.filter(pl.col("pu") == pl.col("user_id")).with_columns(((pl.col("timestamp") - pl.col("pt")) / 60).alias("gap_min"))
    near = d.filter(pl.col("gap_min") < 15)
    if near.height:
        near = near.with_columns(
            (pl.col("history__item_id").list.slice(0, 20).list.set_intersection(pl.col("ph").list.slice(0, 20)).list.len()).alias("hist_overlap20"),
            pl.col("item_id").list.set_intersection(pl.col("pc")).list.len().alias("cand_overlap"),
            pl.col("item_id").list.len().alias("m"), pl.col("history__item_id").list.len().alias("hl"), pl.col("ph").list.len().alias("phl"))
        print("  near pairs", near.height, "gap_min median", near["gap_min"].median(), "hist overlap@20 median", near["hist_overlap20"].median(),
              "cand overlap median", near["cand_overlap"].median(), "m median", near["m"].median(), "hist len", near["hl"].median(), near["phl"].median())
        print("  same history exactly:", (near["history__item_id"] == near["ph"]).mean())
