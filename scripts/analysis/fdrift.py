import numpy as np, polars as pl
from avito.data import part_files
F = ["f1", "f2", "f3", "f4", "f5"]
rows = []
for split, files in (("train", part_files("train")[::32]), ("val", part_files("val")), ("test", part_files("test"))):
    d = pl.concat([pl.read_parquet(f, columns=["timestamp"] + F) for f in files])
    d = d.with_columns(pl.from_epoch(pl.col("timestamp") + 3 * 3600).dt.date().alias("day")).explode(F)
    q = d.select([pl.col(f).mean().alias(f + "_mean") for f in F] + [pl.col(f).std().alias(f + "_std") for f in F] +
                 [pl.col(f).quantile(.5).alias(f + "_p50") for f in F])
    print(split, d.height, {k: round(v, 3) for k, v in q.row(0, named=True).items()})
    if split != "val":
        g = d.group_by("day").agg([pl.col(f).mean().round(3).alias(f) for f in F]).sort("day")
        print(g)
