"""Position click curve in detected randomized train feeds vs prod feeds vs the PAL learned by nn_s23 d128 s42.

Clicks are normalized by the feed click rate (npos / n), feeds with n >= 40 and at least one click. Run on gpu-box.
"""
import numpy as np, polars as pl, torch
from avito.data import WORK_DIR
rf = pl.read_parquet(WORK_DIR / "random_feeds" / "train.parquet").filter(pl.col("n") >= 40)
files = sorted((WORK_DIR / "features_v1" / "train").glob("*.parquet"))[::2]
d = pl.concat([pl.read_parquet(f, columns=["feed_id", "pos", "target"]) for f in files]).join(rf.select("feed_id", "n", "npos", "p_random"), on="feed_id")
d = d.with_columns(grp=pl.when(pl.col("p_random") > .8).then(pl.lit("rand")).when(pl.col("p_random") < .2).then(pl.lit("prod")).otherwise(None)).drop_nulls("grp").filter(pl.col("npos") > 0)
edges = [0, 1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 128, 300]
d = d.with_columns(b=pl.col("pos").cut(edges[1:], left_closed=True, labels=[str(e) for e in edges]).cast(pl.Utf8).cast(pl.Int32))
t = d.group_by("grp", "b").agg(pl.len(), (pl.col("target") / (pl.col("npos") / pl.col("n"))).mean().alias("ctr")).sort("grp", "b")
ck = torch.load(WORK_DIR.parent / "runs" / "nn_s23_d128_b64_lr5e4_s42" / "best.pt", map_location="cpu")
pal = ck["ema"]["pal.weight"][:, 0].float().numpy()
print("feeds rand", rf.filter(pl.col("p_random") > .8).height, "prod", rf.filter(pl.col("p_random") < .2).height)
print(f"{'pos>=':>6} {'n_rand':>9} {'ctr_rand':>9} {'lnr_rand':>9} {'ctr_prod':>9} {'lnr_prod':>9} {'PAL':>7}")
r = {g: t.filter(pl.col("grp") == g) for g in ("rand", "prod")}
c0 = {g: r[g]["ctr"][0] for g in r}
for i, e in enumerate(edges):
    hi = edges[i + 1] if i + 1 < len(edges) else 300
    row = [r[g].filter(pl.col("b") == e) for g in ("rand", "prod")]
    if row[0].height == 0: continue
    p = pal[e:hi].mean() - pal[0]
    print(f"{e:6d} {row[0]['len'][0]:9d} {row[0]['ctr'][0]:9.4f} {np.log(row[0]['ctr'][0]/c0['rand']):9.3f} {row[1]['ctr'][0]:9.4f} {np.log(row[1]['ctr'][0]/c0['prod']):9.3f} {p:7.3f}")
