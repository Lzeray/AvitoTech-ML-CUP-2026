import numpy as np, polars as pl, os
from avito.data import part_files, flat_list
from avito.metric import ndcg
DATA = os.environ["AVITO_DATA"]
# (a) sample_submission row order vs list order of test impressions
ss = pl.read_parquet(f"{DATA}/sample_submission.parquet")
te = pl.concat([pl.read_parquet(f, columns=["feed_id", "item_id"]) for f in part_files("test")])
ex = te.with_columns(pl.int_ranges(0, pl.col("item_id").list.len()).alias("li")).explode("item_id", "li")
ss = ss.with_row_index("ss_row").join(ex, on=["feed_id", "item_id"], how="left")
ss = ss.with_columns((pl.col("ss_row") - pl.col("ss_row").min().over("feed_id")).alias("ss_pos"))
print("sample_submission rows", ss.height, "feeds contiguous:", ss.group_by("feed_id").agg((pl.col("ss_row").max() - pl.col("ss_row").min() + 1 == pl.len()).alias("c"))["c"].mean())
print("ss order == list order share:", (ss["ss_pos"] == ss["li"]).mean(), "spearman:", ss.select(pl.corr("ss_pos", "li", method="spearman")).item())
# (b) val: is the list index informative within feeds of the same length? estimate CTR per (M, index) on half, score the other half
va = pl.concat([pl.read_parquet(f, columns=["feed_id", "target"]) for f in part_files("val")])
va = va.with_columns(pl.col("target").list.len().alias("M"), pl.int_ranges(0, pl.col("target").list.len()).alias("li")).explode("target", "li")
va = va.with_columns((pl.col("feed_id") % 2).alias("h"))
res = []
for h in (0, 1):
    st = va.filter(pl.col("h") != h).group_by("M", "li").agg(((pl.col("target") > 0).sum() + 0.5).alias("p"), (pl.len() + 30).alias("n"))
    ev = va.filter(pl.col("h") == h).join(st, on=["M", "li"], how="left").with_columns((pl.col("p") / pl.col("n")).fill_null(0).alias("s"))
    rng = np.random.default_rng(h)
    s = ev["s"].to_numpy() + rng.random(ev.height) * 1e-9
    r = rng.random(ev.height)
    res.append((ndcg(ev["feed_id"].to_numpy(), s, ev["target"].to_numpy()), ndcg(ev["feed_id"].to_numpy(), r, ev["target"].to_numpy())))
print("val per-(M,index) CTR score vs random:", res)
# chi-square of positives per index within each M (M with >= 60 feeds)
chi, dof = 0.0, 0
for (M,), g in va.group_by("M"):
    nf = g["feed_id"].n_unique()
    if nf < 60:
        continue
    k = g.group_by("li").agg((pl.col("target") > 0).sum().alias("k"))["k"].to_numpy().astype(float)
    e = k.sum() / M
    chi += ((k - e) ** 2 / max(e, 1e-9)).sum(); dof += M - 1
print(f"chi2 {chi:.0f} on dof {dof} (null mean = dof, sd = {np.sqrt(2*dof):.0f})")
