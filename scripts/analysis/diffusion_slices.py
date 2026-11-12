# Where does diffusion help? Per-feed gain of "cv_log replaced by 0.05 z(df_u_ps)" and "+0.05 z(df_u_ps)" by slices.
import numpy as np, polars as pl
from avito.metric import ndcg_per_feed
from avito.splits import half_a
K = ["feed_id", "item_id"]; R = "/mnt/data/avito-mlcup/runs/"; W = "/mnt/data/avito-mlcup/work/"
B = [f"nn_s14_d64_b64_s{s}_ft" for s in (42, 43, 44)]; D = [f"nn_s23_d128_b64_lr5e4_s{s}_ft" for s in (42, 43, 44)]
S = [f"nn_s23_d128_b64_lr5e4_s{s}_ft2e5" for s in (45, 46, 47, 48)]
pool = B + D + S + ["cb_v1"]
d = pl.read_parquet(W + "features_v1/val", columns=["feed_id", "item_id", "user_id", "target", "hist_len", "n_cand"])
for r in pool:
    d = d.join(pl.read_parquet(R + r + "/oof_val.parquet").select(*K, pl.col("score").alias(r)), on=K, validate="1:1")
d = d.join(pl.read_parquet(W + "covis/val_all_w5.parquet").select(*K, "cv_log", "pos_log"), on=K, validate="1:1")
dfe = pl.read_parquet(W + "covis/val_diffusion.parquet").select(*K, "df_u_ps")
dfe = dfe.with_columns((pl.col("df_u_ps") / pl.col("df_u_ps").filter(pl.col("df_u_ps") > 0).median()).log1p())
d = d.join(dfe, on=K, validate="1:1").sort("feed_id", maintain_order=True)
zf = lambda c: ((pl.col(c) - pl.col(c).mean().over("feed_id")) / (pl.col(c).std().over("feed_id") + 1e-9)).fill_nan(0)
d = d.with_columns([zf(c).alias("z_" + c) for c in pool + ["cv_log", "pos_log", "df_u_ps"]])
f, y = d["feed_id"].to_numpy(), d["target"].to_numpy()
Z = {c: d["z_" + c].to_numpy().astype(float) for c in pool + ["cv_log", "pos_log", "df_u_ps"]}
nn = sum(Z[x] for x in B + D + S) / 10 + .1 * Z["cb_v1"]
pf = lambda s: ndcg_per_feed(f, s, y)[1]
rp = pf(nn + .05 * Z["cv_log"] + .05 * Z["pos_log"])
e1 = pf(nn + .05 * Z["df_u_ps"] + .05 * Z["pos_log"]) - rp
e2 = pf(nn + .05 * Z["cv_log"] + .05 * Z["pos_log"] + .05 * Z["df_u_ps"]) - rp
fd = d.group_by("feed_id", maintain_order=True).agg(pl.col("user_id").first(), pl.col("hist_len").first(), pl.col("n_cand").first(),
        (pl.col("df_u_ps") > 0).mean().alias("cov"), (pl.col("cv_log") > 0).mean().alias("cv_cov"))
fd = fd.with_columns(pl.Series("e1", e1), pl.Series("e2", e2), pl.Series("half_a", half_a(fd["user_id"].to_numpy())),
                     (pl.col("user_id") == 0).alias("anon"))
pl.Config.set_tbl_rows(40)
for by in ("half_a", "anon", pl.col("hist_len").cut([10, 50, 150, 255]).alias("hist"), pl.col("cov").cut([0.0, 0.1, 0.25, 0.5]).alias("df_cov"),
           pl.col("n_cand").cut([30, 60, 128]).alias("ncand")):
    print(fd.group_by(by).agg(pl.len(), (pl.col("e1").mean() * 1e4).round(1).alias("replace_1e4"), (pl.col("e2").mean() * 1e4).round(1).alias("add_1e4"),
                              (pl.col("e1").std() / pl.len().sqrt() * 1.96e4).round(1).alias("ci1_1e4")).sort(pl.first()))
print("half A anon share", fd.filter(pl.col("half_a"))["anon"].mean(), "half B anon share", fd.filter(~pl.col("half_a"))["anon"].mean())
nz = fd.filter(~pl.col("anon"))
print("without anon: replace", round(nz["e1"].mean() * 1e4, 1), "A", round(nz.filter(pl.col("half_a"))["e1"].mean() * 1e4, 1), "B", round(nz.filter(~pl.col("half_a"))["e1"].mean() * 1e4, 1))
