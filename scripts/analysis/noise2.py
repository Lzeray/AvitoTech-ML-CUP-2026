import numpy as np, polars as pl
from avito.data import part_files, item_embeddings, flat_list
from avito.metric import ndcg_per_feed
from avito.splits import half_a
K=["feed_id","item_id"]; R="/mnt/data/avito-mlcup/runs/"; W="/mnt/data/avito-mlcup/work/"
B=[f"nn_s14_d64_b64_s{s}_ft" for s in (42,43,44)]; D=[f"nn_s23_d128_b64_lr5e4_s{s}_ft" for s in (42,43,44)]
S=[f"nn_s23_d128_b64_lr5e4_s{s}_ft2e5" for s in (45,46,47,48)]
pool=B+D+S+["cb_v1"]
d=pl.read_parquet(R+"cb_v1/oof_val.parquet").select(*K,"target")
for r in pool: d=d.join(pl.read_parquet(R+r+"/oof_val.parquet").select(*K,pl.col("score").alias(r)),on=K,validate="1:1")
d=d.join(pl.read_parquet(W+"covis/val_all_w5.parquet").select(*K,"cv_log","pos_log"),on=K,validate="1:1").sort("feed_id",maintain_order=True)
cols=pool+["cv_log","pos_log"]
d=d.with_columns([((pl.col(c)-pl.col(c).mean().over("feed_id"))/(pl.col(c).std().over("feed_id")+1e-9)).fill_nan(0).fill_null(0).clip(-4,4).alias("z_"+c) for c in cols])
f,y=d["feed_id"].to_numpy(),d["target"].to_numpy(); uf=np.unique(f)
u=pl.concat([pl.read_parquet(p,columns=["feed_id","user_id"]) for p in part_files("val")]).sort("feed_id")
half=half_a(u["user_id"].to_numpy()[np.searchsorted(u["feed_id"].to_numpy(),uf)])
Z={c:d["z_"+c].to_numpy() for c in cols}
pf=lambda s:ndcg_per_feed(f,s,y)[1]
def rep(name,s,base):
    p=pf(s); e=p-base; ci=e[np.random.default_rng(0).integers(0,len(e),(2000,len(e)))].mean(1)
    print(f"{name:24s} {p.mean():.5f} d {e.mean():+.5f} [{np.quantile(ci,.025):+.5f},{np.quantile(ci,.975):+.5f}] A {e[half].mean():+.5f} B {e[~half].mean():+.5f}",flush=True)
m=lambda xs:sum(Z[x] for x in xs)/len(xs); rec=m(B+D+S)+.1*Z["cb_v1"]+.05*Z["cv_log"]+.05*Z["pos_log"]
recp=pf(rec); print(f"record {recp.mean():.5f}")
nn=m(B+D+S)
def sens(name, base, n=8):
    bp=pf(base); sd=np.std(base)
    ds=[pf(base+.02*sd*np.random.default_rng(seed).standard_normal(len(base))).mean()-bp.mean() for seed in range(n)]
    # ties: candidates sharing the exact score with another candidate of the same feed
    t=pl.DataFrame({"f":f,"s":base}).group_by("f","s").len()
    print(f"{name:34s} {bp.mean():.5f}  noise 0.02: mean {np.mean(ds):+.5f} min {min(ds):+.5f} max {max(ds):+.5f}; tied rows {(t.filter(pl.col('len')>1)['len'].sum())}", flush=True)
sens("10 NN", nn)
sens("10 NN + 0.1 cb", nn+.1*Z["cb_v1"])
sens("10 NN + 0.05 cv", nn+.05*Z["cv_log"])
sens("10 NN + 0.05 pos", nn+.05*Z["pos_log"])
sens("10 NN + cv + pos", nn+.05*Z["cv_log"]+.05*Z["pos_log"])
sens("record", rec)
for c in ("cb_v1","cv_log","pos_log", B[0], D[0], S[0]):
    t=pl.DataFrame({"f":f,"s":Z[c]}).group_by("f","s").len()
    print(c, "tied rows", t.filter(pl.col("len")>1)["len"].sum(), "distinct per feed (median)", pl.DataFrame({"f":f,"s":Z[c]}).group_by("f").agg(pl.col("s").n_unique()/pl.len())["s"].median())
