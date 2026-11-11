import sys, numpy as np, polars as pl
from avito.metric import ndcg_per_feed
from avito.data import part_files
from avito.splits import half_a
K=["feed_id","item_id"]; R="/mnt/data/avito-mlcup/runs/"; W="/mnt/data/avito-mlcup/work/"
B=[f"nn_s14_d64_b64_s{s}" for s in (42,43,44)]; D=[f"nn_s23_d128_b64_lr5e4_s{s}" for s in (42,43,44)]
old=[x+"_ft" for x in B+D]; S=[f"nn_s23_d128_b64_lr5e4_s{s}_ft2e5" for s in (45,46,47,48)]
pool=old+S+["cb_v1"]
d=pl.read_parquet(R+"cb_v1/oof_val.parquet").select(*K,"target")
for r in pool: d=d.join(pl.read_parquet(R+r+"/oof_val.parquet").select(*K,pl.col("score").alias(r)),on=K,validate="1:1")
d=d.join(pl.read_parquet(W+"covis/val_all_w5.parquet").select(*K,"cv_log","pos_log"),on=K,validate="1:1")
kn=pl.read_parquet(sys.argv[1]).drop("target"); F=[c for c in kn.columns if c.startswith(("knn","rnd"))]
d=d.join(kn,on=K,validate="1:1").sort("feed_id",maintain_order=True)
cols=pool+["cv_log","pos_log"]+F
# candidates without an embedding got 0 in every knn/rnd feature: treat them as missing (feed mean), then clip z
miss=pl.col("knn_max")==0
d=d.with_columns([pl.when(miss).then(None).otherwise(pl.col(c)).alias(c) for c in F])
d=d.with_columns([((pl.col(c)-pl.col(c).mean().over("feed_id"))/(pl.col(c).std().over("feed_id")+1e-9)).fill_nan(0).fill_null(0).alias("z_"+c) for c in cols])
d=d.with_columns([pl.col("z_"+c).clip(-3,3) for c in F])
f,y=d["feed_id"].to_numpy(),d["target"].to_numpy(); uf=np.unique(f)
u=pl.concat([pl.read_parquet(p,columns=["feed_id","user_id"]) for p in part_files("val")]).sort("feed_id")
half=half_a(u["user_id"].to_numpy()[np.searchsorted(u["feed_id"].to_numpy(),uf)])
Z={c:d["z_"+c].to_numpy().astype(float) for c in cols}
pf=lambda s:ndcg_per_feed(f,s,y)[1]
def rep(name,s,base):
    p=pf(s); e=p-base; ci=e[np.random.default_rng(0).integers(0,len(e),(2000,len(e)))].mean(1)
    print(f"{name:28s} {p.mean():.5f}  d {e.mean():+.5f} [{np.quantile(ci,.025):+.5f},{np.quantile(ci,.975):+.5f}] A {e[half].mean():+.5f} B {e[~half].mean():+.5f}",flush=True)
m=lambda xs:sum(Z[x] for x in xs)/len(xs)
rec=m(old+S)+.1*Z["cb_v1"]+.05*Z["cv_log"]+.05*Z["pos_log"]; recp=pf(rec); print(f"record {recp.mean():.5f}")
for c in F: print(f"{c:12s} alone {pf(Z[c]).mean():.5f} corr record {np.corrcoef(Z[c],rec)[0,1]:.3f}")
for c in ("knn_wmean","knn_hit","rnd_wmean"):
    for w in (-.02,-.05,-.1):
        rep(f"+{w} {c}", rec+w*Z[c], recp)
