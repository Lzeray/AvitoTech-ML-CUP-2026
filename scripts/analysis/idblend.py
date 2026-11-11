import numpy as np, polars as pl
from avito.metric import ndcg_per_feed
from avito.data import part_files
from avito.splits import half_a
K=["feed_id","item_id"]; R="/mnt/data/avito-mlcup/runs/"; W="/mnt/data/avito-mlcup/work/"
B=[f"nn_s14_d64_b64_s{s}_ft" for s in (42,43,44)]; D=[f"nn_s23_d128_b64_lr5e4_s{s}_ft" for s in (42,43,44)]
S=[f"nn_s23_d128_b64_lr5e4_s{s}_ft2e5" for s in (45,46,47,48)]
pool=B+D+S+["cb_v1","nn_s23_d128_b64_lr5e4_s42"]
d=pl.read_parquet(R+"cb_v1/oof_val.parquet").select(*K,"target")
for r in pool: d=d.join(pl.read_parquet(R+r+"/oof_val.parquet").select(*K,pl.col("score").alias(r)),on=K,validate="1:1")
d=d.join(pl.read_parquet(W+"id_best_val.parquet").select(*K,pl.col("score").alias("idm")),on=K,validate="1:1")
d=d.join(pl.read_parquet(W+"covis/val_all_w5.parquet").select(*K,"cv_log","pos_log"),on=K,validate="1:1").sort("feed_id",maintain_order=True)
cols=pool+["idm","cv_log","pos_log"]
d=d.with_columns([((pl.col(c)-pl.col(c).mean().over("feed_id"))/(pl.col(c).std().over("feed_id")+1e-9)).fill_nan(0).alias("z_"+c) for c in cols])
f,y=d["feed_id"].to_numpy(),d["target"].to_numpy(); uf=np.unique(f)
u=pl.concat([pl.read_parquet(p,columns=["feed_id","user_id"]) for p in part_files("val")]).sort("feed_id")
half=half_a(u["user_id"].to_numpy()[np.searchsorted(u["feed_id"].to_numpy(),uf)])
Z={c:d["z_"+c].to_numpy() for c in cols}
pf=lambda s:ndcg_per_feed(f,s,y)[1]
def rep(name,s,base):
    p=pf(s); e=p-base; ci=e[np.random.default_rng(0).integers(0,len(e),(2000,len(e)))].mean(1)
    print(f"{name:36s} {p.mean():.5f} d {e.mean():+.5f} [{np.quantile(ci,.025):+.5f},{np.quantile(ci,.975):+.5f}] A {e[half].mean():+.5f} B {e[~half].mean():+.5f}",flush=True)
pre=pf(Z["nn_s23_d128_b64_lr5e4_s42"]); print(f"d128 s42 pre-ft {pre.mean():.5f}; id best {pf(Z['idm']).mean():.5f}; corr {np.corrcoef(Z['idm'],Z['nn_s23_d128_b64_lr5e4_s42'])[0,1]:.4f}")
rep("id best vs d128 s42 pre-ft", Z["idm"], pre)
rep("pre-ft d128: s42 + id (2-mix) vs s42", (Z["idm"]+Z["nn_s23_d128_b64_lr5e4_s42"])/2, pre)
m=lambda xs:sum(Z[x] for x in xs)/len(xs); ex=.1*Z["cb_v1"]+.05*Z["cv_log"]+.05*Z["pos_log"]
recp=pf(m(B+D+S)+ex); print(f"record {recp.mean():.5f}")
for w in (1/11, .15, .25):
    rep(f"record + id best w={w:.2f}", (1-w)*m(B+D+S)+w*Z["idm"]+ex, recp)
