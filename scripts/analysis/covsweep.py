import numpy as np, polars as pl
from avito.metric import ndcg_per_feed
from avito.data import part_files
from avito.splits import half_a
K=["feed_id","item_id"]; R="/mnt/data/avito-mlcup/runs/"; W="/mnt/data/avito-mlcup/work/"
B=[f"nn_s14_d64_b64_s{s}_ft" for s in (42,43,44)]; D=[f"nn_s23_d128_b64_lr5e4_s{s}_ft" for s in (42,43,44)]
S=[f"nn_s23_d128_b64_lr5e4_s{s}_ft2e5" for s in (45,46,47,48)]
pool=B+D+S+["cb_v1"]
d=pl.read_parquet(R+"cb_v1/oof_val.parquet").select(*K,"target")
for r in pool: d=d.join(pl.read_parquet(R+r+"/oof_val.parquet").select(*K,pl.col("score").alias(r)),on=K,validate="1:1")
d=d.join(pl.read_parquet(W+"covis/val_all_w5.parquet").select(*K,"cv_log","pos_log"),on=K,validate="1:1").sort("feed_id",maintain_order=True)
cols=pool+["cv_log","pos_log"]
d=d.with_columns([((pl.col(c)-pl.col(c).mean().over("feed_id"))/(pl.col(c).std().over("feed_id")+1e-9)).fill_nan(0).alias("z_"+c) for c in cols])
f,y=d["feed_id"].to_numpy(),d["target"].to_numpy(); uf=np.unique(f)
u=pl.concat([pl.read_parquet(p,columns=["feed_id","user_id"]) for p in part_files("val")]).sort("feed_id")
half=half_a(u["user_id"].to_numpy()[np.searchsorted(u["feed_id"].to_numpy(),uf)])
Z={c:d["z_"+c].to_numpy() for c in cols}
pf=lambda s:ndcg_per_feed(f,s,y)[1]
def rep(name,s,base):
    p=pf(s); e=p-base; ci=e[np.random.default_rng(0).integers(0,len(e),(2000,len(e)))].mean(1)
    print(f"{name:30s} {p.mean():.5f} A {p[half].mean():.5f} B {p[~half].mean():.5f} d {e.mean():+.5f} [{np.quantile(ci,.025):+.5f},{np.quantile(ci,.975):+.5f}] A {e[half].mean():+.5f} B {e[~half].mean():+.5f}",flush=True)
nn=sum(Z[x] for x in B+D+S)/10
rec=nn+.1*Z["cb_v1"]+.05*Z["cv_log"]+.05*Z["pos_log"]; recp=pf(rec)
print(f"record {recp.mean():.5f} A {recp[half].mean():.5f} B {recp[~half].mean():.5f}")
print("cv_log z quantiles", np.quantile(Z["cv_log"],[.5,.9,.99,.999]).round(2), "max", Z["cv_log"].max().round(1), "pos_log", np.quantile(Z["pos_log"],[.5,.9,.99,.999]).round(2), Z["pos_log"].max().round(1))
# percentile rank within feed, centered: (rank-0.5)/n - 0.5, ties averaged
def prank(c):
    t=d.select(pl.col("feed_id"), pl.col(c).rank("average").over("feed_id").alias("r"), pl.len().over("feed_id").alias("n"))
    return ((t["r"]-0.5)/t["n"]-0.5).to_numpy()*np.sqrt(12)
R_={c:prank(c) for c in ("cv_log","pos_log","cb_v1")}
res={}
for kind in ("z","clip2","clip3","rank"):
    for wv in (.03,.05,.08,.12):
        for wc in (0,.05,.1):
            T=lambda c: Z[c] if kind=="z" else (np.clip(Z[c],-2,2) if kind=="clip2" else (np.clip(Z[c],-3,3) if kind=="clip3" else R_[c]))
            res[(kind,wv,wc)]=pf(nn+wc*Z["cb_v1"]+wv*T("cv_log")+wv*T("pos_log"))
best_a=max(res,key=lambda k:res[k][half].mean()); best_b=max(res,key=lambda k:res[k][~half].mean())
for k in sorted(res,key=lambda k:-res[k].mean())[:12]:
    print(k, f"{res[k].mean():.5f} A {res[k][half].mean():.5f} B {res[k][~half].mean():.5f}")
print("chosen on A", best_a, f"-> B {res[best_a][~half].mean():.5f} (record B {recp[~half].mean():.5f})")
print("chosen on B", best_b, f"-> A {res[best_b][half].mean():.5f} (record A {recp[half].mean():.5f})")
rep("best overall vs record", nn+best_a[2]*Z["cb_v1"]+0, recp) if False else None
