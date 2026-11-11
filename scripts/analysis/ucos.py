import numpy as np, polars as pl
from avito.data import part_files, item_embeddings, flat_list
from avito.metric import ndcg_per_feed
from avito.splits import half_a
mm = item_embeddings("val"); rows = []
for f in part_files("val"):
    df = pl.read_parquet(f, columns=["feed_id", "user_id", "user_embedding", "item_id", "item_id__embedding_idx"])
    u = np.asarray(flat_list(df["user_embedding"])[0], np.float32).reshape(df.height, 128)
    un = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
    ci, co = flat_list(df["item_id__embedding_idx"]); iv, _ = flat_list(df["item_id"])
    ok = ci >= 0; e = np.zeros((len(ci), 128), np.float32)
    uq, inv = np.unique(ci[ok], return_inverse=True); e[ok] = np.asarray(mm[uq], np.float32)[inv]
    e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-6)
    row = np.repeat(np.arange(df.height), np.diff(co))
    cos = (e * un[row]).sum(1); cos[~ok] = np.nan
    rows.append(pl.DataFrame({"feed_id": df["feed_id"].to_numpy()[row], "item_id": iv, "ucos": cos}))
uc = pl.concat(rows)
K=["feed_id","item_id"]; R="/mnt/data/avito-mlcup/runs/"; W="/mnt/data/avito-mlcup/work/"
B=[f"nn_s14_d64_b64_s{s}_ft" for s in (42,43,44)]; D=[f"nn_s23_d128_b64_lr5e4_s{s}_ft" for s in (42,43,44)]
S=[f"nn_s23_d128_b64_lr5e4_s{s}_ft2e5" for s in (45,46,47,48)]
pool=B+D+S+["cb_v1"]
d=pl.read_parquet(R+"cb_v1/oof_val.parquet").select(*K,"target")
for r in pool: d=d.join(pl.read_parquet(R+r+"/oof_val.parquet").select(*K,pl.col("score").alias(r)),on=K,validate="1:1")
d=d.join(pl.read_parquet(W+"covis/val_all_w5.parquet").select(*K,"cv_log","pos_log"),on=K,validate="1:1").join(uc,on=K,validate="1:1").sort("feed_id",maintain_order=True)
cols=pool+["cv_log","pos_log","ucos"]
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
recp=pf(rec); print(f"record {recp.mean():.5f}; ucos alone {pf(Z['ucos']).mean():.5f}; corr {np.corrcoef(Z['ucos'],rec)[0,1]:.3f}")
for w in (-.05, .02, .05, .1, .2): rep(f"+{w} ucos", rec+w*Z["ucos"], recp)
