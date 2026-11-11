import numpy as np, polars as pl
from avito.metric import ndcg_per_feed
from avito.data import part_files
K=["feed_id","item_id"]; R="/mnt/data/avito-mlcup/runs/"; W="/mnt/data/avito-mlcup/work/"
B=[f"nn_s14_d64_b64_s{s}_ft" for s in (42,43,44)]; D=[f"nn_s23_d128_b64_lr5e4_s{s}_ft" for s in (42,43,44)]
S=[f"nn_s23_d128_b64_lr5e4_s{s}_ft2e5" for s in (45,46,47,48)]
pool=B+D+S+["cb_v1"]
d=pl.read_parquet(R+"cb_v1/oof_val.parquet").select(*K,"target")
for r in pool: d=d.join(pl.read_parquet(R+r+"/oof_val.parquet").select(*K,pl.col("score").alias(r)),on=K,validate="1:1")
d=d.join(pl.read_parquet(W+"covis/val_all_w5.parquet").select(*K,"cv_log","pos_log"),on=K,validate="1:1").sort("feed_id",maintain_order=True)
cols=pool+["cv_log","pos_log"]
d=d.with_columns([((pl.col(c)-pl.col(c).mean().over("feed_id"))/(pl.col(c).std().over("feed_id")+1e-9)).fill_nan(0).alias("z_"+c) for c in cols])
Z={c:d["z_"+c].to_numpy() for c in cols}
rec=sum(Z[x] for x in B+D+S)/10+.1*Z["cb_v1"]+.05*Z["cv_log"]+.05*Z["pos_log"]
f,y=d["feed_id"].to_numpy(),d["target"].to_numpy()
uf,p=ndcg_per_feed(f,rec,y)
meta=pl.concat([pl.read_parquet(x,columns=["feed_id","user_id","history__item_id","item_id"]) for x in part_files("val")]).with_columns(pl.col("history__item_id").list.len().alias("hl"),pl.col("item_id").list.len().alias("m")).drop("history__item_id","item_id")
t=pl.DataFrame({"feed_id":uf,"ndcg":p}).join(meta,on="feed_id")
t=t.with_columns((pl.col("user_id")==0).alias("anon"),pl.col("hl").cut([0,10,25,50,100,200,255],left_closed=False).alias("hb"))
print(t.group_by("anon").agg(pl.len(),pl.col("ndcg").mean(),pl.col("hl").median(),pl.col("m").median()))
print(t.group_by("hb","anon").agg(pl.len(),pl.col("ndcg").mean()).sort("hb","anon"))
