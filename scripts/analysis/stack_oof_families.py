# Stacking check (2026-11-07): LightGBM lambdarank on val OOF of all model families, 5 user folds. Result in docs/EXPERIMENTS.md: worse than equal weights.
# Run on gpu-box: PYTHONPATH=src python scripts/analysis/stack_oof_families.py
import numpy as np, polars as pl, lightgbm as lgb, sys
from avito.metric import ndcg_per_feed
from avito.data import part_files
from avito.splits import user_folds
from avito.splits import half_a
K=["feed_id","item_id"]; R="/mnt/data/avito-mlcup/runs/"; W="/mnt/data/avito-mlcup/work/"
S3=["_s42","_s43","_s44"]
FAM={"b64":[f"nn_s14_d64_b64{s}_ft" for s in S3],"d128":[f"nn_s23_d128_b64_lr5e4{s}_ft" for s in S3],
     "hd20":[f"nn_s26_d128_b64_lr5e4_hd20{s}_ft" for s in S3[:2]],"h256":[f"nn_s24_d128_b64_lr5e4_h256{s}_ft" for s in S3[:2]],
     "aug3":[f"nn_s28_d128_b64_lr5e4_aug3{s}_ft" for s in S3[:2]],"lr5e4":[f"nn_s20_d64_b64_lr5e4{s}_ft" for s in S3],
     "l400":["nn_s11_d64_long400_ft","nn_s11_d64_long400_s43_ft","nn_s11_d64_long400_s44_ft"],
     "long":["nn_s8_d64_long_ft","nn_s8_d64_long_s43_ft","nn_s8_d64_long_s44_ft"],
     "mlp":["nn_s4_mlp_ft","nn_s4_mlp_s43_ft","nn_s4_mlp_s44_ft"],"d64":["nn_s1_d64_ft","nn_s1_d64_s43_ft","nn_s1_d64_s44_ft"],
     "cb1":["cb_v1"],"cb2":["cb_v2"],"lgbb":["lgb_v1"],"logr":["logreg_v1"]}
ctx=["n_cand","hist_len","u_cos","u_dot","s_max","s_top5","s_decay","cat_share","cat_cnt","c_central","f1","f2","f3","f4","f5"]
d=pl.read_parquet([str(p) for p in sorted((__import__("pathlib").Path(W)/"features_v1"/"val").glob("*.parquet"))],columns=K+["user_id","target"]+ctx)
for fam,rs in FAM.items():
    for r in rs: d=d.join(pl.read_parquet(R+r+"/oof_val.parquet").select(*K,pl.col("score").alias(r)),on=K,validate="1:1")
d=d.join(pl.read_parquet(W+"covis/val_all_w5.parquet").select(*K,"cv_log","pos_log"),on=K,validate="1:1").sort("feed_id",maintain_order=True)
zc=lambda c:((pl.col(c)-pl.col(c).mean().over("feed_id"))/(pl.col(c).std().over("feed_id")+1e-9)).fill_nan(0)
runs=[r for rs in FAM.values() for r in rs]
d=d.with_columns([zc(c).alias("z_"+c) for c in runs+["cv_log","pos_log"]])
d=d.with_columns([pl.mean_horizontal([f"z_{r}" for r in rs]).alias("F_"+fam) for fam,rs in FAM.items()])
nnf=[f for f in FAM if f not in ("cb1","cb2","lgbb","logr")]
d=d.with_columns(nn_mean=pl.mean_horizontal([f"F_{f}" for f in nnf]))
d=d.with_columns(nn_std=pl.concat_list([f"F_{f}" for f in nnf]).list.std(),
                 nn_rank=(pl.col("nn_mean").rank("average").over("feed_id")/pl.len().over("feed_id")))
d=d.with_columns([zc(c).alias("zx_"+c) for c in ["u_cos","s_max","f1","f2","f3","f4","f5"]])
f,y=d["feed_id"].to_numpy(),d["target"].to_numpy().astype(np.int32)
uf,cnt=np.unique(f,return_counts=True)
Z={c:d[c].to_numpy().astype(float) for c in d.columns if c.startswith(("z_","F_","nn_"))}
ref=(sum(Z[f"z_{r}"] for r in FAM["b64"]+FAM["d128"])/6+.1*Z["z_cb_v1"]+.05*Z["z_cv_log"]+.05*Z["z_pos_log"])
pf=lambda s:ndcg_per_feed(f,s,y)[1]; b=pf(ref)
u=pl.concat([pl.read_parquet(p,columns=["feed_id","user_id"]) for p in part_files("val")])
ha=set(u.filter(pl.Series(half_a(u["user_id"])))["feed_id"].to_list()); half=np.array([x in ha for x in uf])
print(f"ref {b.mean():.5f} A {b[half].mean():.5f} B {b[~half].mean():.5f}",flush=True)
fold=user_folds(d["user_id"].to_numpy(),5,42)
SETS={"fam":[f"F_{x}" for x in FAM]+["z_cv_log","z_pos_log"],
      "fam+agg":[f"F_{x}" for x in FAM]+["z_cv_log","z_pos_log","nn_mean","nn_std","nn_rank"],
      "fam+agg+ctx":[f"F_{x}" for x in FAM]+["z_cv_log","z_pos_log","nn_mean","nn_std","nn_rank"]+ctx+[c for c in d.columns if c.startswith("zx_")]}
P={"objective":"lambdarank","lambdarank_truncation_level":30,"learning_rate":0.02,"num_leaves":7,"min_data_in_leaf":300,
   "feature_fraction":0.6,"bagging_fraction":0.7,"bagging_freq":1,"lambda_l2":20,"num_threads":12,"verbose":-1,"seed":17}
RD=(25,50,100,200,400,800)
rng=np.random.default_rng(0)
def rep(nm,s):
    p=pf(s); e=p-b; ci=e[rng.integers(0,len(e),(2000,len(e)))].mean(1)
    print(f"  {nm:22s} {p.mean():.5f} d {e.mean():+.5f} [{np.quantile(ci,.025):+.5f},{np.quantile(ci,.975):+.5f}] A {e[half].mean():+.5f} B {e[~half].mean():+.5f}",flush=True)
for nm,cols in SETS.items():
    X=np.nan_to_num(d.select(cols).to_numpy().astype(np.float32))
    for mode in ("resid","scratch"):
        oof={r:np.zeros(len(y)) for r in RD}; gain=np.zeros(len(cols))
        for k in range(5):
            tr=fold!=k; g=np.bincount(np.searchsorted(uf,f[tr])); g=g[g>0]
            ds=lgb.Dataset(X[tr],y[tr],group=g,init_score=(ref[tr] if mode=="resid" else None),params={"max_bin":63,"verbose":-1})
            m=lgb.train(P,ds,num_boost_round=max(RD)); gain+=m.feature_importance("gain")
            for r in RD: oof[r][~tr]=(ref[~tr] if mode=="resid" else 0)+m.predict(X[~tr],num_iteration=r)
        print(f"== {nm} / {mode}",flush=True)
        for r in RD: rep(f"rounds {r}",oof[r])
        print("  top:",[(cols[i],int(gain[i])) for i in np.argsort(gain)[::-1][:8]],flush=True)
# simple linear: least-squares-free equal weights over all NN families
rep("equal all fam (lin)",sum(Z[f"F_{x}"] for x in nnf)/len(nnf)+.1*Z["z_cb_v1"]+.05*Z["z_cv_log"]+.05*Z["z_pos_log"])
