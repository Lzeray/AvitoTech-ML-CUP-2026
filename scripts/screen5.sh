#!/usr/bin/env bash
# fifth screening round, after screen4.sh: hand-made features of the CatBoost models (features_v1) as network inputs
cd /root/avito; source env.sh
W=/mnt/data/avito-mlcup/work
until grep -q SCREEN4_DONE screen.status 2>/dev/null; do sleep 30; done
C="u_cos u_dot s_max s_mean s_top5 s_last1 s_decay c_central c_maxsim cat_cnt cat_cnt20 cat_share cat_first cat_share_feed s_src0 s_type1"
systemd-run --scope -q -p MemoryMax=6G -p MemorySwapMax=0 $PY -m avito.sidecars --split val --flat "features_v1/val/*.parquet" --out fv1_sc --cols $C > sc_fv1.log 2>&1 || { echo "fv1 sidecars FAILED" >> screen.status; exit; }
F=$($PY -c "import json; print(json.dumps(['fv1_sc:' + c for c in '$C'.split()]))")
SC=$($PY -c "
import json, glob, polars as pl
c = '$C'.split(); d = pl.read_parquet(glob.glob('$W/features_v1/val/*.parquet'), columns=c)
d = d.select([pl.col(x) - min(float(d[x].min()), 0.0) for x in c])
print(json.dumps([float(d[x].filter(d[x] > 0).median() or 1.0) for x in c]))" 2>/dev/null)
bash ./ftx.sh nn_s54_d128_diff_ls_s42 ftx_s54_fv1 "$F" "$SC" --ft-lr 1e-3
echo "SCREEN5_DONE" >> screen.status
