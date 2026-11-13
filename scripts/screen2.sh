#!/usr/bin/env bash
# second screening round, after screen.sh: the user's own category / cluster click stats (avito.user_label_stats)
cd /root/avito; source env.sh
W=/mnt/data/avito-mlcup/work
until grep -q SCREEN_DONE screen.status 2>/dev/null; do sleep 30; done
POLARS_MAX_THREADS=6 systemd-run --scope -q -p MemoryMax=8G -p MemorySwapMax=0 $PY -u -m avito.user_label_stats --split val > userstats_val.log 2>&1 && echo "userstats val DONE" >> screen.status || { echo "userstats val FAILED" >> screen.status; exit; }
F='["userstats:uc_n","userstats:uc_c","userstats:uc_e","userstats:uc_ratio","userstats:uk_n","userstats:uk_c","userstats:uk_e","userstats:uk_ratio"]'
SC=$($PY -c "
import json, polars as pl
c = ['uc_n','uc_c','uc_e','uc_ratio','uk_n','uk_c','uk_e','uk_ratio']
d = pl.read_parquet('$W/covis/val_userstats.parquet', columns=c)
print(json.dumps([float(d[x].filter(d[x] > 0).median() or 1.0) for x in c]))" 2>/dev/null)
bash ./ftx.sh nn_s54_d128_diff_ls_s42 ftx_s54_us "$F" "$SC" --ft-lr 1e-3
echo "SCREEN2_DONE" >> screen.status
