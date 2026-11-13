#!/usr/bin/env bash
# third screening round, after screen2.sh: directed transitions over histories (avito.transitions, window 20)
cd /root/avito; source env.sh
W=/mnt/data/avito-mlcup/work
until grep -q SCREEN2_DONE screen.status 2>/dev/null; do sleep 30; done
C="tr_log tr_norm rv_log tg_log tg_norm tg_max"
systemd-run --scope -q -p MemoryMax=4G -p MemorySwapMax=0 $PY -m avito.sidecars --split val --flat covis/val_tr_w20_t64.parquet --out tr_sc --cols $C > sc_tr.log 2>&1
F=$($PY -c "import json; print(json.dumps(['tr_sc:' + c for c in '$C'.split()]))")
SC=$($PY -c "
import json, polars as pl
c = '$C'.split(); d = pl.read_parquet('$W/covis/val_tr_w20_t64.parquet', columns=c)
print(json.dumps([float(d[x].filter(d[x] > 0).median() or 1.0) for x in c]))" 2>/dev/null)
bash ./ftx.sh nn_s54_d128_diff_ls_s42 ftx_s54_tr "$F" "$SC" --ft-lr 1e-3
echo "SCREEN3_DONE" >> screen.status
