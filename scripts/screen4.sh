#!/usr/bin/env bash
# fourth screening round, after screen3.sh: more members of the diffusion family (avito.diffusion_var)
cd /root/avito; source env.sh
W=/mnt/data/avito-mlcup/work
until grep -q SCREEN3_DONE screen.status 2>/dev/null; do sleep 30; done
POLARS_MAX_THREADS=6 systemd-run --scope -q -p MemoryMax=8G -p MemorySwapMax=0 $PY -u -m avito.diffusion_var --split val > diffvar_val.log 2>&1 && echo "diffvar val DONE" >> screen.status || { echo "diffvar val FAILED" >> screen.status; exit; }
C="dv_b2 dv_b05 dv_e05 dv_hs dv_hy_b2"
F=$($PY -c "import json; print(json.dumps(['diffvar:' + c for c in '$C'.split()]))")
SC=$($PY -c "
import json, polars as pl
c = '$C'.split(); d = pl.read_parquet('$W/covis/val_diffvar.parquet', columns=c)
print(json.dumps([float(d[x].filter(d[x] > 0).median() or 1.0) for x in c]))" 2>/dev/null)
bash ./ftx.sh nn_s54_d128_diff_ls_s42 ftx_s54_dv "$F" "$SC" --ft-lr 1e-3
echo "SCREEN4_DONE" >> screen.status
