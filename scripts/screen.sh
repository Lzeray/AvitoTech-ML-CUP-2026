#!/usr/bin/env bash
# Screening of val-only signals as fine-tune-only network inputs on top of s54 s42 (one job at a time next to the
# training queue: training 12G + one job here up to 8G = within the owner's 20 GB).
cd /root/avito; source env.sh
W=/mnt/data/avito-mlcup/work
while pgrep -f "[a]vito\.finetune_nn --run nn_s23" >/dev/null; do sleep 15; done
cap() { systemd-run --scope -q -p MemoryMax=$1 -p MemorySwapMax=0 "${@:2}"; }
[ -f $W/covis/val_labeldiff.parquet ] || { POLARS_MAX_THREADS=6 cap 8G $PY -u -m avito.label_diffusion --split val > labeldiff_val.log 2>&1 && echo "labeldiff val DONE" >> screen.status || echo "labeldiff val FAILED" >> screen.status; }
cap 4G $PY -m avito.sidecars --split val --flat knn_val.parquet --out knn_sc --cols knn_max knn_wmean knn_hit knn_lme > sc_knn.log 2>&1
cap 4G $PY -m avito.sidecars --split val --flat covis/val_noise.parquet --out noise_sc --cols noise > sc_noise.log 2>&1
# ft_scale = median of the non-zero values of each column (1 when none)
scales() { $PY -c "
import sys, json, polars as pl
d = pl.read_parquet(sys.argv[1], columns=sys.argv[2:])
print(json.dumps([float(d[c].filter(d[c] > 0).median() or 1.0) for c in sys.argv[2:]]))" "$@" 2>/dev/null; }
feats() { $PY -c "import sys, json; print(json.dumps([sys.argv[1] + ':' + c for c in sys.argv[2:]]))" "$@"; }
B=nn_s54_d128_diff_ls_s42
run() {  # name, sidecar dir, flat file, columns...
  local name=$1 dir=$2 flat=$3; shift 3
  bash ./ftx.sh $B ftx_s54_$name "$(feats $dir "$@")" "$(scales $W/$flat "$@")" --ft-lr 1e-3
}
run noise noise_sc covis/val_noise.parquet noise
run ld labeldiff covis/val_labeldiff.parquet ld_n ld_c ld_e ld_ratio own_n own_c
run knn knn_sc knn_val.parquet knn_max knn_wmean knn_hit knn_lme
run covis covis_sc covis/val_all_w5_df.parquet cv_log cv_max pos_log pos_max
run d2 d2_sc covis/val_diffusion2.parquet df_c_ps it_age
echo "SCREEN_DONE" >> screen.status
