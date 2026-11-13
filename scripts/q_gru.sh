#!/usr/bin/env bash
# queue after s54 s43: BiGRU history encoder (nn_s55_d128_gru s42), then s54 s44, then the resume of d64 s45.
# q_seeds.sh skips s54 s44 while a placeholder pred_test exists; it is removed once that queue has ended.
cd /root/avito; source env.sh
R=/mnt/data/avito-mlcup/runs
until grep -q ALL_DONE q_seeds.status; do sleep 30; done
while pgrep -f "[a]vito\.finetune_nn --run nn_s54_d128_diff_ls_s43 |[a]vito\.train_nn --name nn_s54_d128_diff_ls_s43 " >/dev/null; do sleep 30; done
rm -f $R/nn_s54_d128_diff_ls_s44_ft2e5/pred_test.parquet; rmdir $R/nn_s54_d128_diff_ls_s44_ft2e5 2>/dev/null
train_ft() {  # name config seed [--resume]
  local n=$1 cfg=$2 seed=$3; shift 3
  systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 $PY -u -m avito.train_nn --name $n --config configs/$cfg.json --set seed=$seed "$@" >> $n.log 2>&1 || { echo "$n FAILED" >> q_seeds.status; return; }
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=9G -p MemorySwapMax=0 $PY -u -m avito.finetune_nn --run $n --name ${n}_ft2e5 --lr 2e-5 --epochs 6 --predict-test --set head_fp32=true > ${n}_ft2e5.log 2>&1 && echo "$n DONE" >> q_seeds.status || echo "$n FT_FAILED" >> q_seeds.status
}
train_ft nn_s55_d128_gru_s42 nn_s55_d128_gru 42
train_ft nn_s54_d128_diff_ls_s44 nn_s54_d128_diff_ls 44
train_ft nn_s52_d64_diff_s45 nn_s52_d64_diff 45 --resume
echo "QGRU_DONE" >> q_seeds.status
