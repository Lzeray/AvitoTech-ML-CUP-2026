#!/usr/bin/env bash
# night queue 13-14.11: GRU over the full 256-event history (nn_s57), then seeds for the final blend
cd /root/avito; source env.sh
train_ft() {  # name config seed
  local n=$1 cfg=$2 seed=$3
  systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 $PY -u -m avito.train_nn --name $n --config configs/$cfg.json --set seed=$seed > $n.log 2>&1 || { echo "$n FAILED" >> q_seeds.status; return; }
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=9G -p MemorySwapMax=0 $PY -u -m avito.finetune_nn --run $n --name ${n}_ft2e5 --lr 2e-5 --epochs 6 --predict-test --set head_fp32=true > ${n}_ft2e5.log 2>&1 && echo "$n DONE" >> q_seeds.status || echo "$n FT_FAILED" >> q_seeds.status
}
train_ft nn_s57_d128_gru_h256_s42 nn_s57_d128_gru_h256 42
train_ft nn_s54_d128_diff_ls_s45 nn_s54_d128_diff_ls 45
train_ft nn_s55_d128_gru_s45 nn_s55_d128_gru 45
train_ft nn_s56_d128_gru_attn_s43 nn_s56_d128_gru_attn 43
echo "QNIGHT_DONE" >> q_seeds.status
