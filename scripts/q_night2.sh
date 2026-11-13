#!/usr/bin/env bash
# replaces the tail of q_night.sh after the long-history GRU: BiLSTM history encoder first (nn_s58), then a second seed
# of the long-history GRU, then seeds of s54 and GRU. The jobs q_night.sh starts after nn_s57 are stopped as they
# appear, until it reports QNIGHT_DONE.
cd /root/avito; source env.sh
until grep -qE "^nn_s57_d128_gru_h256_s42 " q_seeds.status; do sleep 20; done
until grep -q QNIGHT_DONE q_seeds.status; do
  for n in nn_s54_d128_diff_ls_s45 nn_s55_d128_gru_s45 nn_s56_d128_gru_attn_s43; do
    p=$(pgrep -f "[a]vito\.train_nn --name $n ")
    [ -n "$p" ] && kill $p && echo "$(date +%T) stopped $n from q_night" >> q_night2.log
  done
  sleep 0.5
done
train_ft() {  # name config seed
  local n=$1 cfg=$2 seed=$3
  systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 $PY -u -m avito.train_nn --name $n --config configs/$cfg.json --set seed=$seed > $n.log 2>&1 || { echo "$n FAILED" >> q_seeds.status; return; }
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=9G -p MemorySwapMax=0 $PY -u -m avito.finetune_nn --run $n --name ${n}_ft2e5 --lr 2e-5 --epochs 6 --predict-test --set head_fp32=true > ${n}_ft2e5.log 2>&1 && echo "$n DONE" >> q_seeds.status || echo "$n FT_FAILED" >> q_seeds.status
}
train_ft nn_s58_d128_lstm_s42 nn_s58_d128_lstm 42
train_ft nn_s57_d128_gru_h256_s43 nn_s57_d128_gru_h256 43
train_ft nn_s54_d128_diff_ls_s45 nn_s54_d128_diff_ls 45
train_ft nn_s55_d128_gru_s45 nn_s55_d128_gru 45
echo "QNIGHT2_DONE" >> q_seeds.status
