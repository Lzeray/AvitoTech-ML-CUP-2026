#!/usr/bin/env bash
# the long-history GRU (nn_s57, 0.39145) is the best single: its seeds replace the s54 / GRU seeds at the end of
# q_night2.sh (stopped as they appear, after nn_s57 s43, until QNIGHT2_DONE)
cd /root/avito; source env.sh
until grep -qE "^nn_s57_d128_gru_h256_s43 " q_seeds.status; do sleep 30; done
until grep -q QNIGHT2_DONE q_seeds.status; do
  for n in nn_s54_d128_diff_ls_s45 nn_s55_d128_gru_s45; do
    p=$(pgrep -f "[a]vito\.train_nn --name $n ")
    [ -n "$p" ] && kill $p && echo "$(date +%T) stopped $n from q_night2" >> q_night3.log
  done
  sleep 0.5
done
train_ft() {  # name config seed
  local n=$1 cfg=$2 seed=$3
  systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 $PY -u -m avito.train_nn --name $n --config configs/$cfg.json --set seed=$seed > $n.log 2>&1 || { echo "$n FAILED" >> q_seeds.status; return; }
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=9G -p MemorySwapMax=0 $PY -u -m avito.finetune_nn --run $n --name ${n}_ft2e5 --lr 2e-5 --epochs 6 --predict-test --set head_fp32=true > ${n}_ft2e5.log 2>&1 && echo "$n DONE" >> q_seeds.status || echo "$n FT_FAILED" >> q_seeds.status
}
train_ft nn_s57_d128_gru_h256_s44 nn_s57_d128_gru_h256 44
train_ft nn_s57_d128_gru_h256_s45 nn_s57_d128_gru_h256 45
echo "QNIGHT3_DONE" >> q_seeds.status
