#!/usr/bin/env bash
# after q_gru.sh: GRU seeds first (the GRU model is the strongest single and carries the blend), then s54 s44 and the
# resume of d64 s45
cd /root/avito; source env.sh
until grep -q QGRU_DONE q_seeds.status; do sleep 20; done
train_ft() {  # name config seed [--resume]
  local n=$1 cfg=$2 seed=$3; shift 3
  systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 $PY -u -m avito.train_nn --name $n --config configs/$cfg.json --set seed=$seed "$@" > $n.log 2>&1 || { echo "$n FAILED" >> q_seeds.status; return; }
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=9G -p MemorySwapMax=0 $PY -u -m avito.finetune_nn --run $n --name ${n}_ft2e5 --lr 2e-5 --epochs 6 --predict-test --set head_fp32=true > ${n}_ft2e5.log 2>&1 && echo "$n DONE" >> q_seeds.status || echo "$n FT_FAILED" >> q_seeds.status
}
train_ft nn_s55_d128_gru_s43 nn_s55_d128_gru 43
train_ft nn_s55_d128_gru_s44 nn_s55_d128_gru 44
train_ft nn_s54_d128_diff_ls_s44 nn_s54_d128_diff_ls 44
cp nn_s52_d64_diff_s45.log nn_s52_d64_diff_s45.log.bak 2>/dev/null
systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 $PY -u -m avito.train_nn --name nn_s52_d64_diff_s45 --config configs/nn_s52_d64_diff.json --set seed=45 --resume >> nn_s52_d64_diff_s45.log 2>&1 && \
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=9G -p MemorySwapMax=0 $PY -u -m avito.finetune_nn --run nn_s52_d64_diff_s45 --name nn_s52_d64_diff_s45_ft2e5 --lr 2e-5 --epochs 6 --predict-test --set head_fp32=true > nn_s52_d64_diff_s45_ft2e5.log 2>&1 && echo "nn_s52_d64_diff_s45 DONE" >> q_seeds.status || echo "nn_s52_d64_diff_s45 FAILED" >> q_seeds.status
echo "QGRU2_DONE" >> q_seeds.status
