#!/usr/bin/env bash
# after q_gru2.sh: hybrid history encoder, BiGRU then one attention block (nn_s56_d128_gru_attn s42)
cd /root/avito; source env.sh
until grep -q QGRU2_DONE q_seeds.status; do sleep 30; done
n=nn_s56_d128_gru_attn_s42
systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 $PY -u -m avito.train_nn --name $n --config configs/nn_s56_d128_gru_attn.json --set seed=42 > $n.log 2>&1 || { echo "$n FAILED" >> q_seeds.status; exit; }
POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=9G -p MemorySwapMax=0 $PY -u -m avito.finetune_nn --run $n --name ${n}_ft2e5 --lr 2e-5 --epochs 6 --predict-test --set head_fp32=true > ${n}_ft2e5.log 2>&1 && echo "$n DONE" >> q_seeds.status || echo "$n FT_FAILED" >> q_seeds.status
echo "QGRU3_DONE" >> q_seeds.status
