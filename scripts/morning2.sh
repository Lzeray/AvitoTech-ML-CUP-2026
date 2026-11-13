#!/usr/bin/env bash
# 14.11 from 09:00: resume the BiLSTM (nn_s58 s42, paused at 22k, last.pt 20k), then seeds 43-45 of the long-history
# GRU (nn_s57). One training at a time: 12G + fine-tune 9G, within the owner's 20 GB.
cd /root/avito; source env.sh
sleep $(( $(date -d "09:00" +%s) - $(date +%s) ))
echo "$(date +%T) morning2 start" >> q_seeds.status
ft() {
  local n=$1
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=9G -p MemorySwapMax=0 $PY -u -m avito.finetune_nn --run $n --name ${n}_ft2e5 --lr 2e-5 --epochs 6 --predict-test --set head_fp32=true > ${n}_ft2e5.log 2>&1 && echo "$n DONE" >> q_seeds.status || echo "$n FT_FAILED" >> q_seeds.status
}
n=nn_s58_d128_lstm_s42
systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 $PY -u -m avito.train_nn --name $n --config configs/nn_s58_d128_lstm.json --set seed=42 --resume >> $n.log 2>&1 && ft $n || echo "$n FAILED" >> q_seeds.status
for s in 43 44 45; do
  n=nn_s57_d128_gru_h256_s$s
  systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 $PY -u -m avito.train_nn --name $n --config configs/nn_s57_d128_gru_h256.json --set seed=$s > $n.log 2>&1 && ft $n || echo "$n FAILED" >> q_seeds.status
done
echo "MORNING2_DONE" >> q_seeds.status
