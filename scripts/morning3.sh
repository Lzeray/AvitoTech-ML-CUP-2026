#!/usr/bin/env bash
# 14.11 from 09:00. Trainings one at a time (12G), plus at the start one SAM fine-tune next to them (6G): within the
# owner's 20 GB.
#   SAM fine-tune of the long-history GRU s42 (rho 0.05) against its plain fine-tune 0.39145
#   BiLSTM s42 (resume from 20k) -> GRU-256 s43 -> Mamba-2-style SSD over 256 events s42 -> GRU-256 with Muon s42
#   -> GRU-256 s44 -> GRU-256 s45
cd /root/avito; source env.sh
sleep $(( $(date -d "09:00" +%s) - $(date +%s) ))
echo "$(date +%T) morning3 start" >> q_seeds.status
POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=6G -p MemorySwapMax=0 $PY -u -m avito.finetune_nn --run nn_s57_d128_gru_h256_s42 --name nn_s57_d128_gru_h256_s42_ftsam --lr 2e-5 --epochs 6 --sam 0.05 --predict-test --set head_fp32=true > nn_s57_d128_gru_h256_s42_ftsam.log 2>&1 && echo "ftsam s42 DONE" >> q_seeds.status || echo "ftsam s42 FAILED" >> q_seeds.status &
ft() {
  local n=$1
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=6G -p MemorySwapMax=0 $PY -u -m avito.finetune_nn --run $n --name ${n}_ft2e5 --lr 2e-5 --epochs 6 --predict-test --set head_fp32=true > ${n}_ft2e5.log 2>&1 && echo "$n DONE" >> q_seeds.status || echo "$n FT_FAILED" >> q_seeds.status
}
train_ft() {  # name config seed [--resume]
  local n=$1 cfg=$2 seed=$3; shift 3
  if [ "$1" = "--resume" ]; then
    systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 $PY -u -m avito.train_nn --name $n --config configs/$cfg.json --set seed=$seed --resume >> $n.log 2>&1 && ft $n || echo "$n FAILED" >> q_seeds.status
  else
    systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 $PY -u -m avito.train_nn --name $n --config configs/$cfg.json --set seed=$seed > $n.log 2>&1 && ft $n || echo "$n FAILED" >> q_seeds.status
  fi
}
train_ft nn_s58_d128_lstm_s42 nn_s58_d128_lstm 42 --resume
train_ft nn_s57_d128_gru_h256_s43 nn_s57_d128_gru_h256 43
train_ft nn_s59_d128_ssd_h256_s42 nn_s59_d128_ssd_h256 42
train_ft nn_s60_d128_gru_h256_muon_s42 nn_s60_d128_gru_h256_muon 42
train_ft nn_s57_d128_gru_h256_s44 nn_s57_d128_gru_h256 44
train_ft nn_s57_d128_gru_h256_s45 nn_s57_d128_gru_h256 45
wait
echo "MORNING3_DONE" >> q_seeds.status
