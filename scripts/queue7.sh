#!/usr/bin/env bash
# Queue 7 (2026-11-16 afternoon): single chain after the manual stop.
#   1) resume nn_s57_d128_gru_h256_s46 (interrupted at ~89.8k/200k) and fine-tune it
#   2) train seed 47 of the same recipe and fine-tune
#   3) former queue4: ft sensitivity (lr 1e-5, 10 epochs) on s57_s43, s62 set_pl, s64 d192, s65 cand_layers 2
#   4) former queue6: s66 (GRU + 1 history attention block at 256 tokens), s67 (2-layer BiGRU)
# Every train item is followed by ft lr 2e-5 / 6 epochs with test prediction. Status: k_seeds? -> q_seeds.status.
cd /root/avito || exit 1
source env.sh 2>/dev/null || true
export PYTHONPATH=/root/avito/src:${PYTHONPATH:-}
PY=${PY:-/root/gpu-test/.venv/bin/python}
ST=/root/avito/q_seeds.status
echo "$(date +%T) QUEUE7 start" >> $ST

ft() {  # run name [extra args]
  local r=$1 n=$2; shift 2
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=6G -p MemorySwapMax=0 \
    $PY -u -m avito.finetune_nn --run "$r" --name "$n" --predict-test --set head_fp32=true "$@" \
    > "${n}.log" 2>&1 \
    && echo "$n DONE" >> $ST || echo "$n FT_FAILED" >> $ST
}

train_ft() {  # name config [extra args]
  local n=$1 cfg=$2; shift 2
  systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 \
    $PY -u -m avito.train_nn --name "$n" --config "configs/$cfg.json" "$@" \
    > "$n.log" 2>&1 \
    && ft "$n" "${n}_ft2e5" --lr 2e-5 --epochs 6 \
    || echo "$n FAILED" >> $ST
}

# 1) resume interrupted seed 46 (last.pt at ~89.8k steps)
systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 \
  $PY -u -m avito.train_nn --name nn_s57_d128_gru_h256_s46 --config configs/nn_s57_d128_gru_h256.json \
  --set seed=46 --resume >> nn_s57_d128_gru_h256_s46.log 2>&1 \
  && ft nn_s57_d128_gru_h256_s46 nn_s57_d128_gru_h256_s46_ft2e5 --lr 2e-5 --epochs 6 \
  || echo "nn_s57_d128_gru_h256_s46 RESUME_FAILED" >> $ST

# 2) seed 47
train_ft nn_s57_d128_gru_h256_s47 nn_s57_d128_gru_h256 --set seed=47

# 3) queue4 items
ft nn_s57_d128_gru_h256_s43 nn_s57_d128_gru_h256_s43_ft1e5e10 --lr 1e-5 --epochs 10
train_ft nn_s62_d128_gru_h256_setpl_s42 nn_s62_d128_gru_h256_setpl_s42
train_ft nn_s64_d192_gru_h256 nn_s64_d192_gru_h256
train_ft nn_s65_d128_gru_h256_cand2 nn_s65_d128_gru_h256_cand2

# 4) queue6 items
train_ft nn_s66_d128_gru_h256_attn1 nn_s66_d128_gru_h256_attn1
train_ft nn_s67_d128_gru2_h256 nn_s67_d128_gru2_h256

echo "QUEUE7_DONE $(date +%T)" >> $ST
