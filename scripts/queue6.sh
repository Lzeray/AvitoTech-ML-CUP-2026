#!/usr/bin/env bash
# Queue 6 (2026-11-16): architecture variants on top of the s57 recipe (best single model family).
# Waits for queue4.sh (real shell pid 1083801). Each item trains 200k steps, then fine-tunes lr 2e-5 / 6 epochs with test.
# s66 = s57 + one history attention block after the GRU (hist_layers 1, 256 tokens; s56 is the same idea with 64).
# s67 = s57 + 2-layer bidirectional GRU (hist_gru_layers 2).
cd /root/avito || exit 1
source env.sh 2>/dev/null || true
export PYTHONPATH=/root/avito/src:${PYTHONPATH:-}
PY=${PY:-/root/gpu-test/.venv/bin/python}
ST=/root/avito/q_seeds.status

echo "$(date +%T) queue6 waiting for queue4 (1083801)..." >> $ST
while kill -0 1083801 2>/dev/null; do sleep 60; done
echo "$(date +%T) queue6 start" >> $ST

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

train_ft nn_s66_d128_gru_h256_attn1 nn_s66_d128_gru_h256_attn1
train_ft nn_s67_d128_gru2_h256 nn_s67_d128_gru2_h256

echo "QUEUE6_DONE $(date +%T)" >> $ST
