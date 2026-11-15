#!/usr/bin/env bash
# Queue 4 (2026-11-15 night): waits for post_s45_queue.sh (pid 252882) to finish s61 lambda and s57 seeds 46/47.
# Then: a fine-tune sensitivity check (lr 1e-5, 10 epochs), then s62 set_pl, s64 d192, s65 cand_layers 2.
# Status: /root/avito/q_seeds.status, one line per finished item.
cd /root/avito || exit 1
source env.sh 2>/dev/null || true
export PYTHONPATH=/root/avito/src:${PYTHONPATH:-}
PY=${PY:-/root/gpu-test/.venv/bin/python}
ST=/root/avito/q_seeds.status

echo "$(date +%T) queue4 waiting for post_s45_queue (252882)..." >> $ST
while kill -0 252882 2>/dev/null; do sleep 60; done
echo "$(date +%T) queue4 start" >> $ST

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

# 1) does a lower fine-tune lr reach more epochs / a higher OOF? (about 15 min)
ft nn_s57_d128_gru_h256_s43 nn_s57_d128_gru_h256_s43_ft1e5e10 --lr 1e-5 --epochs 10
# 2) metric-aligned set-wise Plackett-Luce loss
train_ft nn_s62_d128_gru_h256_setpl_s42 nn_s62_d128_gru_h256_setpl_s42
# 3) capacity: d=192 instead of 128
train_ft nn_s64_d192_gru_h256 nn_s64_d192_gru_h256
# 4) deeper candidate interaction: 2 candidate blocks instead of 1
train_ft nn_s65_d128_gru_h256_cand2 nn_s65_d128_gru_h256_cand2

echo "QUEUE4_DONE $(date +%T)" >> $ST
