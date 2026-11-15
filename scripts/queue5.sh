#!/usr/bin/env bash
# Queue 5 (2026-11-16 morning): fine-tune recipe sensitivity on the best base checkpoint (nn_s57_d128_gru_h256_s42).
# Waits for queue4.sh (pid 1083790). Each item ~8-12 min. Compare OOF val_all with nn_s57_d128_gru_h256_s42_ft2e5
# (0.39145) and ..._ftsam (0.39148): stronger dropout / weight decay / SAM radius 0.02.
cd /root/avito || exit 1
source env.sh 2>/dev/null || true
export PYTHONPATH=/root/avito/src:${PYTHONPATH:-}
PY=${PY:-/root/gpu-test/.venv/bin/python}
ST=/root/avito/q_seeds.status

echo "$(date +%T) queue5 waiting for queue4 (1083790)..." >> $ST
while kill -0 1083790 2>/dev/null; do sleep 60; done
echo "$(date +%T) queue5 start" >> $ST

ft() {  # name [extra args]
  local n=$1; shift
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=6G -p MemorySwapMax=0 \
    $PY -u -m avito.finetune_nn --run nn_s57_d128_gru_h256_s42 --name "$n" --lr 2e-5 --epochs 8 --predict-test "$@" \
    > "${n}.log" 2>&1 \
    && echo "$n DONE" >> $ST || echo "$n FT_FAILED" >> $ST
}

ft nn_s57_d128_gru_h256_s42_ft_drop2 --set dropout=0.2
ft nn_s57_d128_gru_h256_s42_ft_wd1 --set weight_decay=0.1
ft nn_s57_d128_gru_h256_s42_ft_sam2 --epochs 6 --sam 0.02

echo "QUEUE5_DONE $(date +%T)" >> $ST
