#!/usr/bin/env bash
# Queue 8: after queue7b finishes, train a 384-token history variant of the best recipe (s57 has 256).
# Long feeds / long histories are 29% of feeds; the GRU has to compress 256 events, 384 may help.
# Waits for queue7b.sh (pid 8951). Then s68 + fine-tune lr 2e-5 / 6 epochs with test prediction.
cd /root/avito || exit 1
source env.sh 2>/dev/null || true
export PYTHONPATH=/root/avito/src:${PYTHONPATH:-}
PY=${PY:-/root/gpu-test/.venv/bin/python}
ST=/root/avito/q_seeds.status
echo "$(date +%T) queue8 waiting for queue7b (8951)" >> $ST
while kill -0 8951 2>/dev/null; do sleep 60; done
echo "$(date +%T) queue8 start" >> $ST

ft() {  # run name [extra args]
  local r=$1 n=$2; shift 2
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=6G -p MemorySwapMax=0 \
    $PY -u -m avito.finetune_nn --run "$r" --name "$n" --predict-test --set head_fp32=true "$@" \
    > "${n}.log" 2>&1 \
    && echo "$n DONE" >> $ST || echo "$n FT_FAILED" >> $ST
}

train_ft() {  # name config [extra args]
  local n=$1 cfg=$2; shift 2
  systemd-run --scope -q -p MemoryMax=14G -p MemorySwapMax=0 \
    $PY -u -m avito.train_nn --name "$n" --config "configs/$cfg.json" "$@" \
    > "$n.log" 2>&1 \
    && ft "$n" "${n}_ft2e5" --lr 2e-5 --epochs 6 \
    || echo "$n FAILED" >> $ST
}

train_ft nn_s68_d128_gru_h384 nn_s68_d128_gru_h384
echo "QUEUE8_DONE $(date +%T)" >> $ST
