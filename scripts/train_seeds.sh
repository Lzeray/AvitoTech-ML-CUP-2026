#!/usr/bin/env bash
# Train nn_v1 with the given seeds, each followed by fine-tuning on val (OOF on val, refit on all of val for test).
#   source env.sh; scripts/train_seeds.sh 43 44 45
# Runs one after another: a seed takes ~35 min of training and ~13 min of fine-tuning on gpu-box.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
for seed in "$@"; do
  name="nn_v1_s${seed}"
  systemd-run --scope -q -p MemoryMax=26G -p MemorySwapMax=0 "$PY" -u -m avito.train_nn \
    --name "$name" --config configs/nn_v1.json --set "seed=${seed}" > "${name}.log" 2>&1
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 "$PY" -u -m avito.finetune_nn \
    --run "$name" --name "${name}_ft" --lr 1e-4 --epochs 6 --seed "$seed" --predict-test > "${name}_ft.log" 2>&1
done
