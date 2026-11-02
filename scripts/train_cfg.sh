#!/usr/bin/env bash
# Train a config and fine-tune it on val (OOF on val, refit on all of val for test). Runs are named after the configs.
#   source env.sh; scripts/train_cfg.sh nn_v3_tail nn_v3_ipw
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
for name in "$@"; do
  systemd-run --scope -q -p MemoryMax=26G -p MemorySwapMax=0 "$PY" -u -m avito.train_nn \
    --name "$name" --config "configs/${name}.json" > "${name}.log" 2>&1
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 "$PY" -u -m avito.finetune_nn \
    --run "$name" --name "${name}_ft" --lr 1e-4 --epochs 6 --predict-test > "${name}_ft.log" 2>&1
done
