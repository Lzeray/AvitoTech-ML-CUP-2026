#!/usr/bin/env bash
# Train one config under other seeds and fine-tune each on val. Runs are named <config>_s<seed>.
#   source env.sh; scripts/train_cfg_seeds.sh nn_v4_termw2 43 44
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
cfg="$1"; shift
for seed in "$@"; do
  name="${cfg}_s${seed}"
  systemd-run --scope -q -p MemoryMax=26G -p MemorySwapMax=0 "$PY" -u -m avito.train_nn \
    --name "$name" --config "configs/${cfg}.json" --set "seed=${seed}" > "${name}.log" 2>&1
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 "$PY" -u -m avito.finetune_nn \
    --run "$name" --name "${name}_ft" --lr 1e-4 --epochs 6 --predict-test > "${name}_ft.log" 2>&1
done
