#!/usr/bin/env bash
# AutoDebias-lite: position weights follow val half A; fine-tuning with --folds 2 --seed 17 then holds out half B.
# Compare on half B only, with nn_v1_ft_half as the base.
#   source env.sh; scripts/queue_meta.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
name=nn_v3_meta
systemd-run --scope -q -p MemoryMax=26G -p MemorySwapMax=0 "$PY" -u -m avito.train_nn \
  --name "$name" --config "configs/${name}.json" > "${name}.log" 2>&1
POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 "$PY" -u -m avito.finetune_nn \
  --run "$name" --name "${name}_ft_half" --lr 1e-4 --epochs 6 --folds 2 --seed 17 > "${name}_ft_half.log" 2>&1
