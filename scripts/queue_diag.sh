#!/usr/bin/env bash
# Diagnostic A/B/C from ndcg_research_plan.md, compared on half B of val users, which none of these trains on:
#   nn_v1_ft_half: train stream, then fine-tuning on the other half (for half B: on A only), the baseline
#   nn_v3_valonly: randomized val half A only, from scratch
#   nn_v3_mix20:   train stream with 20% of batches from val half A, for the whole training
# Then LambdaLoss instead of ListMLE, with the usual fine-tuning.
#   source env.sh; scripts/queue_diag.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 "$PY" -u -m avito.finetune_nn \
  --run nn_v1 --name nn_v1_ft_half --lr 1e-4 --epochs 6 --folds 2 --seed 17 > nn_v1_ft_half.log 2>&1
for name in nn_v3_valonly nn_v3_mix20; do
  systemd-run --scope -q -p MemoryMax=26G -p MemorySwapMax=0 "$PY" -u -m avito.train_nn \
    --name "$name" --config "configs/${name}.json" > "${name}.log" 2>&1
done
scripts/train_cfg.sh nn_v3_lambda
