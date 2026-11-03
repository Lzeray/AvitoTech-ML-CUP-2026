#!/usr/bin/env bash
# Self-supervised pretraining on histories, then the usual training from these weights and fine-tuning on val.
#   source env.sh; scripts/queue_pre.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
systemd-run --scope -q -p MemoryMax=26G -p MemorySwapMax=0 "$PY" -u -m avito.pretrain_hist \
  --name hist_pre --config configs/nn_v6_pre.json --steps 100000 > hist_pre.log 2>&1
scripts/train_cfg.sh nn_v6_pre
