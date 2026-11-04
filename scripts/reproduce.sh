#!/usr/bin/env bash
# Full pipeline of the submissions 20261103_0654_w2base_cb_covis (public 0.37165) and 20261104_2220_w2base_item_recent,
# on the gpu-box setup from CLAUDE.md.
# Needs: AVITO_DATA, AVITO_WORK, PYTHONPATH and PY as in env.sh, packages from requirements-gpu.txt, a GPU with 8 GB.
# Takes about a day when run from scratch. Finished runs are not skipped, so restart it from the step you need:
#   source env.sh; scripts/reproduce.sh [features|covis|catboost|nn|blend|correction]
#
# Seeds and configs are fixed, but GPU training is not bit-exact and the models were trained at different commits, so
# expect scores within seed noise (about 0.001 on val), not an identical file. Only full-train steps need 26 GB of RAM.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
step="${1:-features}"
run_from() {  # true when the requested start is this step or an earlier one
  local order=(features covis catboost nn blend correction) i
  for i in "${order[@]}"; do
    [ "$i" = "$step" ] && return 0
    [ "$i" = "$1" ] && return 1
  done
  return 1
}
big() { systemd-run --scope -q -p MemoryMax=26G -p MemorySwapMax=0 "$@"; }

if run_from features; then
  "$PY" -m avito.features --split train --max-parts 48 --workers 8
  "$PY" -m avito.features --split val --workers 8
  "$PY" -m avito.features --split test --workers 8
fi

if run_from covis; then  # each split reads only earlier splits
  big "$PY" -m avito.covis --split val --sources train --parts 0 --window 5 --top 64 --procs 3
  big "$PY" -m avito.covis --split test --sources train val --parts 0 --window 5 --top 64 --procs 3
fi

if run_from catboost; then
  big "$PY" -m avito.train_gbdt --name cb_v1 --train-parts 48
fi

if run_from nn; then
  # base models. The first one keeps its historical run names: nn_v1 and nn_v1_ft1.
  big "$PY" -u -m avito.train_nn --name nn_v1 --config configs/nn_v1.json
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 "$PY" -u -m avito.finetune_nn \
    --run nn_v1 --name nn_v1_ft1 --lr 1e-4 --epochs 6 --predict-test
  PY="$PY" scripts/train_seeds.sh 43 44
  # terminal clicks with weight 2
  PY="$PY" scripts/train_cfg.sh nn_v4_termw2
  PY="$PY" scripts/train_cfg_seeds.sh nn_v4_termw2 43 44
fi

if run_from blend; then
  "$PY" -m avito.blend_z --runs nn_v4_termw2_ft=2 nn_v4_termw2_s43_ft=2 nn_v4_termw2_s44_ft=2 \
    nn_v1_ft1=1 nn_v1_s43_ft=1 nn_v1_s44_ft=1 cb_v1=0.9 --covis cv_log=0.45 pos_log=0.45 --name w2base_cb_covis --save
  "$PY" -m avito.submission check "$(ls -t submissions/*w2base_cb_covis*.parquet | head -1)"
fi

if run_from correction; then  # val features with about the gap of test, see avito.item_recent
  big "$PY" -u -m avito.item_recent --split val --drop-last-days 5 --name val_gap
  big "$PY" -u -m avito.item_recent --split test
  "$PY" -m avito.residual --feats val_gap --base nn_v4_termw2_ft=1 cb_v1=0.1 --covis cv_log=0.05 pos_log=0.05 \
    --sets both=i_,h_ --save both=item_recent_corr --save-rounds 100
  runs="${AVITO_WORK:-data/work}/../runs/item_recent_corr"
  "$PY" -m avito.add_correction --ranking "$(ls -t submissions/*_w2base_cb_covis.parquet | head -1)" \
    --corr-test "$runs/pred_test.parquet" --name w2base_item_recent \
    --base-std "$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['base_std'])" "$runs/run.json")"
  "$PY" -m avito.submission check "$(ls -t submissions/*_w2base_item_recent.parquet | head -1)"
fi
