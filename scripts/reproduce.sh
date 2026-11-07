#!/usr/bin/env bash
# Full pipeline of the submissions on the gpu-box setup from CLAUDE.md:
#   20261103_0654_w2base_cb_covis (public 0.37165), 20261104_2220_w2base_item_recent,
#   20261105_0027_d64x3_cb_covis (0.37392), 20261105_1234_d64longx3_cb_covis (0.37514), 20261105_1722_d64long400x3_cb_covis,
#   step `simple` also: 20261106_1419_b64x3_d128x3_cb_covis (best public 0.38028, main final candidate).
# Val folds and halves come from configs/splits (frozen polars-1.14.0 hashes, avito.splits), so any polars version works.
# Fine-tuned runs save the refit weights (runs/<name>_ft/refit.pt) next to pred_test.parquet.
# Needs: AVITO_DATA, AVITO_WORK, PYTHONPATH and PY as in env.sh, packages from requirements-gpu.txt, a GPU with 8 GB.
# Takes about a day when run from scratch. Finished runs are not skipped, so restart it from the step you need:
#   source env.sh; scripts/reproduce.sh [features|covis|catboost|nn|blend|correction|simple]
#
# Seeds and configs are fixed, but GPU training is not bit-exact and the models were trained at different commits, so
# expect scores within seed noise (about 0.001 on val), not an identical file. Only full-train steps need 26 GB of RAM.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
step="${1:-features}"
run_from() {  # true when the requested start is this step or an earlier one
  local order=(features covis catboost nn blend correction simple) i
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

if run_from simple; then  # one attention layer on each side, d=64, longer training; features, covis and catboost as above
  blend3() {  # run, name
    "$PY" -m avito.blend_z --runs "$1_ft=1" "$1_s43_ft=1" "$1_s44_ft=1" cb_v1=0.3 --covis cv_log=0.15 pos_log=0.15 --name "$2" --save
    "$PY" -m avito.submission check "$(ls -t submissions/*_"$2".parquet | head -1)"
  }
  for cfg in nn_s1_d64 nn_s8_d64_long nn_s11_d64_long400; do
    PY="$PY" scripts/train_cfg.sh "$cfg"
    PY="$PY" scripts/train_cfg_seeds.sh "$cfg" 43 44
  done
  PY="$PY" scripts/train_cfg_seeds.sh nn_s14_d64_b64 42 43 44  # these runs carry the seed in the name, 42 included
  PY="$PY" scripts/train_cfg_seeds.sh nn_s23_d128_b64_lr5e4 42 43 44
  blend3 nn_s1_d64 d64x3_cb_covis
  blend3 nn_s8_d64_long d64longx3_cb_covis
  blend3 nn_s11_d64_long400 d64long400x3_cb_covis
  "$PY" -m avito.blend_z --runs nn_s14_d64_b64_s42_ft=1 nn_s14_d64_b64_s43_ft=1 cb_v1=0.2 --covis cv_log=0.1 pos_log=0.1 --name d64b64x2_cb_covis --save
  "$PY" -m avito.submission check "$(ls -t submissions/*_d64b64x2_cb_covis.parquet | head -1)"
  "$PY" -m avito.blend_z --runs nn_s14_d64_b64_s42_ft=1 nn_s14_d64_b64_s43_ft=1 nn_s14_d64_b64_s44_ft=1 cb_v1=0.3 \
    --covis cv_log=0.15 pos_log=0.15 --name d64b64x3_cb_covis --save
  "$PY" -m avito.submission check "$(ls -t submissions/*_d64b64x3_cb_covis.parquet | head -1)"
  "$PY" -m avito.blend_z --runs nn_s14_d64_b64_s42_ft=1 nn_s14_d64_b64_s43_ft=1 nn_s23_d128_b64_lr5e4_s42_ft=1 cb_v1=0.3 \
    --covis cv_log=0.15 pos_log=0.15 --name b64x2_d128_cb_covis --save
  "$PY" -m avito.submission check "$(ls -t submissions/*_b64x2_d128_cb_covis.parquet | head -1)"
  "$PY" -m avito.blend_z --runs nn_s14_d64_b64_s42_ft=1 nn_s14_d64_b64_s43_ft=1 nn_s14_d64_b64_s44_ft=1 \
    nn_s23_d128_b64_lr5e4_s42_ft=1 nn_s23_d128_b64_lr5e4_s43_ft=1 nn_s23_d128_b64_lr5e4_s44_ft=1 cb_v1=0.6 \
    --covis cv_log=0.3 pos_log=0.3 --name b64x3_d128x3_cb_covis --save
  "$PY" -m avito.submission check "$(ls -t submissions/*_b64x3_d128x3_cb_covis.parquet | head -1)"
fi
