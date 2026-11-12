#!/usr/bin/env bash
# Rebuild the best blend b64x3_d128x7_cb_covis (val 0.38665, submissions/LOG.md 2026-11-08) from scratch after the data
# folder is lost, plus the planned extra d64 b64 seeds 45-46 (blend b64x5_d128x7). Run each step in its own tmux session:
#   source env.sh; scripts/rebuild_best.sh download   # official archive -> $AVITO_DATA (about 30 min)
#   source env.sh; scripts/rebuild_best.sh lane1      # GPU lane 1: d64 b64 seeds 42-46, d128 seed 48
#   source env.sh; scripts/rebuild_best.sh lane2      # features, GPU lane 2: d128 seeds 42-47; then covis and cb_v1
#   source env.sh; scripts/rebuild_best.sh diffusion  # after lane2: diffusion features (val, train by day, test),
#                                                     # cb_v1_df, merged covis+diffusion file, diffusion NN seeds
# The lanes wait for the data. gpu-box: all jobs together stay within 20 GB of RAM (owner's rule, 2026-11-12):
# a training or fine-tune is capped at 9 GB (two lanes in parallel), covis, CatBoost (18 GB) and diffusion (19 GB)
# run alone, after the other lane is done.
# Finished runs (pred_test.parquet of the fine-tuned run exists) are skipped, so a lane can be restarted.
# Progress goes to rebuild.log in the repo root, one line per finished step.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
DATA="${AVITO_DATA:?source env.sh}"; WORK="${AVITO_WORK:?source env.sh}"
ROOT="$(dirname "$DATA")"; RUNS="$(dirname "$WORK")/runs"
log() { echo "$(date '+%F %T') $*" >> rebuild.log; }
STEP="${1:-}"
trap 'log "$STEP FAILED at line $LINENO: $BASH_COMMAND"' ERR
big() { systemd-run --scope -q -p MemoryMax=18G -p MemorySwapMax=0 "$@"; }
wait_data() { until [ -f "$ROOT/data.ok" ]; do sleep 60; done; }
done_run() { [ -f "$RUNS/$1/pred_test.parquet" ]; }

std() {  # cfg seed: original recipe (bf16 head, fine-tune lr 1e-4), run <cfg>_s<seed>_ft
  done_run "$1_s$2_ft" && { log "skip $1_s$2_ft"; return; }
  PY="$PY" scripts/train_cfg_seeds.sh "$1" "$2"
  log "done $1_s$2_ft"
}

soft() {  # cfg seed: fp32 head, soft fine-tune lr 2e-5, run <cfg>_s<seed>_ft2e5
  local n="$1_s$2"
  done_run "${n}_ft2e5" && { log "skip ${n}_ft2e5"; return; }
  big "$PY" -u -m avito.train_nn --name "$n" --config "configs/$1.json" --set "seed=$2" head_fp32=true > "$n.log" 2>&1
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=9G -p MemorySwapMax=0 "$PY" -u -m avito.finetune_nn \
    --run "$n" --name "${n}_ft2e5" --lr 2e-5 --epochs 6 --predict-test --set head_fp32=true > "${n}_ft2e5.log" 2>&1
  log "done ${n}_ft2e5"
}

case "${1:-}" in
  download)
    mkdir -p "$ROOT"
    if [ ! -f "$ROOT/data.ok" ]; then
      python3 scripts/download_data.py "$ROOT/competition.zip"
      [ "$(stat -c %s "$ROOT/competition.zip")" = "19246962474" ] || { log "download: size mismatch"; exit 1; }
      rm -rf "$ROOT/unz"; unzip -o -q "$ROOT/competition.zip" -d "$ROOT/unz"  # checks CRC of every file
      src="$(dirname "$(find "$ROOT/unz" -maxdepth 3 -type d -name train | head -1)")"
      [ -d "$src/val" ] && [ -d "$src/test" ] || { log "download: no train/val/test in archive"; exit 1; }
      rm -rf "$DATA"; mv "$src" "$DATA"; rm -rf "$ROOT/unz"
      touch "$ROOT/data.ok"
    fi
    log "data ready: $(find "$DATA" -name '*.parquet' | wc -l) parquet files"
    ;;
  lane1)
    wait_data
    for s in 42 43 44; do std nn_s14_d64_b64 "$s"; done
    for s in 45 46; do soft nn_s14_d64_b64 "$s"; done
    soft nn_s23_d128_b64_lr5e4 48
    touch "$ROOT/lane1.done"; log "lane1 finished"
    ;;
  lane2)
    wait_data
    if [ ! -f "$WORK/features_v1/features.ok" ]; then
      "$PY" -m avito.features --split val --workers 4 > feat_val.log 2>&1
      "$PY" -m avito.features --split test --workers 4 > feat_test.log 2>&1
      "$PY" -m avito.features --split train --max-parts 48 --workers 6 > feat_train.log 2>&1
      touch "$WORK/features_v1/features.ok"; log "features done"
    fi
    for s in 42 43 44; do std nn_s23_d128_b64_lr5e4 "$s"; done
    for s in 45 46 47; do soft nn_s23_d128_b64_lr5e4 "$s"; done
    log "lane2 NN finished, waiting for lane1"
    until [ -f "$ROOT/lane1.done" ]; do sleep 120; done
    # each split reads only earlier splits
    [ -f "$WORK/covis/val_all_w5.parquet" ] || big "$PY" -m avito.covis --split val --sources train --parts 0 --window 5 --top 64 --procs 3 > covis_val.log 2>&1
    [ -f "$WORK/covis/test_all_w5.parquet" ] || big "$PY" -m avito.covis --split test --sources train val --parts 0 --window 5 --top 64 --procs 3 > covis_test.log 2>&1
    log "covis done"
    done_run cb_v1 || big "$PY" -m avito.train_gbdt --name cb_v1 --train-parts 48 > cb_v1.log 2>&1
    log "cb_v1 done; lane2 finished"
    ;;
  diffusion)
    wait_data
    until [ -f "$ROOT/lane1.done" ] && done_run cb_v1; do sleep 120; done  # needs the RAM of the other lanes
    for s in val train test; do
      [ -f "$WORK/diffusion/$s.ok" ] && continue
      POLARS_MAX_THREADS=8 systemd-run --scope -q -p MemoryMax=19G -p MemorySwapMax=0 "$PY" -u -m avito.diffusion --split "$s" > "diffusion_$s.log" 2>&1
      touch "$WORK/diffusion/$s.ok"; log "diffusion $s done"
    done
    "$PY" scripts/merge_covis_diffusion.py > merge_covis_diffusion.log 2>&1
    done_run cb_v1_df || big "$PY" -m avito.train_gbdt --name cb_v1_df --train-parts 48 --extra > cb_v1_df.log 2>&1
    for s in 42 43 44 45 46 47; do soft nn_s51_d128_diff "$s"; done
    for s in 42 43 44 45; do soft nn_s52_d64_diff "$s"; done
    log "diffusion lane finished"
    ;;
  *) echo "usage: $0 download|lane1|lane2|diffusion" >&2; exit 2 ;;
esac
