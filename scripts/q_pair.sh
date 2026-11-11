#!/usr/bin/env bash
# two experiment configs trained in parallel (seed 42), then their soft fine-tunes (lr 2e-5, with test) one after the
# other: a fine-tune takes ~5.4 GB of VRAM and must not overlap a training (2026-11-11: s49 died of CUDA OOM that way)
cd /root/avito; source env.sh
train() {
  local c=$1 n=${1}_s42
  systemd-run --scope -q -p MemoryMax=26G -p MemorySwapMax=0 $PY -u -m avito.train_nn --name $n --config configs/$c.json --set seed=42 > $n.log 2>&1 || echo FAILED > q_$c.status
}
for c in "$@"; do echo RUN > q_$c.status; done
for c in "$@"; do train $c & sleep 60; done
wait
for c in "$@"; do
  grep -q FAILED q_$c.status && continue
  n=${c}_s42
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 $PY -u -m avito.finetune_nn --run $n --name ${n}_ft2e5 --lr 2e-5 --epochs 6 --predict-test --set head_fp32=true > ${n}_ft2e5.log 2>&1 && echo DONE > q_$c.status || echo FT_FAILED > q_$c.status
done
