#!/usr/bin/env bash
# label diffusion for val, then test; waits until the screening fine-tune is gone (all my jobs within 20 GB)
cd /root/avito; source env.sh
while pgrep -f "[a]vito\.finetune_nn --run nn_s23" >/dev/null; do sleep 15; done
for s in val test; do
  POLARS_MAX_THREADS=6 systemd-run --scope -q -p MemoryMax=8G -p MemorySwapMax=0 $PY -u -m avito.label_diffusion --split $s > labeldiff_$s.log 2>&1 || { echo "$s FAILED" >> labeldiff.status; exit; }
  echo "$s DONE" >> labeldiff.status
done
