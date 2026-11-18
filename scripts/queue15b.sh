#!/usr/bin/env bash
# Queue 15b: continuation of queue15 with gr06/gr08 DROPPED (pal_conf showed weak confounding, owner decision).
# s82 pd02 is fully done; s83 pd03 training survives in its systemd scope — wait for it, then ft, nothing else.
cd /root/avito || exit 1
source env.sh 2>/dev/null || true
export PYTHONPATH=/root/avito/src:${PYTHONPATH:-}
PY=${PY:-/root/gpu-test/.venv/bin/python}
ST=/root/avito/q_seeds.status
echo "$(date +%T) QUEUE15B start (gr06/gr08 dropped)" >> $ST
while pgrep -f "^/root/gpu-test/.venv/bin/python -u -m avito.train_nn --name nn_s83" >/dev/null; do sleep 60; done
if grep -q "DONE in" nn_s83_d128_gru_h256_pd03.log; then
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=6G -p MemorySwapMax=0 \
    $PY -u -m avito.finetune_nn --run nn_s83_d128_gru_h256_pd03 --name nn_s83_d128_gru_h256_pd03_ft2e5 \
    --predict-test --set head_fp32=true --lr 2e-5 --epochs 6 --soup 0.5 \
    > nn_s83_d128_gru_h256_pd03_ft2e5.log 2>&1 \
    && echo "nn_s83_d128_gru_h256_pd03_ft2e5 DONE" >> $ST || echo "nn_s83_d128_gru_h256_pd03_ft2e5 FT_FAILED" >> $ST
else
  echo "nn_s83_d128_gru_h256_pd03 FAILED" >> $ST
fi
echo "QUEUE15B_DONE $(date +%T)" >> $ST
