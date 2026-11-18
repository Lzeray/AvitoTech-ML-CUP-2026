#!/usr/bin/env bash
# Queue 15c: s83 pal_drop 0.3 restarted from scratch (queue15 kill took the systemd-scope child with it,
# tmux kills the whole process group). gr06/gr08 stay dropped. Nothing after s83.
cd /root/avito || exit 1
source env.sh 2>/dev/null || true
export PYTHONPATH=/root/avito/src:${PYTHONPATH:-}
PY=${PY:-/root/gpu-test/.venv/bin/python}
ST=/root/avito/q_seeds.status
echo "$(date +%T) QUEUE15C start (s83 restart)" >> $ST
systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 \
  $PY -u -m avito.train_nn --name nn_s83_d128_gru_h256_pd03 --config configs/nn_s83_d128_gru_h256_pd03.json \
  > nn_s83_d128_gru_h256_pd03.log 2>&1 \
  && POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=6G -p MemorySwapMax=0 \
    $PY -u -m avito.finetune_nn --run nn_s83_d128_gru_h256_pd03 --name nn_s83_d128_gru_h256_pd03_ft2e5 \
    --predict-test --set head_fp32=true --lr 2e-5 --epochs 6 --soup 0.5 \
    > nn_s83_d128_gru_h256_pd03_ft2e5.log 2>&1 \
  && echo "nn_s83_d128_gru_h256_pd03_ft2e5 DONE" >> $ST || echo "nn_s83_d128_gru_h256_pd03 FAILED" >> $ST
echo "QUEUE15C_DONE $(date +%T)" >> $ST
