#!/usr/bin/env bash
# Queue 15 (2026-11-18): PAL confounding axis from the external lit-report (arXiv 2212.13937, KDD'23).
# s57 PAL is position-only; the real confounding channel is f1-f5 carrying prod-position proxies (f4 artifact).
#  0. pytest test_nn.py (GradRev tests) + 60-step smoke of grad_rev config — abort on failure.
#  1. pal_conf.py diagnostic: corr(rel, bias), within-feed corr(rel, pos) on s57_s42.
#  2. pal_drop 0.2/0.3 on the CURRENT GRU recipe (s47 tried only 0.5 on the old recipe).
#  3. GradRev: adversarial position head on the candidate repr, reversed trunk gradient, eta 0.6/0.8.
# Gate everything on val NDCG (OOF + halves) vs mean5 0.39309; blend only on a stable plus.
cd /root/avito || exit 1
source env.sh 2>/dev/null || true
export PYTHONPATH=/root/avito/src:${PYTHONPATH:-}
PY=${PY:-/root/gpu-test/.venv/bin/python}
ST=/root/avito/q_seeds.status
echo "$(date +%T) QUEUE15 start" >> $ST

$PY -m pytest tests/test_nn.py -q > queue15_pytest.log 2>&1 || { echo "QUEUE15_PYTEST_FAILED" >> $ST; exit 1; }
POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 \
  $PY -u -m avito.train_nn --name smoke_gr06 --config configs/nn_s84_d128_gru_h256_gr06.json \
  --set max_steps=60 eval_every=1000 log_every=20 workers=4 > smoke_gr06.log 2>&1 \
  || { echo "QUEUE15_SMOKE_FAILED" >> $ST; exit 1; }
echo "smoke_gr06 DONE" >> $ST

POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
  $PY -u scripts/analysis/pal_conf.py --run nn_s57_d128_gru_h256_s42 > pal_conf.log 2>&1 \
  && echo "pal_conf DONE" >> $ST || echo "pal_conf FAILED" >> $ST

ft() {
  local r=$1 n=$2; shift 2
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=6G -p MemorySwapMax=0 \
    $PY -u -m avito.finetune_nn --run "$r" --name "$n" --predict-test --set head_fp32=true "$@" \
    > "${n}.log" 2>&1 \
    && echo "$n DONE" >> $ST || echo "$n FT_FAILED" >> $ST
}
train_ft() {
  local n=$1 cfg=$2; shift 2
  systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 \
    $PY -u -m avito.train_nn --name "$n" --config "configs/$cfg.json" "$@" \
    > "$n.log" 2>&1 \
    && ft "$n" "${n}_ft2e5" --lr 2e-5 --epochs 6 --soup 0.5 \
    || echo "$n FAILED" >> $ST
}

train_ft nn_s82_d128_gru_h256_pd02 nn_s82_d128_gru_h256_pd02
train_ft nn_s83_d128_gru_h256_pd03 nn_s83_d128_gru_h256_pd03
train_ft nn_s84_d128_gru_h256_gr06 nn_s84_d128_gru_h256_gr06
train_ft nn_s85_d128_gru_h256_gr08 nn_s85_d128_gru_h256_gr08
echo "QUEUE15_DONE $(date +%T)" >> $ST
