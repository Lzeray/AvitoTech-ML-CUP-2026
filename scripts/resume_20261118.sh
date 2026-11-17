#!/usr/bin/env bash
# Resume of queue12 tail + queue13 after the overnight pause (stopped 2026-11-18 ~02:12, restart 09:00).
# nn_s65 restarts from scratch (no checkpoint resume); s66-s68 and all of queue13 were not started.
cd /root/avito || exit 1
source env.sh 2>/dev/null || true
export PYTHONPATH=/root/avito/src:${PYTHONPATH:-}
PY=${PY:-/root/gpu-test/.venv/bin/python}
ST=/root/avito/q_seeds.status
echo "$(date +%T) RESUME start (queue12 tail + queue13)" >> $ST

ft12() {
  local r=$1 n=$2; shift 2
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=6G -p MemorySwapMax=0 \
    $PY -u -m avito.finetune_nn --run "$r" --name "$n" --predict-test --set head_fp32=true "$@" \
    > "${n}.log" 2>&1 \
    && echo "$n DONE" >> $ST || echo "$n FT_FAILED" >> $ST
}
train_ft12() {
  local n=$1 cfg=$2; shift 2
  systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 \
    $PY -u -m avito.train_nn --name "$n" --config "configs/$cfg.json" "$@" \
    > "$n.log" 2>&1 \
    && ft12 "$n" "${n}_ft2e5" --lr 2e-5 --epochs 6 --soup 0.5 \
    || echo "$n FAILED" >> $ST
}

train_ft12 nn_s65_d128_gru_h256_cand2 nn_s65_d128_gru_h256_cand2
train_ft12 nn_s66_d128_gru_h256_attn1 nn_s66_d128_gru_h256_attn1
train_ft12 nn_s67_d128_gru2_h256 nn_s67_d128_gru2_h256
train_ft12 nn_s68_d128_gru_h384 nn_s68_d128_gru_h384
echo "QUEUE12_DONE $(date +%T)" >> $ST

ft13() {
  local r=$1 n=$2; shift 2
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=6G -p MemorySwapMax=0 \
    $PY -u -m avito.finetune_nn --run "$r" --name "$n" --predict-test --set head_fp32=true "$@" \
    > "${n}.log" 2>&1 \
    && echo "$n DONE" >> $ST || echo "$n FT_FAILED" >> $ST
}
train_ft13() {
  local n=$1 cfg=$2; shift 2
  systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 \
    $PY -u -m avito.train_nn --name "$n" --config "configs/$cfg.json" "$@" \
    > "$n.log" 2>&1 \
    && ft13 "$n" "${n}_ft2e5" --lr 2e-5 --epochs 6 \
    || echo "$n FAILED" >> $ST
}

POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=6G -p MemorySwapMax=0 \
  $PY -u scripts/analysis/pseudo_screen.py --run nn_s57_d128_gru_h256_s42 \
  > pseudo_screen.log 2>&1 \
  && echo "pseudo_screen DONE" >> $ST || echo "pseudo_screen FAILED" >> $ST

ft13 nn_s57_d128_gru_h256_s42 nn_s57_s42_ftbag --lr 2e-5 --epochs 6 --bag-test
ft13 nn_s56_d128_gru_attn_s42 nn_s56_s42_ftbag --lr 2e-5 --epochs 6 --bag-test
ft13 _bak_restart_20261115_080003/nn_s57_d128_gru_h256_s43 nn_s57_s43bak_ftbag --lr 2e-5 --epochs 6 --bag-test
ft13 nn_s54_d128_diff_ls_s44 nn_s54_s44_ftbag --lr 2e-5 --epochs 6 --bag-test
ft13 nn_s57_d128_gru_h256_s44 nn_s57_s44_ftbag --lr 2e-5 --epochs 6 --bag-test

train_ft13 nn_s77_d128_gru_h256_c300 nn_s77_d128_gru_h256_c300
echo "QUEUE13_DONE $(date +%T)" >> $ST
