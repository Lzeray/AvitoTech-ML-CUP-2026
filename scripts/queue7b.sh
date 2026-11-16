#!/usr/bin/env bash
# Queue 7b (2026-11-16): continues after the manual resume of nn_s57_d128_gru_h256_s46 (workers=4, avoids the
# DataLoader deadlock seen on --resume with 8 workers). Waits for that process, fine-tunes s46, then:
#   s47 (+ft2e5), ft lr1e-5/10ep on s57_s43, s62 set_pl, s64 d192, s65 cand2, s66 GRU+attn1, s67 2-layer GRU.
# Status: /root/avito/q_seeds.status.
cd /root/avito || exit 1
source env.sh 2>/dev/null || true
export PYTHONPATH=/root/avito/src:${PYTHONPATH:-}
PY=${PY:-/root/gpu-test/.venv/bin/python}
ST=/root/avito/q_seeds.status
echo "$(date +%T) QUEUE7B start, waiting for s46 resume" >> $ST
while pgrep -f "avito.train_nn --name nn_s57_d128_gru_h256_s46" >/dev/null; do sleep 30; done
echo "$(date +%T) s46 resume finished" >> $ST

ft() {  # run name [extra args]
  local r=$1 n=$2; shift 2
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=6G -p MemorySwapMax=0 \
    $PY -u -m avito.finetune_nn --run "$r" --name "$n" --predict-test --set head_fp32=true "$@" \
    > "${n}.log" 2>&1 \
    && echo "$n DONE" >> $ST || echo "$n FT_FAILED" >> $ST
}

train_ft() {  # name config [extra args]
  local n=$1 cfg=$2; shift 2
  systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 \
    $PY -u -m avito.train_nn --name "$n" --config "configs/$cfg.json" "$@" \
    > "$n.log" 2>&1 \
    && ft "$n" "${n}_ft2e5" --lr 2e-5 --epochs 6 \
    || echo "$n FAILED" >> $ST
}

ft nn_s57_d128_gru_h256_s46 nn_s57_d128_gru_h256_s46_ft2e5 --lr 2e-5 --epochs 6
train_ft nn_s57_d128_gru_h256_s47 nn_s57_d128_gru_h256 --set seed=47
ft nn_s57_d128_gru_h256_s43 nn_s57_d128_gru_h256_s43_ft1e5e10 --lr 1e-5 --epochs 10
train_ft nn_s62_d128_gru_h256_setpl_s42 nn_s62_d128_gru_h256_setpl_s42
train_ft nn_s64_d192_gru_h256 nn_s64_d192_gru_h256
train_ft nn_s65_d128_gru_h256_cand2 nn_s65_d128_gru_h256_cand2
train_ft nn_s66_d128_gru_h256_attn1 nn_s66_d128_gru_h256_attn1
train_ft nn_s67_d128_gru2_h256 nn_s67_d128_gru2_h256
echo "QUEUE7B_DONE $(date +%T)" >> $ST
