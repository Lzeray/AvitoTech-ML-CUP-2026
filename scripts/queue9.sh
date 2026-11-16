#!/usr/bin/env bash
# Queue 9 (2026-11-16): the cheap P0 items from the debiasing/loss plan, before the remaining architecture variants.
# Order: s69 joint train+val (position tower only on train feeds), s70 ListNet top-1 (multi-positive softmax CE),
# s72 skip-above negatives, s71 softmax CE with tau 0.5, then the architecture backlog s65 cand2, s66 GRU+attn,
# s67 2-layer GRU, s68 history 384.
# Every fine-tune now also scores a WiSE-FT soup (--soup 0.5) out of fold: one extra predict per fold-epoch, and it
# tells whether the val fine-tune should be shrunk towards the train-stream weights (test prediction stays plain).
# Status: /root/avito/q_seeds.status.
cd /root/avito || exit 1
source env.sh 2>/dev/null || true
export PYTHONPATH=/root/avito/src:${PYTHONPATH:-}
PY=${PY:-/root/gpu-test/.venv/bin/python}
ST=/root/avito/q_seeds.status
echo "$(date +%T) QUEUE9 start, waiting for nn_s64 training" >> $ST
while pgrep -f "avito.train_nn --name nn_s64_d192_gru_h256" >/dev/null; do sleep 30; done
echo "$(date +%T) s64 training finished" >> $ST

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
    && ft "$n" "${n}_ft2e5" --lr 2e-5 --epochs 6 --soup 0.5 \
    || echo "$n FAILED" >> $ST
}

if [ -f /mnt/data/avito-mlcup/runs/nn_s64_d192_gru_h256/best.pt ]; then
  ft nn_s64_d192_gru_h256 nn_s64_d192_gru_h256_ft2e5 --lr 2e-5 --epochs 6 --soup 0.5
else
  echo "s64 best.pt missing, skipped" >> $ST
fi

train_ft nn_s69_d128_gru_h256_joint5 nn_s69_d128_gru_h256_joint5
train_ft nn_s70_d128_gru_h256_softmaxmp nn_s70_d128_gru_h256_softmaxmp
train_ft nn_s72_d128_gru_h256_negtail10 nn_s72_d128_gru_h256_negtail10
train_ft nn_s71_d128_gru_h256_softmaxmp_t5 nn_s71_d128_gru_h256_softmaxmp_t5

# architecture backlog (was queue7b tail / queue8)
train_ft nn_s65_d128_gru_h256_cand2 nn_s65_d128_gru_h256_cand2
train_ft nn_s66_d128_gru_h256_attn1 nn_s66_d128_gru_h256_attn1
train_ft nn_s67_d128_gru2_h256 nn_s67_d128_gru2_h256
train_ft nn_s68_d128_gru_h384 nn_s68_d128_gru_h384
echo "QUEUE9_DONE $(date +%T)" >> $ST
