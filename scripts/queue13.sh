#!/usr/bin/env bash
# Queue 13 (2026-11-17): the three improvement axes after the saturated mean5 (val 0.39309, public 0.38592).
# Waits for queue12 (losses + architecture backlog), then:
#  1. P2 screening: pseudo-labels on val half B (control vs pseudo vs oracle), base s57 s42 pre-ft (~10 min).
#     If pseudo beats control on B, a full pseudo-ft on test is the next queue.
#  2. P1 fold bagging: re-fine-tune the five mean5 members with --bag-test (5 fold models predict test, mean of
#     within-feed z instead of the single refit). s43 is the bak-restart base that mean5 actually uses.
#  3. P3 nn_s77: s57 recipe with max_cands 300 — the 07.11 closure of full feeds predates diffusion + GRU;
#     feeds >128 are 57% of train rows and 34% of val losses.
# Status: /root/avito/q_seeds.status. After DONE: sync artifacts to the laptop, blend_lab vs mean5, submit only on
# a stable plus on both halves.
cd /root/avito || exit 1
source env.sh 2>/dev/null || true
export PYTHONPATH=/root/avito/src:${PYTHONPATH:-}
PY=${PY:-/root/gpu-test/.venv/bin/python}
ST=/root/avito/q_seeds.status
echo "$(date +%T) QUEUE13 start, waiting for queue12" >> $ST
while pgrep -f "queue12\.sh" >/dev/null; do sleep 60; done
echo "$(date +%T) queue12 finished" >> $ST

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

# P2: screening first (fast, decides whether a full pseudo-ft queue is worth it)
POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=6G -p MemorySwapMax=0 \
  $PY -u scripts/analysis/pseudo_screen.py --run nn_s57_d128_gru_h256_s42 \
  > pseudo_screen.log 2>&1 \
  && echo "pseudo_screen DONE" >> $ST || echo "pseudo_screen FAILED" >> $ST

# P1: bagging of the mean5 members (plain ft2e5 recipe; ftsam vs plain differs by 0.00003 OOF)
ft nn_s57_d128_gru_h256_s42 nn_s57_s42_ftbag --lr 2e-5 --epochs 6 --bag-test
ft nn_s56_d128_gru_attn_s42 nn_s56_s42_ftbag --lr 2e-5 --epochs 6 --bag-test
ft _bak_restart_20261115_080003/nn_s57_d128_gru_h256_s43 nn_s57_s43bak_ftbag --lr 2e-5 --epochs 6 --bag-test
ft nn_s54_d128_diff_ls_s44 nn_s54_s44_ftbag --lr 2e-5 --epochs 6 --bag-test
ft nn_s57_d128_gru_h256_s44 nn_s57_s44_ftbag --lr 2e-5 --epochs 6 --bag-test

# P3: full feeds on the current recipe (ft inherits max_cands 300 from the checkpoint cfg)
train_ft nn_s77_d128_gru_h256_c300 nn_s77_d128_gru_h256_c300
echo "QUEUE13_DONE $(date +%T)" >> $ST