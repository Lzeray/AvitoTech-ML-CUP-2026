#!/usr/bin/env bash
# Queue 14 (2026-11-18): test-time adaptation with a stronger signal, after queue13 (s77).
# The single-base pseudo screen failed (pseudo 0.38794 vs control 0.38961, oracle 0.39630 on half B).
# New arms: teacher = mean5 ensemble (z-mean of the five members' OOF), stricter top-1 z-gap margins,
# and TENT (entropy minimization on B, no labels). Closed directions (lambda, augs, DIN, ALS, TTA-mean)
# are NOT re-run. Decision: full pseudo-ft on test only if an arm beats control on B by >= +0.0005.
cd /root/avito || exit 1
source env.sh 2>/dev/null || true
export PYTHONPATH=/root/avito/src:${PYTHONPATH:-}
PY=${PY:-/root/gpu-test/.venv/bin/python}
ST=/root/avito/q_seeds.status
echo "$(date +%T) QUEUE14 start, waiting for queue13" >> $ST
# anchored: the tmux server's cmdline contains the queue13 session-creation string and would match forever
while pgrep -f "^bash ./queue13\.sh" >/dev/null; do sleep 60; done
echo "$(date +%T) queue13 finished" >> $ST

T5="nn_s57_d128_gru_h256_s42_ftsam nn_s56_d128_gru_attn_s42_ft2e5 nn_s57_d128_gru_h256_s43_ft2e5 nn_s54_d128_diff_ls_s44_ft2e5 nn_s57_d128_gru_h256_s44_ft2e5"

screen() {  # tag margin lr arms...
  local tag=$1 m=$2 lr=$3; shift 3
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
    $PY -u scripts/analysis/pseudo_screen.py --teacher-runs $T5 --margin "$m" --lr "$lr" --tag "$tag" --arms "$@" \
    > "pseudo_screen${tag}.log" 2>&1 \
    && echo "pseudo_screen${tag} DONE" >> $ST || echo "pseudo_screen${tag} FAILED" >> $ST
}

screen _t5m05 0.5 2e-5 control pseudo tent
screen _t5m10 1.0 2e-5 pseudo tent
screen _t5m05lr4 0.5 1e-4 tent
echo "QUEUE14_DONE $(date +%T)" >> $ST
