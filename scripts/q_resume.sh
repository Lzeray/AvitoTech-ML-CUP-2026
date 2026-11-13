#!/usr/bin/env bash
# after the s54 seeds: resume d64 s45 (killed at 128k when its tmux session closed) from last.pt, then fine-tune
cd /root/avito; source env.sh
until grep -qE "^nn_s54_d128_diff_ls_s44 " q_seeds.status; do sleep 60; done
while pgrep -f "[a]vito\.train_nn --" >/dev/null; do sleep 30; done
n=nn_s52_d64_diff_s45
systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 $PY -u -m avito.train_nn --name $n --config configs/nn_s52_d64_diff.json --set seed=45 --resume >> $n.log 2>&1 || { echo "$n RESUME_FAILED" >> q_seeds.status; exit; }
POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=9G -p MemorySwapMax=0 $PY -u -m avito.finetune_nn --run $n --name ${n}_ft2e5 --lr 2e-5 --epochs 6 --predict-test --set head_fp32=true > ${n}_ft2e5.log 2>&1 && echo "$n DONE" >> q_seeds.status || echo "$n FT_FAILED" >> q_seeds.status
