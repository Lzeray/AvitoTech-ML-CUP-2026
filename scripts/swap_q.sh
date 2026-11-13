#!/usr/bin/env bash
# stop s54 s44 (a few minutes in) and the d64 resume that q_gru.sh starts right after it, so that q_gru2.sh takes over
cd /root/avito
p=$(pgrep -f "[a]vito\.train_nn --name nn_s54_d128_diff_ls_s44 ")
[ -n "$p" ] && kill $p && echo "stopped s54 s44 ($p)"
for i in $(seq 1 240); do
  q=$(pgrep -f "[a]vito\.train_nn --name nn_s52_d64_diff_s45 ")
  [ -n "$q" ] && { kill $q; echo "stopped d64 resume ($q)"; break; }
  sleep 0.5
done
sleep 5; tail -n 3 q_seeds.status
