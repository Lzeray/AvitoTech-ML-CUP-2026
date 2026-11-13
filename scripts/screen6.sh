#!/usr/bin/env bash
# sensitivity of the fine-tune-only screen: item click stats (what s54 adds to s51 at train time, about +0.001) and a
# noise control, both on top of s51 s42
cd /root/avito; source env.sh
until grep -q SCREEN5_DONE screen.status 2>/dev/null; do sleep 30; done
bash ./ftx.sh nn_s51_d128_diff_s42 ftx_s51_ls '["itemstats:ls_shows","itemstats:ls_clicks","itemstats:ls_ratio"]' '[1.0,1.0,1.0]' --ft-lr 1e-3
bash ./ftx.sh nn_s51_d128_diff_s42 ftx_s51_noise '["noise_sc:noise"]' '[0.5]' --ft-lr 1e-3
echo "SCREEN6_DONE" >> screen.status
