#!/usr/bin/env bash
# seeds lane: "<config> <seed>" pairs, each trained (fp32 head in config) and soft fine-tuned (lr 2e-5, with test);
# status per run in q_seeds.status (one line per finished run)
cd /root/avito; source env.sh
while [ $# -ge 2 ]; do
  cfg=$1; seed=$2; shift 2; n=${cfg}_s${seed}
  if [ -f /mnt/data/avito-mlcup/runs/${n}_ft2e5/pred_test.parquet ]; then continue; fi
  systemd-run --scope -q -p MemoryMax=26G -p MemorySwapMax=0 $PY -u -m avito.train_nn --name $n --config configs/$cfg.json --set seed=$seed > $n.log 2>&1 || { echo "$n FAILED" >> q_seeds.status; continue; }
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=12G -p MemorySwapMax=0 $PY -u -m avito.finetune_nn --run $n --name ${n}_ft2e5 --lr 2e-5 --epochs 6 --predict-test --set head_fp32=true > ${n}_ft2e5.log 2>&1 && echo "$n DONE" >> q_seeds.status || echo "$n FT_FAILED" >> q_seeds.status
done
echo ALL_DONE >> q_seeds.status
