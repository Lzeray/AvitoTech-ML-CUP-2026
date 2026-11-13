#!/usr/bin/env bash
# Replace the tail of a running seeds queue: wait for the training PID $1 (run name $2) to end, fine-tune it like
# q_seeds.sh, then run q_seeds.sh with the remaining "<config> <seed>" pairs.
cd /root/avito; source env.sh
pid=$1; n=$2; shift 2
while kill -0 $pid 2>/dev/null; do sleep 30; done
if grep -q "^best step" $n.log; then
  POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=9G -p MemorySwapMax=0 $PY -u -m avito.finetune_nn --run $n --name ${n}_ft2e5 --lr 2e-5 --epochs 6 --predict-test --set head_fp32=true > ${n}_ft2e5.log 2>&1 && echo "$n DONE" >> q_seeds.status || echo "$n FT_FAILED" >> q_seeds.status
else
  echo "$n FAILED" >> q_seeds.status
fi
bash ./q_seeds.sh "$@"
