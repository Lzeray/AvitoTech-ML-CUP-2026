#!/usr/bin/env bash
# fine-tune-only input screening: ftx.sh <base run> <name> <ft_feats json> <ft_scale json> [extra finetune args]
cd /root/avito; source env.sh
run=$1; name=$2; feats=$3; scale=$4; shift 4
POLARS_MAX_THREADS=4 systemd-run --scope -q -p MemoryMax=6G -p MemorySwapMax=0 $PY -u -m avito.finetune_nn --run $run --name $name --lr 2e-5 --epochs 6 --set head_fp32=true "ft_feats=$feats" "ft_scale=$scale" "$@" > $name.log 2>&1
echo "$name exit $?" >> ftx.status
