#!/usr/bin/env bash
# Copy only new run artifacts from gpu-box into data/runs/ and print their val NDCG.
# Usage: scripts/sync_new_runs.sh [--dry] [pattern]
#   pattern limits to run names matching the shell glob (default: everything).
# Copies oof_val.parquet, pred_test.parquet, run.json, log.jsonl; skips runs that already exist locally
# (a run directory that exists but has no run.json is treated as new).
set -euo pipefail
cd "$(dirname "$0")/.."
RSYNC=(rsync -rt --include='*/' --include='oof_val.parquet' --include='pred_test.parquet'
       --include='run.json' --include='log.jsonl' --exclude='*')
REMOTE=root@gpu-box:/mnt/data/avito-mlcup/runs
DRY=0
[ "${1:-}" = "--dry" ] && { DRY=1; shift; }
pat=${1:-*}

mapfile -t remote_runs < <(ssh -o BatchMode=yes root@gpu-box "ls -1 /mnt/data/avito-mlcup/runs/" | grep -E "$pat" || true)
new=0
for r in "${remote_runs[@]}"; do
  if [ -f "data/runs/$r/run.json" ]; then continue; fi
  # a run still training has no oof_val.parquet yet
  if ! ssh -o BatchMode=yes root@gpu-box "test -f /mnt/data/avito-mlcup/runs/$r/oof_val.parquet" 2>/dev/null; then continue; fi
  if [ "$DRY" = 1 ]; then echo "would sync $r"; continue; fi
  "${RSYNC[@]}" "$REMOTE/$r/" "data/runs/$r/" 2>/dev/null || { echo "FAILED $r"; continue; }
  new=$((new + 1))
  python3 - "$r" <<'PY'
import json, sys
r = sys.argv[1]
try:
    d = json.load(open(f"data/runs/{r}/run.json"))
    v = d.get("val_all")
    print(f"synced {r:55s} val_all={v:.5f}" if isinstance(v, float) else f"synced {r:55s} val_all=None")
except Exception as e:
    print(f"synced {r:55s} ({e})")
PY
done
echo "new runs: $new"
