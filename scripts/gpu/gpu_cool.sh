#!/usr/bin/env bash
# Every hour, freeze all training scopes (train_nn, finetune_nn, with their data workers) for 5 minutes so the GPU cools down.
#   gpu_cool.sh [period_s] [pause_s]
period="${1:-3300}"; pause="${2:-300}"; log=/root/avito/gpu_cool.log
scopes() {
  for p in $(pgrep -f "avito\.[t]rain_nn|avito\.[f]inetune_nn"); do
    sed -n 's#^0::/system.slice/\(run-[^/]*\.scope\)$#\1#p' /proc/$p/cgroup 2>/dev/null
  done | sort -u
}
frozen=""
thaw() { for s in $frozen; do systemctl thaw "$s" 2>/dev/null; done; frozen=""; }
trap 'thaw; echo "$(date "+%F %T") exit, thawed" >> $log; exit 0' EXIT INT TERM
temp() { nvidia-smi --query-gpu=temperature.gpu,power.draw,utilization.gpu --format=csv,noheader | tr -d '\n'; }
while true; do
  sleep "$period"
  frozen=$(scopes)
  [ -z "$frozen" ] && { echo "$(date "+%F %T") nothing running" >> $log; continue; }
  for s in $frozen; do systemctl freeze "$s"; done
  echo "$(date "+%F %T") freeze $(echo $frozen | wc -w) scope(s), gpu $(temp)" >> $log
  sleep "$pause"
  echo "$(date "+%F %T") before thaw, gpu $(temp)" >> $log
  thaw
done
