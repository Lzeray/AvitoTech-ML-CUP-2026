#!/usr/bin/env bash
# enforce the owner rule (all jobs within 20 GB): a training / fine-tune scope with a cap above 16G (or none) is lowered
# to 16G, even when a running queue script was started with an older, larger cap; smaller caps are left alone
while true; do
  for pid in $(pgrep -f "avito\.(train_nn|finetune_nn) --"); do
    u=$(sed -n "s#.*/##p" /proc/$pid/cgroup 2>/dev/null | head -1)
    case "$u" in run-*.scope)
      cur=$(systemctl show "$u" -p MemoryMax --value 2>/dev/null)
      if [ "$cur" = "infinity" ] || { [ -n "$cur" ] && [ "$cur" -gt 17179869184 ] 2>/dev/null; }; then
        systemctl set-property --runtime "$u" MemoryMax=16G 2>/dev/null && echo "$(date +%T) $u capped from $cur" >> /root/avito/memcap.log
      fi;;
    esac
  done
  sleep 30
done
