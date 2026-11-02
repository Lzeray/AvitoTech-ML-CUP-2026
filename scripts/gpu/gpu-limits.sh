#!/usr/bin/env bash
# Safe GPU limits for the training PC (RTX 3070 Ti, stock TDP 290 W).
# Two layers of protection against the PSU tripping:
#   1. power limit  — caps average board power (the driver reacts over ~100 ms);
#   2. clock lock   — caps peak graphics clock, which is what removes the short
#                     transient spikes (Ampere can briefly pull 1.5–2x TDP) that
#                     usually trigger PSU over-current protection.
# Applied at boot by gpu-limits.service. Override via /etc/default/gpu-limits.
set -euo pipefail

POWER_LIMIT_W="${POWER_LIMIT_W:-200}"     # ~70% of 290 W; ML throughput loss is typically ~5–10%
MAX_GPU_CLOCK_MHZ="${MAX_GPU_CLOCK_MHZ:-1600}"
MIN_GPU_CLOCK_MHZ="${MIN_GPU_CLOCK_MHZ:-210}"
[[ -f /etc/default/gpu-limits ]] && source /etc/default/gpu-limits

nvidia-smi -pm 1                                   # persistence mode: settings stay while no process uses the GPU
nvidia-smi -pl "$POWER_LIMIT_W"
nvidia-smi -lgc "$MIN_GPU_CLOCK_MHZ,$MAX_GPU_CLOCK_MHZ"
nvidia-smi --query-gpu=name,power.limit,clocks.max.graphics,persistence_mode --format=csv
