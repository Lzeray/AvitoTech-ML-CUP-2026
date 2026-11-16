"""Print the learned position-bias curve of a trained checkpoint (diagnostic from the PAL / DPIN literature).

If b(pos) is flat, the train stream had little position bias and the whole debiasing branch is not the lever; a steep
drop from the first slots means the relevance tower was fighting the bias tower for the same signal.

    python scripts/analysis/pal_curve.py nn_s57_d128_gru_h256_s42 [--which best|refit] [--run-dir /root/avito/data/runs]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--which", default="best", choices=["best", "refit"])
    ap.add_argument("--run-dir", default="")
    a = ap.parse_args()
    root = Path(a.run_dir) if a.run_dir else Path("data/runs")
    f = root / a.run / f"{a.which}.pt"
    if not f.exists():
        sys.exit(f"missing {f}")
    ck = torch.load(f, map_location="cpu")
    sd, cfg = ck["ema"], ck["cfg"]
    if "pal.weight" not in sd:
        sys.exit(f"{a.run} has no PAL tower (use_pal false)")
    b = sd["pal.weight"].squeeze(-1).double().numpy()
    b = b - b[0]
    print(f"{a.run} [{a.which}] step {ck.get('step', '?')} pal: "
          f"b(1)={b[1]:+.3f} b(2)={b[2]:+.3f} b(3)={b[3]:+.3f} b(5)={b[5]:+.3f} b(10)={b[10]:+.3f} "
          f"b(20)={b[20]:+.3f} b(50)={b[50]:+.3f} b(100)={b[100]:+.3f}")
    print(f"  drop 1->5 {b[1]-b[4]:+.3f}, 1->10 {b[1]-b[9]:+.3f}, 1->50 {b[1]-b[49]:+.3f}; "
          f"slope over 1..10 {float((b[9]-b[0]) / 9):+.4f} per slot")
    print("  curve 1..20:", " ".join(f"{v:+.2f}" for v in b[:20]))
    if "pal_cat.weight" in sd:
        w = sd["pal_cat.weight"].squeeze(-1).double()
        print(f"  pal_cat spread over categories x buckets: std {float(w.std()):.3f}, "
              f"p1 {float(w.quantile(0.01)):+.3f}, p99 {float(w.quantile(0.99)):+.3f}")


if __name__ == "__main__":
    main()
