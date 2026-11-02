"""GPU load test: sustained bf16 matmuls + on/off bursts (worst case for PSU transients).

Usage: python stress_test.py [--sustained 120] [--bursts 30]
Run `nvidia-smi --query-gpu=timestamp,power.draw,clocks.gr,temperature.gpu --format=csv -lms 200` alongside to log telemetry.
"""

import argparse
import time

import torch


def load(seconds: float, a: torch.Tensor, b: torch.Tensor) -> int:
    n = 0
    end = time.time() + seconds
    while time.time() < end:
        for _ in range(20):
            a @ b
        torch.cuda.synchronize()
        n += 20
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sustained", type=float, default=120)
    ap.add_argument("--bursts", type=int, default=30)
    args = ap.parse_args()

    dev = torch.device("cuda")
    a = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
    b = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
    flop = 2 * 8192**3

    print(f"sustained load {args.sustained:.0f}s ...", flush=True)
    t0 = time.time()
    n = load(args.sustained, a, b)
    dt = time.time() - t0
    print(f"  {n * flop / dt / 1e12:.1f} TFLOPS bf16", flush=True)

    print(f"{args.bursts} bursts (1.5s load / 1.5s idle) ...", flush=True)
    for _ in range(args.bursts):
        load(1.5, a, b)
        time.sleep(1.5)
    print("done", flush=True)


if __name__ == "__main__":
    main()
