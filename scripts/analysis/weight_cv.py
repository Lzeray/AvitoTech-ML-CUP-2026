"""Honest CV of blend weights on val: coordinate ascent on 4 user folds, score the 5th, compare to equal weights.

    uv run python scripts/analysis/weight_cv.py --preset mean5 --pool top10

Equal weights are the reference. Weights are optimized on the mean per-feed NDCG of the training folds with a coarse
grid per coordinate and a few passes, so the result shows whether *any* weight fitting generalizes across users.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from avito.data import WORK_DIR, part_files
from avito.metric import ndcg, ndcg_per_feed
from avito.splits import user_folds

KEYS = ["feed_id", "item_id"]
RUNS = WORK_DIR.parent / "runs"
CACHE = WORK_DIR / "cache" / "zlab"
REF = "nn_s57_d128_gru_h256_s42_ftsam"


def idx():
    p = CACHE / "_idx.npz"
    if p.exists():
        d = np.load(p)
        if "uid" in d:
            return d["fid"], d["y"], d["uid"]
    base = pl.read_parquet(RUNS / REF / "oof_val.parquet").select(*KEYS, "target")
    fu = pl.concat([pl.read_parquet(q, columns=["feed_id", "user_id"]) for q in part_files("val")]).sort("feed_id")
    fids = fu["feed_id"].to_numpy()
    fid = base["feed_id"].to_numpy()
    uid = fu["user_id"].to_numpy()[np.searchsorted(fids, fid)]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(p, fid=fid, y=base["target"].to_numpy(), uid=uid)
    return fid, base["target"].to_numpy(), uid


def z(run: str, fid: np.ndarray) -> np.ndarray:
    p = CACHE / f"{run}.npy"
    if p.exists():
        return np.load(p)
    sc = pl.read_parquet(RUNS / run / "oof_val.parquet").select(*KEYS, "score")
    d = pl.DataFrame({"f": fid.astype(np.int64), "s": sc["score"].to_numpy().astype(np.float64)})
    zz = d.select(((pl.col("s") - pl.col("s").mean().over("f")) / (pl.col("s").std().over("f") + 1e-9)).alias("z"))["z"].to_numpy()
    zz = np.nan_to_num(zz, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(p, zz)
    return zz


def feed_mean(fid: np.ndarray, s: np.ndarray, y: np.ndarray) -> float:
    return float(ndcg_per_feed(fid, s, y)[1].mean())


def coord_ascent(fid, y, Z, w0, grid, passes=3):
    w = w0.copy()
    best = feed_mean(fid, Z @ w, y)
    for _ in range(passes):
        improved = False
        for j in range(len(w)):
            cur = w[j]
            for g in grid:
                if g == cur:
                    continue
                w[j] = g
                v = feed_mean(fid, Z @ w, y)
                if v > best + 1e-9:
                    best, cur, improved = v, g, True
            w[j] = cur
        if not improved:
            break
    return w, best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="mean5", help="comma separated runs or a preset name")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--grid", default="0,0.25,0.5,0.75,1,1.25,1.5,2")
    args = ap.parse_args()

    fid, y, uid = idx()
    presets = {
        "mean5": "nn_s57_d128_gru_h256_s42_ftsam,nn_s56_d128_gru_attn_s42_ft2e5,nn_s57_d128_gru_h256_s43_ft2e5,"
                 "nn_s54_d128_diff_ls_s44_ft2e5,nn_s57_d128_gru_h256_s44_ft2e5",
        "top8": "nn_s57_d128_gru_h256_s42_ftsam,nn_s57_d128_gru_h256_s44_ft2e5,nn_s57_d128_gru_h256_s43_ft2e5,"
                "nn_s59_d128_ssd_h256_s42_ft2e5,nn_s57_d128_gru_h256_s45_ft2e5,nn_s54_d128_diff_ls_s44_ft2e5,"
                "nn_s55_d128_gru_s44_ft2e5,nn_s56_d128_gru_attn_s42_ft2e5",
    }
    names = presets.get(args.preset, args.preset).split(",")
    Z = np.stack([z(r, fid) for r in names], 1)
    grid = [float(x) for x in args.grid.split(",")]
    fold = user_folds(uid, args.folds, 42)

    eq = feed_mean(fid, Z.mean(1), y)
    print(f"pool {len(names)}: {names}")
    print(f"equal weights all={eq:.6f}")

    oof_w = np.zeros(len(y))
    oof_eq = Z.mean(1)
    ws = []
    for k in range(args.folds):
        tr = fold != k
        w, v = coord_ascent(fid[tr], y[tr], Z[tr], np.ones(len(names)), grid)
        ws.append(w)
        print(f"fold {k}: train {v:.6f} w={np.round(w, 2).tolist()}")
            # apply to the held-out fold
        oof_w[~tr] = (Z[~tr] @ w)
    print(f"weights OOF  all={feed_mean(fid, oof_w, y):.6f}  (equal {eq:.6f})")
    v_eq = feed_mean(fid, oof_eq, y)
    print(f"delta {feed_mean(fid, oof_w, y) - v_eq:+.6f}")

    w_full, v_full = coord_ascent(fid, y, Z, np.ones(len(names)), grid)
    print(f"fit on all val: {v_full:.6f} w={np.round(w_full, 3).tolist()}")


if __name__ == "__main__":
    main()
