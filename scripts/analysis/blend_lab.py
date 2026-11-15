"""Fast playground for within-feed z blends on val: caches per-run z arrays, scores named blends, bootstrap CIs.

    uv run python scripts/analysis/blend_lab.py --base nn_a nn_b --add nn_c=0.5 nn_d=1
    uv run python scripts/analysis/blend_lab.py --blend "m5=nn_a nn_b nn_c" --blend "m5+c=nn_a nn_b nn_c nn_d"

z is per feed over the run's oof_val.parquet score; the target/feed order comes from the first run (all runs share it).
Cache: data/cache/zval/<run>.npy (float32), plus feed ids, targets, half mask.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import polars as pl

from avito.data import WORK_DIR, part_files
from avito.metric import ndcg
from avito.splits import half_a

KEYS = ["feed_id", "item_id"]
RUNS = WORK_DIR.parent / "runs"
CACHE = WORK_DIR / "cache" / "zlab"
REF = "nn_s57_d128_gru_h256_s42_ftsam"  # row order reference: full val candidate list


def _idx():
    p = CACHE / "_idx.npz"
    if p.exists():
        d = np.load(p)
        if "half" in d and "uid" in d:
            return d["fid"], d["y"], d["half"]
    base = pl.read_parquet(RUNS / REF / "oof_val.parquet").select(*KEYS, "target")
    fid = base["feed_id"].to_numpy()
    y = base["target"].to_numpy()
    fu = pl.concat([pl.read_parquet(p, columns=["feed_id", "user_id"]) for p in part_files("val")]).sort("feed_id")
    fids = fu["feed_id"].to_numpy()
    uid = fu["user_id"].to_numpy()[np.searchsorted(fids, fid)]
    half = half_a(uid)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(p, fid=fid, y=y, uid=uid, half=half)
    return fid, y, half


def z(run: str, fid: np.ndarray) -> np.ndarray:
    p = CACHE / f"{run}.npy"
    if p.exists():
        return np.load(p)
    sc = pl.read_parquet(RUNS / run / "oof_val.parquet").select(*KEYS, "score")
    if sc.height != fid.shape[0]:
        raise SystemExit(f"{run}: {sc.height} rows vs {fid.shape[0]}")
    d = pl.DataFrame({"f": fid.astype(np.int64), "s": sc["score"].to_numpy().astype(np.float64)})
    zz = d.select(((pl.col("s") - pl.col("s").mean().over("f")) / (pl.col("s").std().over("f") + 1e-9)).alias("z"))["z"].to_numpy()
    zz = np.nan_to_num(zz, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(p, zz)
    return zz


def score(fid, y, half, s: np.ndarray) -> tuple[float, float, float]:
    return (float(ndcg(fid, s, y)), float(ndcg(fid[half], s[half], y[half])), float(ndcg(fid[~half], s[~half], y[~half])))


def boot(fid, y, half, s_base, s_new, n=2000, seed=0):
    """Bootstrap over feeds of the per-feed NDCG difference, new minus base."""
    from avito.metric import ndcg_per_feed

    f_b = ndcg_per_feed(fid, s_base, y)[1]
    f_n = ndcg_per_feed(fid, s_new, y)[1]
    assert f_b.shape == f_n.shape
    d = f_n - f_b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    ci = d[idx].mean(1)
    return float(d.mean()), float(np.quantile(ci, 0.025)), float(np.quantile(ci, 0.975))


def parse_blend(spec: str) -> tuple[str, dict[str, float]]:
    name, _, rest = spec.partition("=")
    w = {}
    for tok in rest.split():
        r, _, v = tok.partition("=")
        w[r] = float(v) if v else 1.0
    return name.strip(), w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", action="append", default=[], help="name=run1 run2 run3=0.5 ...")
    ap.add_argument("--base", nargs="*", default=[], help="reference blend (equal weights), printed first")
    ap.add_argument("--add", nargs="*", default=[], help="run[=w] added to the base, w grid checked")
    ap.add_argument("--boot", action="store_true", help="bootstrap CI of every blend against the first one printed")
    a = ap.parse_args()

    fid, y, half = _idx()
    sweeps = {}

    print(f"feeds {len(np.unique(fid))} rows {len(y)}")
    results: list[tuple[str, np.ndarray]] = []
    if a.base:
        s = sum(z(r, fid) for r in a.base)
        results.append(("base " + " ".join(a.base), s))
    for spec in a.blend:
        name, w = parse_blend(spec)
        s = sum(wt * z(r, fid) for r, wt in w.items())
        results.append((name, s))
    for name, s in results:
        v, va, vb = score(fid, y, half, s)
        print(f"{name:60s} all={v:.6f} A={va:.6f} B={vb:.6f}")
    if a.add and results:
        base_s = results[0][1]
        bv = score(fid, y, half, base_s)[0]
        for tok in a.add:
            r, _, v = tok.partition("=")
            for w in ([float(v)] if v else [0.2, 0.4, 0.6, 0.8, 1.0]):
                s = base_s + w * z(r, fid)
                val, va, vb = score(fid, y, half, s)
                print(f"+{r} w={w:.2f} all={val:.6f} A={va:.6f} B={vb:.6f} d={val - bv:+.6f}")
    if a.boot and len(results) > 1:
        base_s = results[0][1]
        for name, s in results[1:]:
            d, lo, hi = boot(fid, y, half, base_s, s)
            print(f"boot {name:50s} d={d:+.6f} [{lo:+.6f}, {hi:+.6f}]")


if __name__ == "__main__":
    main()
