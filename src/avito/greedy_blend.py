"""Greedy forward selection of equal-weight z-score blends over run predictions on val, then (optionally) test submission.

Picks the best version per run name (runs/ and optional backup dirs) by val_all in run.json. Selection maximizes
mean NDCG on val; also reports A/B halves. Use --b-floor to prefer blends whose B does not collapse.

    python -m avito.greedy_blend --max-steps 15 --save-as greedy_best
    python -m avito.greedy_blend --names nn_s54... nn_s55... --max-steps 20
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from avito.data import WORK_DIR, part_files
from avito.metric import ndcg
from avito.splits import half_a
from avito.submission import save

KEYS = ["feed_id", "item_id"]


def run_dirs(extra: list[str]) -> list[Path]:
    ds = [WORK_DIR.parent / "runs"]
    for e in extra:
        p = Path(e)
        if p.exists():
            ds.append(p)
    # common backup pattern on gpu-box
    base = WORK_DIR.parent / "runs"
    if base.exists():
        for p in sorted(base.glob("_bak_restart_*")):
            ds.append(p)
    return ds


def val_score(path: Path) -> float:
    rj = path / "run.json"
    if not rj.exists():
        return -1.0
    try:
        r = json.loads(rj.read_text())
        v = r.get("val_all")
        if v is None:
            v = (r.get("metrics") or {}).get("val_all")
        return float(v) if v is not None else -1.0
    except Exception:
        return -1.0


def best_run(name: str, dirs: list[Path]) -> tuple[Path, float] | None:
    best, bv = None, -1e9
    for d in dirs:
        p = d / name
        if (p / "oof_val.parquet").exists():
            v = val_score(p)
            if v > bv:
                bv, best = v, p
    return (best, bv) if best is not None else None


def z_by_feed(s: np.ndarray, fid: np.ndarray) -> np.ndarray:
    d = pl.DataFrame({"f": fid.astype(np.int64), "s": s.astype(np.float64)})
    return d.select(((pl.col("s") - pl.col("s").mean().over("f")) / (pl.col("s").std().over("f") + 1e-9)).alias("z")).to_numpy().ravel()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="*", default=None, help="subset of run names; default: all *_ft2e5/*_ftsam with oof")
    ap.add_argument("--extra-runs", nargs="*", default=[], help="extra run directories to search")
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--save-as", default=None, help="submission name (without date prefix handled by save)")
    ap.add_argument("--pick-step", type=int, default=None, help="step to save (1-based); default: best by all NDCG")
    ap.add_argument("--b-floor", type=float, default=None, help="penalize selections with B below this")
    a = ap.parse_args()

    dirs = run_dirs(a.extra_runs)
    pool: dict[str, tuple[Path, float]] = {}
    if a.names:
        for n in a.names:
            br = best_run(n, dirs)
            if br:
                pool[n] = br
    else:
        seen = set()
        for d in dirs:
            if not d.exists():
                continue
            for name in os.listdir(d):
                if not (name.endswith("_ft2e5") or name.endswith("_ftsam")):
                    continue
                if name in seen:
                    continue
                br = best_run(name, dirs)
                if br:
                    pool[name] = br
                    seen.add(name)
    if not pool:
        raise SystemExit("no runs found")

    first = next(iter(pool))
    df0 = pl.read_parquet(pool[first][0] / "oof_val.parquet").select(*KEYS, "target")
    fid = df0["feed_id"].to_numpy()
    y = df0["target"].to_numpy()
    fu = pl.concat([pl.read_parquet(p, columns=["feed_id", "user_id"]) for p in part_files("val")]).sort("feed_id")
    fids = fu["feed_id"].to_numpy()
    half = half_a(fu["user_id"].to_numpy()[np.searchsorted(fids, fid)])

    print(f"pool {len(pool)} runs, val feeds {df0['feed_id'].n_unique()}", flush=True)
    scores: dict[str, np.ndarray] = {}
    paths: dict[str, Path] = {}
    for name, (p, v) in sorted(pool.items()):
        sc = pl.read_parquet(p / "oof_val.parquet").select(*KEYS, "score")
        m = df0.join(sc, on=KEYS, how="left")
        if m["score"].null_count():
            print(f"skip {name}: missing", flush=True)
            continue
        scores[name] = z_by_feed(m["score"].cast(pl.Float64).to_numpy(), fid)
        paths[name] = p
    print(f"loaded {len(scores)}", flush=True)

    remaining = set(scores.keys())
    selected: list[str] = []
    history = []
    for step in range(min(a.max_steps, len(scores))):
        best_n, best_sc, best_m = None, -1e18, None
        base = np.zeros(len(fid), dtype=np.float64)
        for n in selected:
            base += scores[n]
        for n in remaining:
            s = base + scores[n]
            v = float(ndcg(fid, s, y))
            va = float(ndcg(fid[half], s[half], y[half]))
            vb = float(ndcg(fid[~half], s[~half], y[~half]))
            sc = v
            if a.b_floor is not None and vb < a.b_floor:
                sc = v - 10.0 * (a.b_floor - vb)
            if sc > best_sc:
                best_sc, best_n, best_m = sc, n, (v, va, vb)
        assert best_n is not None
        selected.append(best_n)
        remaining.remove(best_n)
        history.append({"step": step + 1, "name": best_n, "all": best_m[0], "A": best_m[1], "B": best_m[2]})
        print(f"step {step+1}: +{best_n}  all={best_m[0]:.6f} A={best_m[1]:.6f} B={best_m[2]:.6f}", flush=True)

    if a.save_as:
        pick = a.pick_step
        if pick is None:
            pick = max(range(len(history)), key=lambda i: history[i]["all"]) + 1
        names = selected[:pick]
        print(f"saving step {pick}: {names}", flush=True)
        # val recompute
        vs = sum(scores[n] for n in names)
        print(f"val {ndcg(fid,vs,y):.6f} A {ndcg(fid[half],vs[half],y[half]):.6f} B {ndcg(fid[~half],vs[~half],y[~half]):.6f}", flush=True)
        test_df = None
        test_s = None
        t_f = None
        for n in names:
            tp = paths[n] / "pred_test.parquet"
            to = pl.read_parquet(tp).select(*KEYS, "score")
            if test_df is None:
                test_df = to.select(*KEYS)
                t_f = test_df["feed_id"].to_numpy()
                test_s = np.zeros(len(t_f), dtype=np.float64)
                tm = to
            else:
                tm = test_df.join(to, on=KEYS, how="left")
            zs = z_by_feed(tm["score"].cast(pl.Float64).to_numpy(), t_f)
            test_s += zs
        out = test_df.with_columns(score=pl.Series(test_s))
        save(out.select(*KEYS, "score"), a.save_as)

    print("GREEDY=" + json.dumps(selected), flush=True)


if __name__ == "__main__":
    main()
