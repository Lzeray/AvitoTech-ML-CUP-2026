"""Do item_recent features add signal over a blend? LightGBM learns a correction on val, with the blend as init_score.

Folds are by user, and the base models must not have seen the fold they are scored on, so use OOF runs.

    python -m avito.residual --feats val --base nn_v1=1 cb_v1=0.25 --sets items=i_ hist=h_ both=i_,h_
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "6")

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from avito.data import WORK_DIR, part_files
from avito.metric import ndcg_per_feed

KEYS = ["feed_id", "item_id"]
ROUNDS = (10, 25, 50, 100, 200)
PARAMS = {"objective": "lambdarank", "lambdarank_truncation_level": 30, "learning_rate": 0.03, "num_leaves": 7,
          "min_data_in_leaf": 500, "feature_fraction": 0.3, "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 20,
          "num_threads": 6, "verbose": -1, "seed": 17}


def within_feed_z(x: np.ndarray, grp: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    d = x - (np.bincount(grp, x) / cnt)[grp]
    return d / (np.sqrt(np.bincount(grp, d * d) / cnt)[grp] + 1e-9)


def add_runs(df: pl.DataFrame, base: dict[str, float], runs_dirs: list[Path]) -> pl.DataFrame:
    for r in base:
        path = next(d / r / "oof_val.parquet" for d in runs_dirs if (d / r / "oof_val.parquet").exists())
        df = df.join(pl.read_parquet(path).select(*KEYS, pl.col("score").alias(f"run_{r}")), on=KEYS, validate="1:1")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="val")
    ap.add_argument("--base", nargs="+", required=True, help="run=weight")
    ap.add_argument("--covis", nargs="*", default=[], help="feature=weight from work/covis/val_all_w5.parquet")
    ap.add_argument("--sets", nargs="+", required=True, help="name=prefix,prefix")
    ap.add_argument("--runs-dirs", nargs="*", default=[str(WORK_DIR.parent / "runs"), str(WORK_DIR.parent / "laptop_old" / "runs")])
    a = ap.parse_args()

    base_w = {k: float(v) for k, v in (x.split("=") for x in a.base)}
    cov_w = {k: float(v) for k, v in (x.split("=") for x in a.covis)}
    df = pl.read_parquet(WORK_DIR / "item_recent" / f"{a.feats}.parquet")
    df = add_runs(df, base_w, [Path(d) for d in a.runs_dirs])
    if cov_w:
        df = df.join(pl.read_parquet(WORK_DIR / "covis" / "val_all_w5.parquet").select(*KEYS, *cov_w), on=KEYS, validate="1:1")
    df = df.sort("feed_id", maintain_order=True)
    fid, y, uid = df["feed_id"].to_numpy(), df["target"].to_numpy().astype(np.int32), df["user_id"].to_numpy()
    uf, st, cnt = np.unique(fid, return_index=True, return_counts=True)
    grp = np.repeat(np.arange(len(uf)), cnt)
    base = sum(w * within_feed_z(df[f"run_{r}"].to_numpy(), grp, cnt) for r, w in base_w.items())
    for c, w in cov_w.items():
        base = base + w * within_feed_z(df[c].to_numpy(), grp, cnt)
    pf = lambda s: ndcg_per_feed(fid, s, y)[1]
    b = pf(base)

    users = pl.concat([pl.read_parquet(f, columns=["feed_id", "user_id"]) for f in part_files("val")])
    half_a = set(users.filter(pl.col("user_id").hash(seed=17) % 2 == 0)["feed_id"].to_list())
    half = np.array([f in half_a for f in uf])
    print(f"base {b.mean():.5f}  A {b[half].mean():.5f}  B {b[~half].mean():.5f}", flush=True)
    fold = (uid.astype(np.int64) * 2654435761 % 4294967296) % 5
    rng = np.random.default_rng(0)
    cols_all = [c for c in df.columns if c[:2] in ("i_", "h_", "c_")]
    for spec in a.sets:
        name, prefixes = spec.split("=")
        cols = [c for c in cols_all if c.startswith(tuple(prefixes.split(",")))]
        X = np.nan_to_num(df.select(cols).to_numpy().astype(np.float32))
        oof = {r: base.copy() for r in ROUNDS}
        imp = np.zeros(len(cols))
        for k in range(5):
            tr = fold != k
            g = np.bincount(grp[tr])
            ds = lgb.Dataset(X[tr], label=y[tr], group=g[g > 0], init_score=base[tr], params={"max_bin": 63, "verbose": -1})
            m = lgb.train(PARAMS, ds, num_boost_round=max(ROUNDS))
            imp += m.feature_importance("gain")
            for r in ROUNDS:
                oof[r][~tr] = base[~tr] + m.predict(X[~tr], num_iteration=r)
        print(f"== {name}: {len(cols)} features", flush=True)
        for r in ROUNDS:
            d = pf(oof[r]) - b
            ci = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
            print(f"  rounds {r:3d}: {d.mean():+.5f} [{np.quantile(ci, .025):+.5f}, {np.quantile(ci, .975):+.5f}]  "
                  f"A {d[half].mean():+.5f} B {d[~half].mean():+.5f}", flush=True)
        print("  top:", [(cols[i], int(imp[i])) for i in np.argsort(imp)[::-1][:8]], flush=True)


if __name__ == "__main__":
    main()
