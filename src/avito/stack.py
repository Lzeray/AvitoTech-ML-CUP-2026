"""Level-2 stacking on val: small LightGBM lambdarank over level-1 scores, covis and item statistics. K-fold by user.

Level-1 scores must be out-of-fold on val (or come from models that never saw val), otherwise the stack trusts them
too much. Deliberately few features and shallow trees: val has only 14k feeds, and a 79-feature stack overfit here.

    python -m avito.stack --runs nn_v1_ft1 cb_v1 --name stack_v1 [--save]
"""

from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import polars as pl

from avito.data import WORK_DIR
from avito.metric import ndcg
from avito.splits import half_a, user_folds
from avito.submission import save

KEYS = ["feed_id", "item_id"]
COVIS = ["cv_log", "cv_norm", "pos_log"]
STATS = ["st_shows", "st_clicks", "st_ctr", "st_hist", "st_age", "st_last"]


def z(col: str) -> pl.Expr:
    return (pl.col(col) - pl.col(col).mean().over("feed_id")) / (pl.col(col).std().over("feed_id") + 1e-9)


def frame(base: pl.DataFrame, runs: list[str], fname: str, split: str, covis_file: str) -> tuple[pl.DataFrame, list[str]]:
    df = base
    run_dir = WORK_DIR.parent / "runs"
    for r in runs:
        df = df.join(pl.read_parquet(run_dir / r / fname).select(*KEYS, pl.col("score").alias(r)), on=KEYS, validate="1:1")
    df = df.join(pl.read_parquet(WORK_DIR / "covis" / covis_file).select(*KEYS, *COVIS), on=KEYS, validate="1:1")
    df = df.join(pl.read_parquet(WORK_DIR / "item_stats" / f"{split}.parquet").select(*KEYS, *STATS), on=KEYS, validate="1:1")
    if df.height != base.height:
        raise ValueError(f"{fname}: inputs cover {df.height} of {base.height} pairs")
    # only within-feed values: the absolute level of a score differs between OOF and full-val refits
    feats = []
    for c in runs + COVIS + STATS:
        df = df.with_columns(z(c).cast(pl.Float32).alias(f"z_{c}"))
        feats.append(f"z_{c}")
    for c in runs:
        df = df.with_columns((pl.col(c).rank("average").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32).alias(f"r_{c}"))
        feats.append(f"r_{c}")
    return df.sort("feed_id", maintain_order=True), feats


def groups(df: pl.DataFrame) -> np.ndarray:
    return df.group_by("feed_id", maintain_order=True).len()["len"].to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--leaves", type=int, default=7)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()

    run_dir = WORK_DIR.parent / "runs"
    users = pl.concat([pl.read_parquet(p, columns=["feed_id", "user_id"]) for p in
                       sorted((WORK_DIR.parent / "competition" / "val" / "impressions").glob("part-*.parquet"))])
    base = pl.read_parquet(run_dir / a.runs[0] / "oof_val.parquet").select(*KEYS, "target").join(users, on="feed_id")
    va, feats = frame(base, a.runs, "oof_val.parquet", "val", "val_all_w5.parquet")
    y, fid = va["target"].to_numpy().astype(np.int32), va["feed_id"].to_numpy()
    X = va.select(feats).to_numpy()
    fold = user_folds(va["user_id"], a.folds, a.seed)
    params = dict(objective="lambdarank", metric="ndcg", eval_at=[30], learning_rate=a.lr, num_leaves=a.leaves,
                  min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
                  lambdarank_truncation_level=30, verbose=-1, num_threads=4, seed=a.seed)

    oof, iters = np.zeros(va.height), []
    for k in range(a.folds):
        tr, te = fold != k, fold == k
        dtr = lgb.Dataset(X[tr], y[tr], group=groups(va.filter(pl.Series(tr))), feature_name=feats)
        dte = lgb.Dataset(X[te], y[te], group=groups(va.filter(pl.Series(te))), reference=dtr)
        m = lgb.train(params, dtr, 1500, valid_sets=[dte], callbacks=[lgb.early_stopping(150, verbose=False)])
        iters.append(m.best_iteration)
        oof[te] = m.predict(X[te], num_iteration=m.best_iteration)
        print(f"fold {k}: iter {m.best_iteration}, stack {ndcg(fid[te], oof[te], y[te]):.5f}, "
              f"{a.runs[0]} {ndcg(fid[te], va[a.runs[0]].to_numpy()[te], y[te]):.5f}", flush=True)
    half = half_a(va["user_id"])
    res = {"val_all": ndcg(fid, oof, y), "val_A": ndcg(fid[half], oof[half], y[half]), "val_B": ndcg(fid[~half], oof[~half], y[~half]),
           "iters": iters}
    print("OOF", json.dumps(res), flush=True)

    n_iter = max(1, int(np.mean(iters)))
    full = lgb.train(params, lgb.Dataset(X, y, group=groups(va), feature_name=feats), n_iter)
    imp = sorted(zip(feats, full.feature_importance("gain")), key=lambda t: -t[1])
    print("gain share:", {k: round(float(v / sum(x for _, x in imp)), 3) for k, v in imp[:10]}, flush=True)

    out = run_dir / a.name
    out.mkdir(parents=True, exist_ok=True)
    va.select(*KEYS, "target").with_columns(score=pl.Series(oof)).write_parquet(out / "oof_val.parquet")
    (out / "run.json").write_text(json.dumps({"args": vars(a), "metrics": res}, indent=2))
    if a.save:
        tb = pl.read_parquet(run_dir / a.runs[0] / "pred_test.parquet").select(*KEYS)
        te, _ = frame(tb, a.runs, "pred_test.parquet", "test", "test_all_w5.parquet")
        p = te.select(*KEYS).with_columns(score=pl.Series(full.predict(te.select(feats).to_numpy())))
        p.write_parquet(out / "pred_test.parquet")
        save(p, a.name)


if __name__ == "__main__":
    main()
