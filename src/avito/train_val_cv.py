"""LightGBM lambdarank trained ONLY on val (unbiased, same distribution as test), K-fold by user.

Reports OOF NDCG on val, then fits on the whole val with the mean best iteration and predicts test.
Optionally adds a stacked score from another model (e.g. CatBoost-on-train) as a feature: --stack runs/<name>.

    python -m avito.train_val_cv --name lgb_val_v1
"""

from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import polars as pl

from avito.data import WORK_DIR
from avito.metric import ndcg
from avito.splits import user_folds

ID_COLS = ["feed_id", "item_id", "user_id", "timestamp", "target", "pos"]


def load(split: str) -> pl.DataFrame:
    files = sorted((WORK_DIR / "features_v1" / split).glob("*.parquet"))
    return pl.concat([pl.read_parquet(f) for f in files]).sort("feed_id", maintain_order=True)


def groups(df: pl.DataFrame) -> np.ndarray:
    return df.group_by("feed_id", maintain_order=True).len()["len"].to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--stack", default=None, help="run dir with oof_val.parquet/pred_test.parquet to use as a feature")
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out = WORK_DIR.parent / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    va, te = load("val"), load("test")
    if a.stack:
        sd = WORK_DIR.parent / "runs" / a.stack
        va = va.join(pl.read_parquet(sd / "oof_val.parquet").select("feed_id", "item_id", stack_score="score"),
                     on=["feed_id", "item_id"], how="left", maintain_order="left")
        te = te.join(pl.read_parquet(sd / "pred_test.parquet").select("feed_id", "item_id", stack_score="score"),
                     on=["feed_id", "item_id"], how="left", maintain_order="left")
        for df_name in ("va", "te"):
            df = locals()[df_name]
            df = df.with_columns(stack_rank=pl.col("stack_score").rank().over("feed_id") / pl.col("n_cand"))
            locals()[df_name]  # noqa: B018
            if df_name == "va":
                va = df
            else:
                te = df
    feats = [c for c in va.columns if c not in ID_COLS]

    params = dict(objective="lambdarank", metric="ndcg", eval_at=[1000], learning_rate=a.lr, num_leaves=a.leaves,
                  min_data_in_leaf=100, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
                  lambdarank_truncation_level=30, verbose=-1, num_threads=12, seed=a.seed)
    fold = user_folds(va["user_id"], a.folds, a.seed)
    oof = np.zeros(va.height)
    best_iters = []
    t0 = time.time()
    for k in range(a.folds):
        trm, vam = fold != k, fold == k
        dtr, dva = va.filter(trm), va.filter(vam)
        ds_tr = lgb.Dataset(dtr.select(feats).to_numpy(), dtr["target"].to_numpy(), group=groups(dtr),
                            feature_name=feats, categorical_feature=["category_id"])
        ds_va = lgb.Dataset(dva.select(feats).to_numpy(), dva["target"].to_numpy(), group=groups(dva),
                            reference=ds_tr)
        m = lgb.train(params, ds_tr, num_boost_round=3000, valid_sets=[ds_va],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[vam] = m.predict(dva.select(feats).to_numpy(), num_iteration=m.best_iteration)
        best_iters.append(m.best_iteration)
        s = ndcg(dva["feed_id"].to_numpy(), oof[vam], dva["target"].to_numpy())
        print(f"fold {k}: best_iter={m.best_iteration} ndcg={s:.5f} ({time.time() - t0:.0f}s)", flush=True)

    oof_ndcg = ndcg(va["feed_id"].to_numpy(), oof, va["target"].to_numpy())
    n_final = int(np.mean(best_iters) * 1.1)
    print(f"OOF val NDCG = {oof_ndcg:.5f}; final rounds {n_final}", flush=True)

    ds_all = lgb.Dataset(va.select(feats).to_numpy(), va["target"].to_numpy(), group=groups(va),
                         feature_name=feats, categorical_feature=["category_id"])
    final = lgb.train(params, ds_all, num_boost_round=n_final)
    pred = final.predict(te.select(feats).to_numpy())
    imp = sorted(zip(feats, final.feature_importance("gain")), key=lambda x: -x[1])
    print("top features:", [(f, round(v)) for f, v in imp[:20]], flush=True)

    va.select("feed_id", "item_id", "target").with_columns(score=pl.Series(oof)).write_parquet(out / "oof_val.parquet")
    te.select("feed_id", "item_id").with_columns(score=pl.Series(pred, dtype=pl.Float32)).write_parquet(
        out / "pred_test.parquet")
    (out / "run.json").write_text(json.dumps({"args": vars(a), "oof_val_ndcg": oof_ndcg, "best_iters": best_iters,
                                              "features": feats}, indent=2))
    print(f"DONE -> {out}", flush=True)


if __name__ == "__main__":
    main()
