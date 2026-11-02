"""Teacher signal: learn to reproduce the production ranker's order from train `pos`, apply it where `pos` is absent.

Train feeds are shown in prod order, so `pos` grades every candidate of a feed, while clicks only label ~1.7 of ~78.
The target is the percentile of `pos` within the feed; clicks are not used at all.

    python -m avito.prod_imitator --name imit_v1 --parts 8 --blend nn_v1_ft1=1 cb_v1=0.1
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

ID_COLS = ["feed_id", "item_id", "user_id", "timestamp", "target", "pos"]
KEYS = ["feed_id", "item_id"]


def load(split: str, parts: int = 0) -> pl.DataFrame:
    files = sorted((WORK_DIR / "features_v1" / split).glob("*.parquet"))
    if parts:
        files = [files[i] for i in np.linspace(0, len(files) - 1, parts).round().astype(int)]
    return pl.concat([pl.read_parquet(f) for f in files])


def z(col: str) -> pl.Expr:
    return (pl.col(col) - pl.col(col).mean().over("feed_id")) / (pl.col(col).std().over("feed_id") + 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--parts", type=int, default=8)
    ap.add_argument("--trees", type=int, default=400)
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--blend", nargs="*", default=[], help="run=weight: measure the increment over this z-sum on val")
    a = ap.parse_args()

    t0 = time.time()
    tr = load("train", a.parts).with_columns(
        (pl.col("pos").rank("average").over("feed_id") / pl.len().over("feed_id")).alias("_y"))
    feats = [c for c in tr.columns if c not in ID_COLS and c != "_y"]
    print(f"train {tr.height} rows, {len(feats)} features, {time.time() - t0:.0f}s", flush=True)
    d = lgb.Dataset(tr.select(feats).to_numpy(), tr["_y"].to_numpy(), feature_name=feats, categorical_feature=["category_id"],
                    free_raw_data=True)
    del tr
    params = dict(objective="regression", learning_rate=0.05, num_leaves=a.leaves, min_data_in_leaf=200, feature_fraction=0.7,
                  bagging_fraction=0.5, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=a.threads, seed=a.seed)
    m = lgb.train(params, d, a.trees)
    print(f"fit done {time.time() - t0:.0f}s", flush=True)
    imp = sorted(zip(feats, m.feature_importance("gain")), key=lambda t: -t[1])
    print("gain share:", {k: round(float(v / sum(x for _, x in imp)), 3) for k, v in imp[:12]}, flush=True)

    out = WORK_DIR.parent / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    va = load("val")
    # a small percentile of pos means "prod puts it on top"
    p = va.select(*KEYS, "target").with_columns(score=pl.Series(-m.predict(va.select(feats).to_numpy())))
    p.write_parquet(out / "oof_val.parquet")
    f, s, y = p["feed_id"].to_numpy(), p["score"].to_numpy(), p["target"].to_numpy()
    single = ndcg(f, s, y)
    print(f"imitator alone on val NDCG {single:.5f}", flush=True)
    te = load("test")
    te.select(*KEYS).with_columns(score=pl.Series(-m.predict(te.select(feats).to_numpy()), dtype=pl.Float32)).write_parquet(
        out / "pred_test.parquet")

    res = {"single": single, "args": vars(a)}
    if a.blend:
        weights = {k: float(v) for k, v in (x.split("=") for x in a.blend)}
        j = p.select(*KEYS, "target", _imit="score")
        for r in weights:
            j = j.join(pl.read_parquet(WORK_DIR.parent / "runs" / r / "oof_val.parquet").select(*KEYS, pl.col("score").alias(r)), on=KEYS)
        c = pl.read_parquet(WORK_DIR / "covis" / "val_all_w5.parquet").select(*KEYS, "cv_log", "pos_log")
        j = j.join(c, on=KEYS).with_columns(*[z(x).alias(x) for x in [*weights, "cv_log", "pos_log", "_imit"]])
        f, y = j["feed_id"].to_numpy(), j["target"].to_numpy()
        base = sum(w * j[r].to_numpy().astype(np.float64) for r, w in weights.items())
        base = base + 0.05 * j["cv_log"].to_numpy() + 0.05 * j["pos_log"].to_numpy()
        b0 = ndcg(f, base, y)
        print(f"blend without imitator {b0:.5f}", flush=True)
        im = j["_imit"].to_numpy().astype(np.float64)
        res["blend_base"], res["blend"] = b0, {}
        for w in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5):
            v = ndcg(f, base + w * im, y)
            res["blend"][str(w)] = v
            print(f"  + {w} imitator: {v:.5f} ({v - b0:+.5f})", flush=True)
    (out / "run.json").write_text(json.dumps(res, indent=2))
    print(f"DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
