"""Pointwise models on v1 features, trained on train: they score each candidate alone (click probability), not the
list, so their errors differ from the listwise NN and YetiRank. Meant as cheap ensemble members.

    python -m avito.pointwise --model lgb --name lgb_bin_v1 --train-parts 24
    python -m avito.pointwise --model logreg --name logreg_v1 --train-parts 24

`pos` debiasing as in cb_v1: it is a training feature, replaced by a constant (picked on val half A) at prediction.
Writes runs/<name>/oof_val.parquet (val is not used for training, so it is a fair holdout) and pred_test.parquet.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "8")

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import polars as pl
import torch

from avito.data import WORK_DIR
from avito.metric import ndcg
from avito.splits import half_a
from avito.train_gbdt import ID_COLS, load_lean


def fit_logreg(x: np.ndarray, y: np.ndarray, epochs: int, seed: int):
    """Logistic regression on standardized, quantile-clipped features plus missing indicators.

    Batches are prepared on the fly from the raw float32 matrix, so no full-size copies are made."""
    sub = x[::50]
    lo, hi = np.nanquantile(sub, [.001, .999], axis=0)
    nan_cols = np.isnan(sub).any(0)

    def prep(m: np.ndarray) -> np.ndarray:
        nan = np.isnan(m)
        m = np.clip(np.where(nan, 0, m), lo, hi)
        return np.concatenate([m, nan[:, nan_cols]], 1).astype(np.float32)

    zs = prep(sub)
    mu, sd = zs.mean(0), zs.std(0) + 1e-6
    norm = lambda m: torch.from_numpy((prep(m) - mu) / sd)
    torch.manual_seed(seed)
    lin = torch.nn.Linear(zs.shape[1], 1)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2)
    yt = torch.from_numpy(y.astype(np.float32))
    rng = np.random.default_rng(seed)
    for e in range(epochs):
        perm = rng.permutation(len(y))
        tot = 0.0
        for i in range(0, len(y), 65536):
            b = np.sort(perm[i:i + 65536])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(norm(x[b])).squeeze(1), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(b)
        print(f"epoch {e + 1}: logloss {tot / len(y):.5f}", flush=True)
    w, b0 = lin.weight.detach().numpy()[0], float(lin.bias.detach())
    return lambda m: np.concatenate([((prep(m[i:i + 500000]) - mu) / sd) @ w + b0 for i in range(0, len(m), 500000)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lgb", "logreg"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--train-parts", type=int, default=24)
    ap.add_argument("--rounds", type=int, default=600)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = WORK_DIR.parent / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    files = sorted((WORK_DIR / "features_v1" / "train").glob("*.parquet"))
    feats = [c for c in pl.read_parquet_schema(files[0]) if c not in ID_COLS] + ["pos"]
    x, ids = load_lean("train", feats, a.train_parts)
    y = ids["target"].to_numpy()
    xv, va = load_lean("val", feats[:-1])
    xt, te = load_lean("test", feats[:-1])
    print(f"loaded train {x.shape} val {xv.shape} test {xt.shape} in {time.time() - t0:.0f}s", flush=True)
    with_pos = lambda m, c: np.insert(m, m.shape[1], c, axis=1)

    if a.model == "lgb":
        params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 127, "min_data_in_leaf": 500,
                  "feature_fraction": 0.7, "bagging_fraction": 0.5, "bagging_freq": 1, "lambda_l2": 10,
                  "num_threads": 14, "verbose": -1, "seed": a.seed, "max_bin": 127}
        cat = [feats.index("category_id")]
        m = lgb.train(params, lgb.Dataset(x, y, categorical_feature=cat, free_raw_data=True), num_boost_round=a.rounds)
        predict = lambda q: m.predict(q)
    else:
        predict = fit_logreg(x, y, a.epochs, a.seed)
    del x
    print(f"trained in {time.time() - t0:.0f}s", flush=True)

    fid, tgt = va["feed_id"].to_numpy(), va["target"].to_numpy()
    half = half_a(va["user_id"])
    res, preds = {}, {}
    for c in (0.0, 5.0, 10.0, 20.0, 30.0):
        preds[c] = predict(with_pos(xv, c))
        res[c] = {nm: ndcg(fid[mk], preds[c][mk], tgt[mk]) for nm, mk in (("A", half), ("B", ~half), ("all", half | ~half))}
        print(f"pos={c}: " + " ".join(f"{k}={v:.5f}" for k, v in res[c].items()), flush=True)
    best = max(res, key=lambda c: res[c]["A"])
    va.select("feed_id", "item_id", "target").with_columns(score=pl.Series(preds[best])).write_parquet(out / "oof_val.parquet")
    te.select("feed_id", "item_id").with_columns(score=pl.Series(predict(with_pos(xt, best)), dtype=pl.Float32)).write_parquet(
        out / "pred_test.parquet")
    (out / "run.json").write_text(json.dumps({"args": vars(a), "features": feats, "pos_const": best,
                                              "metrics": {str(k): v for k, v in res.items()}}, indent=2))
    print(f"best pos {best}: {res[best]}; DONE in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
