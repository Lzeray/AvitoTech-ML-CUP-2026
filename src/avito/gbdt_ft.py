"""Fine-tune a train-stream CatBoost ranker on val: extra trees boosted on top of its scores, K-fold by user.

The base model (trained on biased train feeds) gives a baseline score; new trees are fit on val feeds, which are
randomized like test. Each fold is scored out-of-fold at every `--step` trees, the tree count is picked by the OOF
curve, then the model is refit on all of val and used for test.

    python -m avito.gbdt_ft --base cb_v1 --name cb_v1_ft
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import polars as pl
from catboost import CatBoostRanker

from avito.data import WORK_DIR
from avito.splits import user_folds
from avito.metric import ndcg
from avito.train_gbdt import load, to_pool


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="cb_v1")
    ap.add_argument("--name", required=True)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--step", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--l2", type=float, default=10.0)
    ap.add_argument("--loss", default="YetiRank", help="e.g. YetiRank, QueryRMSE")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    runs = WORK_DIR.parent / "runs"
    out = runs / a.name
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((runs / a.base / "run.json").read_text())
    feats, pos_c = meta["features"], meta["metrics"]["best_pos_const"]
    base = CatBoostRanker()
    base.load_model(str(runs / a.base / "model.cbm"))

    t0 = time.time()
    va, te = load("val"), load("test")
    if "pos" in feats:
        va, te = (d.with_columns(pos=pl.lit(pos_c, dtype=pl.Float32)) for d in (va, te))
    b_va = base.predict(to_pool(va, feats, None, with_label=False))
    b_te = base.predict(to_pool(te, feats, None, with_label=False))
    fid, tgt = va["feed_id"].to_numpy(), va["target"].to_numpy()
    print(f"loaded val {va.shape} test {te.shape}, base val {ndcg(fid, b_va, tgt):.5f} in {time.time() - t0:.0f}s",
          flush=True)

    def fit(idx: np.ndarray, iters: int) -> CatBoostRanker:
        pool = to_pool(va[idx], feats, None)
        pool.set_baseline(b_va[idx])
        m = CatBoostRanker(loss_function=a.loss, iterations=iters, learning_rate=a.lr, depth=a.depth, l2_leaf_reg=a.l2,
                           task_type="GPU", devices="0", gpu_ram_part=0.5, border_count=128, random_seed=a.seed,
                           max_ctr_complexity=1, boosting_type="Plain", verbose=0, allow_writing_files=False)
        m.fit(pool)
        return m

    fold = user_folds(va["user_id"].to_numpy(), a.folds, a.seed)
    steps = list(range(a.step, a.iters + 1, a.step))
    oof = {s: np.zeros(len(va)) for s in [0] + steps}
    oof[0] = b_va.copy()
    for k in range(a.folds):
        tr_i, te_i = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        m = fit(tr_i, a.iters)
        pool = to_pool(va[te_i], feats, None, with_label=False)
        for s in steps:  # staged raw predictions on top of the base score
            oof[s][te_i] = b_va[te_i] + m.predict(pool, ntree_end=s)
        msk = fold == k
        print(f"fold {k}: base {ndcg(fid[msk], b_va[msk], tgt[msk]):.5f} "
              + " ".join(f"{s}:{ndcg(fid[msk], oof[s][msk], tgt[msk]):.5f}" for s in steps[::3]),
              f"({time.time() - t0:.0f}s)", flush=True)
    curve = {s: ndcg(fid, oof[s], tgt) for s in oof}
    print("OOF curve", json.dumps({s: round(v, 5) for s, v in curve.items()}), flush=True)
    best = max(curve, key=curve.get)
    print(f"best trees {best}: OOF {curve[best]:.5f} (base {curve[0]:.5f})", flush=True)

    va.select("feed_id", "item_id", "target").with_columns(score=pl.Series(oof[best])).write_parquet(
        out / "oof_val.parquet")
    p_te = b_te.copy()
    if best:
        m = fit(np.arange(len(va)), best)
        p_te = p_te + m.predict(to_pool(te, feats, None, with_label=False))
    te.select("feed_id", "item_id").with_columns(score=pl.Series(p_te, dtype=pl.Float32)).write_parquet(
        out / "pred_test.parquet")
    (out / "run.json").write_text(json.dumps({"args": vars(a), "features": feats, "pos_const": pos_c,
                                              "curve": curve, "best_trees": best}, indent=2))
    print(f"DONE in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
