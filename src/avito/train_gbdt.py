"""CatBoost YetiRank on v1 features: train on a train subsample (with `pos` debiasing), validate on val.

Val is split by user into halves A/B: A drives early stopping, B gives an unbiased estimate.
`pos` is a training-only feature; on val/test it is replaced by a constant (several tried on val A).

    python -m avito.train_gbdt --name cb_v1 --train-parts 48
    python -m avito.train_gbdt --name cb_v2 --train-parts 96 --lean   # numpy loading, category_id as a number
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostRanker, Pool

from avito.data import WORK_DIR, part_files
from avito.metric import ndcg
from avito.splits import half_a

ID_COLS = ["feed_id", "item_id", "user_id", "timestamp", "target", "pos"]
CAT_COLS = ["category_id"]
BASELINE_FEATURES = ["f1", "f2", "f3", "f4", "f5", "u_dot", "u_cos", "emb_missing", "category_id"]


def load(split: str, max_parts: int = 0) -> pl.DataFrame:
    files = sorted((WORK_DIR / "features_v1" / split).glob("*.parquet"))
    if max_parts:
        files = files[:max_parts]
    return pl.concat([pl.read_parquet(f) for f in files]).sort("feed_id", maintain_order=True)


EXTRA = ["df_u_ps", "df_u_hy", "df_d_ps", "df_pop"]


def with_extra(df: pl.DataFrame, split: str, max_parts: int = 0) -> pl.DataFrame:
    """Join the avito.diffusion sidecar features (aligned with the candidates of each impressions part) and their
    within-feed percentile ranks; every row must find its features."""
    files = part_files(split)[:max_parts] if max_parts else part_files(split)
    out = []
    for f in files:
        imp = pl.read_parquet(f, columns=["feed_id", "item_id"])
        sc = pl.read_parquet(WORK_DIR / "diffusion" / split / (f.name.split(".")[0] + ".parquet"), columns=["feed_id", *EXTRA])
        if not (imp["feed_id"] == sc["feed_id"]).all():
            raise ValueError(f"sidecar of {f.name} does not match")
        out.append(imp.with_columns([sc[k] for k in EXTRA]).explode("item_id", *EXTRA))
    x = pl.concat(out).with_columns([(pl.col(k).rank("average").over("feed_id") / pl.len().over("feed_id")).alias("r_" + k)
                                     for k in EXTRA[:2]])
    df = df.join(x, on=["feed_id", "item_id"], how="left", validate="1:1")
    miss = df[EXTRA[0]].null_count()
    if miss:
        raise ValueError(f"{split}: {miss} rows without diffusion features")
    return df


def load_lean(split: str, feats: list[str], max_parts: int = 0) -> tuple[np.ndarray, pl.DataFrame]:
    """Features straight into one float32 matrix (no pandas copy), so twice the train fits in RAM."""
    files = sorted((WORK_DIR / "features_v1" / split).glob("*.parquet"))
    if max_parts:
        files = files[:max_parts]
    ncols = [c for c in ["feed_id", "item_id", "user_id", "target"] if c in pl.read_parquet_schema(files[0])]
    n = sum(pl.scan_parquet(f).select(pl.len()).collect().item() for f in files)
    x = np.empty((n, len(feats)), dtype=np.float32)
    ids, r = [], 0
    for f in files:
        df = pl.read_parquet(f).sort("feed_id", maintain_order=True)
        if "pos" in feats:
            df = df.with_columns(pl.col("pos").fill_nan(300.0) if "pos" in df.columns else pl.lit(0.0).alias("pos"))
        x[r:r + df.height] = df.select(pl.col(feats).cast(pl.Float32)).to_numpy()
        ids.append(df.select(ncols))
        r += df.height
    return x, pl.concat(ids)


def to_pool(df: pl.DataFrame, feats: list[str], pos_const: float | None, with_label: bool = True) -> Pool:
    if "pos" in feats and (pos_const is not None or "pos" not in df.columns):
        df = df.with_columns(pos=pl.lit(pos_const if pos_const is not None else 0.0, dtype=pl.Float32))
    x = df.select(feats)
    xp = x.to_pandas()
    for c in CAT_COLS:
        if c in xp:
            xp[c] = xp[c].astype("int32")
    return Pool(xp, label=df["target"].to_numpy() if with_label else None,
                group_id=df["feed_id"].to_numpy(), cat_features=[c for c in CAT_COLS if c in feats])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--train-parts", type=int, default=48)
    ap.add_argument("--features", choices=["all", "baseline"], default="all")
    ap.add_argument("--no-pos", action="store_true")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=0.08)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--loss", default="YetiRank", help="e.g. YetiRank, QueryRMSE, PairLogit")
    ap.add_argument("--lean", action="store_true", help="numpy loading; category_id is used as a number")
    ap.add_argument("--extra", action="store_true", help="add the avito.diffusion features (sidecars must exist)")
    a = ap.parse_args()

    out = WORK_DIR.parent / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.lean:
        return main_lean(a, out, t0)
    tr = load("train", a.train_parts)
    va = load("val")
    te = load("test")
    if a.extra:
        tr, va, te = with_extra(tr, "train", a.train_parts), with_extra(va, "val"), with_extra(te, "test")
        tr, va, te = (x.sort("feed_id", maintain_order=True) for x in (tr, va, te))
    print(f"loaded train {tr.shape} val {va.shape} test {te.shape} in {time.time() - t0:.0f}s", flush=True)

    feats = BASELINE_FEATURES if a.features == "baseline" else [c for c in tr.columns if c not in ID_COLS]
    if not a.no_pos:
        feats = feats + ["pos"]
        tr = tr.with_columns(pl.col("pos").fill_nan(300.0))

    # val halves by user (deterministic hash)
    half = half_a(va["user_id"])
    va_a, va_b = va.filter(half), va.filter(~half)

    pos_es = 0.0
    model = CatBoostRanker(
        loss_function=a.loss, eval_metric="NDCG:type=Base", iterations=a.iters, learning_rate=a.lr, depth=a.depth,
        l2_leaf_reg=5, task_type="GPU", devices="0", gpu_ram_part=0.85, border_count=128, random_seed=42,
        max_ctr_complexity=1, boosting_type="Plain",
        od_type="Iter", od_wait=300, use_best_model=True, verbose=200, metric_period=25, allow_writing_files=False,
    )
    train_pool = to_pool(tr, feats, None)
    del tr
    model.fit(train_pool, eval_set=to_pool(va_a, feats, pos_es))
    del train_pool
    model.save_model(str(out / "model.cbm"))
    print(f"trained {model.tree_count_} trees in {time.time() - t0:.0f}s", flush=True)

    def score(df: pl.DataFrame, pos_const: float | None) -> np.ndarray:
        return model.predict(to_pool(df, feats, pos_const, with_label=False))

    res: dict[str, float] = {}
    consts = [None] if a.no_pos else [5.0, 10.0, 20.0, 30.0, 45.0]
    for c in consts:
        for nm, df in (("A", va_a), ("B", va_b), ("all", va)):
            res[f"val_{nm}_pos{c}"] = ndcg(df["feed_id"].to_numpy(), score(df, c), df["target"].to_numpy())
        print(f"pos={c}: A={res[f'val_A_pos{c}']:.5f} B={res[f'val_B_pos{c}']:.5f} all={res[f'val_all_pos{c}']:.5f}",
              flush=True)
    best_c = max(consts, key=lambda c: res[f"val_A_pos{c}"] if c is not None else 0)  # choose on A only
    res["best_pos_const"] = best_c if best_c is not None else -1
    res["val_B_best"] = res[f"val_B_pos{best_c}"]

    va_pred = va.select("feed_id", "item_id", "target").with_columns(score=pl.Series(score(va, best_c)))
    va_pred.write_parquet(out / "oof_val.parquet")
    te_pred = te.select("feed_id", "item_id").with_columns(score=pl.Series(score(te, best_c), dtype=pl.Float32))
    te_pred.write_parquet(out / "pred_test.parquet")

    imp = sorted(zip(feats, model.get_feature_importance(type="PredictionValuesChange")), key=lambda x: -x[1])
    print("top features:", [(f, round(v, 2)) for f, v in imp[:25]], flush=True)
    (out / "run.json").write_text(json.dumps({"args": vars(a), "features": feats, "metrics": res,
                                              "trees": model.tree_count_,
                                              "importance": [(f, float(v)) for f, v in imp]}, indent=2))
    print(json.dumps(res, indent=2), flush=True)
    print(f"DONE in {time.time() - t0:.0f}s -> {out}", flush=True)


def main_lean(a: argparse.Namespace, out: Path, t0: float) -> None:
    files = sorted((WORK_DIR / "features_v1" / "train").glob("*.parquet"))
    feats = [c for c in pl.read_parquet_schema(files[0]) if c not in ID_COLS] + ([] if a.no_pos else ["pos"])
    x, ids = load_lean("train", feats, a.train_parts)
    print(f"loaded train {x.shape} ({x.nbytes / 2**30:.1f} GiB) in {time.time() - t0:.0f}s", flush=True)
    xv, va = load_lean("val", [f for f in feats if f != "pos"])
    xt, te = load_lean("test", [f for f in feats if f != "pos"])
    pi = len(feats) - 1  # pos is the last column on train; val/test get a constant there
    with_pos = (lambda m, c: np.insert(m, pi, c, axis=1)) if not a.no_pos else (lambda m, c: m)
    half = half_a(va["user_id"])

    model = CatBoostRanker(
        loss_function=a.loss, eval_metric="NDCG:type=Base", iterations=a.iters, learning_rate=a.lr, depth=a.depth,
        l2_leaf_reg=5, task_type="GPU", devices="0", gpu_ram_part=0.8, border_count=128, random_seed=42,
        boosting_type="Plain", od_type="Iter", od_wait=300, use_best_model=True, verbose=200, metric_period=25,
        allow_writing_files=False,
    )
    train_pool = Pool(x, label=ids["target"].to_numpy(), group_id=ids["feed_id"].to_numpy(), feature_names=feats)
    del x
    va_a = va.filter(half)
    eval_pool = Pool(with_pos(xv[half], 0.0), label=va_a["target"].to_numpy(), group_id=va_a["feed_id"].to_numpy(),
                     feature_names=feats)
    model.fit(train_pool, eval_set=eval_pool)
    del train_pool
    model.save_model(str(out / "model.cbm"))
    print(f"trained {model.tree_count_} trees in {time.time() - t0:.0f}s", flush=True)

    res: dict[str, float] = {}
    fid, tgt = va["feed_id"].to_numpy(), va["target"].to_numpy()
    consts = [None] if a.no_pos else [5.0, 10.0, 20.0, 30.0, 45.0]
    preds = {}
    for c in consts:
        preds[c] = model.predict(with_pos(xv, c if c is not None else 0.0))
        for nm, m in (("A", half), ("B", ~half), ("all", np.ones(len(half), bool))):
            res[f"val_{nm}_pos{c}"] = ndcg(fid[m], preds[c][m], tgt[m])
        print(f"pos={c}: A={res[f'val_A_pos{c}']:.5f} B={res[f'val_B_pos{c}']:.5f} all={res[f'val_all_pos{c}']:.5f}",
              flush=True)
    best_c = max(consts, key=lambda c: res[f"val_A_pos{c}"] if c is not None else 0)  # choose on A only
    res["best_pos_const"] = best_c if best_c is not None else -1
    res["val_B_best"] = res[f"val_B_pos{best_c}"]
    va.select("feed_id", "item_id", "target").with_columns(score=pl.Series(preds[best_c])).write_parquet(
        out / "oof_val.parquet")
    p_te = model.predict(with_pos(xt, best_c if best_c is not None else 0.0))
    te.select("feed_id", "item_id").with_columns(score=pl.Series(p_te, dtype=pl.Float32)).write_parquet(
        out / "pred_test.parquet")
    imp = sorted(zip(feats, model.get_feature_importance(type="PredictionValuesChange")), key=lambda x: -x[1])
    print("top features:", [(f, round(v, 2)) for f, v in imp[:25]], flush=True)
    (out / "run.json").write_text(json.dumps({"args": vars(a), "features": feats, "metrics": res,
                                              "trees": model.tree_count_,
                                              "importance": [(f, float(v)) for f, v in imp]}, indent=2))
    print(json.dumps(res, indent=2), flush=True)
    print(f"DONE in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
