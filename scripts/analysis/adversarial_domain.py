"""Adversarial validation: train vs val (domain shift). Outputs per-feed weights for train.
Run: uv run python scripts/analysis/adversarial_domain.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from avito.data import DATA_DIR, part_files, read_part


def feed_features(split: str, max_parts: int | None = None) -> pl.DataFrame:
    rows = []
    parts = part_files(split)
    if max_parts is not None:
        parts = parts[:max_parts]
    for pf in parts:
        df = read_part(pf).select(["feed_id", "f1", "f2", "f3", "f4", "f5"])
        # f1..f5 are List columns per feed row
        df = df.explode(["f1", "f2", "f3", "f4", "f5"])
        g = (
            df.group_by("feed_id")
            .agg(
                pl.len().alias("n_cand"),
                pl.col("f1").mean().alias("f1_mean"),
                pl.col("f2").mean().alias("f2_mean"),
                pl.col("f3").mean().alias("f3_mean"),
                pl.col("f4").mean().alias("f4_mean"),
                pl.col("f5").mean().alias("f5_mean"),
                pl.col("f1").std().alias("f1_std"),
                pl.col("f2").std().alias("f2_std"),
                pl.col("f3").std().alias("f3_std"),
                pl.col("f4").std().alias("f4_std"),
                pl.col("f5").std().alias("f5_std"),
            )
        )
        rows.append(g)
    if not rows:
        return pl.DataFrame()
    out = pl.concat(rows)
    agg_cols = [c for c in out.columns if c != "feed_id"]
    out = out.group_by("feed_id").agg([pl.col(c).mean().alias(c) for c in agg_cols])
    out = out.with_columns(pl.lit(1 if split == "val" else 0).alias("is_val"))
    return out


def main() -> None:
    print("Building train feed features...")
    tr = feed_features("train")
    print(f"train feeds: {len(tr):,}")
    print("Building val feed features...")
    va = feed_features("val")
    print(f"val feeds: {len(va):,}")

    Xtr = tr.drop(["feed_id", "is_val"]).to_numpy().astype(np.float32)
    Xva = va.drop(["feed_id", "is_val"]).to_numpy().astype(np.float32)
    # simple impute
    col_median = np.nanmedian(np.vstack([Xtr, Xva]), axis=0)
    inds_tr = np.where(np.isnan(Xtr))
    Xtr[inds_tr] = np.take(col_median, inds_tr[1])
    inds_va = np.where(np.isnan(Xva))
    Xva[inds_va] = np.take(col_median, inds_va[1])

    X = np.vstack([Xtr, Xva])
    y = np.concatenate([np.zeros(len(Xtr), dtype=int), np.ones(len(Xva), dtype=int)])
    feat_names = [c for c in tr.columns if c not in ("feed_id", "is_val")]

    try:
        import lightgbm as lgb
        from sklearn.model_selection import StratifiedKFold
        from sklearn.metrics import roc_auc_score
    except Exception as e:
        print("Missing deps (lightgbm/sklearn):", e)
        return

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(X), dtype=np.float64)
    for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y), 1):
        model = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=-1,
        )
        model.fit(X[tr_idx], y[tr_idx])
        oof[te_idx] = model.predict_proba(X[te_idx])[:, 1]
        print(f"fold {fold} done")

    auc = roc_auc_score(y, oof)
    print(f"\nAdversarial AUC (train vs val): {auc:.4f}")
    if auc < 0.55:
        print("-> domains are similar (low shift). Weights likely not useful.")
    elif auc < 0.7:
        print("-> moderate shift.")
    else:
        print("-> strong shift; adversarial weights may help.")

    # weights for train: p(val|x) / p(train|x) clipped
    p_val_tr = oof[: len(Xtr)]
    w = p_val_tr / np.clip(1.0 - p_val_tr, 1e-3, 1.0)
    w = np.clip(w, 0.2, 5.0)
    w = w / (w.mean() + 1e-12)
    out_tr = tr.select(["feed_id"]).with_columns(pl.Series("adv_weight", w.astype(np.float32)))
    out_path = REPO / "data" / "cache" / "adversarial_train_weights.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_tr.write_parquet(out_path)
    print(f"Saved train weights to: {out_path} (mean={w.mean():.3f}, p5={np.percentile(w,5):.3f}, p95={np.percentile(w,95):.3f})")

    # also save val-side probs for inspection
    p_val_va = oof[len(Xtr) :]
    out_va = va.select(["feed_id"]).with_columns(pl.Series("p_val", p_val_va.astype(np.float32)))
    out_va.write_parquet(REPO / "data" / "cache" / "adversarial_val_pval.parquet")
    print("Saved val p_val to data/cache/adversarial_val_pval.parquet")


if __name__ == "__main__":
    main()
