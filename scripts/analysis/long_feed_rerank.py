"""Local temporal screen for a long-feed shortlist reranker. Reads only val and pre-FT scores.

    POLARS_MAX_THREADS=4 systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
        uv run python scripts/analysis/long_feed_rerank.py
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import polars as pl

from avito.blend_z import z
from avito.data import WORK_DIR
from avito.metric import ndcg_per_feed
from avito.splits import half_a

KEYS = ["feed_id", "item_id"]
BASE = [
    "nn_s57_d128_gru_h256_s42",
    "nn_s56_d128_gru_attn_s42",
    "nn_s57_d128_gru_h256_s43",
    "nn_s54_d128_diff_ls_s44",
    "nn_s57_d128_gru_h256_s44",
]
FULL = "nn_s77_d128_gru_h256_c300"
FEATURES = ["r_f1", "r_f3", "r_f4", "r_f5", "u_cos", "s_max", "s_decay", "s_last1",
            "cat_share", "hist_len", "emb_missing"]
LONG = 128
TOP = 64


def ranks(feed: np.ndarray, item: np.ndarray, score: np.ndarray) -> np.ndarray:
    """1-based ranks; only item IDs, never labels, resolve score ties."""
    order = np.lexsort((item, -score, feed))
    _, start, n = np.unique(feed[order], return_index=True, return_counts=True)
    result = np.empty(len(feed), dtype=np.int32)
    result[order] = np.arange(len(feed)) - np.repeat(start, n) + 1
    return result


def reorder(feed: np.ndarray, rank: np.ndarray, rows: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Reassign only the shortlist's rank slots; all other ranks stay exactly fixed."""
    old = rows[np.lexsort((rank[rows], feed[rows]))]
    new = rows[np.lexsort((rank[rows], -score, feed[rows]))]
    result = rank.copy()
    result[new] = rank[old]
    return result


def load() -> pl.DataFrame:
    d = pl.read_parquet(WORK_DIR / "features_v1" / "val",
                        columns=[*KEYS, "target", "user_id", "timestamp", "category_id", *FEATURES])
    for name in [*BASE, FULL]:
        p = pl.read_parquet(WORK_DIR.parent / "runs" / name / "oof_val.parquet", columns=[*KEYS, "score"])
        d = d.join(p.with_columns(z("score").alias(name)).drop("score"), on=KEYS, how="left", validate="1:1")
    if not d.select(pl.all_horizontal(pl.col(*BASE, FULL).is_finite()).fill_null(False).all()).item():
        raise ValueError("The pre-FT predictions do not cover all val candidates with finite scores")
    d = d.with_columns(base=pl.mean_horizontal(*BASE))
    return d.with_columns(
        disagreement=pl.mean_horizontal(*[(pl.col(c) - pl.col("base")).pow(2) for c in BASE]).sqrt(),
        cat_gap=pl.col("base").max().over("feed_id", "category_id") - pl.col("base"),
        cat_count=pl.len().over("feed_id", "category_id"),
    ).sort(KEYS)


def delta_ci(delta: np.ndarray, group: np.ndarray) -> str:
    """Approximate paired 95% CI, clustering by known user (by feed for anonymous users)."""
    mean = delta.mean()
    _, inv = np.unique(group, return_inverse=True)
    g = np.bincount(inv, weights=delta - mean)
    se = np.linalg.norm(g) * np.sqrt(len(g) / (len(g) - 1)) / len(delta)
    return f"{mean:+.6f} [{mean - 1.96 * se:+.6f}, {mean + 1.96 * se:+.6f}]"


def main() -> None:
    d = load()
    feed, item, y, base, full = (d[c].to_numpy() for c in [*KEYS, "target", "base", FULL])
    ids, start, n = np.unique(feed, return_index=True, return_counts=True)
    uid = d["user_id"].to_numpy()[start]
    group = np.where(uid > 0, uid.astype(np.int64), -ids.astype(np.int64))
    half_b = ~half_a(uid)
    day = ((d["timestamp"].to_numpy()[start] + 10800) // 86400).astype("datetime64[D]")
    early, late = np.datetime64("2026-09-22"), np.datetime64("2026-09-24")
    long = n > LONG
    rb, rf = ranks(feed, item, base), ranks(feed, item, full)
    gate = np.repeat(long, n)
    selected = gate & ((rb <= TOP) | (rf <= TOP))
    x = d.select(*FEATURES, "base", FULL, "disagreement", "cat_gap", "cat_count").to_numpy()
    x = np.column_stack([x, rb, rf, np.repeat(n, n)]).astype(np.float32)
    b = ndcg_per_feed(feed, -rb, y)[1]
    for tr_day, te_day in [(early, late), (late, early)]:
        # Only half B is used to score: the base checkpoints were selected on half A.
        # Remove known evaluation-day users from the training day (0 is an anonymous placeholder).
        te = (day == te_day) & half_b
        tr = (day == tr_day) & ((uid <= 0) | ~np.isin(uid, uid[te]))
        train = selected & np.repeat(tr, n)
        eval_rows = np.flatnonzero(selected & np.repeat(te, n))
        ds = lgb.Dataset(x[train], label=y[train], init_score=base[train],
                         group=np.unique(feed[train], return_counts=True)[1])
        m = lgb.train(
            dict(objective="lambdarank", lambdarank_truncation_level=30, learning_rate=0.035,
                 num_leaves=7, min_data_in_leaf=150, lambda_l2=20, num_threads=4, verbosity=-1,
                 deterministic=True, force_col_wise=True, seed=17),
            ds, num_boost_round=32,
        )
        mixed = 0.8 * base[eval_rows] + 0.2 * full[eval_rows]
        residual = base[eval_rows] + m.predict(x[eval_rows])
        control = ndcg_per_feed(feed, -reorder(feed, rb, eval_rows, mixed), y)[1] - b
        delta = ndcg_per_feed(feed, -reorder(feed, rb, eval_rows, residual), y)[1] - b
        y_long = y[np.repeat(te & long, n)].sum()
        cover_base = y[np.repeat(te, n) & gate & (rb <= TOP)].sum() / y_long
        cover_union = y[eval_rows].sum() / y_long
        print(f"{tr_day} -> {te_day} (B): train_long={(tr & long).sum()}, "
              f"eval_long={(te & long).sum()}, eval_all={te.sum()}, "
              f"positive coverage top-{TOP}: {cover_base:.1%} -> {cover_union:.1%}")
        for name, mask in [("all", te), ("long", te & long)]:
            print(f"  {name:4}  base={b[mask].mean():.6f}  mix={control[mask].mean():+.6f}"
                  f"  rerank={delta_ci(delta[mask], group[mask])}")


if __name__ == "__main__":
    main()
