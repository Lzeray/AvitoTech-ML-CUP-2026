"""Pseudo-labels from a model's own predictions, for transductive fine-tuning on unlabeled randomized feeds.

val/test are the same distribution and test is twice val, so the ensemble's confident top candidates can serve as
soft targets. Screening protocol (scripts/analysis/pseudo_screen.py): the pre-ft base predicts val half B, the model
is fine-tuned on A + pseudo-B and evaluated on the true labels of B, against a fine-tune on A only.
"""

from __future__ import annotations

import copy

import numpy as np
import polars as pl

from avito.blend_z import z
from avito.splits import half_a


def top_items(df: pl.DataFrame, topk: int = 1) -> dict[int, np.ndarray]:
    """feed_id -> item_ids of its topk candidates by score (df from avito.train_nn.predict)."""
    srt = df.sort(["feed_id", "score"], descending=[False, True])
    top = srt.group_by("feed_id", maintain_order=True).head(topk)
    # polars 2.x yields tuple keys even for a single grouping column, 1.14 yields scalars
    return {(fid[0] if isinstance(fid, tuple) else fid): g["item_id"].to_numpy() for fid, g in top.group_by("feed_id")}


def feed_gaps(df: pl.DataFrame) -> dict[int, float]:
    """feed_id -> within-feed z-gap between the best and the second candidate (pseudo-label confidence)."""
    srt = df.with_columns(z("score").alias("z")).sort(["feed_id", "z"], descending=[False, True])
    top2 = srt.group_by("feed_id", maintain_order=True).head(2)
    gaps = top2.group_by("feed_id").agg((pl.col("z").first() - pl.col("z").last()).alias("gap"))
    return dict(zip(gaps["feed_id"].to_list(), gaps["gap"].to_list()))


def apply_pseudo(parts: list, top: dict[int, np.ndarray], gaps: dict[int, float], margin: float = 0.0):
    """Copy parts and replace half-B labels with the top-k pseudo-labels; half A keeps its true labels.

    Returns (pseudo_parts, keep): keep selects half A plus the half-B feeds with gap >= margin. Feeds below the
    margin are dropped from training entirely — an all-negative feed has no ListMLE target."""
    out, keep = [], []
    for p in parts:
        q = copy.copy(p)
        q.c = dict(p.c)
        t = p.c["target"].copy()
        ha = half_a(p.user_id)
        k = ha.copy()
        for i in np.flatnonzero(~ha):
            fid = int(p.feed_id[i])
            if margin > 0 and gaps.get(fid, 0.0) < margin:
                continue
            s, e = p.c_off[i], p.c_off[i + 1]
            t[s:e] = 0
            t[s:e][np.isin(p.c["item_id"][s:e], top[fid])] = 1
            k[i] = True
        q.c["target"] = t
        out.append(q)
        keep.append(k)
    return out, keep