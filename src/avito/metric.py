"""NDCG exactly as described by the organizers.

Per feed:
    DCG  = sum_i target_i / log2(i + 1), i = 1..n_candidates (positions after sorting by score desc)
    IDCG = DCG@30 of the ideal ordering
    NDCG = DCG / IDCG;  feed without positives -> 1.0
Ties in score: negatives are placed BEFORE positives (pessimistic).
Final metric: unweighted mean over feeds.

NOTE: the description sums DCG over all candidates but truncates IDCG at 30. `dcg_k` lets us switch
to DCG@30 if the official calculate_metrics.py turns out to truncate DCG as well (verify once baselines are downloaded).
"""

from __future__ import annotations

import numpy as np

IDCG_K = 30


def ndcg_per_feed(
    feed_id: np.ndarray,
    score: np.ndarray,
    target: np.ndarray,
    idcg_k: int = IDCG_K,
    dcg_k: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (unique_feed_ids, ndcg_per_feed). Inputs are flat arrays of equal length (one row per candidate)."""
    feed_id = np.asarray(feed_id)
    score = np.asarray(score, dtype=np.float64)
    target = np.asarray(target).astype(np.float64)
    if not (len(feed_id) == len(score) == len(target)):
        raise ValueError("feed_id, score, target must have the same length")
    if not np.all(np.isfinite(score)):
        raise ValueError("score contains NaN/inf")

    # Sort: by feed, then score desc, then target asc (negatives first on ties).
    order = np.lexsort((target, -score, feed_id))
    f = feed_id[order]
    t = target[order]

    uniq, starts, counts = np.unique(f, return_index=True, return_counts=True)
    group = np.repeat(np.arange(len(uniq)), counts)
    rank = np.arange(len(f)) - starts[group] + 1  # 1-based position within feed

    disc = 1.0 / np.log2(rank + 1.0)
    gains = t * disc
    if dcg_k is not None:
        gains = np.where(rank <= dcg_k, gains, 0.0)
    dcg = np.bincount(group, weights=gains, minlength=len(uniq))

    n_pos = np.bincount(group, weights=t, minlength=len(uniq))
    ideal_cum = np.concatenate([[0.0], np.cumsum(1.0 / np.log2(np.arange(1, idcg_k + 1) + 1.0))])
    idcg = ideal_cum[np.minimum(n_pos, idcg_k).astype(np.int64)]

    ndcg = np.ones(len(uniq))
    has_pos = n_pos > 0
    ndcg[has_pos] = dcg[has_pos] / idcg[has_pos]
    return uniq, ndcg


def ndcg(feed_id, score, target, idcg_k: int = IDCG_K, dcg_k: int | None = None) -> float:
    """Mean NDCG over feeds (competition metric)."""
    _, per_feed = ndcg_per_feed(feed_id, score, target, idcg_k=idcg_k, dcg_k=dcg_k)
    return float(per_feed.mean())
