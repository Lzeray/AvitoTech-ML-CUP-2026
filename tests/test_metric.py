import numpy as np
import polars as pl
import pytest

from avito.metric import ndcg, ndcg_per_feed
from avito.submission import validate


def _ref_ndcg_one(score, target, idcg_k=30):
    """Slow reference implementation for a single feed."""
    items = sorted(zip(score, target), key=lambda x: (-x[0], x[1]))  # ties: negatives first
    dcg = sum(t / np.log2(i + 2) for i, (_, t) in enumerate(items))
    n_pos = int(sum(target))
    if n_pos == 0:
        return 1.0
    idcg = sum(1 / np.log2(i + 2) for i in range(min(n_pos, idcg_k)))
    return dcg / idcg


def test_perfect_and_worst():
    feed = np.array([1, 1, 1, 1])
    target = np.array([0, 1, 0, 0])
    assert ndcg(feed, np.array([0.1, 0.9, 0.2, 0.3]), target) == pytest.approx(1.0)
    assert ndcg(feed, np.array([0.9, 0.0, 0.5, 0.3]), target) == pytest.approx(1 / np.log2(5))


def test_ties_put_negatives_first():
    feed = np.array([1, 1])
    target = np.array([1, 0])
    # equal scores -> negative first -> positive at position 2
    assert ndcg(feed, np.zeros(2), target) == pytest.approx(1 / np.log2(3))


def test_no_positives_is_one():
    assert ndcg(np.array([5, 5, 5]), np.array([1.0, 2.0, 3.0]), np.zeros(3)) == pytest.approx(1.0)


def test_matches_reference_random():
    rng = np.random.default_rng(0)
    feeds, scores, targets = [], [], []
    for fid in range(200):
        n = rng.integers(5, 120)
        feeds.append(np.full(n, fid))
        scores.append(rng.integers(0, 10, n).astype(float))  # many ties on purpose
        targets.append((rng.random(n) < 0.1).astype(int))
    feed, score, target = map(np.concatenate, (feeds, scores, targets))
    perm = rng.permutation(len(feed))  # row order must not matter
    uniq, got = ndcg_per_feed(feed[perm], score[perm], target[perm])
    exp = np.array([_ref_ndcg_one(s, t) for s, t in zip(scores, targets)])
    np.testing.assert_allclose(got, exp[uniq], rtol=1e-12)


def test_validate_submission():
    sample = pl.DataFrame({"feed_id": [1, 1, 2], "item_id": [10, 11, 10], "score": [0.0, 0.0, 0.0]},
                          schema={"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32})
    assert validate(sample, sample) == []
    bad = sample.with_columns(score=pl.Series([1.0, float("nan"), 0.0], dtype=pl.Float32))
    assert any("non-finite" in e for e in validate(bad, sample))
    dup = pl.concat([sample.head(2), sample.head(1)])
    errs = validate(dup, sample)
    assert any("duplicate" in e for e in errs) and any("missing" in e for e in errs)
