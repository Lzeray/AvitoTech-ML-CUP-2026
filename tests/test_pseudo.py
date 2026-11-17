import numpy as np
import polars as pl

from avito.blend_z import zmean
from avito.pseudo import apply_pseudo, feed_gaps, top_items
from avito.splits import TABLE, half_a


def _df():
    return pl.DataFrame({"feed_id": [1, 1, 1, 2, 2, 2], "item_id": [10, 11, 12, 20, 21, 22],
                         "score": [3.0, 1.0, 2.0, 1.0, 5.0, 2.0]})


def test_top_items():
    top = top_items(_df(), 1)
    assert set(top) == {1, 2}
    assert top[1].tolist() == [10] and top[2].tolist() == [21]
    assert top_items(_df(), 2)[1].tolist() == [10, 12]


def test_feed_gaps():
    gaps = feed_gaps(_df())
    s = np.array([3.0, 1.0, 2.0])
    z1 = (s - s.mean()) / (s.std(ddof=1) + 1e-9)
    assert abs(gaps[1] - (z1[0] - z1[2])) < 1e-6  # top1 minus top2, not minus the last row
    assert gaps[2] > gaps[1]


class StubPart:
    def __init__(self, feed_id, user_id, item_id, target):
        self.feed_id = np.array(feed_id, dtype=np.int32)
        self.user_id = np.array(user_id, dtype=np.int32)
        self.n = len(feed_id)
        self.c = {"item_id": np.array(item_id, dtype=np.int32), "target": np.array(target, dtype=np.float32)}
        self.c_off = np.array([0, 3, 6])


def _parts():
    t = pl.read_csv(TABLE)
    ua = t.filter(pl.col("m17") % 2 == 0)["user_id"][0]
    ub = t.filter(pl.col("m17") % 2 == 1)["user_id"][0]
    assert half_a(np.array([ua]))[0] and not half_a(np.array([ub]))[0]
    # feed 1 (half A): true positive item 10; feed 2 (half B): true positive item 22, pseudo top-1 is item 21
    return [StubPart([1, 2], [ua, ub], [10, 11, 12, 20, 21, 22], [1, 0, 0, 0, 0, 1])]


def test_apply_pseudo_replaces_only_half_b():
    parts = _parts()
    before = parts[0].c["target"].copy()
    top = top_items(_df(), 1)
    pseudo, keep = apply_pseudo(parts, top, {}, margin=0.0)
    assert keep[0].tolist() == [True, True]
    assert pseudo[0].c["target"].tolist() == [1, 0, 0, 0, 1, 0]
    assert parts[0].c["target"].tolist() == before.tolist()  # the original parts stay untouched
    assert pseudo[0] is not parts[0] and pseudo[0].c is not parts[0].c


def test_apply_pseudo_margin_drops_unconfident_feeds():
    parts = _parts()
    gaps = feed_gaps(_df())
    pseudo, keep = apply_pseudo(parts, top_items(_df(), 1), gaps, margin=gaps[2] + 0.1)
    assert keep[0].tolist() == [True, False]  # feed 2 has no pseudo-positive, so it must not train at all
    assert pseudo[0].c["target"].tolist() == [1, 0, 0, 0, 0, 1]


def test_zmean_averages_within_feed_z():
    d1 = pl.DataFrame({"feed_id": [1, 1, 1], "item_id": [10, 11, 12], "score": [3.0, 1.0, 2.0]})
    d2 = d1.with_columns(score=pl.Series([1.0, 2.0, 3.0]))
    out = zmean([d1, d2]).sort("item_id")
    assert out["score"].to_list() == [0.0, -0.5, 0.5]
    assert out.schema["score"] == pl.Float32