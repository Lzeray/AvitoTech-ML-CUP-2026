import numpy as np

from avito.transitions import lookup, merge, transitions


def test_transitions_direction_and_target():
    # one feed, newest first: item 3 (target-like), 2, 1; a second feed: 5, 4
    h = np.array([3, 2, 1, 5, 4])
    tgt = np.array([True, False, False, False, True])
    feed = np.array([0, 0, 0, 1, 1])
    n = 10
    ka, kt = transitions(h, tgt, feed, window=2, n=n)
    pairs = sorted((k // n, k % n) for k in ka)
    assert pairs == [(1, 2), (1, 3), (2, 3), (4, 5)]  # older -> newer, no pair across feeds
    assert sorted((k // n, k % n) for k in kt) == [(1, 3), (2, 3)]  # newer event is target-like


def test_transitions_skip_unknown_and_self():
    h = np.array([2, 2, -1, 1])
    ka, _ = transitions(h, np.zeros(4, bool), np.zeros(4, int), window=3, n=10)
    assert sorted((k // 10, k % 10) for k in ka) == [(1, 2), (1, 2)]


def test_merge_lookup():
    k, c = merge([np.array([5, 7]), np.array([7, 9])], [np.array([1, 2]), np.array([3, 4])])
    assert lookup(k, c, np.array([[7, 8], [-1, 9]])).tolist() == [[5.0, 0.0], [0.0, 4.0]]
