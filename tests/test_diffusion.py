import numpy as np
import scipy.sparse as sp

from avito.diffusion import LAMS, _scores


def brute(X, deg_u, hist, w, c, lam):
    deg_i = X.sum(0)
    out = 0.0
    for u in range(X.shape[0]):
        res = sum(X[u, h] * wh / max(deg_i[h], 1) ** (1 - lam) for h, wh in zip(hist, w))
        out += X[u, c] / deg_u[u] * res
    return out / max(deg_i[c], 1) ** lam


def test_scores_match_brute_force():
    rng = np.random.default_rng(0)
    X = (rng.random((30, 12)) < 0.3).astype(np.float32)
    deg_u = np.maximum(X.sum(1) + rng.integers(0, 3, 30), 1)  # users also have items outside the universe
    XT = sp.csr_matrix(X.T)
    deg_i = X.sum(0)
    hists = [(np.array([0, 3, 5]), np.array([1.0, 0.5, 0.25])), (np.array([7]), np.array([1.0]))]
    cands = [np.array([1, 2, 8, 11]), np.array([0, 4])]
    got = _scores(XT, deg_i, (1 / deg_u).astype(np.float32), hists, cands, tuple(LAMS))
    for t, lam in LAMS.items():
        want = [brute(X, deg_u, h, w, c, lam) for (h, w), cs in zip(hists, cands) for c in cs]
        np.testing.assert_allclose(got[t], want, rtol=1e-5)


def test_empty_history_gives_zeros():
    XT = sp.csr_matrix(np.ones((3, 2), np.float32))
    got = _scores(XT, np.full(3, 2.0), np.ones(2, np.float32), [(np.zeros(0, np.int64), np.zeros(0))], [np.array([0, 1])], ("ps",))
    assert (got["ps"] == 0).all()
