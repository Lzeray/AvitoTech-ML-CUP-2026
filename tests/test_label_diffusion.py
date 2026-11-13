import numpy as np
import scipy.sparse as sp

from avito.label_diffusion import score


def test_score_matches_brute_force_and_leaves_out_own_user():
    rng = np.random.default_rng(0)
    n_user, n_h, n_c = 7, 6, 5
    X = (rng.random((n_h, n_user)) < 0.5).astype(np.float32)
    N = rng.integers(0, 3, (n_c, n_user)).astype(np.float32)
    C = np.minimum(N, rng.integers(0, 2, (n_c, n_user))).astype(np.float32)
    E = (N * 0.1).astype(np.float32)
    universe_h = np.array([10, 11, 12, 13, 14, 15])
    universe_c = np.array([20, 21, 22, 23, 24])
    S = {"feed_id": np.array([1, 2, 3]),
         "h_flat": np.array([10, 12, 12, 15, 11, 13]), "h_off": np.array([0, 3, 6, 6]),
         "c_flat": np.array([20, 22, 24, 21, 22, 23, 20]), "c_off": np.array([0, 3, 6, 7])}
    user = np.array([2, 5, 0])
    out = score(S, sp.csr_matrix(X), {"n": sp.csr_matrix(N), "c": sp.csr_matrix(C), "e": sp.csr_matrix(E)},
                universe_h, universe_c, user, batch=2)
    deg = np.maximum(X.sum(1), 1)
    for j in range(3):
        h = np.unique(np.searchsorted(universe_h, S["h_flat"][S["h_off"][j]:S["h_off"][j + 1]]))
        r = (X[h] / deg[h, None]).sum(0) if len(h) else np.zeros(n_user)
        r[user[j]] = 0
        for i in range(S["c_off"][j], S["c_off"][j + 1]):
            c = np.searchsorted(universe_c, S["c_flat"][i])
            for k, M in (("ld_n", N), ("ld_c", C), ("ld_e", E)):
                assert np.isclose(out[k][i], (r * M[c]).sum(), atol=1e-5), (k, j, i)
            assert out["own_n"][i] == N[c, user[j]] and out["own_c"][i] == C[c, user[j]]
