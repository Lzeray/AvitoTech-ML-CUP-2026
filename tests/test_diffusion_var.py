import numpy as np
import scipy.sparse as sp

from avito import diffusion_var


def test_variants_match_the_formula():
    rng = np.random.default_rng(1)
    n_i, n_u = 9, 12
    X = (rng.random((n_i, n_u)) < 0.4).astype(np.float32)  # items x users
    deg_i = X.sum(1)
    deg_u = np.maximum(X.sum(0), 1)
    hists = [np.array([0, 2, 5]), np.array([1]), np.zeros(0, np.int64)]
    cands = [np.array([3, 4, 6]), np.array([7, 8]), np.array([0])]
    out = diffusion_var.scores(sp.csr_matrix(X), deg_i, (1.0 / deg_u), hists, cands)
    for k, (lam, beta, eps) in diffusion_var.VARS.items():
        ref = []
        for h, c in zip(hists, cands):
            r = (X[h] / np.maximum(deg_i[h], 1)[:, None] ** (1 - lam + eps)).sum(0) * deg_u ** -beta
            ref.append((X[c] * r).sum(1) / np.maximum(deg_i[c], 1) ** lam)
        assert np.allclose(out[k], np.concatenate(ref), atol=1e-6), k
