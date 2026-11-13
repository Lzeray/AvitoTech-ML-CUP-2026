import numpy as np
import pytest

torch = pytest.importorskip("torch")

from avito.ease_codes import ease, gram, score  # noqa: E402


def test_gram_ease_and_scores_match_numpy():
    rng = np.random.default_rng(0)
    n_u, k = 50, 7
    X = (rng.random((n_u, k)) < 0.3).astype(np.float64)
    U, C = np.nonzero(X)
    G = gram(U * 3 + 5, C, k, torch.device("cpu"), chunk=8).double().numpy()  # sparse user ids, small chunks
    assert np.allclose(G, X.T @ X)
    B = ease(torch.from_numpy(G).float(), 2.0).double().numpy()
    P = np.linalg.inv(X.T @ X + 2.0 * np.eye(k))
    ref = -P / np.diag(P)[None, :]
    np.fill_diagonal(ref, 0)
    assert np.allclose(B, ref, atol=1e-4)
    lut = np.array([0, 1, 2, -1, 3, 4, 5, 6])  # code 3 is outside the vocabulary
    hc, h_off = np.array([0, 2, 2, 3, 7]), np.array([0, 4, 5])
    cc, c_off = np.array([1, 3, 4, 0]), np.array([0, 3, 4])
    s = score(torch.from_numpy(B).float(), lut, hc, h_off, cc, c_off, torch.device("cpu"), batch=1)
    h0 = [0, 2]  # distinct in-vocabulary codes of feed 0
    assert np.allclose(s[:3], [B[h0, 1].sum(), 0.0, B[h0, 3].sum()], atol=1e-5)
    assert np.allclose(s[3], B[6, 0], atol=1e-5)
