import numpy as np
import polars as pl
import pytest

from avito.splits import TABLE, half_a, user_folds, user_mod


def test_table_covers_seeds_and_matches_its_own_mod():
    t = pl.read_csv(TABLE)
    assert t.columns == ["user_id", "m17", "m42", "m43", "m44", "m45"]
    assert t["user_id"].is_unique().all() and t.height > 10000
    u = t["user_id"].to_numpy().astype(np.int32)
    assert (half_a(u) == (t["m17"].to_numpy() % 2 == 0)).all()
    assert (user_folds(u[::-1], 5, 42) == t["m42"].to_numpy()[::-1] % 5).all()  # order of the input is kept


def test_unknown_users_and_unfrozen_k_fall_back_to_polars_hash():
    u = np.array([-5, -7], dtype=np.int32)
    with pytest.warns(UserWarning):
        got = user_mod(u, 5, 42)
    assert (got == (pl.Series(u).hash(seed=42) % 5).to_numpy()).all()
    with pytest.warns(UserWarning):
        user_mod(u, 9, 42)


@pytest.mark.skipif(pl.__version__ != "1.14.0", reason="table was frozen from polars 1.14.0 hashes")
def test_table_equals_polars_1_14_hash():
    t = pl.read_csv(TABLE)
    u = pl.Series(t["user_id"].to_numpy().astype(np.int32))
    for s in (17, 42, 43, 44, 45):
        assert ((u.hash(seed=s) % 840).to_numpy() == t[f"m{s}"].to_numpy()).all()
