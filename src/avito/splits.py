"""User splits of val (halves A/B, K folds) that do not depend on the polars version.

They used to be `pl.Series(user_id).hash(seed) % k`, and `hash` changes between polars releases (1.14.0 on gpu-box,
where every result so far was computed, vs 2.x in uv.lock). The hashes from polars 1.14.0 are frozen in
configs/splits/val_user_mod840.csv.gz as `hash % 840` for seeds 17, 42–45; 840 = lcm(1..8), so `(h % 840) % k == h % k`
for any k <= 8. Users missing from the table (other splits, other seeds) fall back to polars `hash`, with a warning.
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

TABLE = Path(__file__).resolve().parents[2] / "configs" / "splits" / "val_user_mod840.csv.gz"
HALF_SEED = 17


@lru_cache(maxsize=1)
def _table() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    t = pl.read_csv(TABLE).sort("user_id")
    return t["user_id"].to_numpy().astype(np.int64), {c: t[c].to_numpy().astype(np.int64) for c in t.columns[1:]}


def user_mod(user_id, k: int, seed: int) -> np.ndarray:
    """polars-1.14.0 `hash(seed) % k` for each user, as int64."""
    raw = user_id.to_numpy() if isinstance(user_id, pl.Series) else np.asarray(user_id)
    u = raw.astype(np.int64)
    # same dtype as the caller passed (user_id is int32 in the data): the hash depends on the dtype
    polars_hash = lambda: (pl.Series(raw).hash(seed=seed) % k).to_numpy().astype(np.int64)
    ids, mods = _table()
    if 840 % k or f"m{seed}" not in mods:
        warnings.warn(f"seed {seed}, k {k} not frozen: polars hash (depends on the polars version)", stacklevel=2)
        return polars_hash()
    i = np.minimum(np.searchsorted(ids, u), len(ids) - 1)
    found = ids[i] == u
    out = mods[f"m{seed}"][i] % k
    if not found.all():
        warnings.warn(f"{(~found).sum()} users not in {TABLE.name}: polars hash for them", stacklevel=2)
        out = np.where(found, out, polars_hash())
    return out


def half_a(user_id) -> np.ndarray:
    """Boolean mask of val half A."""
    return user_mod(user_id, 2, HALF_SEED) == 0


def user_folds(user_id, folds: int, seed: int) -> np.ndarray:
    return user_mod(user_id, folds, seed)
