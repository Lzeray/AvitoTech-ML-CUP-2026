"""Split f1, f2, f3 into an item part and a feed-specific deviation, using earlier splits only (val <- train).

f4 and f5 are nearly constant per item, while f1-f3 vary between feeds. If the deviation is the user x item part,
it may carry a signal that the raw value mixes with the item level.

    python -m avito.f_decomp --blend nn_v1_ft1=1 cb_v1=0.1
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl

from avito.data import WORK_DIR, flat_list, part_files
from avito.metric import ndcg

KEYS = ["feed_id", "item_id"]
COLS = ["f1", "f2", "f3"]


def z(col: str) -> pl.Expr:
    return (pl.col(col) - pl.col(col).mean().over("feed_id")) / (pl.col(col).std().over("feed_id") + 1e-9)


def _part(args: tuple[str, str]) -> dict:
    path, lut_path = args
    lut = np.load(lut_path, mmap_mode="r")
    df = pl.read_parquet(path, columns=["item_id", *COLS])
    iv = flat_list(df["item_id"])[0]
    ok = iv < len(lut)
    idx = np.where(ok, np.asarray(lut[np.where(ok, iv, 0)]), -1).astype(np.int64)
    m = idx >= 0
    u, inv = np.unique(idx[m], return_inverse=True)
    out = {"u": u, "n": np.bincount(inv)}
    for c in COLS:
        out[c] = np.bincount(inv, weights=flat_list(df[c])[0][m].astype(np.float64))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--blend", nargs="+", required=True, help="run=weight")
    a = ap.parse_args()

    va = pl.concat([pl.read_parquet(f, columns=["feed_id", "item_id", "target", *COLS]) for f in part_files("val")]).explode(
        "item_id", "target", *COLS)
    ids = va["item_id"].unique().sort().to_numpy()
    n = len(ids)
    lut = np.full(int(ids.max()) + 1, -1, dtype=np.int32)
    lut[ids] = np.arange(n, dtype=np.int32)
    out = WORK_DIR / "f_decomp"
    out.mkdir(parents=True, exist_ok=True)
    lut_path = str(out / "lut_val.npy")
    np.save(lut_path, lut)

    cnt = np.zeros(n)
    tot = {c: np.zeros(n) for c in COLS}
    files = [str(f) for f in part_files("train")]
    with ProcessPoolExecutor(a.procs, mp_context=mp.get_context("spawn")) as ex:
        for s in range(0, len(files), a.procs * 4):  # bounded chunks, see avito.covis
            for r in ex.map(_part, [(f, lut_path) for f in files[s:s + a.procs * 4]]):
                cnt[r["u"]] += r["n"]
                for c in COLS:
                    tot[c][r["u"]] += r[c]

    idx = lut[va["item_id"].to_numpy()]
    seen = cnt[idx] > 0
    print(f"candidates with train history: {seen.mean():.3f}", flush=True)
    new: dict[str, np.ndarray] = {}
    for c in COLS:
        mean = np.where(seen, tot[c][idx] / np.maximum(cnt[idx], 1), np.nan)
        raw = va[c].to_numpy().astype(np.float64)
        print(f"{c}: std raw {raw.std():.3f}, std of deviation {np.nanstd(raw - mean):.3f}, corr raw~item mean "
              f"{np.corrcoef(raw[seen], mean[seen])[0, 1]:.3f}", flush=True)
        # unseen items have no known level: neutral values, the raw column stays with the models
        new[f"{c}_item"] = np.nan_to_num(mean, nan=float(np.nanmean(mean)))
        new[f"{c}_dev"] = np.nan_to_num(raw - mean, nan=0.0)
    names = list(new)
    df = va.select(*KEYS, "target").with_columns(*[pl.Series(k, v) for k, v in new.items()])
    df.select(*KEYS, *names).write_parquet(out / "val.parquet")

    weights = {k: float(v) for k, v in (x.split("=") for x in a.blend)}
    j = df
    for r in weights:
        j = j.join(pl.read_parquet(WORK_DIR.parent / "runs" / r / "oof_val.parquet").select(*KEYS, pl.col("score").alias(r)), on=KEYS)
    j = j.join(pl.read_parquet(WORK_DIR / "covis" / "val_all_w5.parquet").select(*KEYS, "cv_log", "pos_log"), on=KEYS)
    j = j.with_columns(*[z(c).fill_nan(0.0).alias(c) for c in [*weights, "cv_log", "pos_log", *names]])
    f, y = j["feed_id"].to_numpy(), j["target"].to_numpy()
    base = sum(w * j[r].to_numpy().astype(np.float64) for r, w in weights.items())
    base = base + 0.05 * j["cv_log"].to_numpy() + 0.05 * j["pos_log"].to_numpy()
    b0 = ndcg(f, base, y)
    print(f"blend {b0:.5f}", flush=True)
    noise = 1e-7 * np.random.default_rng(0).random(j.height)
    for c in names:
        x = j[c].to_numpy().astype(np.float64)
        res = {w: ndcg(f, base + w * x, y) for w in (-0.2, -0.1, -0.05, -0.02, 0.02, 0.05, 0.1, 0.2)}
        w = max(res, key=res.get)
        print(f"{c:8s} single up {ndcg(f, x + noise, y):.5f} down {ndcg(f, -x + noise, y):.5f}  "
              f"blend w={w}: {res[w]:.5f} ({res[w] - b0:+.5f})", flush=True)


if __name__ == "__main__":
    main()
