"""Collaborative user x candidate features built from earlier splits only, so they contain no future information.

Two item-item tables over the items that occur in the target split:
  cv:  co-visitation, pairs of items close to each other in a source history;
  pos: history item -> candidate that got a positive target in the same source feed.
Each candidate is scored against the newest --top events of its user's history.

    python -m avito.covis --split val --sources train --parts 0 --eval nn_v1 cb_v1
    python -m avito.covis --split test --sources train val --parts 0
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl

from avito.data import WORK_DIR, flat_list, part_files
from avito.metric import ndcg

_G: dict = {}


def _init(lut_path: str, n: int, window: int, top: int) -> None:
    _G.update(lut=np.load(lut_path, mmap_mode="r"), n=n, window=window, top=top)


def _map(ids: np.ndarray) -> np.ndarray:
    """Item ids -> dense universe index, -1 for items outside the universe."""
    lut = _G["lut"]
    ok = ids < len(lut)
    return np.where(ok, np.asarray(lut[np.where(ok, ids, 0)]), -1).astype(np.int64)


def pair_counts(a: np.ndarray, b: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.unique(a * n + b, return_counts=True)


def cv_pairs(h: np.ndarray, feed: np.ndarray, window: int) -> np.ndarray:
    """Symmetric keys-free pairs (u, v) of history indices at lag <= window inside one feed; both must be known."""
    out = []
    for lag in range(1, window + 1):
        u, v = h[:-lag], h[lag:]
        keep = (feed[:-lag] == feed[lag:]) & (u >= 0) & (v >= 0) & (u != v)
        out.append(np.stack([u[keep], v[keep]]))
    p = np.concatenate(out, axis=1)
    return np.concatenate([p, p[::-1]], axis=1)


def _part(path: str) -> dict:
    n, window, top = _G["n"], _G["window"], _G["top"]
    df = pl.read_parquet(path, columns=["history__item_id", "item_id", "target"])
    hv, ho = flat_list(df["history__item_id"])
    h = _map(hv)
    hlen = np.diff(ho)
    feed = np.repeat(np.arange(df.height), hlen)
    p = cv_pairs(h, feed, window)
    cv_k, cv_c = pair_counts(p[0], p[1], n)

    # newest `top` events of each feed x its positive candidates
    cv_, co = flat_list(df["item_id"])
    tv, _ = flat_list(df["target"])
    c = _map(cv_)
    k_all, c_all = [], []
    for i in range(df.height):
        hi = h[ho[i]:min(ho[i] + top, ho[i + 1])]
        hi = hi[hi >= 0]
        ci = c[co[i]:co[i + 1]]
        ci = ci[(tv[co[i]:co[i + 1]] > 0) & (ci >= 0)]
        if len(hi) and len(ci):
            k_all.append(np.repeat(hi, len(ci)) * n + np.tile(ci, len(hi)))
    if k_all:
        pos_k, pos_c = np.unique(np.concatenate(k_all), return_counts=True)
    else:
        pos_k, pos_c = np.empty(0, np.int64), np.empty(0, np.int64)
    pos_t = c[(tv > 0) & (c >= 0)]
    # sparse: a dense vector per part would pile up in the result queue while the parent is merging
    return dict(cv_k=cv_k, cv_c=cv_c, pos_k=pos_k, pos_c=pos_c, hist_n=np.unique(h[h >= 0], return_counts=True),
                pos_n=np.unique(pos_t, return_counts=True))


def merge(keys: list[np.ndarray], counts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    u, inv = np.unique(np.concatenate(keys), return_inverse=True)
    return u, np.bincount(inv, weights=np.concatenate(counts)).astype(np.float32)


def lookup(keys: np.ndarray, counts: np.ndarray, q: np.ndarray) -> np.ndarray:
    i = np.searchsorted(keys, q).clip(max=len(keys) - 1)
    return np.where(keys[i] == q, counts[i], 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--sources", nargs="+", default=["train"],
                    help="splits the tables are built from; must end before --split starts: val<-train, test<-train val")
    ap.add_argument("--parts", type=int, default=100, help="evenly spaced train parts to use; 0 = all")
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--top", type=int, default=64)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--eval", nargs="*", default=[], help="runs whose oof_val gets the increment measured")
    a = ap.parse_args()

    t0 = time.time()
    out = WORK_DIR / "covis"
    out.mkdir(parents=True, exist_ok=True)
    frames = [pl.read_parquet(f, columns=["feed_id", "item_id", "history__item_id"]) for f in part_files(a.split)]
    ids = np.unique(np.concatenate([np.concatenate([flat_list(d["item_id"])[0], flat_list(d["history__item_id"])[0]])
                                    for d in frames]))
    n = len(ids)
    lut = np.full(int(ids.max()) + 1, -1, dtype=np.int32)
    lut[ids] = np.arange(n, dtype=np.int32)
    lut_path = out / f"lut_{a.split}.npy"
    np.save(lut_path, lut)
    print(f"universe {n} items, lut {lut.nbytes / 2**30:.2f} GB", flush=True)
    _init(str(lut_path), n, a.window, a.top)

    files = [f for src in a.sources for f in part_files(src)]
    if a.parts:
        files = [files[i] for i in np.linspace(0, len(files) - 1, a.parts).round().astype(int)]
    cv_k, cv_c, pos_k, pos_c = [], [], [], []
    hist_n, pos_n = np.zeros(n), np.zeros(n)
    with ProcessPoolExecutor(a.procs, mp_context=mp.get_context("spawn"), initializer=_init,
                             initargs=(str(lut_path), n, a.window, a.top)) as ex:
        pending = 0
        for s in range(0, len(files), a.procs * 4):  # bounded chunks: ex.map would buffer every finished part in RAM
            for r in ex.map(_part, [str(f) for f in files[s:s + a.procs * 4]]):
                cv_k.append(r["cv_k"]); cv_c.append(r["cv_c"]); pos_k.append(r["pos_k"]); pos_c.append(r["pos_c"])
                np.add.at(hist_n, *r["hist_n"]); np.add.at(pos_n, *r["pos_n"])
                pending += len(r["cv_k"])
            if pending > 30_000_000:  # only the unmerged pairs count, otherwise every part triggers a merge
                u, c = merge(cv_k, cv_c)
                cv_k, cv_c, pending = [u], [c], 0
            print(f"{min(s + a.procs * 4, len(files))}/{len(files)} parts, cv pairs {sum(map(len, cv_k))}, "
                  f"{time.time() - t0:.0f}s", flush=True)
    ck, cc = merge(cv_k, cv_c)
    pk, pc = merge(pos_k, pos_c)
    print(f"cv pairs {len(ck)}, pos pairs {len(pk)}, {time.time() - t0:.0f}s", flush=True)

    rows = []
    for d in frames:
        cv_, co = flat_list(d["item_id"])
        hv, ho = flat_list(d["history__item_id"])
        fid = d["feed_id"].to_numpy()
        c_all, h_all = _map(cv_), _map(hv)
        for i in range(d.height):
            c_i, h_i = c_all[co[i]:co[i + 1]], h_all[ho[i]:min(ho[i] + a.top, ho[i + 1])]
            m = len(c_i)
            feats = np.zeros((m, 6), dtype=np.float32)
            if len(h_i):
                q = h_i[None, :] * n + c_i[:, None]
                w = 0.95 ** np.arange(len(h_i), dtype=np.float32)
                cv_raw, pos_raw = lookup(ck, cc, q), lookup(pk, pc, q)
                cv_norm = cv_raw / np.sqrt(np.maximum(hist_n[h_i], 1))[None, :] / np.sqrt(np.maximum(hist_n[c_i], 1))[:, None]
                pos_norm = pos_raw / np.sqrt(np.maximum(hist_n[h_i], 1))[None, :] / np.sqrt(np.maximum(pos_n[c_i], 1))[:, None]
                feats[:, 0] = (np.log1p(cv_raw) * w).sum(1)
                feats[:, 1] = (cv_norm * w).sum(1)
                feats[:, 2] = cv_norm.max(1)
                feats[:, 3] = (np.log1p(pos_raw) * w).sum(1)
                feats[:, 4] = (pos_norm * w).sum(1)
                feats[:, 5] = pos_norm.max(1)
            rows.append(pl.DataFrame({"feed_id": np.repeat(fid[i], m), "item_id": cv_[co[i]:co[i + 1]]}).hstack(
                pl.DataFrame(feats, schema=["cv_log", "cv_norm", "cv_max", "pos_log", "pos_norm", "pos_max"])))
    feats = pl.concat(rows)
    feats.write_parquet(out / f"{a.split}_{a.parts or 'all'}_w{a.window}.parquet")
    names = [c for c in feats.columns if c not in ("feed_id", "item_id")]
    print(f"features done, {time.time() - t0:.0f}s; non-zero share:",
          {c: round(float((feats[c] > 0).mean()), 3) for c in names}, flush=True)

    if a.split != "val":
        return
    tgt = pl.concat([pl.read_parquet(f, columns=["feed_id", "item_id", "target"]).explode("item_id", "target")
                     for f in part_files("val")])
    df = feats.join(tgt, on=["feed_id", "item_id"])
    f, y = df["feed_id"].to_numpy(), df["target"].to_numpy()
    for c in names:
        print(f"single {c:9s} NDCG {ndcg(f, df[c].to_numpy() + 1e-7 * np.random.default_rng(0).random(df.height), y):.5f}")
    z = lambda col: (pl.col(col) - pl.col(col).mean().over("feed_id")) / (pl.col(col).std().over("feed_id") + 1e-9)  # noqa: E731
    for run in a.eval:
        o = pl.read_parquet(WORK_DIR.parent / "runs" / run / "oof_val.parquet").select("feed_id", "item_id", score="score")
        j = df.join(o, on=["feed_id", "item_id"]).with_columns(z("score").alias("_s"), *[z(c).alias(f"_{c}") for c in names])
        fj, yj = j["feed_id"].to_numpy(), j["target"].to_numpy()
        base = ndcg(fj, j["_s"].to_numpy(), yj)
        print(f"{run}: base {base:.5f}")
        for c in names:
            res = {w: ndcg(fj, j["_s"].to_numpy() + w * j[f"_{c}"].to_numpy(), yj) for w in (0.02, 0.05, 0.1, 0.2, 0.4)}
            w = max(res, key=res.get)
            print(f"  + {c:9s} best w={w}: {res[w]:.5f} ({res[w] - base:+.5f})", flush=True)
    print(f"DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
