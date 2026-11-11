"""Directed item transitions from the histories of earlier splits, a sharper version of avito.covis.

Histories are newest first. Inside one history, an older event a and a newer event b at most --window events apart give
a transition a -> b. Two tables:
  tr: every transition;
  tg: only transitions whose newer event b is target-like (event_source in TARGET_SRC: 76-86% of such history events
      are target actions, docs/EDA.md), i.e. "after a, users acted on b".
Each candidate c is scored against the newest --top events h of its feed's history by the counts of h -> c (and, as a
control for direction, c -> h). Sources end before the target split starts (val <- train, test <- train val), so there
is no future information. No labels are used.

    python -m avito.transitions --split val --sources train
    python -m avito.transitions --split test --sources train val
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

TARGET_SRC = (0, 1, 3, 10)
FEATS = ["tr_log", "tr_norm", "rv_log", "tg_log", "tg_norm", "tg_max"]
_G: dict = {}


def _init(lut_path: str, n: int, window: int) -> None:
    _G.update(lut=np.load(lut_path, mmap_mode="r"), n=n, window=window)


def _map(ids: np.ndarray) -> np.ndarray:
    lut = _G["lut"]
    ok = ids < len(lut)
    return np.where(ok, np.asarray(lut[np.where(ok, ids, 0)]), -1).astype(np.int64)


def transitions(h: np.ndarray, tgt: np.ndarray, feed: np.ndarray, window: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Keys old * n + new of all transitions at lag <= window inside one feed's history (index 0 = newest event), and the
    subset whose newer event is target-like. Unknown items (-1) and self-transitions are dropped."""
    all_k, tg_k = [], []
    for lag in range(1, window + 1):
        new, old = h[:-lag], h[lag:]
        keep = (feed[:-lag] == feed[lag:]) & (new >= 0) & (old >= 0) & (new != old)
        k = old[keep] * n + new[keep]
        all_k.append(k)
        tg_k.append(k[tgt[:-lag][keep]])
    return np.concatenate(all_k), np.concatenate(tg_k)


def _part(path: str) -> dict:
    n, window = _G["n"], _G["window"]
    df = pl.read_parquet(path, columns=["history__item_id", "history__event_source"])
    hv, ho = flat_list(df["history__item_id"])
    hs, _ = flat_list(df["history__event_source"])
    h = _map(hv)
    tgt = np.isin(hs, TARGET_SRC)
    feed = np.repeat(np.arange(df.height), np.diff(ho))
    ka, kt = transitions(h, tgt, feed, window, n)
    ka, ca = np.unique(ka, return_counts=True)
    kt, ct = np.unique(kt, return_counts=True)
    ok = h >= 0
    return dict(ka=ka, ca=ca, kt=kt, ct=ct, hist_n=np.unique(h[ok], return_counts=True),
                tgt_n=np.unique(h[ok & tgt], return_counts=True))


def merge(keys: list[np.ndarray], counts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    u, inv = np.unique(np.concatenate(keys), return_inverse=True)
    return u, np.bincount(inv, weights=np.concatenate(counts)).astype(np.float32)


def lookup(keys: np.ndarray, counts: np.ndarray, q: np.ndarray) -> np.ndarray:
    i = np.searchsorted(keys, q).clip(max=max(len(keys) - 1, 0))
    return np.where(keys[i] == q, counts[i], 0.0) if len(keys) else np.zeros(q.shape)


def score_feed(c: np.ndarray, h: np.ndarray, n: int, tab: dict, hist_n: np.ndarray, tgt_n: np.ndarray) -> np.ndarray:
    """Features [len(c), 6] of the candidates c against the history items h (newest first), FEATS order."""
    out = np.zeros((len(c), len(FEATS)), dtype=np.float32)
    h = h[h >= 0]
    if not len(h):
        return out
    w = 0.95 ** np.arange(len(h), dtype=np.float32)
    fwd = h[None, :] * n + c[:, None]
    rev = c[:, None] * n + h[None, :]
    known = (c >= 0)[:, None]
    fwd, rev = np.where(known, fwd, -1), np.where(known, rev, -1)
    tr, rv, tg = lookup(*tab["tr"], fwd), lookup(*tab["tr"], rev), lookup(*tab["tg"], fwd)
    cs = np.maximum(c, 0)
    tr_norm = tr / np.sqrt(np.maximum(hist_n[h], 1))[None, :] / np.sqrt(np.maximum(hist_n[cs], 1))[:, None]
    tg_norm = tg / np.sqrt(np.maximum(hist_n[h], 1))[None, :] / np.sqrt(np.maximum(tgt_n[cs], 1))[:, None]
    out[:, 0] = (np.log1p(tr) * w).sum(1)
    out[:, 1] = (tr_norm * w).sum(1)
    out[:, 2] = (np.log1p(rv) * w).sum(1)
    out[:, 3] = (np.log1p(tg) * w).sum(1)
    out[:, 4] = (tg_norm * w).sum(1)
    out[:, 5] = tg_norm.max(1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--sources", nargs="+", default=["train"],
                    help="splits the tables are built from; must end before --split starts: val<-train, test<-train val")
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--top", type=int, default=64)
    ap.add_argument("--procs", type=int, default=3)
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
    lut_path = out / f"lut_tr_{a.split}.npy"
    np.save(lut_path, lut)
    print(f"universe {n} items", flush=True)
    _init(str(lut_path), n, a.window)

    files = [f for src in a.sources for f in part_files(src)]
    ka, ca, kt, ct = [], [], [], []
    hist_n, tgt_n = np.zeros(n), np.zeros(n)
    with ProcessPoolExecutor(a.procs, mp_context=mp.get_context("spawn"), initializer=_init,
                             initargs=(str(lut_path), n, a.window)) as ex:
        pending = 0
        for s in range(0, len(files), a.procs * 4):
            for r in ex.map(_part, [str(f) for f in files[s:s + a.procs * 4]]):
                ka.append(r["ka"]); ca.append(r["ca"]); kt.append(r["kt"]); ct.append(r["ct"])
                np.add.at(hist_n, *r["hist_n"]); np.add.at(tgt_n, *r["tgt_n"])
                pending += len(r["ka"])
            if pending > 30_000_000:
                ka, ca = map(lambda x: [x], merge(ka, ca))
                kt, ct = map(lambda x: [x], merge(kt, ct))
                pending = 0
            print(f"{min(s + a.procs * 4, len(files))}/{len(files)} parts, {time.time() - t0:.0f}s", flush=True)
    tab = {"tr": merge(ka, ca), "tg": merge(kt, ct)}
    del ka, ca, kt, ct
    print(f"transitions {len(tab['tr'][0])}, target-like {len(tab['tg'][0])}, {time.time() - t0:.0f}s", flush=True)

    rows = []
    for d in frames:
        cv_, co = flat_list(d["item_id"])
        hv, ho = flat_list(d["history__item_id"])
        fid = d["feed_id"].to_numpy()
        c_all, h_all = _map(cv_), _map(hv)
        for i in range(d.height):
            c_i, h_i = c_all[co[i]:co[i + 1]], h_all[ho[i]:min(ho[i] + a.top, ho[i + 1])]
            feats = score_feed(c_i, h_i, n, tab, hist_n, tgt_n)
            rows.append(pl.DataFrame({"feed_id": np.repeat(fid[i], len(c_i)), "item_id": cv_[co[i]:co[i + 1]]}).hstack(
                pl.DataFrame(feats, schema=FEATS)))
    feats = pl.concat(rows)
    path = out / f"{a.split}_tr_w{a.window}_t{a.top}.parquet"
    feats.write_parquet(path)
    print(f"{path.name}, {time.time() - t0:.0f}s; non-zero share:",
          {c: round(float((feats[c] > 0).mean()), 3) for c in FEATS}, flush=True)

    if a.split == "val":
        tgt = pl.concat([pl.read_parquet(f, columns=["feed_id", "item_id", "target"]).explode("item_id", "target")
                         for f in part_files("val")])
        df = feats.join(tgt, on=["feed_id", "item_id"])
        f, y = df["feed_id"].to_numpy(), df["target"].to_numpy()
        jit = 1e-7 * np.random.default_rng(0).random(df.height)
        for c in FEATS:
            print(f"single {c:8s} NDCG {ndcg(f, df[c].to_numpy() + jit, y):.5f}", flush=True)
    print(f"DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
