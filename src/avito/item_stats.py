"""Per-item statistics from splits that end before the target split, so they contain no future information.

Shows, clicks, clicks against the expectation for the shown positions, popularity in histories, first and last
sighting relative to the feed time. They are computed from labels, so they are only valid on feeds the source
splits do not contain: val <- train, test <- train + val. Never use them as a train-time feature as they are.

    python -m avito.item_stats --split val --sources train
    python -m avito.item_stats --split test --sources train val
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

MAX_POS = 300
_G: dict = {}


def _init(lut_path: str, curve: np.ndarray | None) -> None:
    _G.update(lut=np.load(lut_path, mmap_mode="r"), curve=curve)


def _map(ids: np.ndarray) -> np.ndarray:
    lut = _G["lut"]
    ok = ids < len(lut)
    return np.where(ok, np.asarray(lut[np.where(ok, ids, 0)]), -1).astype(np.int64)


def _curve_part(path: str) -> tuple[np.ndarray, np.ndarray]:
    df = pl.read_parquet(path, columns=["pos", "target"])
    p = flat_list(df["pos"])[0].clip(0, MAX_POS - 1).astype(np.int64)
    y = flat_list(df["target"])[0].astype(np.float64)
    return np.bincount(p, minlength=MAX_POS), np.bincount(p, weights=y, minlength=MAX_POS)


def _part(path: str) -> dict:
    schema = pl.read_parquet_schema(path)
    cols = ["timestamp", "item_id", "target", "history__item_id"] + (["pos"] if "pos" in schema else [])
    df = pl.read_parquet(path, columns=cols)
    iv, off = flat_list(df["item_id"])
    idx = _map(iv)
    y = flat_list(df["target"])[0].astype(np.float64)
    ts = np.repeat(df["timestamp"].to_numpy().astype(np.int64), np.diff(off))
    # val/test are randomized: every position is equally likely, so the expectation is the flat rate of the split
    exp = _G["curve"][flat_list(df["pos"])[0].clip(0, MAX_POS - 1).astype(np.int64)] if "pos" in df.columns else \
        np.full(len(y), float(y.mean()))
    m = idx >= 0
    u, inv = np.unique(idx[m], return_inverse=True)
    first = np.full(len(u), np.iinfo(np.int64).max)
    last = np.zeros(len(u), dtype=np.int64)
    np.minimum.at(first, inv, ts[m])
    np.maximum.at(last, inv, ts[m])
    h = _map(flat_list(df["history__item_id"])[0])
    hu, hc = np.unique(h[h >= 0], return_counts=True)
    return dict(u=u, shows=np.bincount(inv), clicks=np.bincount(inv, weights=y[m]), exp=np.bincount(inv, weights=exp[m]),
                first=first, last=last, hu=hu, hc=hc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--sources", nargs="+", default=["train"])
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--smooth", type=float, default=5.0, help="pseudo-clicks in the clicks/expected ratio")
    a = ap.parse_args()

    t0 = time.time()
    out = WORK_DIR / "item_stats"
    out.mkdir(parents=True, exist_ok=True)
    frames = [pl.read_parquet(f, columns=["feed_id", "timestamp", "item_id"]) for f in part_files(a.split)]
    ids = np.unique(np.concatenate([flat_list(d["item_id"])[0] for d in frames]))
    n = len(ids)
    lut = np.full(int(ids.max()) + 1, -1, dtype=np.int32)
    lut[ids] = np.arange(n, dtype=np.int32)
    lut_path = out / f"lut_{a.split}.npy"
    np.save(lut_path, lut)
    _init(str(lut_path), None)

    files = [str(f) for s in a.sources for f in part_files(s)]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(a.procs, mp_context=ctx) as ex:
        train_files = [str(f) for f in part_files("train")]
        sample = [train_files[i] for i in np.linspace(0, len(train_files) - 1, 40).round().astype(int)]
        shows_p, clicks_p = np.zeros(MAX_POS), np.zeros(MAX_POS)
        for s, c in ex.map(_curve_part, sample):
            shows_p += s
            clicks_p += c
    curve = clicks_p / np.maximum(shows_p, 1)
    print(f"CTR by position: pos0 {curve[0]:.4f}, pos10 {curve[10]:.4f}, pos50 {curve[50]:.4f}, pos200 {curve[200]:.4f}, "
          f"{time.time() - t0:.0f}s", flush=True)

    shows, clicks, exp, hist = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    first = np.full(n, np.iinfo(np.int64).max)
    last = np.zeros(n, dtype=np.int64)
    with ProcessPoolExecutor(a.procs, mp_context=ctx, initializer=_init, initargs=(str(lut_path), curve)) as ex:
        for s in range(0, len(files), a.procs * 4):  # bounded chunks: ex.map would buffer every finished part in RAM
            for r in ex.map(_part, files[s:s + a.procs * 4]):
                shows[r["u"]] += r["shows"]
                clicks[r["u"]] += r["clicks"]
                exp[r["u"]] += r["exp"]
                first[r["u"]] = np.minimum(first[r["u"]], r["first"])
                last[r["u"]] = np.maximum(last[r["u"]], r["last"])
                hist[r["hu"]] += r["hc"]
    print(f"items seen as candidates {(shows > 0).mean():.3f}, in histories {(hist > 0).mean():.3f}, {time.time() - t0:.0f}s",
          flush=True)

    ctr = np.log((clicks + a.smooth) / (exp + a.smooth))
    rows = []
    for d in frames:
        iv, off = flat_list(d["item_id"])
        idx = lut[iv]
        ts = np.repeat(d["timestamp"].to_numpy().astype(np.int64), np.diff(off))
        seen = shows[idx] > 0
        rows.append(pl.DataFrame({
            "feed_id": np.repeat(d["feed_id"].to_numpy(), np.diff(off)), "item_id": iv,
            "st_shows": np.log1p(shows[idx]).astype(np.float32), "st_clicks": np.log1p(clicks[idx]).astype(np.float32),
            "st_ctr": ctr[idx].astype(np.float32), "st_hist": np.log1p(hist[idx]).astype(np.float32),
            # never-shown items are the freshest ones: age 0, last sighting far away
            "st_age": np.where(seen, (ts - first[idx]) / 86400, 0.0).astype(np.float32),
            "st_last": np.where(seen, (ts - last[idx]) / 86400, 30.0).astype(np.float32),
        }))
    feats = pl.concat(rows)
    feats.write_parquet(out / f"{a.split}.parquet")
    names = [c for c in feats.columns if c.startswith("st_")]
    print(f"features saved, {time.time() - t0:.0f}s", flush=True)

    if a.split == "val":
        tgt = pl.concat([pl.read_parquet(f, columns=["feed_id", "item_id", "target"]).explode("item_id", "target")
                         for f in part_files("val")])
        df = feats.join(tgt, on=["feed_id", "item_id"])
        f, y = df["feed_id"].to_numpy(), df["target"].to_numpy()
        noise = 1e-7 * np.random.default_rng(0).random(df.height)
        for c in names:
            v = df[c].to_numpy().astype(np.float64)
            print(f"single {c:10s} NDCG up {ndcg(f, v + noise, y):.5f} down {ndcg(f, -v + noise, y):.5f}", flush=True)
    print(f"DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
