"""Feed batches for the neural ranker: lazy parquet parts + per-split item embedding memmap."""

from __future__ import annotations

import numpy as np
import polars as pl
import torch
from torch.utils.data import IterableDataset, get_worker_info

from pathlib import Path

from avito.data import WORK_DIR, flat_list, item_embeddings, part_files

CAND = ["item_id", "category_id", "f1", "f2", "f3", "f4", "f5", "item_id__embedding_idx"]
HIST = ["history__category_id", "history__event_type", "history__event_source", "history__item_id__embedding_idx",
        "history__item_id"]
F_COLS = ["f1", "f2", "f3", "f4", "f5"]


class Part:
    """One parquet part as flat numpy arrays."""

    def __init__(self, path, max_hist: int, extra: tuple[str, ...] = ()):
        schema = pl.read_parquet_schema(path)
        lab = [c for c in ("target", "pos") if c in schema]
        df = pl.read_parquet(path, columns=["feed_id", "timestamp", "user_id", "user_embedding"] + CAND + HIST + lab)
        self.n = df.height
        self.timestamp = df["timestamp"].to_numpy()
        self.max_hist = max_hist
        self.feed_id = df["feed_id"].to_numpy()
        self.user_id = df["user_id"].to_numpy()
        self.user = np.asarray(flat_list(df["user_embedding"])[0], dtype=np.int8).reshape(self.n, 128)
        self.c, self.c_off = {}, None
        for k in CAND + lab:
            self.c[k], off = flat_list(df[k])
            self.c_off = off if self.c_off is None else self.c_off
        self.h, self.h_off = {}, None
        for k in HIST:
            self.h[k], off = flat_list(df[k])
            self.h_off = off if self.h_off is None else self.h_off
        # extra candidate features from sidecar files with one row per feed in the same order (avito.diffusion,
        # avito.diffusion2): a name "dir:col" reads WORK/<dir>/<split>/<part>.parquet, a plain "col" the dir "diffusion"
        self.extra = tuple(extra)
        if self.extra:
            path = Path(path)
            by_dir: dict[str, list[str]] = {}
            for k in self.extra:
                dname, col = k.split(":", 1) if ":" in k else ("diffusion", k)
                by_dir.setdefault(dname, []).append(col)
            for dname, cols in by_dir.items():
                side = WORK_DIR / dname / path.parent.parent.name / (path.name.split(".")[0] + ".parquet")
                sc = pl.read_parquet(side, columns=["feed_id", *cols])
                if not np.array_equal(sc["feed_id"].to_numpy(), self.feed_id):
                    raise ValueError(f"{side}: feeds do not match {path.name}")
                for col in cols:
                    key = col if dname == "diffusion" else f"{dname}:{col}"
                    self.c[key], off = flat_list(sc[col])
                    if not np.array_equal(off, self.c_off):
                        raise ValueError(f"{side}: {col} is not aligned with the candidates")


# A session that reached this position usually ends on an interaction: the last shown candidate has CTR ~0.24 against
# ~0.012 for its neighbours, 10.5% of train positives. Below this position the effect is absent (docs/EDA.md).
TERMINAL_MIN_POS = 30


def _emb(mm: np.memmap, idx: np.ndarray) -> np.ndarray:
    """Embedding rows for indices with -1 = missing -> zeros. Reads in sorted order to be page-cache friendly."""
    uniq, inv = np.unique(np.maximum(idx, 0), return_inverse=True)
    vec = np.asarray(mm[uniq])[inv].copy()
    vec[idx < 0] = 0
    return vec


def collate(p: Part, ids: np.ndarray, mm: np.memmap, max_cands: int = 0, rng: np.random.Generator | None = None) -> dict:
    """Pad feeds `ids` of part `p`. If max_cands>0, negatives are subsampled and all positives kept (training only)."""
    has_y = "target" in p.c
    sel = []
    has_pos = "pos" in p.c
    feed_end = np.zeros(len(ids), dtype=np.int64)  # taken before negatives are subsampled: the last shown candidate may go
    for n, i in enumerate(ids):
        s, e = p.c_off[i], p.c_off[i + 1]
        r = np.arange(s, e)
        if has_pos:
            feed_end[n] = p.c["pos"][s:e].max()
        if max_cands and e - s > max_cands:
            y = p.c["target"][s:e]
            pos, neg = r[y > 0], r[y <= 0]
            k = max(max_cands - len(pos), 0)
            r = np.sort(np.concatenate([pos[:max_cands], rng.choice(neg, k, replace=False)]))
        sel.append(r)
    b, c_max = len(ids), max(len(r) for r in sel)
    h_len = np.minimum(p.h_off[ids + 1] - p.h_off[ids], p.max_hist)
    h_max = max(int(h_len.max()), 1)

    c_all = np.concatenate(sel)
    rows = np.repeat(np.arange(b), [len(r) for r in sel])
    cols = np.concatenate([np.arange(len(r)) for r in sel])
    c_mask = np.zeros((b, c_max), dtype=bool)
    c_mask[rows, cols] = True

    def cand(col: str, dtype) -> np.ndarray:
        out = np.zeros((b, c_max), dtype=dtype)
        out[rows, cols] = p.c[col][c_all]
        return out

    c_idx = p.c["item_id__embedding_idx"][c_all].astype(np.int64)
    c_emb = np.zeros((b, c_max, 128), dtype=np.int8)
    c_emb[rows, cols] = _emb(mm, c_idx)
    c_miss = np.zeros((b, c_max), dtype=bool)
    c_miss[rows, cols] = c_idx < 0

    h_all = np.concatenate([np.arange(p.h_off[i], p.h_off[i] + n) for i, n in zip(ids, h_len)])
    h_rows = np.repeat(np.arange(b), h_len)
    h_cols = np.concatenate([np.arange(n) for n in h_len])
    h_mask = np.zeros((b, h_max), dtype=bool)
    h_mask[h_rows, h_cols] = True

    def hist(col: str, dtype) -> np.ndarray:
        out = np.zeros((b, h_max), dtype=dtype)
        out[h_rows, h_cols] = p.h[col][h_all]
        return out

    h_idx = p.h["history__item_id__embedding_idx"][h_all].astype(np.int64)
    h_emb = np.zeros((b, h_max, 128), dtype=np.int8)
    h_emb[h_rows, h_cols] = _emb(mm, h_idx)
    h_miss = np.zeros((b, h_max), dtype=bool)
    h_miss[h_rows, h_cols] = h_idx < 0

    out = {
        "feed_id": torch.from_numpy(p.feed_id[ids].astype(np.int32)),
        "user_id": torch.from_numpy(p.user_id[ids].astype(np.int32)),
        "user": torch.from_numpy(p.user[ids]),
        "ts": torch.from_numpy(p.timestamp[ids].astype(np.int64)),  # unix seconds of the feed
        "item_id": torch.from_numpy(cand("item_id", np.int32)),
        "c_emb": torch.from_numpy(c_emb),
        "c_mask": torch.from_numpy(c_mask),
        "c_miss": torch.from_numpy(c_miss),
        "c_cat": torch.from_numpy(cand("category_id", np.int64)),
        "f": torch.from_numpy(np.stack([cand(f, np.float32) for f in F_COLS], axis=-1)),
        "h_emb": torch.from_numpy(h_emb),
        "h_mask": torch.from_numpy(h_mask),
        "h_miss": torch.from_numpy(h_miss),
        "h_cat": torch.from_numpy(hist("history__category_id", np.int64)),
        "h_type": torch.from_numpy(hist("history__event_type", np.int64)),
        "h_src": torch.from_numpy(hist("history__event_source", np.int64)),
        "h_item": torch.from_numpy(hist("history__item_id", np.int32)),
    }
    if p.extra:
        out["x_extra"] = torch.from_numpy(np.stack([cand(k, np.float32) for k in p.extra], axis=-1))
    if has_y:
        out["y"] = torch.from_numpy(cand("target", np.float32))
    if has_pos:
        raw_pos = cand("pos", np.int64)
        out["pos"] = torch.from_numpy(raw_pos).clamp(0, 299)
        out["terminal"] = torch.from_numpy(c_mask & (raw_pos == feed_end[:, None]) & (feed_end[:, None] >= TERMINAL_MIN_POS))
    return out


class TrainStream(IterableDataset):
    """Endless shuffled stream of train batches. Each worker owns a disjoint slice of the shuffled part list."""

    def __init__(self, split: str, batch_size: int, max_hist: int, max_cands: int, seed: int, start_epoch: int = 0,
                 from_ts: int = 0, feeds: np.ndarray | None = None, extra: tuple[str, ...] = ()):
        self.split, self.bs, self.max_hist, self.max_cands = split, batch_size, max_hist, max_cands
        self.extra = tuple(extra)
        self.seed, self.start_epoch, self.from_ts = seed, start_epoch, from_ts
        self.feeds = None if feeds is None else np.sort(np.asarray(feeds))  # only these feed_ids (None: all)

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        torch.set_num_threads(1)
        mm = item_embeddings(self.split)
        files = part_files(self.split)
        epoch = self.start_epoch
        while True:
            order = np.random.default_rng([self.seed, epoch]).permutation(len(files))
            rng = np.random.default_rng([self.seed, epoch, wid + 1])
            for k in order[wid::nw]:
                p = Part(files[k], self.max_hist, self.extra)
                ids = rng.permutation(p.n)
                ids = ids[p.timestamp[ids] >= self.from_ts]  # parts are not ordered by time, each spans all days
                if self.feeds is not None:
                    ids = ids[np.isin(p.feed_id[ids], self.feeds)]
                for s in range(0, len(ids) - self.bs + 1, self.bs):
                    yield collate(p, ids[s:s + self.bs], mm, self.max_cands, rng)
            epoch += 1


def eval_batches(split: str, max_hist: int, budget: int = 4000, max_parts: int = 0, extra: tuple[str, ...] = ()) -> list[dict]:
    """All feeds of a split as CPU batches, grouped by similar candidate count (no subsampling)."""
    mm = item_embeddings(split)
    files = part_files(split)
    files = files[:max_parts] if max_parts else files
    out: list[dict] = []
    for f in files:
        p = Part(f, max_hist, extra)
        n_c = p.c_off[1:] - p.c_off[:-1]
        order = np.argsort(-n_c, kind="stable")
        s = 0
        while s < p.n:
            bs = max(1, min(64, budget // max(int(n_c[order[s]]), 1)))
            out.append(collate(p, order[s:s + bs], mm))
            s += bs
    return out
