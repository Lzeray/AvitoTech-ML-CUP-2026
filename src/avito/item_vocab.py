"""Vocabulary of item_ids for learned id embeddings (`id_vocab` in Ranker): every item that is a candidate or a history
event in the val and test splits, i.e. every id the model can meet at inference, kept if it occurs in train at least
--min-train times (as a candidate or a history event): other rows would never be trained and stay zero.
Only ids are read, no labels.

    python -m avito.item_vocab --name vt2 --min-train 2    # -> $AVITO_WORK/item_vocab/vt2.npy, sorted int32
"""

from __future__ import annotations

import argparse

import numpy as np
import polars as pl

from avito.data import WORK_DIR, flat_list, part_files


def split_ids(split: str) -> np.ndarray:
    out = []
    for f in part_files(split):
        df = pl.read_parquet(f, columns=["item_id", "history__item_id"])
        out += [np.unique(flat_list(df["item_id"])[0]), np.unique(flat_list(df["history__item_id"])[0])]
    return np.unique(np.concatenate(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="vt")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--min-train", type=int, default=0, help="keep ids seen in train at least this often (0: all)")
    a = ap.parse_args()
    ids = np.unique(np.concatenate([split_ids(s) for s in a.splits]))
    ids = ids[ids > 0].astype(np.int64)  # 0 is the reserved "no id"
    print(f"{len(ids)} ids in {a.splits}", flush=True)
    if a.min_train:
        cnt = np.zeros(len(ids), dtype=np.int64)
        files = part_files("train")
        for n, f in enumerate(files):
            df = pl.read_parquet(f, columns=["item_id", "history__item_id"])
            for col in ("item_id", "history__item_id"):
                x = flat_list(df[col])[0].astype(np.int64)
                i = np.minimum(np.searchsorted(ids, x), len(ids) - 1)
                cnt += np.bincount(i[ids[i] == x], minlength=len(ids))
            if n % 50 == 0:
                print(f"train part {n}/{len(files)}: seen {(cnt > 0).mean():.3f}", flush=True)
        for k in (1, 2, 5, 20):
            print(f"train count >= {k}: {(cnt >= k).sum()} ids", flush=True)
        ids = ids[cnt >= a.min_train]
    ids = ids.astype(np.int32)
    out = WORK_DIR / "item_vocab"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{a.name}.npy", ids)
    print(f"{a.name}: {len(ids)} ids from {a.splits}", flush=True)


if __name__ == "__main__":
    main()
