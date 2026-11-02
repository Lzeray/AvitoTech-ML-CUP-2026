"""Paths and raw data access."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("AVITO_DATA", REPO_ROOT / "data" / "competition"))
WORK_DIR = Path(os.environ.get("AVITO_WORK", REPO_ROOT / "data" / "work"))
SPLITS = ("train", "val", "test")

CAND_COLS = ["item_id", "category_id", "f1", "f2", "f3", "f4", "f5", "item_id__embedding_idx"]
HIST_COLS = ["history__item_id", "history__category_id", "history__event_type",
             "history__event_source", "history__item_id__embedding_idx"]


def part_files(split: str) -> list[Path]:
    return sorted((DATA_DIR / split / "impressions").glob("part-*.parquet"))


def item_embeddings(split: str) -> np.memmap:
    d = DATA_DIR / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r",
                     shape=tuple(meta["shape"]), order=meta["order"])


def read_part(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path)


def flat_list(s: pl.Series) -> tuple[np.ndarray, np.ndarray]:
    """List column -> (flat values, offsets) without polars' null-on-empty explode semantics."""
    arr = s.to_arrow()
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    lengths = arr.value_lengths().fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    values = arr.flatten().to_numpy(zero_copy_only=False)
    return values, offsets
