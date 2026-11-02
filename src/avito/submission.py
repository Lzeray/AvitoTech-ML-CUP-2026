"""Submission validation and saving.

Usage:
    python -m avito.submission check submissions/20261102_1200_name.parquet [--sample sample_submission.parquet]
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[2]
SUBMISSIONS_DIR = REPO_ROOT / "submissions"
DEFAULT_SAMPLE_CANDIDATES = [
    REPO_ROOT / "data" / "competition" / "sample_submission.parquet",
    REPO_ROOT / "sample_submission.parquet",
]
SCHEMA = {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}


def default_sample_path() -> Path:
    for p in DEFAULT_SAMPLE_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(f"sample_submission.parquet not found in {DEFAULT_SAMPLE_CANDIDATES}")


def validate(sub: pl.DataFrame, sample: pl.DataFrame) -> list[str]:
    """Return a list of problems (empty list == valid)."""
    errors: list[str] = []
    if sub.columns != list(SCHEMA):
        errors.append(f"columns must be exactly {list(SCHEMA)}, got {sub.columns}")
        return errors
    for col, dtype in SCHEMA.items():
        if sub.schema[col] != dtype:
            errors.append(f"column {col} has dtype {sub.schema[col]}, expected {dtype}")
    if sub.null_count().sum_horizontal().item() > 0:
        errors.append("nulls present")
    score = sub["score"].to_numpy()
    if not np.all(np.isfinite(score)):
        errors.append(f"non-finite scores: {int((~np.isfinite(score)).sum())}")
    n_dup = sub.height - sub.select("feed_id", "item_id").unique().height
    if n_dup:
        errors.append(f"duplicate (feed_id, item_id) pairs: {n_dup}")
    keys = ["feed_id", "item_id"]
    missing = sample.select(keys).join(sub.select(keys), on=keys, how="anti").height
    extra = sub.select(keys).join(sample.select(keys), on=keys, how="anti").height
    if missing:
        errors.append(f"missing pairs vs sample: {missing}")
    if extra:
        errors.append(f"extra pairs vs sample: {extra}")
    if sub.height != sample.height:
        errors.append(f"row count {sub.height} != sample {sample.height}")
    return errors


def tie_stats(sub: pl.DataFrame) -> float:
    """Share of rows whose score is tied with another candidate in the same feed (ties hurt: negatives go first)."""
    tied = sub.group_by("feed_id", "score").len().filter(pl.col("len") > 1)["len"].sum()
    return float(tied or 0) / max(sub.height, 1)


def save(sub: pl.DataFrame, name: str, sample_path: Path | None = None) -> Path:
    """Cast, validate and write a submission to submissions/YYYYMMDD_HHMM_<name>.parquet."""
    sub = sub.select(feed_id=pl.col("feed_id").cast(pl.Int32), item_id=pl.col("item_id").cast(pl.Int32),
                     score=pl.col("score").cast(pl.Float32))
    sample = pl.read_parquet(sample_path or default_sample_path())
    errors = validate(sub, sample)
    if errors:
        raise ValueError("invalid submission:\n  " + "\n  ".join(errors))
    SUBMISSIONS_DIR.mkdir(exist_ok=True)
    path = SUBMISSIONS_DIR / f"{dt.datetime.now():%Y%m%d_%H%M}_{name}.parquet"
    sub.write_parquet(path)
    ties = tie_stats(sub)
    print(f"saved {path} ({sub.height} rows, tied share {ties:.4%}). Add a row to submissions/LOG.md!")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("check")
    c.add_argument("path", type=Path)
    c.add_argument("--sample", type=Path, default=None)
    args = ap.parse_args(argv)

    sub = pl.read_parquet(args.path)
    sample = pl.read_parquet(args.sample or default_sample_path())
    errors = validate(sub, sample)
    if errors:
        print("INVALID:\n  " + "\n  ".join(errors))
        return 1
    print(f"OK: {sub.height} rows, {sub['feed_id'].n_unique()} feeds, tied share {tie_stats(sub):.4%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
