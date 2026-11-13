"""Flat (feed_id, item_id, features...) parquet -> per-part sidecars that avito.nn_data.Part reads ("dir:col").

Sidecars hold one row per feed in the order of the impressions part, with list columns aligned to its candidates.
Missing pairs and NaN become 0; values are shifted so that the minimum is 0 (the network input is log1p(x / scale)).

    python -m avito.sidecars --split val --flat covis/val_all_w5_df.parquet --out covis_sc --cols cv_log pos_log

Prints for each column the median of the non-zero values: a reasonable `ft_scale` / `extra_scale`.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import argparse

import polars as pl

from avito.data import WORK_DIR, part_files

KEYS = ["feed_id", "item_id"]


def write(split: str, flat: pl.DataFrame, out: str, cols: list[str], shift: dict[str, float]) -> None:
    d_out = WORK_DIR / out / split
    d_out.mkdir(parents=True, exist_ok=True)
    n_miss = n_all = 0
    for f in part_files(split):
        p = pl.read_parquet(f, columns=KEYS).with_row_index("r")
        e = p.explode("item_id").with_row_index("k")
        j = e.join(flat, on=KEYS, how="left", validate="m:1").sort("k")
        n_miss += j[cols[0]].null_count()
        n_all += j.height
        j = j.with_columns([(pl.col(c) - shift[c]).fill_nan(None).fill_null(0).clip(lower_bound=0).cast(pl.Float32) for c in cols])
        g = j.group_by("r", maintain_order=True).agg(pl.col("feed_id").first(), *[pl.col(c) for c in cols]).sort("r")
        assert g.height == p.height and (g["feed_id"] == p["feed_id"]).all()
        g.drop("r").write_parquet(d_out / (f.name.split(".")[0] + ".parquet"))
    print(f"{split}: sidecars in {d_out}, pairs without a flat row {n_miss}/{n_all}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--flat", required=True, help="path under WORK_DIR")
    ap.add_argument("--out", required=True, help="sidecar dir name under WORK_DIR")
    ap.add_argument("--cols", nargs="+", required=True)
    ap.add_argument("--shift-from", default="", help="flat file whose minimum sets the shift (the val file, so that "
                                                     "val and test are shifted alike)")
    a = ap.parse_args()
    flat = pl.read_parquet(WORK_DIR / a.flat, columns=KEYS + a.cols).unique(KEYS)
    ref = pl.read_parquet(WORK_DIR / (a.shift_from or a.flat), columns=a.cols)
    shift = {c: min(float(ref[c].min()), 0.0) for c in a.cols}
    for c in a.cols:
        x = flat[c] - shift[c]
        nz = x.filter(x > 0)
        print(f"{c}: shift {shift[c]:.4g}, non-zero {len(nz) / len(x):.3f}, median non-zero {nz.median() if len(nz) else 0:.4g}",
              flush=True)
    write(a.split, flat, a.out, a.cols, shift)


if __name__ == "__main__":
    main()
