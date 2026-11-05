"""NDCG at several cutoffs for runs and z-score blends on val: where in the list a model's quality comes from.

The competition metric sums DCG over the whole feed. NDCG@k truncates both DCG and IDCG at k, as the official
calculate_metrics.py does for ndcg_at_10 and ndcg_at_30.

    python -m avito.ndcg_at_k nn_s1_d64_ft d64x3=nn_s1_d64_ft:1,nn_s1_d64_s43_ft:1,nn_s1_d64_s44_ft:1,cb_v1:0.3,cv_log:0.15,pos_log:0.15
"""

from __future__ import annotations

import argparse

import numpy as np
import polars as pl

from avito.data import WORK_DIR
from avito.metric import ndcg_per_feed

KEYS = ["feed_id", "item_id"]
COVIS = {"cv_log", "pos_log"}
CUTOFFS = (5, 10, 20, 30)


def parse(spec: str) -> tuple[str, dict[str, float]]:
    if "=" not in spec:
        return spec, {spec: 1.0}
    name, parts = spec.split("=")
    return name, {p.split(":")[0]: float(p.split(":")[1]) for p in parts.split(",")}


def table(y_f: pl.DataFrame, f: np.ndarray, y: np.ndarray, score: np.ndarray, base: dict | None = None) -> dict:
    out = {"full": ndcg_per_feed(f, score, y)[1]}
    out["full_idcg_all"] = ndcg_per_feed(f, score, y, idcg_k=10_000)[1]
    for k in CUTOFFS:
        out[f"@{k}"] = ndcg_per_feed(f, score, y, idcg_k=k, dcg_k=k)[1]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+", help="run, or name=run:weight,run:weight; the first one is the base of the differences")
    a = ap.parse_args()

    specs = [parse(s) for s in a.specs]
    runs = sorted({r for _, w in specs for r in w} - COVIS)
    runs_dir = WORK_DIR.parent / "runs"
    d = pl.read_parquet(runs_dir / runs[0] / "oof_val.parquet").select(*KEYS, "target")
    for r in runs:
        d = d.join(pl.read_parquet(runs_dir / r / "oof_val.parquet").select(*KEYS, pl.col("score").alias(r)), on=KEYS, validate="1:1")
    cols = list(runs)
    if any(COVIS & set(w) for _, w in specs):
        d = d.join(pl.read_parquet(WORK_DIR / "covis" / "val_all_w5.parquet").select(*KEYS, *COVIS), on=KEYS, validate="1:1")
        cols += sorted(COVIS)
    d = d.sort("feed_id", maintain_order=True).with_columns(
        [((pl.col(c) - pl.col(c).mean().over("feed_id")) / (pl.col(c).std().over("feed_id") + 1e-9)).fill_nan(0).alias(c) for c in cols])
    f, y = d["feed_id"].to_numpy(), d["target"].to_numpy()

    base = None
    for name, weights in specs:
        s = sum(w * d[c].to_numpy().astype(np.float64) for c, w in weights.items())
        t = table(d, f, y, s)
        row = "  ".join(f"{k} {v.mean():.5f}" for k, v in t.items())
        print(f"{name:26s} {row}", flush=True)
        if base is None:
            base = t
            continue
        diffs = []
        for k, v in t.items():
            e = v - base[k]
            ci = e[np.random.default_rng(0).integers(0, len(e), (2000, len(e)))].mean(1)
            diffs.append(f"{k} {e.mean():+.5f} [{np.quantile(ci, .025):+.5f},{np.quantile(ci, .975):+.5f}]")
        print(f"{'':26s} " + "  ".join(diffs), flush=True)

    p = d.group_by("feed_id", maintain_order=True).agg(pl.col("target").sum().alias("pos"), pl.len().alias("n"))
    print(f"feeds {p.height}, positives per feed mean {p['pos'].mean():.2f}, median {p['pos'].median():.0f}, "
          f"share with 1 positive {(p['pos'] == 1).mean():.3f}, more than 30 {(p['pos'] > 30).mean():.4f}, "
          f"candidates mean {p['n'].mean():.1f}, median {p['n'].median():.0f}")


if __name__ == "__main__":
    main()
