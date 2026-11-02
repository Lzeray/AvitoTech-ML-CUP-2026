"""MEASUREMENT ONLY, val only: how much do `leaky_*` signals from inside the target split add? Writes no test features.

For each candidate of a feed at time t it counts sightings of the item in the other feeds of the same split:
  past:   feeds with ts < t. Causal, but it still reads the target split, so it is `leaky_*` by the project rules.
  future: feeds with ts > t. Real future information.
Whether any of this may go into a submission is the owner's decision, see the risks in docs/PLAN.md.

    python -m avito.leaky_probe --blend nn_v1_ft1=1 cb_v1=0.1
"""

from __future__ import annotations

import argparse

import numpy as np
import polars as pl

from avito.data import WORK_DIR, flat_list, part_files
from avito.metric import ndcg

KEYS = ["feed_id", "item_id"]
SHIFT = 2**32
HOUR = 3600


def z(col: str) -> pl.Expr:
    return (pl.col(col) - pl.col(col).mean().over("feed_id")) / (pl.col(col).std().over("feed_id") + 1e-9)


def count_between(keys: np.ndarray, item: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Number of sorted (item, ts) keys with ts in [lo, hi) for each query item."""
    return np.searchsorted(keys, item * SHIFT + hi, "left") - np.searchsorted(keys, item * SHIFT + lo, "left")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", nargs="+", required=True, help="run=weight")
    a = ap.parse_args()

    df = pl.concat([pl.read_parquet(f, columns=["feed_id", "user_id", "timestamp", "item_id", "target", "history__item_id"])
                    for f in part_files("val")])
    cv, co = flat_list(df["item_id"])
    hv, ho = flat_list(df["history__item_id"])
    item = cv.astype(np.int64)
    ts_c = np.repeat(df["timestamp"].to_numpy().astype(np.int64), np.diff(co))
    uid_c = np.repeat(df["user_id"].to_numpy(), np.diff(co))
    h_item = hv.astype(np.int64)
    ts_h = np.repeat(df["timestamp"].to_numpy().astype(np.int64), np.diff(ho))
    uid_h = np.repeat(df["user_id"].to_numpy(), np.diff(ho))
    print(f"{df.height} feeds, span {(ts_c.max() - ts_c.min()) / 86400:.1f} days", flush=True)

    hk = np.sort(h_item * SHIFT + ts_h)
    ck = np.sort(item * SHIFT + ts_c)
    t = ts_c
    far = np.full_like(t, 2**31)
    zero = np.zeros_like(t)
    feats: dict[str, np.ndarray] = {}
    for name, keys in (("hist", hk), ("cand", ck)):
        feats[f"{name}_past"] = count_between(keys, item, zero, t)
        feats[f"{name}_future"] = count_between(keys, item, t + 1, far)
        for h in (6, 24):
            feats[f"{name}_past{h}h"] = count_between(keys, item, t - h * HOUR, t)
            feats[f"{name}_future{h}h"] = count_between(keys, item, t + 1, t + h * HOUR)
    # the candidate in a later history of the same user: close to reading the label directly
    same = pl.DataFrame({"user": uid_h, "item": h_item, "ts": ts_h}).group_by("user", "item").agg(pl.col("ts").max().alias("ts_max"))
    cf = pl.DataFrame({"user": uid_c, "item": item, "t": t}).with_row_index("_i").join(same, on=["user", "item"], how="left").sort("_i")
    feats["same_user_future"] = ((cf["ts_max"] > cf["t"]).fill_null(False)).to_numpy().astype(np.float64)

    tgt = flat_list(df["target"])[0]
    out = pl.DataFrame({"feed_id": np.repeat(df["feed_id"].to_numpy(), np.diff(co)), "item_id": cv, "target": tgt}).with_columns(
        *[pl.Series(k, np.log1p(v.astype(np.float64))) for k, v in feats.items()])
    names = list(feats)
    print("share of feeds with same_user_future:", round(out.group_by("feed_id").agg(pl.col("same_user_future").max())["same_user_future"].gt(0).mean(), 4))

    weights = {k: float(v) for k, v in (x.split("=") for x in a.blend)}
    j = out
    for r in weights:
        j = j.join(pl.read_parquet(WORK_DIR.parent / "runs" / r / "oof_val.parquet").select(*KEYS, pl.col("score").alias(r)), on=KEYS)
    j = j.join(pl.read_parquet(WORK_DIR / "covis" / "val_all_w5.parquet").select(*KEYS, "cv_log", "pos_log"), on=KEYS)
    j = j.with_columns(*[z(c).alias(c) for c in [*weights, "cv_log", "pos_log", *names]])
    f, y = j["feed_id"].to_numpy(), j["target"].to_numpy()
    base = sum(w * j[r].to_numpy().astype(np.float64) for r, w in weights.items())
    base = base + 0.05 * j["cv_log"].to_numpy() + 0.05 * j["pos_log"].to_numpy()
    b0 = ndcg(f, base, y)
    print(f"blend {b0:.5f}", flush=True)
    noise = 1e-7 * np.random.default_rng(0).random(j.height)
    for c in names:
        x = j[c].to_numpy().astype(np.float64)
        res = {w: ndcg(f, base + w * x, y) for w in (0.02, 0.05, 0.1, 0.2, 0.4, 0.8)}
        w = max(res, key=res.get)
        print(f"{c:18s} single {ndcg(f, x + noise, y):.5f}  blend w={w}: {res[w]:.5f} ({res[w] - b0:+.5f})", flush=True)
    for label, group in (("past only", [c for c in names if "past" in c]), ("future only", [c for c in names if "future" in c])):
        best = (b0, None)
        s = base.copy()
        for c in group:  # greedy forward selection with the same small grid
            x = j[c].to_numpy().astype(np.float64)
            res = {w: ndcg(f, s + w * x, y) for w in (0.05, 0.1, 0.2, 0.4)}
            w = max(res, key=res.get)
            if res[w] > best[0] + 1e-4:
                s, best = s + w * x, (res[w], (c, w))
        print(f"greedy {label}: {best[0]:.5f} ({best[0] - b0:+.5f})", flush=True)


if __name__ == "__main__":
    main()
