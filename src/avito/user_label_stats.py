"""The user's own exposure-normalised interest: shows, clicks and expected clicks of the user's past impressions in the
candidate's category and in its content cluster (first level of the residual k-means code, avito.semantic_ids).

The history holds what the user acted on, never what they scrolled past; past impressions hold both. The same-item
version (user_past, 1.7% of candidates) was weak; a category or a cluster covers far more candidates.

    uc_n, uc_c, uc_e, uc_ratio   category of the candidate
    uk_n, uk_c, uk_e, uk_ratio   content cluster (1024 clusters) of the candidate

ratio = (clicks + 1) / (expected + 1). Sources as in avito.diffusion: val <- train, test <- train + val (val
impressions are in random order: expected clicks = val click rate). Screened as fine-tune-only inputs first, so no
train version yet.

    python -m avito.user_label_stats --split val      # then test
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "6")

import argparse
import time

import numpy as np
import polars as pl

from avito.data import WORK_DIR, part_files
from avito.item_label_stats import position_ctr
from avito.metric import ndcg

FEATS_U = ["uc_n", "uc_c", "uc_e", "uc_ratio", "uk_n", "uk_c", "uk_e", "uk_ratio"]
CODEBOOK = "rq_2x1024"
K_PRIOR = 1.0


def cluster_rows(split: str) -> np.ndarray:
    """First-level cluster of every embedding row of the split (avito.code_diffusion cache), -1 without embedding."""
    d = WORK_DIR / "code_diffusion"
    path = next((x for x in (d / f"rows_{split}_{CODEBOOK}.npy", d / f"rows_{split}.npy") if x.exists()), None)
    if path is not None:  # rows_<split>.npy: the cache of avito.code_diffusion before the codebook got a suffix
        rows = np.load(path)
    else:
        import torch
        from avito import code_diffusion
        code_diffusion.CODEBOOK = CODEBOOK + ".pt"
        rows = code_diffusion.row_codes(split, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    return np.where(rows >= 0, rows // 1024, -1).astype(np.int32)


def frame(split: str, f, users: np.ndarray | None, cl: np.ndarray, extra: list[str]) -> pl.DataFrame:
    cols = ["user_id", "category_id", "item_id__embedding_idx"] + extra
    d = pl.read_parquet(f, columns=["feed_id"] + cols)
    if users is not None:
        d = d.filter(pl.col("user_id").is_in(users))
    d = d.explode([c for c in cols if c != "user_id"])
    e = d["item_id__embedding_idx"].to_numpy()
    k = np.where(e >= 0, cl[np.maximum(e, 0)], -1)
    return d.with_columns(pl.Series("k", k, dtype=pl.Int32), pl.col("category_id").cast(pl.Int16)).drop("item_id__embedding_idx")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    t0 = time.time()
    sources = {"val": ["train"], "test": ["train", "val"]}[a.split]
    files = part_files(a.split)
    users = np.unique(np.concatenate([pl.read_parquet(f, columns=["user_id"])["user_id"].to_numpy() for f in files]))
    ctr_pos = position_ctr()
    past = []
    for s in sources:
        cl = cluster_rows(s)
        val_ctr = None
        if s == "val":
            val_ctr = float(pl.concat([pl.read_parquet(f, columns=["target"]).explode("target") for f in part_files("val")])["target"].mean())
        for f in part_files(s):
            d = frame(s, f, users, cl, ["target"] + (["pos"] if s == "train" else []))
            if s == "train":
                exp = ctr_pos[np.clip(d["pos"].fill_null(299).to_numpy(), 0, 299)]
            else:
                exp = np.full(d.height, val_ctr)
            past.append(d.select("user_id", "category_id", "k", pl.col("target").cast(pl.Float32).alias("t"),
                                 pl.Series("e", exp.astype(np.float32))))
    past = pl.concat(past)
    print(f"past impressions of the split's users: {past.height}, users with any {past['user_id'].n_unique()}/{len(users)}, "
          f"{time.time() - t0:.0f}s", flush=True)
    by_cat = past.group_by("user_id", "category_id").agg(pl.len().cast(pl.Float32).alias("uc_n"), pl.col("t").sum().alias("uc_c"),
                                                         pl.col("e").sum().alias("uc_e"))
    by_k = past.filter(pl.col("k") >= 0).group_by("user_id", "k").agg(pl.len().cast(pl.Float32).alias("uk_n"),
                                                                       pl.col("t").sum().alias("uk_c"), pl.col("e").sum().alias("uk_e"))
    del past
    cl = cluster_rows(a.split)
    d_out = WORK_DIR / "userstats" / a.split
    d_out.mkdir(parents=True, exist_ok=True)
    flats = []
    for f in files:
        d = frame(a.split, f, None, cl, ["item_id"]).with_row_index("i")
        j = (d.join(by_cat, on=["user_id", "category_id"], how="left").join(by_k, on=["user_id", "k"], how="left")
             .sort("i").fill_null(0))
        j = j.with_columns(((pl.col("uc_c") + K_PRIOR) / (pl.col("uc_e") + K_PRIOR)).alias("uc_ratio"),
                           ((pl.col("uk_c") + K_PRIOR) / (pl.col("uk_e") + K_PRIOR)).alias("uk_ratio"))
        j = j.with_columns([pl.col(c).cast(pl.Float32) for c in FEATS_U])
        flats.append(j.select("feed_id", "item_id", *FEATS_U))
        g = j.group_by("feed_id", maintain_order=True).agg(*[pl.col(c) for c in FEATS_U])
        p = pl.read_parquet(f, columns=["feed_id"])
        assert (g["feed_id"] == p["feed_id"]).all()
        g.write_parquet(d_out / (f.name.split(".")[0] + ".parquet"))
    flat = pl.concat(flats)
    flat.write_parquet(WORK_DIR / "covis" / f"{a.split}_userstats.parquet")
    print("non-zero share:", {k: round(float((flat[k] > 0).mean()), 3) for k in ("uc_n", "uc_c", "uk_n", "uk_c")}, flush=True)
    if a.split == "val":
        t = pl.concat([pl.read_parquet(f, columns=["feed_id", "item_id", "target"]).explode("item_id", "target") for f in files])
        dd = flat.join(t, on=["feed_id", "item_id"]).sort("feed_id", maintain_order=True)
        fid, y = dd["feed_id"].to_numpy(), dd["target"].to_numpy()
        jit = 1e-9 * np.random.default_rng(0).random(dd.height)
        for k in FEATS_U:
            x = np.log1p(dd[k].to_numpy().astype(np.float64))
            print(f"single {k:9s} NDCG {ndcg(fid, x + jit, y):.5f}  reversed {ndcg(fid, -x + jit, y):.5f}", flush=True)
    print(f"DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
