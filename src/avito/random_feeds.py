"""Find the randomized feeds hidden in train (organizers: train has randomized impressions too, without a flag).

In a prod feed the order follows the prod ranker, so position is correlated with relevance; in a randomized feed it is
not. A proxy of the prod order (LightGBM: within-feed position rank from the v1 features) is fit on a sample of feeds;
each feed is scored by a proxy that did not see it (parity of feed_id), and per feed we take
r = corr(position rank, proxy). For a randomized feed r is pure noise, z = r * sqrt(n - 1) ~ N(0, 1) (checked with
positions shuffled inside the feed, `z0`). A two-component mixture per feed-length bucket (null N(0, 1) fixed, prod
component Gaussian, fit by EM) gives p_random.

Check on 2026-11-07: train feeds with the least prod-like order have the click rate of val (0.0115 vs 0.0113 in feeds of
60+ candidates; train overall 0.0147) and a flat click curve over positions (2.4x top/bottom vs 6.5x).

    python -m avito.random_feeds

Output: WORK_DIR/random_feeds/train.parquet (feed_id, n, npos, r, z, z0, p_random).
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "6")

import argparse
import json

import lightgbm as lgb
import numpy as np
import polars as pl

from avito.data import WORK_DIR

DROP = ("feed_id", "item_id", "user_id", "timestamp", "target", "pos", "category_id")
BUCKETS = [10, 20, 40, 70, 120, 200, 301]


def matrix(d: pl.DataFrame, feats: list[str]) -> np.ndarray:
    zf = lambda c: ((pl.col(c) - pl.col(c).mean().over("feed_id")) / (pl.col(c).std().over("feed_id") + 1e-6)).fill_nan(0)
    return np.hstack([d.select(feats).to_numpy().astype(np.float32),
                      d.select([zf(c).alias("z" + c) for c in feats]).to_numpy().astype(np.float32),
                      d.select(pl.col("category_id").cast(pl.Float32)).to_numpy()])


def load(f, feats: list[str]) -> pl.DataFrame:
    d = pl.read_parquet(f, columns=["feed_id", "pos", "target", "category_id"] + feats)
    d = d.filter(pl.len().over("feed_id") >= BUCKETS[0]).sort("feed_id", maintain_order=True)
    return d.with_columns(rp=pl.col("pos").rank("average").over("feed_id") / pl.len().over("feed_id"))


def em_null_mixture(z: np.ndarray, iters: int = 200) -> tuple[np.ndarray, dict]:
    """z ~ f N(0,1) + (1-f) N(mu, s^2); returns P(null | z) and the fitted parameters."""
    f, mu, s = 0.2, float(np.mean(z)) + 0.5, float(np.std(z))
    for _ in range(iters):
        a = f * np.exp(-0.5 * z ** 2)
        b = (1 - f) / s * np.exp(-0.5 * ((z - mu) / s) ** 2)
        p = a / (a + b + 1e-300)
        f = float(p.mean())
        w = 1 - p
        mu = float((w * z).sum() / w.sum())
        s = float(np.sqrt((w * (z - mu) ** 2).sum() / w.sum()))
    return p, {"f_random": f, "mu_prod": mu, "sd_prod": s}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-every", type=int, default=8, help="fit the proxy on every k-th train file")
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    files = sorted((WORK_DIR / "features_v1" / "train").glob("*.parquet"))
    feats = [c for c in pl.read_parquet_schema(files[0]) if c not in DROP]

    d = pl.concat([load(f, feats) for f in files[::a.sample_every]])
    x, y, par = matrix(d, feats), d["rp"].to_numpy(), d["feed_id"].to_numpy() % 2
    params = {"objective": "regression", "learning_rate": 0.1, "num_leaves": 127, "min_data_in_leaf": 200,
              "feature_fraction": 0.8, "num_threads": 6, "verbose": -1, "seed": a.seed}
    proxy = [lgb.train(params, lgb.Dataset(x[par == k], y[par == k]), a.rounds) for k in (0, 1)]
    del d, x, y, par
    print("proxies fit", flush=True)

    rng = np.random.default_rng(a.seed)
    out = []
    for i, f in enumerate(files):
        d = load(f, feats)
        x = matrix(d, feats)
        par = d["feed_id"].to_numpy() % 2
        p = np.where(par == 0, proxy[1].predict(x), proxy[0].predict(x))  # never the proxy that saw the feed
        fid, rp = d["feed_id"].to_numpy(), d["rp"].to_numpy()
        starts = np.r_[0, np.flatnonzero(fid[1:] != fid[:-1]) + 1, len(fid)]
        rs = rp.copy()
        for s0, s1 in zip(starts[:-1], starts[1:]):
            rs[s0:s1] = rng.permutation(rs[s0:s1])
        t = pl.DataFrame({"feed_id": fid, "y": rp, "ys": rs, "p": p, "target": d["target"].to_numpy()})
        out.append(t.group_by("feed_id", maintain_order=True).agg(
            pl.len().alias("n"), pl.col("target").sum().alias("npos"), pl.corr("y", "p").alias("r"), pl.corr("ys", "p").alias("r0")))
        if i % 12 == 0:
            print(f"scored {i + 1}/{len(files)}", flush=True)
    fe = pl.concat(out).with_columns(pl.col("r").fill_nan(0), pl.col("r0").fill_nan(0))
    fe = fe.with_columns(z=pl.col("r") * (pl.col("n") - 1).sqrt(), z0=pl.col("r0") * (pl.col("n") - 1).sqrt())

    p_rand = np.zeros(fe.height)
    fits = {}
    n = fe["n"].to_numpy()
    for lo, hi in zip(BUCKETS[:-1], BUCKETS[1:]):
        m = (n >= lo) & (n < hi)
        z, z0 = fe["z"].to_numpy()[m], fe["z0"].to_numpy()[m]
        p_rand[m], fit = em_null_mixture(z)
        fit.update(feeds=int(m.sum()), null_sd=float(z0.std()), null_mean=float(z0.mean()),
                   ctr_hi=float((fe["npos"].to_numpy()[m] / n[m])[p_rand[m] > .8].mean()) if (p_rand[m] > .8).any() else None,
                   n_hi=int((p_rand[m] > .8).sum()))
        fits[f"{lo}-{hi}"] = fit
        print(f"n [{lo},{hi}): " + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in fit.items()}), flush=True)
    fe = fe.with_columns(p_random=pl.Series(p_rand.astype(np.float32)))
    path = WORK_DIR / "random_feeds" / "train.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    fe.write_parquet(path)
    (path.parent / "fit.json").write_text(json.dumps({"args": vars(a), "buckets": fits}, indent=2))
    print(f"feeds {fe.height}, expected random {p_rand.sum():.0f}, p>0.8: {(p_rand > .8).sum()}, p>0.5: {(p_rand > .5).sum()} -> {path}",
          flush=True)


if __name__ == "__main__":
    main()
