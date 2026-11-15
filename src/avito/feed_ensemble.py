"""Feed-aware (conditional) z-score ensemble: pick a model subset per feed bucket, with A/B stability check.

Buckets are built from target-free feed features (n_cands, hist_len, category counts, diffusion/itemstats coverage).
For each bucket, greedy forward selection on A-half val feeds; accept if it also improves B vs global blend, else
fallback to global. Can emit a submission.

    python -m avito.feed_ensemble --global-names $(cat greedy.txt) --max-steps 8 --save-as feed_cond
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from avito.data import WORK_DIR, part_files
from avito.metric import ndcg
from avito.splits import half_a
from avito.submission import save
from avito.greedy_blend import best_run, run_dirs, z_by_feed

KEYS = ["feed_id", "item_id"]


def load_feed_features(split: str) -> pl.DataFrame:
    imp_files = sorted((WORK_DIR.parent / "competition" / split / "impressions").glob("part-*.parquet"))
    diff_dir = WORK_DIR / "diffusion" / split
    item_dir = WORK_DIR / "itemstats" / split
    rows = []
    for f in imp_files:
        imp = pl.read_parquet(f, columns=["feed_id", "category_id", "history__item_id", "history__category_id"])
        base = imp.select(
            "feed_id",
            pl.col("category_id").list.len().cast(pl.Int32).alias("n_cands"),
            pl.col("history__item_id").list.len().cast(pl.Int32).alias("hist_len"),
            pl.col("category_id").list.n_unique().cast(pl.Int32).alias("n_cat"),
            pl.col("history__category_id").list.n_unique().cast(pl.Int32).alias("h_cat"),
        )
        diff_path = diff_dir / f.name
        if diff_path.exists():
            d = pl.read_parquet(diff_path, columns=["feed_id", "df_u_ps", "df_pop"])
            base = base.join(d.select(
                "feed_id",
                (pl.col("df_u_ps").list.eval((pl.element() > 0).cast(pl.Int32)).list.sum() / pl.col("df_u_ps").list.len().clip(1)).alias("diff_cov"),
                pl.col("df_u_ps").list.mean().alias("df_u_ps_mean"),
                pl.col("df_pop").list.mean().alias("df_pop_mean"),
            ), on="feed_id", how="left")
        else:
            base = base.with_columns(pl.lit(0.0).alias("diff_cov"), pl.lit(0.0).alias("df_u_ps_mean"), pl.lit(0.0).alias("df_pop_mean"))
        item_path = item_dir / f.name
        if item_path.exists():
            it = pl.read_parquet(item_path, columns=["feed_id", "ls_shows"])
            base = base.join(it.select(
                "feed_id",
                (pl.col("ls_shows").list.eval((pl.element() > 0).cast(pl.Int32)).list.sum() / pl.col("ls_shows").list.len().clip(1)).alias("ls_cov"),
                pl.col("ls_shows").list.mean().alias("ls_shows_mean"),
            ), on="feed_id", how="left")
        else:
            base = base.with_columns(pl.lit(0.0).alias("ls_cov"), pl.lit(0.0).alias("ls_shows_mean"))
        rows.append(base)
    return pl.concat(rows).unique(subset=["feed_id"]).sort("feed_id")


def qbucket(x: np.ndarray, q: int = 3) -> np.ndarray:
    # quantile buckets 0..q-1
    qs = np.quantile(x, np.linspace(0, 1, q + 1))
    qs[0] -= 1e9
    qs[-1] += 1e9
    # ensure increasing
    for i in range(1, len(qs)):
        if qs[i] <= qs[i - 1]:
            qs[i] = qs[i - 1] + 1e-9
    return np.clip(np.digitize(x, qs[1:-1]), 0, q - 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--global-names", nargs="*", default=None, help="global fallback blend (run names)")
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--buckets", type=int, default=3, help="quantile buckets per axis (combined into multi-axis key)")
    ap.add_argument("--save-as", default=None)
    ap.add_argument("--extra-runs", nargs="*", default=[])
    a = ap.parse_args()

    dirs = run_dirs(a.extra_runs)
    # pool
    pool = {}
    for d in dirs:
        if not d.exists():
            continue
        for name in os.listdir(d):
            if not (name.endswith("_ft2e5") or name.endswith("_ftsam")):
                continue
            br = best_run(name, dirs)
            if br and name not in pool:
                pool[name] = br
    first = next(iter(pool))
    df0 = pl.read_parquet(pool[first][0] / "oof_val.parquet").select(*KEYS, "target")
    fid = df0["feed_id"].to_numpy()
    y = df0["target"].to_numpy()
    fu = pl.concat([pl.read_parquet(p, columns=["feed_id", "user_id"]) for p in part_files("val")]).sort("feed_id")
    fids = fu["feed_id"].to_numpy()
    half = half_a(fu["user_id"].to_numpy()[np.searchsorted(fids, fid)])

    # load scores for a candidate set (top by val_all to keep memory reasonable)
    ranked = sorted([(n, p, v) for n, (p, v) in pool.items()], key=lambda x: -x[2])[:40]
    cand_names = [n for n, _, _ in ranked]
    scores = {}
    paths = {}
    for n in cand_names:
        p = pool[n][0]
        sc = pl.read_parquet(p / "oof_val.parquet").select(*KEYS, "score")
        m = df0.join(sc, on=KEYS, how="left")
        if m["score"].null_count():
            continue
        scores[n] = z_by_feed(m["score"].cast(pl.Float64).to_numpy(), fid)
        paths[n] = p
    cand_names = [n for n in cand_names if n in scores]
    print(f"loaded {len(cand_names)} models", flush=True)

    global_names = [n for n in (a.global_names or cand_names[:8]) if n in scores]
    gs = sum(scores[n] for n in global_names)
    g_all = float(ndcg(fid, gs, y))
    g_a = float(ndcg(fid[half], gs[half], y[half]))
    g_b = float(ndcg(fid[~half], gs[~half], y[~half]))
    print(f"global n={len(global_names)} all={g_all:.6f} A={g_a:.6f} B={g_b:.6f}", flush=True)

    ff = load_feed_features("val").join(df0.select("feed_id").unique(), on="feed_id", how="inner").sort("feed_id")
    # per-feed arrays aligned to unique feeds
    uf, inv = np.unique(fid, return_inverse=True)
    ff = ff.filter(pl.col("feed_id").is_in(uf.tolist())).sort("feed_id")
    fmap = {int(r[0]): r for r in ff.select("feed_id", "n_cands", "hist_len", "diff_cov", "ls_cov").iter_rows()}
    def getf(name):
        arr = np.array([fmap.get(int(f), (f, 0, 0, 0.0, 0.0))[{"feed_id":0,"n_cands":1,"hist_len":2,"diff_cov":3,"ls_cov":4}[name]] for f in uf], dtype=float)
        return arr
    b1 = qbucket(getf("hist_len"), a.buckets)
    b2 = qbucket(getf("diff_cov"), a.buckets)
    bkey = b1 * a.buckets + b2
    feed_b = bkey[inv]  # per-row bucket

    # per-feed ndcg contribution? easier: evaluate by mask of feeds in bucket
    def greedy_for(mask_rows, pool_names, steps):
        rem = list(pool_names)
        sel = []
        base = np.zeros(len(fid), dtype=np.float64)
        for _ in range(min(steps, len(rem))):
            bn, bv = None, -1e18
            for n in rem:
                s = base + scores[n]
                v = float(ndcg(fid[mask_rows], s[mask_rows], y[mask_rows]))
                if v > bv:
                    bv, bn = v, n
            sel.append(bn)
            base += scores[bn]
            rem.remove(bn)
        return sel

    final_s = gs.copy()
    improved = 0
    for bk in sorted(np.unique(bkey).tolist()):
        m_feed = bkey == bk
        m_rows = feed_b == bk
        mA = m_rows & half
        mB = m_rows & ~half
        if m_rows.sum() < 5000 or mA.sum() < 2000 or mB.sum() < 2000:
            continue
        sel = greedy_for(mA, cand_names, a.max_steps)
        bs = sum(scores[n] for n in sel)
        gb = float(ndcg(fid[m_rows], gs[m_rows], y[m_rows]))
        bb = float(ndcg(fid[m_rows], bs[m_rows], y[m_rows]))
        gbb = float(ndcg(fid[mB], gs[mB], y[mB]))
        bbb = float(ndcg(fid[mB], bs[mB], y[mB]))
        gba = float(ndcg(fid[mA], gs[mA], y[mA]))
        bba = float(ndcg(fid[mA], bs[mA], y[mA]))
        take = (bbb >= gbb - 1e-5) and (bba > gba)
        print(f"bucket {bk} rows={m_rows.sum()} all {gb:.5f}->{bb:.5f} A {gba:.5f}->{bba:.5f} B {gbb:.5f}->{bbb:.5f} take={take} sel={sel[:4]}", flush=True)
        if take:
            final_s[m_rows] = bs[m_rows]
            improved += 1
    f_all = float(ndcg(fid, final_s, y))
    f_a = float(ndcg(fid[half], final_s[half], y[half]))
    f_b = float(ndcg(fid[~half], final_s[~half], y[~half]))
    print(f"final buckets_improved={improved} all={f_all:.6f} A={f_a:.6f} B={f_b:.6f}", flush=True)

    if a.save_as and (f_all >= g_all or improved > 0):
        # build test
        # need feed features for test
        tf = load_feed_features("test")
        tuf = tf["feed_id"].to_numpy()
        tb1 = qbucket(tf["hist_len"].to_numpy().astype(float), a.buckets)
        tb2 = qbucket(tf["diff_cov"].to_numpy().astype(float), a.buckets)
        t_bkey = {int(f): int(tb1[i] * a.buckets + tb2[i]) for i, f in enumerate(tuf)}
        # recompute selections per bucket same way for consistency
        test_df = pl.read_parquet(pool[global_names[0]][0] / "pred_test.parquet").select(*KEYS)
        t_fid = test_df["feed_id"].to_numpy()
        # global test
        def tz(name):
            to = pl.read_parquet(paths[name] / "pred_test.parquet").select(*KEYS, "score")
            tm = test_df.join(to, on=KEYS, how="left")
            return z_by_feed(tm["score"].cast(pl.Float64).to_numpy(), t_fid)
        tglobal = sum(tz(n) for n in global_names)
        tout = tglobal.copy()
        # per bucket
        for bk in sorted(np.unique(bkey).tolist()):
            m_feed = bkey == bk
            m_rows = feed_b == bk
            mA = m_rows & half
            mB = m_rows & ~half
            if m_rows.sum() < 5000 or mA.sum() < 2000 or mB.sum() < 2000:
                continue
            sel = greedy_for(mA, cand_names, a.max_steps)
            bs = sum(scores[n] for n in sel)
            gbb = float(ndcg(fid[mB], gs[mB], y[mB]))
            bbb = float(ndcg(fid[mB], bs[mB], y[mB]))
            gba = float(ndcg(fid[mA], gs[mA], y[mA]))
            bba = float(ndcg(fid[mA], bs[mA], y[mA]))
            take = (bbb >= gbb - 1e-5) and (bba > gba)
            if take:
                tb = sum(tz(n) for n in sel)
                mtr = np.array([t_bkey.get(int(f), -1) == bk for f in t_fid])
                tout[mtr] = tb[mtr]
        out = test_df.with_columns(score=pl.Series(tout))
        save(out.select(*KEYS, "score"), a.save_as)


if __name__ == "__main__":
    main()
