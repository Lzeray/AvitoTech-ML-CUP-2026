"""Resource diffusion on the user-item bipartite graph (Zhou et al., PNAS 2010: mass diffusion ProbS, heat conduction
HeatS and their hybrid), a collaborative signal that reaches much further than co-visitation (avito.covis, 4% of
candidates): the whole history of other users is the neighbourhood, not a window of 5 events.

Graph: users of the source splits (union of their history items; the anonymous user 0 is left out) x items.
For a target feed with history items h (weights w_h) and a candidate c:

    score_lam(c) = deg(c)^-lam * sum_u X[u, c] / deg(u) * sum_h X[u, h] * w_h / deg(h)^(1 - lam)

lam = 0 is mass diffusion (popular candidates win), 1 heat conduction (rare ones win), 0.5 the hybrid. Two weightings:
"u" every distinct history item with weight 1, "d" the newest TOP events with DECAY^i. Sources end before the target
split starts (val <- train, test <- train val): past interactions only, no labels.

    python -m avito.diffusion --split val --sources train
    python -m avito.diffusion --split test --sources train val
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "8")

import argparse
import time

import numpy as np
import polars as pl
import scipy.sparse as sp

from avito.data import WORK_DIR, flat_list, part_files
from avito.metric import ndcg

LAMS = {"ps": 0.0, "hy": 0.5, "hs": 1.0}
TOP = 64
DECAY = 0.95


def user_items(sources: list[str], universe: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unique (user, item in universe) pairs of the source histories as indices, and deg(u): the largest number of
    distinct items in one history of the user (the histories of one user overlap, the union is close to the largest)."""
    uni = pl.Series("item", universe)
    pairs, degs = [], []
    t0 = time.time()
    files = [f for s in sources for f in part_files(s)]
    for i, f in enumerate(files):
        d = pl.read_parquet(f, columns=["user_id", "history__item_id"]).filter(pl.col("user_id") != 0)
        degs.append(d.select("user_id", pl.col("history__item_id").list.n_unique().alias("deg")))
        e = d.explode("history__item_id").rename({"history__item_id": "item"}).filter(pl.col("item").is_in(uni))
        pairs.append(e.unique())
        if i % 64 == 0:
            print(f"  source part {i}/{len(files)}, {time.time() - t0:.0f}s", flush=True)
    p = pl.concat(pairs).unique()
    deg = pl.concat(degs).group_by("user_id").agg(pl.col("deg").max()).sort("user_id")
    users = deg["user_id"].to_numpy()
    u = np.searchsorted(users, p["user_id"].to_numpy())
    it = np.searchsorted(universe, p["item"].to_numpy())
    return u, it, np.maximum(deg["deg"].to_numpy().astype(np.float32), 1.0)


def feed_scores(XT: sp.csr_matrix, deg_i: np.ndarray, inv_du: np.ndarray, hists: list[tuple[np.ndarray, np.ndarray]],
                cands: list[np.ndarray]) -> dict[str, list[np.ndarray]]:
    """Scores of each feed's candidates for every lam. hists[j] = (history item indices, weights) of feed j."""
    b = len(cands)
    hb, hinv = np.unique(np.concatenate([h for h, _ in hists]), return_inverse=True)
    cb, cinv = np.unique(np.concatenate(cands), return_inverse=True)
    cols = np.concatenate([np.full(len(h), j) for j, (h, _) in enumerate(hists)])
    w = np.concatenate([x for _, x in hists]).astype(np.float64)
    XH = XT[hb]                                   # |hb| x users
    XC = XT[cb].multiply(inv_du[None, :]).tocsr()  # |cb| x users, 1/deg(u) folded in
    out = {}
    off = np.cumsum([0] + [len(c) for c in cands])
    for tag, lam in LAMS.items():
        Wt = sp.csr_matrix((w / deg_i[hb[hinv]] ** (1 - lam), (cols, hinv)), shape=(b, len(hb)))
        Rt = (Wt @ XH).tocsr()                     # b x users: resource that reached each user
        St = (Rt @ XC.T).toarray()                 # b x |cb|
        s = St[np.repeat(np.arange(b), np.diff(off)), cinv] / deg_i[cb[cinv]] ** lam
        out[tag] = [s[off[j]:off[j + 1]] for j in range(b)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--sources", nargs="+", default=["train"])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-feeds", type=int, default=0, help="first N feeds only (timing)")
    a = ap.parse_args()
    t0 = time.time()
    df = pl.concat([pl.read_parquet(f, columns=["feed_id", "item_id", "history__item_id"]) for f in part_files(a.split)])
    if a.max_feeds:
        df = df.head(a.max_feeds)
    cv, co = flat_list(df["item_id"])
    hv, ho = flat_list(df["history__item_id"])
    universe = np.unique(np.concatenate([cv, hv]))
    print(f"{a.split}: {df.height} feeds, universe {len(universe)} items, {time.time() - t0:.0f}s", flush=True)
    u, it, deg_u = user_items(a.sources, universe)
    nu, ni = len(deg_u), len(universe)
    XT = sp.csr_matrix((np.ones(len(u), np.float32), (it, u)), shape=(ni, nu))
    del u, it
    deg_i = np.maximum(np.asarray(XT.sum(1)).ravel(), 1.0)
    print(f"graph: {nu} users, {XT.nnz} edges, universe items with an edge {(np.diff(XT.indptr) > 0).mean():.3f}, "
          f"{time.time() - t0:.0f}s", flush=True)
    inv_du = (1.0 / deg_u).astype(np.float32)
    c_idx, h_idx = np.searchsorted(universe, cv), np.searchsorted(universe, hv)
    res = {f"df_{k}_{t}": [] for k in ("u", "d") for t in LAMS}
    t1 = time.time()
    for s in range(0, df.height, a.batch):
        e = min(s + a.batch, df.height)
        cands = [c_idx[co[j]:co[j + 1]] for j in range(s, e)]
        hu, hd = [], []
        for j in range(s, e):
            h = h_idx[ho[j]:ho[j + 1]]
            q = np.unique(h)
            hu.append((q, np.ones(len(q))))
            if len(h) == 0:
                hd.append((np.zeros(0, np.int64), np.zeros(0)))
                continue
            hh = h[:TOP]
            q, inv = np.unique(hh, return_inverse=True)
            hd.append((q, np.bincount(inv, weights=DECAY ** np.arange(len(hh)), minlength=len(q))))
        for k, hists in (("u", hu), ("d", hd)):
            if sum(len(h) for h, _ in hists) == 0:
                for t in LAMS:
                    res[f"df_{k}_{t}"] += [np.zeros(len(c)) for c in cands]
                continue
            for t, v in feed_scores(XT, deg_i, inv_du, hists, cands).items():
                res[f"df_{k}_{t}"] += v
        if (s // a.batch) % 20 == 0:
            done = e / df.height
            print(f"  {e}/{df.height} feeds, {time.time() - t1:.0f}s, eta {(time.time() - t1) / done * (1 - done):.0f}s", flush=True)
    feats = pl.DataFrame({"feed_id": np.repeat(df["feed_id"].to_numpy(), np.diff(co)), "item_id": cv,
                          **{k: np.concatenate(v).astype(np.float32) for k, v in res.items()}})
    path = WORK_DIR / "covis" / f"{a.split}_diffusion{'_head' + str(a.max_feeds) if a.max_feeds else ''}.parquet"
    feats.write_parquet(path)
    print(f"{path.name}, {time.time() - t0:.0f}s; non-zero share:",
          {k: round(float((feats[k] > 0).mean()), 3) for k in res}, flush=True)
    if a.split == "val":
        tgt = pl.concat([pl.read_parquet(f, columns=["feed_id", "item_id", "target"]).explode("item_id", "target")
                         for f in part_files("val")])
        d = feats.join(tgt, on=["feed_id", "item_id"]).sort("feed_id", maintain_order=True)
        f, y = d["feed_id"].to_numpy(), d["target"].to_numpy()
        jit = 1e-9 * np.random.default_rng(0).random(d.height)
        for k in res:
            print(f"single {k:8s} NDCG {ndcg(f, np.log1p(d[k].to_numpy() * 1e6) + jit, y):.5f}", flush=True)
    print(f"DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
