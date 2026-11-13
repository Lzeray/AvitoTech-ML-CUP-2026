"""Label diffusion: the click outcomes of graph neighbours on the candidate itself.

avito.diffusion sends a unit of resource from every history item of the feed to the users who have that item in
their history (ProbS first step, r_u = sum_h X[u,h] / deg(h)) and then on to the items in those users' histories.
Here the second step goes to the past IMPRESSIONS of those users instead: for a candidate c,

    ld_n(c) = sum_u r_u * shows(u, c)        how much of my neighbourhood was shown c
    ld_c(c) = sum_u r_u * clicks(u, c)       ... clicked it
    ld_e(c) = sum_u r_u * expected(u, c)     ... expected clicks at the positions it had (train: position CTR)

so ld_c / ld_e is a personalised click rate of the item among users similar to me by history; avito.item_label_stats
is its global, unpersonalised version. The feed's own user is left out of the sums; their own past shows and clicks of
the candidate are own_n and own_c.

Sources as in avito.diffusion: val <- train, test <- train + val (val impressions are in random order, their expected
clicks are the val click rate). No train version yet: the features are screened as fine-tune-only inputs
(cfg ft_feats) first.

    python -m avito.label_diffusion --split val      # then test
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "6")

import argparse
import json
import time

import numpy as np
import polars as pl
import scipy.sparse as sp

from avito.data import WORK_DIR, part_files
from avito.diffusion import BUCKETS, edge_dir, load_split
from avito.item_label_stats import position_ctr
from avito.metric import ndcg

FEATS_LD = ["ld_n", "ld_c", "ld_e", "ld_ratio", "own_n", "own_c"]
N_LUT = 1 << 27  # above every item_id (max 111.3M)


def lut_of(universe: np.ndarray) -> np.ndarray:
    lut = np.full(N_LUT, -1, np.int32)
    lut[universe] = np.arange(len(universe), dtype=np.int32)
    return lut


def hist_graph(sources: list[str], universe_h: np.ndarray, n_user: int) -> sp.csr_matrix:
    """X (universe history items x users) over all edges of the sources."""
    lut = lut_of(universe_h)
    us, hs = [], []
    for k in range(BUCKETS):
        e = pl.read_parquet(edge_dir(sources) / f"b{k}.parquet", columns=["user_id", "item"])
        idx = lut[e["item"].to_numpy()]
        ok = idx >= 0
        us.append(e["user_id"].to_numpy()[ok].astype(np.int32))
        hs.append(idx[ok])
    u, h = np.concatenate(us), np.concatenate(hs)
    return sp.csr_matrix((np.ones(len(u), np.float32), (h, u)), shape=(len(universe_h), n_user))


def impressions(sources: list[str], universe_c: np.ndarray, n_user: int) -> dict[str, sp.csr_matrix]:
    """shows, clicks and expected clicks (universe candidate items x users) of the sources' impressions."""
    lut = lut_of(universe_c)
    ctr_pos = position_ctr()
    val_ctr = None
    rows = []
    for split in sources:
        if split == "val":
            val_ctr = float(pl.concat([pl.read_parquet(f, columns=["target"]).explode("target")
                                       for f in part_files("val")])["target"].mean())
        for f in part_files(split):
            cols = ["user_id", "item_id", "target"] + (["pos"] if split == "train" else [])
            d = pl.read_parquet(f, columns=cols).explode([c for c in cols if c != "user_id"])
            idx = lut[d["item_id"].to_numpy()]
            ok = idx >= 0
            if split == "train":
                exp = ctr_pos[np.clip(d["pos"].fill_null(299).to_numpy(), 0, 299)].astype(np.float32)
            else:
                exp = np.full(d.height, val_ctr, np.float32)
            rows.append(pl.DataFrame({"u": d["user_id"].to_numpy()[ok], "c": idx[ok],
                                      "t": d["target"].to_numpy()[ok].astype(np.int16), "e": exp[ok]}))
    g = pl.concat(rows).group_by("u", "c").agg(pl.len().cast(pl.Float32).alias("n"), pl.col("t").sum().cast(pl.Float32),
                                               pl.col("e").sum())
    del rows
    u, c = g["u"].to_numpy(), g["c"].to_numpy()
    print(f"  impressions: {g.height} (user, item) pairs, clicks {int(g['t'].sum())}", flush=True)
    return {k: sp.csr_matrix((g[col].to_numpy(), (c, u)), shape=(len(universe_c), n_user))
            for k, col in (("n", "n"), ("c", "t"), ("e", "e"))}


def score(S: dict, XH: sp.csr_matrix, IC: dict[str, sp.csr_matrix], universe_h, universe_c, user, batch: int = 64):
    deg_h = np.maximum(np.diff(XH.indptr), 1).astype(np.float64)
    n = len(S["c_flat"])
    out = {k: np.zeros(n, np.float32) for k in ("ld_n", "ld_c", "ld_e", "own_n", "own_c")}
    t0 = time.time()
    nf = len(S["feed_id"])
    for s in range(0, nf, batch):
        fb = np.arange(s, min(s + batch, nf))
        hists = [np.unique(np.searchsorted(universe_h, S["h_flat"][S["h_off"][j]:S["h_off"][j + 1]])) for j in fb]
        cands = [np.searchsorted(universe_c, S["c_flat"][S["c_off"][j]:S["c_off"][j + 1]]) for j in fb]
        b = len(fb)
        lens = np.array([len(x) for x in cands])
        rows = np.repeat(np.arange(b), lens)
        me = user[fb]
        me_rep = np.repeat(me, lens)
        cb, cinv = np.unique(np.concatenate(cands), return_inverse=True)
        sl = slice(S["c_off"][fb[0]], S["c_off"][fb[-1] + 1])
        ICb = {k: IC[k][cb] for k in ("n", "c", "e")}
        own = {k: np.asarray(ICb[k][cinv, me_rep]).ravel() for k in ("n", "c", "e")}
        out["own_n"][sl], out["own_c"][sl] = own["n"], own["c"]
        if sum(len(h) for h in hists):
            hb, hinv = np.unique(np.concatenate(hists), return_inverse=True)
            cols = np.concatenate([np.full(len(h), j) for j, h in enumerate(hists)])
            Wt = sp.csr_matrix((1.0 / deg_h[hb[hinv]], (cols, hinv)), shape=(b, len(hb)))
            R = (Wt @ XH[hb]).tocsr()
            r_me = np.asarray(R[np.arange(b), me]).ravel()[rows]
            for k in ("n", "c", "e"):
                St = (R @ ICb[k].T).toarray()
                out["ld_" + k][sl] = St[rows, cinv] - r_me * own[k]  # without the feed's own user
        if (s // batch) % 50 == 0:
            done = (s + b) / nf
            print(f"    {s + b}/{nf} feeds, {time.time() - t0:.0f}s, eta {(time.time() - t0) / done * (1 - done):.0f}s", flush=True)
    for k in ("ld_n", "ld_c", "ld_e"):
        np.maximum(out[k], 0, out=out[k])  # float rounding of the own-user subtraction
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    t0 = time.time()
    sources = {"val": ["train"], "test": ["train", "val"]}[a.split]
    S = load_split(a.split)
    user = np.concatenate([pl.read_parquet(f, columns=["user_id"])["user_id"].to_numpy() for f in S["files"]])
    n_user = int(user.max()) + 1
    for s in sources:
        for f in part_files(s):
            n_user = max(n_user, int(pl.read_parquet(f, columns=["user_id"])["user_id"].max()) + 1)
    universe_h = np.unique(S["h_flat"])
    universe_c = np.unique(S["c_flat"])
    XH = hist_graph(sources, universe_h, n_user)
    print(f"history graph: {XH.nnz} edges on {len(universe_h)} history items, {time.time() - t0:.0f}s", flush=True)
    IC = impressions(sources, universe_c, n_user)
    print(f"impression graph built, {time.time() - t0:.0f}s", flush=True)
    out = score(S, XH, IC, universe_h, universe_c, user)
    del XH, IC
    prior_path = WORK_DIR / "labeldiff" / "prior.json"
    prior_path.parent.mkdir(parents=True, exist_ok=True)
    if a.split == "val":
        e = out["ld_e"]
        prior = {"a": float(np.median(e[e > 0])) if (e > 0).any() else 1.0}
        prior_path.write_text(json.dumps(prior))
    prior = json.loads(prior_path.read_text())
    out["ld_ratio"] = ((out["ld_c"] + prior["a"]) / (out["ld_e"] + prior["a"])).astype(np.float32)
    print("non-zero share:", {k: round(float((out[k] > 0).mean()), 3) for k in FEATS_LD if k != "ld_ratio"},
          "medians of non-zero:", {k: float(np.median(out[k][out[k] > 0])) if (out[k] > 0).any() else 0 for k in FEATS_LD},
          flush=True)
    d = WORK_DIR / "labeldiff" / a.split
    d.mkdir(parents=True, exist_ok=True)
    start = 0
    for f, n in zip(S["files"], S["n"]):
        o = S["c_off"][start:start + n + 1]
        cols = {k: pl.Series(k, np.split(out[k][o[0]:o[-1]], o[1:-1] - o[0]), dtype=pl.List(pl.Float32)) for k in FEATS_LD}
        pl.DataFrame({"feed_id": S["feed_id"][start:start + n], **cols}).write_parquet(d / (f.name.split(".")[0] + ".parquet"))
        start += n
    flat = pl.DataFrame({"feed_id": np.repeat(S["feed_id"], np.diff(S["c_off"])), "item_id": S["c_flat"], **out})
    flat.write_parquet(WORK_DIR / "covis" / f"{a.split}_labeldiff.parquet")
    print(f"sidecars written, {time.time() - t0:.0f}s", flush=True)
    if a.split == "val":
        t = pl.concat([pl.read_parquet(f, columns=["feed_id", "item_id", "target"]).explode("item_id", "target")
                       for f in part_files("val")])
        dd = flat.join(t, on=["feed_id", "item_id"]).sort("feed_id", maintain_order=True)
        fid, y = dd["feed_id"].to_numpy(), dd["target"].to_numpy()
        jit = 1e-9 * np.random.default_rng(0).random(dd.height)
        for k in FEATS_LD:
            x = dd[k].to_numpy().astype(np.float64)
            sc = np.log1p(x / max(np.median(x[x > 0]) if (x > 0).any() else 1.0, 1e-12))
            print(f"single {k:9s} NDCG {ndcg(fid, sc + jit, y):.5f}  reversed {ndcg(fid, -sc + jit, y):.5f}", flush=True)
    print(f"DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
