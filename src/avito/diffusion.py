"""Resource diffusion on the user-item bipartite graph (Zhou et al., PNAS 2010: mass diffusion ProbS, heat conduction
HeatS and their hybrid), a collaborative signal that reaches much further than co-visitation (avito.covis, 4% of
candidates): the whole history of other users is the neighbourhood, not a window of 5 events.

Graph: users (the anonymous user 0 is left out) x items; an edge (u, i) when i is in a history of u. Every edge keeps
the time of the first feed whose history holds it: the event happened before that feed, so an edge with
first_ts < cutoff is past information at the cutoff. deg(u) = number of items of u, deg(i) = number of users of i.
For a target feed with history items h (weights w_h) and a candidate c:

    score_lam(c) = deg(c)^-lam * sum_u X[u, c] / deg(u) * sum_h X[u, h] * w_h / deg(h)^(1 - lam)

lam = 0 is mass diffusion (popular candidates win), 1 heat conduction (rare ones win), 0.5 the hybrid. Weightings:
"u" every distinct history item with weight 1, "d" the newest TOP events with DECAY^i. FEATS also has pop =
deg(c) / number of users. No labels are used.

Cutoffs: val <- all of train, test <- all of train + val; train: the feeds of day d see edges with
first_ts < start of day d - GAP_DAYS (val starts 3 days after the end of train, test 2 days after the end of val), so
a train feed never sees its own clicks (they enter histories only after the feed) or the future.

    python -m avito.diffusion --split val            # sources train
    python -m avito.diffusion --split test           # sources train val
    python -m avito.diffusion --split train          # per day, causal

Output: WORK/diffusion/<split>/<part file stem>.parquet, one row per feed in the order of the impressions part, list
columns FEATS aligned with the candidates (raw scores), plus WORK/covis/<split>_diffusion.parquet (val, test) with one
row per candidate for blending.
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

LAMS = {"ps": 0.0, "hy": 0.5}
FEATS = ["df_u_ps", "df_u_hy", "df_d_ps", "df_pop"]
TOP = 64
DECAY = 0.95
GAP_DAYS = 2
BUCKETS = 8
DAY = 86400
MSK = 3 * 3600


def edge_dir(sources: list[str]):
    return WORK_DIR / "diffusion" / ("edges_" + "_".join(sources))


def build_edges(sources: list[str]) -> None:
    """(user_id, item, first_ts) for every user-item pair of the source histories, in BUCKETS files by user_id."""
    out = edge_dir(sources)
    if (out / "DONE").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    files = [f for s in sources for f in part_files(s)]
    t0 = time.time()
    for k in range(BUCKETS):
        parts = []
        for f in files:
            d = pl.read_parquet(f, columns=["user_id", "timestamp", "history__item_id"]).filter(
                (pl.col("user_id") != 0) & (pl.col("user_id") % BUCKETS == k))
            e = d.explode("history__item_id").drop_nulls("history__item_id")
            parts.append(e.group_by("user_id", "history__item_id").agg(pl.col("timestamp").min()))
        e = pl.concat(parts).group_by("user_id", "history__item_id").agg(pl.col("timestamp").min()) \
            .rename({"history__item_id": "item", "timestamp": "first_ts"})
        e.write_parquet(out / f"b{k}.parquet")
        print(f"  edges bucket {k}: {e.height} edges, {time.time() - t0:.0f}s", flush=True)
    (out / "DONE").touch()


_EDGES: dict = {}


def load_edges(sources: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All edges as numpy arrays (user_id, item, first_ts), read once per process (~4 GB for train)."""
    key = tuple(sources)
    if key not in _EDGES:
        e = pl.read_parquet(edge_dir(sources) / "b*.parquet")
        _EDGES[key] = (e["user_id"].to_numpy(), e["item"].to_numpy(), e["first_ts"].to_numpy())
    return _EDGES[key]


def graph(sources: list[str], cutoff: int, universe: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray, int]:
    """X^T (universe items x users) of the edges with first_ts < cutoff, deg(i) over those users, 1/deg(u) and the
    number of users. deg(u) counts all items of u, inside the universe or not. Users are the user_ids with an edge
    before the cutoff, in increasing order."""
    U, I, T = load_edges(sources)
    m = T < cutoff
    Um = U[m]
    deg_full = np.bincount(Um)
    users = np.flatnonzero(deg_full)
    uidx = np.full(len(deg_full), -1, np.int64)
    uidx[users] = np.arange(len(users))
    lut = np.full(max(int(I.max()), int(universe.max())) + 1, -1, np.int32)
    lut[universe] = np.arange(len(universe), dtype=np.int32)
    it = lut[I[m]]
    keep = it >= 0
    u = uidx[Um[keep]]
    it = it[keep]
    del Um, lut, keep
    XT = sp.csr_matrix((np.ones(len(u), np.float32), (it, u)), shape=(len(universe), len(users)))
    deg_i = np.asarray(XT.sum(1)).ravel()
    return XT, deg_i, (1.0 / np.maximum(deg_full[users], 1)).astype(np.float32), len(users)


def _hist_weights(h: np.ndarray) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    q = np.unique(h)
    hu = (q, np.ones(len(q)))
    hh = h[:TOP]
    if not len(hh):
        return hu, (np.zeros(0, np.int64), np.zeros(0))
    q, inv = np.unique(hh, return_inverse=True)
    return hu, (q, np.bincount(inv, weights=DECAY ** np.arange(len(hh)), minlength=len(q)))


def _scores(XT, deg_i, inv_du, hists, cands, lams) -> dict[str, np.ndarray]:
    """Concatenated candidate scores of a batch of feeds for each lam."""
    b = len(cands)
    off = np.cumsum([0] + [len(c) for c in cands])
    if sum(len(h) for h, _ in hists) == 0:
        return {t: np.zeros(off[-1]) for t in lams}
    hb, hinv = np.unique(np.concatenate([h for h, _ in hists]), return_inverse=True)
    cb, cinv = np.unique(np.concatenate(cands), return_inverse=True)
    cols = np.concatenate([np.full(len(h), j) for j, (h, _) in enumerate(hists)])
    w = np.concatenate([x for _, x in hists]).astype(np.float64)
    XH = XT[hb]
    XC = XT[cb].multiply(inv_du[None, :]).tocsr()
    dh, dc = np.maximum(deg_i[hb[hinv]], 1.0), np.maximum(deg_i[cb[cinv]], 1.0)
    out = {}
    for t in lams:
        lam = LAMS[t]
        Wt = sp.csr_matrix((w / dh ** (1 - lam), (cols, hinv)), shape=(b, len(hb)))
        St = ((Wt @ XH).tocsr() @ XC.T).toarray()
        out[t] = St[np.repeat(np.arange(b), np.diff(off)), cinv] / dc ** lam
    return out


def score_feeds(XT, deg_i, inv_du, n_users, universe, c_flat, c_off, h_flat, h_off, feeds: np.ndarray,
                batch: int = 64) -> dict[str, list[np.ndarray]]:
    """FEATS of the candidates of the given feeds (indices into the offsets), one array per feed."""
    res = {k: [] for k in FEATS}
    t0 = time.time()
    for s in range(0, len(feeds), batch):
        fb = feeds[s:s + batch]
        cands = [np.searchsorted(universe, c_flat[c_off[j]:c_off[j + 1]]) for j in fb]
        hw = [_hist_weights(np.searchsorted(universe, h_flat[h_off[j]:h_off[j + 1]])) for j in fb]
        su = _scores(XT, deg_i, inv_du, [x[0] for x in hw], cands, ("ps", "hy"))
        sd = _scores(XT, deg_i, inv_du, [x[1] for x in hw], cands, ("ps",))
        off = np.cumsum([0] + [len(c) for c in cands])
        pop = deg_i[np.concatenate(cands)] / max(n_users, 1)  # the first train days have an empty graph
        for name, v in (("df_u_ps", su["ps"]), ("df_u_hy", su["hy"]), ("df_d_ps", sd["ps"]), ("df_pop", pop)):
            res[name] += [v[off[j]:off[j + 1]].astype(np.float32) for j in range(len(fb))]
        if (s // batch) % 500 == 0:
            done = (s + len(fb)) / len(feeds)
            print(f"    {s + len(fb)}/{len(feeds)} feeds, {time.time() - t0:.0f}s, eta {(time.time() - t0) / done * (1 - done):.0f}s", flush=True)
    return res


def load_split(split: str) -> dict:
    files = part_files(split)
    dfs = [pl.read_parquet(f, columns=["feed_id", "timestamp", "item_id", "history__item_id"]) for f in files]
    c_flat, c_off = flat_list(pl.concat([d["item_id"] for d in dfs]))
    h_flat, h_off = flat_list(pl.concat([d["history__item_id"] for d in dfs]))
    return dict(files=files, n=[d.height for d in dfs], feed_id=np.concatenate([d["feed_id"].to_numpy() for d in dfs]),
                ts=np.concatenate([d["timestamp"].to_numpy() for d in dfs]), c_flat=c_flat, c_off=c_off,
                h_flat=h_flat, h_off=h_off)


def run_group(S: dict, sources: list[str], cutoff: int, feeds: np.ndarray, out: dict[str, np.ndarray]) -> None:
    c = np.concatenate([S["c_flat"][S["c_off"][j]:S["c_off"][j + 1]] for j in feeds])
    h = np.concatenate([S["h_flat"][S["h_off"][j]:S["h_off"][j + 1]] for j in feeds])
    universe = np.unique(np.concatenate([c, h]))
    t0 = time.time()
    XT, deg_i, inv_du, nu = graph(sources, cutoff, universe)
    print(f"  graph: {nu} users, {XT.nnz} edges, universe {len(universe)}, {time.time() - t0:.0f}s", flush=True)
    res = score_feeds(XT, deg_i, inv_du, nu, universe, S["c_flat"], S["c_off"], S["h_flat"], S["h_off"], feeds)
    for k, v in res.items():
        for j, x in zip(feeds, v):
            out[k][S["c_off"][j]:S["c_off"][j + 1]] = x


def write(split: str, S: dict, out: dict[str, np.ndarray], name: str = "diffusion") -> None:
    d = WORK_DIR / name / split
    d.mkdir(parents=True, exist_ok=True)
    start = 0
    for f, n in zip(S["files"], S["n"]):
        o = S["c_off"][start:start + n + 1]
        cols = {k: pl.Series(k, np.split(out[k][o[0]:o[-1]], o[1:-1] - o[0]), dtype=pl.List(pl.Float32)) for k in FEATS}
        pl.DataFrame({"feed_id": S["feed_id"][start:start + n], **cols}).write_parquet(d / (f.name.split(".")[0] + ".parquet"))
        start += n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--fresh", action="store_true",
                    help="val/test: the split's own histories join the graph, each day sees the edges first seen before "
                         "the start of the day (earlier days of the split included); output under diffusion_fresh")
    a = ap.parse_args()
    t0 = time.time()
    sources = {"val": ["train"], "test": ["train", "val"], "train": ["train"]}[a.split]
    if a.fresh:
        if a.split == "train":
            raise SystemExit("--fresh is for val/test")
        sources = sources + [a.split]
    name = "diffusion_fresh" if a.fresh else "diffusion"
    build_edges(sources)
    print(f"edges ready, {time.time() - t0:.0f}s", flush=True)
    S = load_split(a.split)
    nc = len(S["c_flat"])
    out = {k: np.zeros(nc, np.float32) for k in FEATS}
    print(f"{a.split}: {len(S['feed_id'])} feeds, {nc} candidates, {time.time() - t0:.0f}s", flush=True)
    if a.split == "train" or a.fresh:
        day = (S["ts"] + MSK) // DAY
        for dd in np.unique(day):
            feeds = np.flatnonzero(day == dd)
            cutoff = int(dd * DAY - MSK - (0 if a.fresh else GAP_DAYS) * DAY)
            print(f"day {np.datetime64(int(dd), 'D')}: {len(feeds)} feeds, edges before {np.datetime64(cutoff, 's')} UTC", flush=True)
            run_group(S, sources, cutoff, feeds, out)
    else:
        run_group(S, sources, 2**31 - 1, np.arange(len(S["feed_id"])), out)
    write(a.split, S, out, name)
    print(f"sidecars written, {time.time() - t0:.0f}s", flush=True)
    if a.split in ("val", "test"):
        flat = pl.DataFrame({"feed_id": np.repeat(S["feed_id"], np.diff(S["c_off"])), "item_id": S["c_flat"], **out})
        flat.write_parquet(WORK_DIR / "covis" / f"{a.split}_{name}.parquet")
        print("non-zero share:", {k: round(float((flat[k] > 0).mean()), 3) for k in FEATS}, flush=True)
        if a.split == "val":
            tgt = pl.concat([pl.read_parquet(f, columns=["feed_id", "item_id", "target"]).explode("item_id", "target")
                             for f in part_files("val")])
            d = flat.join(tgt, on=["feed_id", "item_id"]).sort("feed_id", maintain_order=True)
            f, y = d["feed_id"].to_numpy(), d["target"].to_numpy()
            jit = 1e-9 * np.random.default_rng(0).random(d.height)
            for k in FEATS:
                print(f"single {k:8s} NDCG {ndcg(f, np.log1p(d[k].to_numpy() * 1e6) + jit, y):.5f}", flush=True)
    print(f"DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
