"""Second generation of the causal collaborative features of avito.diffusion, from what worked on Avito data in
earlier cups: the spring AvitoTech ML Cup 2026 co-visitation (contact boost x2, item recency and trend in the ranker),
the Avito ML Cup 2025 winner (contacts weigh more in the item-item model), the 2024 runner-up (every statistic from
earlier days only). Per candidate:

  df_c_ps   mass diffusion in which edges and history events of target-like sources (0, 1, 3, 10: 76-86% of such
            events are target actions, docs/EDA.md) weigh 2 instead of 1;
  it_pop7   users whose history first got the candidate during the 7 days before the cutoff (fresh interest);
  it_trend  share of it_pop7 that came during the last 3 days;
  it_age    days from the first appearance of the candidate in any history to the cutoff (0 if never seen).

Edges keep first_ts (first feed whose history holds the pair) and first_tg (first feed whose history holds a
target-like event of the pair), so an edge and its boost are both past information at the cutoff. Cutoffs and the
sidecar layout are those of avito.diffusion, under WORK/diffusion2/<split>/.

    python -m avito.diffusion2 --split val     # then train, test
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
from avito.diffusion import BUCKETS, DAY, GAP_DAYS, MSK, _scores
from avito.metric import ndcg

TARGET_SRC = (0, 1, 3, 10)
FEATS2 = ["df_c_ps", "it_pop7", "it_trend", "it_age"]
NEVER = 2**31 - 1
BOOST = 2.0


def edge_dir(sources: list[str]):
    return WORK_DIR / "diffusion2" / ("edges_" + "_".join(sources))


def build_edges(sources: list[str]) -> None:
    out = edge_dir(sources)
    if (out / "DONE").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    files = [f for s in sources for f in part_files(s)]
    t0 = time.time()
    for k in range(BUCKETS):
        parts = []
        for f in files:
            d = pl.read_parquet(f, columns=["user_id", "timestamp", "history__item_id", "history__event_source"]).filter(
                (pl.col("user_id") != 0) & (pl.col("user_id") % BUCKETS == k))
            e = d.explode("history__item_id", "history__event_source").drop_nulls("history__item_id")
            e = e.with_columns(pl.when(pl.col("history__event_source").is_in(TARGET_SRC)).then(pl.col("timestamp"))
                               .otherwise(NEVER).alias("tg_ts"))
            parts.append(e.group_by("user_id", "history__item_id").agg(pl.col("timestamp").min(), pl.col("tg_ts").min()))
        e = pl.concat(parts).group_by("user_id", "history__item_id").agg(pl.col("timestamp").min(), pl.col("tg_ts").min()) \
            .rename({"history__item_id": "item", "timestamp": "first_ts", "tg_ts": "first_tg"})
        e.write_parquet(out / f"b{k}.parquet")
        print(f"  edges bucket {k}: {e.height} edges, {time.time() - t0:.0f}s", flush=True)
    (out / "DONE").touch()


_E: dict = {}


def load_edges(sources: list[str]) -> dict:
    """All edges as preallocated numpy arrays, filled bucket by bucket (no second full copy in polars), and the
    earliest first_ts of every item (dense over item_id)."""
    key = tuple(sources)
    if key not in _E:
        files = [edge_dir(sources) / f"b{k}.parquet" for k in range(BUCKETS)]
        n = sum(pl.scan_parquet(f).select(pl.len()).collect().item() for f in files)
        U, I = np.empty(n, np.int32), np.empty(n, np.int32)
        T, G = np.empty(n, np.int32), np.empty(n, np.int32)
        item_first = None
        r = 0
        for f in files:
            e = pl.read_parquet(f)
            m = e.height
            U[r:r + m], I[r:r + m] = e["user_id"].to_numpy(), e["item"].to_numpy()
            T[r:r + m], G[r:r + m] = e["first_ts"].to_numpy(), e["first_tg"].to_numpy()
            fm = e.group_by("item").agg(pl.col("first_ts").min())
            it, ts = fm["item"].to_numpy(), fm["first_ts"].to_numpy()
            if item_first is None or it.max() >= len(item_first):
                grown = np.full(int(it.max()) + 1 if item_first is None else max(len(item_first), int(it.max()) + 1), NEVER, np.int32)
                if item_first is not None:
                    grown[:len(item_first)] = item_first
                item_first = grown
            item_first[it] = np.minimum(item_first[it], ts)  # items are unique within a bucket's aggregate
            r += m
            del e, fm
        seen = np.flatnonzero(item_first < NEVER)
        _E[key] = dict(U=U, I=I, T=T, G=G, item=seen.astype(np.int32), item_first=item_first[seen])
    return _E[key]


def graph(sources: list[str], cutoff: int, universe: np.ndarray):
    """Boosted X^T over the universe, weighted deg(i), 1/weighted deg(u), and the item statistics at the cutoff."""
    E = load_edges(sources)
    m = E["T"] < cutoff
    w_all = np.where(E["G"][m] < cutoff, BOOST, 1.0).astype(np.float32)
    Um = E["U"][m]
    deg_u = np.bincount(Um, weights=w_all)
    users = np.flatnonzero(deg_u > 0)
    uidx = np.full(len(deg_u), -1, np.int64)
    uidx[users] = np.arange(len(users))
    lut = np.full(max(int(E["I"].max()), int(universe.max())) + 1, -1, np.int32)
    lut[universe] = np.arange(len(universe), dtype=np.int32)
    it = lut[E["I"][m]]
    keep = it >= 0
    XT = sp.csr_matrix((w_all[keep], (it[keep], uidx[Um[keep]])), shape=(len(universe), len(users)))
    deg_i = np.asarray(XT.sum(1)).ravel()
    # item statistics: fresh interest and age at the cutoff
    T = E["T"][m][keep]
    pop7 = np.bincount(it[keep][T >= cutoff - 7 * DAY], minlength=len(universe)).astype(np.float32)
    pop3 = np.bincount(it[keep][T >= cutoff - 3 * DAY], minlength=len(universe)).astype(np.float32)
    age = np.zeros(len(universe), np.float32)
    ii = lut[np.minimum(E["item"], len(lut) - 1)]
    ok = (E["item"] < len(lut)) & (ii >= 0) & (E["item_first"] < cutoff)
    age[ii[ok]] = (cutoff - E["item_first"][ok]) / DAY
    stats = dict(it_pop7=pop7, it_trend=np.where(pop7 > 0, pop3 / np.maximum(pop7, 1), 0).astype(np.float32), it_age=age)
    return XT, deg_i, (1.0 / np.maximum(deg_u[users], 1e-6)).astype(np.float32), stats


def load_split(split: str) -> dict:
    """Flat arrays of the split, part by part (only numpy pieces are kept, then joined once)."""
    files = part_files(split)
    fid, ts, n, cs, hs, ss, cl, hl = [], [], [], [], [], [], [], []
    for f in files:
        d = pl.read_parquet(f, columns=["feed_id", "timestamp", "item_id", "history__item_id", "history__event_source"])
        fid.append(d["feed_id"].to_numpy()); ts.append(d["timestamp"].to_numpy()); n.append(d.height)
        c, co = flat_list(d["item_id"]); h, ho = flat_list(d["history__item_id"]); e, _ = flat_list(d["history__event_source"])
        cs.append(c.astype(np.int32)); hs.append(h.astype(np.int32)); ss.append(np.isin(e, TARGET_SRC))
        cl.append(np.diff(co)); hl.append(np.diff(ho))
        del d
    c_off = np.concatenate([[0], np.cumsum(np.concatenate(cl))]).astype(np.int64)
    h_off = np.concatenate([[0], np.cumsum(np.concatenate(hl))]).astype(np.int64)
    return dict(files=files, n=n, feed_id=np.concatenate(fid), ts=np.concatenate(ts), c_flat=np.concatenate(cs),
                c_off=c_off, h_flat=np.concatenate(hs), h_off=h_off, tg=np.concatenate(ss))


def run_group(S: dict, sources: list[str], cutoff: int, feeds: np.ndarray, out: dict, batch: int = 64) -> None:
    c = np.concatenate([S["c_flat"][S["c_off"][j]:S["c_off"][j + 1]] for j in feeds])
    h = np.concatenate([S["h_flat"][S["h_off"][j]:S["h_off"][j + 1]] for j in feeds])
    universe = np.unique(np.concatenate([c, h]))
    t0 = time.time()
    XT, deg_i, inv_du, stats = graph(sources, cutoff, universe)
    print(f"  graph: {XT.shape[1]} users, {XT.nnz} edges, universe {len(universe)}, {time.time() - t0:.0f}s", flush=True)
    for s in range(0, len(feeds), batch):
        fb = feeds[s:s + batch]
        cands = [np.searchsorted(universe, S["c_flat"][S["c_off"][j]:S["c_off"][j + 1]]) for j in fb]
        hists = []
        for j in fb:
            hh = np.searchsorted(universe, S["h_flat"][S["h_off"][j]:S["h_off"][j + 1]])
            if not len(hh):
                hists.append((np.zeros(0, np.int64), np.zeros(0)))
                continue
            q, inv = np.unique(hh, return_inverse=True)
            tgq = np.zeros(len(q), bool)
            tgq[inv[S["tg"][S["h_off"][j]:S["h_off"][j + 1]]]] = True
            hists.append((q, np.where(tgq, BOOST, 1.0)))
        sc = _scores(XT, deg_i, inv_du, hists, cands, ("ps",))["ps"]
        off = np.cumsum([0] + [len(x) for x in cands])
        cc = np.concatenate(cands)
        for k, j in enumerate(fb):
            a, b = S["c_off"][j], S["c_off"][j + 1]
            out["df_c_ps"][a:b] = sc[off[k]:off[k + 1]]
            for name, v in stats.items():
                out[name][a:b] = v[cc[off[k]:off[k + 1]]]


def write(split: str, S: dict, out: dict) -> None:
    d = WORK_DIR / "diffusion2" / split
    d.mkdir(parents=True, exist_ok=True)
    start = 0
    for f, n in zip(S["files"], S["n"]):
        o = S["c_off"][start:start + n + 1]
        cols = {k: pl.Series(k, np.split(out[k][o[0]:o[-1]], o[1:-1] - o[0]), dtype=pl.List(pl.Float32)) for k in FEATS2}
        pl.DataFrame({"feed_id": S["feed_id"][start:start + n], **cols}).write_parquet(d / (f.name.split(".")[0] + ".parquet"))
        start += n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    t0 = time.time()
    sources = {"val": ["train"], "test": ["train", "val"], "train": ["train"]}[a.split]
    build_edges(sources)
    print(f"edges ready, {time.time() - t0:.0f}s", flush=True)
    S = load_split(a.split)
    out = {k: np.zeros(len(S["c_flat"]), np.float32) for k in FEATS2}
    print(f"{a.split}: {len(S['feed_id'])} feeds, {len(S['c_flat'])} candidates, {time.time() - t0:.0f}s", flush=True)
    if a.split == "train":
        day = (S["ts"] + MSK) // DAY
        for dd in np.unique(day):
            feeds = np.flatnonzero(day == dd)
            cutoff = int(dd * DAY - MSK - GAP_DAYS * DAY)
            print(f"day {np.datetime64(int(dd), 'D')}: {len(feeds)} feeds", flush=True)
            run_group(S, sources, cutoff, feeds, out)
    else:
        # val/test: the cutoff is the start of the split (edges are all earlier anyway)
        cutoff = int((S["ts"].min() + MSK) // DAY * DAY - MSK)
        run_group(S, sources, cutoff, np.arange(len(S["feed_id"])), out)
    write(a.split, S, out)
    print(f"sidecars written, {time.time() - t0:.0f}s", flush=True)
    if a.split in ("val", "test"):
        flat = pl.DataFrame({"feed_id": np.repeat(S["feed_id"], np.diff(S["c_off"])), "item_id": S["c_flat"], **out})
        flat.write_parquet(WORK_DIR / "covis" / f"{a.split}_diffusion2.parquet")
        print("non-zero share:", {k: round(float((flat[k] > 0).mean()), 3) for k in FEATS2}, flush=True)
        if a.split == "val":
            tgt = pl.concat([pl.read_parquet(f, columns=["feed_id", "item_id", "target"]).explode("item_id", "target")
                             for f in part_files("val")])
            d = flat.join(tgt, on=["feed_id", "item_id"]).sort("feed_id", maintain_order=True)
            f, y = d["feed_id"].to_numpy(), d["target"].to_numpy()
            jit = 1e-9 * np.random.default_rng(0).random(d.height)
            for k in FEATS2:
                x = d[k].to_numpy().astype(np.float64)
                print(f"single {k:9s} NDCG {ndcg(f, x + jit, y):.5f}  reversed {ndcg(f, -x + jit, y):.5f}", flush=True)
    print(f"DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
