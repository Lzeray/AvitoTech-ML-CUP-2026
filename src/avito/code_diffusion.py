"""Resource diffusion over semantic codes of items: avito.diffusion reaches only 21% of val candidates (an item-level
path from the feed's history through another user to the candidate); the other 79% get zero. Avito is full of
reposted and near-identical listings, and on the spring AvitoTech ML Cup 2026 data a bonus for a shared semantic code
was among the strongest co-visitation tweaks. Here every item is replaced by its residual k-means code of the content
embedding (avito.semantic_ids, 2 levels x 1024: up to 1M codes, ~80 train items per code), and the same mass
diffusion runs on the user x code graph:

    score(c) = sum_u X[u, code(c)] / deg(u) * sum_h X[u, code(h)] / deg(code(h))

Edges are those of avito.diffusion (user, item, first_ts), mapped to codes; the same causal cutoffs apply.
No labels are used.

    python -m avito.code_diffusion --split val      # then train, test

Output: WORK/code_diffusion/<split>/<part>.parquet sidecars with FEATS_C, plus WORK/covis/<split>_code_diffusion.parquet.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "6")

import argparse
import time

import numpy as np
import polars as pl
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from avito.data import WORK_DIR, flat_list, item_embeddings, part_files
from avito.diffusion import BUCKETS, DAY, GAP_DAYS, MSK, _scores, edge_dir, load_split
from avito.metric import ndcg

FEATS_C = ["dc_u_ps", "dc_pop"]
CODEBOOK = "rq_2x1024.pt"  # --codebook


def row_codes(split: str, dev) -> np.ndarray:
    """Code (c1 * K + c2) of every row of the split's embedding table; cached."""
    path = WORK_DIR / "code_diffusion" / f"rows_{split}_{CODEBOOK.split('.')[0]}.npy"
    if path.exists():
        return np.load(path)
    cent = torch.load(WORK_DIR / "semantic_ids" / CODEBOOK, map_location="cpu")["centroids"].float().to(dev)
    k = cent.shape[1]
    mm = item_embeddings(split)
    out = np.empty(len(mm), np.int32)
    c2 = (cent * cent).sum(-1)
    for s in range(0, len(mm), 1 << 18):
        x = F.normalize(torch.from_numpy(np.asarray(mm[s:s + (1 << 18)]).astype(np.float32)).to(dev), dim=-1)
        code = torch.zeros(len(x), dtype=torch.long, device=dev)
        r = x
        for lvl in range(cent.shape[0]):
            a = (c2[lvl][None, :] - 2 * r @ cent[lvl].T).argmin(-1)
            r = r - cent[lvl][a]
            code = code * k + a
        code[x.abs().sum(-1) == 0] = -1
        out[s:s + len(x)] = code.cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


def item_codes(split: str, rows: np.ndarray, n_items: int) -> np.ndarray:
    """Dense item_id -> code of the split (candidates and history events), -1 when unknown or without embedding."""
    out = np.full(n_items, -1, np.int32)
    for f in part_files(split):
        d = pl.read_parquet(f, columns=["item_id", "item_id__embedding_idx", "history__item_id", "history__item_id__embedding_idx"])
        for ic, ec in (("item_id", "item_id__embedding_idx"), ("history__item_id", "history__item_id__embedding_idx")):
            it, _ = flat_list(d[ic])
            ei, _ = flat_list(d[ec])
            ok = (ei >= 0) & (it < n_items)
            out[it[ok]] = rows[ei[ok]]
    return out


def code_edges(sources: list[str], code_of: np.ndarray) -> dict:
    """User-code edges with the first time, from the item edges of avito.diffusion."""
    parts = []
    for k in range(BUCKETS):
        e = pl.read_parquet(edge_dir(sources) / f"b{k}.parquet")
        it = e["item"].to_numpy()
        c = np.where(it < len(code_of), code_of[np.minimum(it, len(code_of) - 1)], -1)
        e = pl.DataFrame({"user_id": e["user_id"], "code": c, "first_ts": e["first_ts"]}).filter(pl.col("code") >= 0)
        parts.append(e.group_by("user_id", "code").agg(pl.col("first_ts").min()))
    e = pl.concat(parts)
    return dict(U=e["user_id"].to_numpy(), C=e["code"].to_numpy(), T=e["first_ts"].to_numpy())


def graph(E: dict, cutoff: int, universe: np.ndarray):
    m = E["T"] < cutoff
    Um = E["U"][m]
    deg_full = np.bincount(Um)
    users = np.flatnonzero(deg_full)
    uidx = np.full(len(deg_full), -1, np.int64)
    uidx[users] = np.arange(len(users))
    lut = np.full(max(int(E["C"].max()), int(universe.max())) + 1, -1, np.int32)
    lut[universe] = np.arange(len(universe), dtype=np.int32)
    ci = lut[E["C"][m]]
    keep = ci >= 0
    XT = sp.csr_matrix((np.ones(int(keep.sum()), np.float32), (ci[keep], uidx[Um[keep]])), shape=(len(universe), len(users)))
    return XT, np.asarray(XT.sum(1)).ravel(), (1.0 / np.maximum(deg_full[users], 1)).astype(np.float32), len(users)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--codebook", default=CODEBOOK)
    ap.add_argument("--coverage-only", action="store_true", help="only report how many candidates get a path")
    a = ap.parse_args()
    globals()["CODEBOOK"] = a.codebook
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sources = {"val": ["train"], "test": ["train", "val"], "train": ["train"]}[a.split]
    n_items = 1 << 27  # above every item_id (max 111.3M)
    code_of = np.full(n_items, -1, np.int32)
    for s in sources:
        c = item_codes(s, row_codes(s, dev), n_items)
        code_of = np.where(c >= 0, c, code_of)
    tgt = item_codes(a.split, row_codes(a.split, dev), n_items) if a.split not in sources else code_of
    print(f"codes: source items with a code {(code_of >= 0).sum()}, {time.time() - t0:.0f}s", flush=True)
    if a.coverage_only:
        S = load_split(a.split)
        dfe = pl.read_parquet(WORK_DIR / "covis" / f"{a.split}_diffusion.parquet").select("df_u_ps")["df_u_ps"].to_numpy()
        c = tgt[S["c_flat"]]
        # codes that some source user has: the item-level edges mapped to codes
        have = np.zeros(1, bool)
        codes_with_edges = []
        for k in range(BUCKETS):
            it = pl.read_parquet(edge_dir(sources) / f"b{k}.parquet", columns=["item"])["item"].to_numpy()
            codes_with_edges.append(np.unique(code_of[it[it < len(code_of)]]))
        cw = np.unique(np.concatenate(codes_with_edges))
        has_code_edge = np.isin(c, cw) & (c >= 0)
        has_item_edge = dfe > 0
        print(f"candidates: item-level diffusion {has_item_edge.mean():.3f}; code with edges {has_code_edge.mean():.3f}; "
              f"code with edges but no item diffusion {(has_code_edge & ~has_item_edge).mean():.3f}; "
              f"distinct candidate codes {len(np.unique(c[c >= 0]))} for {len(np.unique(S['c_flat']))} items", flush=True)
        return
    E = code_edges(sources, code_of)
    print(f"code edges {len(E['U'])}, {time.time() - t0:.0f}s", flush=True)
    S = load_split(a.split)
    cc = tgt[S["c_flat"]]
    hc = tgt[S["h_flat"]]
    out = {k: np.zeros(len(S["c_flat"]), np.float32) for k in FEATS_C}

    def run(feeds: np.ndarray, cutoff: int) -> None:
        c = np.concatenate([cc[S["c_off"][j]:S["c_off"][j + 1]] for j in feeds])
        h = np.concatenate([hc[S["h_off"][j]:S["h_off"][j + 1]] for j in feeds])
        universe = np.unique(np.concatenate([c[c >= 0], h[h >= 0], [0]]))
        XT, deg_i, inv_du, nu = graph(E, cutoff, universe)
        print(f"  graph {nu} users, {XT.nnz} edges, universe {len(universe)} codes, {time.time() - t0:.0f}s", flush=True)
        for s in range(0, len(feeds), 64):
            fb = feeds[s:s + 64]
            cands, hists, miss = [], [], []
            for j in fb:
                x = cc[S["c_off"][j]:S["c_off"][j + 1]]
                miss.append(x < 0)
                cands.append(np.searchsorted(universe, np.maximum(x, 0)))
                hh = hc[S["h_off"][j]:S["h_off"][j + 1]]
                q = np.unique(np.searchsorted(universe, hh[hh >= 0]))
                hists.append((q, np.ones(len(q))))
            sc = _scores(XT, deg_i, inv_du, hists, cands, ("ps",))["ps"]
            off = np.cumsum([0] + [len(x) for x in cands])
            for k, j in enumerate(fb):
                a_, b_ = S["c_off"][j], S["c_off"][j + 1]
                v = sc[off[k]:off[k + 1]].astype(np.float32)
                p = (deg_i[cands[k]] / max(nu, 1)).astype(np.float32)
                v[miss[k]] = 0
                p[miss[k]] = 0
                out["dc_u_ps"][a_:b_] = v
                out["dc_pop"][a_:b_] = p

    if a.split == "train":
        day = (S["ts"] + MSK) // DAY
        for dd in np.unique(day):
            feeds = np.flatnonzero(day == dd)
            print(f"day {np.datetime64(int(dd), 'D')}: {len(feeds)} feeds", flush=True)
            run(feeds, int(dd * DAY - MSK - GAP_DAYS * DAY))
    else:
        run(np.arange(len(S["feed_id"])), 2**31 - 1)
    d = WORK_DIR / "code_diffusion" / a.split
    d.mkdir(parents=True, exist_ok=True)
    start = 0
    for f, n in zip(S["files"], S["n"]):
        o = S["c_off"][start:start + n + 1]
        cols = {k: pl.Series(k, np.split(out[k][o[0]:o[-1]], o[1:-1] - o[0]), dtype=pl.List(pl.Float32)) for k in FEATS_C}
        pl.DataFrame({"feed_id": S["feed_id"][start:start + n], **cols}).write_parquet(d / (f.name.split(".")[0] + ".parquet"))
        start += n
    print(f"sidecars written, {time.time() - t0:.0f}s", flush=True)
    if a.split in ("val", "test"):
        flat = pl.DataFrame({"feed_id": np.repeat(S["feed_id"], np.diff(S["c_off"])), "item_id": S["c_flat"], **out})
        flat.write_parquet(WORK_DIR / "covis" / f"{a.split}_code_diffusion.parquet")
        print("non-zero share:", {k: round(float((flat[k] > 0).mean()), 3) for k in FEATS_C}, flush=True)
        if a.split == "val":
            t = pl.concat([pl.read_parquet(f, columns=["feed_id", "item_id", "target"]).explode("item_id", "target") for f in part_files("val")])
            dd_ = flat.join(t, on=["feed_id", "item_id"]).sort("feed_id", maintain_order=True)
            fid, y = dd_["feed_id"].to_numpy(), dd_["target"].to_numpy()
            jit = 1e-9 * np.random.default_rng(0).random(dd_.height)
            for k in FEATS_C:
                print(f"single {k:8s} NDCG {ndcg(fid, np.log1p(dd_[k].to_numpy() * 1e6) + jit, y):.5f}", flush=True)
    print(f"DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
