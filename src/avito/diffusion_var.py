"""More members of the diffusion family of avito.diffusion, for screening as fine-tune-only inputs (val, test).

    score(c) = deg(c)^-lam * sum_u X[u, c] * deg(u)^-beta * sum_h X[u, h] / deg(h)^(1 - lam + eps)

avito.diffusion has (lam, beta, eps) = (0, 1, 0) ProbS and (0.5, 1, 0) hybrid. Here: heavy users count less
(beta = 2, as in the user-degree penalised resource allocation of link prediction) or more (beta = 0.5), rare history
items send more (eps = 0.5, preferential diffusion, Lü & Liu 2011), heat conduction (lam = 1) and the hybrid with the
heavy-user penalty. Every distinct history item has weight 1. Sources as in avito.diffusion: val <- train,
test <- train + val. No labels.

    python -m avito.diffusion_var --split val
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "8")

import argparse
import time

import numpy as np
import polars as pl
import scipy.sparse as sp

from avito.data import WORK_DIR, part_files
from avito.diffusion import graph, load_split
from avito.metric import ndcg

VARS = {"dv_b2": (0.0, 2.0, 0.0), "dv_b05": (0.0, 0.5, 0.0), "dv_e05": (0.0, 1.0, 0.5), "dv_hs": (1.0, 1.0, 0.0),
        "dv_hy_b2": (0.5, 2.0, 0.0)}


def scores(XT, deg_i, inv_du, hists, cands) -> dict[str, np.ndarray]:
    b = len(cands)
    off = np.cumsum([0] + [len(c) for c in cands])
    if sum(len(h) for h in hists) == 0:
        return {k: np.zeros(off[-1]) for k in VARS}
    hb, hinv = np.unique(np.concatenate(hists), return_inverse=True)
    cb, cinv = np.unique(np.concatenate(cands), return_inverse=True)
    cols = np.concatenate([np.full(len(h), j) for j, h in enumerate(hists)])
    XH = XT[hb]
    XC = {beta: XT[cb].multiply(inv_du[None, :] ** beta).tocsr() for beta in {v[1] for v in VARS.values()}}
    dh, dc = np.maximum(deg_i[hb[hinv]], 1.0), np.maximum(deg_i[cb[cinv]], 1.0)
    out = {}
    for k, (lam, beta, eps) in VARS.items():
        Wt = sp.csr_matrix((1.0 / dh ** (1 - lam + eps), (cols, hinv)), shape=(b, len(hb)))
        St = ((Wt @ XH).tocsr() @ XC[beta].T).toarray()
        out[k] = St[np.repeat(np.arange(b), np.diff(off)), cinv] / dc ** lam
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    t0 = time.time()
    sources = {"val": ["train"], "test": ["train", "val"]}[a.split]
    S = load_split(a.split)
    universe = np.unique(np.concatenate([S["c_flat"], S["h_flat"]]))
    XT, deg_i, inv_du, nu = graph(sources, 2**31 - 1, universe)
    inv_du = inv_du.astype(np.float64)
    print(f"graph: {nu} users, {XT.nnz} edges, universe {len(universe)}, {time.time() - t0:.0f}s", flush=True)
    nc = len(S["c_flat"])
    out = {k: np.zeros(nc, np.float32) for k in VARS}
    nf = len(S["feed_id"])
    for s in range(0, nf, 64):
        fb = np.arange(s, min(s + 64, nf))
        cands = [np.searchsorted(universe, S["c_flat"][S["c_off"][j]:S["c_off"][j + 1]]) for j in fb]
        hists = [np.unique(np.searchsorted(universe, S["h_flat"][S["h_off"][j]:S["h_off"][j + 1]])) for j in fb]
        sc = scores(XT, deg_i, inv_du, hists, cands)
        sl = slice(S["c_off"][fb[0]], S["c_off"][fb[-1] + 1])
        for k in VARS:
            out[k][sl] = sc[k]
        if (s // 64) % 50 == 0:
            print(f"    {s + len(fb)}/{nf} feeds, {time.time() - t0:.0f}s", flush=True)
    d = WORK_DIR / "diffvar" / a.split
    d.mkdir(parents=True, exist_ok=True)
    start = 0
    for f, n in zip(S["files"], S["n"]):
        o = S["c_off"][start:start + n + 1]
        cols = {k: pl.Series(k, np.split(out[k][o[0]:o[-1]], o[1:-1] - o[0]), dtype=pl.List(pl.Float32)) for k in VARS}
        pl.DataFrame({"feed_id": S["feed_id"][start:start + n], **cols}).write_parquet(d / (f.name.split(".")[0] + ".parquet"))
        start += n
    flat = pl.DataFrame({"feed_id": np.repeat(S["feed_id"], np.diff(S["c_off"])), "item_id": S["c_flat"], **out})
    flat.write_parquet(WORK_DIR / "covis" / f"{a.split}_diffvar.parquet")
    print("non-zero share:", {k: round(float((flat[k] > 0).mean()), 3) for k in VARS}, flush=True)
    if a.split == "val":
        tgt = pl.concat([pl.read_parquet(f, columns=["feed_id", "item_id", "target"]).explode("item_id", "target")
                         for f in part_files("val")])
        dd = flat.join(tgt, on=["feed_id", "item_id"]).sort("feed_id", maintain_order=True)
        fid, y = dd["feed_id"].to_numpy(), dd["target"].to_numpy()
        jit = 1e-9 * np.random.default_rng(0).random(dd.height)
        for k in VARS:
            x = dd[k].to_numpy().astype(np.float64)
            med = np.median(x[x > 0]) if (x > 0).any() else 1.0
            print(f"single {k:9s} NDCG {ndcg(fid, np.log1p(x / med) + jit, y):.5f}", flush=True)
    print(f"DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
