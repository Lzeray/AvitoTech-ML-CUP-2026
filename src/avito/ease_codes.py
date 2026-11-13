"""EASE (Steck, "Embarrassingly Shallow Autoencoders", WWW 2019) over content clusters of items.

The 1st place of the 2025 Avito recsys cup used linear autoencoders (EASE / RDLAE). On items they do not fit this data:
94M items have a history edge in train, 3.5 users per item on average, and the 100k most popular items hold only 2.6%
of the val candidates. Over the residual k-means codes of the content embedding (avito.semantic_ids, rq_2x1024) the
catalogue is dense enough: level 1 has 1024 clusters, the two-level code up to 1M, of which the K most frequent are
kept. EASE learns which clusters go together in user histories (complements as well as look-alikes):

    G = X^T X (users x codes, binary),  P = (G + lam I)^-1,  B = -P / diag(P),  diag(B) = 0
    score(c) = sum over the distinct history codes h of B[h, code(c)]

Sources as in avito.diffusion: val <- train, test <- train + val. No labels. Screened as fine-tune-only inputs.

    python -m avito.ease_codes --split val
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "6")

import argparse
import time

import numpy as np
import polars as pl
import torch

from avito.code_diffusion import code_edges, item_codes
from avito.data import WORK_DIR, flat_list, part_files
from avito.diffusion import load_split
from avito.metric import ndcg

N_ITEMS = 1 << 27  # above every item_id (max 111.3M)
LAMS = (50.0, 500.0, 5000.0)


def rows(split: str, level: int) -> np.ndarray:
    """Code of every embedding row of the split: level 1 (cluster) or 2 (c1 * 1024 + c2); -1 without embedding."""
    r = np.load(WORK_DIR / "code_diffusion" / f"rows_{split}.npy").astype(np.int64)
    return np.where(r >= 0, r // 1024 if level == 1 else r, -1).astype(np.int32)


def gram(U: np.ndarray, C: np.ndarray, k: int, dev, chunk: int = 4096) -> torch.Tensor:
    """X^T X of the binary users x codes matrix given by the (user, code index) pairs, on the GPU in user chunks."""
    uu, ui = np.unique(U, return_inverse=True)
    o = np.argsort(ui, kind="stable")
    ui, ci = ui[o], C[o]
    G = torch.zeros(k, k, device=dev)
    starts = np.searchsorted(ui, np.arange(0, len(uu) + chunk, chunk))
    for a, b in zip(starts[:-1], starts[1:]):
        if a == b:
            continue
        r = torch.from_numpy(ui[a:b] - ui[a]).to(dev)
        X = torch.zeros(int(ui[b - 1] - ui[a]) + 1, k, device=dev)
        X[r, torch.from_numpy(ci[a:b].astype(np.int64)).to(dev)] = 1.0
        G.addmm_(X.T, X)
    return G


def ease(G: torch.Tensor, lam: float) -> torch.Tensor:
    A = G.clone()
    A.diagonal().add_(lam)
    L = torch.linalg.cholesky(A)
    del A
    P = torch.cholesky_inverse(L)
    del L
    B = -P / P.diagonal()[None, :]
    B.fill_diagonal_(0.0)
    return B


def score(B: torch.Tensor, lut: np.ndarray, hc: np.ndarray, h_off: np.ndarray, cc: np.ndarray, c_off: np.ndarray, dev,
          batch: int = 256) -> np.ndarray:
    k = B.shape[0]
    out = np.zeros(len(cc), np.float32)
    nf = len(h_off) - 1
    for s in range(0, nf, batch):
        e = min(s + batch, nf)
        H = torch.zeros(e - s, k, device=dev)
        rr, cols = [], []
        for j in range(s, e):
            x = lut[hc[h_off[j]:h_off[j + 1]]]
            x = np.unique(x[x >= 0])
            rr.append(np.full(len(x), j - s))
            cols.append(x)
        if sum(len(x) for x in cols):
            H[torch.from_numpy(np.concatenate(rr)).to(dev), torch.from_numpy(np.concatenate(cols).astype(np.int64)).to(dev)] = 1.0
        S = (H @ B).cpu().numpy()
        for j in range(s, e):
            x = lut[cc[c_off[j]:c_off[j + 1]]]
            v = np.where(x >= 0, S[j - s, np.maximum(x, 0)], 0.0)
            out[c_off[j]:c_off[j + 1]] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--k", type=int, default=20000, help="two-level codes kept (most users first)")
    a = ap.parse_args()
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True  # 0/1 inputs are exact in tf32, sums accumulate in fp32
    dev = torch.device("cuda")
    sources = {"val": ["train"], "test": ["train", "val"]}[a.split]
    S = load_split(a.split)
    files = S["files"]
    ec, _ = flat_list(pl.concat([pl.read_parquet(f, columns=["item_id__embedding_idx"])["item_id__embedding_idx"] for f in files]))
    eh, _ = flat_list(pl.concat([pl.read_parquet(f, columns=["history__item_id__embedding_idx"])["history__item_id__embedding_idx"] for f in files]))
    t = (pl.concat([pl.read_parquet(f, columns=["target"]).explode("target") for f in files])["target"].to_numpy()
         if a.split == "val" else None)
    out = {}
    code2_of = np.full(N_ITEMS, -1, np.int32)  # item_id -> two-level code, read once
    for s in sources:
        c = item_codes(s, rows(s, 2), N_ITEMS)
        code2_of = np.where(c >= 0, c, code2_of)
        del c
    print(f"item codes ready, {time.time() - t0:.0f}s", flush=True)
    for level, k in ((1, 1024), (2, a.k)):
        code_of = np.where(code2_of >= 0, code2_of // 1024, -1).astype(np.int32) if level == 1 else code2_of
        r_split = rows(a.split, level)
        cc = np.where(ec >= 0, r_split[np.maximum(ec, 0)], -1)
        hc = np.where(eh >= 0, r_split[np.maximum(eh, 0)], -1)
        E = code_edges(sources, code_of)
        del code_of
        U, C = E["U"], E["C"].astype(np.int64)
        del E
        cnt = np.bincount(C)
        vocab = np.argsort(-cnt)[:k]
        vocab = vocab[cnt[vocab] > 0]
        k = len(vocab)
        lut = np.full(max(len(cnt), int(cc.max()) + 1, int(hc.max()) + 1), -1, np.int64)
        lut[vocab] = np.arange(k)
        m = lut[C] >= 0
        print(f"level {level}: {len(U)} user-code edges, vocabulary {k} codes (min users {cnt[vocab[-1]]}), edges kept "
              f"{m.mean():.3f}; candidates in vocabulary {np.mean((cc >= 0) & (lut[np.maximum(cc, 0)] >= 0)):.3f}, "
              f"{time.time() - t0:.0f}s", flush=True)
        G = gram(U[m], lut[C[m]], k, dev)
        del U, C, m
        print(f"  gram done, mean diagonal {float(G.diagonal().mean()):.1f}, {time.time() - t0:.0f}s", flush=True)
        for lam in LAMS:
            B = ease(G, lam * (1 if level == 2 else 100))
            v = score(B, lut, hc, S["h_off"], cc, S["c_off"], dev)
            del B
            name = f"ease{level}_{int(lam)}"
            out[name] = v
            msg = ""
            if t is not None:
                jit = 1e-9 * np.random.default_rng(0).random(len(v))
                fid = np.repeat(S["feed_id"], np.diff(S["c_off"]))
                msg = f"single NDCG {ndcg(fid, v + jit, t):.5f}"
            print(f"  {name}: non-zero {(v != 0).mean():.3f} {msg}, {time.time() - t0:.0f}s", flush=True)
        del G
        torch.cuda.empty_cache()
    # the network input is log1p(x / scale) of a non-negative x: positive and negative parts as separate columns
    out = {f"{k_}{sfx}": np.maximum(sign * v, 0).astype(np.float32) for k_, v in out.items() for sfx, sign in (("p", 1), ("n", -1))}
    d = WORK_DIR / "ease" / a.split
    d.mkdir(parents=True, exist_ok=True)
    start = 0
    for f, n in zip(files, S["n"]):
        o = S["c_off"][start:start + n + 1]
        cols = {k_: pl.Series(k_, np.split(v[o[0]:o[-1]], o[1:-1] - o[0]), dtype=pl.List(pl.Float32)) for k_, v in out.items()}
        pl.DataFrame({"feed_id": S["feed_id"][start:start + n], **cols}).write_parquet(d / (f.name.split(".")[0] + ".parquet"))
        start += n
    pl.DataFrame({"feed_id": np.repeat(S["feed_id"], np.diff(S["c_off"])), "item_id": S["c_flat"], **out}).write_parquet(
        WORK_DIR / "covis" / f"{a.split}_ease.parquet")
    print(f"DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
