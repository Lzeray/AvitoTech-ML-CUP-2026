"""Semantic ids of items: residual k-means codebooks over the (L2-normalized) item embeddings.

Every item gets a short code (c1, c2, c3): c1 is the nearest level-1 centroid, c2 the nearest level-2 centroid of the
residual, and so on. The ranker (`sem_ids` in the config) assigns codes on the GPU from the raw embedding and adds a
learned embedding per level, so items of the same cluster share parameters, also items never seen in train (89% of
val candidates are new). Idea: semantic ids of TIGER (Rajput et al., 2023) and later generative recommenders.

Embedding indices are per split, but the vectors live in one space, so a codebook fit on train applies to val and test.

    python -m avito.semantic_ids --levels 3 --k 1024

Output: WORK_DIR/semantic_ids/rq_<levels>x<k>.pt with {"centroids": float32 [levels, k, 128], ...}.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from avito.data import WORK_DIR, item_embeddings


def assign(x: torch.Tensor, cent: torch.Tensor) -> torch.Tensor:
    """Index of the nearest centroid for each row of x [N, D] (cent [K, D]), in chunks."""
    out = torch.empty(len(x), dtype=torch.long, device=x.device)
    c2 = (cent * cent).sum(-1)
    for i in range(0, len(x), 131072):
        xb = x[i:i + 131072]
        out[i:i + 131072] = (c2[None, :] - 2 * xb @ cent.T).argmin(-1)
    return out


def kmeans(x: torch.Tensor, k: int, iters: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    cent = x[torch.randperm(len(x), generator=g)[:k].to(x.device)].clone()
    for it in range(iters):
        a = assign(x, cent)
        cnt = torch.bincount(a, minlength=k).float()
        s = torch.zeros_like(cent).index_add_(0, a, x)
        empty = cnt == 0
        cent = torch.where(empty[:, None], cent, s / cnt.clamp(min=1)[:, None])
        if empty.any():  # re-seed empty clusters from random points
            cent[empty] = x[torch.randint(len(x), (int(empty.sum()),), generator=g).to(x.device)]
        if it % 5 == 0 or it == iters - 1:
            err = ((x - cent[a]) ** 2).sum(-1).mean().item()
            print(f"  iter {it}: mse {err:.5f}, empty {int(empty.sum())}", flush=True)
    return cent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, default=3)
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--sample", type=int, default=3_000_000)
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    device = torch.device("cuda")
    mm = item_embeddings("train")
    rng = np.random.default_rng(a.seed)
    rows = np.sort(rng.choice(len(mm), size=min(a.sample, len(mm)), replace=False))
    x = torch.from_numpy(np.asarray(mm[rows]).astype(np.float32)).to(device)
    x = F.normalize(x[x.abs().sum(-1) > 0], dim=-1)
    print(f"train items {len(mm)}, sample {len(x)}", flush=True)
    r, cents, stats = x, [], []
    for lvl in range(a.levels):
        c = kmeans(r, a.k, a.iters, a.seed + lvl)
        code = assign(r, c)
        r = r - c[code]
        cnt = torch.bincount(code, minlength=a.k).float()
        p = cnt / cnt.sum()
        stats.append({"level": lvl, "residual_mse": float((r * r).sum(-1).mean()),
                      "perplexity": float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum())), "max_share": float(p.max())})
        print(json.dumps(stats[-1]), flush=True)
        cents.append(c.cpu())
    out = WORK_DIR / "semantic_ids" / f"rq_{a.levels}x{a.k}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"centroids": torch.stack(cents), "args": vars(a), "stats": stats}, out)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
