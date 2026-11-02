"""AutoDebias-style reweighting, first order: positives of the biased train stream are weighted by position bucket,
and the weights follow the randomized val feeds.

Every few steps the gradient of each bucket's loss is compared with the gradient on a val batch, over the last layers
only. Buckets that point the same way as val get more weight. Few parameters on purpose, val has only 14k feeds.
Own implementation of the idea from Chen et al., SIGIR 2021, and Ren et al., ICML 2018.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from avito.nn_model import Ranker, rank_loss

EDGES = (1, 2, 4, 8, 16, 32, 64, 128)  # buckets: 0, 1, 2-3, 4-7, ..., 64-127, 128+
N_BUCKETS = len(EDGES) + 1
MAX_LOG_W = math.log(20.0)


def bucketize(pos: torch.Tensor) -> torch.Tensor:
    return torch.bucketize(pos, torch.tensor(EDGES, device=pos.device), right=True)


class MetaWeights:
    def __init__(self, lr: float, device):
        self.lr = lr
        self.log_w = torch.zeros(N_BUCKETS, device=device)

    def weights(self, pos: torch.Tensor) -> torch.Tensor:
        return self.log_w.exp()[bucketize(pos)]

    def similarities(self, model: Ranker, tr: dict, va: dict, cfg: dict) -> torch.Tensor:
        """Cosine between the val gradient and each bucket's train gradient; 0 for buckets without positives."""
        params = [p for m in (model.norm, model.head) for p in m.parameters()]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss_v = rank_loss(model(va), va["y"], va["c_mask"], None, cfg)
        g_v = torch.cat([g.flatten() for g in torch.autograd.grad(loss_v, params)])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = model.train_logits(tr)
        b = bucketize(tr["pos"])
        present = b[(tr["y"] > 0) & tr["c_mask"]].unique()
        sim = torch.zeros(N_BUCKETS, device=s.device)
        for k in present.tolist():
            loss_b = rank_loss(s, tr["y"], tr["c_mask"], (b == k).float(), cfg)
            g_b = torch.cat([g.flatten() for g in torch.autograd.grad(loss_b, params, retain_graph=True)])
            sim[k] = F.cosine_similarity(g_v, g_b, dim=0)
        return sim

    def update(self, sim: torch.Tensor) -> None:
        self.log_w += self.lr * sim
        # only the ratios matter, the loss is a weighted mean over positives
        self.log_w -= self.log_w.mean()
        self.log_w.clamp_(-MAX_LOG_W, MAX_LOG_W)
