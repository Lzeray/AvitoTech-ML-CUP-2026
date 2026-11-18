"""Listwise transformer ranker: history encoder + candidates that attend to history and to each other.

Hand-crafted similarity features are computed on the GPU from raw embeddings and fed through periodic numeric
embeddings. `pos` is modelled as an additive logit (PAL) during training and dropped at inference.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

N_CAT = 54
N_TYPE = 11
N_SRC = 31
RANK_COLS = 13  # the first RANK_COLS numeric columns also get a within-feed rank
Z_COLS = 46     # the first Z_COLS numeric columns (all but feed-level ones) also get a within-feed z-score
N_BASE = 49
POS_EDGES = (1, 2, 4, 8, 16, 32, 64, 128)  # position buckets: 0, 1, 2-3, 4-7, ..., 64-127, 128+
N_BUCKETS = len(POS_EDGES) + 1
LEN_EDGES = (16, 32, 64, 128, 256)  # feed-length buckets: <16, 16-31, 32-63, 64-127, 128-255, 256+
N_LEN = len(LEN_EDGES) + 1


def bucketize(pos: torch.Tensor) -> torch.Tensor:
    return torch.bucketize(pos, torch.tensor(POS_EDGES, device=pos.device), right=True)


class GradRev(torch.autograd.Function):
    """Identity forward, negated-scaled backward (Zhuang et al., KDD 2023, arXiv 2212.13937): the adversarial
    head learns to predict the prod position from the candidate representation, while the trunk is pushed to
    make that prediction impossible — f1-f5 carry prod-position proxies that do not exist on shuffled eval."""

    @staticmethod
    def forward(ctx, x, eta):
        ctx.eta = eta
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.eta * grad, None


def len_bucket(n_cands: torch.Tensor) -> torch.Tensor:
    """Feed length bucket, from the number of valid candidates per feed."""
    return torch.bucketize(n_cands - 1, torch.tensor(LEN_EDGES, device=n_cands.device), right=True)


def _masked_max(s: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Max of s[B,C,H] over H where m[B,H]; 0 where nothing is valid."""
    v = s.masked_fill(~m[:, None, :], -2.0).amax(-1)
    return v.masked_fill(v <= -2.0, 0.0)


def _feed_stats(x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Within-feed z-score and percentile rank of x[B,C,K] over valid candidates."""
    m = mask[..., None]
    n = m.sum(1, keepdim=True).clamp(min=1)
    mean = (x * m).sum(1, keepdim=True) / n
    var = (((x - mean) * m) ** 2).sum(1, keepdim=True) / n
    z = (x - mean) / (var.sqrt() + 1e-6) * m
    return z.clamp(-5, 5), n


@torch.no_grad()
@torch.autocast("cuda", enabled=False)  # cosines need float32: bf16 keeps only ~3 significant digits
def numeric_features(b: dict) -> torch.Tensor:
    """Candidate numeric features [B,C,K]; all finite, padding rows are zero."""
    c_m, h_m = b["c_mask"], b["h_mask"]
    c = F.normalize(b["c_emb"].float(), dim=-1)
    h = F.normalize(b["h_emb"].float(), dim=-1)
    u = F.normalize(b["user"].float(), dim=-1)
    hv = h_m & ~b["h_miss"]
    H = h.shape[1]
    idx = torch.arange(H, device=h.device)
    S = c @ h.transpose(1, 2)
    u_cos = (c * u[:, None, :]).sum(-1)

    s_max = _masked_max(S, hv)
    n_valid = hv.sum(-1, keepdim=True).clamp(min=1)
    s_mean = (S * hv[:, None, :]).sum(-1) / n_valid
    k = min(5, H)
    top = S.masked_fill(~hv[:, None, :], -2.0).topk(k, dim=-1).values
    top_ok = top > -2.0
    s_top5 = (top * top_ok).sum(-1) / top_ok.sum(-1).clamp(min=1)
    first = hv.float().argmax(-1)
    s_last1 = S.gather(2, first[:, None, None].expand(-1, S.shape[1], 1)).squeeze(-1) * hv.any(-1, keepdim=True)
    s_max10 = _masked_max(S, hv & (idx < 10))
    s_max50 = _masked_max(S, hv & (idx < 50))
    w = (0.95 ** idx.float()) * hv
    s_decay = (S * w[:, None, :]).sum(-1) / w.sum(-1, keepdim=True).clamp(min=1e-6)
    s_argmax = (S.masked_fill(~hv[:, None, :], -2.0).argmax(-1).float() + 1).log() / 5.6
    s_type = [_masked_max(S, hv & (b["h_type"] == t)) for t in range(1, 11)]
    src = b["h_src"]
    s_src = [_masked_max(S, hv & (src == g)) for g in (0, 1, 2, 3)] + [_masked_max(S, hv & (src > 3))]

    eq_cc = (b["c_cat"][:, :, None] == b["c_cat"][:, None, :]) & c_m[:, :, None] & c_m[:, None, :]
    n_c = c_m.sum(-1, keepdim=True).float()
    eye = torch.eye(c.shape[1], device=c.device)[None]
    CC = c @ c.transpose(1, 2)
    vm = c_m & ~b["c_miss"]
    c_maxsim = _masked_max(CC - 2.0 * eye, vm)  # -2 on the diagonal excludes self
    c_central = ((CC * (1 - eye)) * vm[:, None, :]).sum(-1) / (vm.sum(-1, keepdim=True).float() - 1).clamp(min=1)

    eq = (b["c_cat"][:, :, None] == b["h_cat"][:, None, :]) & h_m[:, None, :]
    cat_cnt = eq.sum(-1).float()
    cat_cnt20 = eq[:, :, :20].sum(-1).float()
    h_len = h_m.sum(-1, keepdim=True).float()
    cat_share = cat_cnt / h_len.clamp(min=1)
    has = eq.any(-1)
    cat_first = torch.where(has, eq.float().argmax(-1).float(), torch.full_like(cat_cnt, 300.0))
    cat_type = [(eq & (b["h_type"] == t)[:, None, :]).sum(-1).float() for t in range(1, 11)]
    feed_cat = eq_cc.sum(-1).float()

    # order matters: the first RANK_COLS get rank + z, the first Z_COLS get z, the last 3 are feed-level
    cols = [b["f"][..., i] for i in range(5)] + [u_cos, s_max, s_mean, s_top5, s_decay, s_last1, s_max10,
                                                 (1 + cat_cnt).log()]
    cols += [s_max50, c_central, c_maxsim, (1 + cat_cnt20).log(), cat_share, (1 + cat_first).log(),
             (1 + feed_cat).log(), s_argmax] + s_type + s_src + [(1 + x).log() for x in cat_type]
    cols += [(1 + n_c).log().expand_as(s_max), (1 + h_len).log().expand_as(s_max), b["c_miss"].float()]
    x = torch.stack(cols, dim=-1) * c_m[..., None]

    z, n = _feed_stats(x[..., :Z_COLS], c_m)
    # average rank: argsort would break ties by candidate order, and in train that order IS `pos`
    r_in = x[..., :RANK_COLS]
    valid = c_m[:, None, :, None]
    below = ((r_in[:, :, None, :] > r_in[:, None, :, :]) & valid).sum(2).float()
    equal = ((r_in[:, :, None, :] == r_in[:, None, :, :]) & valid).sum(2).float()
    r = ((below + 0.5 * (equal - 1)) / (n - 1).clamp(min=1) * c_m[..., None]).clamp(0, 1)
    return torch.cat([x, z, r], dim=-1)


@torch.no_grad()
@torch.autocast("cuda", enabled=False)
def extra_inputs(x: torch.Tensor, c_m: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Sidecar candidate features x[B,C,K] (raw non-negative scores) -> log1p(x / scale), its within-feed z and
    average rank, [B,C,3K]; padding rows are zero."""
    lg = torch.log1p(x.float().clamp(min=0) / scale) * c_m[..., None]
    z, n = _feed_stats(lg, c_m)
    valid = c_m[:, None, :, None]
    below = ((lg[:, :, None, :] > lg[:, None, :, :]) & valid).sum(2).float()
    equal = ((lg[:, :, None, :] == lg[:, None, :, :]) & valid).sum(2).float()
    r = ((below + 0.5 * (equal - 1)) / (n - 1).clamp(min=1) * c_m[..., None]).clamp(0, 1)
    return torch.cat([lg, z, r], dim=-1)


class PeriodicNumeric(nn.Module):
    """Per-column periodic embedding (learned frequencies) + linear, projected to d."""

    def __init__(self, k: int, d: int, n_freq: int = 8, e: int = 8, sigma: float = 0.5):
        super().__init__()
        self.freq = nn.Parameter(torch.randn(k, n_freq) * sigma)
        self.w = nn.Parameter(torch.empty(k, 2 * n_freq + 1, e))
        nn.init.kaiming_uniform_(self.w)
        self.b = nn.Parameter(torch.zeros(k, e))
        self.proj = nn.Linear(k * e, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = 6.2831853 * x[..., None] * self.freq
        phi = torch.cat([a.sin(), a.cos(), x[..., None]], dim=-1)
        out = F.gelu(torch.einsum("...kf,kfe->...ke", phi, self.w) + self.b)
        return self.proj(out.flatten(-2))


class Attn(nn.Module):
    """Multi-head attention of x over mem. pointwise=True: SiLU weights without the softmax normalisation, summed and
    divided by the fixed memory length (HSTU, Zhai et al. 2024; DIN also drops the softmax): the output then grows with
    the number of matching events, an "intensity" that softmax weights, summing to one, cannot express."""

    def __init__(self, d: int, heads: int, dropout: float, pointwise: bool = False):
        super().__init__()
        self.h, self.dropout, self.pointwise = heads, dropout, pointwise
        self.q, self.kv = nn.Linear(d, d, bias=False), nn.Linear(d, 2 * d, bias=False)
        self.out = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, mem: torch.Tensor, mem_mask: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q = self.q(x).view(b, n, self.h, -1).transpose(1, 2)
        k, v = self.kv(mem).chunk(2, dim=-1)
        k = k.view(b, mem.shape[1], self.h, -1).transpose(1, 2)
        v = v.view(b, mem.shape[1], self.h, -1).transpose(1, 2)
        if self.pointwise:
            a = F.silu(q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5) * mem_mask[:, None, None, :]
            if self.training and self.dropout:
                a = F.dropout(a, self.dropout)
            y = (a @ v) / mem.shape[1]
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mem_mask[:, None, None, :],
                                               dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(b, n, d))


class FFN(nn.Sequential):
    def __init__(self, d: int, dropout: float):
        super().__init__(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d), nn.Dropout(dropout))


class HistBlock(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.n1, self.a, self.n2, self.f = nn.LayerNorm(d), Attn(d, heads, dropout), nn.LayerNorm(d), FFN(d, dropout)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        y = self.n1(h)
        h = h + self.a(y, y, m)
        return h + self.f(self.n2(h))


class HistGRU(nn.Module):
    """Bidirectional GRU (kind="gru") or LSTM (kind="lstm") over [user token, history events] (newest first), as a
    recurrent alternative to the attention block: residual RNN, then a residual FFN. Padding (a suffix) is packed away;
    masked events are zeroed first. The RNN is the attribute `gru` for both kinds (checkpoint keys of the GRU models)."""

    def __init__(self, d: int, dropout: float, kind: str = "gru", layers: int = 1):
        super().__init__()
        rnn = {"gru": nn.GRU, "lstm": nn.LSTM}[kind]
        self.n1, self.gru, self.drop = nn.LayerNorm(d), rnn(d, d // 2, num_layers=layers,
                                                           batch_first=True, bidirectional=True), nn.Dropout(dropout)
        self.n2, self.f = nn.LayerNorm(d), FFN(d, dropout)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        lens = m.sum(1).clamp(min=1).cpu()
        with torch.autocast(h.device.type, enabled=False):
            y = self.n1(h.float()) * m[..., None]
            o, _ = self.gru(nn.utils.rnn.pack_padded_sequence(y, lens, batch_first=True, enforce_sorted=False))
            o, _ = nn.utils.rnn.pad_packed_sequence(o, batch_first=True, total_length=h.shape[1])
        h = h + self.drop(o).to(h.dtype)
        return h + self.f(self.n2(h))


class SSD(nn.Module):
    """One direction of a selective state space layer in the Mamba-2 form (Dao & Gu 2024, "Transformers are SSMs"),
    computed in its quadratic dual, which for a few hundred events is cheaper than a sequential scan:

        h_t = exp(dt_t A) h_{t-1} + dt_t B_t x_t,   y_t = C_t . h_t + D x_t      (per head: scalar A < 0, state n)
        y_t = sum_{s<=t} exp(sum_{r=s+1..t} dt_r A) (C_t . B_s) dt_s x_s + D x_t

    with a causal depthwise convolution before and a SiLU gate after, as in Mamba. Masked steps get dt = 0 and x = 0:
    they neither decay the state nor write to it."""

    def __init__(self, d: int, heads: int = 4, state: int = 16, conv: int = 4):
        super().__init__()
        self.h, self.n = heads, state
        self.inp = nn.Linear(d, 2 * d + 2 * state + heads)
        self.conv = nn.Conv1d(d, d, conv, groups=d, padding=conv - 1)
        self.A_log = nn.Parameter(torch.log(torch.linspace(1.0, 16.0, heads)))
        self.dt_bias = nn.Parameter(torch.log(torch.expm1(torch.exp(torch.linspace(math.log(1e-3), math.log(1e-1), heads)))))
        self.D = nn.Parameter(torch.ones(heads))
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, d)

    def mix(self, x: torch.Tensor, Bm: torch.Tensor, Cm: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """The SSM itself: x [b,L,d], B/C [b,L,n], dt [b,L,heads] (0 at masked steps) -> y [b,L,d]."""
        b, L, d = x.shape
        cs = (dt * -torch.exp(self.A_log)).cumsum(1)
        seg = cs[:, :, None, :] - cs[:, None, :, :]  # [b, t, s, heads]: sum of log decays over r = s+1..t
        causal = torch.ones(L, L, dtype=torch.bool, device=x.device).tril()
        decay = torch.exp(seg.masked_fill(~causal[None, :, :, None], float("-inf")))
        G = torch.einsum("btn,bsn->bts", Cm, Bm)
        xh = x.view(b, L, self.h, d // self.h) * dt[..., None]
        y = torch.einsum("btsh,bshp->bthp", decay * G[..., None], xh) + self.D[:, None] * x.view(b, L, self.h, -1)
        return y.reshape(b, L, d)

    def forward(self, u: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        L, d = u.shape[1], u.shape[2]
        mf = m.float()[..., None]
        x, z, Bm, Cm, dt = self.inp(u).split([d, d, self.n, self.n, self.h], -1)
        x = F.silu(self.conv((x * mf).transpose(1, 2))[..., :L].transpose(1, 2)) * mf
        dt = F.softplus(dt + self.dt_bias) * mf
        return self.out(self.norm(self.mix(x, Bm, Cm, dt)) * F.silu(z))


class HistSSD(nn.Module):
    """Bidirectional Mamba-2-style layer over [user token, history events] (newest first): a forward and a backward SSD
    (the backward one on the flipped sequence, where the padding becomes a prefix that SSD skips), residual, then FFN."""

    def __init__(self, d: int, dropout: float, heads: int = 4, state: int = 16):
        super().__init__()
        self.n1, self.fw, self.bw, self.drop = nn.LayerNorm(d), SSD(d, heads, state), SSD(d, heads, state), nn.Dropout(dropout)
        self.n2, self.f = nn.LayerNorm(d), FFN(d, dropout)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        with torch.autocast(h.device.type, enabled=False):
            u = self.n1(h.float()) * m[..., None]
            y = self.fw(u, m) + self.bw(u.flip(1), m.flip(1)).flip(1)
        h = h + self.drop(y).to(h.dtype)
        return h + self.f(self.n2(h))


class CandBlock(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float, cross_pw: bool = False):
        super().__init__()
        self.n1, self.nm, self.cross = nn.LayerNorm(d), nn.LayerNorm(d), Attn(d, heads, dropout)
        # cross_pw: a pointwise (HSTU-style) cross-attention to the history next to the softmax one; its output layer
        # starts at zero, so training starts from the plain model
        self.cross_pw = Attn(d, heads, dropout, pointwise=True) if cross_pw else None
        if self.cross_pw is not None:
            nn.init.zeros_(self.cross_pw.out.weight)
            nn.init.zeros_(self.cross_pw.out.bias)
        self.n2, self.self_a = nn.LayerNorm(d), Attn(d, heads, dropout)
        self.n3, self.f = nn.LayerNorm(d), FFN(d, dropout)

    def forward(self, c, c_m, h, h_m):
        y, hm = self.n1(c), self.nm(h)
        c = c + self.cross(y, hm, h_m)
        if self.cross_pw is not None:
            c = c + self.cross_pw(y, hm, h_m)
        y = self.n2(c)
        c = c + self.self_a(y, y, c_m)
        return c + self.f(self.n3(c))


class Ranker(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        d, heads, dr = cfg["d"], cfg["heads"], cfg["dropout"]
        self.hist_tokens = cfg["hist_tokens"]
        self.num = PeriodicNumeric(N_BASE + Z_COLS + RANK_COLS, d)
        self.c_emb = nn.Linear(128, d)
        self.h_emb = nn.Linear(128, d)
        self.u_emb = nn.Linear(128, d)
        self.cat = nn.Embedding(N_CAT, d)
        self.ev_type = nn.Embedding(N_TYPE, d)
        self.src = nn.Embedding(N_SRC, d)
        self.h_pos = nn.Embedding(self.hist_tokens, d)
        self.h_blocks = nn.ModuleList(HistBlock(d, heads, dr) for _ in range(cfg["hist_layers"]))
        self.c_blocks = nn.ModuleList(CandBlock(d, heads, dr, bool(cfg.get("cross_pw"))) for _ in range(cfg["cand_layers"]))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(dr), nn.Linear(d, 1))
        self.grad_rev = float(cfg.get("grad_rev", 0.0))
        self.adv_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, N_BUCKETS)) if self.grad_rev else None
        # pos_input: the train position also enters the head as an embedding, so it can interact with the candidate;
        # at inference (val/test have no positions) a constant position `pos_infer` is plugged in instead
        self.pos_in = nn.Embedding(300, d) if cfg.get("pos_input") else None
        if self.pos_in is not None:
            nn.init.zeros_(self.pos_in.weight)
        self.pos_infer = int(cfg.get("pos_infer", 5))
        # head_fp32: a bf16 head output has ~3 significant digits, so many candidates of a feed tie, and the metric
        # puts tied negatives above positives
        self.head_fp32 = bool(cfg.get("head_fp32", False))
        self.pal = nn.Embedding(300, 1) if cfg["use_pal"] else None
        # pal_drop=p: observation dropout (Zhang et al., "Towards Disentangling Relevance and Bias in Unbiased Learning
        # to Rank", 2022): the position terms are switched off for a random share p of the train feeds, so the click
        # head cannot leave relevance that correlates with the prod position to the position tower
        self.pal_drop = float(cfg.get("pal_drop", 0.0))
        if self.pal is not None:
            nn.init.zeros_(self.pal.weight)
        # the position effect differs by category (val/train positive rate ratio 0.60-0.83), also dropped at inference
        self.pal_terminal = nn.Parameter(torch.zeros(1)) if cfg.get("pal_terminal") else None
        self.pal_cat = nn.Embedding(N_CAT * N_BUCKETS, 1) if cfg.get("pal_cat") else None
        if self.pal_cat is not None:
            nn.init.zeros_(self.pal_cat.weight)
        # pal_len: the bias depends on the feed length too (DPIN, Meituan SIGIR 2021: position bias is not a free scalar
        # per slot, it interacts with the context). The learned b(pos) of the s42 base is non-monotone — it falls to
        # -0.6 by slot 5 and comes back to -0.36 by slot 100, which is what a per-slot scalar does when slot 100 only
        # exists in long feeds. Dropped at inference together with the rest of the position towers.
        self.pal_len = nn.Embedding(N_LEN * N_BUCKETS, 1) if cfg.get("pal_len") else None
        if self.pal_len is not None:
            nn.init.zeros_(self.pal_len.weight)
        # sem_ids: residual k-means codes of the item embedding (avito.semantic_ids), a learned embedding per level is
        # added to candidates and history events; code K stands for a missing embedding. Centroids are a buffer, so a
        # checkpoint carries them.
        # time_emb: hour of day (Moscow time) and a weekend flag of the feed, added to the user token and to every
        # candidate, zero-initialised so training starts from the plain model. The model has no other notion of time;
        # val is Tue and Thu only, test is Sat-Tue (public, the first 30% by time, is mostly the weekend)
        self.t_hour = nn.Embedding(24, d) if cfg.get("time_emb") else None
        self.t_wend = nn.Embedding(2, d) if cfg.get("time_emb") else None
        if self.t_hour is not None:
            nn.init.zeros_(self.t_hour.weight)
            nn.init.zeros_(self.t_wend.weight)
        self.sem = None
        if cfg.get("sem_ids"):
            from avito.data import WORK_DIR
            cent = torch.load(WORK_DIR / "semantic_ids" / cfg["sem_ids"], map_location="cpu")["centroids"].float()
            self.register_buffer("sem_cent", cent)
            n_lvl, k = cent.shape[:2]
            self.sem = nn.ModuleList(nn.Embedding(k + 1, d) for _ in range(n_lvl))
            for e in self.sem:
                nn.init.normal_(e.weight, std=0.02)

        # id_vocab: a learned embedding of the global item_id (avito.item_vocab) for candidates and history events, the
        # collaborative signal the content embedding lacks. Row 0 (unknown id, dropped id) is a fixed zero and the table
        # starts at zero, so ids never seen in training (most val/test items are new) add nothing and the start is
        # the plain model. id_drop hides an id in training so the model also learns to rank without it.
        self.id_emb = None
        if cfg.get("id_vocab"):
            import numpy as np
            from avito.data import WORK_DIR
            v = torch.from_numpy(np.load(WORK_DIR / "item_vocab" / f"{cfg['id_vocab']}.npy").astype(np.int64))
            self.register_buffer("id_vocab", v)
            k = int(cfg.get("id_dim", 32))
            self.id_emb = nn.Embedding(len(v) + 1, k, padding_idx=0)
            nn.init.zeros_(self.id_emb.weight)
            self.id_proj = nn.Linear(k, d, bias=False)
            self.id_drop = float(cfg.get("id_drop", 0.25))
        # prod_aux: a second head on the same candidate representation learns the production ranker's order of the
        # train feed (Plackett-Luce over `pos`), a dense teacher signal: the prod model saw far more data and features.
        # Only the click head is used at inference.
        self.prod_head = None
        if cfg.get("prod_aux"):
            self.prod_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        # num_keep="f": the hand-made numeric features are hidden except f1-f5 (value, z, rank) and the feed-level
        # columns, so the model has to learn candidate-history similarity through attention (a different view)
        keep = None
        if cfg.get("num_keep") == "f":
            keep = torch.zeros(N_BASE + Z_COLS + RANK_COLS)
            keep[:5] = 1
            keep[N_BASE - 3:N_BASE] = 1
            keep[N_BASE:N_BASE + 5] = 1
            keep[N_BASE + Z_COLS:N_BASE + Z_COLS + 5] = 1
        self.register_buffer("num_mask", keep, persistent=False)
        # extra_feats: sidecar candidate features (avito.diffusion: resource diffusion over other users' histories),
        # log1p(x / extra_scale) with within-feed z and rank, through their own periodic embedding whose output starts
        # at zero, so training starts from the plain model. Created last: the other modules get the same init as before.
        self.extra_feats = list(cfg.get("extra_feats") or [])
        self.x_num = None
        if self.extra_feats:
            self.register_buffer("extra_scale", torch.tensor(cfg["extra_scale"], dtype=torch.float32), persistent=False)
            self.x_num = PeriodicNumeric(3 * len(self.extra_feats), d)
            nn.init.zeros_(self.x_num.proj.weight)
            nn.init.zeros_(self.x_num.proj.bias)
        # ft_feats: sidecar features that exist for val and test only (no causal train version), added at fine-tune
        # time through their own zero-initialised projection, so the checkpoint starts unchanged (screening of signals
        # as network inputs without computing them for train)
        # hist_gru / hist_lstm: a bidirectional GRU / LSTM encodes the history before the attention blocks (hist_layers
        # may be 0); created last, so that the other parameters start as in configs without it
        rnn = "lstm" if cfg.get("hist_lstm") else "gru" if cfg.get("hist_gru") else None
        self.h_gru = HistGRU(d, dr, rnn, int(cfg.get("hist_gru_layers", 1))) if rnn else None
        # hist_ssd: a bidirectional Mamba-2-style state space layer encodes the history (alternative to the RNN)
        self.h_ssd = HistSSD(d, dr, heads=cfg["heads"]) if cfg.get("hist_ssd") else None
        self.ft_feats = list(cfg.get("ft_feats") or [])
        self.ft_num = None
        if self.ft_feats:
            self.register_buffer("ft_scale", torch.tensor(cfg["ft_scale"], dtype=torch.float32), persistent=False)
            self.ft_num = PeriodicNumeric(3 * len(self.ft_feats), d)
            nn.init.zeros_(self.ft_num.proj.weight)
            nn.init.zeros_(self.ft_num.proj.bias)

    def id_rows(self, ids: torch.Tensor) -> torch.Tensor:
        """Vocabulary row of each id: 1 + index, 0 when the id is unknown (or dropped in training)."""
        v = self.id_vocab
        ids = ids.long()
        i = torch.searchsorted(v, ids).clamp(max=len(v) - 1)
        r = torch.where((v[i] == ids) & (ids > 0), i + 1, 0)
        if self.training and self.id_drop > 0:
            r = r.masked_fill(torch.rand(r.shape, device=r.device) < self.id_drop, 0)
        return r

    def id_vec(self, ids: torch.Tensor) -> torch.Tensor:
        return self.id_proj(self.id_emb(self.id_rows(ids)))

    @torch.no_grad()
    @torch.autocast("cuda", enabled=False)
    def sem_codes(self, emb: torch.Tensor, miss: torch.Tensor) -> torch.Tensor:
        """Codes [..., levels] of raw embeddings [..., 128]; missing -> K."""
        r = F.normalize(emb.float(), dim=-1).reshape(-1, emb.shape[-1])
        codes = []
        for cent in self.sem_cent:
            a = ((cent * cent).sum(-1)[None, :] - 2 * r @ cent.T).argmin(-1)
            r = r - cent[a]
            codes.append(a)
        out = torch.stack(codes, -1).view(*emb.shape[:-1], -1)
        return out.masked_fill(miss[..., None], self.sem_cent.shape[1])

    def sem_emb(self, emb: torch.Tensor, miss: torch.Tensor) -> torch.Tensor:
        codes = self.sem_codes(emb, miss)
        return sum(e(codes[..., i]) for i, e in enumerate(self.sem))

    def time_emb(self, ts: torch.Tensor) -> torch.Tensor:
        """[B] unix seconds -> [B, d]. Days start at 21:00 UTC (midnight Moscow time); 1970-01-01 was a Thursday."""
        t = ts + 3 * 3600
        hour = torch.div(t, 3600, rounding_mode="floor") % 24
        weekday = (torch.div(t, 86400, rounding_mode="floor") + 3) % 7  # Monday = 0
        return self.t_hour(hour) + self.t_wend((weekday >= 5).long())

    def forward(self, b: dict, return_z: bool = False):
        x = numeric_features(b)
        if self.num_mask is not None:
            x = x * self.num_mask
        c0 = self.num(x) + self.c_emb(F.normalize(b["c_emb"].float(), dim=-1) * 8) + self.cat(b["c_cat"])
        if self.x_num is not None:
            c0 = c0 + self.x_num(extra_inputs(b["x_extra"][..., :len(self.extra_feats)], b["c_mask"], self.extra_scale))
        if self.ft_num is not None:
            c0 = c0 + self.ft_num(extra_inputs(b["x_extra"][..., len(self.extra_feats):], b["c_mask"], self.ft_scale))
        n = self.hist_tokens
        h_m = b["h_mask"][:, :n]
        he = F.normalize(b["h_emb"][:, :n].float(), dim=-1) * 8
        h = (self.h_emb(he) + self.ev_type(b["h_type"][:, :n]) + self.src(b["h_src"][:, :n]) +
             self.cat(b["h_cat"][:, :n]) + self.h_pos(torch.arange(h_m.shape[1], device=he.device)))
        if self.sem is not None:
            c0 = c0 + self.sem_emb(b["c_emb"], b["c_miss"])
            h = h + self.sem_emb(b["h_emb"][:, :n], b["h_miss"][:, :n])
        if self.id_emb is not None:
            c0 = c0 + self.id_vec(b["item_id"])
            h = h + self.id_vec(b["h_item"][:, :n])
        # the user token is always valid, so attention never sees an all-masked memory
        u = self.u_emb(F.normalize(b["user"].float(), dim=-1) * 8)[:, None, :]
        if self.t_hour is not None:
            te = self.time_emb(b["ts"])[:, None, :]
            c0, u = c0 + te, u + te
        h = torch.cat([u, h], dim=1)
        h_m = torch.cat([torch.ones_like(h_m[:, :1]), h_m], dim=1)
        if self.h_gru is not None:
            h = self.h_gru(h, h_m)
        if self.h_ssd is not None:
            h = self.h_ssd(h, h_m)
        for blk in self.h_blocks:
            h = blk(h, h_m)
        c = c0
        for blk in self.c_blocks:
            c = blk(c, b["c_mask"], h, h_m)
        c_head = c0
        if self.pos_in is not None:
            pos = b["pos"] if "pos" in b else torch.full_like(b["c_cat"], self.pos_infer)
            c_head = c0 + self.pos_in(pos)
        z = torch.cat([self.norm(c), c_head], dim=-1)
        if self.head_fp32:
            with torch.autocast(z.device.type, enabled=False):
                out = self.head(z.float()).squeeze(-1)
        else:
            out = self.head(z).squeeze(-1)
        return (out, z) if return_z else out

    def prod_logits(self, z: torch.Tensor) -> torch.Tensor:
        with torch.autocast(z.device.type, enabled=False):
            return self.prod_head(z.float()).squeeze(-1)

    def adv_logits(self, z: torch.Tensor) -> torch.Tensor:
        with torch.autocast(z.device.type, enabled=False):
            return self.adv_head(GradRev.apply(z.float(), self.grad_rev))

    def train_logits(self, b: dict, with_prod: bool = False, with_z: bool = False):
        s, z = self(b, return_z=True)
        bias = torch.zeros_like(s)
        if self.pal is not None:
            bias = bias + self.pal(b["pos"]).squeeze(-1)
        if self.pal_cat is not None:
            bias = bias + self.pal_cat(b["c_cat"] * N_BUCKETS + bucketize(b["pos"])).squeeze(-1)
        if self.pal_len is not None:
            lb = len_bucket(b["c_mask"].sum(1))[:, None].expand_as(b["pos"])
            bias = bias + self.pal_len(lb * N_BUCKETS + bucketize(b["pos"])).squeeze(-1)
        if self.pal_drop > 0 and self.training:
            bias = bias * (torch.rand(s.shape[0], 1, device=s.device) >= self.pal_drop)
        s = s + bias
        if self.pal_terminal is not None:
            s = s + self.pal_terminal * b["terminal"]
        if with_prod:
            return s, self.prod_logits(z)
        if with_z:
            return s, z
        return s


def train_loss_inputs(b: dict, cfg: dict) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Debiasing of the train stream: the loss mask and the per-candidate weights. Both are off unless set in cfg.

    neg_tail=k: negatives more than k positions below the last positive leave the loss, they were probably never seen.
    The model still sees those candidates, as it does at inference.
    ipw_eta=e: positives are weighted by 1/propensity with propensity ~ (pos+1)^-e, clipped at ipw_clip.
    terminal_weight=t: weight of the last shown candidate of a long session, a click there is partly a session end.
    """
    mask, w = b["c_mask"], None
    k = cfg.get("neg_tail")
    if k is not None:
        last = (b["pos"] * ((b["y"] > 0) & mask)).amax(1, keepdim=True)
        mask = mask & (b["pos"] <= last + k)
    e = cfg.get("ipw_eta")
    if e:
        w = (b["pos"].float() + 1).pow(e).clamp(max=cfg.get("ipw_clip", 10.0))
    t = cfg.get("terminal_weight")
    if t is not None:
        tw = torch.where(b["terminal"], t, 1.0)
        w = tw if w is None else w * tw
    return mask, w


def _normalize_feeds(nll: torch.Tensor, n_pos: torch.Tensor, norm: str) -> torch.Tensor:
    """Mean over feeds of a per-feed sum over positives. "feed": each feed counts the same, "idcg": as in the metric,
    where a positive of a feed with m positives is worth 1/IDCG(m)."""
    if norm == "feed":
        return (nll / n_pos.clamp(min=1)).mean()
    if norm == "idcg":
        ideal = torch.cumsum(1.0 / torch.log2(torch.arange(2, 32, device=nll.device, dtype=torch.float32)), 0)
        return (nll / ideal[n_pos.clamp(1, 30) - 1]).mean()
    raise ValueError(f"unknown loss_norm {norm}")


def listwise_loss(s: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor | None = None,
                  norm: str | None = None) -> torch.Tensor:
    """ListMLE truncated to the positives: each positive must beat all not-yet-picked candidates.
    Negatives have no order among themselves, and the order of positives is random, so the input order does not matter.
    By default a mean per feed, and with `weight` a weighted mean over the positives of the batch; `norm` overrides both."""
    s = s.float().masked_fill(~mask, -1e4)
    key = (y > 0).float() * 2 + torch.rand_like(s)      # positives first, random order among ties
    key = key.masked_fill(~mask, -1.0)
    order = key.argsort(dim=1, descending=True)
    ss = s.gather(1, order)
    is_pos = (y > 0).gather(1, order) & mask.gather(1, order)
    log_den = ss.flip(1).logcumsumexp(1).flip(1)
    nll = (log_den - ss) * is_pos
    if norm is not None:
        w = is_pos if weight is None else weight.gather(1, order) * is_pos
        return _normalize_feeds((nll * w).sum(1), is_pos.sum(1), norm)
    if weight is not None:
        w = weight.gather(1, order) * is_pos
        return (nll * w).sum() / w.sum().clamp(min=1e-6)
    return (nll.sum(1) / is_pos.sum(1).clamp(min=1)).mean()


def set_pl_loss(s: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor | None = None,
                norm: str = "idcg", orders: int = 8) -> torch.Tensor:
    """Plackett-Luce likelihood that all positives come first in any order (Ma et al., AISTATS 2021), estimated from
    `orders` random orders of the positives: the log of the mean probability, not the mean log of `listwise_loss`.
    With one positive it equals softmax cross-entropy."""
    s = s.float().masked_fill(~mask, -1e4)
    pos = (y > 0) & mask
    logp = []
    for _ in range(orders):
        key = (pos.float() * 2 + torch.rand_like(s)).masked_fill(~mask, -1.0)
        order = key.argsort(dim=1, descending=True)
        ss = s.gather(1, order)
        is_pos = pos.gather(1, order)
        w = is_pos if weight is None else weight.gather(1, order) * is_pos
        logp.append(((ss - ss.flip(1).logcumsumexp(1).flip(1)) * w).sum(1))
    nll = -(torch.stack(logp).logsumexp(0) - math.log(orders))
    return _normalize_feeds(nll, pos.sum(1), norm)


def softmax_mp_loss(s: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor | None = None,
                    norm: str | None = "idcg", temp: float = 1.0, null: bool = False) -> torch.Tensor:
    """ListNet top-1 / multi-positive softmax cross-entropy (Bruch et al., ICTIR 2019): the positives share a uniform
    target over the feed, so every positive is raised against all candidates at once instead of against an arbitrary
    order of the other positives. Binary relevance + ~1.5 clicks per feed is exactly its regime, and unlike the full
    ListMLE it never forces an order among the negatives.

    temp scales the logits (softmax temperature), `null` adds a background logit 0 that takes the probability mass of
    feeds without clicks, so those feeds still produce a gradient (they get none without it).
    """
    s = s.float() / temp
    pos = (y > 0) & mask
    if null:
        z = torch.cat([s.masked_fill(~mask, -1e4), s.new_zeros(s.shape[0], 1)], 1)
        logp = s - torch.logsumexp(z, 1, keepdim=True)
        logp_null = -torch.logsumexp(z, 1)
    else:
        logp = s - torch.logsumexp(s.masked_fill(~mask, -1e4), 1, keepdim=True)
        logp_null = None
    if weight is not None:
        w = weight * pos
        nll = -(logp * w).sum(1)
        n = w.sum(1)
    else:
        nll = -(logp * pos).sum(1)
        n = pos.sum(1).to(s.dtype)
    if logp_null is not None:
        zero = n <= 0
        nll = torch.where(zero, -logp_null, nll)
        n = torch.where(zero, torch.ones_like(n), n)
    if norm and weight is None:
        return _normalize_feeds(nll, n.long(), norm)
    return (nll / n.clamp(min=1e-6)).mean()


def rcr_loss(s: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor | None = None,
             alpha: float = 0.1, temp: float = 1.0) -> torch.Tensor:
    """Regression-compatible listwise objective (Yan et al., CIKM 2023, Google): a pointwise sigmoid cross-entropy
    plus a listwise CE computed on the sigmoid-normalised scores p_i = sigmoid(s_i) / sum_j sigmoid(s_j), not on a
    softmax of the logits. Both terms reach their minimum at the same calibrated p(click), so the model stays
    calibrated while getting the listwise efficiency that matters at ~1.5 positives per feed.

    alpha is the weight of the listwise term. Both terms are feed means, so a 300-candidate feed and a 5-candidate
    feed count the same, as in the metric.
    """
    s = s.float() / temp
    pos = (y > 0) & mask
    w = mask if weight is None else mask * weight
    den = w.sum(1).clamp(min=1e-6)
    bce = F.binary_cross_entropy_with_logits(s.masked_fill(~mask, 0.0), (y > 0).float(), reduction="none")
    bce = (bce * w).sum(1) / den
    log_sig = F.logsigmoid(s).masked_fill(~mask, -1e4)
    logp = log_sig - torch.logsumexp(log_sig, 1, keepdim=True)
    wp = w * pos
    nll = -(logp * wp).sum(1) / wp.sum(1).clamp(min=1e-6)
    return ((1.0 - alpha) * bce + alpha * nll).mean()


def pair_loss(s: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor | None = None,
              alpha: float = 0.9) -> torch.Tensor:
    """Combined-Pair (Tencent, KDD 2024): alpha * BCE + (1 - alpha) * RankNet over positive x negative pairs.

    At low CTR the BCE gradient on a negative is proportional to its predicted probability and dies, so the model
    under-fits the negatives; the pairwise term restores a gradient there and the two are sign-aligned. Their online
    alpha was 0.9 (BCE-heavy) at CTR 0.1-2%, the same regime as here.
    """
    s = s.float()
    pos = (y > 0) & mask
    neg = (y <= 0) & mask
    w = mask if weight is None else mask * weight
    bce = F.binary_cross_entropy_with_logits(s.masked_fill(~mask, 0.0), (y > 0).float(), reduction="none")
    bce = (bce * w).sum(1) / w.sum(1).clamp(min=1e-6)
    pair = F.softplus(-(s[:, :, None] - s[:, None, :]))          # (b, pos_i, neg_j)
    pair_mask = pos[:, :, None] & neg[:, None, :]
    pw = pair_mask.to(s.dtype) * (w[:, :, None] * w[:, None, :])
    rank = (pair * pw).sum((1, 2)) / pw.sum((1, 2)).clamp(min=1e-6)
    return (alpha * bce + (1.0 - alpha) * rank).mean()


def lambda_loss(s: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """LambdaRank: logistic loss over positive x negative pairs, weighted by |delta NDCG| of swapping them.

    The discount and the IDCG@30 normalization match avito.metric. Mean per feed.
    """
    s = s.float().masked_fill(~mask, -1e4)
    pos = (y > 0) & mask
    neg = ~pos & mask
    with torch.no_grad():
        order = s.argsort(dim=1, descending=True)
        rank = torch.zeros_like(order).scatter_(1, order, torch.arange(1, s.shape[1] + 1, device=s.device).expand_as(order))
        disc = 1.0 / torch.log2(rank.float() + 1.0)
        ideal = torch.cumsum(1.0 / torch.log2(torch.arange(2, 32, device=s.device, dtype=torch.float32)), 0)
        n_pos = pos.sum(1).clamp(min=1, max=30)
        delta = (disc[:, :, None] - disc[:, None, :]).abs() / ideal[n_pos - 1][:, None, None]
        pair = pos[:, :, None] & neg[:, None, :]
        w = delta * pair
        if weight is not None:
            w = w * weight[:, :, None]
    per_feed = (F.softplus(s[:, None, :] - s[:, :, None]) * w).sum((1, 2))
    return per_feed.mean()


def prod_order_loss(s: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Plackett-Luce negative log-likelihood of the production order (ascending `pos`) of the valid candidates,
    per candidate, mean over feeds."""
    s = s.float().masked_fill(~mask, -1e4)
    order = torch.where(mask, pos, 1 << 20).argsort(dim=1)
    ss, m = s.gather(1, order), mask.gather(1, order)
    ll = ((ss - ss.flip(1).logcumsumexp(1).flip(1)) * m).sum(1) / m.sum(1).clamp(min=1)
    return -ll.mean()


def corr_loss(s: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """1 - mean Pearson correlation of scores with targets within each feed (mask selects valid candidates)."""
    s = s.float()
    t = y.float()
    m = mask.float()
    n = m.sum(1, keepdim=True).clamp(min=1)
    sm = (s * m).sum(1, keepdim=True) / n
    tm = (t * m).sum(1, keepdim=True) / n
    sd = (s - sm) * m
    td = (t - tm) * m
    cov = (sd * td).sum(1)
    vs = (sd * sd).sum(1).clamp(min=1e-9)
    vt = (td * td).sum(1)
    corr = cov / (vs.sqrt() * vt.clamp(min=1e-9).sqrt() + 1e-9)
    valid = (vt > 1e-9) & (n.squeeze(1) > 1)
    if weight is not None:
        w = (weight * m).sum(1) * valid
        return 1.0 - (corr * w).sum() / w.sum().clamp(min=1e-6)
    if not valid.any():
        return s.new_tensor(1.0)
    return 1.0 - corr[valid].mean()


def rank_loss(s: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor | None, cfg: dict) -> torch.Tensor:
    name = cfg.get("loss", "listmle")
    if name == "listmle":
        return listwise_loss(s, y, mask, weight, cfg.get("loss_norm"))
    if name == "set_pl":
        return set_pl_loss(s, y, mask, weight, cfg.get("loss_norm", "idcg"), cfg.get("loss_orders", 8))
    if name == "lambda":
        return lambda_loss(s, y, mask, weight)
    if name == "softmax_mp":
        return softmax_mp_loss(s, y, mask, weight, cfg.get("loss_norm", "idcg"), cfg.get("loss_temp", 1.0),
                               cfg.get("loss_null", False))
    if name == "rcr":
        return rcr_loss(s, y, mask, weight, cfg.get("loss_alpha", 0.1), cfg.get("loss_temp", 1.0))
    if name == "pair":
        return pair_loss(s, y, mask, weight, cfg.get("loss_alpha", 0.9))
    if name == "corr":
        return corr_loss(s, y, mask, weight)
    raise ValueError(f"unknown loss {name}")
