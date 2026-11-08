"""Self-supervised pretraining: the ranker learns which new items a user interacts with next, from histories only.

Every train feed holds up to 256 earlier events, against ~1.7 clicks, and these labels do not depend on the feed
position. A random point of the history is cut: k events become positives, older events are the context, and events
of other users in the batch are the negatives. Items from the context are removed, because a real candidate never
occurs in the history of its user. f1-f5 and the user embedding are zeroed: they do not exist for history items, and
the embedding may already know the held-out events.

    python -m avito.pretrain_hist --name hist_pre --config configs/nn_v6_pre.json --steps 100000
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

from avito.data import WORK_DIR
from avito.nn_data import TrainStream, eval_batches
from avito.nn_model import Ranker, rank_loss

MIN_CONTEXT = 4
# sources where a later history event usually is a target event of the feed (docs/EDA.md)
TARGET_SOURCES = (0, 1, 3, 10)


def _hash(e: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Identical embeddings get identical hashes; cheaper than comparing 128 bytes pair by pair."""
    return (e.long() * w).sum(-1)


def _take(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x[B,H] or x[B,H,D] at positions idx[B,N] of the same row."""
    if x.ndim == 2:
        return x.gather(1, idx)
    return x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1]))


@torch.no_grad()
def history_task(b: dict, k: int = 4, n_neg: int = 60, max_cut: int = 64, hard_neg: bool = False) -> dict:
    """A pseudo feed for each row of a batch: same keys as a real batch, index 0 of a history is the newest event.

    hard_neg (feedback prediction, as in ARGUS, Khrylchenko et al. 2025): the held-out events of the user from
    non-target sources stay in the pseudo feed as negatives, so the model has to tell which of the items the user
    interacted with next got a target-like action, not only which items are the user's at all."""
    B, H = b["h_mask"].shape
    dev = b["h_mask"].device
    n = b["h_mask"].sum(1)
    w = torch.randint(1, 2**31 - 1, (128,), device=dev)
    all_hash = _hash(b["h_emb"], w)
    src_ok = torch.isin(b["h_src"], torch.tensor(TARGET_SOURCES, device=dev))

    room = (n - k - MIN_CONTEXT).clamp(min=0, max=max_cut)
    cut = (torch.rand(B, device=dev) * (room + 1)).long()
    long_enough = n >= k + MIN_CONTEXT

    t_idx = cut[:, None] + torch.arange(k, device=dev)
    t_in = (t_idx < n[:, None]) & long_enough[:, None]
    t_idx = t_idx.clamp(max=H - 1)
    t_hash = _take(all_hash, t_idx)
    t_ok = t_in & ~_take(b["h_miss"], t_idx)

    ctx_idx = (cut + k)[:, None] + torch.arange(H, device=dev)
    ctx_mask = (ctx_idx < n[:, None]) & long_enough[:, None]
    ctx_idx = ctx_idx.clamp(max=H - 1)
    ctx_hash = _take(all_hash, ctx_idx)
    ctx_seen = ctx_mask & ~_take(b["h_miss"], ctx_idx)

    def in_context(h: torch.Tensor) -> torch.Tensor:
        return ((h[:, :, None] == ctx_hash[:, None, :]) & ctx_seen[:, None, :]).any(-1)

    t_ok &= ~in_context(t_hash)
    same = t_hash[:, :, None] == t_hash[:, None, :]
    t_ok &= ~(same & torch.tril(torch.ones(k, k, dtype=torch.bool, device=dev), -1)[None]).any(-1)  # keep the newest copy
    t_pos = t_ok & _take(src_ok, t_idx)
    t_ok = t_ok if hard_neg else t_pos

    other = (torch.arange(B, device=dev)[:, None] + torch.randint(1, max(B, 2), (B, n_neg), device=dev)) % B
    n_other = n[other]
    tok = (torch.rand(B, n_neg, device=dev) * n_other.clamp(max=64)).long().clamp(min=0, max=H - 1)
    neg_miss = b["h_miss"][other, tok]
    neg_hash = all_hash[other, tok]
    neg_ok = (n_other > 0) & ~neg_miss & long_enough[:, None] & ~in_context(neg_hash)
    neg_ok &= ~((neg_hash[:, :, None] == t_hash[:, None, :]) & t_ok[:, None, :]).any(-1)

    c_mask = torch.cat([t_ok, neg_ok], dim=1)
    c_emb = torch.cat([_take(b["h_emb"], t_idx), b["h_emb"][other, tok]], dim=1) * c_mask[..., None]
    c_cat = torch.cat([_take(b["h_cat"], t_idx), b["h_cat"][other, tok]], dim=1) * c_mask
    y = torch.cat([t_pos.float(), torch.zeros_like(neg_ok, dtype=torch.float)], dim=1)

    def ctx(key: str) -> torch.Tensor:
        v = _take(b[key], ctx_idx)
        return v * (ctx_mask[..., None] if v.ndim == 3 else ctx_mask)

    return {
        "c_emb": c_emb, "c_mask": c_mask, "c_miss": torch.zeros_like(c_mask), "c_cat": c_cat, "y": y,
        "f": torch.zeros(*c_mask.shape, 5, device=dev), "user": torch.zeros_like(b["user"]),
        "h_emb": ctx("h_emb"), "h_mask": ctx_mask, "h_miss": ctx("h_miss") & ctx_mask,
        "h_cat": ctx("h_cat"), "h_type": ctx("h_type"), "h_src": ctx("h_src"),
    }


def main() -> None:
    from avito.train_nn import predict, to_device, val_metrics

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n-neg", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    out = WORK_DIR.parent / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)

    model = Ranker(cfg).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    decay_p = [p for p in model.parameters() if p.ndim >= 2]
    other_p = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay_p, "weight_decay": cfg["weight_decay"]},
                             {"params": other_p, "weight_decay": 0.0}], lr=cfg["lr"], fused=True)

    def lr_at(s: int) -> float:
        if s < cfg["warmup_steps"]:
            return cfg["lr"] * (s + 1) / cfg["warmup_steps"]
        t = (s - cfg["warmup_steps"]) / max(1, a.steps - cfg["warmup_steps"])
        return cfg["lr"] * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))

    # candidates are not used here, so only one per feed is decoded
    stream = TrainStream("train", cfg["batch_size"], cfg["max_hist"], 1, a.seed)
    loader = DataLoader(stream, batch_size=None, num_workers=cfg["workers"], pin_memory=True, prefetch_factor=4,
                        persistent_workers=True, multiprocessing_context="spawn")
    # the same zeroing as in training: this measures what the history alone says about val
    va = [{**b, "f": torch.zeros_like(b["f"]), "user": torch.zeros_like(b["user"])} for b in eval_batches("val", cfg["max_hist"])]
    log = open(out / "log.jsonl", "a")
    t0, loss_sum, n_sum = time.time(), 0.0, 0
    model.train()
    for step, raw in enumerate(loader, 1):
        d = history_task(to_device(raw, device), a.k, a.n_neg)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = model(d)
            loss = rank_loss(s, d["y"], d["c_mask"], None, cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - cfg["ema_decay"])
        loss_sum, n_sum = loss_sum + loss.item(), n_sum + 1
        if step % cfg["log_every"] == 0:
            rec = {"step": step, "loss": round(loss_sum / n_sum, 4), "pos": round(d["y"].sum().item() / d["y"].shape[0], 2),
                   "elapsed": round(time.time() - t0)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            loss_sum, n_sum = 0.0, 0
        if step % cfg["eval_every"] == 0 or step == a.steps:
            m = val_metrics(predict(ema, va, device))
            print("EVAL", json.dumps({"step": step, **{k: round(v, 5) for k, v in m.items()}}), flush=True)
            log.write(json.dumps({"eval": m, "step": step}) + "\n"); log.flush()
            torch.save({"ema": ema.state_dict(), "cfg": cfg, "step": step}, out / "pre.pt")
            model.train()
        if step == a.steps:
            break
    vp = predict(ema, va, device)
    vp.select("feed_id", "item_id", "target", "score").write_parquet(out / "oof_val.parquet")
    print("DONE", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
