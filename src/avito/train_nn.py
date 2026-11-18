"""Train the listwise transformer on the train stream, select on val half A, report on val half B.

    python -m avito.train_nn --name nn_v1 --config configs/nn_v1.json [--set max_steps=200 eval_every=100] [--resume]
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")  # also inherited by the data workers

import argparse
import copy
import json
import math
import time

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

from avito.data import WORK_DIR, item_embeddings, part_files
from avito.meta_weights import MetaWeights
from avito.metric import ndcg
from avito.nn_data import Part, TrainStream, collate, eval_batches
from avito.nn_model import Ranker, bucketize, prod_order_loss, rank_loss, train_loss_inputs
from avito.splits import half_a


def to_device(b: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in b.items()}


@torch.no_grad()
def predict(model: Ranker, batches: list[dict], device) -> pl.DataFrame:
    model.eval()
    fid, uid, item, score, tgt = [], [], [], [], []
    for b in batches:
        d = to_device(b, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = model(d)
        m = b["c_mask"]
        s = s.float().cpu()[m].numpy()
        n = m.sum(1).numpy()
        fid.append(np.repeat(b["feed_id"].numpy(), n))
        uid.append(np.repeat(b["user_id"].numpy(), n))
        item.append(b["item_id"][m].numpy())
        score.append(s)
        if "y" in b:
            tgt.append(b["y"][m].numpy().astype(np.int8))
    df = {"feed_id": np.concatenate(fid), "user_id": np.concatenate(uid), "item_id": np.concatenate(item),
          "score": np.concatenate(score)}
    if tgt:
        df["target"] = np.concatenate(tgt)
    return pl.DataFrame(df)


def extra_of(cfg: dict) -> tuple[str, ...]:
    """Sidecar candidate features the model reads (cfg extra_feats, see avito.diffusion), then the fine-tune-only ones
    (cfg ft_feats, which exist for val and test only)."""
    return tuple(cfg.get("extra_feats") or ()) + tuple(cfg.get("ft_feats") or ())


def augment(d: dict, cfg: dict) -> None:
    """Train-time augmentation, in place. aug_hist_drop=p hides each history event with probability p (from the
    attention and from the similarity features alike); aug_emb_drop=q treats a candidate embedding as missing;
    aug_f_noise=s adds Gaussian noise of s batch standard deviations to f1-f5 (their means drift between splits);
    aug_user_drop=r zeroes the user embedding of a feed."""
    p = cfg.get("aug_hist_drop", 0.0)
    if p:
        d["h_mask"] = d["h_mask"] & (torch.rand(d["h_mask"].shape, device=d["h_mask"].device) >= p)
    q = cfg.get("aug_emb_drop", 0.0)
    if q:
        drop = torch.rand(d["c_mask"].shape, device=d["c_mask"].device) < q
        d["c_miss"] = d["c_miss"] | drop
        d["c_emb"] = d["c_emb"].masked_fill(drop[..., None], 0)
    sig = cfg.get("aug_f_noise", 0.0)
    if sig:
        f, m = d["f"], d["c_mask"][..., None]
        std = ((f * m).pow(2).sum((0, 1)) / m.sum() - ((f * m).sum((0, 1)) / m.sum()).pow(2)).clamp(min=0).sqrt()
        d["f"] = (f + sig * std * torch.randn_like(f)) * m
    r = cfg.get("aug_user_drop", 0.0)
    if r:
        keep = torch.rand(d["user"].shape[0], device=d["user"].device) >= r
        d["user"] = d["user"] * keep[:, None].to(d["user"].dtype)


MAX_FEED_ID = 1 << 23  # above every feed_id in the data (train max 3194226)


def val_metrics(df: pl.DataFrame) -> dict:
    # same user split as train_gbdt, so the numbers are directly comparable with cb_v1
    half = half_a(df["user_id"])
    f, s, y = df["feed_id"].to_numpy(), df["score"].to_numpy(), df["target"].to_numpy()
    return {"val_A": ndcg(f[half], s[half], y[half]), "val_B": ndcg(f[~half], s[~half], y[~half]), "val_all": ndcg(f, s, y)}


def val_stream(cfg: dict, seed: int):
    """Endless training batches from randomized val. val_half="A" keeps half B unseen, so B stays an honest estimate."""
    parts = [Part(f, cfg["max_hist"], extra_of(cfg)) for f in part_files("val")]
    mm = item_embeddings("val")
    half = cfg.get("val_half", "A")
    # same user split as val_metrics
    keep = [half_a(p.user_id) if half == "A" else np.ones(p.n, dtype=bool) for p in parts]
    rng = np.random.default_rng(seed)
    while True:
        chunks = []
        for i, m in enumerate(keep):
            ids = rng.permutation(np.flatnonzero(m))
            chunks += [(i, ids[s:s + cfg["batch_size"]]) for s in range(0, len(ids), cfg["batch_size"])]
        for j in rng.permutation(len(chunks)):
            i, ids = chunks[j]
            yield collate(parts[i], ids, mm, cfg["max_cands"], rng)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    for kv in a.set:
        k, v = kv.split("=")
        cfg[k] = json.loads(v)

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    out = WORK_DIR.parent / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    model = Ranker(cfg).to(device)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    if cfg.get("init_from"):  # weights from avito.pretrain_hist
        model.load_state_dict(torch.load(WORK_DIR.parent / "runs" / cfg["init_from"] / "pre.pt", map_location=device)["ema"])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    # id_reset_every (MEDA, Liu et al. 2023/2024, arXiv 2305.19531 and 2407.01607): the learned item_id table memorises
    # train labels, and from the second pass the rest of the model fits to the memorised rows (s44 overtook the base at
    # 60k-90k steps, then fell by 0.003 from 100k). The table, its Adam state and its EMA copy are reset to zero every
    # N steps (one pass over train is ~49.2k steps at batch 64), so rows never carry labels of the feeds seen again.
    # id_lr: a constant learning rate for the table, so it is relearnt in the late passes too, when the cosine lr is low.
    id_w = model.id_emb.weight if model.id_emb is not None and (cfg.get("id_lr") or cfg.get("id_reset_every")) else None
    decay_p = [p for p in model.parameters() if p.ndim >= 2 and p is not id_w]
    other_p = [p for p in model.parameters() if p.ndim < 2]
    groups = [{"params": decay_p, "weight_decay": cfg["weight_decay"]}, {"params": other_p, "weight_decay": 0.0}]
    if id_w is not None:
        groups.append({"params": [id_w], "weight_decay": 0.0, "name": "id"})
    if cfg.get("optimizer") == "muon":
        # Muon for the 2-D hidden weights (avito.optim), AdamW for the rest; muon_lr follows the same cosine schedule
        from avito.optim import Combined, Muon, muon_split
        mu, _ = muon_split(model, {id(id_w)} if id_w is not None else set())
        mu_ids = {id(p) for p in mu}
        for g in groups:
            g["params"] = [p for p in g["params"] if id(p) not in mu_ids]
        opt = Combined(Muon([{"params": mu, "lr_scale": cfg["muon_lr"] / cfg["lr"]}], lr=cfg["muon_lr"],
                            weight_decay=cfg.get("muon_wd", 0.0)),
                       torch.optim.AdamW([g for g in groups if g["params"]], lr=cfg["lr"], fused=True))
        print(f"muon: {sum(p.numel() for p in mu)} parameters in {len(mu)} matrices", flush=True)
    else:
        opt = torch.optim.AdamW(groups, lr=cfg["lr"], fused=True)
    id_reset = int(cfg.get("id_reset_every", 0))

    step, best = 0, -1.0
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
        print(f"resumed at step {step}, best {best:.5f}", flush=True)

    t0 = time.time()
    va = eval_batches("val", cfg["max_hist"], extra=extra_of(cfg))
    print(f"val batches {len(va)} in {time.time() - t0:.0f}s", flush=True)

    def lr_at(s: int) -> float:
        if s < cfg["warmup_steps"]:
            return cfg["lr"] * (s + 1) / cfg["warmup_steps"]
        t = (s - cfg["warmup_steps"]) / max(1, cfg["max_steps"] - cfg["warmup_steps"])
        return cfg["lr"] * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))

    stream = TrainStream("train", cfg["batch_size"], cfg["max_hist"], cfg["max_cands"], cfg["seed"], start_epoch=step,
                         from_ts=cfg.get("train_from_ts", 0), extra=extra_of(cfg))
    loader = DataLoader(stream, batch_size=None, num_workers=cfg["workers"], pin_memory=True, prefetch_factor=4,
                        persistent_workers=True, multiprocessing_context="spawn")  # polars deadlocks after fork
    log = open(out / "log.jsonl", "a")
    t_log, loss_sum, n_sum, feeds = time.time(), 0.0, 0, 0
    val_frac = cfg.get("val_frac", 0.0)
    meta_every = cfg.get("meta_every", 0)
    vs = val_stream(cfg, cfg["seed"]) if val_frac or meta_every else None
    meta = MetaWeights(cfg["meta_lr"], device) if meta_every else None
    feed_w = None
    if cfg.get("feed_weights"):  # importance weights from avito.feed_weights, so that train looks like val
        fw = pl.read_parquet(WORK_DIR / "feed_weights" / f"{cfg['feed_weights']}.parquet")
        # feeds missing from the table (e.g. too short to be scored, or past its max feed_id) keep weight 1
        dense = np.ones(max(int(fw["feed_id"].max()), MAX_FEED_ID) + 1, dtype=np.float32)
        dense[fw["feed_id"].to_numpy()] = fw["w"].to_numpy()
        feed_w = torch.from_numpy(dense).to(device)
        print(f"feed weights {cfg['feed_weights']}: {fw.height} feeds", flush=True)
    mix_rng = np.random.default_rng(cfg["seed"])
    aux_w, aux_sum = cfg.get("aux_hist", 0.0), 0.0
    if aux_w:
        from avito.pretrain_hist import history_task
    model.train()
    for b in loader:
        if step >= cfg["max_steps"]:
            break
        is_val = val_frac > 0 and mix_rng.random() < val_frac
        if is_val:
            b = next(vs)
        for g in opt.param_groups:
            g["lr"] = (cfg["id_lr"] * min(1.0, (step + 1) / cfg["warmup_steps"]) if g.get("name") == "id" and cfg.get("id_lr")
                       else lr_at(step) * g.get("lr_scale", 1.0))
        if id_reset and step and step % id_reset == 0:
            with torch.no_grad():
                model.id_emb.weight.zero_()
                ema.id_emb.weight.zero_()
            opt.state.pop(id_w, None)
            print(f"step {step}: item_id table reset", flush=True)
        d = to_device(b, device)
        if not is_val:
            augment(d, cfg)
        prod_w = cfg.get("prod_aux", 0.0) if not is_val else 0.0
        gr = cfg.get("grad_rev", 0.0) if not is_val else 0.0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if prod_w:
                s, sp = model.train_logits(d, with_prod=True)
            elif gr:
                s, z = model.train_logits(d, with_z=True)
            else:
                s = model(d) if is_val else model.train_logits(d)  # val feeds are randomized: nothing for PAL to explain
        loss_mask, loss_w = (d["c_mask"], None) if is_val else train_loss_inputs(d, cfg)
        if meta is not None:
            loss_w = meta.weights(d["pos"])
        if feed_w is not None and not is_val:
            fw_b = feed_w[d["feed_id"].long().clamp(max=len(feed_w) - 1)][:, None]
            loss_w = fw_b.expand_as(d["y"]) if loss_w is None else loss_w * fw_b
        loss = rank_loss(s, d["y"], loss_mask, loss_w, cfg)
        if prod_w:
            pl_aux = prod_order_loss(sp, d["pos"], d["c_mask"])
            loss = loss + prod_w * pl_aux
            aux_sum += pl_aux.item()
        if gr:
            al = model.adv_logits(z)
            m = d["c_mask"]
            loss = loss + torch.nn.functional.cross_entropy(al[m], bucketize(d["pos"])[m])
        if aux_w and not is_val:
            # auxiliary feedback prediction on the user's own history (avito.pretrain_hist.history_task, hard_neg):
            # a pseudo feed of the next held-out events, target-like sources are positives
            da = history_task(d, cfg.get("aux_k", 16), cfg.get("aux_neg", 32), hard_neg=cfg.get("aux_hard", True))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sa = model(da)
            aux = rank_loss(sa, da["y"], da["c_mask"], None, cfg)
            loss = loss + aux_w * aux
            aux_sum += aux.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        with torch.no_grad():
            dec = min(cfg["ema_decay"], (step + 1) / (step + 10))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - dec)
        step += 1
        loss_sum += loss.item(); n_sum += 1; feeds += d["y"].shape[0]
        if meta is not None and step % meta_every == 0:
            meta.update(meta.similarities(model, d, to_device(next(vs), device), cfg))

        if step % cfg["log_every"] == 0:
            dt = time.time() - t_log
            rec = {"step": step, "loss": loss_sum / n_sum, "lr": lr_at(step), "feeds_per_s": feeds / dt,
                   "vram_gb": torch.cuda.max_memory_allocated() / 2**30, "elapsed": time.time() - t0}
            if aux_w or cfg.get("prod_aux"):
                rec["aux"] = aux_sum / n_sum
                aux_sum = 0.0
            print(json.dumps({k: round(v, 4) for k, v in rec.items()}), flush=True)
            if meta is not None:
                rec["meta_w"] = meta.log_w.exp().tolist()
                print("meta_w", [round(x, 2) for x in rec["meta_w"]], flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            t_log, loss_sum, n_sum, feeds = time.time(), 0.0, 0, 0

        if step % cfg["eval_every"] == 0 or step == cfg["max_steps"]:
            m = val_metrics(predict(ema, va, device))
            m.update(step=step, elapsed=time.time() - t0)
            print("EVAL", json.dumps({k: round(v, 5) for k, v in m.items()}), flush=True)
            log.write(json.dumps({"eval": m}) + "\n"); log.flush()
            # when val feeds are trained on, val_A is not a clean selection signal: keep the last checkpoint instead
            if val_frac or meta is not None or m["val_A"] > best:
                best = m["val_A"]
                torch.save({"ema": ema.state_dict(), "cfg": cfg, "step": step, "metrics": m}, out / "best.pt")
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "step": step, "best": best, "cfg": cfg}, out / "last.pt")
            model.train()
            t_log = time.time()

    ck = torch.load(out / "best.pt", map_location=device)
    ema.load_state_dict(ck["ema"])
    print("best step", ck["step"], ck["metrics"], flush=True)
    vp = predict(ema, va, device)
    vp.select("feed_id", "item_id", "target", "score").write_parquet(out / "oof_val.parquet")
    del va
    te = predict(ema, eval_batches("test", cfg["max_hist"], extra=extra_of(cfg)), device)
    te.select("feed_id", "item_id", pl.col("score").cast(pl.Float32)).write_parquet(out / "pred_test.parquet")
    (out / "run.json").write_text(json.dumps({"config": cfg, "metrics": ck["metrics"], "best_step": ck["step"]}, indent=2))
    print(f"DONE in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
