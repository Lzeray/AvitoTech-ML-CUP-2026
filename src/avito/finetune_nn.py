"""Fine-tune a train-stream checkpoint on val, whose feeds are randomized exactly like test. K-fold by user.

Every epoch is scored out-of-fold, so the curve shows whether val feeds add anything on top of the train stream.
With --predict-test the model is then refit on the whole val for the best epoch count and predicts test.
With --bag-test the refit is replaced by bagging: each fold model (trained without its own fold) predicts test at
the common best epoch, and pred_test is the mean of their within-feed z-scores (variance reduction over the single
refit; the val OOF curve stays the honest estimate, the bag itself can only be judged on test).

    python -m avito.finetune_nn --run nn_v1 --name nn_v1_ft --lr 1e-4 --epochs 6 [--predict-test | --refit-only]

--train-mix r adds r train batches (biased, with PAL and the train loss of the config) per val batch, so the model keeps
the train stream while it adapts to val. r may be fractional.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import argparse
import copy
import json
import time

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

from avito.blend_z import zmean
from avito.data import WORK_DIR, item_embeddings, part_files
from avito.metric import ndcg
from avito.nn_data import Part, TrainStream, collate, eval_batches
from avito.nn_model import Ranker, rank_loss, train_loss_inputs
from avito.splits import user_folds
from avito.train_nn import extra_of, predict, to_device


def train_stream(cfg: dict, seed: int, feeds: np.ndarray | None = None):
    """Endless train batches for --train-mix, from data workers (only `feeds` when given)."""
    stream = TrainStream("train", cfg["batch_size"], cfg["max_hist"], cfg["max_cands"], seed, feeds=feeds, extra=extra_of(cfg))
    return iter(DataLoader(stream, batch_size=None, num_workers=4, pin_memory=True, prefetch_factor=4,
                           persistent_workers=True, multiprocessing_context="spawn"))  # polars deadlocks after fork


def train_epochs(state: dict, cfg: dict, parts: list[Part], mm, keep: list[np.ndarray], a, device, seed: int, tr=None):
    """Yield the EMA model after each epoch, training on the feeds selected by `keep` (one bool mask per part).

    With a.train_mix > 0, `tr` yields train batches that are mixed in between the val batches."""
    rng = np.random.default_rng(seed)
    mix_rng = np.random.default_rng([seed, 1])  # separate, so that without --train-mix the val batches stay as before
    torch.manual_seed(seed)
    model = Ranker(cfg).to(device)
    model.load_state_dict(state)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    if model.id_emb is not None:  # val items recur across user folds: a trainable id table could carry labels between them
        model.id_emb.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    # the fine-tune-only inputs start from zero, the plain fine-tune lr would barely move them
    new = {id(p) for p in model.ft_num.parameters()} if model.ft_num is not None else set()
    groups = [{"params": [p for p in params if id(p) not in new], "base_lr": a.lr}]
    if new:
        groups.append({"params": [p for p in params if id(p) in new], "base_lr": a.ft_lr})
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=cfg["weight_decay"], fused=True)
    step = 0
    for _ in range(a.epochs):
        chunks = []
        for i, m in enumerate(keep):
            ids = rng.permutation(np.flatnonzero(m))
            chunks += [(i, ids[s:s + a.batch_size]) for s in range(0, len(ids), a.batch_size)]
        model.train()
        order = []
        for j in rng.permutation(len(chunks)):
            order.append(j)
            n_tr = int(a.train_mix) + int(mix_rng.random() < a.train_mix - int(a.train_mix))
            order += [-1] * n_tr
        for j in order:
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * min(1.0, (step + 1) / a.warmup)
            if j < 0:
                d, is_tr = to_device(next(tr), device), True
            else:
                i, ids = chunks[j]
                d, is_tr = to_device(collate(parts[i], ids, mm, cfg["max_cands"], rng), device), False

            def batch_loss():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    s = model.train_logits(d) if is_tr else model(d)  # no PAL on val: randomized, no position bias
                if is_tr:
                    mask, w = train_loss_inputs(d, cfg)
                    return rank_loss(s, d["y"], mask, w, cfg)
                return rank_loss(s, d["y"], d["c_mask"], None, cfg)

            opt.zero_grad(set_to_none=True)
            loss = batch_loss()
            loss.backward()
            if a.sam > 0:
                # SAM (Foret et al., ICLR 2021): the gradient is taken again at the worst point of a ball of radius
                # a.sam around the weights, and that gradient updates the original weights (flat minima)
                with torch.no_grad():
                    gn = torch.norm(torch.stack([p.grad.norm() for p in params if p.grad is not None]))
                    eps = [p.grad * (a.sam / (gn + 1e-12)) if p.grad is not None else None for p in params]
                    for p, e in zip(params, eps):
                        if e is not None:
                            p.add_(e)
                opt.zero_grad(set_to_none=True)
                batch_loss().backward()
                with torch.no_grad():
                    for p, e in zip(params, eps):
                        if e is not None:
                            p.sub_(e)
            torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
            opt.step()
            with torch.no_grad():
                dec = min(a.ema, (step + 1) / (step + 10))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - dec)
            step += 1
        yield ema


def soup_state(base: dict, ft: dict, alpha: float) -> dict:
    """WiSE-FT / model soup (Wortsman et al., ICML 2022): theta = alpha * fine-tuned + (1 - alpha) * train-stream
    weights. The two checkpoints are the same architecture a few epochs apart, so the linear path between them is
    meaningful; on a 3-day val fine-tune it acts as a shrinkage towards the pretrained model and damps the OOD damage."""
    out = {}
    for k, v in ft.items():
        b = base.get(k)
        if b is None or not v.is_floating_point():
            out[k] = v
        else:
            out[k] = (alpha * v.float() + (1.0 - alpha) * b.float()).to(v.dtype)
    return out


def refit_and_predict(state: dict, cfg: dict, parts: list[Part], mm, a, device, out, tr=None) -> None:
    keep = [np.ones(p.n, dtype=bool) for p in parts]
    for ema in train_epochs(state, cfg, parts, mm, keep, a, device, a.seed + a.folds, tr):
        pass
    if a.soup and a.soup_test:
        ema.load_state_dict(soup_state(state, ema.state_dict(), a.soup))
    torch.save({"cfg": cfg, "ema": ema.state_dict(), "epochs": a.epochs}, out / "refit.pt")  # the model behind pred_test
    te = predict(ema, eval_batches("test", cfg["max_hist"], extra=extra_of(cfg)), device)
    te.select("feed_id", "item_id", pl.col("score").cast(pl.Float32)).write_parquet(out / "pred_test.parquet")


def bag_and_predict(fold_states: dict, best: int, cfg: dict, device, out) -> None:
    """Bagging of the fold models instead of the single refit: every fold model saw 4/5 of val, so their test
    predictions average out the fine-tune noise (the ft gain is ~0.0008, of the same order as its variance)."""
    model = Ranker(cfg).to(device)
    te = eval_batches("test", cfg["max_hist"], extra=extra_of(cfg))
    dfs = []
    for k, states in sorted(fold_states.items()):
        model.load_state_dict(states[best])
        df = predict(model, te, device)
        df.select("feed_id", "item_id", pl.col("score").cast(pl.Float32)).write_parquet(out / f"pred_test_fold{k}.parquet")
        dfs.append(df)
    zmean(dfs).write_parquet(out / "pred_test.parquet")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir with best.pt to start from")
    ap.add_argument("--name", required=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scratch", action="store_true", help="random init instead of the checkpoint: randomized feeds only")
    ap.add_argument("--predict-test", action="store_true")
    ap.add_argument("--train-mix", type=float, default=0.0, help="train batches per val batch")
    ap.add_argument("--train-feeds", default="", help="parquet with feed_id, p_random (avito.random_feeds): mix in only these")
    ap.add_argument("--p-min", type=float, default=0.8, help="with --train-feeds: keep feeds with p_random >= this")
    ap.add_argument("--refit-only", action="store_true", help="skip CV: refit on all of val for --epochs and predict test")
    ap.add_argument("--set", nargs="*", default=[], help="override model cfg keys, e.g. pos_infer=10 head_fp32=true")
    ap.add_argument("--ft-lr", type=float, default=1e-3, help="lr of the fine-tune-only inputs (cfg ft_feats)")
    ap.add_argument("--sam", type=float, default=0.0, help="SAM radius rho (0 = plain AdamW steps)")
    ap.add_argument("--soup", type=float, default=0.0, help="WiSE-FT weight of the fine-tuned model (0 = off, 0.5 = half soup)")
    ap.add_argument("--soup-test", action="store_true", help="also use the soup weights for the refit / test prediction")
    ap.add_argument("--bag-test", action="store_true", help="with --predict-test: bag the fold models instead of refit")
    a = ap.parse_args()
    if a.bag_test and (not a.predict_test or a.refit_only):
        ap.error("--bag-test requires --predict-test and no --refit-only")

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    runs = WORK_DIR.parent / "runs"
    out = runs / a.name
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(runs / a.run / "best.pt", map_location=device)
    cfg, state = ck["cfg"], ck["ema"]
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = json.loads(v)
    if a.scratch:
        torch.manual_seed(a.seed)
        state = Ranker(cfg).to(device).state_dict()
    if cfg.get("ft_feats"):  # their zero-initialised projection is not in the checkpoint
        fresh = Ranker(cfg).to(device).state_dict()
        added = set(fresh) - set(state)
        assert all(k.startswith("ft_num.") for k in added), added
        state = {**fresh, **state}

    t0 = time.time()
    va = eval_batches("val", cfg["max_hist"], extra=extra_of(cfg))
    parts = [Part(f, cfg["max_hist"], extra_of(cfg)) for f in part_files("val")]
    mm = item_embeddings("val")
    part_folds = [user_folds(p.user_id, a.folds, a.seed) for p in parts]
    feeds = None
    if a.train_feeds:
        feeds = pl.read_parquet(a.train_feeds).filter(pl.col("p_random") >= a.p_min)["feed_id"].to_numpy()
        print(f"train mix limited to {len(feeds)} feeds with p_random >= {a.p_min}", flush=True)
    tr = train_stream(cfg, a.seed + 1000, feeds) if a.train_mix > 0 else None

    base = Ranker(cfg).to(device)
    base.load_state_dict(state)
    df = predict(base, va, device)
    del base
    fid, tgt = df["feed_id"].to_numpy(), df["target"].to_numpy()
    row_fold = user_folds(df["user_id"].to_numpy(), a.folds, a.seed)
    base_ndcg = ndcg(fid, df["score"].to_numpy(), tgt)
    print(f"start {a.run} step {ck['step']}: val NDCG {base_ndcg:.5f}", flush=True)

    if a.refit_only:
        refit_and_predict(state, cfg, parts, mm, a, device, out, tr)
        print(f"DONE refit {a.epochs} epochs in {time.time() - t0:.0f}s", flush=True)
        return

    log = open(out / "log.jsonl", "a")
    oof = np.zeros((a.epochs, df.height), dtype=np.float32)
    oof_soup = np.zeros_like(oof) if a.soup else None
    soup_model = Ranker(cfg).to(device) if a.soup else None
    fold_states = {} if a.bag_test else None  # fold -> epoch -> EMA weights on CPU, for the test-time bag
    for k in range(a.folds):
        keep = [f != k for f in part_folds]
        mask = row_fold == k
        f_base = ndcg(fid[mask], df["score"].to_numpy()[mask], tgt[mask])
        for e, ema in enumerate(train_epochs(state, cfg, parts, mm, keep, a, device, a.seed + k, tr)):
            s = predict(ema, va, device)["score"].to_numpy()
            oof[e, mask] = s[mask]
            if fold_states is not None:
                fold_states.setdefault(k, {})[e] = {t: v.detach().to("cpu", copy=True) for t, v in ema.state_dict().items()}
            rec = {"fold": k, "epoch": e + 1, "ndcg": ndcg(fid[mask], s[mask], tgt[mask]), "base": f_base,
                   "elapsed": time.time() - t0}
            if soup_model is not None:
                soup_model.load_state_dict(soup_state(state, ema.state_dict(), a.soup))
                ss = predict(soup_model, va, device)["score"].to_numpy()
                oof_soup[e, mask] = ss[mask]
                rec["soup"] = ndcg(fid[mask], ss[mask], tgt[mask])
            print(json.dumps({x: round(v, 5) for x, v in rec.items()}), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()

    curve = [ndcg(fid, oof[e], tgt) for e in range(a.epochs)]
    best = int(np.argmax(curve))
    print("OOF by epoch", [round(c, 5) for c in curve], f"(start {base_ndcg:.5f})", flush=True)
    df.select("feed_id", "item_id", "target").with_columns(score=pl.Series(oof[best])).write_parquet(out / "oof_val.parquet")
    curve_soup = None
    if oof_soup is not None:
        curve_soup = [ndcg(fid, oof_soup[e], tgt) for e in range(a.epochs)]
        bs = int(np.argmax(curve_soup))
        print(f"soup alpha {a.soup} OOF by epoch", [round(c, 5) for c in curve_soup], f"best {curve_soup[bs]:.5f}", flush=True)
        df.select("feed_id", "item_id", "target").with_columns(score=pl.Series(oof_soup[bs])).write_parquet(
            out / "oof_val_soup.parquet")

    if a.predict_test:
        if a.bag_test:
            bag_and_predict(fold_states, best, cfg, device, out)
        else:
            a.epochs = best + 1
            refit_and_predict(state, cfg, parts, mm, a, device, out, tr)

    (out / "run.json").write_text(json.dumps({"args": vars(a), "start": a.run, "start_ndcg": base_ndcg, "oof_by_epoch": curve,
                                              "best_epoch": best + 1, "val_all": curve[best],
                                              "oof_soup_by_epoch": curve_soup, "bag_test": a.bag_test}, indent=2))
    print(f"DONE in {time.time() - t0:.0f}s best epoch {best + 1} OOF {curve[best]:.5f} (start {base_ndcg:.5f})", flush=True)


if __name__ == "__main__":
    main()
