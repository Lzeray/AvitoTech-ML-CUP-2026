"""Confounding diagnostic for the PAL decomposition (run on gpu-box, ~2 min).

Measures on train batches of a checkpoint: corr(relevance logit, bias logit), corr(relevance logit, prod position)
overall and within feeds. High within-feed corr(s_rel, pos) means the relevance tower leans on prod-position
proxies (f1-f5) that vanish on shuffled eval — the channel GradRev (cfg grad_rev) targets.

    python scripts/analysis/pal_conf.py --run nn_s57_d128_gru_h256_s42 [--batches 30]
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from avito.data import WORK_DIR, item_embeddings, part_files
from avito.nn_data import Part, collate
from avito.nn_model import Ranker, bucketize
from avito.train_nn import extra_of, to_device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="nn_s57_d128_gru_h256_s42")
    ap.add_argument("--batches", type=int, default=30)
    a = ap.parse_args()

    torch.set_num_threads(4)
    device = torch.device("cuda")
    runs = WORK_DIR.parent / "runs"
    ck = torch.load(runs / a.run / "best.pt", map_location=device)
    cfg = ck["cfg"]
    model = Ranker(cfg).to(device).eval()
    model.load_state_dict(ck["ema"])
    extra = extra_of(cfg)
    mm = item_embeddings("train")
    rng = np.random.default_rng(0)
    parts = [Part(f, cfg["max_hist"], extra) for f in part_files("train")[:2]]

    rel, bias, pos, fid = [], [], [], []
    with torch.no_grad():
        for i in range(a.batches):
            p = parts[i % len(parts)]
            ids = rng.choice(p.n, size=min(64, p.n), replace=False)
            d = to_device(collate(p, ids, mm, cfg["max_cands"], rng), device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s_rel = model(d).float()
                s_tr = model.train_logits(d).float()
            m = d["c_mask"]
            rel.append(s_rel[m].cpu().numpy())
            bias.append((s_tr - s_rel)[m].cpu().numpy())
            pos.append(d["pos"][m].cpu().numpy())
            fid.append(np.repeat(d["feed_id"].cpu().numpy(), m.sum(1).cpu().numpy()))
    rel, bias, pos, fid = map(np.concatenate, (rel, bias, pos, fid))

    def corr(x, y):
        return float(np.corrcoef(x, y)[0, 1])

    within = []
    for f in np.unique(fid):
        k = fid == f
        if k.sum() > 5 and rel[k].std() > 1e-6:
            within.append(corr(rel[k], pos[k]))
    buckets = bucketize(torch.tensor(pos)).numpy()
    res = {"run": a.run, "step": ck["step"], "n": int(len(rel)),
           "corr_rel_bias": corr(rel, bias), "corr_rel_pos": corr(rel, pos),
           "within_feed_corr_rel_pos": float(np.mean(within)),
           "bias_by_bucket": [float(bias[buckets == b].mean()) for b in range(9)],
           "rel_by_bucket": [float(rel[buckets == b].mean()) for b in range(9)]}
    print(json.dumps(res, indent=2))
    (runs / f"{Path(a.run).name}_pal_conf.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
