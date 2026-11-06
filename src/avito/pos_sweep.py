"""For a model trained with pos_input: score val with each constant inference position k, pick k on half A.

    python -m avito.pos_sweep --run nn_s29_d128_pos_s42 --ks 0 1 2 3 5 8 10 15 20 30

Also reports the mean of the z-scored predictions over a range of k (an average over "attention levels").
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl
import torch

from avito.data import WORK_DIR
from avito.metric import ndcg
from avito.nn_data import eval_batches
from avito.nn_model import Ranker
from avito.train_nn import predict, val_metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=[0, 1, 2, 3, 5, 8, 10, 15, 20, 30])
    a = ap.parse_args()
    device = torch.device("cuda")
    ck = torch.load(WORK_DIR.parent / "runs" / a.run / "best.pt", map_location=device)
    cfg = ck["cfg"]
    assert cfg.get("pos_input"), "not a pos_input run"
    model = Ranker(cfg).to(device)
    model.load_state_dict(ck["ema"])
    va = eval_batches("val", cfg["max_hist"])
    res, zs = {}, {}
    df = None
    for k in a.ks:
        model.pos_infer = k
        df = predict(model, va, device)
        res[k] = val_metrics(df)
        zs[k] = df.select(((pl.col("score") - pl.col("score").mean().over("feed_id"))
                           / (pl.col("score").std().over("feed_id") + 1e-9)).fill_nan(0)).to_series().to_numpy()
        print(f"k={k:3d} " + " ".join(f"{n}={v:.5f}" for n, v in res[k].items()), flush=True)
    best = max(res, key=lambda k: res[k]["val_A"])
    print(f"best k on A: {best} -> B {res[best]['val_B']:.5f}, all {res[best]['val_all']:.5f}", flush=True)
    f, y = df["feed_id"].to_numpy(), df["target"].to_numpy()
    for lo, hi in ((2, 10), (3, 15), (5, 20)):
        ks = [k for k in a.ks if lo <= k <= hi]
        s = np.mean([zs[k] for k in ks], 0)
        print(f"mean z over k in {ks}: {ndcg(f, s, y):.5f}", flush=True)
    (WORK_DIR.parent / "runs" / a.run / "pos_sweep.json").write_text(
        json.dumps({"results": {str(k): v for k, v in res.items()}, "best_k_on_A": best}, indent=2))


if __name__ == "__main__":
    main()
