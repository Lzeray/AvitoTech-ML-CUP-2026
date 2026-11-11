# Test-time augmentation on the pre-fine-tune d128 s42 (it never saw val): mean of n passes with history dropout /
# f noise vs a single clean pass. Paired per-feed comparison with halves.
import numpy as np, polars as pl, torch
from avito.data import WORK_DIR, part_files
from avito.nn_data import eval_batches
from avito.nn_model import Ranker
from avito.train_nn import augment, to_device
from avito.metric import ndcg_per_feed
from avito.splits import half_a
dev = torch.device("cuda")
ck = torch.load(WORK_DIR.parent / "runs" / "nn_s23_d128_b64_lr5e4_s42" / "best.pt", map_location=dev)
m = Ranker(dict(ck["cfg"], head_fp32=True)).to(dev); m.load_state_dict(ck["ema"]); m.eval()
va = eval_batches("val", 256)
def run(cfg, n, seed=0):
    torch.manual_seed(seed)
    fid, item, y, sc = [], [], [], []
    with torch.no_grad():
        for b in va:
            d = to_device(b, dev)
            acc = 0
            for k in range(n):
                dd = dict(d)
                if cfg: augment(dd, cfg)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    s = m(dd).float()
                mu = (s * d["c_mask"]).sum(1, keepdim=True) / d["c_mask"].sum(1, keepdim=True)
                sd = (((s - mu) * d["c_mask"]) ** 2).sum(1, keepdim=True).div(d["c_mask"].sum(1, keepdim=True)).sqrt()
                acc = acc + (s - mu) / (sd + 1e-6)
            mm = b["c_mask"]
            sc.append((acc / n).cpu()[mm].numpy()); fid.append(np.repeat(b["feed_id"].numpy(), mm.sum(1).numpy()))
            y.append(b["y"][mm].numpy())
    f, s, y = np.concatenate(fid), np.concatenate(sc), np.concatenate(y)
    return ndcg_per_feed(f, s, y)
uf, base = run(None, 1)
u = pl.concat([pl.read_parquet(p, columns=["feed_id", "user_id"]) for p in part_files("val")]).sort("feed_id")
half = half_a(u["user_id"].to_numpy()[np.searchsorted(u["feed_id"].to_numpy(), uf)])
print(f"clean {base.mean():.5f}", flush=True)
for name, cfg, n in (("hist_drop 0.1 x8", {"aug_hist_drop": 0.1}, 8), ("hist_drop 0.2 x8", {"aug_hist_drop": 0.2}, 8),
                     ("emb_drop .05 + f_noise .05 + hist .1 x8", {"aug_hist_drop": 0.1, "aug_emb_drop": 0.05, "aug_f_noise": 0.05}, 8)):
    _, p = run(cfg, n)
    e = p - base; ci = e[np.random.default_rng(0).integers(0, len(e), (2000, len(e)))].mean(1)
    print(f"{name:40s} {p.mean():.5f} d {e.mean():+.5f} [{np.quantile(ci,.025):+.5f},{np.quantile(ci,.975):+.5f}] A {e[half].mean():+.5f} B {e[~half].mean():+.5f}", flush=True)
