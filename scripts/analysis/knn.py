# Probe: positives of similar users. For each val feed, the K train feeds of OTHER users with the closest history
# profile (decayed mean of normalized history item embeddings); candidate support = similarity of the candidate to the
# positives of those neighbours. Control: K random train feeds (popularity, not personalisation).
import sys, time, numpy as np, polars as pl, torch
import torch.nn.functional as F
from avito.data import part_files, item_embeddings, flat_list

EVERY, H, K, TAU = int(sys.argv[1]) if len(sys.argv) > 1 else 8, 64, 50, 16.0
dev = torch.device("cuda")
W = torch.exp(-torch.arange(H, dtype=torch.float32) / TAU)


def emb(mm, idx):
    out = np.zeros((len(idx), 128), dtype=np.float32)
    ok = idx >= 0
    if ok.any():
        u, inv = np.unique(idx[ok], return_inverse=True)
        out[ok] = np.asarray(mm[u], dtype=np.float32)[inv]
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(n, 1e-6)


def load(split, files, with_pos):
    mm = item_embeddings(split)
    prof, users, feeds, pos_vec, pos_off, cands = [], [], [], [], [0], []
    for f in files:
        cols = ["feed_id", "user_id", "item_id", "item_id__embedding_idx", "history__item_id__embedding_idx"]
        df = pl.read_parquet(f, columns=cols + (["target"] if with_pos or split == "val" else []))
        hv, ho = flat_list(df["history__item_id__embedding_idx"])
        n = df.height
        hl = np.minimum(ho[1:] - ho[:-1], H)
        rows = np.repeat(np.arange(n), hl); cols_ = np.concatenate([np.arange(k) for k in hl]) if n else np.zeros(0, int)
        flat = hv[np.repeat(ho[:-1], hl) + cols_]
        e = emb(mm, flat.astype(np.int64))
        wt = W.numpy()[cols_] * (flat >= 0)
        E = np.zeros((n, H, 128), dtype=np.float32)
        E[rows, cols_] = e * wt[:, None]
        p = E.sum(1); del E
        p /= np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-6)
        prof.append(p.astype(np.float16)); users.append(df["user_id"].to_numpy()); feeds.append(df["feed_id"].to_numpy())
        cv, co = flat_list(df["item_id__embedding_idx"])
        if with_pos:
            y, _ = flat_list(df["target"])
            sel = np.flatnonzero(y > 0)
            pe = emb(mm, cv[sel].astype(np.int64)).astype(np.float16)
            fid = np.searchsorted(co, sel, side="right") - 1
            cnt = np.bincount(fid, minlength=n)
            pos_vec.append(pe); pos_off += list(pos_off[-1] + np.cumsum(cnt))
        else:
            iv, _ = flat_list(df["item_id"]); y, _ = flat_list(df["target"])
            ce = emb(mm, cv.astype(np.int64)).astype(np.float16)
            cands.append((df["feed_id"].to_numpy(), co, iv, y, ce, cv))
    out = dict(prof=np.concatenate(prof), user=np.concatenate(users), feed=np.concatenate(feeds))
    if with_pos:
        out["pos"] = np.concatenate(pos_vec); out["pos_off"] = np.array(pos_off)
    else:
        out["cands"] = cands
    return out


t0 = time.time()
tr_files = part_files("train")[::EVERY]
tr = load("train", tr_files, True)
print(f"train feeds {len(tr['feed'])}, positives {len(tr['pos'])}, {time.time() - t0:.0f}s", flush=True)
va = load("val", part_files("val"), False)
print(f"val feeds {len(va['feed'])}, {time.time() - t0:.0f}s", flush=True)

P = torch.from_numpy(tr["prof"]).to(dev)
Pu = torch.from_numpy(tr["user"].astype(np.int64)).to(dev)
pos = torch.from_numpy(tr["pos"]).to(dev).float()
off = tr["pos_off"]
Q = torch.from_numpy(va["prof"]).to(dev)
Qu = torch.from_numpy(va["user"].astype(np.int64)).to(dev)
nbr, nsim = [], []
for s in range(0, len(Q), 512):
    S = (Q[s:s + 512] @ P.T).float()
    S = S.masked_fill(Qu[s:s + 512, None] == Pu[None, :], -2)
    v, i = S.topk(K, dim=1)
    nbr.append(i.cpu()); nsim.append(v.cpu())
nbr, nsim = torch.cat(nbr).numpy(), torch.cat(nsim).numpy()
print(f"neighbours: top1 sim median {np.median(nsim[:, 0]):.3f}, K-th {np.median(nsim[:, -1]):.3f}, {time.time() - t0:.0f}s", flush=True)
rng = np.random.default_rng(0)

rows = []
qi = 0
for fid, co, iv, y, ce, cv in va["cands"]:
    for j in range(len(fid)):
        a, b = co[j], co[j + 1]
        C = torch.from_numpy(ce[a:b]).to(dev).float()
        out = {}
        for tag, nb, ws in (("knn", nbr[qi], np.clip(nsim[qi], 0, None)), ("rnd", rng.integers(0, len(P), K), np.ones(K))):
            segs = [np.arange(off[n], off[n + 1]) for n in nb]
            lens = np.array([len(x) for x in segs])
            idx = np.concatenate(segs)
            if len(idx) == 0 or ws.sum() == 0:
                for k in ("max", "wmean", "hit", "lme"):
                    out[f"{tag}_{k}"] = np.zeros(b - a, np.float32)
                continue
            Sc = C @ pos[torch.from_numpy(idx).to(dev)].T  # [c, npos]
            grp = torch.from_numpy(np.repeat(np.arange(K), lens)).to(dev)
            mx = torch.full((b - a, K), -1.0, device=dev).scatter_reduce(1, grp.expand(b - a, -1), Sc, "amax")
            has = torch.from_numpy(lens > 0).to(dev)
            w = torch.from_numpy(ws.astype(np.float32)).to(dev) * has
            lme = torch.zeros((b - a, K), device=dev).scatter_add(1, grp.expand(b - a, -1), torch.exp((Sc - 1) / 0.1))
            lme = torch.log(lme / torch.from_numpy(np.maximum(lens, 1)).to(dev).float() + 1e-9) * 0.1 + 1
            den = w.sum().clamp(min=1e-6)
            out[f"{tag}_max"] = (mx.masked_fill(~has, -1)).amax(1).cpu().numpy()
            out[f"{tag}_wmean"] = ((mx.clamp(min=0) * w).sum(1) / den).cpu().numpy()
            out[f"{tag}_hit"] = (((mx > 0.95).float() * w).sum(1) / den).cpu().numpy()
            out[f"{tag}_lme"] = ((lme.masked_fill(~has, 0) * w).sum(1) / den).cpu().numpy()
        miss = cv[a:b] < 0
        r = {"feed_id": np.full(b - a, fid[j], np.int32), "item_id": iv[a:b].astype(np.int32), "target": y[a:b]}
        for k, v in out.items():
            v = v.copy(); v[miss] = 0; r[k] = v.astype(np.float32)
        rows.append(pl.DataFrame(r))
        qi += 1
d = pl.concat(rows)
d.write_parquet("/mnt/data/avito-mlcup/work/knn_val.parquet")
print(f"done {d.height} rows, {time.time() - t0:.0f}s", flush=True)
for k in [c for c in d.columns if c.startswith(("knn", "rnd"))]:
    t = d.with_columns(pl.col(k).qcut(5, allow_duplicates=True).alias("q")).group_by("q").agg(pl.col("target").gt(0).mean().alias("ctr"), pl.len()).sort("q")
    print(k, [round(x, 4) for x in t["ctr"].to_list()])
