# Diffusion variants on val: (1) time-decayed edges exp(-(cutoff - first_ts) / tau); (2) click edges for the second hop
# (users who share history items with the feed -> items they clicked in train feeds). Single NDCG, record + w z(.).
import numpy as np, polars as pl, scipy.sparse as sp, time
from avito import diffusion as D
from avito.data import flat_list, part_files
from avito.metric import ndcg_per_feed
from avito.splits import half_a
t0 = time.time()
K = ["feed_id", "item_id"]; R = "/mnt/data/avito-mlcup/runs/"; W = "/mnt/data/avito-mlcup/work/"
S = D.load_split("val")
c_all, h_all = S["c_flat"], S["h_flat"]
universe = np.unique(np.concatenate([c_all, h_all]))
VAL0 = 1790024400  # 2026-09-22 00:00 MSK = 2026-09-21 21:00 UTC
U, I, T = D.load_edges(["train"])
users = np.flatnonzero(np.bincount(U)); uidx = np.full(U.max() + 1, -1, np.int64); uidx[users] = np.arange(len(users))
deg_u_all = np.bincount(U)[users].astype(np.float32)
lut = np.full(max(int(I.max()), int(universe.max())) + 1, -1, np.int32); lut[universe] = np.arange(len(universe), dtype=np.int32)
it = lut[I]; keep = it >= 0
eu, ei, et = uidx[U[keep]], it[keep], T[keep]
print(f"edges in universe {len(eu)}, {time.time()-t0:.0f}s", flush=True)
# click edges: (user, clicked candidate) of train feeds
clk = []
for f in part_files("train"):
    d = pl.read_parquet(f, columns=["user_id", "item_id", "target"]).filter(pl.col("user_id") != 0).explode("item_id", "target").filter(pl.col("target") > 0)
    clk.append(d.select("user_id", "item_id").unique())
clk = pl.concat(clk).unique()
cu, ci = clk["user_id"].to_numpy(), clk["item_id"].to_numpy()
ok = (cu < len(uidx)) & (ci < len(lut))
cu, ci = uidx[cu[ok]], lut[ci[ok]]
ok = (cu >= 0) & (ci >= 0)
cu, ci = cu[ok], ci[ok]
YT = sp.csr_matrix((np.ones(len(cu), np.float32), (ci, cu)), shape=(len(universe), len(users)))
deg_y = np.maximum(np.asarray(YT.sum(0)).ravel(), 1).astype(np.float32)
print(f"click edges in universe {YT.nnz}, candidates with a click edge {(np.diff(YT.indptr) > 0)[np.unique(lut[c_all])].mean():.3f}, {time.time()-t0:.0f}s", flush=True)

def run(XT1, XT2, inv_du2, deg_i1, deg_i2):
    """first hop over XT1 (history items -> users), second over XT2 (users -> candidates), ProbS on the u weighting"""
    out = []
    for s in range(0, len(S["feed_id"]), 64):
        fb = np.arange(s, min(s + 64, len(S["feed_id"])))
        cands = [lut[c_all[S["c_off"][j]:S["c_off"][j + 1]]] for j in fb]
        hists = []
        for j in fb:
            q = np.unique(lut[h_all[S["h_off"][j]:S["h_off"][j + 1]]]); hists.append((q, np.ones(len(q))))
        b = len(fb); off = np.cumsum([0] + [len(c) for c in cands])
        if sum(len(h) for h, _ in hists) == 0:
            out.append(np.zeros(off[-1])); continue
        hb, hinv = np.unique(np.concatenate([h for h, _ in hists]), return_inverse=True)
        cb, cinv = np.unique(np.concatenate(cands), return_inverse=True)
        cols = np.concatenate([np.full(len(h), j) for j, (h, _) in enumerate(hists)])
        Wt = sp.csr_matrix((1.0 / np.maximum(deg_i1[hb[hinv]], 1e-9), (cols, hinv)), shape=(b, len(hb)))
        St = ((Wt @ XT1[hb]).tocsr() @ XT2[cb].multiply(inv_du2[None, :]).tocsr().T).toarray()
        out.append(St[np.repeat(np.arange(b), np.diff(off)), cinv])
    return np.concatenate(out)

feats = {}
X1 = sp.csr_matrix((np.ones(len(eu), np.float32), (ei, eu)), shape=(len(universe), len(users)))
deg1 = np.asarray(X1.sum(1)).ravel()
feats["base_u_ps"] = run(X1, X1, 1 / deg_u_all, deg1, deg1)
for tau_d in (2.0, 5.0):
    w = np.exp(-(VAL0 - et) / (tau_d * 86400.0)).astype(np.float32)
    Xd = sp.csr_matrix((w, (ei, eu)), shape=(len(universe), len(users)))
    degd = np.asarray(Xd.sum(1)).ravel()
    # user degree with the same decay over all their items
    wu = np.bincount(uidx[U], weights=np.exp(-(VAL0 - T) / (tau_d * 86400.0)), minlength=len(users)).astype(np.float32)
    feats[f"decay{tau_d:g}d"] = run(Xd, Xd, 1 / np.maximum(wu, 1e-6), degd, degd)
    print(f"decay {tau_d}, {time.time()-t0:.0f}s", flush=True)
feats["click_hop"] = run(X1, YT, 1 / deg_y, deg1, deg1)
print(f"features done, {time.time()-t0:.0f}s", flush=True)

d = pl.DataFrame({"feed_id": np.repeat(S["feed_id"], np.diff(S["c_off"])), "item_id": c_all, **{k: v.astype(np.float32) for k, v in feats.items()}})
d.write_parquet(W + "covis/val_diffusion_var.parquet")
B = [f"nn_s14_d64_b64_s{s}_ft" for s in (42, 43, 44)]; Dm = [f"nn_s23_d128_b64_lr5e4_s{s}_ft" for s in (42, 43, 44)]
Sm = [f"nn_s23_d128_b64_lr5e4_s{s}_ft2e5" for s in (45, 46, 47, 48)]
pool = B + Dm + Sm + ["cb_v1"]
v = pl.read_parquet(W + "features_v1/val", columns=["feed_id", "item_id", "user_id", "target"])
for r in pool:
    v = v.join(pl.read_parquet(R + r + "/oof_val.parquet").select(*K, pl.col("score").alias(r)), on=K, validate="1:1")
v = v.join(pl.read_parquet(W + "covis/val_all_w5.parquet").select(*K, "cv_log", "pos_log"), on=K, validate="1:1")
names = list(feats)
d = d.with_columns([(pl.col(c) / pl.col(c).filter(pl.col(c) > 0).median()).log1p().alias(c) for c in names])
v = v.join(d, on=K, validate="1:1").sort("feed_id", maintain_order=True)
cols = pool + ["cv_log", "pos_log"] + names
v = v.with_columns([((pl.col(c) - pl.col(c).mean().over("feed_id")) / (pl.col(c).std().over("feed_id") + 1e-9)).fill_nan(0).alias("z_" + c) for c in cols])
f, y = v["feed_id"].to_numpy(), v["target"].to_numpy()
uf, start = np.unique(f, return_index=True); half = half_a(v["user_id"].to_numpy()[start])
Z = {c: v["z_" + c].to_numpy().astype(float) for c in cols}
pf = lambda s: ndcg_per_feed(f, s, y)[1]
rec = sum(Z[x] for x in B + Dm + Sm) / 10 + .1 * Z["cb_v1"] + .05 * Z["cv_log"] + .05 * Z["pos_log"]
rp = pf(rec); print(f"record {rp.mean():.5f}")
for c in names:
    raw = v[c].to_numpy()
    print(f"{c:12s} coverage {(raw > 0).mean():.3f} single {pf(raw + 1e-9 * np.random.default_rng(0).random(len(raw))).mean():.5f} corr(base_u_ps) {np.corrcoef(Z[c], Z['base_u_ps'])[0,1]:.3f}", flush=True)
    for w in (0.03, 0.05, 0.08):
        e = pf(rec + w * Z[c]) - rp; ci = e[np.random.default_rng(0).integers(0, len(e), (400, len(e)))].mean(1)
        print(f"   +{w} z  d {e.mean():+.5f} [{np.quantile(ci,.025):+.5f},{np.quantile(ci,.975):+.5f}] A {e[half].mean():+.5f} B {e[~half].mean():+.5f}", flush=True)
