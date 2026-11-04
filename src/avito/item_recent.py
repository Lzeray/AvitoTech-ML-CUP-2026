"""Item signals from train, split by day and by the source of history events: recent shows, shrunken CTR, velocity.

Train only, for val and test alike: val has too few feeds to fill recency windows, and mixing it in would change the
meaning of the features between the two. The gap to test is longer than the gap to val, so check the transfer with
--drop-last-days 5, which rebuilds val features with about the test gap: from the last train day to the mean feed day
it gives 9 days on val against 8.5 on test. 4 is wrong here, train has no feeds on 15.09 and the last day would be empty.

    python -m avito.item_recent --split val
    python -m avito.item_recent --split val --drop-last-days 5 --name val_gap
    python -m avito.item_recent --split test
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import argparse
import time

import numpy as np
import polars as pl

from avito.data import WORK_DIR, flat_list, part_files

HIGH_INTENT = np.array([0, 1, 3, 10])  # event_source codes with target share 0.76-0.86, the others 0.03-0.13
HIST_EVENTS = 30  # newest events of every feed, to limit counting one event in many feeds


def build(item: np.ndarray, cat: np.ndarray, hour: np.ndarray, sh, cl, hi, lo, cat_s, cat_c, cat_h, last: int) -> dict[str, np.ndarray]:
    """Features for candidate rows. sh, cl, hi, lo are [items, days], item holds row indices into them."""
    s, c, h, l = sh[item], cl[item], hi[item], lo[item]
    window = lambda a, k: a[:, max(last - k + 1, 0):last + 1].sum(1)
    tot, clk = s.sum(1), c.sum(1)
    h_tot, l_tot = h.sum(1), l.sum(1)
    cat_p = cat_c.sum(1) / np.maximum(cat_s.sum(1), 1)
    prior = cat_p[cat]
    return {
        "i_shows": np.log1p(tot), "i_shows1": np.log1p(window(s, 1)), "i_shows3": np.log1p(window(s, 3)),
        "i_shows7": np.log1p(window(s, 7)), "i_vel1": np.log((window(s, 1) + 1) / (tot + 10)),
        "i_vel3": np.log((window(s, 3) + 1) / (tot + 10)),
        # ages in days before the end of the stats, comparable between splits; unseen items are older than any seen one
        "i_first": np.where(tot > 0, last - (s > 0).argmax(1), last + 1).astype(np.float32),
        "i_last": np.where(tot > 0, (s[:, ::-1] > 0).argmax(1), last + 1).astype(np.float32),
        "i_seen": (tot > 0).astype(np.float32), "i_clicks": np.log1p(clk), "i_clicks3": np.log1p(window(c, 3)),
        "i_ctr20": (clk + 20 * prior) / (tot + 20), "i_ctr100": (clk + 100 * prior) / (tot + 100),
        "i_ctr_rel": (clk + 50 * prior) / (tot + 50) / np.maximum(prior, 1e-6),
        "i_ctr3": (window(c, 3) + 20 * prior) / (window(s, 3) + 20),
        "h_hi": np.log1p(h_tot), "h_lo": np.log1p(l_tot), "h_hi3": np.log1p(window(h, 3)), "h_lo3": np.log1p(window(l, 3)),
        "h_hi_vel": np.log((window(h, 3) + 1) / (h_tot + 10)), "h_share": (h_tot + 1) / (h_tot + l_tot + 2),
        "h_per_show": np.log((h_tot + 1) / (tot + 10)),
        "c_ctr": prior, "c_hour": cat_h[cat, hour, 1] / np.maximum(cat_h[cat, hour, 0], 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--name", default=None)
    ap.add_argument("--step", type=int, default=1, help="use every n-th train part")
    ap.add_argument("--drop-last-days", type=int, default=0)
    a = ap.parse_args()

    meta = ["feed_id", "user_id", "timestamp", "item_id", "category_id"]
    has_target = a.split == "val"
    va = pl.concat([pl.read_parquet(f, columns=meta + (["target"] if has_target else [])) for f in part_files(a.split)]).explode(
        "item_id", "category_id", *(["target"] if has_target else []))
    ids = va["item_id"].unique().sort().to_numpy()
    lut = np.full(int(ids.max()) + 2, -1, np.int32)
    lut[ids] = np.arange(len(ids), dtype=np.int32)
    files = part_files("train")[:: a.step]
    t0 = time.time()
    days = np.concatenate([pl.read_parquet(f, columns=["timestamp"])["timestamp"].to_numpy() // 86400 for f in files])
    day0, last = int(days.min()), int(days.max() - days.min())
    last -= a.drop_last_days
    nd = last + 1
    shape = (len(ids), nd)
    sh, cl, hi, lo = (np.zeros(shape, np.float32) for _ in range(4))
    cat_s, cat_c, cat_h = np.zeros((256, nd)), np.zeros((256, nd)), np.zeros((256, 24, 2))

    def index(v: np.ndarray) -> np.ndarray:
        ok = v < len(lut)
        return np.where(ok, lut[np.where(ok, v, 0)], -1)

    for n, f in enumerate(files):
        df = pl.read_parquet(f, columns=["timestamp", "item_id", "category_id", "target", "history__item_id", "history__event_source"])
        ts = df["timestamp"].to_numpy()
        iv, off = flat_list(df["item_id"])
        rep = np.diff(off)
        d = np.repeat(ts // 86400 - day0, rep)
        keep = d <= last
        tv = flat_list(df["target"])[0].astype(np.float32)[keep]
        cv = flat_list(df["category_id"])[0].astype(np.int64)[keep] + 128
        hr = np.repeat((ts % 86400) // 3600, rep)[keep]
        d = d[keep]
        idx = index(iv[keep])
        np.add.at(cat_s, (cv, d), 1)
        np.add.at(cat_c, (cv, d), tv)
        np.add.at(cat_h, (cv, hr, 0), 1)
        np.add.at(cat_h, (cv, hr, 1), tv)
        q = idx >= 0
        np.add.at(sh, (idx[q], d[q]), 1)
        np.add.at(cl, (idx[q], d[q]), tv[q])
        hv, hoff = flat_list(df["history__item_id"])
        hs = flat_list(df["history__event_source"])[0].astype(np.int64)
        feed = np.repeat(np.arange(len(ts)), np.diff(hoff))
        sel = (np.arange(len(hv)) - hoff[:-1][feed]) < HIST_EVENTS
        hd = ts[feed[sel]] // 86400 - day0
        sel_keep = hd <= last
        hidx = index(hv[sel][sel_keep])
        high = np.isin(hs[sel][sel_keep], HIGH_INTENT)
        hd = hd[sel_keep]
        q = hidx >= 0
        np.add.at(hi, (hidx[q & high], hd[q & high]), 1)
        np.add.at(lo, (hidx[q & ~high], hd[q & ~high]), 1)
        if n % 64 == 0:
            print(f"{n}/{len(files)} {time.time() - t0:.0f}s", flush=True)

    item = lut[va["item_id"].to_numpy()]
    cat = va["category_id"].to_numpy().astype(np.int64) + 128
    hour = (va["timestamp"].to_numpy() % 86400) // 3600
    feats = build(item, cat, hour, sh, cl, hi, lo, cat_s, cat_c, cat_h, last)
    print(f"candidates with train history: {float(feats['i_seen'].mean()):.3f}", flush=True)
    keys = ["feed_id", "item_id", "user_id", "timestamp"] + (["target"] if has_target else [])
    res = va.select(keys).with_columns(*[pl.Series(k, v.astype(np.float32)) for k, v in feats.items()])
    out = WORK_DIR / "item_recent"
    out.mkdir(parents=True, exist_ok=True)
    res.write_parquet(out / f"{a.name or a.split}.parquet")
    print(res.shape, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
