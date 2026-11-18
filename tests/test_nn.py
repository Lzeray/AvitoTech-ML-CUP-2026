import itertools
import math

import pytest

torch = pytest.importorskip("torch")

from avito.pretrain_hist import history_task  # noqa: E402
from avito.nn_model import N_BASE, N_BUCKETS, RANK_COLS, Z_COLS, GradRev, Ranker, bucketize, lambda_loss, listwise_loss, numeric_features, prod_order_loss, set_pl_loss, train_loss_inputs  # noqa: E402

CFG = {"d": 16, "heads": 2, "dropout": 0.0, "hist_tokens": 8, "hist_layers": 1, "cand_layers": 1, "use_pal": True}


def batch(b=3, c=6, h=10):
    g = torch.Generator().manual_seed(0)
    c_mask = torch.ones(b, c, dtype=torch.bool)
    c_mask[1, 4:] = False
    h_mask = torch.ones(b, h, dtype=torch.bool)
    h_mask[1, 5:] = False
    h_mask[2] = False  # user without history
    c_miss = torch.zeros(b, c, dtype=torch.bool)
    c_miss[0, 1] = True
    h_miss = torch.zeros(b, h, dtype=torch.bool)
    h_miss[0, 0] = True
    c_emb = torch.randint(-127, 127, (b, c, 128), generator=g, dtype=torch.int8)
    c_emb[c_miss] = 0
    h_emb = torch.randint(-127, 127, (b, h, 128), generator=g, dtype=torch.int8)
    h_emb[h_miss] = 0
    d = dict(
        c_mask=c_mask, h_mask=h_mask, c_miss=c_miss, h_miss=h_miss, c_emb=c_emb, h_emb=h_emb,
        user=torch.randint(-127, 127, (b, 128), generator=g, dtype=torch.int8),
        c_cat=torch.randint(1, 54, (b, c), generator=g), h_cat=torch.randint(1, 54, (b, h), generator=g),
        h_type=torch.randint(1, 11, (b, h), generator=g), h_src=torch.randint(0, 31, (b, h), generator=g),
        f=torch.rand(b, c, 5, generator=g), pos=torch.randint(0, 300, (b, c), generator=g),
    )
    for k in ("c_cat", "pos"):
        d[k] = d[k] * c_mask
    d["f"] = d["f"] * c_mask[..., None]
    for k in ("h_cat", "h_type", "h_src"):
        d[k] = d[k] * h_mask
    return d


def test_numeric_shape_finite_and_rank_range():
    d = batch()
    x = numeric_features(d)
    assert x.shape == (3, 6, N_BASE + Z_COLS + RANK_COLS)
    assert torch.isfinite(x).all()
    assert (x[~d["c_mask"]] == 0).all()
    r = x[..., -RANK_COLS:]
    assert r.min() >= 0 and r.max() <= 1
    # f1 rank of the fully valid feed 0 is exactly the percentile of f1
    expected = d["f"][0, :, 0].argsort().argsort().float() / 5
    assert torch.allclose(r[0, :, 0], expected)
    # padded feed 1 has 4 valid candidates: ranks are a permutation of 0, 1/3, 2/3, 1
    assert torch.allclose(r[1, :4, 0].sort().values, torch.tensor([0, 1 / 3, 2 / 3, 1.0]))


def test_rank_ties_do_not_depend_on_candidate_order():
    d = batch()
    d["f"][0, :, 0] = 0.5  # all tied: the rank must not encode the position
    r = numeric_features(d)[..., -RANK_COLS:]
    assert torch.allclose(r[0, :, 0], torch.full((6,), 0.5))


def test_loss_single_positive_is_softmax_ce():
    s = torch.tensor([[2.0, 0.0, 1.0, 99.0]])
    y = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    m = torch.tensor([[True, True, True, False]])
    want = -(0.0 - math.log(math.exp(2) + 1 + math.exp(1)))
    assert listwise_loss(s, y, m).item() == pytest.approx(want, abs=1e-5)


def test_model_equivariant_ignores_padding_and_pal_only_in_training():
    torch.manual_seed(0)
    model = Ranker(CFG).eval()
    d = batch()
    s = model(d)
    assert torch.isfinite(s).all()
    # shuffling candidates shuffles the scores
    perm = torch.tensor([1, 0, 3, 2, 5, 4])
    d2 = dict(d)
    for k in ("c_mask", "c_miss", "c_emb", "c_cat", "f", "pos"):
        d2[k] = d[k][:, perm]
    assert torch.allclose(model(d2), s[:, perm], atol=1e-4)
    # extra padding changes nothing for valid candidates
    d3 = {k: (v[1:2]) for k, v in d.items()}
    d4 = {k: v[1:2, :4] if k in ("c_mask", "c_miss", "c_emb", "c_cat", "f", "pos") else v[1:2] for k, v in d.items()}
    assert torch.allclose(model(d3)[0, :4], model(d4)[0], atol=1e-4)
    # PAL shifts training logits and is absent at inference
    torch.nn.init.constant_(model.pal.weight, 1.0)
    assert torch.allclose(model.train_logits(d)[d["c_mask"]], s[d["c_mask"]] + 1.0, atol=1e-4)


def test_train_loss_inputs_defaults_keep_the_old_loss():
    d = batch()
    d["y"] = (d["pos"] % 5 == 0).float() * d["c_mask"]
    s = torch.rand(d["y"].shape)
    mask, w = train_loss_inputs(d, {})
    assert mask is d["c_mask"] and w is None
    torch.manual_seed(0)  # the loss orders tied positives at random
    new = listwise_loss(s, d["y"], mask, w)
    torch.manual_seed(0)
    assert new == listwise_loss(s, d["y"], d["c_mask"])


def test_neg_tail_drops_only_negatives_far_below_the_last_positive():
    d = batch()
    d["c_mask"] = torch.ones(1, 4, dtype=torch.bool)
    d["pos"] = torch.tensor([[0, 3, 10, 50]])
    d["y"] = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    mask, _ = train_loss_inputs(d, {"neg_tail": 10})
    assert mask.tolist() == [[True, True, True, False]]


def test_ipw_weights_grow_with_position_and_are_clipped():
    d = batch()
    d["pos"] = torch.tensor([[0, 3, 299]])
    d["c_mask"] = torch.ones(1, 3, dtype=torch.bool)
    d["y"] = torch.zeros(1, 3)
    _, w = train_loss_inputs(d, {"ipw_eta": 0.5, "ipw_clip": 10.0})
    assert torch.allclose(w, torch.tensor([[1.0, 2.0, 10.0]]))


def test_lambda_loss_prefers_positive_on_top_and_ignores_masked():
    y = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    m = torch.tensor([[True, True, True, False]])
    good = lambda_loss(torch.tensor([[3.0, 1.0, 0.0, 9.0]]), y, m)
    bad = lambda_loss(torch.tensor([[0.0, 1.0, 3.0, 9.0]]), y, m)
    assert good < bad
    # the masked candidate must not change anything
    assert lambda_loss(torch.tensor([[3.0, 1.0, 0.0, -9.0]]), y, m) == good


def test_lambda_loss_gradient_pushes_the_positive_up():
    s = torch.tensor([[0.0, 1.0, 2.0]], requires_grad=True)
    lambda_loss(s, torch.tensor([[1.0, 0.0, 0.0]]), torch.ones(1, 3, dtype=torch.bool)).backward()
    assert s.grad[0, 0] < 0 < s.grad[0, 2]


def test_meta_buckets_and_update_keep_ratios_bounded():
    from avito.meta_weights import N_BUCKETS, MetaWeights, bucketize

    assert bucketize(torch.tensor([0, 1, 2, 3, 4, 127, 128, 299])).tolist() == [0, 1, 2, 2, 3, 7, 8, 8]
    m = MetaWeights(lr=10.0, device="cpu")
    sim = torch.zeros(N_BUCKETS)
    sim[0] = 1.0
    for _ in range(100):
        m.update(sim)
    w = m.weights(torch.tensor([0, 200]))
    assert w[0] > w[1] and w.max() <= 20.0 + 1e-3


def test_meta_similarities_run_end_to_end():
    from avito.meta_weights import N_BUCKETS, MetaWeights

    cfg = dict(d=32, heads=2, dropout=0.0, hist_tokens=8, hist_layers=1, cand_layers=1, use_pal=True)
    model = Ranker(cfg)
    d = batch()
    d["y"] = (d["pos"] % 3 == 0).float() * d["c_mask"]
    with torch.autocast("cpu", enabled=False):
        import avito.meta_weights as mw

        real = torch.autocast
        mw.torch.autocast = lambda *a, **k: real("cpu", enabled=False)
        try:
            sim = MetaWeights(0.1, "cpu").similarities(model, d, d, cfg)
        finally:
            mw.torch.autocast = real
    assert sim.shape == (N_BUCKETS,) and torch.isfinite(sim).all() and sim.abs().sum() > 0


def test_pal_cat_changes_train_logits_only():
    cfg = dict(d=32, heads=2, dropout=0.0, hist_tokens=8, hist_layers=1, cand_layers=1, use_pal=True, pal_cat=True)
    model = Ranker(cfg).eval()
    d = batch()
    with torch.no_grad():
        before = model(d).clone()
        same = model.train_logits(d).clone()
        model.pal_cat.weight.fill_(1.0)
        assert torch.equal(model(d), before)
        assert torch.allclose(model.train_logits(d), same + 1.0)


def test_terminal_weight_changes_only_the_last_shown_candidate():
    b = {"c_mask": torch.ones(1, 3, dtype=torch.bool), "pos": torch.tensor([[0, 5, 40]]), "y": torch.tensor([[1.0, 0.0, 1.0]]),
         "terminal": torch.tensor([[False, False, True]])}
    _, w = train_loss_inputs(b, {"terminal_weight": 0.0})
    assert w.tolist() == [[1.0, 1.0, 0.0]]
    assert train_loss_inputs(b, {})[1] is None


def test_zero_terminal_weight_removes_that_positive_from_the_loss():
    s = torch.tensor([[2.0, 0.0, -1.0]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    y = torch.tensor([[1.0, 0.0, 1.0]])
    w = torch.tensor([[1.0, 1.0, 0.0]])
    # the order among positives is random, so the other positive may or may not still compete
    options = [-torch.log_softmax(s, -1)[0, 0].item(), -torch.log_softmax(s[:, :2], -1)[0, 0].item()]
    for seed in range(6):
        torch.manual_seed(seed)
        loss = listwise_loss(s, y, mask, w).item()
        assert min(abs(loss - x) for x in options) < 1e-5


def test_pal_terminal_changes_train_logits_only():
    cfg = dict(d=32, heads=2, dropout=0.0, hist_tokens=8, hist_layers=1, cand_layers=1, use_pal=True, pal_terminal=True)
    model = Ranker(cfg).eval()
    b = batch()
    b["pos"] = torch.zeros_like(b["c_cat"])
    b["terminal"] = torch.zeros_like(b["c_mask"])
    b["terminal"][0, 0] = True
    with torch.no_grad():
        model.pal_terminal.fill_(1.5)
        d = model.train_logits(b) - model(b)
    assert abs(d[0, 0].item() - 1.5) < 1e-3
    assert d[0, 1:].abs().max().item() < 1e-3


def _task_batch():
    b = batch(b=4, c=6, h=30)
    b["h_mask"][:] = True
    b["h_mask"][2, 8:] = False
    b["h_miss"][:] = False
    b["h_src"][:] = 1
    b["h_type"][:] = 1
    b["h_cat"][:] = 1
    b["h_emb"] = torch.randint(-127, 127, (4, 30, 128), generator=torch.Generator().manual_seed(1), dtype=torch.int8)
    return b


def test_history_task_positives_are_new_events_and_the_context_is_older():
    b = _task_batch()
    b["h_emb"][0, 20] = b["h_emb"][0, 0]  # the same item again, deeper in the history
    torch.manual_seed(3)
    d = history_task(b, k=4, n_neg=8)
    assert d["y"][:, 4:].sum() == 0 and d["y"][:, :4].sum() > 0
    assert torch.equal(d["y"].bool(), d["y"].bool() & d["c_mask"])
    assert d["f"].abs().sum() == 0 and d["user"].abs().sum() == 0
    for r in range(4):
        ctx = d["h_emb"][r][d["h_mask"][r]]
        for c in d["c_emb"][r][d["c_mask"][r]]:
            assert not (ctx == c).all(-1).any(), "a candidate must not occur in the context"
    # the context is a contiguous older part of the same history
    n = int(d["h_mask"][1].sum())
    assert torch.equal(d["h_emb"][1][:n], b["h_emb"][1][30 - n:])


def test_history_task_runs_through_the_model_and_short_histories_have_no_positives():
    b = _task_batch()
    b["h_mask"][3, 5:] = False
    d = history_task(b, k=4, n_neg=8)
    assert d["y"][3].sum() == 0
    s = Ranker(CFG)(d)
    assert s.shape == d["c_mask"].shape and torch.isfinite(s).all()


def _two_feeds():
    s = torch.tensor([[2.0, 1.0, 0.5, -1.0, 0.0], [0.3, -0.2, 1.5, 0.7, 0.1]])
    y = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 1.0, 0.0]])
    return s, y, torch.ones_like(s, dtype=torch.bool)


def test_set_pl_with_one_positive_is_softmax_ce():
    s, y, m = _two_feeds()
    expected = -torch.log_softmax(s[0], 0)[0]
    assert set_pl_loss(s[:1], y[:1], m[:1], orders=4).item() == pytest.approx(expected.item(), abs=1e-5)
    assert listwise_loss(s[:1], y[:1], m[:1], norm="idcg").item() == pytest.approx(expected.item(), abs=1e-5)


def test_set_pl_matches_the_exact_likelihood_of_three_positives():
    s, y, m = _two_feeds()
    v = s[1].double().exp()
    total = 0.0
    for i, j, k in itertools.permutations([0, 2, 3]):
        total += v[i] / v.sum() * v[j] / (v.sum() - v[i]) * v[k] / (v.sum() - v[i] - v[j])
    torch.manual_seed(0)
    # the mean over random orders is the sum over the 3! permutations divided by 3!; "feed" divides the feed by 3 positives
    got = set_pl_loss(s[1:], y[1:], m[1:], norm="feed", orders=20000).item() * 3
    assert got == pytest.approx(-math.log(total) + math.log(6), abs=0.02)


def test_losses_do_not_depend_on_candidate_order():
    s, y, m = _two_feeds()
    p = torch.tensor([4, 3, 2, 1, 0])
    torch.manual_seed(0)
    assert set_pl_loss(s, y, m, orders=20000).item() == pytest.approx(set_pl_loss(s[:, p], y[:, p], m, orders=20000).item(), abs=0.03)
    many = lambda a, b: sum(listwise_loss(a, b, m, norm="idcg").item() for _ in range(3000)) / 3000  # noqa: E731
    assert many(s, y) == pytest.approx(many(s[:, p], y[:, p]), abs=0.03)


def test_idcg_norm_gives_a_multi_positive_feed_less_weight_per_positive():
    s, y, m = _two_feeds()
    w = torch.ones_like(s)
    torch.manual_seed(0)
    by_batch = listwise_loss(s, y, m, w)
    torch.manual_seed(0)
    by_idcg = listwise_loss(s, y, m, w, norm="idcg")
    assert by_idcg.item() != pytest.approx(by_batch.item(), abs=1e-3)
    assert set_pl_loss(s.clone().requires_grad_(), y, m).requires_grad


def test_pos_input_uses_constant_position_without_pos():
    cfg = dict(d=32, heads=2, dropout=0.0, hist_tokens=8, hist_layers=1, cand_layers=1, use_pal=True,
               pos_input=True, pos_infer=5)
    model = Ranker(cfg).eval()
    d = batch()
    with torch.no_grad():
        model.pos_in.weight.normal_()
        no_pos = {k: v for k, v in d.items() if k != "pos"}
        const = dict(d, pos=torch.full_like(d["pos"], 5))
        assert torch.allclose(model(no_pos), model(const))
        assert not torch.allclose(model(d), model(const))


def test_head_fp32_gives_float32_scores_under_bf16_autocast():
    cfg = dict(d=32, heads=2, dropout=0.0, hist_tokens=8, hist_layers=1, cand_layers=1, use_pal=True, head_fp32=True)
    model = Ranker(cfg).eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        s = model(batch())
    assert s.dtype == torch.float32


def test_sem_ids_codes_and_model(tmp_path, monkeypatch):
    import avito.data
    from avito.semantic_ids import kmeans
    monkeypatch.setattr(avito.data, "WORK_DIR", tmp_path)
    g = torch.Generator().manual_seed(0)
    x = torch.nn.functional.normalize(torch.randn(500, 128, generator=g), dim=-1)
    c1 = kmeans(x, 8, 5, 0)
    c2 = kmeans(x - c1[((x[:, None] - c1[None]) ** 2).sum(-1).argmin(-1)], 8, 5, 1)
    (tmp_path / "semantic_ids").mkdir()
    torch.save({"centroids": torch.stack([c1, c2])}, tmp_path / "semantic_ids" / "rq.pt")
    model = Ranker(dict(CFG, sem_ids="rq.pt")).eval()
    d = batch()
    codes = model.sem_codes(d["c_emb"], d["c_miss"])
    assert codes.shape == (3, 6, 2)
    assert codes[0, 1].tolist() == [8, 8]  # missing embedding -> extra code
    assert (codes[~d["c_miss"]] < 8).all()
    # level 1 is the nearest centroid of the normalized vector
    v = torch.nn.functional.normalize(d["c_emb"][2, 0].float(), dim=-1)
    assert codes[2, 0, 0] == ((v[None] - c1) ** 2).sum(-1).argmin()
    s = model(d)
    assert torch.isfinite(s).all()
    assert "sem_cent" in model.state_dict()
    # the codes matter: changing a level embedding changes the scores
    torch.nn.init.normal_(model.sem[0].weight, std=1.0)
    assert not torch.allclose(model(d), s)


def test_history_task_hard_negatives_keep_non_target_events_as_negatives():
    b = _task_batch()
    b["h_src"][:, 1::2] = 2  # every other event comes from a non-target source
    torch.manual_seed(3)
    soft = history_task(b, k=6, n_neg=8)
    torch.manual_seed(3)
    hard = history_task(b, k=6, n_neg=8, hard_neg=True)
    assert torch.equal(soft["y"], hard["y"]), "the positives do not change"
    t_soft, t_hard = soft["c_mask"][:, :6], hard["c_mask"][:, :6]
    assert (t_hard & ~t_soft).any(), "non-target held-out events enter as candidates"
    assert (hard["y"][:, :6][t_hard & ~t_soft] == 0).all()
    assert torch.equal(hard["y"].bool(), hard["y"].bool() & hard["c_mask"])


def test_time_emb_hour_and_weekend_and_zero_start():
    model = Ranker(dict(CFG, time_emb=True)).eval()
    base = Ranker(CFG).eval()
    base.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("t_")})
    # 2026-09-26 00:30 MSK is a Saturday (val starts Tue 2026-09-22 00:00 MSK = 1790024400 - 48 s)
    sat = 1790024448 + 4 * 86400 + 1800
    d = dict(batch(), ts=torch.tensor([sat, sat - 2 * 86400, sat + 13 * 3600]))
    with torch.no_grad():
        assert torch.allclose(model(d), base(d))  # zero-initialised: same as the plain model
        model.t_hour.weight.copy_(torch.arange(24.0)[:, None].expand(24, 16))
        model.t_wend.weight.copy_(torch.tensor([0.0, 100.0])[:, None].expand(2, 16))
        e = model.time_emb(d["ts"])[:, 0]
    assert e.tolist() == [100.0 + 0, 0.0 + 0, 100.0 + 13]  # Sat 00h, Thu 00h, Sat 13h


def test_id_emb_lookup_zero_start_and_unknown_ids(tmp_path, monkeypatch):
    import numpy as np
    import avito.data
    monkeypatch.setattr(avito.data, "WORK_DIR", tmp_path)
    (tmp_path / "item_vocab").mkdir()
    np.save(tmp_path / "item_vocab" / "v.npy", np.array([5, 9, 20], dtype=np.int32))
    model = Ranker(dict(CFG, id_vocab="v", id_dim=4, id_drop=0.0)).eval()
    base = Ranker(CFG).eval()
    base.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("id_")})
    d = batch()
    d["item_id"] = torch.tensor([[5, 9, 20, 7, 0, 5]] * 3, dtype=torch.int32) * d["c_mask"]
    d["h_item"] = torch.full(d["h_mask"].shape, 9, dtype=torch.int32) * d["h_mask"]
    assert model.id_rows(d["item_id"])[0].tolist() == [1, 2, 3, 0, 0, 1]  # 7 is not in the vocabulary, 0 is "no id"
    with torch.no_grad():
        assert torch.allclose(model(d), base(d))  # zero table: same as the plain model
        model.id_emb.weight[2:].normal_()  # rows of ids 9 and 20; row 1 (id 5) and row 0 stay zero
        s = model(d)
    assert not torch.allclose(s, base(d))
    assert model.id_emb.weight[0].abs().sum() == 0
    # dropping in training maps ids to row 0
    model.train(); model.id_drop = 1.0
    assert (model.id_rows(d["item_id"]) == 0).all()


def test_prod_order_loss_prefers_the_production_order_and_ignores_padding():
    pos = torch.tensor([[0, 1, 2, 3, 0], [5, 2, 9, 0, 0]])
    mask = torch.tensor([[True, True, True, True, False], [True, True, True, False, False]])
    good = torch.tensor([[3.0, 2.0, 1.0, 0.0, 9.0], [2.0, 3.0, 1.0, 7.0, 7.0]])  # higher score = earlier position
    bad = torch.tensor([[0.0, 1.0, 2.0, 3.0, -9.0], [2.0, 1.0, 3.0, -7.0, 7.0]])
    assert prod_order_loss(good, pos, mask) < prod_order_loss(bad, pos, mask)
    # the padding scores do not matter
    g2 = good.clone(); g2[0, 4] = -50.0; g2[1, 3:] = 123.0
    assert torch.allclose(prod_order_loss(good, pos, mask), prod_order_loss(g2, pos, mask))
    # exact value for one feed of two candidates: -log softmax of the first
    s = torch.tensor([[1.0, 0.0]]); p = torch.tensor([[0, 1]]); m = torch.ones(1, 2, dtype=torch.bool)
    assert torch.allclose(prod_order_loss(s, p, m), -(torch.log_softmax(s, 1)[0, 0] + 0.0) / 2)


def test_prod_aux_head_only_in_train_logits_and_num_keep_masks_features():
    d = batch()
    d["terminal"] = torch.zeros_like(d["c_mask"])
    model = Ranker(dict(CFG, prod_aux=0.3)).eval()
    s, sp = model.train_logits(d, with_prod=True)
    assert s.shape == sp.shape == d["c_mask"].shape and torch.isfinite(sp).all()
    assert torch.allclose(model(d), model(d, return_z=True)[0])
    masked = Ranker(dict(CFG, num_keep="f")).eval()
    assert masked.num_mask.sum() == 5 + 3 + 5 + 5
    # with the mask, changing a similarity column (u_cos, column 5) does not change the scores
    from avito import nn_model
    orig = nn_model.numeric_features
    try:
        nn_model.numeric_features = lambda b: orig(b)
        a = masked(d)
        nn_model.numeric_features = lambda b: orig(b) + torch.nn.functional.one_hot(torch.tensor(5), orig(b).shape[-1]) * 3.0
        assert torch.allclose(masked(d), a)
        nn_model.numeric_features = lambda b: orig(b) + torch.nn.functional.one_hot(torch.tensor(0), orig(b).shape[-1]) * 3.0
        assert not torch.allclose(masked(d), a)
    finally:
        nn_model.numeric_features = orig


def test_pal_drop_switches_the_position_term_off_per_feed_in_training_only():
    d = batch()
    d["terminal"] = torch.zeros_like(d["c_mask"])
    model = Ranker(dict(CFG, pal_drop=1.0))
    torch.nn.init.normal_(model.pal.weight)
    model.train()
    torch.manual_seed(0)
    s_train = model.train_logits(d)
    torch.manual_seed(0)
    s_plain = model(d)
    assert torch.allclose(s_train, s_plain)  # p=1: no position term at all
    model.pal_drop = 0.0
    torch.manual_seed(0)
    assert not torch.allclose(model.train_logits(d), s_plain)


def test_cross_pw_zero_start_equivariant_and_counts_matches():
    torch.manual_seed(0)
    model = Ranker(dict(CFG, cross_pw=True)).eval()
    base = Ranker(CFG).eval()
    base.load_state_dict({k: v for k, v in model.state_dict().items() if ".cross_pw." not in k})
    d = batch()
    with torch.no_grad():
        assert torch.allclose(model(d), base(d))  # zero-initialised output layer: the plain model
        for blk in model.c_blocks:
            torch.nn.init.normal_(blk.cross_pw.out.weight, std=0.5)
        s = model(d)
    assert not torch.allclose(s, base(d))
    perm = torch.tensor([1, 0, 3, 2, 5, 4])
    d2 = dict(d)
    for k in ("c_mask", "c_miss", "c_emb", "c_cat", "f", "pos"):
        d2[k] = d[k][:, perm]
    with torch.no_grad():
        assert torch.allclose(model(d2), s[:, perm], atol=1e-4)
    # unlike softmax, pointwise attention to a memory of k identical tokens grows with k
    a = Ranker(dict(CFG, cross_pw=True)).c_blocks[0].cross_pw.eval()
    torch.nn.init.normal_(a.out.weight)
    x, mem = torch.randn(1, 1, 16), torch.randn(1, 1, 16).expand(1, 4, 16)
    m1, m4 = torch.tensor([[True, False, False, False]]), torch.ones(1, 4, dtype=torch.bool)
    with torch.no_grad():
        y1, y4 = a(x, mem, m1) - a.out.bias, a(x, mem, m4) - a.out.bias
    assert torch.allclose(y4, 4 * y1, atol=1e-5)


def test_extra_feats_zero_start_equivariant_and_used():
    from avito.nn_model import extra_inputs
    torch.manual_seed(0)
    cfg = dict(CFG, extra_feats=["df_u_ps", "df_pop"], extra_scale=[1e-3, 1e-2])
    model = Ranker(cfg).eval()
    base = Ranker(CFG).eval()
    base.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("x_num.")})
    d = batch()
    d["x_extra"] = torch.rand(d["c_mask"].shape + (2,)) * 1e-2 * d["c_mask"][..., None]
    with torch.no_grad():
        assert torch.allclose(model(d), base(d))  # zero-initialised output: the plain model
        torch.nn.init.normal_(model.x_num.proj.weight, std=0.5)
        s = model(d)
    assert not torch.allclose(s, base(d))
    perm = torch.tensor([1, 0, 3, 2, 5, 4])
    d2 = dict(d)
    for k in ("c_mask", "c_miss", "c_emb", "c_cat", "f", "pos", "x_extra"):
        d2[k] = d[k][:, perm]
    with torch.no_grad():
        assert torch.allclose(model(d2), s[:, perm], atol=1e-4)
    x = extra_inputs(d["x_extra"], d["c_mask"], torch.tensor([1e-3, 1e-2]))
    assert x.shape == d["c_mask"].shape + (6,)
    assert torch.isfinite(x).all() and (x[~d["c_mask"]] == 0).all()


def test_ft_feats_follow_extra_feats_and_start_from_the_checkpoint():
    torch.manual_seed(0)
    cfg0 = dict(CFG, extra_feats=["df_u_ps"], extra_scale=[1e-3])
    base = Ranker(cfg0).eval()
    torch.nn.init.normal_(base.x_num.proj.weight, std=0.5)  # the train-time extra input is in use
    cfg = dict(cfg0, ft_feats=["knn:a", "knn:b"], ft_scale=[1.0, 1.0])
    model = Ranker(cfg).eval()
    fresh, state = model.state_dict(), base.state_dict()
    assert set(fresh) - set(state) and all(k.startswith("ft_num.") for k in set(fresh) - set(state))
    model.load_state_dict({**fresh, **state})
    d = batch()
    d["x_extra"] = torch.rand(d["c_mask"].shape + (3,)) * d["c_mask"][..., None]
    with torch.no_grad():
        ref = base(dict(d, x_extra=d["x_extra"][..., :1]))
        assert torch.allclose(model(d), ref)  # the fine-tune inputs start at zero
        torch.nn.init.normal_(model.ft_num.proj.weight, std=0.5)
        assert not torch.allclose(model(d), ref)
        d2 = dict(d, x_extra=d["x_extra"].clone())
        d2["x_extra"][..., 0] = 0  # the first column feeds x_num, not ft_num
        assert not torch.allclose(model(d2), model(d))


@pytest.mark.parametrize("kind", ["hist_gru", "hist_lstm"])
def test_hist_gru_ignores_padding_and_runs_without_attention_blocks(kind):
    torch.manual_seed(0)
    cfg = dict(CFG, hist_layers=0, **{kind: True})
    model = Ranker(cfg).eval()
    assert isinstance(model.h_gru.gru, torch.nn.LSTM if kind == "hist_lstm" else torch.nn.GRU)
    assert model.h_gru is not None and len(model.h_blocks) == 0
    d = batch()
    with torch.no_grad():
        s = model(d)
        d2 = dict(d, h_emb=d["h_emb"].clone())
        pad = ~d["h_mask"]
        d2["h_emb"][pad] = 7  # garbage under the padding
        assert torch.allclose(model(d2), s, atol=1e-5)
        d3 = dict(d, h_mask=torch.zeros_like(d["h_mask"]))  # no history at all: the user token alone
        assert torch.isfinite(model(d3)).all()
    s.sum().backward() if s.requires_grad else None


def test_ssd_quadratic_form_matches_the_recurrence():
    from avito.nn_model import SSD
    torch.manual_seed(0)
    b, L, d, heads, n = 2, 9, 8, 2, 3
    m = SSD(d, heads, n).double()
    x, Bm, Cm = torch.randn(b, L, d).double(), torch.randn(b, L, n).double(), torch.randn(b, L, n).double()
    dt = torch.rand(b, L, heads).double() * 0.5
    dt[1, 6:] = 0  # masked tail: no decay, no write
    x[1, 6:] = 0
    y = m.mix(x, Bm, Cm, dt)
    A = -torch.exp(m.A_log)
    P = d // heads
    ref = torch.zeros_like(y)
    for i in range(b):
        state = torch.zeros(heads, P, n).double()
        for t in range(L):
            xt = x[i, t].view(heads, P)
            state = torch.exp(dt[i, t] * A)[:, None, None] * state + (dt[i, t][:, None] * xt)[..., None] * Bm[i, t]
            ref[i, t] = ((state * Cm[i, t]).sum(-1) + m.D[:, None] * xt).reshape(d)
    assert torch.allclose(y, ref, atol=1e-9)


def test_hist_ssd_ignores_padding():
    torch.manual_seed(0)
    cfg = dict(CFG, hist_ssd=True, hist_layers=0)
    model = Ranker(cfg).eval()
    assert model.h_ssd is not None
    d = batch()
    with torch.no_grad():
        s = model(d)
        d2 = dict(d, h_emb=d["h_emb"].clone())
        d2["h_emb"][~d["h_mask"]] = 7
        assert torch.allclose(model(d2), s, atol=1e-5)
        assert torch.isfinite(model(dict(d, h_mask=torch.zeros_like(d["h_mask"])))).all()


def test_muon_orthogonalises_and_combined_round_trips():
    from avito.optim import Combined, Muon, muon_split, newton_schulz
    torch.manual_seed(0)
    g = torch.randn(64, 16)
    sv = torch.linalg.svdvals(newton_schulz(g).float())
    assert sv.min() > 0.5 and sv.max() < 1.3
    model = Ranker(dict(CFG, hist_gru=True))
    mu, rest = muon_split(model, set())
    emb = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Embedding)}
    assert mu and all(p.ndim == 2 and id(p) not in emb for p in mu) and all(id(p) in emb or p.ndim != 2 or min(p.shape) < 8 for p in rest)
    opt = Combined(Muon([{"params": mu, "lr_scale": 40.0}], lr=0.02), torch.optim.AdamW(rest, lr=5e-4))
    out = model(batch()).sum()
    out.backward()
    w0 = mu[0].detach().clone()
    opt.step()
    assert not torch.equal(w0, mu[0])
    sd = opt.state_dict()
    opt2 = Combined(Muon([{"params": mu, "lr_scale": 40.0}], lr=0.02), torch.optim.AdamW(rest, lr=5e-4))
    opt2.load_state_dict(sd)
    assert len(opt2.param_groups) == len(opt.param_groups) and opt2.param_groups[0]["lr_scale"] == 40.0


def test_grad_rev_reverses_and_scales_gradient():
    x = torch.randn(4, 8, requires_grad=True)
    GradRev.apply(x, 0.6).sum().backward()
    assert torch.allclose(x.grad, -0.6 * torch.ones_like(x))


def test_grad_rev_head_and_reversed_trunk_gradient():
    assert Ranker(CFG).adv_head is None
    model = Ranker({**CFG, "grad_rev": 0.6})
    d = batch()
    s, z = model.train_logits(d, with_z=True)
    al = model.adv_logits(z)
    assert al.shape == (d["pos"].shape[0], d["pos"].shape[1], N_BUCKETS)
    m = d["c_mask"]
    torch.nn.functional.cross_entropy(al[m], bucketize(d["pos"])[m]).backward()
    assert model.adv_head[0].weight.grad is not None
    assert model.c_emb.weight.grad is not None
