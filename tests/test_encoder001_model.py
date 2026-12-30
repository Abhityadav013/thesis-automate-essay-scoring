"""Numerical checks required by ENCODER-001 Amendment A1, on a tiny randomly initialised DeBERTa-v2 model (no pretrained weights)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from encoder001_model import (EssayRegressor, accumulate_gradients, build_optimizer, build_scheduler, disable_dropout, fit_standardiser, from_z,  # noqa: E402
                              make_batch, optimiser_step, pool_essays, pool_essays_via_chunk_means, select_epoch, select_learning_rate, set_seed, to_z)
from encoder001_tokenization import CLS, PAD, SEP, TokenisationError, UNK, chunk_ids, chunk_sizes, count_unknown, validate_ids  # noqa: E402
from transformers import DebertaV2Config, DebertaV2Model  # noqa: E402

TOL = 1e-9


def tiny_model(dropout=0.1, dtype=torch.float64, seed=0):
    set_seed(seed)
    cfg = DebertaV2Config(vocab_size=200, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, max_position_embeddings=64,
                          relative_attention=True, position_buckets=32, norm_rel_ebd="layer_norm", share_att_key=True, pos_att_type=["p2c", "c2p"],
                          position_biased_input=False, type_vocab_size=0, hidden_dropout_prob=dropout, attention_probs_dropout_prob=dropout)
    m = EssayRegressor(DebertaV2Model(cfg), hidden=32, head_dropout=dropout).to(dtype)
    return m


def essays(n, seed=1, lo=3, hi=22):
    rng = np.random.RandomState(seed)
    return [list(map(int, rng.randint(4, 199, rng.randint(lo, hi)))) for _ in range(n)]


def grads(model):
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


# ------------------------------------------------------------------ chunking --
def test_chunks_lose_nothing_and_are_near_equal():
    for L in (1, 5, 6, 7, 12, 13, 510, 511, 1020, 1021, 1776):
        sizes = chunk_sizes(L, 510)
        assert sum(sizes) == L and max(sizes) <= 510 and max(sizes) - min(sizes) <= 1
    ids = list(range(10, 40))
    ch = chunk_ids(ids, 7)
    assert [t for c in ch for t in c] == ids and len(ch) == 5 and max(map(len, ch)) <= 7


def test_invalid_ids_and_empty_input_are_errors_but_unknown_tokens_are_not():
    with pytest.raises(TokenisationError, match="empty"):
        validate_ids([])
    with pytest.raises(TokenisationError, match="out of range"):
        validate_ids([5, -1])
    with pytest.raises(TokenisationError, match="out of range"):
        validate_ids([5, 128100])
    validate_ids([UNK, 5, UNK, 127999])                      # legitimate unknown tokens never raise
    assert count_unknown([UNK, 5, UNK, 7]) == 2


def test_direct_tokenizer_matches_stored_reference_ids_on_synthetic_cases():
    ref_path = ROOT / "results" / "encoder001_checks" / "reference_tokenization_raw.json"
    spm_path = ROOT / "data" / "tokenizers" / "microsoft__deberta-v3-base" / "spm.model"
    if not ref_path.is_file() or not spm_path.is_file():
        pytest.skip("reference results or pinned spm.model not present")
    from encoder001_tokenization import DirectTokenizer
    d = DirectTokenizer(spm_path)
    ref = json.loads(ref_path.read_text())["synthetic"]
    cases = json.loads((ROOT / "results" / "encoder001_checks" / "tokenization_synthetic_cases.json").read_text())
    assert len(ref) == len(cases) >= 50
    for c in cases:
        assert d.with_specials(d.sp.encode(c["text"])) == ref[c["name"]], c["name"]
    with pytest.raises(TokenisationError):
        d.encode_content("")
    with pytest.raises(TokenisationError):
        d.encode_content("     ")                      # whitespace-only becomes an empty sequence


# ------------------------------------------------------------------- pooling --
def test_pooling_excludes_padding_and_special_tokens():
    torch.manual_seed(0)
    es = essays(3, seed=4, lo=4, hi=15)
    b = make_batch(es, budget=6)
    h = torch.randn(b.input_ids.shape[0], b.input_ids.shape[1], 8, dtype=torch.float64)
    base = pool_essays(h, b.content_mask, b.essay_index, b.n_essays)
    h2 = h.clone()
    h2[b.content_mask == 0] = 1e6                                    # change ONLY padding, [CLS] and [SEP] positions
    assert torch.allclose(pool_essays(h2, b.content_mask, b.essay_index, b.n_essays), base, atol=1e-12)
    # manual mean over exactly the content tokens of each essay
    for e in range(3):
        rows = (b.essay_index == e).nonzero(as_tuple=True)[0]
        vecs = torch.cat([h[r][b.content_mask[r].bool()] for r in rows])
        assert vecs.shape[0] == len(es[e])                           # every content token of the essay, once
        assert torch.allclose(vecs.mean(0), base[e], atol=1e-12)
    assert ((b.input_ids == CLS) | (b.input_ids == SEP)).sum() == 2 * b.input_ids.shape[0]


def test_chunk_means_are_weighted_by_content_token_counts():
    torch.manual_seed(1)
    es = [list(range(4, 4 + 13))]                                    # 13 tokens, budget 5 -> chunks of 5,4,4 (unequal counts)
    b = make_batch(es, budget=5)
    h = torch.randn(b.input_ids.shape[0], b.input_ids.shape[1], 6, dtype=torch.float64)
    weighted = pool_essays(h, b.content_mask, b.essay_index, 1)
    via_means = pool_essays_via_chunk_means(h, b.content_mask, b.essay_index, 1)
    assert torch.allclose(weighted, via_means, atol=1e-12)           # two independent formulations agree
    means = torch.stack([h[i][b.content_mask[i].bool()].mean(0) for i in range(b.input_ids.shape[0])])
    assert not torch.allclose(means.mean(0, keepdim=True), weighted, atol=1e-6)     # an unweighted mean of chunk means would differ
    assert sorted(b.content_mask.sum(1).tolist()) == [4, 4, 5]


# ---------------------------------------- loss over essays, accumulation, steps --
def test_loss_is_averaged_over_essays_not_chunks():
    m = tiny_model(dropout=0.0)
    disable_dropout(m)
    es = [list(range(4, 4 + 20)), list(range(40, 40 + 3))]           # budget 5: 4 chunks versus 1 chunk
    t = np.array([0.7, -1.2])
    info = accumulate_gradients(m, es, t, micro_batch=2, budget=5)
    assert info["n_chunks"] == 5
    m.eval()
    with torch.no_grad():
        per_essay = [float(m(make_batch([e], budget=5))[0]) for e in es]
    manual = np.mean((np.array(per_essay) - t) ** 2)                 # each essay weighs the same
    assert info["loss"] == pytest.approx(manual, abs=1e-12)
    chunk_weighted = (4 * (per_essay[0] - t[0]) ** 2 + 1 * (per_essay[1] - t[1]) ** 2) / 5
    assert abs(info["loss"] - chunk_weighted) > 1e-6 or abs((per_essay[0] - t[0]) ** 2 - (per_essay[1] - t[1]) ** 2) < 1e-9


@pytest.mark.parametrize("n_essays,micro", [(7, 2), (7, 1), (7, 3), (4, 4), (3, 2), (1, 1)])
def test_gradient_accumulation_equals_one_large_batch_including_incomplete_steps(n_essays, micro):
    es, t = essays(n_essays, seed=9), np.random.RandomState(2).randn(n_essays)
    m = tiny_model(dropout=0.1)
    disable_dropout(m)                                               # amendment: dropout off for the equivalence test
    m.train()
    m.zero_grad(set_to_none=True)
    accumulate_gradients(m, es, t, micro_batch=n_essays, budget=6)   # reference: the whole step as one micro-batch
    ref = grads(m).clone()
    m.zero_grad(set_to_none=True)
    info = accumulate_gradients(m, es, t, micro_batch=micro, budget=6)
    g = grads(m)
    assert (g - ref).abs().max().item() <= TOL * max(1.0, ref.abs().max().item())
    assert info["n_essays"] == n_essays                              # the divisor is the step's ACTUAL essay count


def test_incomplete_step_uses_its_own_essay_count_not_the_nominal_batch():
    es, t = essays(3, seed=5), np.array([0.3, -0.4, 1.1])
    m = tiny_model(dropout=0.0)
    disable_dropout(m)
    m.train()
    accumulate_gradients(m, es, t, micro_batch=2, budget=6)
    got = grads(m).clone()
    m.zero_grad(set_to_none=True)
    batch = make_batch(es, budget=6)
    loss3 = ((m(batch) - torch.tensor(t)) ** 2).sum() / 3            # manual divisor = 3 essays (not 16, not 4)
    loss3.backward()
    assert (got - grads(m)).abs().max().item() <= TOL * max(1.0, got.abs().max().item())
    m.zero_grad(set_to_none=True)
    (((m(batch) - torch.tensor(t)) ** 2).sum() / 16).backward()      # the wrong divisor would shrink the gradient by 3/16
    assert grads(m).norm().item() == pytest.approx(got.norm().item() * 3 / 16, rel=1e-9)


def test_disable_dropout_makes_training_mode_deterministic_and_enabled_dropout_is_not():
    es = essays(3, seed=6)
    m = tiny_model(dropout=0.3)
    m.train()
    a, b = m(make_batch(es, budget=6)).detach(), m(make_batch(es, budget=6)).detach()
    assert not torch.allclose(a, b)                                  # dropout active: two passes differ
    disable_dropout(m)
    a, b = m(make_batch(es, budget=6)).detach(), m(make_batch(es, budget=6)).detach()
    assert torch.allclose(a, b, atol=0)


def test_full_optimiser_step_updates_weights_and_reports_finite_values():
    m = tiny_model(dropout=0.1)
    opt, sch = build_optimizer(m, 1e-3), build_scheduler(build_optimizer(m, 1e-3), 10)
    opt = build_optimizer(m, 1e-3)
    sch = build_scheduler(opt, 10)
    before = [p.detach().clone() for p in m.parameters()]
    info = optimiser_step(m, opt, sch, essays(5, seed=7), np.random.RandomState(3).randn(5), micro_batch=2, budget=6)
    assert info["finite"] and info["n_essays"] == 5 and info["grad_norm"] >= 0
    assert any(not torch.equal(a, p) for a, p in zip(before, m.parameters()))


# ------------------------------------------------------- scaling, optimiser, schedule --
def test_standardiser_round_trip_uses_training_statistics_only():
    mean, std = fit_standardiser([1, 2, 3, 4, 5, 6, 3, 4])
    y = np.array([1, 3.5, 6])
    assert np.allclose(from_z(to_z(y, mean, std), mean, std), y)
    assert mean == pytest.approx(3.5) and std == pytest.approx(np.std([1, 2, 3, 4, 5, 6, 3, 4]))
    with pytest.raises(ValueError):
        fit_standardiser([3, 3, 3])


def test_optimizer_groups_and_schedule():
    m = tiny_model()
    opt = build_optimizer(m, 2e-5)
    wd = {g["weight_decay"]: g["params"] for g in opt.param_groups}
    assert set(wd) == {0.01, 0.0} and all(p.ndim > 1 for p in wd[0.01]) and all(p.ndim <= 1 for p in wd[0.0])
    assert all(g["lr"] == 2e-5 for g in opt.param_groups) and opt.defaults["betas"] == (0.9, 0.999) and opt.defaults["eps"] == 1e-8
    sch = build_scheduler(opt, 20, 0.10)                              # warm-up = 2 steps
    f = [sch.lr_lambdas[0](s) for s in (0, 1, 2, 10, 19, 20)]
    assert f[:3] == [0.5, 1.0, 1.0] and f[3] == pytest.approx(10 / 18) and f[4] == pytest.approx(1 / 18) and f[5] == 0.0


# ---------------------------------------------------------------- selection (A1) --
def test_epoch_selection_ties():
    assert select_epoch([{"epoch": 1, "qwk": 0.7, "mae": 0.6}, {"epoch": 2, "qwk": 0.8, "mae": 0.5}, {"epoch": 3, "qwk": 0.8, "mae": 0.4}, {"epoch": 4, "qwk": 0.8, "mae": 0.4}])["epoch"] == 3


def run(q, m, status="ok"):
    return {"status": status, "best_qwk": q, "best_mae": m}


def test_learning_rate_selection_requires_all_three_seeds_and_never_averages_unequal_sets():
    ok = {1e-5: {1: run(0.80, .5), 2: run(0.82, .5), 3: run(0.81, .5)}, 2e-5: {1: run(0.84, .5), 2: run(0.83, .5), 3: run(0.85, .5)}}
    r = select_learning_rate(ok)
    assert r["decision"] == "SELECTED" and r["selected_learning_rate"] == 2e-5 and r["per_learning_rate"][2e-5]["mean_qwk"] == pytest.approx(0.84)
    failed = {1e-5: {1: run(0.80, .5), 2: run(0, 0, "failed"), 3: run(0.81, .5)}, 2e-5: ok[2e-5]}
    r = select_learning_rate(failed)
    assert r["decision"] == "STOP_FOR_REVIEW" and r["selected_learning_rate"] is None and "seed 2 failed" in r["reasons"][0] and "per_learning_rate" not in r
    missing = {1e-5: {1: run(.8, .5), 2: run(.8, .5)}, 2e-5: ok[2e-5]}
    assert select_learning_rate(missing)["decision"] == "STOP_FOR_REVIEW"
    tie = {1e-5: {s: run(0.8, 0.4) for s in (1, 2, 3)}, 2e-5: {s: run(0.8, 0.4) for s in (1, 2, 3)}}
    assert select_learning_rate(tie)["selected_learning_rate"] == 1e-5            # tie -> lower learning rate
    tie2 = {1e-5: {s: run(0.8, 0.5) for s in (1, 2, 3)}, 2e-5: {s: run(0.8, 0.4) for s in (1, 2, 3)}}
    assert select_learning_rate(tie2)["selected_learning_rate"] == 2e-5           # tie on QWK -> lower mean MAE
