"""Synthetic-only tests of the FINAL-EVAL-001 uncertainty functions. No real data and no test-set data are used."""
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import final_eval_uncertainty as fu  # noqa: E402
from evaluation import qwk as eval_qwk, to_integer_predictions, clip_scores  # noqa: E402


def synth(n=400, seed=0, noise=0.7, bias=0.0):
    rng = np.random.RandomState(seed)
    true = rng.choice([1, 2, 3, 4, 5, 6], size=n, p=[.04, .2, .32, .27, .13, .04])
    raw = true + bias + rng.normal(0, noise, n)
    return true, {"integer": to_integer_predictions(raw), "clipped": clip_scores(raw)}


def test_weighted_statistics_equal_explicit_resample_and_sklearn():
    true, sysm = synth(300, 1)
    gid, G = fu.group_index([f"g{i // 2}" for i in range(300)])          # pairs of duplicates: groups of size 2
    oh = fu.cells_onehot(true, sysm["integer"])
    for _, draws, counts in fu.iter_group_counts(G, 40, 42, chunk=40):
        for b in range(0, 40, 7):
            idx = fu.explicit_resample(gid, draws[b])
            w = counts[b, gid].astype(float)[None, :]
            q, d = fu.qwk_from_cells(w @ oh)
            ref = cohen_kappa_score(true[idx], sysm["integer"][idx], weights="quadratic", labels=[1, 2, 3, 4, 5, 6])
            assert d[0] and q[0] == pytest.approx(ref, abs=1e-12)
            assert q[0] == pytest.approx(eval_qwk(true[idx], sysm["integer"][idx])["qwk"], abs=1e-12)
            mae = fu.weighted_mae(w, np.abs(sysm["clipped"] - true))[0]
            assert mae == pytest.approx(np.mean(np.abs(sysm["clipped"][idx] - true[idx])), abs=1e-12)


def test_duplicate_groups_move_together_and_counts_are_group_counts():
    gid, G = fu.group_index(["a", "a", "b", "c", "c", "c"])
    for _, draws, counts in fu.iter_group_counts(G, 30, 42):
        for b in range(30):
            ess = counts[b, gid]
            assert ess[0] == ess[1] and ess[3] == ess[4] == ess[5]      # members of a group always share one count
            assert counts[b].sum() == G


def test_seed_42_is_reproducible_chunk_independent_and_other_seeds_differ():
    h42 = fu.index_hash(50, 400, 42)
    assert h42 == fu.index_hash(50, 400, 42) == fu.index_hash(50, 400, 42, chunk=37)
    assert h42 != fu.index_hash(50, 400, 43) and h42 != fu.index_hash(51, 400, 42)


def test_same_resamples_for_every_system_and_seed():
    true, a = synth(200, 2)
    _, b = synth(200, 3)
    seen = []
    orig = fu.iter_group_counts

    def spy(*args, **kw):
        seen.append(args)
        return orig(*args, **kw)
    fu.iter_group_counts = spy
    try:
        fu.paired_bootstrap(true, [f"e{i}" for i in range(200)], {"s1": a, "s2": b, "r": a}, ["s1", "s2"], "r", n_resamples=60)
    finally:
        fu.iter_group_counts = orig
    assert len(seen) == 1                                               # one draw of resamples, shared by every system (paired)


def test_primary_statistic_is_mean_of_seed_qwks_not_qwk_of_averaged_predictions():
    true, s1 = synth(500, 4, noise=0.6)
    _, s2 = synth(500, 5, noise=0.9)
    rng = np.random.RandomState(9)
    s2 = {"integer": to_integer_predictions(true + rng.normal(0, 0.9, 500)), "clipped": clip_scores(true + rng.normal(0, 0.9, 500))}
    _, ref = synth(500, 6, noise=0.8)
    keys = [f"e{i}" for i in range(500)]
    res = fu.paired_bootstrap(true, keys, {"s1": s1, "s2": s2, "r": ref}, ["s1", "s2"], "r", n_resamples=100)
    q = lambda s: eval_qwk(true, s["integer"])["qwk"]  # noqa: E731
    expect = (q(s1) + q(s2)) / 2 - q(ref)
    assert res["primary"]["qwk_difference"]["point"] == pytest.approx(expect, abs=1e-12)
    ens = to_integer_predictions((s1["clipped"] + s2["clipped"]) / 2)
    assert abs(eval_qwk(true, ens)["qwk"] - ((q(s1) + q(s2)) / 2)) > 1e-6          # an ensemble would be a different statistic
    assert res["primary"]["mae_difference"]["point"] == pytest.approx((np.mean(np.abs(s1["clipped"] - true)) + np.mean(np.abs(s2["clipped"] - true))) / 2 - np.mean(np.abs(ref["clipped"] - true)), abs=1e-12)


def test_percentile_interval_matches_numpy_on_known_sample():
    x = np.arange(1, 1001, dtype=float)
    lo, hi = fu.percentile_interval(x, 0.95)
    assert (lo, hi) == (pytest.approx(np.percentile(x, 2.5)), pytest.approx(np.percentile(x, 97.5)))
    assert lo == pytest.approx(25.975) and hi == pytest.approx(975.025)


def test_undefined_qwk_resamples_are_excluded_counted_and_can_stop_the_analysis():
    # a constant true AND constant prediction in an essay set makes QWK undefined when a resample draws only that category
    true = np.array([1] * 3 + [2] * 3)
    sysm = {"integer": true.copy(), "clipped": true.astype(float)}
    keys = [f"e{i}" for i in range(6)]
    with pytest.raises(fu.UncertaintyError, match="undefined primary QWK"):
        fu.paired_bootstrap(true, keys, {"a": sysm, "r": sysm}, ["a"], "r", n_resamples=200, max_excluded_fraction=0.001)
    res = fu.paired_bootstrap(true, keys, {"a": sysm, "r": sysm}, ["a"], "r", n_resamples=200, max_excluded_fraction=0.5)
    assert 0 < res["design"]["excluded_undefined_primary_resamples"] < 200
    assert res["primary"]["qwk_difference"]["n_resamples_used"] == 200 - res["design"]["excluded_undefined_primary_resamples"]
    # a constant PREDICTION against varied truth is defined (QWK 0), as in EVAL-001
    cells = fu.cells_onehot(np.array([1, 2, 3, 4]), np.array([3, 3, 3, 3]))
    q, d = fu.qwk_from_cells(cells[None, :, :].sum(axis=1))
    assert d[0] and q[0] == pytest.approx(0.0)


def test_cluster_unit_differs_from_essay_unit_and_is_reported():
    rng = np.random.RandomState(0)
    n_groups, size = 60, 6
    true_g = rng.choice([2, 3, 4, 5], n_groups)
    true = np.repeat(true_g, size)
    pred_a = np.repeat(true_g + rng.normal(0, .6, n_groups), size)           # all copies of a group share one prediction: strongly clustered errors
    pred_r = np.repeat(true_g + rng.normal(0, .9, n_groups), size)
    mk = lambda r: {"integer": to_integer_predictions(r), "clipped": clip_scores(r)}  # noqa: E731
    systems = {"a": mk(pred_a), "r": mk(pred_r)}
    cl = fu.paired_bootstrap(true, np.repeat(np.arange(n_groups), size), systems, ["a"], "r", n_resamples=800)
    naive = fu.paired_bootstrap(true, np.arange(len(true)), systems, ["a"], "r", n_resamples=800)
    wid = lambda r: r["primary"]["qwk_difference"]["ci_high"] - r["primary"]["qwk_difference"]["ci_low"]  # noqa: E731
    assert wid(cl) != wid(naive)                                            # no general claim about direction or size: clustering changes the interval; singleton groups equal an essay bootstrap
    assert cl["design"]["n_groups"] == n_groups and cl["design"]["max_group_size"] == size


def test_interval_coverage_of_a_known_difference_in_simulation():
    # population difference of two noisy scorers, estimated on a very large sample; intervals from n=300 samples should cover it most of the time
    big_true, bigA = synth(200000, 11, noise=0.55)
    rng = np.random.RandomState(12)
    bigB = {"integer": to_integer_predictions(big_true + rng.normal(0, 0.8, 200000)), "clipped": None}
    pop = eval_qwk(big_true, bigA["integer"])["qwk"] - eval_qwk(big_true, bigB["integer"])["qwk"]
    hits, reps = 0, 120
    for r in range(reps):
        t, a = synth(300, 1000 + r, noise=0.55)
        rg = np.random.RandomState(5000 + r)
        rb = t + rg.normal(0, 0.8, 300)
        res = fu.paired_bootstrap(t, [f"e{i}" for i in range(300)], {"a": a, "b": {"integer": to_integer_predictions(rb), "clipped": clip_scores(rb)}}, ["a"], "b", n_resamples=300, seed=42)
        d = res["primary"]["qwk_difference"]
        hits += d["ci_low"] <= pop <= d["ci_high"]
    assert 0.85 <= hits / reps <= 1.0, hits / reps


def test_seed_variation_is_descriptive_and_separate():
    v = fu.seed_variation([0.86, 0.87, 0.85])
    assert v["range"] == pytest.approx(0.02) and v["sample_sd"] == pytest.approx(0.01) and "do not capture all training uncertainty" in v["note"]


def test_bad_inputs_are_errors():
    with pytest.raises(fu.UncertaintyError):
        fu.cells_onehot(np.array([1, 7]), np.array([1, 2]))
    with pytest.raises(fu.UncertaintyError):
        fu.cells_onehot(np.array([1, 2]), np.array([1]))
    with pytest.raises(fu.UncertaintyError):
        fu.group_index([])


def test_paired_bootstrap_per_resample_values_equal_explicit_resampling():
    n = 120
    true, a = synth(n, 21, noise=0.6)
    _, b = synth(n, 22, noise=0.8)
    rng = np.random.RandomState(23)
    rb = true + rng.normal(0, 0.8, n)
    b = {"integer": to_integer_predictions(rb), "clipped": clip_scores(rb)}
    r2 = true + np.random.RandomState(24).normal(0, 0.9, n)
    ref = {"integer": to_integer_predictions(r2), "clipped": clip_scores(r2)}
    keys = [f"g{i // 3}" for i in range(n)]                                # groups of three
    res = fu.paired_bootstrap(true, keys, {"a": a, "b": b, "r": ref}, ["a", "b"], "r", n_resamples=25, seed=42, chunk=10, return_resamples=True)
    gid, G = fu.group_index(keys)
    rows = np.concatenate([d for _, d, _ in fu.iter_group_counts(G, 25, 42, 10)])
    for k in range(25):
        idx = fu.explicit_resample(gid, rows[k])
        q = lambda s: cohen_kappa_score(true[idx], s["integer"][idx], weights="quadratic", labels=[1, 2, 3, 4, 5, 6])  # noqa: E731
        m = lambda s: np.mean(np.abs(s["clipped"][idx] - true[idx]))  # noqa: E731
        assert res["resamples"]["qwk_difference"][k] == pytest.approx((q(a) + q(b)) / 2 - q(ref), abs=1e-12)
        assert res["resamples"]["mae_difference"][k] == pytest.approx((m(a) + m(b)) / 2 - m(ref), abs=1e-12)


def test_secondary_undefined_qwk_is_counted_per_statistic_and_never_stops_the_run():
    rng = np.random.RandomState(3)
    true = np.array([1] * 6 + [2] * 2)
    n = len(true)
    good = {"integer": np.array([1, 2, 1, 2, 1, 2, 1, 2]), "clipped": np.array([1, 2, 1, 2, 1, 2, 1, 2], dtype=float)}     # varied predictions: QWK defined even when all true scores are 1
    other = {"integer": np.array([2, 1, 3, 1, 2, 3, 1, 2]), "clipped": np.array([2, 1, 3, 1, 2, 3, 1, 2], dtype=float)}
    const1 = {"integer": np.ones(n, dtype=int), "clipped": np.ones(n)}          # QWK undefined exactly in resamples where all true scores are 1
    keys = [f"e{i}" for i in range(n)]
    res = fu.paired_bootstrap(true, keys, {"a": good, "r": other, "c1": const1}, ["a"], "r", n_resamples=400, seed=42, max_excluded_fraction=0.01)
    assert res["design"]["excluded_undefined_primary_resamples"] == 0                 # primary rule not triggered by a secondary system
    sc = res["secondary_per_system"]["c1"]["qwk"]
    assert sc["n_excluded_undefined"] > 4 and sc["flag_excluded_over_limit"] is True and sc["interval_reported"]
    assert res["secondary_per_system"]["c1"]["mae"]["n_excluded_undefined"] == 0     # MAE statistics use all resamples
    assert res["primary"]["qwk_difference"]["n_resamples_used"] == 400
    r2 = fu.paired_bootstrap(same, [f"e{i}" for i in range(6)], {"a": {"integer": same, "clipped": same.astype(float)}, "r": {"integer": same, "clipped": same.astype(float)}}, ["a"], "r", n_resamples=20, max_excluded_fraction=1.0) \
        if False else None
