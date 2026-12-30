"""ANA-001 preflight: synthetic tests of the reusable statistical functions (no thesis data, no outcomes)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pytest
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

from dec2026 import analysis_stats as S


# ------------------------------------------------------------------------------------------------------------ AUROC / AP
def test_auroc_perfect_reversed_tied_and_hand_example():
    y = np.array([1, 1, 0, 0], bool)
    assert S.auroc([4, 3, 2, 1], y) == 1.0
    assert S.auroc([1, 2, 3, 4], y) == 0.0                      # reversed kept, not flipped
    assert S.auroc([5, 5, 5, 5], y) == 0.5
    assert S.auroc([3, 2, 2, 1], y) == pytest.approx(3.5 / 4)   # pairs: 1,1,0.5,1


def test_auroc_ap_match_sklearn_with_ties():
    rng = np.random.RandomState(0)
    for _ in range(20):
        s = rng.randint(0, 6, 60).astype(float)                 # heavy ties
        y = rng.rand(60) < 0.3
        if y.all() or not y.any():
            continue
        assert S.auroc(s, y) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
        assert S.average_precision(s, y) == pytest.approx(average_precision_score(y, s), abs=1e-12)


def test_ap_hand_example_and_prevalence_reference_for_tied_scores():
    assert S.average_precision([.9, .8, .7, .6], [1, 0, 1, 0]) == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)
    y = np.array([1, 0, 0, 1, 0, 0, 0, 1], bool)
    assert S.average_precision(np.full(8, 0.3), y) == pytest.approx(S.prevalence(y)) == pytest.approx(3 / 8)


def test_absent_class_is_undefined():
    assert np.isnan(S.auroc([1, 2, 3], [1, 1, 1])) and np.isnan(S.auroc([1, 2], [0, 0]))
    assert np.isnan(S.average_precision([1, 2, 3], [0, 0, 0]))
    assert S.average_precision([1, 2], [1, 1]) == 1.0 and np.isnan(S.prevalence([]))


# ---------------------------------------------------------------------------------------------------------- QWK / rank
def test_qwk_matches_sklearn_and_undefined_cases():
    rng = np.random.RandomState(1)
    t, p = rng.randint(0, 9, 300), rng.randint(0, 9, 300)
    assert S.qwk(t, p, 9) == pytest.approx(cohen_kappa_score(t, p, weights='quadratic', labels=list(range(9))))
    assert np.isnan(S.qwk([3, 3, 3], [3, 3, 3], 6))            # zero expected disagreement
    assert S.qwk([0, 1, 2, 3], [2, 2, 2, 2], 6) == 0.0          # constant prediction vs varied truth: defined
    assert np.isnan(S.qwk([], [], 6))
    with pytest.raises(S.StatsError):
        S.qwk([0, 9], [0, 1], 9)


def test_persuade_and_ellipse_qwk_semantics_match_accepted_implementations():
    from dec2026.run001 import persuade_metrics
    rng = np.random.RandomState(2)
    y = rng.randint(1, 7, 400)
    raw = y + rng.normal(0, .9, 400)
    raw[:4] = [0.3, 2.5, 3.5, 7.1]
    assert S.persuade_qwk(y, raw) == pytest.approx(persuade_metrics(y, raw)['qwk'], abs=1e-12)
    m, r = S.mae_rmse_clipped(y, raw, 1, 6)
    assert m == pytest.approx(persuade_metrics(y, raw)['mae_clipped']) and r == pytest.approx(persuade_metrics(y, raw)['rmse_clipped'])
    from dec2026 import ellipse_adapters as E
    yo = rng.randint(2, 11, 300) / 2
    pr = yo + rng.normal(0, .6, 300)
    ref = E.qwk_native(np.array([E.native_label_category(str(v)) for v in yo]), E.prediction_categories(pr))
    assert S.ellipse_qwk9(yo, pr) == pytest.approx(ref['value'], abs=1e-12)
    m9, r9 = S.mae_rmse_clipped(yo, pr, 1, 5)
    ce = E.clipped_errors(yo, pr)
    assert m9 == pytest.approx(ce['mae']['value']) and r9 == pytest.approx(ce['rmse']['value'])


def test_spearman_average_ranks_and_constant_undefined():
    rng = np.random.RandomState(3)
    x, y = rng.randint(0, 5, 200).astype(float), rng.randint(0, 9, 200) / 2
    assert S.spearman(x, y) == pytest.approx(spearmanr(x, y).statistic, abs=1e-12)
    assert np.array_equal(S.average_ranks(x), rankdata(x))
    assert np.isnan(S.spearman(np.ones(5), np.arange(5))) and np.isnan(S.spearman([1.0], [2.0]))


# ------------------------------------------------------------------------------------------------------------ resampling
def _toy():
    # 5 clusters of unequal size (1..4 rows) in 2 strata; cluster C is a singleton stratum
    rows = ['A', 'A', 'B', 'B', 'B', 'C', 'D', 'E', 'E', 'E', 'E']
    strata = {'A': 'p1', 'B': 'p1', 'D': 'p1', 'E': 'p1', 'C': 'p2'}
    return rows, strata


def test_cluster_integrity_duplicates_and_strata():
    rows, strata = _toy()
    d = S.make_design(rows, strata)
    draws, _ = S.draw_resamples(d, 400, 42)
    size = {c: rows.count(c) for c in set(rows)}
    for b in range(400):
        idx = S.materialise(d, draws[b])
        drawn = [d.cluster_ids[g] for g in draws[b]]
        assert set(drawn[:4]) <= {'A', 'B', 'D', 'E'}   # p1 block stays in p1
        assert drawn[4] == 'C'                                    # singleton stratum always contributes its cluster
        assert len(idx) == sum(size[c] for c in drawn)            # every row of every drawn cluster, with multiplicity
        got = [rows[i] for i in idx]
        for c in set(drawn):
            assert got.count(c) == drawn.count(c) * size[c]
        lab = S.replicate_cluster_labels(d, draws[b])
        assert len(set(lab)) == len(drawn)                        # a repeat draw is a distinct replicate cluster
    assert (np.bincount(draws[:, :4].ravel(), minlength=5)[:4] > 0).all()


def test_missing_stratum_refused():
    with pytest.raises(S.StatsError):
        S.make_design(['a', 'b'], {'a': 'x'})


def test_draws_reproducible_and_independent_of_row_order_and_models():
    rows, strata = _toy()
    d1 = S.make_design(rows, strata)
    d2 = S.make_design(rows[::-1], strata)                        # same clusters, different row order
    a, ha = S.draw_resamples(d1, 50, 42)
    b, hb = S.draw_resamples(d2, 50, 42)
    assert ha == hb and np.array_equal(a, b) and d1.cluster_ids == d2.cluster_ids
    assert S.draw_resamples(d1, 50, 43)[1] != ha


def test_paired_identical_models_difference_is_zero_in_every_replicate():
    rng = np.random.RandomState(4)
    n = 120
    y = rng.randint(1, 7, n)
    m = y + rng.normal(0, 1, n)
    d = S.make_design([f'e{i}' for i in range(n)], {f'e{i}': f'p{i % 4}' for i in range(n)})
    reps, _ = S.run_bootstrap(d, lambda r, _c: {'diff': S.persuade_qwk(y[r], m[r]) - S.persuade_qwk(y[r], m.copy()[r])}, 300, 42)
    assert np.all(reps['diff'] == 0.0)
    s = S.summarise(0.0, reps['diff'], S.LEVELS['rq1_planned_3'])
    assert s['ci_low'] == s['ci_high'] == 0.0 and s['n_valid'] == 300


def test_mean_of_seed_metrics_not_ensemble():
    rng = np.random.RandomState(5)
    y = rng.randint(1, 7, 300)
    seeds = [y + rng.normal(0, s, 300) for s in (.5, 1.5, 2.5)]
    mean_metric = np.mean([S.persuade_qwk(y, p) for p in seeds])
    assert mean_metric != pytest.approx(S.persuade_qwk(y, np.mean(seeds, axis=0)), abs=1e-3)


def test_undefined_replicates_counted_not_redrawn_and_threshold():
    # 6 essays; only one contains the positive class -> AUROC undefined whenever that essay is not drawn
    essay = np.repeat(np.arange(6), 2)
    pos = np.zeros(12, bool)
    pos[0] = True
    score = np.arange(12, dtype=float)
    d = S.make_design([str(e) for e in essay])
    reps, _ = S.run_bootstrap(d, lambda r, _c: {'auc': S.auroc(score[r], pos[r])}, 500, 42)
    draws, _ = S.draw_resamples(d, 500, 42)
    expected_undefined = int((~(draws == d.cluster_ids.index('0')).any(axis=1)).sum())
    s = S.summarise(S.auroc(score, pos), reps['auc'], 0.95)
    assert s['n_undefined'] == expected_undefined > 0 and s['n_resamples'] == 500
    assert s['interval_reported'] is False and s['ci_low'] is None      # < 95% defined
    ok = S.summarise(0.1, np.r_[np.full(96, 0.1), np.full(4, np.nan)], 0.95)
    assert ok['interval_reported'] and ok['n_undefined'] == 4


def test_percentile_levels_and_quantiles():
    assert S.LEVELS['rq1_planned_3'] == pytest.approx(0.98333333333) and S.LEVELS['finalists_2'] == 0.975
    x = np.arange(10001, dtype=float)                             # percentiles equal value/100
    lo, hi = S.percentile_interval(x, S.LEVELS['rq1_planned_3'])
    assert lo == pytest.approx(10000 * 0.05 / 6) and hi == pytest.approx(10000 * (1 - 0.05 / 6))
    assert S.percentile_interval(x, 0.975) == pytest.approx((125.0, 9875.0))
    assert S.percentile_interval(x, 0.95) == pytest.approx((250.0, 9750.0))


# ------------------------------------------------------------------------------------------------------------ regression
CAT = {'eff': (['Ineffective', 'Adequate', 'Effective'], 'Ineffective'), 'typ': (['Claim', 'Evidence', 'Lead'], 'Claim')}


def _reg_data(n=240, seed=6):
    rng = np.random.RandomState(seed)
    eff = rng.choice(['Ineffective', 'Adequate', 'Effective'], n)
    typ = rng.choice(['Claim', 'Evidence', 'Lead'], n)
    x = rng.normal(size=n)
    y = 0.4 * (eff == 'Effective') + 0.1 * (eff == 'Adequate') - 0.2 * (typ == 'Lead') + 0.3 * x + rng.normal(0, .5, n)
    return {'eff': eff, 'typ': typ, 'x': x}, y


def test_ols_full_rank_matches_lstsq_and_contrast():
    cols, y = _reg_data()
    X, names = S.treatment_design(cols, CAT, ['x'], len(y))
    assert names == ['intercept', 'eff[Adequate]', 'eff[Effective]', 'typ[Evidence]', 'typ[Lead]', 'x']
    c = S.contrast_vector(names, 'eff[Effective]', None)
    r = S.ols_contrasts(X, y, {'E-I': c, 'E-A': S.contrast_vector(names, 'eff[Effective]', 'eff[Adequate]')})
    ref = np.linalg.lstsq(X, y, rcond=None)[0]
    assert r['full_rank'] and r['rank'] == 6
    assert r['contrasts']['E-I'] == pytest.approx(ref[2]) and r['contrasts']['E-A'] == pytest.approx(ref[2] - ref[1])


def test_absent_level_rank_deficiency_exposed_and_estimability():
    cols, y = _reg_data()
    keep = cols['typ'] != 'Lead'                                  # nuisance level absent
    sub = {k: v[keep] for k, v in cols.items()}
    X, names = S.treatment_design(sub, CAT, ['x'], int(keep.sum()))
    r = S.ols_contrasts(X, y[keep], {'E-I': S.contrast_vector(names, 'eff[Effective]', None),
                                     'Lead': S.contrast_vector(names, 'typ[Lead]', None)})
    assert not r['full_rank'] and r['rank'] == 5
    assert r['estimable']['E-I'] and not r['estimable']['Lead'] and np.isnan(r['contrasts']['Lead'])
    Xf, _ = S.treatment_design({k: v[keep] for k, v in cols.items()}, {'eff': CAT['eff']}, ['x'], int(keep.sum()))
    assert r['contrasts']['E-I'] == pytest.approx(np.linalg.lstsq(np.c_[Xf, (sub['typ'] == 'Evidence')], y[keep], rcond=None)[0][2])
    keep2 = cols['eff'] != 'Ineffective'                          # reference class absent -> E-I not estimable
    sub2 = {k: v[keep2] for k, v in cols.items()}
    X2, n2 = S.treatment_design(sub2, CAT, ['x'], int(keep2.sum()))
    r2 = S.ols_contrasts(X2, y[keep2], {'E-I': S.contrast_vector(n2, 'eff[Effective]', None)})
    assert not r2['full_rank'] and not r2['estimable']['E-I'] and np.isnan(r2['contrasts']['E-I'])


def test_collinear_covariate_and_unknown_level():
    cols, y = _reg_data()
    cols['x2'] = 2 * cols['x']
    X, names = S.treatment_design(cols, CAT, ['x', 'x2'], len(y))
    r = S.ols_contrasts(X, y, {'E-I': S.contrast_vector(names, 'eff[Effective]', None), 'x': S.contrast_vector(names, 'x', None)})
    assert r['rank'] == len(names) - 1 and r['estimable']['E-I'] and not r['estimable']['x']
    bad = dict(cols, typ=np.where(cols['typ'] == 'Lead', 'Rebuttal', cols['typ']))
    with pytest.raises(S.StatsError):
        S.treatment_design(bad, CAT, ['x'], len(y))
    with pytest.raises(S.StatsError):
        S.treatment_design(dict(cols, x=np.r_[np.nan, cols['x'][1:]]), CAT, ['x'], len(y))


def test_clustered_bootstrap_regression_counts_nonestimable_replicates():
    # 12 essays, the only Ineffective elements sit in essay 0 -> replicates without it make E-I non-estimable
    essay = np.repeat(np.arange(12), 3)
    eff = np.array(['Adequate'] * 36, dtype=object)
    eff[0:2] = 'Ineffective'
    eff[3::3] = 'Effective'
    typ = np.array(['Claim'] * 36, dtype=object)
    rng = np.random.RandomState(7)
    x, y = rng.normal(size=36), rng.normal(size=36)
    d = S.make_design([str(e) for e in essay])

    def fn(r, _c):
        X, names = S.treatment_design({'eff': eff[r], 'typ': typ[r], 'x': x[r]}, CAT, ['x'], len(r))
        return {'EI': S.ols_contrasts(X, y[r], {'EI': S.contrast_vector(names, 'eff[Effective]', None)})['contrasts']['EI']}
    reps, _ = S.run_bootstrap(d, fn, 300, 42)
    draws, _ = S.draw_resamples(d, 300, 42)
    has0 = (draws == d.cluster_ids.index('0')).any(axis=1)
    has_e = np.array([any(int(d.cluster_ids[g]) >= 1 for g in row) for row in draws])
    assert np.array_equal(np.isnan(reps['EI']), ~(has0 & has_e))


# ---------------------------------------------------------------------------------------------- partial rank association
def test_partial_rank_association_matches_manual_and_removes_confounding():
    rng = np.random.RandomState(8)
    n = 3000
    prompts = rng.choice(['a', 'b', 'c'], n)
    pe = {'a': 0, 'b': 1.0, 'c': -1.0}
    overall = rng.normal(size=n) + np.vectorize(pe.get)(prompts)
    length = np.exp(rng.normal(5, .3, n))
    x = overall + 0.5 * np.log(length) + rng.normal(0, .5, n)
    y = overall + rng.normal(0, .5, n)
    raw = S.spearman(x, y)
    part = S.partial_rank_association(x, y, [overall, np.log(length)], prompts, ['a', 'b', 'c'])
    Z = np.column_stack([np.ones(n), rankdata(overall), rankdata(length), prompts == 'b', prompts == 'c']).astype(float)
    rx = rankdata(x) - Z @ np.linalg.lstsq(Z, rankdata(x), rcond=None)[0]
    ry = rankdata(y) - Z @ np.linalg.lstsq(Z, rankdata(y), rcond=None)[0]
    assert part == pytest.approx(np.corrcoef(rx, ry)[0, 1], abs=1e-12)
    assert raw > 0.6 and abs(part) < 0.1                           # shared Overall removed
    assert part == pytest.approx(S.partial_rank_association(x, y, [overall, length], prompts, ['a', 'b', 'c']), abs=1e-12)  # log monotone
    assert np.isnan(S.partial_rank_association(np.ones(n), y, [overall], prompts, ['a', 'b', 'c']))
    assert np.isnan(S.partial_rank_association(overall, y, [overall], prompts, ['a', 'b', 'c']))  # zero residual variance
    with pytest.raises(S.StatsError):
        S.partial_rank_association(x, y, [overall], prompts, ['a', 'b'])


# ------------------------------------------------------------------------------------------------- within-essay contrast
def test_within_essay_unequal_counts_and_weighting():
    essay = ['e1'] * 5 + ['e2'] * 6 + ['e3'] * 2
    typ = ['Claim', 'Claim', 'Claim', 'Claim', 'Lead',
           'Claim', 'Claim', 'Evidence', 'Evidence', 'Evidence', 'Lead', 'Claim', 'Claim']
    eff = ['Effective', 'Effective', 'Effective', 'Ineffective', 'Adequate',
           'Effective', 'Ineffective', 'Effective', 'Ineffective', 'Ineffective', 'Effective', 'Effective', 'Adequate']
    val = [1, 2, 3, 0, 99, 5, 1, 4, 0, 2, 7, 3, 50]
    got = S.within_essay_differences(essay, typ, eff, np.array(val, float))
    with pytest.raises(S.StatsError):                              # invalid value is rejected, not silently dropped
        S.within_essay_differences(essay, typ, eff, np.array(val[:-1] + [np.nan], float))
    with pytest.raises(S.StatsError):                              # misaligned lengths are not truncated by zip
        S.within_essay_differences(essay, typ, eff[:-1], np.array(val, float))
    assert set(got) == {'e1', 'e2'}                                # e3 lacks an Ineffective element
    assert got['e1'] == pytest.approx(2.0 - 0.0)                   # class means within cell (3 E vs 1 I), Adequate ignored
    assert got['e2'] == pytest.approx(((5 - 1) + (4 - 1)) / 2)     # equal type weights within essay
    assert np.mean(list(got.values())) == pytest.approx((2.0 + 3.5) / 2)   # equal essay weights


def test_seed_variation_is_descriptive_only():
    v = S.seed_variation([0.70, 0.72, 0.74])
    assert v['mean'] == pytest.approx(0.72) and v['sample_sd'] == pytest.approx(0.02) and v['n_seeds'] == 3
    assert 'ci_low' not in v


# ---------------------------------------------------------------------------- R1 (preflight review): invalid-input rejection
NAN, INF = float('nan'), float('inf')


def test_r1_reviewer_probes_now_raise():
    with pytest.raises(S.StatsError):
        S.spearman([1, NAN, 3], [1, 2, 3])                         # was 0.5 (NaN ranked)
    with pytest.raises(S.StatsError):
        S.qwk([0, 1.9, 2], [0, 1, 2], 3)                           # was 1.0 (cast before validation)
    with pytest.raises(S.StatsError):
        S.ellipse_qwk9([1, 2.00000001, 3], [1, 2, 3])              # was 1.0 (allclose tolerance)


@pytest.mark.parametrize('bad', [NAN, INF, -INF])
def test_r1_nonfinite_inputs_rejected_everywhere(bad):
    v = [1.0, bad, 3.0, 2.0]
    calls = [lambda: S.average_ranks(v), lambda: S.spearman(v, [1, 2, 3, 4]), lambda: S.spearman([1, 2, 3, 4], v),
             lambda: S.pearson(v, [1, 2, 3, 4]), lambda: S.auroc(v, [1, 0, 1, 0]), lambda: S.average_precision(v, [1, 0, 1, 0]),
             lambda: S.qwk([0, 1, 2, 1], v, 4), lambda: S.persuade_qwk([1, 2, 3, 4], v), lambda: S.ellipse_qwk9([1, 2, 3, 4], v),
             lambda: S.ellipse_qwk9(v, [1, 2, 3, 4]), lambda: S.mae_rmse_clipped(v, [1, 2, 3, 4], 1, 6),
             lambda: S.round_half_up(v), lambda: S.seed_variation(v), lambda: S.percentile_interval(v, .95),
             lambda: S.partial_rank_association(v, [1, 2, 3, 4], [[1, 2, 3, 4]], ['a'] * 4, ['a']),
             lambda: S.partial_rank_association([4, 1, 3, 2], [1, 2, 3, 4], [v], ['a'] * 4, ['a']),
             lambda: S.treatment_design({'x': v}, {}, ['x'], 4),
             lambda: S.ols_contrasts(np.c_[np.ones(4), v], [1, 2, 3, 4], {'c': [0, 1]}),
             lambda: S.ols_contrasts(np.c_[np.ones(4), [1, 2, 3, 4]], v, {'c': [0, 1]})]
    for f in calls:
        with pytest.raises(S.StatsError):
            f()


def test_r1_shape_and_length_mismatch_fail_clearly():
    with pytest.raises(S.StatsError, match='length mismatch'):
        S.spearman([1, 2, 3], [1, 2])
    with pytest.raises(S.StatsError, match='length mismatch'):
        S.auroc([1, 2, 3], [1, 0])
    with pytest.raises(S.StatsError, match='length mismatch'):
        S.qwk([0, 1, 2], [0, 1], 3)
    with pytest.raises(S.StatsError, match='length mismatch'):
        S.persuade_qwk([1, 2], [1.0, 2.0, 3.0])
    with pytest.raises(S.StatsError, match='1-D'):
        S.spearman(np.ones((3, 2)), np.ones((3, 2)))
    with pytest.raises(S.StatsError, match='1-D'):
        S.qwk(np.zeros((2, 2)), np.zeros((2, 2)), 3)
    with pytest.raises(S.StatsError):
        S.average_precision([1.0], [1, 0, 1])                      # no broadcasting
    with pytest.raises(S.StatsError):
        S.partial_rank_association([1, 2, 3], [3, 1, 2], [[1, 2]], ['a'] * 3, ['a'])
    with pytest.raises(S.StatsError):
        S.ols_contrasts(np.ones((4, 2)), [1, 2, 3], {'c': [0, 1]})
    with pytest.raises(S.StatsError):
        S.ols_contrasts(np.ones((4, 2)), [1, 2, 3, 4], {'c': [0, 1, 0]})
    with pytest.raises(S.StatsError):
        S.treatment_design({'x': [1.0, 2.0]}, {}, ['x'], 3)


@pytest.mark.parametrize('labels', [[1, 0, 2, 0], [1, 0, 0.5, 0], ['E', 'I', 'E', 'I'], [1, 0, NAN, 0], [True, None, False, True]])
def test_r1_invalid_binary_labels_rejected_not_coerced(labels):
    for f in (S.auroc, S.average_precision):
        with pytest.raises(S.StatsError):
            f([1.0, 2.0, 3.0, 4.0], labels)
    with pytest.raises(S.StatsError):
        S.prevalence(labels)


def test_r1_valid_binary_forms_equal():
    s = [0.3, 0.1, 0.9, 0.5]
    assert S.auroc(s, [1, 0, 1, 0]) == S.auroc(s, [True, False, True, False]) == S.auroc(s, [1.0, 0.0, 1.0, 0.0])
    assert S.average_precision(s, np.array([1, 0, 1, 0])) == S.average_precision(s, [True, False, True, False])


def test_r1_qwk_category_validation_and_integral_floats_kept():
    t, p = [0, 1, 2, 2, 1], [0, 2, 2, 1, 1]
    ref = S.qwk(t, p, 3)
    assert S.qwk([float(v) for v in t], [float(v) for v in p], 3) == ref           # integral floats preserved
    for bad in ([0, 1, 3, 2, 1], [0, -1, 2, 2, 1], [0, 1.5, 2, 2, 1], [True, False, True, True, False]):
        with pytest.raises(S.StatsError):
            S.qwk(bad, p, 3)
        with pytest.raises(S.StatsError):
            S.qwk(t, bad, 3)
    for k in (1, 0, 2.0, True):
        with pytest.raises(S.StatsError):
            S.qwk([0], [0], k)
    with pytest.raises(S.StatsError):
        S.qwk(['0', '1'], ['0', '1'], 3)
    assert np.isnan(S.qwk([], [], 3))                                                # explicit empty-input undefined


def test_r1_human_label_lattices_are_exact():
    raw = [1.2, 2.6, 3.4, 4.5, 5.9]
    ref = S.persuade_qwk([1, 3, 3, 4, 6], raw)
    assert S.persuade_qwk([1.0, 3.0, 3.0, 4.0, 6.0], raw) == ref                     # integral floats valid
    for bad in ([1, 3, 3, 4, 7], [0, 3, 3, 4, 6], [1, 3.5, 3, 4, 6], [1, 3, 3, 4, 6.0000001]):
        with pytest.raises(S.StatsError):
            S.persuade_qwk(bad, raw)                                                 # never rounded into compliance
    y = [1.0, 1.5, 3.0, 4.5, 5.0]
    ok = S.ellipse_qwk9(y, [1.1, 1.6, 2.9, 4.4, 5.3])
    assert np.isfinite(ok) and np.array_equal(S.ellipse_half_point_categories(y), [0, 1, 4, 7, 8])
    for bad in ([0.5, 1.5, 3, 4.5, 5], [1, 1.5, 3, 4.5, 5.5], [1, 1.25, 3, 4.5, 5], [1, 1.5, 3, 4.5, 4.9999999999]):
        with pytest.raises(S.StatsError):
            S.ellipse_qwk9(bad, [1, 2, 3, 4, 5])
    assert S.ellipse_qwk9(y, [0.2, 1.74, 2.75, 4.25, 9.0]) == S.ellipse_qwk9(y, [1.0, 1.5, 3.0, 4.5, 5.0])  # approved clip/half-up


def test_r1_defined_undefined_outputs_unchanged():
    assert np.isnan(S.spearman([2.0, 2.0, 2.0], [1, 2, 3]))                          # finite constant -> NaN, not a fabricated r
    assert np.isnan(S.pearson([1.0, 1.0], [1.0, 2.0])) and np.isnan(S.spearman([1.0], [2.0]))
    assert np.isnan(S.auroc([1, 2, 3], [1, 1, 1])) and np.isnan(S.average_precision([1, 2], [0, 0]))
    assert np.isnan(S.partial_rank_association([1, 1, 1, 1], [1, 2, 3, 4], [[4, 3, 2, 1]], ['a'] * 4, ['a']))
    assert np.isnan(S.qwk([1, 1], [1, 1], 3))
    r = S.summarise(0.2, [0.1, NAN, 0.3], .95, min_valid_fraction=0.5)            # NaN output counted, not rejected
    assert r['n_undefined'] == 1 and r['interval_reported']
    with pytest.raises(S.StatsError):
        S.summarise(0.2, [0.1, INF, 0.3], .95)


def test_r1_categorical_inputs_must_be_strings():
    with pytest.raises(S.StatsError):
        S.treatment_design({'eff': ['Effective', None, 'Ineffective']}, {'eff': (['Ineffective', 'Effective'], 'Ineffective')}, [], 3)
    with pytest.raises(S.StatsError):
        S.prompt_dummies(['a', NAN], ['a', 'b'])
    with pytest.raises(S.StatsError):
        S.treatment_design({'eff': ['Effective', 'Ineffective']}, {'eff': (['Ineffective', 'Effective'], 'Ineffective')}, [], 3)


def test_r1_infinite_replicate_statistic_is_invalid():
    d = S.make_design(['a', 'b', 'c'])
    with pytest.raises(S.StatsError):
        S.run_bootstrap(d, lambda r, _c: {'x': INF}, 5, 42)
    reps, _ = S.run_bootstrap(d, lambda r, _c: {'x': NAN}, 5, 42)
    assert np.isnan(reps['x']).all()
