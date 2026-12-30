"""Shared helper tests (used by MOD-001 and MOD-002): training-only scaler/Ridge, decomposition, persistence,
selection rule, cache identity and the A1.1 development membership join. Hand-derived expectations."""
import json
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import numpy as np
import pytest
from dec2026.bundle01_common import (EXCLUDED_DEV_ESSAY, BundleError, LinearModel, fit_linear, load_persuade_development,
                                     qwk_ties_with_top, read_matrix_cache, select_alpha,
                                     select_with_qwk_ties, spec_hashes, write_matrix_cache)

RNG = np.random.default_rng(0)
X_TR, Y_TR = RNG.normal(size=(40, 5)) * [1, 10, .1, 3, 1], RNG.normal(3, 1, size=40)
IDS = [f'e{i}' for i in range(40)]
NAMES = list('abcde')


def test_closed_form_single_feature_ridge():
    m = fit_linear([[1.], [2.], [3.]], [1., 2., 3.], 1.0, ['x'], 'train', ['a', 'b', 'c'])
    s = math.sqrt(2 / 3)                         # population SD of 1,2,3
    assert m.mean[0] == 2 and math.isclose(m.scale[0], s)
    assert math.isclose(m.coef[0], (2 / s) / (3 + 1))  # sum z*(y-ybar) / (sum z^2 + alpha)
    assert math.isclose(m.intercept, 2.0)


def test_fit_refuses_non_training_partition_and_bad_inputs():
    for part in ('validation', 'test', 'Train'):
        with pytest.raises(BundleError):
            fit_linear(X_TR, Y_TR, 1.0, NAMES, part, IDS)
    with pytest.raises(BundleError):
        fit_linear(X_TR, Y_TR, 1.0, NAMES, 'train', IDS[:-1] + ['e0'])      # duplicated id
    with pytest.raises(BundleError):
        fit_linear(X_TR, Y_TR, 5.0, NAMES, 'train', IDS)                     # alpha outside the grid
    bad = X_TR.copy(); bad[0, 0] = np.nan
    with pytest.raises(BundleError):
        fit_linear(bad, Y_TR, 1.0, NAMES, 'train', IDS)
    with pytest.raises(BundleError):
        fit_linear(X_TR, Y_TR[:-1], 1.0, NAMES, 'train', IDS)


def test_scaler_statistics_are_training_only():
    m = fit_linear(X_TR, Y_TR, 10.0, NAMES, 'train', IDS)
    np.testing.assert_array_equal(m.mean, X_TR.mean(0))
    np.testing.assert_allclose(m.scale, X_TR.std(0, ddof=0))
    X_VA = RNG.normal(50, 9, size=(30, 5))                 # wildly different validation rows
    m.predict(X_VA)
    np.testing.assert_array_equal(m.mean, X_TR.mean(0))    # prediction never refits


def test_matches_sklearn_pipeline_and_exact_decomposition():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    for alpha in (0.1, 1.0, 10.0, 100.0):
        m = fit_linear(X_TR, Y_TR, alpha, NAMES, 'train', IDS)
        ref = make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver='cholesky')).fit(X_TR, Y_TR)
        X = RNG.normal(size=(7, 5))
        np.testing.assert_allclose(m.predict(X), ref.predict(X), rtol=0, atol=1e-12)
        d = m.decompose(X)
        np.testing.assert_allclose(d['intercept'] + d['standardised_contributions'].sum(1), m.predict(X), atol=1e-12)
        np.testing.assert_allclose(d['raw_intercept'] + d['raw_contributions'].sum(1), m.predict(X), atol=1e-10)


def test_constant_training_column_recorded_and_finite():
    X = X_TR.copy(); X[:, 2] = 4.0
    m = fit_linear(X, Y_TR, 1.0, NAMES, 'train', IDS)
    assert m.meta['constant_columns'] == ['c'] and m.scale[2] == 1.0 and m.coef[2] == 0.0


def test_save_load_bitwise_and_immutability(tmp_path):
    m = fit_linear(X_TR, Y_TR, 1.0, NAMES, 'train', IDS, meta={'model': 'unit'})
    sha = m.save(tmp_path / 'm.json')
    with pytest.raises(FileExistsError):
        m.save(tmp_path / 'm.json')
    back = LinearModel.load(tmp_path / 'm.json', expected_sha256=sha)
    X = RNG.normal(size=(9, 5))
    assert np.array_equal(back.predict(X), m.predict(X))
    assert back.meta['train_ids_sha256'] == m.meta['train_ids_sha256']
    with pytest.raises(BundleError):
        LinearModel.load(tmp_path / 'm.json', expected_sha256='0' * 64)
    with pytest.raises(BundleError):
        back.predict(X[:, :4])


def test_select_alpha_rule():
    r = lambda a, q, e: {'alpha': a, 'qwk': q, 'mae': e}
    assert select_alpha([r(.1, .80, .5), r(1, .79995, .4), r(10, .7999, .1)])['selected_alpha'] == 1   # .7999 not a tie (A3)
    assert select_alpha([r(.1, .80, .4), r(1, .80, .4), r(100, .80, .4)])['selected_alpha'] == .1       # then smaller alpha
    # comparison is against the top, not chained: .79991 ties top, .79982 ties .79991 but not the top
    assert select_alpha([r(1, .8, .5), r(10, .79991, .5), r(100, .79982, .01)])['tied_alphas'] == [1, 10]
    with pytest.raises(BundleError):
        select_alpha([r(1, float('nan'), .1)])


# ---------------------------------------------------------------- CORRECTION_01 / A3 regression tests
def test_a3_decimal_tie_boundaries():
    # 0.8 - 0.7999 is 0.0001 exactly in decimal (binary float subtraction gives 9.99999999999e-05): NOT a tie
    assert .8 - .7999 < 1e-4                              # documents the float defect being fixed
    assert qwk_ties_with_top([.8, .7999]) == [True, False]
    assert qwk_ties_with_top([.8, .7999000001]) == [True, True]
    assert qwk_ties_with_top([.8, .7998999999]) == [True, False]
    assert qwk_ties_with_top([np.float64(.8), np.float32(.5)]) == [True, False]


def test_a3_lower_mae_exactly_0001_below_top_does_not_displace_top():
    r = lambda a, q, e: {'alpha': a, 'qwk': q, 'mae': e}
    out = select_alpha([r(.1, .8, .9), r(1, .7999, .01)])
    assert out['selected_alpha'] == .1 and out['tied_alphas'] == [.1]
    assert select_alpha([r(.1, .8, .9), r(1, .7999000001, .01)])['selected_alpha'] == 1


def test_a3_order_independence_and_no_chained_ties():
    import itertools
    r = lambda a, q, e: {'alpha': a, 'qwk': q, 'mae': e}
    recs = [r(.1, .8, .5), r(1, .79991, .5), r(10, .79982, .01), r(100, .7999, .001)]
    for perm in itertools.permutations(recs):
        out = select_alpha(list(perm))
        assert out['selected_alpha'] == .1 and sorted(out['tied_alphas']) == [.1, 1]


def test_a3_generic_finalist_tiebreak():
    # between-approach order: QWK ties, then MAE, then measured inference time, then model id
    recs = [{'id': 'm3', 'qwk': .8, 'mae': .5, 't': 2.0}, {'id': 'm1', 'qwk': .79995, 'mae': .5, 't': 1.0},
            {'id': 'm2', 'qwk': .79995, 'mae': .5, 't': 1.0}, {'id': 'm0', 'qwk': .7999, 'mae': .1, 't': .1}]
    sel = select_with_qwk_ties(recs, lambda x: (x['mae'], x['t'], x['id']))
    assert sel['best']['id'] == 'm1' and [x['id'] for x in sel['tied']] == ['m3', 'm1', 'm2']


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -float('inf'), None, True, '0.8'])
def test_a3_non_finite_or_non_numeric_metrics_rejected(bad):
    r = lambda a, q, e: {'alpha': a, 'qwk': q, 'mae': e}
    with pytest.raises(BundleError):
        qwk_ties_with_top([.8, bad])
    with pytest.raises(BundleError):
        select_alpha([r(1, .8, .1), r(10, .8, bad)])
    with pytest.raises(BundleError):
        qwk_ties_with_top([])


def test_spec_hashes_include_a3():
    assert 'docs/dec2026/EXPERIMENT_SPEC_v1.0_A3.md' in spec_hashes()


def test_matrix_cache_identity(tmp_path):
    texts = ['one', 'two', 'three']
    X = np.arange(6, dtype=float).reshape(3, 2)
    ident = {'model': 'unit', 'code': 'abc'}
    write_matrix_cache(tmp_path / 'c', ['a', 'b', 'c'], texts, X, ['x', 'y'], ident)
    got, _ = read_matrix_cache(tmp_path / 'c', ident, ['a', 'b', 'c'], texts)
    assert np.array_equal(got, X)
    for bad in [({**ident, 'code': 'abd'}, ['a', 'b', 'c'], texts), (ident, ['b', 'a', 'c'], texts),
                (ident, ['a', 'b', 'c'], ['one', 'two', 'three '])]:
        with pytest.raises(BundleError):
            read_matrix_cache(tmp_path / 'c', *bad)
    with pytest.raises(FileExistsError):
        write_matrix_cache(tmp_path / 'c', ['a', 'b', 'c'], texts, X, ['x', 'y'], ident)
    with pytest.raises(BundleError):
        write_matrix_cache(tmp_path / 'd', ['a', 'a', 'c'], texts, X, ['x', 'y'], ident)
    raw = (tmp_path / 'c.npz').read_bytes()
    (tmp_path / 'c.npz').write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(BundleError):
        read_matrix_cache(tmp_path / 'c', ident, ['a', 'b', 'c'], texts)


def test_development_loader_respects_approved_membership():
    """A1.1 regression fixture: the excluded essay is in the raw span audit but never in development data."""
    root = Path(__file__).resolve().parents[2]
    raw_ids = set()
    with open(root / 'data/dec2026/persuade_train_span_manifest.jsonl') as f:
        for line in f:
            if EXCLUDED_DEV_ESSAY in line:
                raw_ids.add(json.loads(line)['essay_id_comp'])
                break
    assert raw_ids == {EXCLUDED_DEV_ESSAY}
    tr, va = load_persuade_development('train'), load_persuade_development('validation')
    assert (len(tr), len(va)) == (12473, 3120)
    assert EXCLUDED_DEV_ESSAY not in set(tr['essay_id_comp']) | set(va['essay_id_comp'])
    assert not set(tr['essay_id_comp']) & set(va['essay_id_comp'])
    with pytest.raises(BundleError):
        load_persuade_development('test')
