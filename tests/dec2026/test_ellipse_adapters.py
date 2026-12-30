"""DAT-002 tests: exact native labels, hand-derived 9-category QWK, clipped errors, rank metrics, transfer vs retraining
separation, row alignment, train-only controls and frozen membership. No model is fitted or run on the test partition."""
import json
import math
import shutil
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import numpy as np
import pytest
from dec2026 import ellipse_adapters as E

SRC = E.ModelIdentity('M2-persuade', 'persuade_train', 'persuade_1_6', 'a' * 64)
TGT = E.ModelIdentity('M2-ellipse', 'ellipse_train', 'ellipse_native_1_5', 'b' * 64)


@pytest.fixture(scope='module')
def parts():
    return E.load_partition('train'), E.load_partition('validation')


# ---------------------------------------------------------------- labels
@pytest.mark.parametrize('raw,cat', [('1', 0), ('1.0', 0), ('1.5', 1), ('2.50', 3), ('3', 4), ('4.5', 7), ('5', 8),
                                     ('5.00', 8)])
def test_exact_native_labels(raw, cat):
    assert E.native_label_category(raw) == cat


@pytest.mark.parametrize('raw', ['5.5', '0.5', '0', '1.25', '4.75', '4.9999999999999999999', '3.0000000000000001', ' 3',
                                 '3 ', '+3', '3e0', '3.', '.5', 'nan', 'inf', '', '3,5', '-1', 3.0, None, b'3'])
def test_invalid_or_precision_rounded_labels_fail_closed(raw):
    with pytest.raises(E.EllipseError):
        E.parse_native_label(raw)


# ---------------------------------------------------------------- QWK (9 categories) known answers
def test_qwk_perfect_reversed_and_absent_middle():
    assert E.qwk_native([0, 3, 8], [0, 3, 8])['value'] == 1.0
    assert math.isclose(E.qwk_native([0, 8], [8, 0])['value'], -1.0)
    assert math.isclose(E.qwk_native([0, 0, 8, 8], [0, 8, 8, 8])['value'], 0.5)
    # categories 0,2,8 keep their native distances: 1 - (4/64)/(60/64) = 14/15 (collapsing to 0,1,2 would give 2/3)
    assert math.isclose(E.qwk_native([0, 2, 8], [2, 2, 8])['value'], 14 / 15)


def test_qwk_matches_reference_with_all_nine_labels():
    from sklearn.metrics import cohen_kappa_score
    rng = np.random.default_rng(3)
    for _ in range(20):
        t, p = rng.integers(0, 9, 60), rng.integers(2, 7, 60)
        ref = cohen_kappa_score(t, p, weights='quadratic', labels=list(range(9)))
        assert math.isclose(E.qwk_native(t, p)['value'], ref, abs_tol=1e-12)


def test_qwk_undefined_and_invalid():
    u = E.qwk_native([4, 4, 4], [4, 4, 4])
    assert u['defined'] is False and u['value'] is None and 'zero' in u['reason']
    assert E.qwk_native([], [])['defined'] is False
    for t, p in (([0, 9], [0, 1]), ([0, 1], [0, -1]), ([0, 1], [0])):
        with pytest.raises(E.EllipseError):
            E.qwk_native(t, p)


# ---------------------------------------------------------------- CORRECTION_01 / R2 regression tests
@pytest.mark.parametrize('t,p', [([0, 2.9], [0, 2]), ([0, 2], [0, 2.9]),           # fractional positive, either side
                                 ([0, -0.1], [0, 0]), ([0, 0], [0, -0.1]),          # fractional negative near zero
                                 ([0, float('nan')], [0, 1]), ([0, 1], [0, float('inf')]), ([0, 1], [0, -float('inf')]),
                                 ([0, 9], [0, 1]), ([0, 1], [0, -1]), ([0, 8.0], [0, 9.0]),   # outside grid
                                 ([0, 1], [0]), ([[0, 1]], [[0, 1]]), ([0, 1], [[0, 1]]),     # shape / dimensionality
                                 ([True, False], [1, 0]), (['0', '1'], [0, 1]), ([0, 1], [0, 1 + 0j])])  # non-numeric
def test_qwk_rejects_invalid_categories_before_int_conversion(t, p):
    with pytest.raises(E.EllipseError):
        E.qwk_native(t, p)


def test_qwk_accepts_integer_valued_floats_and_keeps_semantics():
    assert E.qwk_native([0.0, 3.0, 8.0], [0.0, 3.0, 8.0])['value'] == 1.0
    assert math.isclose(E.qwk_native(np.array([0., 2., 8.]), np.array([2, 2, 8]))['value'], 14 / 15)
    assert E.qwk_native(np.array([], dtype=float), np.array([], dtype=float))['reason'] == 'no essays'


def test_qwk_constant_on_one_side_only_is_defined():
    # zero denominator needs truth AND predictions in one and the same category; constant on one side is defined
    d = E.qwk_native([4, 4, 4], [5, 5, 5])
    assert d['defined'] is True and d['value'] == 0.0
    assert E.qwk_native([4, 4, 4], [3, 4, 5])['value'] == 0.0
    assert 'one and the same' in E.qwk_native([4, 4], [4, 4])['reason']


@pytest.mark.parametrize('raw,cat', [(1.2499999, 0), (1.25, 1), (2.75, 4), (3.75, 6), (4.7499999, 7), (4.75, 8),
                                     (-3, 0), (0.99, 0), (5.2, 8), (17, 8)])
def test_prediction_half_up_ties_and_clipping(raw, cat):
    assert E.prediction_categories([raw])[0] == cat


@pytest.mark.parametrize('bad', [[float('nan')], [float('inf')], [None], ['x'], [[1, 2]]])
def test_invalid_predictions_rejected(bad):
    with pytest.raises(E.EllipseError):
        E.prediction_categories(bad)


def test_clipped_errors_and_spearman():
    e = E.clipped_errors([1.0, 5.0], [0.0, 6.5])
    assert e['mae']['value'] == 0 and e['rmse']['value'] == 0          # clipped to [1,5] first
    e = E.clipped_errors([1.0, 3.0], [2.0, 2.0])
    assert e['mae']['value'] == 1 and e['rmse']['value'] == 1
    assert math.isclose(E.spearman([1, 2, 3, 4], [10, 20, 30, 99])['value'], 1.0)
    assert math.isclose(E.spearman([1, 2, 3, 4], [9, 8, 7, 1])['value'], -1.0)
    assert math.isclose(E.spearman([1, 2, 3], [0.5, 9.0, 2.0])['value'], 0.5)      # raw, unclipped ranks
    for y, r in (([3, 3, 3], [1, 2, 3]), ([1, 2, 3], [2, 2, 2]), ([2], [2])):
        assert E.spearman(y, r)['defined'] is False


# ---------------------------------------------------------------- transfer vs retraining separation
def _keys(d):
    out = set()
    if isinstance(d, dict):
        for k, v in d.items():
            out.add(k)
            out |= _keys(v)
    return out


def test_direct_transfer_reports_rank_metrics_only(parts):
    _, va = parts
    raw = va.overall * 1.2 + 0.4                                        # synthetic source-scale predictions (no model)
    res = E.evaluate(va, SRC, va.ids, raw, 'direct_transfer')
    assert not _keys(res) & {'qwk_native9', 'mae', 'rmse'}
    assert math.isclose(res['metrics']['spearman']['value'], 1.0)
    assert res['prompt_macro']['spearman']['defined_prompts'] + res['prompt_macro']['spearman']['undefined_prompts'] == 37


def test_mode_identity_mismatch_is_rejected(parts):
    _, va = parts
    with pytest.raises(E.EllipseError):
        E.evaluate(va, SRC, va.ids, va.overall, 'target_retrained')     # source scale in target-error mode
    with pytest.raises(E.EllipseError):
        E.evaluate(va, TGT, va.ids, va.overall, 'direct_transfer')
    with pytest.raises(E.EllipseError):
        E.evaluate(va, E.ModelIdentity('x', 'persuade_train', 'ellipse_native_1_5', 'c'), va.ids, va.overall,
                   'target_retrained')                                  # relabelling the scale does not help
    with pytest.raises(E.EllipseError):
        E.evaluate(va, TGT, va.ids, va.overall, 'calibrated_transfer')


def test_target_mode_perfect_predictions_and_alignment(parts):
    tr, va = parts
    rng = np.random.default_rng(0)
    order = rng.permutation(len(va.ids))
    res = E.evaluate(va, TGT, [va.ids[i] for i in order], va.overall[order], 'target_retrained')
    m = res['metrics']
    assert m['qwk_native9']['value'] == 1.0 and m['mae']['value'] == 0 and m['rmse']['value'] == 0
    assert math.isclose(m['spearman']['value'], 1.0) and res['n'] == 691
    with pytest.raises(E.EllipseError):
        E.evaluate(tr, TGT, tr.ids, tr.overall, 'target_retrained')       # no evaluation on the fitting partition
    for ids, raw in ((va.ids[:-1], va.overall[:-1]), (va.ids[:-1] + ['NOPE'], va.overall),
                     (va.ids[:-1] + va.ids[:1], va.overall)):
        with pytest.raises(E.BundleError):          # EllipseError or the shared duplicate-id BundleError
            E.align_predictions(va, ids, raw)


def test_output_paths_separate_and_immutable(parts, tmp_path, monkeypatch):
    _, va = parts
    monkeypatch.setattr(E, 'RESULTS_ROOT', tmp_path)
    a, b = E.output_path(SRC, 'direct_transfer', 'test'), E.output_path(TGT, 'target_retrained', 'test')
    assert a != b and 'direct_transfer' in a.parts and 'target_retrained' in b.parts
    res = E.evaluate(va, SRC, va.ids, va.overall, 'direct_transfer')
    p = E.write_result(res, SRC)
    with pytest.raises(FileExistsError):
        E.write_result(res, SRC)
    assert json.loads(p.read_text())['mode'] == 'direct_transfer'


# ---------------------------------------------------------------- inputs, controls, membership
def test_model_inputs_are_ids_and_text_only(parts):
    tr, _ = parts
    ids, texts = tr.model_inputs()
    assert len(ids) == len(texts) == 2683 and all(isinstance(t, str) for t in texts)
    assert not hasattr(tr, 'num_words') and not hasattr(tr, 'MTLD') and set(tr.traits) == set(E.TRAITS)


def test_controls_fit_on_ellipse_train_only(parts):
    tr, va = parts
    for f in (E.fit_mean_control, E.fit_length_control, E.training_target):
        with pytest.raises(E.EllipseError):
            f(va)
    mean = E.fit_mean_control(tr)
    assert mean['mean'] == float(tr.overall.mean()) and mean['n_train'] == 2683
    ln = E.fit_length_control(tr)
    x = np.log1p([len(t.split()) for t in tr.texts])
    slope = np.cov(x, tr.overall, bias=True)[0, 1] / x.var()
    assert math.isclose(ln['slope_per_log1p_word'], slope, rel_tol=1e-9)
    assert math.isclose(ln['intercept'], tr.overall.mean() - slope * x.mean(), rel_tol=1e-9)
    pred = E.predict_control(ln, va.texts)
    assert pred.shape == (691,) and np.isfinite(pred).all()
    assert E.control_identity(ln).trained_on == 'ellipse_train'


def test_frozen_membership_and_test_gate(parts, tmp_path, monkeypatch):
    tr, va = parts
    assert (len(tr.ids), len(va.ids)) == (2683, 691) and not set(tr.ids) & set(va.ids)
    with pytest.raises(E.EllipseError):
        E.load_partition('test')
    with pytest.raises(E.EllipseError):
        E.load_partition('dev')
    fake = tmp_path / 'data'
    shutil.copytree(E.DATA, fake, ignore=shutil.ignore_patterns('*.jsonl', 'raw'))
    p = fake / 'ellipse_validation.csv'
    p.write_text(p.read_text(encoding='utf-8').replace('\r\n', '\n', 1), encoding='utf-8')
    monkeypatch.setattr(E, 'DATA', fake)
    with pytest.raises(E.EllipseError):                # any byte change in a frozen partition fails the hash check
        E.load_partition('validation')
