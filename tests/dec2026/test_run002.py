"""RUN-002 tests: A3 epoch/LR selection, target-only statistics, split identity/disjointness, saved M2 artifact reload
equivalence, native conversion, original-weight check, and the historical training loop driven through the ELLIPSE
validation hook on a tiny CPU model (no real checkpoint, no ELLIPSE test access)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tests'))
import numpy as np
import pytest
import torch
from dec2026 import ellipse_adapters as E
from dec2026 import run002 as R


# ---------------------------------------------------------------- selection
def test_epoch_selection_a3_ties_mae_then_earlier_epoch():
    e = lambda k, q, m: {'epoch': k, 'qwk': q, 'mae': m}
    assert R.select_epoch_a3([e(1, .70, .5), e(2, .72, .5), e(3, .71, .4)])['epoch'] == 2
    assert R.select_epoch_a3([e(1, .72, .5), e(2, .72005, .4), e(3, .7, .1)])['epoch'] == 2        # tie -> MAE
    assert R.select_epoch_a3([e(1, .72, .4), e(2, .72, .4), e(3, .1, .1)])['epoch'] == 1             # -> earlier
    assert R.select_epoch_a3([e(4, .8, .9), e(3, .7999, .01), e(1, .1, .1), e(2, .1, .1)])['epoch'] == 4  # exact boundary
    s = R.select_epoch_a3([e(1, .8, .9), e(2, .79991, .9), e(3, .79982, .01), e(4, .1, .1)])
    assert s['epoch'] == 1 and s['tied_with_top'] == [1, 2]                                          # no chaining
    for bad in (None, float('nan'), True):
        with pytest.raises(R.BundleError):
            R.select_epoch_a3([e(1, bad, .1), e(2, .5, .1)])


def runs_with(q, m=None):
    m = m or {lr: [.5, .5, .5] for lr in R.LRS}
    return {lr: {s: {'status': 'ok', 'qwk': q[lr][i], 'mae': m[lr][i]} for i, s in enumerate(R.SEEDS)} for lr in R.LRS}


def test_lr_selection_mean_of_seeds_a3_ties_and_stop_on_missing():
    r = R.select_lr_a3(runs_with({1e-5: [.70, .71, .72], 2e-5: [.74, .60, .70]}))
    assert r['selected_learning_rate'] == 1e-5 and np.isclose(r['per_learning_rate'][0]['qwk'], .71)   # mean, not best seed
    r = R.select_lr_a3(runs_with({1e-5: [.7, .7, .7], 2e-5: [.70003, .70003, .70003]},
                                 {1e-5: [.5, .5, .5], 2e-5: [.4, .4, .4]}))
    assert r['selected_learning_rate'] == 2e-5 and r['tied_with_top'] == [1e-5, 2e-5]
    r = R.select_lr_a3(runs_with({1e-5: [.7] * 3, 2e-5: [.7] * 3}))
    assert r['selected_learning_rate'] == 1e-5                                                     # lower LR
    bad = runs_with({1e-5: [.7] * 3, 2e-5: [.9] * 3})
    bad[2e-5][3] = {'status': 'failed'}
    assert R.select_lr_a3(bad)['decision'] == 'STOP_FOR_REVIEW'
    del bad[2e-5][3]
    assert R.select_lr_a3(bad)['decision'] == 'STOP_FOR_REVIEW'


# ---------------------------------------------------------------- data identity and target-only statistics
@pytest.fixture(scope='module')
def parts():
    return R.partitions()


def test_frozen_partitions_disjoint_and_sized(parts):
    tr, va = parts
    assert (len(tr.ids), len(va.ids)) == (2683, 691) and not set(tr.ids) & set(va.ids)
    assert tr.name == 'train' and va.name == 'validation'


def test_standardiser_is_training_only(parts):
    tr, va = parts
    st = R.target_standardiser(tr)
    assert np.isclose(st['mean'], tr.overall.mean()) and np.isclose(st['std'], tr.overall.std(ddof=0))
    with pytest.raises(E.EllipseError):
        R.target_standardiser(va)


def test_split_overlap_detected(parts):
    tr, va = parts
    import copy
    v2 = copy.copy(va)
    v2.ids = list(va.ids[:-1]) + [tr.ids[0]]
    with pytest.raises(R.RunError):
        R.check_split_disjoint(tr, v2)
    v3 = copy.copy(va)
    v3.texts = list(va.texts[:-1]) + [tr.texts[5]]
    with pytest.raises(R.RunError):
        R.check_split_disjoint(tr, v3)


# ---------------------------------------------------------------- conversion and M2 artifacts
def test_prediction_frame_native_conversion(parts):
    _, va = parts
    raw = np.full(len(va.ids), 2.75)
    raw[:4] = [0.2, 1.2499, 4.75, 6.1]
    f = R.prediction_frame(va, raw)
    assert f['prediction_clipped'].tolist()[:4] == [1.0, 1.2499, 4.75, 5.0]
    assert f['prediction_category'].tolist()[:5] == [0, 0, 8, 8, 4]          # 2.75 -> 3.0 (half up) -> 2*3-2
    assert f['text_id_kaggle'].tolist() == va.ids


def test_saved_tfidf_ridge_reload_equals_fitted(tmp_path):
    import text001
    cfg_vec = json.loads((ROOT / R.VEC_CONFIG).read_text())
    texts = [f'essay {i} about phones and school rules {"and more words" * (i % 3)} topic {i % 4}' for i in range(40)]
    vec = text001.build_vectorizer(cfg_vec, min_df=1)
    X = vec.fit_transform(texts[:30])
    y = np.linspace(1, 5, 30)
    from sklearn.linear_model import Ridge
    m = Ridge(alpha=1.0, solver='lsqr', tol=1e-6, max_iter=10000).fit(X, y)
    d = tmp_path / 'fitted'
    R.save_vectorizer(vec, d)
    np.savez(d / 'm.npz', coef=m.coef_, intercept=np.float64(m.intercept_))
    s = R.SavedTfidfRidge(d, cfg_vec)
    assert abs(s.features(texts[30:]) - vec.transform(texts[30:])).max() < 1e-12
    assert np.abs(s.predict(texts[30:], 'm.npz') - m.predict(vec.transform(texts[30:]))).max() < 1e-12
    with pytest.raises(FileExistsError):
        R.save_vectorizer(vec, d)


# ---------------------------------------------------------------- original weights and the training-loop hook
def tiny_encoder():
    from test_encoder001_model import tiny_model
    return tiny_model(dropout=0.0, dtype=torch.float32).encoder


def test_initial_weight_check_detects_any_changed_tensor():
    enc = tiny_encoder()
    sd = {'deberta.' + k: v.clone() for k, v in enc.state_dict().items()}
    assert R.initial_weight_check(enc, sd)['all_equal_to_original_pretrained']
    k = next(iter(sd))
    sd[k] = sd[k] + 1e-6
    with pytest.raises(R.RunError):
        R.initial_weight_check(enc, sd)


def fake_partition(n=21, seed=3):
    rng = np.random.RandomState(seed)
    y = np.concatenate([np.arange(1.0, 5.5, 0.5), rng.choice(np.arange(1.0, 5.5, 0.5), n - 9)])
    return E.Partition('validation', [f'V{i:03d}' for i in range(n)], ['x'] * n, ['A' if i % 2 else 'B' for i in range(n)],
                       y, (2 * y - 2).astype(int), {}, 'fake')


def test_historical_loop_with_target_hook_on_tiny_model(tmp_path):
    from test_encoder001_model import essays, tiny_model
    import encoder001_train as et
    from encoder001_model import fit_standardiser
    orig = et.validate_epoch
    rng = np.random.RandomState(5)
    ytr = rng.choice(np.arange(1.0, 5.5, 0.5), 37)
    mean, std = fit_standardiser(ytr)
    va = fake_partition()
    data = et.Data(train_ids=essays(37, 11), train_y=ytr, val_ids=essays(21, 12), val_meta=None, bounds=None,
                   mean=mean, std=std, extra={'validation_partition': va})
    spec = et.RunSpec(run_id='t', lr=1e-3, seed=1, epochs=2, effective_batch=16, micro_batch=1, recovery_every_steps=1,
                      val_micro_batch=4, chunk_budget=7, min_free_gib=0.0)
    with R.target_hooks():
        man = et.train_run(spec, data, lambda: tiny_model(dropout=0.1, dtype=torch.float32), tmp_path / 'r', 'cpu',
                           log=lambda *_: None)
    assert et.validate_epoch is orig                                     # hook removed afterwards
    assert man['status'] == 'completed' and len(man['epochs']) == 2
    import pandas as pd
    for e in (1, 2):
        mj = json.loads((tmp_path / 'r/metrics' / f'epoch_{e}_validation_metrics.json').read_text())
        assert mj['validation_mode']['model_training_during_validation'] is False
        assert mj['metrics']['mode'] == 'target_retrained' and 'qwk_native9' in mj['metrics']['metrics']
        w = tmp_path / 'r/epoch_weights' / f'epoch_{e}.pt'
        assert R.sha256_file(w) == mj['epoch_weights']['sha256']
        pr = pd.read_csv(tmp_path / 'r/predictions' / f'epoch_{e}_validation_predictions.csv')
        assert pr['text_id_kaggle'].tolist() == va.ids and set(pr['prediction_category']) <= set(range(9))
        # reload the saved epoch weights and reproduce the saved validation predictions
        from encoder001_model import from_z, predict_z
        m = tiny_model(dropout=0.1, dtype=torch.float32)
        m.load_state_dict(torch.load(w, weights_only=True))
        z, _ = predict_z(m, data.val_ids, 4, 'cpu', 7)
        assert np.abs(from_z(z, mean, std) - pr['prediction_raw'].to_numpy()).max() < 1e-5
    # the loop's own best-epoch file still follows the unchanged historical rule
    assert (tmp_path / 'r/best_epoch_weights.pt').exists()


def test_write_new_refuses_overwrite(tmp_path):
    R.write_new(tmp_path / 'a.json', {'x': 1})
    with pytest.raises(FileExistsError):
        R.write_new(tmp_path / 'a.json', {'x': 2})
