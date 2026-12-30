"""RUN-003 integration tests (no ELLIPSE-test or new PERSUADE-test scoring): identities/hashes, test-set loader
alignment, mode separation, independent metric recomputation against the accepted adapters, conversion, and
end-to-end reproduction of accepted VALIDATION predictions by the exact M1/M3/M4 prediction paths used for test."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
import pytest
from dec2026 import ellipse_adapters as E
from dec2026 import run003 as R
from dec2026.bundle01_common import LinearModel, load_persuade_development, sha256_file

RUN001 = ROOT / 'results/dec2026/RUN-001/run001_20261206_v1'
RUN002 = ROOT / 'results/dec2026/RUN-002/run002_20261206_v1'


@pytest.fixture(scope='module')
def ident():
    return R.identities()


def test_identities_bind_to_files(ident):
    s, t = ident['source'], ident['target']
    assert sha256_file(ROOT / s['M1']['model_file']) == s['M1']['model_sha256'] and s['M1']['alpha'] == 0.1
    assert sha256_file(ROOT / s['M3']['model_file']) == s['M3']['model_sha256'] and s['M3']['alpha'] == 100.0
    for k, p in R.SOURCE_M2_FILES.items():
        assert sha256_file(p) == s['M2']['artifacts_sha256'][k]
    for sd in R.SEEDS:
        assert sha256_file(ROOT / f'results/encoder001_runs/lr2e-5_seed{sd}/best_epoch_weights.pt') == \
               s['M4']['weights_sha256'][f'seed{sd}']
        w = t['M4']['seeds'][f'seed{sd}']
        assert sha256_file(ROOT / w['weights_file']) == w['weights_sha256']
    assert [t['M4']['seeds'][f'seed{x}']['epoch'] for x in R.SEEDS] == [4, 4, 3] and t['M2']['alpha'] == 0.1
    assert sha256_file(ROOT / t['M2']['model_file']) == t['M2']['model_sha256']
    assert set(t['controls']) == {'CTRL-MEAN', 'CTRL-LEN'}
    for c in t['controls'].values():
        assert E.control_identity(c['params']).__dict__ == c['identity']


def test_persuade_test_loader_complete_and_aligned():
    ids, texts, prompts, y = R.persuade_test()
    assert len(ids) == len(set(ids)) == len(texts) == len(y) == 10402 and set(np.unique(y)) == set(range(1, 7))
    dev = set(load_persuade_development('train')['essay_id_comp']) | set(load_persuade_development('validation')['essay_id_comp'])
    assert not dev & set(ids)


def test_mode_separation_and_scale():
    va = E.load_partition('validation')
    src = E.ModelIdentity('s', 'persuade_train', 'persuade_1_6', 'x')
    tgt = E.ModelIdentity('t', 'ellipse_train', 'ellipse_native_1_5', 'x')
    raw = np.linspace(0.5, 6.2, len(va.ids))
    assert set(E.evaluate(va, src, va.ids, raw, 'direct_transfer')['metrics']) == {'spearman'}
    with pytest.raises(E.EllipseError):
        E.evaluate(va, src, va.ids, raw, 'target_retrained')
    with pytest.raises(E.EllipseError):
        E.evaluate(va, tgt, va.ids, raw, 'direct_transfer')
    f = R.ellipse_frame(va, raw, 'persuade_1_6')
    assert 'prediction_category' not in f and np.array_equal(f['prediction_raw'], raw)      # no conversion for transfer
    g = R.ellipse_frame(va, np.array([1.24, 1.25, 4.75, 6.0] + [3.0] * (len(va.ids) - 4)), 'ellipse_native_1_5')
    assert g['prediction_category'].tolist()[:4] == [0, 1, 8, 8]


def test_independent_ellipse_metrics_match_adapter_on_accepted_validation_predictions():
    va = E.load_partition('validation')
    p = pd.read_csv(RUN002 / 'm2/predictions/M2_a0p1_validation_predictions.csv', dtype={'text_id_kaggle': str})
    raw = E.align_predictions(va, p['text_id_kaggle'].tolist(), p['prediction_raw'].to_numpy(float))
    ev = E.evaluate(va, E.ModelIdentity('t', 'ellipse_train', 'ellipse_native_1_5', 'x'), va.ids, raw, 'target_retrained')
    ind = R.independent_ellipse(va.overall, va.overall_category, raw, True)
    for k in ind:
        assert abs(ind[k] - ev['metrics'][k]['value']) < 1e-12
    assert R.independent_ellipse(va.overall, va.overall_category, np.full(len(raw), 3.0), True)['spearman'] is None


def test_independent_persuade_metrics_match_historical_evaluator():
    rng = np.random.RandomState(1)
    y = rng.randint(1, 7, 500)
    raw = y + rng.normal(0, 0.8, 500)
    raw[:3] = [0.2, 2.5, 6.9]
    a, b = R.independent_persuade(y, raw), R.persuade_metrics(y, raw)
    assert all(abs(a[k] - b[k]) < 1e-12 for k in a)


def test_m4_model_rejects_wrong_hash(ident):
    with pytest.raises(R.RunError):
        R.m4_model(ROOT / 'results/encoder001_runs/lr2e-5_seed1/best_epoch_weights.pt', '0' * 64, 'cpu')


def test_target_m4_path_reproduces_run002_validation_predictions(ident):
    """Exact test-time loader/tokeniser/predict path (micro-batch 8) on 6 validation essays, CPU."""
    import torch
    torch.set_num_threads(2)
    va = E.load_partition('validation')
    si = ident['target']['M4']['seeds']['seed3']
    st = ident['target']['M4']['standardiser']
    m = R.m4_model(ROOT / si['weights_file'], si['weights_sha256'], 'cpu')
    raw, _ = R.m4_predict(m, R.tokenize(va.texts[:6]), st['mean'], st['std'], 'cpu')
    saved = pd.read_csv(RUN002 / 'm4/lr2e-5_seed3/predictions/epoch_3_validation_predictions.csv')
    assert saved['text_id_kaggle'].tolist()[:6] == va.ids[:6]
    assert np.abs(raw - saved['prediction_raw'].to_numpy()[:6]).max() < 1e-4                  # MPS (saved) vs CPU


def test_m1_path_reproduces_run001_validation_predictions(ident):
    from dec2026 import m1_features as m1
    va = load_persuade_development('validation').iloc[:12]
    X, _ = m1.extract(va['full_text'].tolist(), m1.load_pipeline(), batch_size=32)
    lm = LinearModel.load(ROOT / ident['source']['M1']['model_file'], ident['source']['M1']['model_sha256'])
    saved = pd.read_csv(RUN001 / 'predictions/M1_a0p1_validation_predictions.csv', dtype={'essay_id_comp': str})
    assert saved['essay_id_comp'].tolist()[:12] == va['essay_id_comp'].tolist()
    assert np.abs(lm.predict(X) - saved['prediction_raw'].to_numpy()[:12]).max() < 1e-9


def test_m3_path_reproduces_run001_validation_predictions(ident, tmp_path):
    from dec2026 import m3_encoder as m3
    va = load_persuade_development('validation').iloc[:5]
    ids, texts = va['essay_id_comp'].tolist(), va['full_text'].tolist()
    res = m3.run_extraction(ids, texts, tmp_path / 'm3', 'cpu', 'unit_test', max_essays=5, max_seconds=600,
                            shard_size=32, micro_batch=8, authorised_run_id='unit-test')
    assert res['complete']
    X = m3.load_shards(tmp_path / 'm3', ids, texts, 'cpu', 'unit_test')
    lm = LinearModel.load(ROOT / ident['source']['M3']['model_file'], ident['source']['M3']['model_sha256'])
    saved = pd.read_csv(RUN001 / 'predictions/M3_a100_validation_predictions.csv', dtype={'essay_id_comp': str})
    assert saved['essay_id_comp'].tolist()[:5] == ids
    assert np.abs(lm.predict(X) - saved['prediction_raw'].to_numpy()[:5]).max() < 1e-4       # MPS (saved) vs CPU


def test_historical_test_predictions_are_frozen():
    freeze = json.loads(R.HIST_FREEZE.read_text())['prediction_sha256']
    for s in ['TEXT001-RIDGE-a1'] + [f'lr2e-5_seed{x}' for x in R.SEEDS]:
        assert sha256_file(R.HIST_PRED / f'{s}_test_predictions.csv') == freeze[f'{s}_test_predictions.csv']
