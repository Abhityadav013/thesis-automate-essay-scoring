"""RUN-003: source PERSUADE-test extension (M1/M3) and external ELLIPSE-test evaluation (direct transfer vs target retrained).

Protocol: EXPERIMENT_SPEC v1.0 + A1/A2/A3 (E2, E3, E4); contract docs/dec2026/claude_tasks/RUN-003.md; release
FINAL_EXECUTION_BUNDLE.md. Identities: SOURCE from RUN-001 selection.json (+ M1/M3 candidate identities), TARGET from
RUN-002 selection.json. No fitting, selection or exclusion uses any test output; every model is a frozen artifact.

Parts (each writes new files only; run_config.json binds code/config/input hashes before any test scoring):
  E2  PERSUADE test (historical exposure disclosed): M1 alpha0.1 and M3 alpha100 predictions from frozen source scalers/
      heads; M3 = ORIGINAL frozen DeBERTa, full content via the accepted chunked extraction. Historical M2/M4 test
      predictions are only VERIFIED (hashes, recomputed pooled metrics), never replaced or re-predicted.
  E3  ELLIPSE test (2,196 frozen ids) DIRECT TRANSFER: source M2 (TEXT001-RIDGE-a1) and source M4 LR2e-5 seeds 1-3 epoch 4.
      Raw 1-6-scale outputs; Spearman only (overall, promptwise, macro); no calibration, no scale conversion, no QWK/MAE.
  E4  ELLIPSE test TARGET RETRAINED: target M2 alpha0.1, target M4 LR2e-5 seeds1/2 epoch4 + seed3 epoch3, target controls
      (train-fitted mean and length). Native 9-category QWK, clipped MAE/RMSE, Spearman.
  M4 per-seed outputs are all kept; summaries are means of seed-level metrics (never an ensemble or best seed).
  M4 inference: historical eval-mode predict_z, chunk budget 510, micro-batch 8 (historical test and RUN-002 validation).

Commands: freeze | m1-test | m3-extract --device mps --max-seconds S | m3-test | persuade-historical |
          ellipse-source --device D | ellipse-target --device D | verify | manifest
"""
from __future__ import annotations

import argparse
import os
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import ellipse_adapters as E
from .bundle01_common import (ROOT, BundleError, LinearModel, check_unique_ids, historical_import, read_matrix_cache,
                              sha256_file, sha256_json, sha256_text, spec_hashes, write_matrix_cache)
from .run001 import persuade_metrics, prediction_table, save_csv_new
from .run002 import SavedTfidfRidge, _env, utc, write_new

RUN_ID = 'run003_20261206_v1'
OUT = ROOT / 'results/dec2026/RUN-003' / RUN_ID
RUN001_SEL = ROOT / 'results/dec2026/RUN-001/run001_20261206_v1/selection.json'
RUN002_SEL = ROOT / 'results/dec2026/RUN-002/run002_20261206_v1/selection.json'
RUN002_CONTROLS = ROOT / 'results/dec2026/RUN-002/run002_20261206_v1/controls/controls.json'
MODEL_DIR = ROOT / 'data/models/microsoft__deberta-v3-base'
SPM = ROOT / 'data/tokenizers/microsoft__deberta-v3-base/spm.model'
TEST_PREPARED = ROOT / 'results/final_eval001/data/test_essays_prepared.csv'
# Public release: official PERSUADE test CSV location from the environment (see README); hash check unchanged.
TEST_RAW = ROOT / os.environ.get('PERSUADE_TEST_CSV', 'data/raw/persuade/persuade_corpus_2.0_test.csv')
TEST_RAW_SHA = '8b4cbbda471b313e5d11da10d4fc2659defa1a8f710639e98d011e1c7141d3a6'
HIST_PRED = ROOT / 'results/final_eval001/predictions'
HIST_FREEZE = ROOT / 'results/final_eval001/prediction_freeze.json'
HIST_METRICS = ROOT / 'results/final_eval001/test_metrics.json'
SOURCE_M2_FILES = {'vocabulary': ROOT / 'results/text001/fitted/vocabulary_terms.json',
                   'idf': ROOT / 'results/text001/fitted/idf.npy',
                   'TEXT001-RIDGE-a1_model': ROOT / 'results/text001/fitted/TEXT001-RIDGE-a1_model.npz',
                   'vectorizer_config': ROOT / 'configs/text001/tfidf_vectorizer.json'}
VEC_CONFIG = ROOT / 'configs/text001/tfidf_vectorizer.json'
SEEDS = (1, 2, 3)
M4_MICRO_BATCH, CHUNK_BUDGET = 8, 510
N_PERSUADE_TEST, N_ELLIPSE_TEST = 10402, 2196
CODE_FILES = ('src/dec2026/run003.py', 'src/dec2026/run001.py', 'src/dec2026/run002.py', 'src/dec2026/bundle01_common.py',
              'src/dec2026/ellipse_adapters.py', 'src/dec2026/m1_features.py', 'src/dec2026/m3_encoder.py',
              'src/encoder001_model.py', 'src/encoder001_tokenization.py', 'src/encoder001_pilot.py', 'src/evaluation.py')
CONFIG_FILES = ('configs/dec2026/m1_features.json', 'configs/dec2026/m3_encoder.json', 'configs/text001/tfidf_vectorizer.json')


class RunError(BundleError):
    """Integrity failure: stop and report."""


# ------------------------------------------------------------------ frozen inputs and identities
def identities() -> dict:
    s1, s2 = json.loads(RUN001_SEL.read_text()), json.loads(RUN002_SEL.read_text())
    ctl = json.loads(RUN002_CONTROLS.read_text())
    return {'run001_selection_sha256': sha256_file(RUN001_SEL), 'run002_selection_sha256': sha256_file(RUN002_SEL),
            'run002_controls_sha256': sha256_file(RUN002_CONTROLS),
            'source': {'M1': s1['all_candidate_identities']['M1'], 'M2': s1['finalist_identities']['M2'],
                       'M3': s1['all_candidate_identities']['M3'], 'M4': s1['finalist_identities']['M4']},
            'target': {'M2': s2['target_finalists']['M2_target'], 'M4': s2['target_finalists']['M4_target'],
                       'controls': {k: {'params': v['params'], 'identity': v['identity']} for k, v in ctl.items()}},
            'source_finalists': [s1['predictive_finalist'], s1['interpretable_finalist']]}


def input_files() -> list[Path]:
    ident = identities()
    fs = [RUN001_SEL, RUN002_SEL, RUN002_CONTROLS, TEST_PREPARED, HIST_FREEZE, HIST_METRICS, SPM,
          MODEL_DIR / 'pytorch_model.bin', ROOT / ident['source']['M1']['model_file'], ROOT / ident['source']['M3']['model_file'],
          ROOT / ident['target']['M2']['model_file'], *SOURCE_M2_FILES.values(),
          ROOT / 'data/dec2026/ellipse_test.csv', ROOT / 'data/dec2026/ellipse_membership.json',
          *(ROOT / f'results/encoder001_runs/lr2e-5_seed{s}/best_epoch_weights.pt' for s in SEEDS),
          *(ROOT / v['weights_file'] for v in ident['target']['M4']['seeds'].values()),
          *(ROOT / 'results/dec2026/RUN-002/run002_20261206_v1/m2/fitted' / f for f in ('vocabulary_terms.json', 'idf.npy'))]
    fs += [HIST_PRED / f for f in json.loads(HIST_FREEZE.read_text())['prediction_sha256']]
    return sorted(set(fs))


def cmd_freeze(_):
    path = OUT / 'run_config.json'
    if path.exists():
        raise RunError('run_config.json exists')
    ident = identities()
    cfg = {'run_id': RUN_ID, 'frozen_utc': utc(), 'protocol': spec_hashes(),
           'release': {'docs/dec2026/claude_tasks/RUN-003.md': sha256_file(ROOT / 'docs/dec2026/claude_tasks/RUN-003.md'),
                       'docs/dec2026/claude_tasks/FINAL_EXECUTION_BUNDLE.md':
                           sha256_file(ROOT / 'docs/dec2026/claude_tasks/FINAL_EXECUTION_BUNDLE.md'),
                       'reports/dec2026/reviews/RUN-002_XAI-001_review_v1.md':
                           sha256_file(ROOT / 'reports/dec2026/reviews/RUN-002_XAI-001_review_v1.md')},
           'code_sha256': {p: sha256_file(ROOT / p) for p in CODE_FILES},
           'config_sha256': {p: sha256_file(ROOT / p) for p in CONFIG_FILES},
           'input_sha256': {str(p.relative_to(ROOT)): sha256_file(p) for p in input_files()},
           'external_input_sha256': {str(TEST_RAW): TEST_RAW_SHA},
           'identities': ident,
           'settings': {'m4_micro_batch': M4_MICRO_BATCH, 'chunk_budget': CHUNK_BUDGET, 'device': 'mps', 'dtype': 'float32',
                        'm1_spacy_batch_size': 32, 'm3_extraction': {'shard_size': 32, 'micro_batch': 8},
                        'persuade_metrics': 'historical evaluation.py: QWK on integer predictions (round-half-up of '
                                            'clip[1,6]), MAE/RMSE on clipped continuous scores',
                        'ellipse_direct_transfer': 'Spearman on raw outputs only',
                        'ellipse_target_retrained': 'native 9-category QWK, clipped MAE/RMSE, Spearman'},
           'environment': _env(),
           'disclosure': 'PERSUADE test was used by FINAL-EVAL-001 (October 2026); M1/M3 test predictions are an extension '
                         'on an exposed partition, not pristine confirmatory testing. ELLIPSE test is read only here.'}
    write_new(path, cfg)
    print(json.dumps({'frozen': sha256_file(path), 'inputs': len(cfg['input_sha256'])}, indent=1))


def frozen() -> dict:
    cfg = json.loads((OUT / 'run_config.json').read_text())
    for p, h in {**cfg['code_sha256'], **cfg['config_sha256'], **cfg['input_sha256']}.items():
        if sha256_file(ROOT / p) != h:
            raise RunError(f'{p} changed since freeze')
    return cfg


# ------------------------------------------------------------------ PERSUADE test (E2)
def persuade_test():
    """Prepared texts (exact hash per row) in their frozen order; labels/prompts from the hash-verified official file."""
    import pandas as pd
    if sha256_file(TEST_RAW) != TEST_RAW_SHA:
        raise RunError('official PERSUADE test file hash differs')
    prep = pd.read_csv(TEST_PREPARED, dtype=str, na_filter=False,
                       usecols=['essay_id_comp', 'prompt_name', 'full_text', 'exact_text_sha256'])
    check_unique_ids(prep['essay_id_comp'])
    if len(prep) != N_PERSUADE_TEST or any(sha256_text(t) != h for t, h in zip(prep['full_text'], prep['exact_text_sha256'])):
        raise RunError('prepared test table differs')
    lab = pd.read_csv(TEST_RAW, dtype=str, na_filter=False, usecols=['essay_id_comp', 'holistic_essay_score', 'prompt_name'])
    g = lab.groupby('essay_id_comp').agg(lambda s: sorted(set(s)))
    if (g['holistic_essay_score'].map(len) != 1).any() or (g['prompt_name'].map(len) != 1).any():
        raise RunError('official test records disagree on score/prompt')
    if set(g.index) != set(prep['essay_id_comp']):
        raise RunError('official labels and prepared ids differ')
    y = np.array([int(g.loc[e, 'holistic_essay_score'][0]) for e in prep['essay_id_comp']])
    if any(g.loc[e, 'prompt_name'][0] != p for e, p in zip(prep['essay_id_comp'], prep['prompt_name'])):
        raise RunError('prompt mismatch')
    if not set(np.unique(y)) <= set(range(1, 7)):
        raise RunError('test labels outside 1..6')
    return prep['essay_id_comp'].tolist(), prep['full_text'].tolist(), prep['prompt_name'].tolist(), y


def persuade_report(ids, prompts, y, raw) -> dict:
    out = {'pooled': persuade_metrics(y, raw), 'per_prompt': {}}
    p = np.array(prompts)
    for k in sorted(set(prompts)):
        m = p == k
        out['per_prompt'][k] = persuade_metrics(y[m], raw[m])
    out['prompt_macro_qwk'] = float(np.mean([v['qwk'] for v in out['per_prompt'].values()]))
    out['spearman_raw'] = float(__import__('scipy.stats', fromlist=['spearmanr']).spearmanr(y, raw)[0])
    return out


def save_persuade(model, ids, prompts, y, raw, extra) -> dict:
    d = OUT / 'persuade_test'
    pred_sha = save_csv_new(prediction_table(ids, y, raw), d / f'{model}_test_predictions.csv')
    rec = {'model': model, 'n': len(ids), 'predictions_sha256': pred_sha, 'metrics': persuade_report(ids, prompts, y, raw),
           'label_note': 'human holistic score from the hash-verified official file; historical test exposure disclosed',
           **extra}
    write_new(d / f'{model}_test_metrics.json', rec)
    return rec


def cmd_m1_test(_):
    from . import m1_features as m1
    cfg = frozen()
    ident = cfg['identities']['source']['M1']
    ids, texts, prompts, y = persuade_test()
    stem = OUT / 'features/m1_persuade_test'
    if stem.with_suffix('.json').exists():
        raise RunError(f'{stem} exists')
    nlp = m1.load_pipeline()
    t0 = time.perf_counter()
    X, info = m1.extract(texts, nlp, batch_size=cfg['settings']['m1_spacy_batch_size'])
    ext_s = time.perf_counter() - t0
    stem.parent.mkdir(parents=True, exist_ok=True)
    meta = write_matrix_cache(stem, ids, texts, X, m1.FEATURE_NAMES,
                              {**m1.cache_identity(nlp), 'split': 'persuade_test', 'authorised_run_id': RUN_ID})
    X2, _ = read_matrix_cache(stem, {**m1.cache_identity(nlp), 'split': 'persuade_test', 'authorised_run_id': RUN_ID}, ids, texts)
    lm = LinearModel.load(ROOT / ident['model_file'], ident['model_sha256'])
    if lm.feature_names != list(m1.FEATURE_NAMES) or not np.isfinite(X2).all():
        raise RunError('M1 feature order differs or features non-finite')
    raw = lm.predict(X2)
    dec = lm.decompose(X2[:50])
    rec = save_persuade('M1_a0p1', ids, prompts, y, raw,
                        {'identity': ident, 'feature_cache_npz_sha256': meta['npz_sha256'], 'extraction_seconds': ext_s,
                         'empty_lemma_fallback': info['empty_lemma_fallback'],
                         'decomposition_max_abs_error_first50': float(np.abs(dec['prediction'] - raw[:50]).max())})
    print(json.dumps({'M1': rec['metrics']['pooled'], 'extraction_seconds': ext_s}, indent=1))


def cmd_m3_extract(a):
    import torch
    from . import m3_encoder as m3
    cfg = frozen()
    if a.device != 'mps' or not torch.backends.mps.is_available():
        raise RunError('frozen M3 extraction device is mps')
    ids, texts, _, _ = persuade_test()
    out = OUT / 'features/m3_persuade_test'
    e = cfg['settings']['m3_extraction']
    t0 = utc()
    res = m3.run_extraction(ids, texts, out, a.device, 'persuade_test', max_essays=N_PERSUADE_TEST, max_seconds=a.max_seconds,
                            shard_size=e['shard_size'], micro_batch=e['micro_batch'], authorised_run_id=RUN_ID)
    res.update({'start_utc': t0, 'end_utc': utc(), 'requested_max_seconds': a.max_seconds})
    n = len(list(out.glob('invocation_*.json')))
    write_new(out / f'invocation_{n:03d}.json', res)
    print(json.dumps({k: v for k, v in res.items() if k != 'shards'}, indent=1))


def cmd_m3_test(_):
    from . import m3_encoder as m3
    cfg = frozen()
    ident = cfg['identities']['source']['M3']
    ids, texts, prompts, y = persuade_test()
    out = OUT / 'features/m3_persuade_test'
    X = m3.load_shards(out, ids, texts, 'mps', 'persuade_test')
    stats = [json.loads(p.read_text()) for p in sorted(out.glob('shard_*_stats.json'))]
    sec = sum(s['seconds'] for s in stats)
    ids_stats = [i for s in stats for i in s['ids']]
    if ids_stats != ids or not np.isfinite(X).all():
        raise RunError('M3 shard stats misaligned or features non-finite')
    lm = LinearModel.load(ROOT / ident['model_file'], ident['model_sha256'])
    raw = lm.predict(X)
    rec = save_persuade('M3_a100', ids, prompts, y, raw,
                        {'identity': ident, 'plan_sha256': sha256_json(json.loads((out / 'plan.json').read_text())),
                         'extraction_seconds_sum_of_shards': sec, 'shards': len(stats),
                         'chunks': int(sum(e['chunks'] for s in stats for e in s['essays']))})
    print(json.dumps({'M3': rec['metrics']['pooled']}, indent=1))


def cmd_persuade_historical(_):
    """Verify (never replace) historical M2/M4 test evidence: freeze hashes, id coverage, recomputed pooled metrics."""
    import pandas as pd
    cfg = frozen()
    ids, _, prompts, y = persuade_test()
    freeze = json.loads(HIST_FREEZE.read_text())['prediction_sha256']
    hist = json.loads(HIST_METRICS.read_text())['systems']
    pos = {e: k for k, e in enumerate(ids)}
    rows = {}
    for system in ['TEXT001-RIDGE-a1'] + [f'lr2e-5_seed{s}' for s in SEEDS]:
        f = HIST_PRED / f'{system}_test_predictions.csv'
        if sha256_file(f) != freeze[f.name]:
            raise RunError(f'{f.name} differs from the October prediction freeze')
        p = pd.read_csv(f, dtype={'essay_id_comp': str})
        check_unique_ids(p['essay_id_comp'])
        if set(p['essay_id_comp']) != set(ids):
            raise RunError(f'{f.name}: ids differ from the approved test set')
        order = np.argsort([pos[e] for e in p['essay_id_comp']])
        raw = p['prediction_raw'].to_numpy(float)[order]
        m = persuade_metrics(y, raw)
        h = hist[system]['pooled']
        rows[system] = {'file': str(f.relative_to(ROOT)), 'sha256': freeze[f.name], 'recomputed': m,
                        'historical': {'qwk': h['qwk']['qwk'], 'mae_clipped': h['mae_clipped'], 'rmse_clipped': h['rmse_clipped']},
                        'abs_diff': {'qwk': abs(m['qwk'] - h['qwk']['qwk']), 'mae': abs(m['mae_clipped'] - h['mae_clipped']),
                                     'rmse': abs(m['rmse_clipped'] - h['rmse_clipped'])},
                        'spearman_raw': float(__import__('scipy.stats', fromlist=['spearmanr']).spearmanr(y, raw)[0])}
        if max(rows[system]['abs_diff'].values()) > 1e-12:
            raise RunError(f'{system}: recomputed metrics differ from the historical record')
    m4 = [rows[f'lr2e-5_seed{s}']['recomputed'] for s in SEEDS]
    out = {'systems': rows, 'source_M4_mean_of_seed_metrics': {k: float(np.mean([x[k] for x in m4]))
                                                               for k in ('qwk', 'mae_clipped', 'rmse_clipped')},
           'note': 'historical October predictions verified byte-identical and metric-reproducible; not re-predicted'}
    write_new(OUT / 'persuade_test/historical_M2_M4_verification.json', out)
    print(json.dumps({k: (v['recomputed']['qwk'], v['abs_diff']) for k, v in rows.items()}, indent=1))


# ------------------------------------------------------------------ ELLIPSE test (E3 / E4)
def m4_model(weights: Path, sha: str, device):
    import torch
    historical_import()
    from encoder001_model import EssayRegressor, load_pretrained_encoder
    if sha256_file(weights) != sha:
        raise RunError(f'{weights}: weights hash differs from the selection identity')
    m = EssayRegressor(load_pretrained_encoder(MODEL_DIR, device='cpu', dtype=torch.float32))
    m.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    return m.to(device)


def m4_predict(model, ids_tok, mean, std, device):
    historical_import()
    from encoder001_model import from_z, predict_z
    from encoder001_pilot import device_sync
    z, info = predict_z(model, ids_tok, M4_MICRO_BATCH, device, CHUNK_BUDGET, device_sync(device))
    return from_z(z, mean, std), info


def tokenize(texts):
    historical_import()
    from encoder001_tokenization import DirectTokenizer
    tok = DirectTokenizer(SPM)
    return [tok.encode_content(t) for t in texts]


def ellipse_frame(part, raw, scale):
    import pandas as pd
    raw = E.check_predictions(raw)
    f = {'text_id_kaggle': part.ids, 'prompt': part.prompts, 'true_overall': part.overall, 'prediction_raw': raw}
    if scale == 'ellipse_native_1_5':
        c = np.clip(raw, 1.0, 5.0)
        f.update({'true_category': part.overall_category, 'prediction_clipped': c,
                  'prediction_category': E.prediction_categories(raw)})
    return pd.DataFrame(f)


def save_ellipse(part, identity: E.ModelIdentity, mode, raw, extra, tag):
    d = OUT / 'ellipse_test' / mode
    ev = E.evaluate(part, identity, part.ids, raw, mode)
    pred = save_csv_new(ellipse_frame(part, raw, identity.output_scale), d / f'{tag}_predictions.csv')
    rec = {'tag': tag, 'evaluation': ev, 'predictions_sha256': pred, **extra}
    write_new(d / f'{tag}_metrics.json', rec)
    return ev


def cmd_ellipse_source(a):
    import torch
    cfg = frozen()
    ident = cfg['identities']['source']
    part = E.load_partition('test', allow_test=True)
    if len(part.ids) != N_ELLIPSE_TEST:
        raise RunError('ELLIPSE test size differs')
    mode = 'direct_transfer'
    out = {}
    # source M2: saved TEXT-001 artifacts
    for k, p in SOURCE_M2_FILES.items():
        if sha256_file(p) != ident['M2']['artifacts_sha256'][k]:
            raise RunError(f'source M2 artifact {k} differs')
    t0 = time.perf_counter()
    m2 = SavedTfidfRidge(ROOT / 'results/text001/fitted', json.loads(VEC_CONFIG.read_text()))
    raw = m2.predict(part.texts, 'TEXT001-RIDGE-a1_model.npz')
    sec = time.perf_counter() - t0
    mid = E.ModelIdentity('source_M2_TEXT001-RIDGE-a1', 'persuade_train', 'persuade_1_6',
                          ident['M2']['artifacts_sha256']['TEXT001-RIDGE-a1_model'])
    out['M2'] = save_ellipse(part, mid, mode, raw, {'identity': ident['M2'], 'seconds': sec, 'device': 'cpu'}, 'source_M2')
    ids_tok = tokenize(part.texts)
    for s in SEEDS:
        w = ROOT / f'results/encoder001_runs/lr2e-5_seed{s}/best_epoch_weights.pt'
        st = ident['M4']['standardiser'][f'seed{s}']
        t0 = time.perf_counter()
        model = m4_model(w, ident['M4']['weights_sha256'][f'seed{s}'], a.device)
        load = time.perf_counter() - t0
        raw, info = m4_predict(model, ids_tok, st['mean'], st['std'], a.device)
        mid = E.ModelIdentity(f'source_M4_lr2e-5_seed{s}_epoch4', 'persuade_train', 'persuade_1_6',
                              ident['M4']['weights_sha256'][f'seed{s}'])
        out[f'M4_seed{s}'] = save_ellipse(part, mid, mode, raw,
                                          {'weights_file': str(w.relative_to(ROOT)), 'standardiser': st, 'load_seconds': load,
                                           'inference': info, 'device': a.device, 'micro_batch': M4_MICRO_BATCH}, f'source_M4_seed{s}')
        del model
        if a.device == 'mps':
            torch.mps.empty_cache()
    print(json.dumps({k: v['metrics']['spearman']['value'] for k, v in out.items()}, indent=1))


def cmd_ellipse_target(a):
    import torch
    cfg = frozen()
    ident = cfg['identities']['target']
    part = E.load_partition('test', allow_test=True)
    if len(part.ids) != N_ELLIPSE_TEST:
        raise RunError('ELLIPSE test size differs')
    mode = 'target_retrained'
    out = {}
    m2i = ident['M2']
    d2 = ROOT / 'results/dec2026/RUN-002/run002_20261206_v1/m2/fitted'
    for f, h in {**m2i['vectorizer_sha256'], Path(m2i['model_file']).name: m2i['model_sha256']}.items():
        if sha256_file(d2 / f) != h:
            raise RunError(f'target M2 artifact {f} differs')
    t0 = time.perf_counter()
    raw = SavedTfidfRidge(d2, json.loads(VEC_CONFIG.read_text())).predict(part.texts, Path(m2i['model_file']).name)
    mid = E.ModelIdentity('target_M2_a0p1', 'ellipse_train', 'ellipse_native_1_5', m2i['model_sha256'])
    out['M2'] = save_ellipse(part, mid, mode, raw, {'identity': m2i, 'seconds': time.perf_counter() - t0, 'device': 'cpu'},
                             'target_M2')
    for name, c in ident['controls'].items():
        raw = E.predict_control(c['params'], part.texts)
        cid = E.control_identity(c['params'])
        if cid.__dict__ != c['identity']:
            raise RunError(f'{name}: control identity differs')
        out[name] = save_ellipse(part, cid, mode, raw, {'params': c['params']}, f'target_{name}')
    st = ident['M4']['standardiser']
    ids_tok = tokenize(part.texts)
    for s in SEEDS:
        si = ident['M4']['seeds'][f'seed{s}']
        t0 = time.perf_counter()
        model = m4_model(ROOT / si['weights_file'], si['weights_sha256'], a.device)
        load = time.perf_counter() - t0
        raw, info = m4_predict(model, ids_tok, st['mean'], st['std'], a.device)
        mid = E.ModelIdentity(f'target_M4_lr2e-5_seed{s}_epoch{si["epoch"]}', 'ellipse_train', 'ellipse_native_1_5',
                              si['weights_sha256'])
        out[f'M4_seed{s}'] = save_ellipse(part, mid, mode, raw, {'weights': si, 'standardiser': st, 'load_seconds': load,
                                                                 'inference': info, 'device': a.device,
                                                                 'micro_batch': M4_MICRO_BATCH}, f'target_M4_seed{s}')
        del model
        if a.device == 'mps':
            torch.mps.empty_cache()
    print(json.dumps({k: {m: v['metrics'][m]['value'] for m in v['metrics']} for k, v in out.items()}, indent=1))


# ------------------------------------------------------------------ independent verification and summaries
def independent_ellipse(y, ycat, raw, native: bool) -> dict:
    from scipy.stats import spearmanr
    from sklearn.metrics import cohen_kappa_score
    r = {'spearman': None if np.ptp(raw) == 0 else float(spearmanr(y, raw)[0])}
    if native:
        c = np.clip(raw, 1, 5)
        cat = np.array([int(2 * (np.floor(2 * x + 0.5) / 2) - 2) for x in c])
        r.update({'qwk_native9': float(cohen_kappa_score(ycat, cat, weights='quadratic', labels=list(range(9)))),
                  'mae': float(np.mean(np.abs(c - y))), 'rmse': float(np.sqrt(np.mean((c - y) ** 2)))})
    return r


def independent_persuade(y, raw) -> dict:
    from sklearn.metrics import cohen_kappa_score
    c = np.clip(raw, 1, 6)
    i = np.floor(c + 0.5).astype(int)
    return {'qwk': float(cohen_kappa_score(y, i, weights='quadratic', labels=list(range(1, 7)))),
            'mae_clipped': float(np.mean(np.abs(c - y))), 'rmse_clipped': float(np.sqrt(np.mean((c - y) ** 2)))}


def cmd_verify(_):
    import pandas as pd
    cfg = frozen()
    part = E.load_partition('test', allow_test=True)
    checks, tol = {}, 1e-12
    # ELLIPSE: completeness, alignment, recomputation, seed means
    expected = {'direct_transfer': ['source_M2'] + [f'source_M4_seed{s}' for s in SEEDS],
                'target_retrained': ['target_M2', 'target_CTRL-MEAN', 'target_CTRL-LEN'] + [f'target_M4_seed{s}' for s in SEEDS]}
    summary = {}
    for mode, tags in expected.items():
        d = OUT / 'ellipse_test' / mode
        summary[mode] = {}
        for t in tags:
            rec = json.loads((d / f'{t}_metrics.json').read_text())
            if sha256_file(d / f'{t}_predictions.csv') != rec['predictions_sha256']:
                raise RunError(f'{t}: prediction file changed')
            p = pd.read_csv(d / f'{t}_predictions.csv', dtype={'text_id_kaggle': str})
            if p['text_id_kaggle'].tolist() != part.ids or not np.allclose(p['true_overall'], part.overall, atol=0, rtol=0):
                raise RunError(f'{t}: id/label alignment differs from the frozen partition')
            raw = p['prediction_raw'].to_numpy(float)
            if not np.isfinite(raw).all():
                raise RunError(f'{t}: non-finite predictions')
            ind = independent_ellipse(part.overall, part.overall_category, raw, mode == 'target_retrained')
            ev = rec['evaluation']['metrics']
            diffs = {k: (None if ind[k] is None and ev[k]['value'] is None else abs(ind[k] - ev[k]['value'])) for k in ind}
            if set(ev) != set(ind) or any(v is not None and v > tol for v in diffs.values()):
                raise RunError(f'{t}: independent recomputation differs {diffs}')
            if mode == 'direct_transfer' and set(ev) != {'spearman'}:
                raise RunError('direct transfer reports more than Spearman')
            summary[mode][t] = {k: ev[k]['value'] for k in ev} | {'promptwise_macro': {k: v['mean_over_defined_prompts']
                                                                                     for k, v in rec['evaluation']['prompt_macro'].items()}}
            checks[f'{mode}/{t}'] = {'rows': len(p), 'independent_abs_diff': diffs, 'raw_min': float(raw.min()),
                                     'raw_max': float(raw.max())}
        seeds = [summary[mode][f'{"source" if mode == "direct_transfer" else "target"}_M4_seed{s}'] for s in SEEDS]
        keys = [k for k in seeds[0] if k != 'promptwise_macro']
        summary[mode]['M4_mean_of_seed_metrics'] = {k: float(np.mean([x[k] for x in seeds])) for k in keys}
        summary[mode]['M4_seed_sd_ddof1'] = {k: float(np.std([x[k] for x in seeds], ddof=1)) for k in keys}
    # PERSUADE: M1/M3 recomputation
    ids, _, prompts, y = persuade_test()
    for m in ('M1_a0p1', 'M3_a100'):
        d = OUT / 'persuade_test'
        rec = json.loads((d / f'{m}_test_metrics.json').read_text())
        if sha256_file(d / f'{m}_test_predictions.csv') != rec['predictions_sha256']:
            raise RunError(f'{m}: prediction file changed')
        p = pd.read_csv(d / f'{m}_test_predictions.csv', dtype={'essay_id_comp': str})
        if p['essay_id_comp'].tolist() != ids or (p['true_score'].to_numpy() != y).any():
            raise RunError(f'{m}: id/label alignment differs')
        ind = independent_persuade(y, p['prediction_raw'].to_numpy(float))
        diffs = {k: abs(ind[k] - rec['metrics']['pooled'][k]) for k in ind}
        if max(diffs.values()) > tol:
            raise RunError(f'{m}: independent recomputation differs {diffs}')
        checks[f'persuade_test/{m}'] = {'rows': len(p), 'independent_abs_diff': diffs}
        summary.setdefault('persuade_test', {})[m] = rec['metrics']['pooled'] | {'spearman_raw': rec['metrics']['spearman_raw'],
                                                                                 'prompt_macro_qwk': rec['metrics']['prompt_macro_qwk']}
    hist = json.loads((OUT / 'persuade_test/historical_M2_M4_verification.json').read_text())
    summary.setdefault('persuade_test', {})['historical_M2_TEXT001-RIDGE-a1'] = hist['systems']['TEXT001-RIDGE-a1']['recomputed']
    summary['persuade_test']['historical_source_M4_mean_of_seed_metrics'] = hist['source_M4_mean_of_seed_metrics']
    write_new(OUT / 'verification.json', {'checks': checks, 'tolerance': tol, 'summary': summary, 'utc': utc(),
                                          'run_config_sha256': sha256_file(OUT / 'run_config.json')})
    print(json.dumps(summary, indent=1))


def cmd_manifest(_):
    files = sorted(p for p in OUT.rglob('*') if p.is_file() and p.name != 'manifest.json')
    write_new(OUT / 'manifest.json', {str(p.relative_to(ROOT)): sha256_file(p) for p in files})
    print(f'{len(files)} files')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for c in ('freeze', 'm1-test', 'm3-test', 'persuade-historical', 'verify', 'manifest'):
        sub.add_parser(c)
    p = sub.add_parser('m3-extract')
    p.add_argument('--device', required=True)
    p.add_argument('--max-seconds', type=float, required=True)
    for c in ('ellipse-source', 'ellipse-target'):
        sub.add_parser(c).add_argument('--device', required=True)
    a = ap.parse_args(argv)
    {'freeze': cmd_freeze, 'm1-test': cmd_m1_test, 'm3-extract': cmd_m3_extract, 'm3-test': cmd_m3_test,
     'persuade-historical': cmd_persuade_historical, 'ellipse-source': cmd_ellipse_source,
     'ellipse-target': cmd_ellipse_target, 'verify': cmd_verify, 'manifest': cmd_manifest}[a.cmd](a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
