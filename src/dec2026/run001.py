"""RUN-001: PERSUADE development comparison (approved train 12473 / validation 3120 only) and finalist selection.

Protocol: EXPERIMENT_SPEC v1.0 + A1 + A2 + A3; release docs/dec2026/claude_tasks/RUN-001_RELEASE.md.
Reuses accepted code unchanged: m1_features (M1), m3_encoder (M3), bundle01_common (scaler/Ridge, A3 selector,
cache identity) and the historical src/evaluation.py metric semantics (PERSUADE 1..6: QWK on clipped half-up integer
predictions; MAE/RMSE on clipped continuous predictions). DAT-002's native 9-category QWK is NOT used here.
Historical M2 (TEXT-001) and M4 (ENCODER-001) are reused from saved artifacts; nothing is retrained.
No PERSUADE test or ELLIPSE data is read by any command in this module.

Commands (each writes new files only; existing outputs are never overwritten):
  freeze | m1-extract --split S | m3-extract --split S --device D --max-seconds T | fit --model M1|M3
  historical | bench --model M1|M2|M3|M4 [--seed k] --device D | select | manifest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .bundle01_common import (ALPHA_GRID, ROOT, BundleError, LinearModel, check_unique_ids, fit_linear,
                              historical_import, load_persuade_development, read_matrix_cache, select_alpha,
                              select_with_qwk_ties, sha256_file, sha256_json, sha256_text, spec_hashes,
                              write_matrix_cache)

RUN_ID = 'run001_20261206_v1'
OUT = ROOT / 'results/dec2026/RUN-001' / RUN_ID
REPORT = ROOT / 'reports/dec2026/RUN-001'
N_TRAIN, N_VALIDATION = 12473, 3120
TIMING_N, TIMING_SALT = 100, 'RUN-001-timing:'
MODEL_IDS = ('M1', 'M2', 'M3', 'M4')
INTERPRETABLE = ('M1', 'M2')
M2_SELECTED, M2_IDS = 'TEXT001-RIDGE-a1', ('TEXT001-RIDGE-a0p1', 'TEXT001-RIDGE-a1', 'TEXT001-RIDGE-a10',
                                            'TEXT001-RIDGE-a100')
M4_LR, M4_SEEDS = '2e-5', (1, 2, 3)
CONTROL_IDS = ('CTRL-MEAN', 'CTRL-LEN')
CODE_FILES = ('src/dec2026/run001.py', 'src/dec2026/bundle01_common.py', 'src/dec2026/m1_features.py',
              'src/dec2026/m3_encoder.py', 'src/evaluation.py', 'src/text001.py', 'src/encoder001_model.py',
              'src/encoder001_tokenization.py', 'src/final_eval_systems.py', 'src/controls.py')
CONFIG_FILES = ('configs/dec2026/m1_features.json', 'configs/dec2026/m3_encoder.json',
                'configs/text001/tfidf_vectorizer.json')
INPUT_FILES = ('data/prepared/development_essays.csv', 'data/splits/split_membership.csv',
               'data/splits/split_manifest.json')
SHARD_SUFFIXES = ('.npz', '.json', '_stats.json')


class RunError(BundleError):
    """RUN-001 integrity failure: stop and report; nothing is discarded or overwritten."""


def _hist():
    historical_import()
    import evaluation
    return evaluation


def write_new(path, obj) -> str:
    """Write JSON to a NEW file (mode 'x'); return its SHA256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x', encoding='utf-8') as f:
        json.dump(obj, f, indent=1, default=float)
        f.write('\n')
    return sha256_file(path)


# ------------------------------------------------------------------ metric semantics (historical PERSUADE 1..6)
def persuade_metrics(true_scores, raw) -> dict:
    ev = _hist()
    raw = ev.check_prediction_values(raw)
    clipped, integer = ev.clip_scores(raw), ev.to_integer_predictions(raw)
    q = ev.qwk(true_scores, integer)
    if not q['defined']:
        raise RunError(f'QWK undefined: {q["reason"]}')
    return {'qwk': q['qwk'], 'mae_clipped': ev.mae(true_scores, clipped), 'rmse_clipped': ev.rmse(true_scores, clipped),
            'n': int(len(raw)), 'raw_outside_1_6': int(((raw < 1) | (raw > 6)).sum())}


def prediction_table(ids, true_scores, raw):
    import pandas as pd
    ev = _hist()
    raw = ev.check_prediction_values(raw)
    return pd.DataFrame({'essay_id_comp': list(ids), 'true_score': np.asarray(true_scores, int), 'prediction_raw': raw,
                         'prediction_clipped': ev.clip_scores(raw), 'prediction_integer': ev.to_integer_predictions(raw)})


def save_csv_new(frame, path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x', encoding='utf-8', newline='') as f:
        frame.to_csv(f, index=False, lineterminator='\n', float_format='%.17g')
    return sha256_file(path)


# ------------------------------------------------------------------ timing sample (score-blind, train IDs only)
def timing_sample(train_ids, n=TIMING_N) -> list[str]:
    ids = check_unique_ids(train_ids)
    return sorted(ids, key=lambda i: hashlib.sha256((TIMING_SALT + i).encode('utf-8')).hexdigest())[:n]


# ------------------------------------------------------------------ shard integrity preflight
def shard_preflight(out_dir) -> dict:
    """Every shard index must have ALL of .npz/.json/_stats.json or NONE. Any partial bundle or stray temp file
    stops the run (reported, not discarded). Returns the indices of complete shards."""
    out = Path(out_dir)
    if not out.exists():
        return {'complete': [], 'incomplete': {}}
    found: dict[int, set] = {}
    stray = []
    for p in out.iterdir():
        m = re.fullmatch(r'shard_(\d{5})(\.npz|\.json|_stats\.json)', p.name)
        if m:
            found.setdefault(int(m.group(1)), set()).add(m.group(2))
        elif p.name not in ('plan.json', 'invocations') and not p.name.startswith('invocation_'):
            stray.append(p.name)
    incomplete = {k: sorted(set(SHARD_SUFFIXES) - v) for k, v in found.items() if v != set(SHARD_SUFFIXES)}
    if incomplete or stray:
        raise RunError(f'incomplete shard bundle(s) or unexpected files in {out}: missing={incomplete} stray={stray}; '
                       'stop and report; recover only into a new versioned directory')
    return {'complete': sorted(found), 'incomplete': {}}


def verify_shard_stats(out_dir, ids) -> dict:
    """Completed shards must have statistics for exactly their ids, with a measured positive runtime."""
    out = Path(out_dir)
    plan = json.loads((out / 'plan.json').read_text())
    size, secs, chunks, tokens = plan['shard_size'], 0.0, 0, 0
    for k in range(math.ceil(len(ids) / size)):
        st = json.loads((out / f'shard_{k:05d}_stats.json').read_text())
        if st['ids'] != list(ids[k * size:(k + 1) * size]) or len(st['essays']) != len(st['ids']):
            raise RunError(f'shard {k} statistics ids differ from the plan')
        if not (isinstance(st['seconds'], (int, float)) and math.isfinite(st['seconds']) and st['seconds'] > 0):
            raise RunError(f'shard {k} has no measured runtime')
        secs += st['seconds']
        chunks += sum(e['chunks'] for e in st['essays'])
        tokens += sum(e['tokens'] for e in st['essays'])
    return {'shards': math.ceil(len(ids) / size), 'measured_shard_seconds': secs, 'chunks': chunks, 'tokens': tokens}


# ------------------------------------------------------------------ finalist selection (spec Selection + A3)
def _finite(v, what):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer)) or not math.isfinite(v):
        raise RunError(f'{what} must be finite, got {v!r}')
    return float(v)


def select_finalists(candidates: list[dict]) -> dict:
    """candidates: exactly M1..M4, each {'model_id','qwk','mae','seconds_per_essay'} (M4 = mean of seed metrics).

    Predictive finalist: A3 ties vs top QWK over all four; then lower MAE, lower measured seconds/essay, model id.
    Interpretable finalist: same rule recomputed over {M1, M2} minus the predictive winner. No forced neural model,
    no QWK gate, no CI-overlap rule.
    """
    ids = sorted(c['model_id'] for c in candidates)
    if ids != list(MODEL_IDS):
        raise RunError(f'need exactly one candidate per model {MODEL_IDS}, got {ids}')
    recs = [{'model_id': c['model_id'], 'qwk': _finite(c['qwk'], f'{c["model_id"]} QWK'),
             'mae': _finite(c['mae'], f'{c["model_id"]} MAE'),
             'seconds_per_essay': _finite(c['seconds_per_essay'], f'{c["model_id"]} timing')} for c in candidates]
    if any(r['seconds_per_essay'] <= 0 or r['mae'] < 0 for r in recs):
        raise RunError('timing must be positive and MAE non-negative')
    key = lambda r: (r['mae'], r['seconds_per_essay'], r['model_id'])
    overall = select_with_qwk_ties(recs, key)
    winner = overall['best']['model_id']
    eligible = [r for r in recs if r['model_id'] in INTERPRETABLE and r['model_id'] != winner]
    alt = select_with_qwk_ties(eligible, key)
    if alt['best']['model_id'] == winner:
        raise RunError('finalists are not distinct')
    trace = lambda s, pool: {'pool': [r['model_id'] for r in pool], 'top_qwk': s['top_qwk'],
                             'tied_with_top': sorted(r['model_id'] for r in s['tied']),
                             'tie_break_order': [r['model_id'] for r in sorted(s['tied'], key=key)],
                             'selected': s['best']['model_id']}
    return {'predictive_finalist': winner, 'interpretable_finalist': alt['best']['model_id'],
            'trace': {'predictive': trace(overall, recs), 'interpretable': trace(alt, eligible)},
            'candidates': sorted(recs, key=lambda r: r['model_id']),
            'rule': 'A3: Decimal(str(QWK)), precision 50, top - candidate < 0.0001 vs top (strict, no chaining); '
                    'ties -> lower validation MAE (clipped continuous) -> lower median benchmark seconds/essay -> '
                    'model id. Interpretable = same rule over {M1,M2} excluding the predictive winner.'}


def m4_mean_of_seeds(per_seed: list[dict]) -> dict:
    """Arithmetic mean of seed-level metrics/timings (never best seed, never an ensemble prediction)."""
    if len(per_seed) != 3:
        raise RunError('M4 needs exactly the three selected seeds')
    out = {}
    for k in per_seed[0]:
        vals = [_finite(s[k], f'M4 seed {k}') for s in per_seed]
        out[k] = float(np.mean(vals))
    return out


# ------------------------------------------------------------------ freeze
def _env() -> dict:
    import numpy, scipy, sklearn, spacy, torch, transformers
    return {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
            'cpu': subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip(),
            'memory_bytes': int(subprocess.run(['sysctl', '-n', 'hw.memsize'], capture_output=True, text=True).stdout),
            'torch': torch.__version__, 'transformers': transformers.__version__, 'numpy': numpy.__version__,
            'scipy': scipy.__version__, 'sklearn': sklearn.__version__, 'spacy': spacy.__version__,
            'mps_available': bool(torch.backends.mps.is_available()), 'mps_built': bool(torch.backends.mps.is_built()),
            'cuda_available': bool(torch.cuda.is_available())}


def historical_paths() -> dict:
    p = {'M2': {'selection': 'results/text001/selection.json', 'validation_metrics': 'results/text001/validation_metrics.json',
                'run_manifest': 'results/text001/run_manifest.json', 'vocabulary': 'results/text001/fitted/vocabulary_terms.json',
                'idf': 'results/text001/fitted/idf.npy', 'vectorizer_config': 'configs/text001/tfidf_vectorizer.json'},
         'M4': {'learning_rate_selection': 'results/encoder001_runs/learning_rate_selection.json',
                'results_summary': 'results/encoder001_runs/results_summary.json'},
         'controls': {'fitted_parameters': 'results/eval001/fitted_parameters.json',
                      'validation_metrics': 'results/eval001/validation_metrics.json'}}
    for a in M2_IDS:
        p['M2'][f'{a}_model'] = f'results/text001/fitted/{a}_model.npz'
        p['M2'][f'{a}_validation_predictions'] = f'results/text001/predictions/{a}_validation_predictions.csv'
    for s in M4_SEEDS:
        r = f'results/encoder001_runs/lr{M4_LR}_seed{s}'
        p['M4'][f'seed{s}_run_manifest'] = f'{r}/run_manifest.json'
        p['M4'][f'seed{s}_best_epoch_weights'] = f'{r}/best_epoch_weights.pt'
        p['M4'][f'seed{s}_epoch4_validation_predictions'] = f'{r}/predictions/epoch_4_validation_predictions.csv'
        p['M4'][f'seed{s}_epoch4_validation_metrics'] = f'{r}/metrics/epoch_4_validation_metrics.json'
    for c in CONTROL_IDS:
        p['controls'][f'{c}_validation_predictions'] = f'results/eval001/predictions/{c}_validation_predictions.csv'
    return p


def cmd_freeze(_):
    if (OUT / 'run_config.json').exists():
        raise RunError('run_config.json exists; this run is already frozen')
    tr, va = load_persuade_development('train'), load_persuade_development('validation')
    if (len(tr), len(va)) != (N_TRAIN, N_VALIDATION):
        raise RunError(f'approved split sizes differ: {len(tr)}/{len(va)}')
    tr_ids, va_ids = check_unique_ids(tr['essay_id_comp']), check_unique_ids(va['essay_id_comp'])
    sample = timing_sample(tr_ids)
    ids = {'train': tr_ids, 'validation': va_ids, 'timing_sample_train': sample}
    hp = historical_paths()
    cfg = {'run_id': RUN_ID, 'frozen_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'protocol': spec_hashes(), 'release': {'docs/dec2026/claude_tasks/RUN-001_RELEASE.md':
                                                  sha256_file(ROOT / 'docs/dec2026/claude_tasks/RUN-001_RELEASE.md')},
           'code_sha256': {p: sha256_file(ROOT / p) for p in CODE_FILES},
           'config_sha256': {p: sha256_file(ROOT / p) for p in CONFIG_FILES},
           'input_sha256': {p: sha256_file(ROOT / p) for p in INPUT_FILES},
           'ids_sha256': {k: sha256_json(v) for k, v in ids.items()},
           'text_sha256_of_list': {'train': sha256_json([sha256_text(t) for t in tr['full_text']]),
                                   'validation': sha256_json([sha256_text(t) for t in va['full_text']])},
           'counts': {'train': len(tr_ids), 'validation': len(va_ids), 'timing_sample': len(sample)},
           'alpha_grid': list(ALPHA_GRID),
           'm3_extraction': {'device': 'mps', 'dtype': 'float32', 'shard_size': 32, 'micro_batch': 8,
                             'max_seconds_per_invocation': 1800, 'max_essays_per_invocation': N_TRAIN,
                             'limits': 'checked between shards (soft); actual overshoot recorded'},
           'm1_extraction': {'device': 'cpu', 'spacy_batch_size': 32, 'n_process': 1},
           'timing_rule': {'sample': f"first {TIMING_N} approved TRAIN ids sorted by SHA256('{TIMING_SALT}'+essay_id)",
                           'protocol': 'cold load measured separately; 1 unmeasured warm-up pass; 3 timed passes; '
                                       'batch 1 full text-to-score; accelerator synchronised; value = median s/essay '
                                       'over timed observations; M4 = mean of 3 seed medians',
                           'devices': {'M1': 'cpu', 'M2': 'cpu', 'M3': 'mps', 'M4': 'mps'}},
           'historical_artifact_sha256': {g: {k: sha256_file(ROOT / v) for k, v in d.items()} for g, d in hp.items()},
           'historical_artifact_paths': hp, 'environment': _env()}
    write_new(OUT / 'inputs/ids.json', ids)
    print(json.dumps({'run_config_sha256': write_new(OUT / 'run_config.json', cfg), 'counts': cfg['counts'],
                      'mps_available': cfg['environment']['mps_available']}, indent=1))


def frozen() -> dict:
    cfg = json.loads((OUT / 'run_config.json').read_text())
    ids = json.loads((OUT / 'inputs/ids.json').read_text())
    for p, h in {**cfg['code_sha256'], **cfg['config_sha256'], **cfg['input_sha256']}.items():
        if p != 'src/dec2026/run001.py' and sha256_file(ROOT / p) != h:
            raise RunError(f'{p} changed since freeze')
    allowed = {cfg['code_sha256']['src/dec2026/run001.py']}
    for am in sorted(OUT.glob('run_config_amendment_*.json')):            # recorded, reasoned code amendments only
        allowed.add(json.loads(am.read_text())['run001_sha256_after'])
    if sha256_file(ROOT / 'src/dec2026/run001.py') not in allowed:
        raise RunError('run001.py changed since freeze without a recorded amendment; start a versioned run instead')
    return cfg | {'ids': ids}


def split_frame(split, cfg):
    df = load_persuade_development(split)
    if df['essay_id_comp'].tolist() != cfg['ids'][split]:
        raise RunError(f'{split} ids differ from the frozen list')
    return df


# ------------------------------------------------------------------ extraction
def cmd_m1_extract(a):
    from . import m1_features as m1
    cfg = frozen()
    df = split_frame(a.split, cfg)
    stem = OUT / f'features/m1_{a.split}'
    if stem.with_suffix('.json').exists() or stem.with_suffix('.npz').exists():
        raise RunError(f'{stem} exists; refusing to overwrite')
    nlp = m1.load_pipeline()
    X, info = m1.extract(df['full_text'].tolist(), nlp, batch_size=cfg['m1_extraction']['spacy_batch_size'])
    meta = write_matrix_cache(stem, df['essay_id_comp'].tolist(), df['full_text'].tolist(), X, m1.FEATURE_NAMES,
                              {**m1.cache_identity(nlp), 'split': a.split, 'authorised_run_id': RUN_ID})
    rec = {'split': a.split, 'rows': int(X.shape[0]), 'seconds': info['seconds'],
           'empty_lemma_fallback': info['empty_lemma_fallback'], 'npz_sha256': meta['npz_sha256'],
           'all_finite': bool(np.isfinite(X).all())}
    write_new(OUT / f'features/m1_{a.split}_extraction_record.json', rec)
    print(json.dumps(rec, indent=1))


def cmd_m3_extract(a):
    import torch
    from . import m3_encoder as m3
    cfg = frozen()
    e = cfg['m3_extraction']
    if a.device != e['device']:
        raise RunError(f'frozen device is {e["device"]}')
    if a.device == 'mps' and not torch.backends.mps.is_available():
        raise RunError('MPS requested but unavailable')
    if not (a.max_seconds > 0):
        raise RunError('max_seconds must be positive')
    df = split_frame(a.split, cfg)
    out = OUT / f'features/m3_{a.split}'
    pre = shard_preflight(out)
    t0 = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    res = m3.run_extraction(df['essay_id_comp'].tolist(), df['full_text'].tolist(), out, a.device, a.split,
                            max_essays=e['max_essays_per_invocation'], max_seconds=a.max_seconds,
                            shard_size=e['shard_size'], micro_batch=e['micro_batch'], authorised_run_id=RUN_ID)
    post = shard_preflight(out)
    res.update({'start_utc': t0, 'end_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'requested_max_seconds': a.max_seconds, 'overshoot_seconds': max(0.0, res['elapsed_seconds'] - a.max_seconds),
                'complete_shards_before': len(pre['complete']), 'complete_shards_after': len(post['complete']),
                'device': a.device, 'dtype': 'float32', 'shard_size': e['shard_size'], 'micro_batch': e['micro_batch']})
    n = len(list(out.glob('invocation_*.json')))
    write_new(out / f'invocation_{n:03d}.json', res)
    print(json.dumps({k: v for k, v in res.items() if k != 'shards'}, indent=1))


def load_features(model, split, cfg):
    df = split_frame(split, cfg)
    ids, texts = df['essay_id_comp'].tolist(), df['full_text'].tolist()
    if model == 'M1':
        from . import m1_features as m1
        stem = OUT / f'features/m1_{split}'
        meta = json.loads(stem.with_suffix('.json').read_text())
        expect = {**m1.cache_identity(m1.load_pipeline()), 'split': split, 'authorised_run_id': RUN_ID}
        X, _ = read_matrix_cache(stem, expect, ids, texts)
        cols = meta['columns']
        info = {'cache_identity_sha256': meta['identity_sha256']}
    else:
        from . import m3_encoder as m3
        out = OUT / f'features/m3_{split}'
        shard_preflight(out)
        X = m3.load_shards(out, ids, texts, cfg['m3_extraction']['device'], split)
        info = verify_shard_stats(out, ids) | {'plan_sha256': sha256_json(json.loads((out / 'plan.json').read_text()))}
        cols = [f'dim_{i:03d}' for i in range(X.shape[1])]
    if X.shape != (len(ids), len(cols)) or not np.isfinite(X).all():
        raise RunError(f'{model} {split} features misaligned or non-finite')
    return df, X, cols, info


# ------------------------------------------------------------------ fit and validate (training-only)
def alpha_tag(a):
    return {0.1: 'a0p1', 1.0: 'a1', 10.0: 'a10', 100.0: 'a100'}[float(a)]


def cmd_fit(a):
    cfg = frozen()
    m = a.model
    tr, Xtr, cols, info_tr = load_features(m, 'train', cfg)
    va, Xva, _, info_va = load_features(m, 'validation', cfg)
    y = tr['true_score'].to_numpy(float)
    recs, rows = [], {}
    for alpha in ALPHA_GRID:
        t0 = time.perf_counter()
        lm = fit_linear(Xtr, y, alpha, cols, 'train', tr['essay_id_comp'].tolist(),
                        meta={'run_id': RUN_ID, 'model': m, 'feature_info_train': info_tr})
        fit_s = time.perf_counter() - t0
        path = OUT / f'models/{m}_{alpha_tag(alpha)}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        sha = lm.save(path)
        raw = lm.predict(Xva)
        back = LinearModel.load(path, sha)
        rep = np.r_[0:5, len(Xva) // 2, len(Xva) - 5:len(Xva)]
        # amendment 01: compare like with like (same rows through both models) plus bitwise parameters; a row
        # predicted alone may differ from the same row inside the full matrix by BLAS blocking (ULP level)
        params_equal = bool(np.array_equal(back.mean, lm.mean) and np.array_equal(back.scale, lm.scale)
                            and np.array_equal(back.coef, lm.coef) and back.intercept == lm.intercept)
        eq = bool(np.array_equal(back.predict(Xva[rep]), lm.predict(Xva[rep])))
        if not (eq and params_equal):
            raise RunError(f'{m} alpha {alpha}: save/load mismatch (params_equal={params_equal}, rows_equal={eq})')
        subset_vs_full = float(np.abs(back.predict(Xva[rep]) - raw[rep]).max())
        pred_sha = save_csv_new(prediction_table(va['essay_id_comp'], va['true_score'], raw),
                                OUT / f'predictions/{m}_{alpha_tag(alpha)}_validation_predictions.csv')
        met = persuade_metrics(va['true_score'].to_numpy(), raw)
        d = back.decompose(Xva[rep])
        rows[alpha] = {'alpha': alpha, 'model_sha256': sha, 'predictions_sha256': pred_sha, 'fit_seconds': fit_s,
                       'metrics': met, 'save_load_equal_on_rows': rep.tolist(), 'save_load_params_bitwise_equal': params_equal,
                       'reloaded_subset_vs_full_matrix_max_abs_diff': subset_vs_full,
                       'max_abs_decomposition_error': float(np.abs(d['prediction'] - raw[rep]).max()),
                       'constant_columns': lm.meta['constant_columns'],
                       'raw_min': float(raw.min()), 'raw_max': float(raw.max())}
        recs.append({'alpha': alpha, 'qwk': met['qwk'], 'mae': met['mae_clipped']})
    sel = select_alpha(recs)
    from .bundle01_common import qwk_ties_with_top
    flags = qwk_ties_with_top([r['qwk'] for r in recs])
    out = {'model': m, 'n_train': len(tr), 'n_validation': len(va), 'feature_info': {'train': info_tr, 'validation': info_va},
           'candidates': [rows[x] for x in ALPHA_GRID], 'selection': sel,
           'tie_trace': [{'alpha': r['alpha'], 'qwk': r['qwk'], 'mae': r['mae'], 'tied_with_top': f}
                         for r, f in zip(recs, flags)],
           'grid_edge_selected': sel['selected_alpha'] in (ALPHA_GRID[0], ALPHA_GRID[-1]),
           'note': 'validation metrics on the tuning split; not held-out test performance'}
    write_new(OUT / f'metrics/{m}_alpha_search.json', out)
    print(json.dumps({'model': m, 'selected_alpha': sel['selected_alpha'],
                      'qwk_mae': [(r['alpha'], round(r['qwk'], 6), round(r['mae'], 6)) for r in recs]}, indent=1))


# ------------------------------------------------------------------ historical M2 / M4 / controls
def _recompute(path, va):
    import pandas as pd
    df = pd.read_csv(ROOT / path, dtype={'essay_id_comp': str})
    if df['essay_id_comp'].tolist() != va['essay_id_comp'].tolist():
        raise RunError(f'{path}: validation ids/order differ from the frozen validation list')
    if (df['true_score'].to_numpy() != va['true_score'].to_numpy()).any():
        raise RunError(f'{path}: true scores differ')
    ev = _hist()
    raw = df['prediction_raw'].to_numpy(float)
    consistent = bool(np.array_equal(ev.clip_scores(raw), df['prediction_clipped'].to_numpy(float)) and
                      np.array_equal(ev.to_integer_predictions(raw), df['prediction_integer'].to_numpy(int)))
    return persuade_metrics(va['true_score'].to_numpy(), raw) | {'stored_clipped_integer_consistent': consistent}


def cmd_historical(_):
    cfg = frozen()
    va = split_frame('validation', cfg)
    for g, d in cfg['historical_artifact_sha256'].items():
        for k, h in d.items():
            if sha256_file(ROOT / cfg['historical_artifact_paths'][g][k]) != h:
                raise RunError(f'historical artifact {g}/{k} changed since freeze')
    hp = cfg['historical_artifact_paths']
    sel = json.loads((ROOT / hp['M2']['selection']).read_text())
    m2 = {}
    for a in M2_IDS:
        r = _recompute(hp['M2'][f'{a}_validation_predictions'], va)
        st = next(c for c in sel['candidates'] if c['config_id'] == a)
        r['stored'] = {'qwk': st['validation_qwk'], 'mae': st['validation_mae'], 'rmse': st['validation_rmse']}
        r['identical_to_stored'] = (r['qwk'] == st['validation_qwk'] and r['mae_clipped'] == st['validation_mae']
                                    and r['rmse_clipped'] == st['validation_rmse'])
        r['max_abs_diff_vs_stored'] = max(abs(r['qwk'] - st['validation_qwk']), abs(r['mae_clipped'] - st['validation_mae']),
                                          abs(r['rmse_clipped'] - st['validation_rmse']))
        m2[a] = r
    lrsel = json.loads((ROOT / hp['M4']['learning_rate_selection']).read_text())
    m4 = {}
    for s in M4_SEEDS:
        man = json.loads((ROOT / hp['M4'][f'seed{s}_run_manifest']).read_text())
        if man['best_epoch']['epoch'] != 4:
            raise RunError(f'seed {s} best epoch is not 4')
        if sha256_file(ROOT / hp['M4'][f'seed{s}_best_epoch_weights']) != man['best_epoch_weights']['sha256']:
            raise RunError(f'seed {s} best-epoch weights differ from the manifest')
        r = _recompute(hp['M4'][f'seed{s}_epoch4_validation_predictions'], va)
        st = lrsel['runs']['2e-05'][str(s)]
        r['stored'] = {'qwk': st['best_qwk'], 'mae': st['best_mae'], 'best_epoch': st['best_epoch']}
        r['identical_to_stored'] = r['qwk'] == st['best_qwk'] and r['mae_clipped'] == st['best_mae']
        r['max_abs_diff_vs_stored'] = max(abs(r['qwk'] - st['best_qwk']), abs(r['mae_clipped'] - st['best_mae']))
        r['weights_sha256'] = man['best_epoch_weights']['sha256']
        r['standardiser'] = man['standardiser']
        r['historical_wall_seconds'] = man['wall_seconds']
        m4[f'seed{s}'] = r
    ctrl = {}
    for c in CONTROL_IDS:
        ctrl[c] = _recompute(hp['controls'][f'{c}_validation_predictions'], va)
    seedq = [m4[f'seed{s}']['qwk'] for s in M4_SEEDS]
    m2man = json.loads((ROOT / hp['M2']['run_manifest']).read_text())
    out = {'M2': {'selected_historical': sel['selection']['selected'], 'per_alpha': m2,
                  'historical_selection_rule': sel['selection']['rule'],
                  'historical_runtime_seconds': m2man.get('runtime_seconds'),
                  'historical_total_runtime_seconds': m2man.get('total_runtime_seconds')},
           'M4': {'selected_learning_rate_historical': lrsel['selection']['selected_learning_rate'], 'per_seed': m4,
                  'mean_of_seed_metrics': m4_mean_of_seeds([{'qwk': m4[f'seed{s}']['qwk'], 'mae': m4[f'seed{s}']['mae_clipped'],
                                                             'rmse': m4[f'seed{s}']['rmse_clipped']} for s in M4_SEEDS]),
                  'seed_qwk_sd_ddof1': float(np.std(seedq, ddof=1)), 'seed_qwk_range': [min(seedq), max(seedq)],
                  'historical_selection': lrsel['selection']},
           'controls': ctrl,
           'note': 'recomputed from saved validation predictions with src/evaluation.py; nothing retrained'}
    write_new(OUT / 'metrics/historical_validation.json', out)
    print(json.dumps({'M2': {a: (r['qwk'], r['identical_to_stored']) for a, r in m2.items()},
                      'M4': {k: (r['qwk'], r['identical_to_stored']) for k, r in m4.items()},
                      'M4_mean': out['M4']['mean_of_seed_metrics'], 'controls': {c: r['qwk'] for c, r in ctrl.items()}}, indent=1))


# ------------------------------------------------------------------ resource benchmark (batch 1, full text-to-score)
class _M2:
    """Saved TEXT-001 vocabulary/IDF/coefficients, loaded once; same arithmetic as final_eval_systems.ridge_raw."""

    def __init__(self, system_id=M2_SELECTED):
        import scipy.sparse as sp
        from sklearn.feature_extraction.text import CountVectorizer
        fit = ROOT / 'results/text001/fitted'
        terms = json.loads((fit / 'vocabulary_terms.json').read_text(encoding='utf-8'))
        self.idf = np.load(fit / 'idf.npy', allow_pickle=False)
        z = np.load(fit / f'{system_id}_model.npz', allow_pickle=False)
        self.coef, self.intercept = z['coef'], float(z['intercept'])
        kw = json.loads((ROOT / 'configs/text001/tfidf_vectorizer.json').read_text())['kwargs']
        self.cv = CountVectorizer(vocabulary=terms, lowercase=kw['lowercase'], token_pattern=kw['token_pattern'],
                                  ngram_range=tuple(kw['ngram_range']), dtype=np.float64, strip_accents=kw['strip_accents'])
        self.sp = sp

    def __call__(self, text):
        X = self.cv.transform([text]).tocsr().astype(np.float64)
        X.data = 1.0 + np.log(X.data)
        X = X.multiply(self.idf[None, :]).tocsr()
        n = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
        n[n == 0] = 1.0
        X = self.sp.diags(1.0 / n) @ X
        return float((np.asarray(X @ self.coef).ravel() + self.intercept)[0])


def _bench_loader(model, seed, device, sel):
    """Return (predict_one(text) -> float, artifact_files). Loading is what 'cold load' measures."""
    if model == 'M1':
        from . import m1_features as m1
        nlp = m1.load_pipeline()
        lm = LinearModel.load(OUT / f'models/M1_{alpha_tag(sel["M1"])}.json')
        return (lambda t: float(lm.predict(m1.extract([t], nlp)[0])[0]),
                [OUT / f'models/M1_{alpha_tag(sel["M1"])}.json'])
    if model == 'M2':
        f = _M2()
        return f, [ROOT / 'results/text001/fitted/vocabulary_terms.json', ROOT / 'results/text001/fitted/idf.npy',
                   ROOT / f'results/text001/fitted/{M2_SELECTED}_model.npz']
    import torch
    from . import m3_encoder as m3
    historical_import()
    from encoder001_tokenization import DirectTokenizer
    if model == 'M3':
        enc, _ = m3.load_frozen_encoder(device)
        tok = m3.tokenizer()
        lm = LinearModel.load(OUT / f'models/M3_{alpha_tag(sel["M3"])}.json')

        def f(t):
            X, _ = m3.embed(enc, tok, [t], device, micro_batch=1)
            m3._sync(device)
            return float(lm.predict(X.astype(np.float64))[0])
        return f, [m3.MODEL_DIR / 'pytorch_model.bin', m3.MODEL_DIR / 'config.json', m3.SPM_PATH,
                   OUT / f'models/M3_{alpha_tag(sel["M3"])}.json']
    from encoder001_model import EssayRegressor, from_z, load_pretrained_encoder, predict_z
    run = ROOT / f'results/encoder001_runs/lr{M4_LR}_seed{seed}'
    man = json.loads((run / 'run_manifest.json').read_text())
    tok = DirectTokenizer(m3.SPM_PATH)
    model_ = EssayRegressor(load_pretrained_encoder(m3.MODEL_DIR, device=device, dtype=torch.float32)).to(device)
    model_.load_state_dict(torch.load(run / 'best_epoch_weights.pt', map_location='cpu', weights_only=True))
    model_.to(device)
    sync = (lambda: m3._sync(device))

    def f(t):
        z, _ = predict_z(model_, [tok.encode_content(t)], 1, device, 510, sync)
        return float(from_z(z, man['standardiser']['mean'], man['standardiser']['std'])[0])
    return f, [run / 'best_epoch_weights.pt', m3.MODEL_DIR / 'config.json', m3.SPM_PATH]


def cmd_bench(a):
    """One process per model (per M4 seed): cold load, 1 warm-up pass, 3 timed passes of batch-1 inference."""
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
    cfg = frozen()
    dev = cfg['timing_rule']['devices'][a.model]
    if a.device != dev:
        raise RunError(f'frozen benchmark device for {a.model} is {dev}')
    if dev == 'mps':
        import torch
        if not torch.backends.mps.is_available():
            raise RunError('MPS unavailable')
    tag = a.model + (f'_seed{a.seed}' if a.model == 'M4' else '')
    dest = OUT / f'benchmark/{tag}.json'
    if dest.exists():
        raise RunError(f'{dest} exists')
    sel = {m: json.loads((OUT / f'metrics/{m}_alpha_search.json').read_text())['selection']['selected_alpha']
           for m in ('M1', 'M3')}
    tr = split_frame('train', cfg).set_index('essay_id_comp')
    sample = cfg['ids']['timing_sample_train']
    texts = tr.loc[sample, 'full_text'].tolist()
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.perf_counter()
    predict, files = _bench_loader(a.model, a.seed, dev, sel)
    cold = time.perf_counter() - t0
    warm = [predict(t) for t in texts]                                   # unmeasured warm-up pass
    obs, preds = [], []
    for p in range(3):
        row = []
        for t in texts:
            s = time.perf_counter()
            row.append(predict(t))
            obs.append(time.perf_counter() - s)
        preds.append(row)
    P = np.array([warm] + preds)
    if not np.isfinite(P).all():
        raise RunError('non-finite benchmark prediction')
    o = np.array(obs)
    mem = {'process_peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
           'process_peak_rss_note': 'ru_maxrss of the whole benchmark process (interpreter, libraries, model, data)',
           'process_rss_before_load_bytes': int(rss0)}
    if dev == 'mps':
        import torch
        mem['mps_driver_allocated_bytes_end'] = int(torch.mps.driver_allocated_memory())
        mem['mps_note'] = 'end-of-run MPS driver allocation sample, not a peak'
    rec = {'model': a.model, 'seed': a.seed, 'device': dev, 'dtype': 'float32' if dev == 'mps' else 'float64',
           'batch_size': 1, 'essays': len(texts), 'timed_passes': 3, 'observations': len(obs),
           'cold_load_seconds': cold, 'median_seconds_per_essay': float(np.median(o)),
           'p95_seconds_per_essay': float(np.percentile(o, 95)), 'mean_seconds_per_essay': float(o.mean()),
           'pass_seconds': [float(sum(obs[i * len(texts):(i + 1) * len(texts)])) for i in range(3)],
           'throughput_essays_per_second': float(len(obs) / o.sum()),
           'max_abs_prediction_diff_across_passes': float(np.abs(P - P[0]).max()),
           'artifact_bytes': {str(Path(f).relative_to(ROOT)): Path(f).stat().st_size for f in files},
           'memory': mem, 'sample_ids_sha256': sha256_json(sample), 'predictions_first_timed_pass': preds[0],
           'observations_seconds': obs, 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    write_new(dest, rec)
    print(json.dumps({k: rec[k] for k in ('model', 'seed', 'device', 'cold_load_seconds', 'median_seconds_per_essay',
                                          'p95_seconds_per_essay', 'throughput_essays_per_second',
                                          'max_abs_prediction_diff_across_passes')} | {'memory': mem}, indent=1))


def bench_equivalence(cfg) -> dict:
    """Benchmark predictions must equal the runs' own predictions for the same train essays (no cached shortcut)."""
    out = {}
    tr = split_frame('train', cfg)
    pos = {i: k for k, i in enumerate(tr['essay_id_comp'])}
    rows = [pos[i] for i in cfg['ids']['timing_sample_train']]
    for m in ('M1', 'M3'):
        a = json.loads((OUT / f'metrics/{m}_alpha_search.json').read_text())['selection']['selected_alpha']
        _, X, _, _ = load_features(m, 'train', cfg)
        ref = LinearModel.load(OUT / f'models/{m}_{alpha_tag(a)}.json').predict(X[rows])
        b = np.array(json.loads((OUT / f'benchmark/{m}.json').read_text())['predictions_first_timed_pass'])
        out[m] = {'max_abs_diff_vs_cached_feature_prediction': float(np.abs(b - ref).max())}
    historical_import()
    import final_eval_systems as fes
    texts = tr['full_text'].to_numpy()[rows]
    ref = fes.ridge_raw(texts, M2_SELECTED)
    b = np.array(json.loads((OUT / 'benchmark/M2.json').read_text())['predictions_first_timed_pass'])
    out['M2'] = {'max_abs_diff_vs_historical_ridge_raw': float(np.abs(b - ref).max())}
    return out


# ------------------------------------------------------------------ selection
def cmd_select(_):
    cfg = frozen()
    if (OUT / 'selection.json').exists():
        raise RunError('selection.json exists')
    hist = json.loads((OUT / 'metrics/historical_validation.json').read_text())
    search = {m: json.loads((OUT / f'metrics/{m}_alpha_search.json').read_text()) for m in ('M1', 'M3')}
    bench = {p.stem: json.loads(p.read_text()) for p in (OUT / 'benchmark').glob('*.json')}
    need = {'M1', 'M2', 'M3', 'M4_seed1', 'M4_seed2', 'M4_seed3'}
    if set(bench) != need:
        raise RunError(f'benchmark records missing: {need - set(bench)}')
    cands = []
    for m in ('M1', 'M3'):
        a = search[m]['selection']['selected_alpha']
        met = next(c for c in search[m]['candidates'] if c['alpha'] == a)['metrics']
        cands.append({'model_id': m, 'qwk': met['qwk'], 'mae': met['mae_clipped'],
                      'seconds_per_essay': bench[m]['median_seconds_per_essay']})
    m2 = hist['M2']['per_alpha'][M2_SELECTED]
    cands.append({'model_id': 'M2', 'qwk': m2['qwk'], 'mae': m2['mae_clipped'],
                  'seconds_per_essay': bench['M2']['median_seconds_per_essay']})
    m4 = m4_mean_of_seeds([{'qwk': hist['M4']['per_seed'][f'seed{s}']['qwk'],
                            'mae': hist['M4']['per_seed'][f'seed{s}']['mae_clipped'],
                            'seconds_per_essay': bench[f'M4_seed{s}']['median_seconds_per_essay']} for s in M4_SEEDS])
    cands.append({'model_id': 'M4', **m4})
    res = select_finalists(cands)
    rm = lambda m: str((OUT / f'models/{m}_{alpha_tag(search[m]["selection"]["selected_alpha"])}.json').relative_to(ROOT))
    from . import m3_encoder as m3
    ident = {'M1': {'alpha': search['M1']['selection']['selected_alpha'], 'model_file': rm('M1'),
                    'model_sha256': sha256_file(ROOT / rm('M1')), 'feature_config_sha256': cfg['config_sha256']['configs/dec2026/m1_features.json'],
                    'code_sha256': {k: cfg['code_sha256'][k] for k in ('src/dec2026/m1_features.py', 'src/dec2026/bundle01_common.py')},
                    'scaler': 'embedded in model_file (training-only StandardScaler)'},
             'M2': {'config_id': M2_SELECTED, 'alpha': 1.0,
                    'artifacts_sha256': {k: v for k, v in cfg['historical_artifact_sha256']['M2'].items()
                                         if k in ('vocabulary', 'idf', 'vectorizer_config', f'{M2_SELECTED}_model')}},
             'M3': {'alpha': search['M3']['selection']['selected_alpha'], 'model_file': rm('M3'),
                    'model_sha256': sha256_file(ROOT / rm('M3')), 'checkpoint': m3.verify_checkpoint(),
                    'encoder_config_sha256': cfg['config_sha256']['configs/dec2026/m3_encoder.json'],
                    'scaler': 'embedded in model_file (training-only StandardScaler)'},
             'M4': {'learning_rate': 2e-5, 'seeds': list(M4_SEEDS), 'epoch': 4,
                    'weights_sha256': {f'seed{s}': hist['M4']['per_seed'][f'seed{s}']['weights_sha256'] for s in M4_SEEDS},
                    'standardiser': {f'seed{s}': hist['M4']['per_seed'][f'seed{s}']['standardiser'] for s in M4_SEEDS},
                    'base_checkpoint': m3.verify_checkpoint()}}
    out = {'run_id': RUN_ID, 'protocol': cfg['protocol'], **res,
           'm4_seed_inputs': {f'seed{s}': {'qwk': hist['M4']['per_seed'][f'seed{s}']['qwk'],
                                           'mae': hist['M4']['per_seed'][f'seed{s}']['mae_clipped'],
                                           'seconds_per_essay': bench[f'M4_seed{s}']['median_seconds_per_essay']}
                              for s in M4_SEEDS},
           'finalist_identities': {k: ident[k] for k in (res['predictive_finalist'], res['interpretable_finalist'])},
           'all_candidate_identities': ident, 'benchmark_equivalence': bench_equivalence(cfg),
           'controls_not_candidates': {c: hist['controls'][c] for c in CONTROL_IDS},
           'note': 'validation-split selection; not held-out performance. Source fitting training-only; no refit.'}
    sha = write_new(OUT / 'selection.json', out)
    print(json.dumps({'selection_sha256': sha, 'predictive': res['predictive_finalist'],
                      'interpretable': res['interpretable_finalist'], 'trace': res['trace']}, indent=1))


def cmd_manifest(_):
    files = sorted(p for p in OUT.rglob('*') if p.is_file() and p.name != 'manifest.json')
    write_new(OUT / 'manifest.json', {str(p.relative_to(ROOT)): {'sha256': sha256_file(p), 'bytes': p.stat().st_size}
                                      for p in files})
    print(len(files), 'files')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('freeze')
    e = sub.add_parser('m1-extract')
    e.add_argument('--split', choices=['train', 'validation'], required=True)
    e = sub.add_parser('m3-extract')
    e.add_argument('--split', choices=['train', 'validation'], required=True)
    e.add_argument('--device', required=True)
    e.add_argument('--max-seconds', type=float, required=True)
    e = sub.add_parser('fit')
    e.add_argument('--model', choices=['M1', 'M3'], required=True)
    sub.add_parser('historical')
    e = sub.add_parser('bench')
    e.add_argument('--model', choices=list(MODEL_IDS), required=True)
    e.add_argument('--seed', type=int, choices=list(M4_SEEDS), default=None)
    e.add_argument('--device', required=True)
    sub.add_parser('select')
    sub.add_parser('manifest')
    a = ap.parse_args(argv)
    if a.cmd == 'bench' and (a.model == 'M4') != (a.seed is not None):
        raise SystemExit('--seed is required for M4 and only for M4')
    {'freeze': cmd_freeze, 'm1-extract': cmd_m1_extract, 'm3-extract': cmd_m3_extract, 'fit': cmd_fit,
     'historical': cmd_historical, 'bench': cmd_bench, 'select': cmd_select, 'manifest': cmd_manifest}[a.cmd](a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
