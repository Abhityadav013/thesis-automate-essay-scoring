"""RUN-002: independent ELLIPSE retraining of the accepted source finalists (M4 predictive, M2 interpretable) + controls.

Protocol: EXPERIMENT_SPEC v1.0 E4 + A1 + A2 + A3; release docs/dec2026/claude_tasks/NEXT_BUNDLE_02.md.
Data: ONLY the frozen ELLIPSE train (2,683) and validation (691) partitions through the accepted DAT-002 loader
(load_partition, hash-checked). The test partition is never requested (allow_test is never passed). Model inputs are
the essay texts only; traits, demographics and released linguistic columns are never inputs. Target = native Overall.

M2  TEXT-001 representation and Ridge configs UNCHANGED (configs/text001/*.json), refitted on ELLIPSE train only:
    target-train vocabulary/IDF, four alphas {0.1,1,10,100}; historical iteration-limit screening retained.
M4  historical ENCODER-001 loop (src/encoder001_train.train_run, unchanged file) from the ORIGINAL pretrained
    deberta-v3-base: LR {1e-5,2e-5} x seeds {1,2,3} x 4 epochs, micro-batch 1, 16-essay steps, warm-up 10 %,
    weight decay 0.01, grad-clip 1.0, <=510-token full-content chunks; target-only score standardisation.
    The ONLY substitution is the per-epoch validation hook (ELLIPSE native metrics instead of the PERSUADE 1..6
    evaluation), installed by ``target_hooks()``; it also saves every epoch's weights.
Selection (A3 strict Decimal ties vs top, no chaining): Ridge alpha -> MAE -> smaller alpha; M4 epoch per run ->
MAE -> earlier epoch; M4 learning rate on the mean of the three seeds' selected-epoch metrics -> mean MAE -> lower
LR. No best-seed or ensemble substitution, no train+validation refit.

Commands: freeze | m2 | controls | m4-preflight --device D | m4-train --device D | m4-select --device D | manifest
"""
from __future__ import annotations

import os

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '0')

import argparse
import contextlib
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .bundle01_common import (ALPHA_GRID, ROOT, BundleError, check_unique_ids, historical_import, select_alpha,
                              select_with_qwk_ties, sha256_file, sha256_json, sha256_text, spec_hashes)
from . import ellipse_adapters as E

RUN_ID = 'run002_20261206_v1'
OUT = ROOT / 'results/dec2026/RUN-002' / RUN_ID
N_TRAIN, N_VALIDATION = 2683, 691
LRS, SEEDS, EPOCHS = (1e-5, 2e-5), (1, 2, 3), 4
RUN_ORDER = [{'lr': 1e-5, 'seed': 1}, {'lr': 2e-5, 'seed': 1}, {'lr': 1e-5, 'seed': 2}, {'lr': 2e-5, 'seed': 2},
             {'lr': 1e-5, 'seed': 3}, {'lr': 2e-5, 'seed': 3}]          # historical ENCODER-001 order
M2_CONFIGS = ('configs/text001/ridge_a0p1.json', 'configs/text001/ridge_a1.json', 'configs/text001/ridge_a10.json',
              'configs/text001/ridge_a100.json')
VEC_CONFIG = 'configs/text001/tfidf_vectorizer.json'
MODEL_DIR = ROOT / 'data/models/microsoft__deberta-v3-base'
SOURCE_RUNS = ROOT / 'results/encoder001_runs'
CODE_FILES = ('src/dec2026/run002.py', 'src/dec2026/ellipse_adapters.py', 'src/dec2026/bundle01_common.py',
              'src/dec2026/foundations.py', 'src/dec2026/m3_encoder.py', 'src/encoder001_train.py',
              'src/encoder001_model.py', 'src/encoder001_tokenization.py', 'src/encoder001_pilot.py', 'src/text001.py',
              'src/controls.py', 'src/dataset_audit.py', 'src/evaluation.py')
INPUT_FILES = ('data/dec2026/ellipse_train.csv', 'data/dec2026/ellipse_validation.csv', 'data/dec2026/ellipse_membership.json',
               'reports/dec2026/data_audit_manifest.json')


class RunError(BundleError):
    """RUN-002 integrity failure: stop and report; nothing is discarded or overwritten."""


def utc():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def write_new(path, obj) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x', encoding='utf-8') as f:
        json.dump(obj, f, indent=1, default=_json_default)
        f.write('\n')
    return sha256_file(path)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


# ------------------------------------------------------------------ data (frozen ELLIPSE train/validation only)
def partitions():
    tr, va = E.load_partition('train'), E.load_partition('validation')
    if (len(tr.ids), len(va.ids)) != (N_TRAIN, N_VALIDATION):
        raise RunError(f'partition sizes {len(tr.ids)}/{len(va.ids)} differ from the frozen 2683/691')
    check_split_disjoint(tr, va)
    return tr, va


def check_split_disjoint(tr, va):
    if set(tr.ids) & set(va.ids):
        raise RunError('train/validation ids overlap')
    if {sha256_text(t) for t in tr.texts} & {sha256_text(t) for t in va.texts}:
        raise RunError('train/validation share an identical essay text')


def target_standardiser(train) -> dict:
    """Mean and population SD of native Overall on the TRAINING partition only (historical fit_standardiser)."""
    historical_import()
    from encoder001_model import fit_standardiser
    y = E.training_target(train)                                   # raises unless partition.name == 'train'
    mean, std = fit_standardiser(y)
    return {'mean': mean, 'std': std, 'n_train': int(y.size), 'train_ids_sha256': sha256_json(sorted(train.ids)),
            'scale': 'ellipse_native_1_5 (Overall)'}


def prediction_frame(part, raw):
    import pandas as pd
    raw = E.check_predictions(raw)
    return pd.DataFrame({'text_id_kaggle': part.ids, 'true_overall': part.overall, 'true_category': part.overall_category,
                         'prediction_raw': raw, 'prediction_clipped': np.clip(raw, 1.0, 5.0),
                         'prediction_category': E.prediction_categories(raw)})


def save_csv_new(frame, path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x', encoding='utf-8', newline='') as f:
        frame.to_csv(f, index=False, lineterminator='\n', float_format='%.17g')
    return sha256_file(path)


def target_metrics(part, identity: E.ModelIdentity, raw) -> dict:
    res = E.evaluate(part, identity, part.ids, raw, 'target_retrained')
    m = res['metrics']
    return {'qwk': m['qwk_native9']['value'], 'qwk_defined': m['qwk_native9']['defined'], 'mae': m['mae']['value'],
            'rmse': m['rmse']['value'], 'spearman': m['spearman']['value'], 'evaluation': res}


# ------------------------------------------------------------------ selection rules (A3)
def _fin(v, what):
    if v is None or isinstance(v, bool) or not math.isfinite(float(v)):
        raise RunError(f'{what} must be finite, got {v!r}')
    return float(v)


def select_epoch_a3(epochs: list[dict]) -> dict:
    """epochs: [{'epoch','qwk','mae'}]. A3 ties vs top QWK; then lower MAE; then earlier epoch."""
    recs = [{'epoch': int(e['epoch']), 'qwk': _fin(e['qwk'], f'epoch {e["epoch"]} QWK'),
             'mae': _fin(e['mae'], f'epoch {e["epoch"]} MAE')} for e in epochs]
    s = select_with_qwk_ties(recs, lambda r: (r['mae'], r['epoch']))
    return {'epoch': s['best']['epoch'], 'qwk': s['best']['qwk'], 'mae': s['best']['mae'],
            'tied_with_top': sorted(r['epoch'] for r in s['tied']), 'top_qwk': s['top_qwk']}


def select_lr_a3(runs: dict) -> dict:
    """runs[lr][seed] = {'status','qwk','mae'} at each run's selected epoch. Every LR needs all three successful
    seeds, otherwise STOP_FOR_REVIEW (no unequal-seed averages). Mean seed QWK with A3 ties; mean MAE; lower LR."""
    problems = [f'lr {lr}: seed {s} {"missing" if s not in runs.get(lr, {}) else runs[lr][s]["status"]}'
                for lr in LRS for s in SEEDS if s not in runs.get(lr, {}) or runs[lr][s]['status'] != 'ok']
    if problems:
        return {'decision': 'STOP_FOR_REVIEW', 'selected_learning_rate': None, 'reasons': problems}
    stats = []
    for lr in LRS:
        q = [_fin(runs[lr][s]['qwk'], 'seed QWK') for s in SEEDS]
        m = [_fin(runs[lr][s]['mae'], 'seed MAE') for s in SEEDS]
        stats.append({'lr': lr, 'qwk': float(np.mean(q)), 'mae': float(np.mean(m)), 'seed_qwk': q, 'seed_mae': m,
                      'seed_qwk_sd_ddof1': float(np.std(q, ddof=1)), 'seed_qwk_range': [min(q), max(q)]})
    s = select_with_qwk_ties(stats, lambda r: (r['mae'], r['lr']))
    return {'decision': 'SELECTED', 'selected_learning_rate': s['best']['lr'], 'per_learning_rate': stats,
            'tied_with_top': sorted(r['lr'] for r in s['tied']),
            'rule': 'mean over seeds 1-3 of each run\'s A3-selected epoch QWK (native 9-category); A3 strict Decimal '
                    'ties vs top; then lower mean clipped MAE; then lower learning rate'}


# ------------------------------------------------------------------ freeze
def _env() -> dict:
    import scipy, sklearn, torch, transformers
    return {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
            'cpu': subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip(),
            'memory_bytes': int(subprocess.run(['sysctl', '-n', 'hw.memsize'], capture_output=True, text=True).stdout),
            'torch': torch.__version__, 'transformers': transformers.__version__, 'numpy': np.__version__,
            'scipy': scipy.__version__, 'sklearn': sklearn.__version__,
            'mps_available': bool(torch.backends.mps.is_available()), 'cuda_available': bool(torch.cuda.is_available())}


def cmd_freeze(_):
    from .m3_encoder import verify_checkpoint
    if (OUT / 'run_config.json').exists():
        raise RunError('already frozen')
    tr, va = partitions()
    st = target_standardiser(tr)
    src_sel = ROOT / 'results/dec2026/RUN-001/run001_20261206_v1/selection.json'
    sel = json.loads(src_sel.read_text())
    if (sel['predictive_finalist'], sel['interpretable_finalist']) != ('M4', 'M2'):
        raise RunError('accepted source finalists differ from M4/M2')
    cfg = {'run_id': RUN_ID, 'frozen_utc': utc(), 'protocol': spec_hashes(),
           'release': {p: sha256_file(ROOT / p) for p in ('docs/dec2026/claude_tasks/NEXT_BUNDLE_02.md',
                                                          'docs/dec2026/claude_tasks/RUN-002.md',
                                                          'reports/dec2026/reviews/RUN-001_review_v1.md')},
           'source_selection': {'path': str(src_sel.relative_to(ROOT)), 'sha256': sha256_file(src_sel),
                                'finalists': ['M4', 'M2'], 'note': 'finalist APPROACHES only; no source weights or '
                                'source vocabulary are used for target training'},
           'code_sha256': {p: sha256_file(ROOT / p) for p in CODE_FILES},
           'config_sha256': {p: sha256_file(ROOT / p) for p in (VEC_CONFIG,) + M2_CONFIGS},
           'input_sha256': {p: sha256_file(ROOT / p) for p in INPUT_FILES},
           'partitions': {'train': {'n': len(tr.ids), 'ids_sha256': sha256_json(tr.ids), 'file_sha256': tr.file_sha256,
                                    'text_sha256_of_list': sha256_json([sha256_text(t) for t in tr.texts])},
                          'validation': {'n': len(va.ids), 'ids_sha256': sha256_json(va.ids), 'file_sha256': va.file_sha256,
                                         'text_sha256_of_list': sha256_json([sha256_text(t) for t in va.texts])},
                          'test': 'never loaded by RUN-002'},
           'target': 'Overall (native half-point 1-5); inputs = full_text only',
           'm2': {'vectorizer': VEC_CONFIG, 'ridge_configs': list(M2_CONFIGS), 'fit_on': 'ELLIPSE train only',
                  'alpha_rule': 'A3 ties vs top native-9 QWK (screening-passed only) -> lower clipped MAE -> smaller alpha'},
           'm4': {'initial_checkpoint': verify_checkpoint(), 'learning_rates': list(LRS), 'seeds': list(SEEDS),
                  'epochs': EPOCHS, 'run_order': RUN_ORDER, 'effective_batch': 16, 'micro_batch': 1,
                  'val_micro_batch': 8, 'chunk_budget': 510, 'warmup_fraction': 0.10, 'weight_decay': 0.01,
                  'max_grad_norm': 1.0, 'recovery_every_steps': None, 'min_free_gib': 6.0, 'device': 'mps',
                  'dtype': 'float32', 'standardiser': st, 'budget_hours': 48.0,
                  'operational': 'recovery checkpoints every quarter epoch (ceil(steps/4)) and at epoch ends; all '
                                 'recovery checkpoints and every epoch\'s weights are retained (disk permits)',
                  'epoch_rule': 'A3 ties vs top native-9 QWK -> lower clipped MAE -> earlier epoch (applied to all '
                                'saved epochs after the run; best_epoch_weights.pt written by the unchanged loop '
                                'uses the historical exact rule and is reported for comparison)',
                  'lr_rule': select_lr_a3.__doc__.strip()},
           'controls': 'ellipse_training_mean and ellipse_length_ols (DAT-002), fitted on ELLIPSE train only',
           'environment': _env()}
    import math as _m
    cfg['m4']['recovery_every_steps'] = _m.ceil(_m.ceil(N_TRAIN / 16) / 4)
    print(json.dumps({'run_config_sha256': write_new(OUT / 'run_config.json', cfg), 'standardiser': st,
                      'recovery_every_steps': cfg['m4']['recovery_every_steps']}, indent=1))


def frozen() -> dict:
    cfg = json.loads((OUT / 'run_config.json').read_text())
    for p, h in {**cfg['code_sha256'], **cfg['config_sha256'], **cfg['input_sha256']}.items():
        if sha256_file(ROOT / p) != h:
            raise RunError(f'{p} changed since freeze')
    return cfg


# ------------------------------------------------------------------ M2 (TEXT-001 representation, target refit)
class SavedTfidfRidge:
    """Prediction from saved terms/IDF/coefficients only (no pickle): sublinear tf x idf, l2 norm, linear head."""

    def __init__(self, d: Path, cfg_vec: dict):
        import scipy.sparse as sp
        from sklearn.feature_extraction.text import CountVectorizer
        self.terms = json.loads((d / 'vocabulary_terms.json').read_text(encoding='utf-8'))
        self.idf = np.load(d / 'idf.npy', allow_pickle=False)
        kw = cfg_vec['kwargs']
        self.cv = CountVectorizer(vocabulary=self.terms, lowercase=kw['lowercase'], token_pattern=kw['token_pattern'],
                                  ngram_range=tuple(kw['ngram_range']), dtype=np.float64, strip_accents=kw['strip_accents'])
        self.sp, self.d = sp, d

    def features(self, texts):
        X = self.cv.transform(list(texts)).tocsr().astype(np.float64)
        X.data = 1.0 + np.log(X.data)
        X = X.multiply(self.idf[None, :]).tocsr()
        n = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
        n[n == 0] = 1.0
        return self.sp.diags(1.0 / n) @ X

    def predict(self, texts, model_file):
        z = np.load(self.d / model_file, allow_pickle=False)
        return np.asarray(self.features(texts) @ z['coef']).ravel() + float(z['intercept'])


def save_vectorizer(vec, d: Path) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    terms = [t for t, _ in sorted(vec.vocabulary_.items(), key=lambda kv: kv[1])]
    with open(d / 'vocabulary_terms.json', 'x', encoding='utf-8') as f:
        json.dump(terms, f, ensure_ascii=False)
    with open(d / 'idf.npy', 'xb') as f:
        np.save(f, vec.idf_.astype(np.float64), allow_pickle=False)
    return {'vocabulary_terms.json': sha256_file(d / 'vocabulary_terms.json'), 'idf.npy': sha256_file(d / 'idf.npy'),
            'n_terms': len(terms)}


def cmd_m2(_):
    cfg = frozen()
    historical_import()
    import text001
    tr, va = partitions()
    out = OUT / 'm2'
    if out.exists():
        raise RunError(f'{out} exists')
    cfg_vec = json.loads((ROOT / VEC_CONFIG).read_text())
    t0 = time.perf_counter()
    vec = text001.build_vectorizer(cfg_vec)
    Xtr = vec.fit_transform(tr.texts)
    t_vec = time.perf_counter() - t0
    t0 = time.perf_counter()
    Xva = vec.transform(va.texts)
    t_tr = time.perf_counter() - t0
    vinfo = save_vectorizer(vec, out / 'fitted')
    saved = SavedTfidfRidge(out / 'fitted', cfg_vec)
    feat_diff = abs(saved.features(va.texts) - Xva).max()
    y = E.training_target(tr)
    cands, recs = [], []
    for p in M2_CONFIGS:
        rc = json.loads((ROOT / p).read_text())
        model, info, raw_val, _ = text001.fit_candidate(rc, Xtr, y, Xva)
        tag = rc['config_id'].replace('TEXT001-RIDGE-', '')
        mf = f'M2_{tag}_model.npz'
        with open(out / 'fitted' / mf, 'xb') as f:
            np.savez(f, coef=model.coef_.astype(np.float64), intercept=np.float64(model.intercept_))
        sha = sha256_file(out / 'fitted' / mf)
        reload = saved.predict(va.texts, mf)
        ident = E.ModelIdentity(f'M2-target-{tag}', 'ellipse_train', 'ellipse_native_1_5', sha)
        met = target_metrics(va, ident, raw_val)
        pred_sha = save_csv_new(prediction_frame(va, raw_val), out / 'predictions' / f'M2_{tag}_validation_predictions.csv')
        c = {'config': p, 'config_id': rc['config_id'], 'alpha': float(rc['ridge_kwargs']['alpha']), 'model_file': mf,
             'model_sha256': sha, 'predictions_sha256': pred_sha, 'fit_info': info,
             'reload_max_abs_diff': float(np.abs(reload - raw_val).max()),
             'metrics': {k: met[k] for k in ('qwk', 'mae', 'rmse', 'spearman')}, 'evaluation': met['evaluation']}
        if c['reload_max_abs_diff'] > 1e-9:
            raise RunError(f'{p}: saved-artifact predictions differ from the fitted model by {c["reload_max_abs_diff"]}')
        cands.append(c)
        if info['screening_passed']:
            recs.append({'alpha': c['alpha'], 'qwk': met['qwk'], 'mae': met['mae']})
    sel = select_alpha(recs) if recs else {'decision': 'STOP_FOR_REVIEW', 'reason': 'no screening-passed candidate'}
    res = {'model': 'M2', 'fit_on': 'ELLIPSE train only', 'n_train': len(tr.ids), 'n_validation': len(va.ids),
           'vectorizer': vinfo | {'fit_transform_train_seconds': t_vec, 'transform_validation_seconds': t_tr,
                                  'saved_vs_fitted_validation_feature_max_abs_diff': float(feat_diff),
                                  'train_ids_sha256': sha256_json(sorted(tr.ids))},
           'candidates': cands, 'selection': sel, 'ineligible': [c['config_id'] for c in cands if not c['fit_info']['screening_passed']],
           'grid_edge_selected': sel.get('selected_alpha') in (ALPHA_GRID[0], ALPHA_GRID[-1])}
    write_new(out / 'm2_alpha_search.json', res)
    print(json.dumps({'selected_alpha': sel.get('selected_alpha'), 'n_terms': vinfo['n_terms'],
                      'candidates': [(c['alpha'], round(c['metrics']['qwk'], 6), round(c['metrics']['mae'], 6),
                                      c['fit_info']['screening_passed'], c['reload_max_abs_diff']) for c in cands]}, indent=1))


def cmd_controls(_):
    frozen()
    tr, va = partitions()
    out = OUT / 'controls'
    res = {}
    for name, fit in (('CTRL-MEAN', E.fit_mean_control), ('CTRL-LEN', E.fit_length_control)):
        params = fit(tr)
        raw = E.predict_control(params, va.texts)
        ident = E.control_identity(params)
        met = target_metrics(va, ident, raw)
        res[name] = {'params': params, 'identity': ident.__dict__,
                     'predictions_sha256': save_csv_new(prediction_frame(va, raw), out / f'{name}_validation_predictions.csv'),
                     'metrics': {k: met[k] for k in ('qwk', 'qwk_defined', 'mae', 'rmse', 'spearman')},
                     'evaluation': met['evaluation']}
    write_new(out / 'controls.json', res)
    print(json.dumps({k: v['metrics'] for k, v in res.items()}, indent=1))


# ------------------------------------------------------------------ M4 (historical loop, target validation hook)
def initial_weight_check(encoder, checkpoint_state=None) -> dict:
    """Every encoder tensor must equal the pinned ORIGINAL pretrained checkpoint tensor ('deberta.' + name)."""
    import torch
    sd = checkpoint_state if checkpoint_state is not None else \
        torch.load(MODEL_DIR / 'pytorch_model.bin', map_location='cpu', weights_only=True)
    loaded = encoder.state_dict()
    bad = [k for k, v in loaded.items() if ('deberta.' + k) not in sd or
           not torch.equal(v.detach().cpu(), sd['deberta.' + k].to(v.dtype))]
    if bad:
        raise RunError(f'encoder tensors differ from the original pretrained checkpoint: {bad[:5]}')
    return {'tensors_checked': len(loaded), 'all_equal_to_original_pretrained': True}


def make_factory(device, log_init):
    import torch
    historical_import()
    from encoder001_model import EssayRegressor, load_pretrained_encoder
    from .m3_encoder import verify_checkpoint
    ref = torch.load(MODEL_DIR / 'pytorch_model.bin', map_location='cpu', weights_only=True)

    def factory():
        ck = verify_checkpoint()
        enc = load_pretrained_encoder(MODEL_DIR, device='cpu', dtype=torch.float32)
        chk = initial_weight_check(enc, ref)
        log_init.append({'checkpoint': ck, **chk, 'source_dir': str(MODEL_DIR.relative_to(ROOT)), 'utc': utc()})
        return EssayRegressor(enc).to(device)
    return factory


def target_validate_epoch(model, data, spec, device, epoch, out_dir):
    """Replacement for encoder001_train.validate_epoch on ELLIPSE: same eval/no-grad prediction (predict_z), then
    native-target metrics via DAT-002; also saves this epoch's weights so selection can use any epoch."""
    import torch
    historical_import()
    import encoder001_train as et
    from encoder001_model import from_z, predict_z
    from encoder001_pilot import device_sync
    from dataset_audit import to_python
    sync = device_sync(device)
    head_grad = model.head.weight.grad.detach().clone() if model.head.weight.grad is not None else None
    t0 = time.perf_counter()
    z, t = predict_z(model, data.val_ids, spec.val_micro_batch, device, spec.chunk_budget, sync)
    mode = {'model_training_during_validation': bool(model.training), 'grad_enabled_after_call': bool(torch.is_grad_enabled())}
    if head_grad is not None:
        mode['head_gradient_unchanged_by_validation'] = bool(torch.equal(head_grad, model.head.weight.grad.detach()))
    if not np.isfinite(z).all():
        raise et.NonFiniteError(f'non-finite validation predictions in epoch {epoch}')
    raw = from_z(z, data.mean, data.std)
    part = data.extra['validation_partition']
    wdir = Path(out_dir) / 'epoch_weights'
    wdir.mkdir(exist_ok=True)
    winfo = et.atomic_save(model.state_dict(), wdir / f'epoch_{epoch}.pt')
    wsha = sha256_file(wdir / f'epoch_{epoch}.pt')
    ident = E.ModelIdentity(f'M4-target-{spec.run_id}-epoch{epoch}', 'ellipse_train', 'ellipse_native_1_5', wsha)
    frame = prediction_frame(part, raw)
    frame.to_csv(Path(out_dir) / 'predictions' / f'epoch_{epoch}_validation_predictions.csv', index=False,
                 lineterminator='\n', float_format='%.17g')
    met = target_metrics(part, ident, raw)
    seconds = time.perf_counter() - t0
    rec = {'epoch': epoch, 'validation_seconds': seconds, 'validation_chunks': t['n_chunks'], 'validation_mode': mode,
           'metrics': met['evaluation'], 'qwk': met['qwk'], 'mae': met['mae'], 'rmse': met['rmse'],
           'spearman': met['spearman'], 'epoch_weights': {'sha256': wsha, **winfo}}
    (Path(out_dir) / 'metrics' / f'epoch_{epoch}_validation_metrics.json').write_text(
        json.dumps(to_python(rec), indent=2), encoding='utf-8')
    return rec


@contextlib.contextmanager
def target_hooks():
    """Install the ELLIPSE validation hook into the unchanged historical loop for the duration of a call."""
    historical_import()
    import encoder001_train as et
    orig = et.validate_epoch
    et.validate_epoch = target_validate_epoch
    try:
        yield et
    finally:
        et.validate_epoch = orig


def build_data(tr, va, st):
    historical_import()
    import pandas as pd
    import encoder001_train as et
    from encoder001_tokenization import DirectTokenizer
    tok = DirectTokenizer(ROOT / 'data/tokenizers/microsoft__deberta-v3-base/spm.model')
    meta = pd.DataFrame({'text_id_kaggle': va.ids, 'true_overall': va.overall})
    return et.Data(train_ids=[tok.encode_content(t) for t in tr.texts], train_y=E.training_target(tr),
                   val_ids=[tok.encode_content(t) for t in va.texts], val_meta=meta, bounds=None,
                   mean=st['mean'], std=st['std'], extra={'validation_partition': va})


def run_name(lr, seed):
    return f'lr{lr:.0e}_seed{seed}'.replace('e-0', 'e-')


def cmd_m4_preflight(a):
    """Real-checkpoint checks before the workload: original weights, standardiser, tiny forward/reload equality."""
    import torch
    cfg = frozen()
    out = OUT / 'm4_preflight'
    if out.exists():
        raise RunError(f'{out} exists')
    out.mkdir(parents=True)
    tr, va = partitions()
    st = target_standardiser(tr)
    if st != cfg['m4']['standardiser']:
        raise RunError('standardiser differs from the frozen value')
    data = build_data(tr, va, st)
    init = []
    torch.manual_seed(1)
    model = make_factory(a.device, init)()
    historical_import()
    from encoder001_model import EssayRegressor, from_z, load_pretrained_encoder, predict_z
    from encoder001_pilot import device_sync
    z1, _ = predict_z(model, data.val_ids[:8], 8, a.device, 510, device_sync(a.device))
    torch.save(model.state_dict(), out / 'preflight_state.pt')
    m2 = EssayRegressor(load_pretrained_encoder(MODEL_DIR, device='cpu', dtype=torch.float32)).to(a.device)
    m2.load_state_dict(torch.load(out / 'preflight_state.pt', map_location='cpu', weights_only=True))
    m2.to(a.device)
    z2, _ = predict_z(m2, data.val_ids[:8], 8, a.device, 510, device_sync(a.device))
    sha = sha256_file(out / 'preflight_state.pt')
    (out / 'preflight_state.pt').unlink()                   # untrained throw-away state (fresh head); hash recorded
    src = sorted(str(p.relative_to(ROOT)) for p in SOURCE_RUNS.glob('*/best_epoch_weights.pt'))
    rec = {'device': a.device, 'initial_weights': init, 'standardiser': st,
           'z_to_native_roundtrip_max_abs_diff': float(np.abs(from_z((E.training_target(tr) - st['mean']) / st['std'],
                                                                      st['mean'], st['std']) - E.training_target(tr)).max()),
           'reload_prediction_max_abs_diff_8_validation_essays': float(np.abs(z1 - z2).max()),
           'throwaway_state_sha256_deleted': sha, 'untrained_raw_predictions_finite': bool(np.isfinite(from_z(z1, st['mean'], st['std'])).all()),
           'source_finetuned_checkpoints_not_used': src,
           'train_tokens': int(sum(len(x) for x in data.train_ids)), 'validation_tokens': int(sum(len(x) for x in data.val_ids)),
           'note': 'untrained head on 8 validation essays: engineering check only, no metric computed'}
    if rec['reload_prediction_max_abs_diff_8_validation_essays'] > 1e-5:
        raise RunError('reload predictions differ')
    write_new(out / 'preflight.json', rec)
    print(json.dumps({k: v for k, v in rec.items() if k != 'source_finetuned_checkpoints_not_used'}, indent=1))


def cmd_m4_train(a):
    import torch
    cfg = frozen()
    m4 = cfg['m4']
    if a.device != m4['device']:
        raise RunError(f'frozen device is {m4["device"]}')
    if a.device == 'mps' and not torch.backends.mps.is_available():
        raise RunError('MPS unavailable')
    root = OUT / 'm4'
    root.mkdir(parents=True, exist_ok=True)
    lock = root / 'RUNNING.lock'
    if lock.exists():
        raise RunError(f'{lock} exists; inspect before removing')
    with open(lock, 'x') as f:
        f.write(json.dumps({'pid': os.getpid(), 'utc': utc()}))
    try:
        tr, va = partitions()
        st = target_standardiser(tr)
        if st != m4['standardiser']:
            raise RunError('standardiser differs from the frozen value')
        t0 = time.perf_counter()
        data = build_data(tr, va, st)
        print(f'data ready {time.perf_counter() - t0:.1f}s; standardiser {st}', flush=True)
        gpath = root / 'global_start.json'
        if not gpath.exists():
            gpath.write_text(json.dumps({'global_start_posix': time.time(), 'utc': utc()}))
        gstart = json.loads(gpath.read_text())['global_start_posix']
        rec_max_mb = torch.mps.recommended_max_memory() / 2 ** 20 if a.device == 'mps' else None
        with target_hooks() as et:
            for i, item in enumerate(RUN_ORDER):
                rid = run_name(item['lr'], item['seed'])
                rdir = root / rid
                if (rdir / 'run_manifest.json').exists():
                    print(f'{rid}: completed, skipping', flush=True)
                    continue
                resuming = (rdir / 'recovery' / 'current.pt').exists()
                if resuming and not a.resume:
                    raise RunError(f'{rid} has an interrupted state; rerun with --resume')
                if rdir.exists() and any(rdir.iterdir()) and not resuming:
                    raise RunError(f'{rid} has partial output without a recovery checkpoint; stop and report')
                init = []
                spec = et.RunSpec(run_id=rid, lr=item['lr'], seed=item['seed'], epochs=EPOCHS, effective_batch=16,
                                  micro_batch=1, recovery_every_steps=m4['recovery_every_steps'], val_micro_batch=8,
                                  chunk_budget=510, min_free_gib=m4['min_free_gib'])
                ctrl = et.RunControl(global_start=gstart, budget_hours=m4['budget_hours'], contingency=0.25,
                                     runs_remaining_after=len(RUN_ORDER) - i - 1, memory_limit_mb=rec_max_mb)
                print(f'=== {rid} ({i + 1}/6) start {utc()} resume={resuming}', flush=True)
                man = et.train_run(spec, data, make_factory(a.device, init), rdir, a.device, ctrl,
                                   log=lambda m: print(m, flush=True), resume=resuming,
                                   extra_manifest={'run002_run_id': RUN_ID, 'standardiser': st,
                                                   'trained_on': 'ellipse_train', 'output_scale': 'ellipse_native_1_5',
                                                   'initialisation': init,
                                                   'train_partition': cfg['partitions']['train'],
                                                   'validation_partition': cfg['partitions']['validation'],
                                                   'run_config_sha256': sha256_file(OUT / 'run_config.json')})
                print(f'=== {rid} completed {utc()} best(historical exact rule) {man["best_epoch"]}', flush=True)
    finally:
        lock.unlink(missing_ok=True)


def cmd_m4_select(a):
    import torch
    cfg = frozen()
    root = OUT / 'm4'
    historical_import()
    from encoder001_model import EssayRegressor, from_z, load_pretrained_encoder, predict_z
    from encoder001_pilot import device_sync
    import pandas as pd
    tr, va = partitions()
    st = cfg['m4']['standardiser']
    data = build_data(tr, va, st)
    runs, per_run = {}, {}
    for item in RUN_ORDER:
        rid = run_name(item['lr'], item['seed'])
        mp = root / rid / 'run_manifest.json'
        if not mp.exists():
            runs.setdefault(item['lr'], {})[item['seed']] = {'status': 'missing'}
            continue
        man = json.loads(mp.read_text())
        eps = [json.loads((root / rid / 'metrics' / f'epoch_{e}_validation_metrics.json').read_text()) for e in range(1, EPOCHS + 1)]
        sel = select_epoch_a3([{'epoch': e['epoch'], 'qwk': e['qwk'], 'mae': e['mae']} for e in eps])
        e = eps[sel['epoch'] - 1]
        wfile = root / rid / 'epoch_weights' / f'epoch_{sel["epoch"]}.pt'
        if sha256_file(wfile) != e['epoch_weights']['sha256']:
            raise RunError(f'{rid}: selected epoch weights changed since validation')
        model = EssayRegressor(load_pretrained_encoder(MODEL_DIR, device='cpu', dtype=torch.float32))
        model.load_state_dict(torch.load(wfile, map_location='cpu', weights_only=True))
        model.to(a.device)
        z, _ = predict_z(model, data.val_ids, 8, a.device, 510, device_sync(a.device))
        raw = from_z(z, st['mean'], st['std'])
        saved = pd.read_csv(root / rid / 'predictions' / f'epoch_{sel["epoch"]}_validation_predictions.csv')
        if saved['text_id_kaggle'].tolist() != va.ids:
            raise RunError(f'{rid}: saved prediction ids differ')
        diff = float(np.abs(raw - saved['prediction_raw'].to_numpy()).max())
        cat_equal = bool((E.prediction_categories(raw) == saved['prediction_category'].to_numpy()).all())
        del model
        runs.setdefault(item['lr'], {})[item['seed']] = {'status': 'ok', 'qwk': e['qwk'], 'mae': e['mae']}
        per_run[rid] = {'lr': item['lr'], 'seed': item['seed'], 'epoch_selection_a3': sel,
                        'historical_exact_rule_best_epoch': man['best_epoch']['epoch'],
                        'selected_epoch_metrics': {k: e[k] for k in ('qwk', 'mae', 'rmse', 'spearman')},
                        'all_epochs': [{k: x[k] for k in ('epoch', 'qwk', 'mae', 'rmse', 'spearman')} for x in eps],
                        'weights_file': str(wfile.relative_to(ROOT)), 'weights_sha256': e['epoch_weights']['sha256'],
                        'reload_validation_max_abs_diff': diff, 'reload_categories_identical': cat_equal,
                        'wall_seconds': man['wall_seconds'], 'initialisation': man['initialisation'],
                        'resume_events': man['resume_events']}
        if diff > 1e-4:
            raise RunError(f'{rid}: reload predictions differ by {diff}')
    lrsel = select_lr_a3(runs)
    out = {'run_id': RUN_ID, 'runs': per_run, 'learning_rate_selection': lrsel, 'standardiser': st,
           'note': 'ELLIPSE validation selection; not test performance; no ensemble; no best-seed substitution'}
    if lrsel['decision'] == 'SELECTED':
        lr = lrsel['selected_learning_rate']
        sel_runs = [per_run[run_name(lr, s)] for s in SEEDS]
        out['mean_seed_metrics'] = {k: float(np.mean([r['selected_epoch_metrics'][k] for r in sel_runs]))
                                    for k in ('qwk', 'mae', 'rmse', 'spearman')}
    write_new(OUT / 'm4_selection.json', out)
    print(json.dumps({'lr_selection': lrsel, 'mean': out.get('mean_seed_metrics'),
                      'runs': {k: (v['epoch_selection_a3']['epoch'], v['historical_exact_rule_best_epoch'],
                                   round(v['selected_epoch_metrics']['qwk'], 6), v['reload_validation_max_abs_diff'])
                               for k, v in per_run.items()}}, indent=1, default=_json_default))


def cmd_select(_):
    """Freeze target finalist identities (M4 selected LR, three seeds; M2 selected alpha) and controls."""
    cfg = frozen()
    m2 = json.loads((OUT / 'm2/m2_alpha_search.json').read_text())
    m4 = json.loads((OUT / 'm4_selection.json').read_text())
    ctrl = json.loads((OUT / 'controls/controls.json').read_text())
    if m4['learning_rate_selection']['decision'] != 'SELECTED' or 'selected_alpha' not in m2['selection']:
        raise RunError('selection incomplete')
    a = m2['selection']['selected_alpha']
    c2 = next(c for c in m2['candidates'] if c['alpha'] == a)
    lr = m4['learning_rate_selection']['selected_learning_rate']
    fz = {'M4_target': {'learning_rate': lr, 'seeds': {f'seed{s}': {k: m4['runs'][run_name(lr, s)][k] for k in
                                                                   ('weights_file', 'weights_sha256')} |
                                                       {'epoch': m4['runs'][run_name(lr, s)]['epoch_selection_a3']['epoch']}
                                                       for s in SEEDS},
                        'standardiser': m4['standardiser'], 'initial_checkpoint': cfg['m4']['initial_checkpoint'],
                        'validation_mean_seed_metrics': m4['mean_seed_metrics']},
          'M2_target': {'alpha': a, 'model_file': f'results/dec2026/RUN-002/{RUN_ID}/m2/fitted/{c2["model_file"]}',
                        'model_sha256': c2['model_sha256'], 'vectorizer_sha256': {k: v for k, v in m2['vectorizer'].items()
                                                                                 if k.endswith(('.json', '.npy'))},
                        'validation_metrics': c2['metrics']},
          'controls': {k: {'params': v['params'], 'validation_metrics': v['metrics']} for k, v in ctrl.items()}}
    sha = write_new(OUT / 'selection.json', {'run_id': RUN_ID, 'protocol': cfg['protocol'], 'frozen_utc': utc(),
                                             'target_finalists': fz,
                                             'lineage': 'all target artifacts fitted on ELLIPSE train only from the '
                                                        'original pretrained checkpoint / target-train vocabulary; '
                                                        'source (PERSUADE) artifacts were not used',
                                             'note': 'frozen before any ELLIPSE test prediction (RUN-003 gated)'})
    print(json.dumps({'selection_sha256': sha, 'M4_lr': lr, 'M2_alpha': a}, indent=1))


def cmd_manifest(_):
    files = sorted(p for p in OUT.rglob('*') if p.is_file() and p.name != 'manifest.json')
    write_new(OUT / 'manifest.json', {str(p.relative_to(ROOT)): {'sha256': sha256_file(p), 'bytes': p.stat().st_size}
                                      for p in files})
    print(len(files), 'files')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for c in ('freeze', 'm2', 'controls', 'select', 'manifest'):
        sub.add_parser(c)
    for c in ('m4-preflight', 'm4-train', 'm4-select'):
        p = sub.add_parser(c)
        p.add_argument('--device', required=True)
        if c == 'm4-train':
            p.add_argument('--resume', action='store_true')
    a = ap.parse_args(argv)
    {'freeze': cmd_freeze, 'm2': cmd_m2, 'controls': cmd_controls, 'm4-preflight': cmd_m4_preflight,
     'm4-train': cmd_m4_train, 'm4-select': cmd_m4_select, 'select': cmd_select, 'manifest': cmd_manifest}[a.cmd](a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
