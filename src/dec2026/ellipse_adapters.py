"""DAT-002: ELLIPSE native-target adapters, metrics, controls and transfer/retraining separation (spec v1.0 + A1).

* Frozen partitions only (hash-checked against the COL-001-accepted manifest and membership file).
* Predictive inputs are ONLY (text_id_kaggle, full_text). Traits, demographics, task/prompt and the released
  precomputed linguistic columns are never returned as inputs; traits are exposed separately for E6 analysis.
* Raw label strings are validated EXACTLY (A1.3) before float conversion, then mapped to the 9 native categories.
* Two evaluation modes that cannot be confused:
    direct_transfer  - source (PERSUADE-trained, 1-6 scale) model on ELLIPSE: Spearman only; QWK/MAE/RMSE refused.
    target_retrained - ELLIPSE-train-fitted model: 9-category QWK, clipped MAE/RMSE, Spearman.
* Controls (training mean, log1p word-count OLS) fit on ELLIPSE train only.
No model is trained or evaluated by importing this module; test partition access needs an explicit flag.
"""
from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

import numpy as np

from .bundle01_common import ROOT, BundleError, check_unique_ids, sha256_file, sha256_text
from .foundations import ellipse_human_category, ellipse_prediction_category, validate_human_score

DATA = ROOT / 'data/dec2026'
MANIFEST = ROOT / 'reports/dec2026/data_audit_manifest.json'
RESULTS_ROOT = ROOT / 'results/dec2026/ellipse'
PARTITIONS = ('train', 'validation', 'test')
TARGET = 'Overall'
TRAITS = ('Cohesion', 'Syntax', 'Vocabulary', 'Phraseology', 'Grammar', 'Conventions')
INPUT_COLUMNS = ('text_id_kaggle', 'full_text')
NON_INPUT_COLUMNS = ('gender', 'grade', 'race_ethnicity', 'num_words', 'num_words2', 'num_words3', 'num_sent', 'num_para',
                     'num_word_div_para', 'MTLD', 'TTR', 'Type', 'Token', 'task', 'SES', 'prompt', 'set', TARGET) + TRAITS
N_CATEGORIES = 9
# Exact native label strings: 1..5 on the half-point grid, plain decimal, optional trailing zeros, nothing else.
LABEL_RE = re.compile(r'(?:[1-4](?:\.(?:0+|50*))?|5(?:\.0+)?)')
MODES = ('direct_transfer', 'target_retrained')


class EllipseError(BundleError):
    pass


# ------------------------------------------------------------------ labels
def parse_native_label(raw) -> float:
    """A1.3: exact string validation BEFORE float conversion; precision-rounded off-grid strings are rejected."""
    if not isinstance(raw, str):
        raise EllipseError(f'label must be the original string, got {type(raw).__name__}')
    if not LABEL_RE.fullmatch(raw):
        raise EllipseError(f'label {raw!r} is not an exact native half-point string in [1, 5]')
    x = float(raw)
    if Decimal(x) != Decimal(raw):          # exact binary value must equal the decimal string
        raise EllipseError(f'label {raw!r} does not convert exactly')
    return validate_human_score(x)


def native_label_category(raw) -> int:
    return ellipse_human_category(parse_native_label(raw))


def prediction_categories(raw_predictions) -> np.ndarray:
    """Clip to [1,5], round half up to .5, encode 0..8 (foundations.ellipse_prediction_category)."""
    return np.array([ellipse_prediction_category(x) for x in check_predictions(raw_predictions)], dtype=int)


def check_predictions(raw) -> np.ndarray:
    try:
        a = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise EllipseError(f'non-numeric predictions: {exc}') from exc
    if a.ndim != 1 or not np.isfinite(a).all():
        raise EllipseError('predictions must be a finite 1-D array; nothing is dropped')
    return a


# ------------------------------------------------------------------ partitions
@dataclass
class Partition:
    name: str
    ids: list
    texts: list
    prompts: list
    overall: np.ndarray                     # validated native floats
    overall_category: np.ndarray            # 0..8
    traits: dict = field(repr=False)        # analysis only (E6), never model inputs
    file_sha256: str = ''

    def model_inputs(self):
        """The only predictive inputs: ids and complete original essay texts."""
        return list(self.ids), list(self.texts)

    def word_counts(self) -> np.ndarray:
        """Whitespace word count, the historical control definition (len(text.split()))."""
        return np.array([len(t.split()) for t in self.texts], dtype=float)


def load_partition(name: str, allow_test: bool = False) -> Partition:
    if name not in PARTITIONS:
        raise EllipseError(f'unknown partition {name!r}')
    if name == 'test' and not allow_test:
        raise EllipseError('test partition requires allow_test=True (authorised evaluation tasks only)')
    path = DATA / f'ellipse_{name}.csv'
    manifest = json.loads(MANIFEST.read_text())
    sha = sha256_file(path)
    if sha != manifest['artifacts_sha256'][f'data/dec2026/ellipse_{name}.csv']:
        raise EllipseError(f'{path} differs from the frozen manifest hash')
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    expected_cols = set(INPUT_COLUMNS) | set(NON_INPUT_COLUMNS)
    if set(rows[0]) != expected_cols:
        raise EllipseError(f'unexpected columns: {sorted(set(rows[0]) ^ expected_cols)}')
    member = [m for m in json.loads((DATA / 'ellipse_membership.json').read_text()) if m['split'] == name]
    if [m['id'] for m in member] != [r['text_id_kaggle'] for r in rows] or \
            any(m['text_sha256'] != sha256_text(r['full_text']) or m['prompt'] != r['prompt'] for m, r in zip(member, rows)):
        raise EllipseError('partition rows differ from frozen membership (ids, order, prompts or text hashes)')
    ids = check_unique_ids(r['text_id_kaggle'] for r in rows)
    return Partition(name, ids, [r['full_text'] for r in rows], [r['prompt'] for r in rows],
                     np.array([parse_native_label(r[TARGET]) for r in rows]),
                     np.array([native_label_category(r[TARGET]) for r in rows]),
                     {t: np.array([parse_native_label(r[t]) for r in rows]) for t in TRAITS}, sha)


def align_predictions(partition: Partition, pred_ids, raw) -> np.ndarray:
    """Predictions reordered to the partition order; must cover every essay exactly once, finite."""
    pred_ids = check_unique_ids(pred_ids)
    raw = check_predictions(raw)
    if len(pred_ids) != len(raw):
        raise EllipseError('prediction ids and values differ in length')
    if set(pred_ids) != set(partition.ids):
        raise EllipseError(f'predictions cover {len(set(pred_ids) & set(partition.ids))}/{len(partition.ids)} essays '
                           f'with {len(set(pred_ids) - set(partition.ids))} unexpected id(s)')
    pos = {i: k for k, i in enumerate(pred_ids)}
    return raw[[pos[i] for i in partition.ids]]


# ------------------------------------------------------------------ metrics (independent of src/evaluation.py)
def undefined(reason, n):
    return {'value': None, 'defined': False, 'reason': reason, 'n': int(n)}


def _native_categories(values, side) -> np.ndarray:
    """Validate ORIGINAL values before integer conversion: 1-D, numeric (not bool/object), finite, exactly
    integral and in 0..8. Integer-valued floats (e.g. 3.0) are accepted; 2.9 or -0.1 are rejected, never truncated."""
    a = np.asarray(values)
    if a.ndim != 1:
        raise EllipseError(f'{side} categories must be 1-D')
    if a.size == 0:
        return a.astype(int)
    if a.dtype == bool or not np.issubdtype(a.dtype, np.number) or np.issubdtype(a.dtype, np.complexfloating):
        raise EllipseError(f'{side} categories must be real numbers, got dtype {a.dtype}')
    f = a.astype(float)
    if not np.isfinite(f).all():
        raise EllipseError(f'{side} categories contain NaN or infinite values')
    if (f != np.floor(f)).any():
        raise EllipseError(f'{side} categories must be exact integers (fractional values are rejected, not truncated)')
    if ((f < 0) | (f > N_CATEGORIES - 1)).any():
        raise EllipseError(f'{side} categories must lie in 0..8')
    return f.astype(int)


def qwk_native(true_cat, pred_cat) -> dict:
    """Quadratic weighted kappa over ALL nine native categories (0..8), absent categories included."""
    if np.shape(true_cat) != np.shape(pred_cat):
        raise EllipseError('true/predicted categories misaligned (different shapes)')
    t, p = _native_categories(true_cat, 'true'), _native_categories(pred_cat, 'predicted')
    if t.size == 0:
        return undefined('no essays', 0)
    K = N_CATEGORIES
    O = np.zeros((K, K))
    np.add.at(O, (t, p), 1)
    i = np.arange(K)
    W = (i[:, None] - i[None, :]) ** 2 / (K - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / t.size
    den = float((W * E).sum())
    if den == 0:
        return undefined('expected weighted disagreement is zero: every true and predicted category is one and the same '
                         'category (a constant vector on only one side does not by itself make QWK undefined)', t.size)
    return {'value': 1.0 - float((W * O).sum()) / den, 'defined': True, 'reason': None, 'n': int(t.size)}


def clipped_errors(true_scores, raw) -> dict:
    y, c = np.asarray(true_scores, float), np.clip(check_predictions(raw), 1.0, 5.0)
    if y.shape != c.shape:
        raise EllipseError('true/predicted misaligned')
    if y.size == 0:
        return {'mae': undefined('no essays', 0), 'rmse': undefined('no essays', 0)}
    d = c - y
    return {'mae': {'value': float(np.abs(d).mean()), 'defined': True, 'reason': None, 'n': int(y.size)},
            'rmse': {'value': float(math.sqrt((d ** 2).mean())), 'defined': True, 'reason': None, 'n': int(y.size)}}


def spearman(true_scores, raw) -> dict:
    """Spearman rank correlation on RAW (unclipped) predictions; undefined for n<2 or a constant vector."""
    from scipy.stats import spearmanr
    y, r = np.asarray(true_scores, float), check_predictions(raw)
    if y.shape != r.shape:
        raise EllipseError('true/predicted misaligned')
    if y.size < 2:
        return undefined('fewer than 2 essays', y.size)
    if np.ptp(y) == 0 or np.ptp(r) == 0:
        return undefined('constant human scores or constant predictions', y.size)
    return {'value': float(spearmanr(y, r).statistic), 'defined': True, 'reason': None, 'n': int(y.size)}


# ------------------------------------------------------------------ modes and identities
@dataclass(frozen=True)
class ModelIdentity:
    model_id: str
    trained_on: str          # 'persuade_train' (source) or 'ellipse_train' (target retraining / controls)
    output_scale: str        # 'persuade_1_6' or 'ellipse_native_1_5'
    artifact_sha256: str


REQUIRED = {'direct_transfer': ('persuade_train', 'persuade_1_6'), 'target_retrained': ('ellipse_train', 'ellipse_native_1_5')}


def check_mode(identity: ModelIdentity, mode: str):
    if mode not in MODES:
        raise EllipseError(f'unknown mode {mode!r}')
    if (identity.trained_on, identity.output_scale) != REQUIRED[mode]:
        raise EllipseError(f'{mode} requires a model trained on {REQUIRED[mode][0]} with {REQUIRED[mode][1]} outputs; '
                           f'got {identity.trained_on}/{identity.output_scale} (no silent scale mapping)')


def metrics_for(mode, y, y_cat, raw) -> dict:
    if mode == 'direct_transfer':
        return {'spearman': spearman(y, raw)}
    return {'qwk_native9': qwk_native(y_cat, prediction_categories(raw)), **clipped_errors(y, raw),
            'spearman': spearman(y, raw)}


def evaluate(partition: Partition, identity: ModelIdentity, pred_ids, raw, mode: str) -> dict:
    """Overall + promptwise metrics for one model on one partition in one mode. Undefined cases are counted."""
    check_mode(identity, mode)
    if partition.name == 'train':
        raise EllipseError('evaluation on the fitting partition is not an evaluation')
    r = align_predictions(partition, pred_ids, raw)
    overall = metrics_for(mode, partition.overall, partition.overall_category, r)
    prompts = np.array(partition.prompts)
    per_prompt = {}
    for p in sorted(set(partition.prompts)):
        m = prompts == p
        per_prompt[p] = {'n': int(m.sum()), **metrics_for(mode, partition.overall[m], partition.overall_category[m], r[m])}
    macro = {}
    for k in overall:
        vals = [v[k]['value'] for v in per_prompt.values() if v[k]['defined']]
        macro[k] = {'mean_over_defined_prompts': float(np.mean(vals)) if vals else None, 'defined_prompts': len(vals),
                    'undefined_prompts': len(per_prompt) - len(vals)}
    return {'mode': mode, 'model': identity.__dict__, 'partition': partition.name, 'partition_sha256': partition.file_sha256,
            'n': len(r), 'metrics': overall, 'promptwise': per_prompt, 'prompt_macro': macro,
            'prediction_sha256': sha256_text(json.dumps([[i, float(x)] for i, x in zip(partition.ids, r)]))}


def output_path(identity: ModelIdentity, mode: str, partition: str) -> Path:
    """Separate trees per mode and model identity; source and target models never share a directory."""
    check_mode(identity, mode)
    return RESULTS_ROOT / mode / identity.trained_on / identity.model_id / partition


def write_result(result: dict, identity: ModelIdentity) -> Path:
    out = output_path(identity, result['mode'], result['partition'])
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'metrics.json'
    with open(path, 'x', encoding='utf-8') as f:
        json.dump(result, f, indent=1)
    return path


# ------------------------------------------------------------------ target-train-only fitting helpers
def training_target(partition: Partition) -> np.ndarray:
    """Overall as Ridge/control target; only the ELLIPSE training partition may supply fitting targets."""
    if partition.name != 'train':
        raise EllipseError('fitting targets come from the ELLIPSE training partition only')
    return partition.overall.copy()


def fit_mean_control(train: Partition) -> dict:
    y = training_target(train)
    return {'type': 'ellipse_training_mean', 'mean': float(y.mean()), 'n_train': int(y.size),
            'train_ids_sha256': sha256_text(json.dumps(sorted(train.ids)))}


def fit_length_control(train: Partition) -> dict:
    """OLS with intercept on log1p(whitespace word count), fitted on ELLIPSE train only (historical control form)."""
    y = training_target(train)
    x = np.log1p(train.word_counts())
    if np.ptp(x) == 0:
        raise EllipseError('length feature constant in training data')
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return {'type': 'ellipse_length_ols', 'intercept': float(coef[0]), 'slope_per_log1p_word': float(coef[1]),
            'n_train': int(y.size), 'train_ids_sha256': sha256_text(json.dumps(sorted(train.ids)))}


def predict_control(params: dict, texts) -> np.ndarray:
    if params['type'] == 'ellipse_training_mean':
        return np.full(len(texts), params['mean'])
    if params['type'] == 'ellipse_length_ols':
        return params['intercept'] + params['slope_per_log1p_word'] * np.log1p([len(t.split()) for t in texts])
    raise EllipseError('unknown control type')


def control_identity(params: dict) -> ModelIdentity:
    return ModelIdentity(f'CTRL-{params["type"]}', 'ellipse_train', 'ellipse_native_1_5', sha256_text(json.dumps(params, sort_keys=True)))
