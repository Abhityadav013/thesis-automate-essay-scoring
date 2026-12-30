"""Shared helper for ENGINEERING_BUNDLE_01 (MOD-001 M1, MOD-002 M3; Ridge part also usable by DAT-002 retraining).

Declared shared module, owned serially by Claude for the bundle; covered by tests/dec2026/test_m1_*.py and
test_m3_*.py through test_bundle01_common.py. Deliberately small: hashing, the approved PERSUADE development
loader (A1.1 membership join), and a training-only StandardScaler + Ridge with exact linear decomposition and
JSON persistence (no pickle). No experiment is run by importing or calling anything here.
"""
from __future__ import annotations

import hashlib
import json
import math
import numbers
import sys
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HIST_SRC = ROOT / 'src'
ALPHA_GRID = (0.1, 1.0, 10.0, 100.0)            # spec v1.0 Models: M1/M3 alpha grid
QWK_TIE = Decimal('0.0001')                     # spec v1.0 + A3: STRICT decimal difference < 0.0001 vs top is a tie
POLICY_MANIFEST = ROOT / 'policies/CC-001_exclusion_manifest.json'


def _excluded_dev_essay():
    """A1.1: the one training essay whose text duplicates an official test essay.

    Public release: the essay ID is not distributed. It is read from the exclusion manifest that
    src/run_exclusion.py writes locally; None if that manifest is absent (development loading then fails closed).
    """
    if not POLICY_MANIFEST.is_file():
        return None
    ids = [e['essay_id_comp'] for e in json.loads(POLICY_MANIFEST.read_text(encoding='utf-8'))['entries']
           if e['partition'] == 'train']
    if len(ids) != 1:
        raise BundleError(f'expected exactly one excluded training essay in {POLICY_MANIFEST.name}, found {len(ids)}')
    return ids[0]


EXCLUDED_DEV_ESSAY = _excluded_dev_essay()
SPEC_FILES = ('docs/dec2026/EXPERIMENT_SPEC_v1.0.md', 'docs/dec2026/EXPERIMENT_SPEC_v1.0_A1.md',
              'docs/dec2026/EXPERIMENT_SPEC_v1.0_A2.md', 'docs/dec2026/EXPERIMENT_SPEC_v1.0_A3.md')


class BundleError(ValueError):
    """Fail-closed error for identity, membership or leakage violations."""


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def sha256_json(obj) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')))


def spec_hashes() -> dict:
    return {p: sha256_file(ROOT / p) for p in SPEC_FILES}


def historical_import():
    """Make the unchanged historical src/ modules importable (they use flat imports)."""
    if str(HIST_SRC) not in sys.path:
        sys.path.insert(0, str(HIST_SRC))


def check_unique_ids(ids) -> list[str]:
    ids = [str(i) for i in ids]
    if len(ids) != len(set(ids)):
        raise BundleError(f'{len(ids) - len(set(ids))} duplicated essay id(s)')
    return ids


# ------------------------------------------------------------------ PERSUADE development data (A1.1)
def load_persuade_development(split: str):
    """Approved SPLIT-001 essays for ONE development split ('train' or 'validation'), with full text.

    Reuses the unchanged historical loader (hash-checked development pool + membership, one-to-one join),
    then enforces A1.1: membership defines eligibility; the excluded duplicate essay can never appear.
    The official test set is never read here.
    """
    if split not in ('train', 'validation'):
        raise BundleError('development loader serves only train or validation')
    if EXCLUDED_DEV_ESSAY is None:
        raise BundleError('exclusion manifest missing: run src/run_exclusion.py first (see README)')
    historical_import()
    from text001 import load_text_split
    tr, va, man = load_text_split(ROOT / 'data/prepared/development_essays.csv',
                                  ROOT / 'data/splits/split_membership.csv', ROOT / 'data/splits/split_manifest.json')
    for df in (tr, va):
        check_unique_ids(df['essay_id_comp'])
        if (df['essay_id_comp'] == EXCLUDED_DEV_ESSAY).any():
            raise BundleError(f'excluded essay {EXCLUDED_DEV_ESSAY} present in development data')
    if set(tr['essay_id_comp']) & set(va['essay_id_comp']):
        raise BundleError('train/validation overlap')
    df = tr if split == 'train' else va
    return df[['essay_id_comp', 'full_text', 'true_score', 'prompt_name']].reset_index(drop=True)


# ------------------------------------------------------------------ training-only scaler + Ridge
@dataclass
class LinearModel:
    """Fitted StandardScaler + Ridge in plain arrays. prediction = intercept + sum_j coef[j] * (x_j - mean[j]) / scale[j]."""
    feature_names: list
    alpha: float
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    meta: dict = field(default_factory=dict)

    # raw-feature-space form: prediction = raw_intercept + sum_j raw_coef[j] * x_j
    @property
    def raw_coef(self):
        return self.coef / self.scale

    @property
    def raw_intercept(self):
        return float(self.intercept - np.sum(self.coef * self.mean / self.scale))

    def predict(self, X) -> np.ndarray:
        X = _check_X(X, len(self.feature_names))
        return self.intercept + ((X - self.mean) / self.scale) @ self.coef

    def decompose(self, X) -> dict:
        """Exact additive decomposition, standardised and raw forms; both reconstruct predict()."""
        X = _check_X(X, len(self.feature_names))
        std_contrib = ((X - self.mean) / self.scale) * self.coef
        raw_contrib = X * self.raw_coef
        return {'intercept': self.intercept, 'standardised_contributions': std_contrib,
                'raw_intercept': self.raw_intercept, 'raw_contributions': raw_contrib,
                'prediction': self.intercept + std_contrib.sum(axis=1)}

    def to_json(self) -> dict:
        return {'format': 'bundle01-linear-v1', 'feature_names': list(self.feature_names), 'alpha': self.alpha,
                'scaler_mean': self.mean.tolist(), 'scaler_scale': self.scale.tolist(), 'coef': self.coef.tolist(),
                'intercept': self.intercept, 'meta': self.meta}

    @classmethod
    def from_json(cls, d: dict) -> 'LinearModel':
        if d.get('format') != 'bundle01-linear-v1':
            raise BundleError('unknown model format')
        return cls(list(d['feature_names']), float(d['alpha']), np.asarray(d['scaler_mean'], float),
                   np.asarray(d['scaler_scale'], float), np.asarray(d['coef'], float), float(d['intercept']), d['meta'])

    def save(self, path) -> str:
        """Immutable JSON (exact float round-trip via repr); refuses to overwrite. Returns SHA256."""
        with open(path, 'x', encoding='utf-8') as f:
            json.dump(self.to_json(), f, indent=1)
        return sha256_file(path)

    @classmethod
    def load(cls, path, expected_sha256: str | None = None) -> 'LinearModel':
        if expected_sha256 is not None and sha256_file(path) != expected_sha256:
            raise BundleError(f'{path}: model file hash mismatch')
        return cls.from_json(json.loads(Path(path).read_text(encoding='utf-8')))


def _check_X(X, n_features) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != n_features:
        raise BundleError(f'feature matrix must be 2-D with {n_features} columns, got {X.shape}')
    if not np.isfinite(X).all():
        raise BundleError('non-finite feature value')
    return X


def fit_linear(X_train, y_train, alpha: float, feature_names, partition: str, train_ids, meta=None) -> LinearModel:
    """Fit StandardScaler and Ridge on TRAINING rows only (partition must be 'train'); deterministic Cholesky solver.

    StandardScaler uses population SD; constant columns get scale 1 (sklearn convention) and are recorded.
    """
    if partition != 'train':
        raise BundleError(f'scaler/Ridge may be fitted only on the training partition, not {partition!r}')
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    ids = check_unique_ids(train_ids)
    X = _check_X(X_train, len(feature_names))
    y = np.asarray(y_train, dtype=np.float64)
    if len(ids) != X.shape[0] or y.shape != (X.shape[0],) or not np.isfinite(y).all():
        raise BundleError('training ids, features and targets are misaligned or non-finite')
    if alpha not in ALPHA_GRID and not (meta or {}).get('synthetic_test'):
        raise BundleError(f'alpha {alpha} outside the prespecified grid {ALPHA_GRID}')
    scaler = StandardScaler().fit(X)
    ridge = Ridge(alpha=alpha, fit_intercept=True, solver='cholesky').fit(scaler.transform(X), y)
    m = dict(meta or {})
    m.update({'n_train': int(X.shape[0]), 'train_ids_sha256': sha256_json(sorted(ids)), 'solver': 'cholesky',
              'constant_columns': [feature_names[j] for j in np.flatnonzero(scaler.var_ == 0)],
              'sklearn_StandardScaler_ddof': 0})
    return LinearModel(list(feature_names), float(alpha), scaler.mean_.astype(np.float64),
                       scaler.scale_.astype(np.float64), ridge.coef_.astype(np.float64), float(ridge.intercept_), m)


def _finite_metric(value, what) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise BundleError(f'{what} must be a finite real number, got {value!r}')
    return float(value)


def qwk_ties_with_top(qwks) -> list[bool]:
    """A3: tie flags against the TOP QWK using Decimal(str(value)) at local precision 50.

    A candidate ties iff top - candidate < Decimal('0.0001') (strict; equality at 0.0001 is not a tie).
    No rounding of metrics or differences; every candidate is compared with the top (no chained ties);
    the result does not depend on input order. Shared by alpha selection and later approach/finalist selection.
    """
    vals = [_finite_metric(q, 'QWK') for q in qwks]
    if not vals:
        raise BundleError('no QWK values')
    with localcontext() as ctx:
        ctx.prec = 50
        dec = [Decimal(str(v)) for v in vals]
        top = max(dec)
        return [(top - d) < QWK_TIE for d in dec]


def select_with_qwk_ties(records: list[dict], tie_break) -> dict:
    """Highest-QWK selection under A3 ties, then ``tie_break(record)`` ascending among tied records only.

    Callers supply the protocol's remaining tie breakers (within model: (mae, alpha); between approaches:
    (mae, measured inference time, model id)). Their numeric fields must be validated by the caller or here.
    """
    if not records:
        raise BundleError('no candidate records')
    flags = qwk_ties_with_top([r['qwk'] for r in records])
    tied = [r for r, f in zip(records, flags) if f]
    return {'best': min(tied, key=tie_break), 'tied': tied, 'top_qwk': max(float(r['qwk']) for r in records)}


def select_alpha(records: list[dict]) -> dict:
    """Within-model selection (spec v1.0 + A3): max validation QWK; strict Decimal ties vs the top;
    then lower MAE; then smaller alpha. Records need keys alpha, qwk, mae (computed by the caller, e.g. RUN-001)."""
    for r in records:
        _finite_metric(r['mae'], f'MAE for alpha {r.get("alpha")}')
        _finite_metric(r['alpha'], 'alpha')
    sel = select_with_qwk_ties(records, lambda r: (float(r['mae']), float(r['alpha'])))
    return {'selected_alpha': sel['best']['alpha'], 'top_qwk': sel['top_qwk'],
            'tied_alphas': [r['alpha'] for r in sel['tied']],
            'rule': 'max QWK; Decimal(str(QWK)) top - candidate < 0.0001 (prec 50, strict, vs top) are ties; '
                    'then lower MAE; then smaller alpha (A3)'}


# ------------------------------------------------------------------ feature/embedding cache identity
def write_matrix_cache(path_stem, ids, texts, X, columns, identity: dict) -> dict:
    """Immutable .npz + .json pair. Identity binds the matrix to code/config/model hashes and every essay's text."""
    ids = check_unique_ids(ids)
    X = np.asarray(X, dtype=np.float64 if identity.get('dtype') != 'float32' else np.float32)
    if X.shape != (len(ids), len(columns)) or len(texts) != len(ids):
        raise BundleError('cache rows/columns misaligned')
    stem = Path(path_stem)
    meta = {'identity': identity, 'identity_sha256': sha256_json(identity), 'columns': list(columns),
            'ids': ids, 'text_sha256': [sha256_text(t) for t in texts], 'shape': list(X.shape)}
    with open(stem.with_suffix('.npz'), 'xb') as f:
        np.savez(f, X=X)
    meta['npz_sha256'] = sha256_file(stem.with_suffix('.npz'))
    with open(stem.with_suffix('.json'), 'x', encoding='utf-8') as f:
        json.dump(meta, f)
    return meta


def read_matrix_cache(path_stem, expected_identity: dict, ids, texts):
    """Load only if identity, ids (order), every text hash and the matrix bytes match; otherwise BundleError."""
    stem = Path(path_stem)
    meta = json.loads(stem.with_suffix('.json').read_text(encoding='utf-8'))
    if meta['identity_sha256'] != sha256_json(expected_identity) or meta['identity'] != expected_identity:
        raise BundleError('cache identity mismatch (code/config/model/device differs)')
    if sha256_file(stem.with_suffix('.npz')) != meta['npz_sha256']:
        raise BundleError('cache matrix bytes changed')
    if meta['ids'] != check_unique_ids(ids):
        raise BundleError('cache ids/order differ from the requested essays')
    if meta['text_sha256'] != [sha256_text(t) for t in texts]:
        raise BundleError('cache text hashes differ from the supplied essay texts')
    with np.load(stem.with_suffix('.npz')) as z:
        X = z['X']
    if list(X.shape) != meta['shape']:
        raise BundleError('cache shape mismatch')
    return X, meta


# ------------------------------------------------------------------ engineering round-trip on a real pilot cache
def ridge_roundtrip(cache_stem, out_dir, alpha=1.0) -> dict:
    """Training-only engineering check on a real pilot cache: fit, save, reload, compare, decompose.

    The cache must hold approved PERSUADE TRAIN essays (identity split == 'train'); fitted on those rows only.
    No validation data, metric or model selection is involved; the result is not a performance estimate.
    """
    stem = Path(cache_stem)
    meta = json.loads(stem.with_suffix('.json').read_text())
    if meta['identity'].get('split') != 'train':
        raise BundleError('round-trip only on a training-split pilot cache')
    tr = load_persuade_development('train').set_index('essay_id_comp').loc[meta['ids']]
    X, _ = read_matrix_cache(stem, meta['identity'], meta['ids'], tr['full_text'].tolist())
    y = tr['true_score'].to_numpy(dtype=float)
    m = fit_linear(X, y, alpha, meta['columns'], 'train', meta['ids'], meta={'cache_identity_sha256': meta['identity_sha256']})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sha = m.save(out / 'pilot_model.json')
    back = LinearModel.load(out / 'pilot_model.json', sha)
    d = back.decompose(X)
    return {'cache': str(stem), 'rows': int(X.shape[0]), 'columns': int(X.shape[1]), 'alpha': alpha, 'model_sha256': sha,
            'save_load_bitwise_equal': bool(np.array_equal(back.predict(X), m.predict(X))),
            'max_abs_standardised_reconstruction_error': float(np.abs(d['intercept'] + d['standardised_contributions'].sum(1) - m.predict(X)).max()),
            'max_abs_raw_reconstruction_error': float(np.abs(d['raw_intercept'] + d['raw_contributions'].sum(1) - m.predict(X)).max()),
            'constant_columns': m.meta['constant_columns'], 'note': 'engineering check on training rows only; not a performance estimate'}


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['ridge-roundtrip'])
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    print(json.dumps(ridge_roundtrip(a.cache, a.out), indent=1))
