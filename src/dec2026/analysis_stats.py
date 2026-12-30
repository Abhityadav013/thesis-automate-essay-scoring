"""ANA-001 reusable statistical functions (preflight; no data files are read here, callers pass arrays).

Conventions (frozen in configs/dec2026/ana001_preflight_config.json, awaiting Codex confirmation):
* Resampling: paired cluster bootstrap. A cluster (essay / duplicate group) is drawn with all of its rows (every element, every
  model, every seed). Draws are generated ONCE per cluster universe from numpy Generator(PCG64(seed)) and reused for every model,
  mode and seed (paired). Stratified draws: strata in sorted key order; inside a stratum, clusters in sorted ID order; for each
  stratum s one call rng.integers(0, n_s, size=(B, n_s)). A stratum is resampled to its own size. Singleton strata are kept
  (they contribute their only cluster to every replicate) and are counted.
* A cluster drawn k times contributes k copies of all its rows (treated as k sampled clusters, never de-duplicated).
* Replicate statistics that are undefined are NaN; they are counted and excluded from that endpoint's percentiles. No
  replacement draws are made. An interval is reported only if valid replicates >= min_valid_fraction * B.
* Intervals: two-sided percentile, numpy.percentile linear interpolation, tails (1-level)/2.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

LEVELS = {'rq1_planned_3': 1 - 0.05 / 3, 'finalists_2': 1 - 0.05 / 2, 'exploratory': 0.95}


class StatsError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------------- input validation
# Invalid INPUTS raise StatsError (never ranked, cast, rounded, broadcast or turned into an 'undefined' replicate).
# NaN remains a legitimate OUTPUT of a mathematically undefined statistic (constant variable, absent class, too few rows,
# non-estimable contrast) and is counted by the bootstrap accounting.
def _num(x, name: str) -> np.ndarray:
    """Original array -> 1-D finite real float array. Rejects bool, object/str, complex, NaN/inf and non-1-D input."""
    a = np.asarray(x)
    if a.ndim != 1:
        raise StatsError(f'{name}: must be 1-D, got shape {a.shape}')
    if a.size and (a.dtype == bool or not np.issubdtype(a.dtype, np.number) or np.issubdtype(a.dtype, np.complexfloating)):
        raise StatsError(f'{name}: must be real numeric, got dtype {a.dtype}')
    f = a.astype(float)
    if not np.isfinite(f).all():
        raise StatsError(f'{name}: contains NaN or infinite values')
    return f


def _same_length(**arrays):
    lens = {k: len(v) for k, v in arrays.items()}
    if len(set(lens.values())) > 1:
        raise StatsError(f'length mismatch: {lens}')


def _binary(y, name: str) -> np.ndarray:
    """Binary labels: bool, or real numeric exactly 0/1. Anything else (2, 0.5, strings, NaN) raises; no bool coercion."""
    a = np.asarray(y)
    if a.ndim != 1:
        raise StatsError(f'{name}: must be 1-D, got shape {a.shape}')
    if a.dtype == bool:
        return a
    f = _num(a, name)
    if not np.isin(f, (0.0, 1.0)).all():
        raise StatsError(f'{name}: binary labels must be exactly 0/1 or bool')
    return f == 1.0


def _integral_in_range(x, name: str, lo: int, hi: int) -> np.ndarray:
    """Exact integers (integral floats allowed) in [lo, hi], validated before any cast."""
    f = _num(x, name)
    if (f != np.floor(f)).any():
        raise StatsError(f'{name}: values must be exact integers')
    if f.size and (f.min() < lo or f.max() > hi):
        raise StatsError(f'{name}: values must lie in {lo}..{hi}')
    return f.astype(int)


# --------------------------------------------------------------------------------------------------------------- resampling
@dataclass
class ClusterDesign:
    cluster_ids: list          # sorted unique cluster ids (within stratum order, see draws)
    strata: list               # stratum key per cluster (aligned with cluster_ids)
    members: list              # list of np.ndarray row indices per cluster
    order: list                # list of (stratum_key, np.ndarray cluster positions) in sorted stratum order

    @property
    def n_clusters(self):
        return len(self.cluster_ids)


def make_design(row_cluster, cluster_stratum: dict | None = None) -> ClusterDesign:
    """row_cluster: cluster id per row. cluster_stratum: cluster id -> stratum key (None = one stratum).
    Every cluster present in rows must have exactly one stratum; strata of absent clusters are ignored."""
    row_cluster = [str(c) for c in row_cluster]
    if not row_cluster:
        raise StatsError('no rows')
    ids = sorted(set(row_cluster))
    if cluster_stratum is None:
        st = {c: '_all' for c in ids}
    else:
        missing = [c for c in ids if c not in cluster_stratum]
        if missing:
            raise StatsError(f'{len(missing)} clusters lack a stratum, e.g. {missing[:3]}')
        st = {c: str(cluster_stratum[c]) for c in ids}
    keys = sorted(set(st.values()))
    ordered = [c for k in keys for c in ids if st[c] == k]          # stratum-major, sorted ids inside
    pos = {c: i for i, c in enumerate(ordered)}
    mem = [[] for _ in ordered]
    for r, c in enumerate(row_cluster):
        mem[pos[c]].append(r)
    order, start = [], 0
    for k in keys:
        n = sum(1 for c in ordered if st[c] == k)
        order.append((k, np.arange(start, start + n)))
        start += n
    return ClusterDesign(ordered, [st[c] for c in ordered], [np.array(m, dtype=np.int64) for m in mem], order)


def draw_resamples(design: ClusterDesign, n_resamples: int, seed: int):
    """(B, n_clusters) array of drawn cluster positions; column block of stratum s holds draws from that stratum only.
    Returns (draws, sha256 of draws as int64 bytes)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = np.empty((n_resamples, design.n_clusters), dtype=np.int64)
    for _, positions in design.order:
        idx = rng.integers(0, len(positions), size=(n_resamples, len(positions)))
        draws[:, positions[0]:positions[-1] + 1] = positions[idx]
    return draws, hashlib.sha256(np.ascontiguousarray(draws).tobytes()).hexdigest()


def materialise(design: ClusterDesign, draw_row) -> np.ndarray:
    """Row indices of one replicate: all members of each drawn cluster, in draw order (duplicates kept)."""
    return np.concatenate([design.members[int(g)] for g in draw_row])


def replicate_cluster_labels(design: ClusterDesign, draw_row) -> np.ndarray:
    """Replicate-unique cluster label per materialised row (draw slot), so a cluster drawn twice is two clusters."""
    return np.concatenate([np.full(len(design.members[int(g)]), j) for j, g in enumerate(draw_row)])


def run_bootstrap(design: ClusterDesign, stat_fn, n_resamples: int, seed: int):
    """stat_fn(row_index_array, cluster_label_array) -> dict[str, float] (NaN = undefined). Returns (dict name->array, sha)."""
    draws, sha = draw_resamples(design, n_resamples, seed)
    out = {}
    for b in range(n_resamples):
        rows = materialise(design, draws[b])
        res = stat_fn(rows, replicate_cluster_labels(design, draws[b]))
        for k, v in res.items():
            v = np.nan if v is None else float(v)
            if np.isinf(v):
                raise StatsError(f'{k}: infinite replicate statistic (invalid, not undefined)')
            out.setdefault(k, np.full(n_resamples, np.nan))[b] = v
    return out, sha


def percentile_interval(values, level: float):
    if not 0 < level < 1:
        raise StatsError('level must lie in (0,1)')
    v = _num(values, 'values')
    if v.size == 0:
        raise StatsError('no values for percentile interval')
    a = (1 - level) / 2 * 100
    lo, hi = np.percentile(v, [a, 100 - a])
    return float(lo), float(hi)


def summarise(point, reps, level: float, min_valid_fraction: float = 0.95) -> dict:
    """NaN replicates are undefined outputs (counted); infinite values are invalid and raise."""
    reps = np.asarray(reps, dtype=float)
    if reps.ndim != 1 or np.isinf(reps).any() or (point is not None and np.isinf(point)):
        raise StatsError('replicates must be 1-D; infinite point/replicate values are invalid')
    ok = np.isfinite(reps)
    n_valid, B = int(ok.sum()), int(reps.size)
    rep = (point is not None and np.isfinite(point) and n_valid >= min_valid_fraction * B and n_valid > 0)
    lo, hi = percentile_interval(reps[ok], level) if rep else (None, None)
    return {'point': None if point is None or not np.isfinite(point) else float(point), 'level': level,
            'ci_low': lo, 'ci_high': hi, 'interval_reported': bool(rep), 'n_resamples': B, 'n_valid': n_valid,
            'n_undefined': B - n_valid, 'bootstrap_mean': float(reps[ok].mean()) if n_valid else None,
            'bootstrap_sd': float(reps[ok].std(ddof=1)) if n_valid > 1 else None}


def seed_variation(values) -> dict:
    v = _num(values, 'seed values')
    if v.size == 0:
        raise StatsError('no seed values')
    return {'values': v.tolist(), 'mean': float(v.mean()), 'sample_sd': float(v.std(ddof=1)) if v.size > 1 else None,
            'min': float(v.min()), 'max': float(v.max()), 'range': float(v.max() - v.min()), 'n_seeds': int(v.size),
            'note': 'training-seed variation of fitted models; not essay-sampling uncertainty'}


# ------------------------------------------------------------------------------------------------------------------ metrics
def round_half_up(x):
    a = _num(x, 'values')
    fl = np.floor(a)
    return (fl + ((a - fl) >= 0.5)).astype(int)


def qwk(true_cat, pred_cat, n_categories: int) -> float:
    """Quadratic weighted kappa over categories 0..K-1 (all K used even if absent). Inputs validated BEFORE any cast:
    real numeric (not bool), 1-D, equal length, finite, exactly integral (integral floats kept), within 0..K-1; K>=2.
    Returns NaN only for the defined-undefined cases: n=0 or zero expected disagreement. Constant prediction vs
    varied truth is defined (=0)."""
    if isinstance(n_categories, bool) or not isinstance(n_categories, (int, np.integer)) or n_categories < 2:
        raise StatsError('n_categories must be an integer >= 2')
    K = int(n_categories)
    t = _integral_in_range(true_cat, 'true categories', 0, K - 1)
    p = _integral_in_range(pred_cat, 'predicted categories', 0, K - 1)
    _same_length(true=t, pred=p)
    if t.size == 0:
        return np.nan
    O = np.zeros((K, K))
    np.add.at(O, (t, p), 1.0)
    i = np.arange(K)
    W = (i[:, None] - i[None, :]) ** 2 / (K - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    den = (W * E).sum()
    return np.nan if den <= 0 else float(1 - (W * O).sum() / den)


def persuade_qwk(true_scores, raw):
    """Historical PERSUADE semantics. Human labels must be exact integers 1..6 (never rounded). Predictions (finite)
    are clipped to [1,6] and rounded half-up, as approved."""
    y = _integral_in_range(true_scores, 'PERSUADE true scores', 1, 6)
    r = _num(raw, 'predictions')
    _same_length(true=y, raw=r)
    p = round_half_up(np.clip(r, 1, 6))
    return qwk(y - 1, p - 1, 6)


def ellipse_half_point_categories(true_overall) -> np.ndarray:
    """Parsed numeric ELLIPSE labels -> categories 0..8. 2y-2 must be EXACTLY integral (no tolerance, no rounding)
    and within 0..8 (i.e. y in {1,1.5,...,5})."""
    y = _num(true_overall, 'ELLIPSE true Overall')
    c = 2 * y - 2
    if (c != np.floor(c)).any():
        raise StatsError('ELLIPSE true Overall off the exact half-point lattice')
    if c.size and (c.min() < 0 or c.max() > 8):
        raise StatsError('ELLIPSE true Overall outside 1..5')
    return c.astype(int)


def ellipse_qwk9(true_overall, raw):
    """ELLIPSE native: predictions clipped to [1,5], rounded half-up to 0.5, category 2y-2 in 0..8 (approved)."""
    tc = ellipse_half_point_categories(true_overall)
    r = _num(raw, 'predictions')
    _same_length(true=tc, raw=r)
    p = round_half_up(np.clip(r, 1, 5) * 2) / 2
    return qwk(tc, (p * 2 - 2).astype(int), 9)


def mae_rmse_clipped(true, raw, lo, hi):
    t, r = _num(true, 'true'), _num(raw, 'predictions')
    _same_length(true=t, raw=r)
    if t.size == 0:
        return np.nan, np.nan
    e = np.clip(r, lo, hi) - t
    return float(np.abs(e).mean()), float(np.sqrt((e ** 2).mean()))


def average_ranks(x):
    """Average (mid) ranks 1..n, ties share their mean rank (scipy.stats.rankdata 'average'). Finite real input only."""
    x = _num(x, 'values to rank')
    o = np.argsort(x, kind='mergesort')
    xs = x[o]
    r = np.empty(x.size)
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and xs[j + 1] == xs[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(x, y) -> float:
    """Pearson r of finite equal-length vectors; NaN if n<2 or (near-)zero variance."""
    x, y = _num(x, 'x'), _num(y, 'y')
    _same_length(x=x, y=y)
    if x.size < 2:
        return np.nan
    xc, yc = x - x.mean(), y - y.mean()
    den = np.sqrt((xc ** 2).sum() * (yc ** 2).sum())
    scale = max(np.abs(x).max(), np.abs(y).max(), 1.0)
    if den <= 1e-12 * scale * scale * x.size:              # (near-)zero variance -> undefined
        return np.nan
    return float(np.clip((xc * yc).sum() / den, -1, 1))


def spearman(x, y) -> float:
    """Spearman rho with average ranks; NaN if either finite variable is constant or n<2. Invalid input raises."""
    x, y = _num(x, 'x'), _num(y, 'y')
    _same_length(x=x, y=y)
    if x.size < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return pearson(average_ranks(x), average_ranks(y))


def auroc(scores, positive) -> float:
    """P(score_pos > score_neg) + 0.5 P(equal) (Mann-Whitney, average ranks). Fixed direction: higher score = positive.
    NaN if either class absent. Values below 0.5 are kept."""
    s, y = _num(scores, 'scores'), _binary(positive, 'labels')
    _same_length(scores=s, labels=y)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = average_ranks(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(scores, positive) -> float:
    """Step-wise AP (sklearn definition): sum over distinct descending thresholds of (R_k - R_{k-1}) * P_k; tied scores
    form one threshold. NaN if no positives (or no rows)."""
    s, y = _num(scores, 'scores'), _binary(positive, 'labels')
    _same_length(scores=s, labels=y)
    P = int(y.sum())
    if s.size == 0 or P == 0:
        return np.nan
    o = np.argsort(-s, kind='mergesort')
    s, y = s[o], y[o]
    last = np.r_[np.where(np.diff(s) != 0)[0], s.size - 1]        # last index of each tie block
    tp = np.cumsum(y)[last]
    prec = tp / (last + 1)
    rec = tp / P
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def prevalence(positive) -> float:
    y = _binary(positive, 'labels')
    return np.nan if y.size == 0 else float(y.mean())


# --------------------------------------------------------------------------------------------------------- regression (OLS)
def treatment_design(columns: dict, categorical: dict, numeric: list, n: int):
    """Build an intercept + treatment-coded design with FIXED level lists (from config, never from data).
    categorical: name -> (levels list, reference level). A non-reference level absent from the data gives an all-zero column
    (exposed as rank deficiency, never silently dropped). Unknown observed levels raise."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise StatsError('n must be a positive integer')
    X, names = [np.ones(n)], ['intercept']
    for var, (levels, ref) in categorical.items():
        v = _labels_1d(columns[var], var, n)
        unknown = set(v) - set(levels)
        if unknown:
            raise StatsError(f'{var}: unknown levels {sorted(unknown)}')
        if ref not in levels:
            raise StatsError(f'{var}: reference {ref} not in levels')
        for lv in levels:
            if lv != ref:
                X.append((v == lv).astype(float))
                names.append(f'{var}[{lv}]')
    for var in numeric:
        x = _num(columns[var], var)
        _same_length(**{var: x, 'n': np.empty(n)})
        X.append(x)
        names.append(var)
    return np.column_stack(X), names


def ols_contrasts(X, y, contrasts: dict, rtol: float | None = None) -> dict:
    """OLS with rank/estimability diagnostics. rank via SVD with tolerance rtol*s_max (default max(n,p)*eps, as
    numpy.linalg.matrix_rank). A contrast c'beta is reported only if c lies in the row space of X (|c - V_r V_r' c| <=
    1e-8*|c|); otherwise NaN. Coefficients use the minimum-norm least-squares solution."""
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise StatsError(f'design must be a non-empty 2-D array, got shape {X.shape}')
    X = np.column_stack([_num(X[:, j], f'design column {j}') for j in range(X.shape[1])])
    y = _num(y, 'response')
    _same_length(design_rows=X, response=y)
    n, p = X.shape
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    tol = (rtol if rtol is not None else max(n, p) * np.finfo(float).eps) * (s[0] if s.size else 0)
    r = int((s > tol).sum())
    Vr = Vt[:r].T
    beta = Vr @ ((U[:, :r].T @ y) / s[:r]) if r else np.zeros(p)
    out = {'n': n, 'p': p, 'rank': r, 'full_rank': r == p, 'condition_number': float(s[0] / s[-1]) if s[-1] > 0 else np.inf,
           'singular_value_tolerance': float(tol), 'contrasts': {}, 'estimable': {}}
    for name, c in contrasts.items():
        c = _num(c, f'contrast {name}')
        if c.size != p:
            raise StatsError(f'contrast {name}: length {c.size} != {p} coefficients')
        resid = np.linalg.norm(c - Vr @ (Vr.T @ c))
        ok = resid <= 1e-8 * max(np.linalg.norm(c), 1.0)
        out['estimable'][name] = bool(ok)
        out['contrasts'][name] = float(c @ beta) if ok else np.nan
    out['beta'] = beta
    return out


def contrast_vector(names, plus: str | None, minus: str | None):
    c = np.zeros(len(names))
    if plus is not None:
        c[names.index(plus)] += 1
    if minus is not None:
        c[names.index(minus)] -= 1
    return c


# ---------------------------------------------------------------------------------------------- partial rank association
def _labels_1d(values, name, n=None):
    """Categorical labels: 1-D, every value a str (None/NaN/numbers rejected, never stringified), optional length n."""
    v = np.asarray(values, dtype=object)
    if v.ndim != 1:
        raise StatsError(f'{name}: must be 1-D')
    if not all(isinstance(e, (str, np.str_)) for e in v):
        raise StatsError(f'{name}: categorical values must be strings')
    if n is not None and v.size != n:
        raise StatsError(f'{name}: length {v.size} != {n}')
    return v.astype(str)


def prompt_dummies(prompts, levels):
    """Fixed prompt level list; first level is the reference (absorbed by intercept)."""
    v = _labels_1d(prompts, 'prompts')
    if set(v) - set(levels):
        raise StatsError('unknown prompt level')
    return np.column_stack([(v == lv).astype(float) for lv in levels[1:]]) if len(levels) > 1 else np.zeros((v.size, 0))


def residualise(Z, v):
    """Residual of v after least-squares projection on Z (min-norm; projection is unique even if Z is rank deficient)."""
    coef, *_ = np.linalg.lstsq(Z, v, rcond=None)
    return v - Z @ coef


def partial_rank_association(x, y, numeric_covariates: list, prompts, prompt_levels) -> float:
    """Rank x, y and each numeric covariate (average ranks, recomputed on the given sample); residualise rank(x) and
    rank(y) on [1, ranks of numeric covariates, prompt dummies] by OLS; return Pearson of residuals (NaN if undefined)."""
    x, y = _num(x, 'x'), _num(y, 'y')
    covs = [_num(c, f'covariate {i}') for i, c in enumerate(numeric_covariates)]
    pr = _labels_1d(prompts, 'prompts')
    _same_length(x=x, y=y, prompts=pr, **{f'covariate {i}': c for i, c in enumerate(covs)})
    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    Z = np.column_stack([np.ones(x.size)] + [average_ranks(c) for c in covs] + [prompt_dummies(pr, prompt_levels)])
    return pearson(residualise(Z, average_ranks(x)), residualise(Z, average_ranks(y)))


# --------------------------------------------------------------------------------------------- within-essay E/I contrast
def within_essay_differences(essay, dtype, effectiveness, value, positive='Effective', negative='Ineffective'):
    """One value per essay: for each (essay, type) cell containing both classes, mean(value | positive) - mean(value |
    negative) (element means within class, so each class has weight 1 per cell); then the unweighted mean over that essay's
    eligible types. Adequate rows are ignored by definition. Every value must be finite: the caller passes A-eligible rows
    only (excluded rows are filtered explicitly upstream, never dropped silently here). Returns dict essay -> difference."""
    es, ty, ef = _labels_1d(essay, 'essay'), _labels_1d(dtype, 'type'), _labels_1d(effectiveness, 'effectiveness')
    val = _num(value, 'value')
    _same_length(essay=es, type=ty, effectiveness=ef, value=val)
    cells = {}
    for e, t, c, v in zip(es, ty, ef, val):
        if c in (positive, negative):
            cells.setdefault((e, t), {positive: [], negative: []})[c].append(float(v))
    per_essay = {}
    for (e, t), d in sorted(cells.items()):
        if d[positive] and d[negative]:
            per_essay.setdefault(e, []).append(np.mean(d[positive]) - np.mean(d[negative]))
    return {e: float(np.mean(v)) for e, v in per_essay.items()}
