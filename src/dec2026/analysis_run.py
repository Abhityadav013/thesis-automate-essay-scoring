"""ANA-001 final analysis runner. Endpoint definitions: configs/dec2026/ana001_preflight_config.json as qualified by
ana001_execution_config_v1.json (C1-C10). Statistics come from analysis_stats, inputs from analysis_inputs.

  python -m dec2026.analysis_run freeze | run | manifest     (checks: analysis_verify; tables/figures: analysis_figures)

Endpoint functions take data frames and return (result dict, replicate arrays), so they are tested on synthetic data.
Resampling universe = dataset or panel (all its essays); eligibility masks are applied inside each replicate. The
within-essay contrast resamples its eligible essays only. All compared models/modes/seeds share one draw matrix.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from dec2026 import analysis_inputs as I
from dec2026 import analysis_stats as S
from dec2026.bundle01_common import sha256_file

ROOT = I.ROOT
RUN_ID = 'ana001_20261207_v1'
OUT = ROOT / 'results/dec2026/ANA-001' / RUN_ID
CONFIG = ROOT / 'configs/dec2026/ana001_execution_config_v1.json'
PREFLIGHT = ROOT / 'configs/dec2026/ana001_preflight_config.json'
B, SEED = 5000, 42
L3, L2, LX = S.LEVELS['rq1_planned_3'], S.LEVELS['finalists_2'], S.LEVELS['exploratory']
SEEDS = I.SEEDS
M4S = [f'M4_seed{s}' for s in SEEDS]
CLASSES = ['Effective', 'Adequate', 'Ineffective']
TYPES = ['Claim', 'Concluding Statement', 'Counterclaim', 'Evidence', 'Lead', 'Position', 'Rebuttal']
TRAITS = ('Cohesion', 'Syntax', 'Vocabulary', 'Phraseology', 'Grammar', 'Conventions')
MODES = ('direct_transfer', 'target_retrained')
CATEGORICAL = {'effectiveness': (['Ineffective', 'Adequate', 'Effective'], 'Ineffective'), 'discourse_type': (TYPES, 'Claim')}
NUMERIC = ['ln_element_words', 'ln_essay_words', 'human_score', 'relative_position_mid', 'boundary_disruption', 'chunk_change']


class RunError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------------ reporting gates
def universe_info(design) -> dict:
    sizes = {k: int(len(p)) for k, p in design.order}
    return {'n_clusters': design.n_clusters, 'n_strata': len(sizes), 'stratum_sizes': sizes,
            'n_singleton_strata': sum(v == 1 for v in sizes.values()),
            'singleton_note': 'singleton strata are fixed in every replicate; their within-stratum uncertainty is not estimated'}


def interval_gate(design, contributing) -> dict:
    """C7/C8: no sampling interval for <=1 contributing essay or when every contributing stratum is a singleton."""
    con = {str(c) for c in contributing}
    if con - set(design.cluster_ids):
        raise RunError('contributing cluster outside the resampling universe')
    size = {k: len(p) for k, p in design.order}
    st = {s for c, s in zip(design.cluster_ids, design.strata) if c in con}
    reason = None
    if len(con) <= 1:
        reason = f'not computed: {len(con)} contributing essay(s)'
    elif all(size[s] == 1 for s in st):
        reason = 'not computed: every contributing stratum is a singleton'
    return {'contributing_essays': len(con), 'contributing_strata': len(st),
            'contributing_singleton_strata': sum(size[s] == 1 for s in st), 'blocked_reason': reason}


def pack(point, reps, level, gate=None, undefined_reason='statistic undefined in replicate') -> dict:
    """C3: interval only with a defined point and >=4750/5000 finite replicates; a defined point is always kept."""
    if gate is not None and gate['blocked_reason']:
        if point is not None and np.isinf(point):
            raise RunError('infinite point estimate')
        return {'point': float(point) if point is not None and np.isfinite(point) else None, 'level': level, 'ci_low': None,
                'ci_high': None, 'interval_reported': False, 'interval_status': gate['blocked_reason'], 'support': gate}
    r = S.summarise(point, reps, level)
    r['interval_status'] = 'reported' if r['interval_reported'] else \
        ('unavailable: point estimate undefined' if r['point'] is None else 'unavailable: insufficient valid replicates')
    if r['n_undefined']:
        r['undefined_reasons'] = {undefined_reason: r['n_undefined']}
    if gate is not None:
        r['support'] = gate
    return r


def mean_seeds(d: dict, prefix='') -> float:
    """Arithmetic mean of the three per-seed metrics (NaN if any is undefined). Never an ensemble of predictions."""
    return float(np.mean([d[prefix + m] for m in M4S]))


# ---------------------------------------------------------------------------------------------------------------- RQ1
def persuade_arrays(df):
    y = S._integral_in_range(df['true_score'].to_numpy(), 'true', 1, 6)
    out = {}
    for m in ['M1', 'M2', 'M3', *M4S]:
        clip = np.clip(S._num(df[m].to_numpy(), m), 1, 6)
        out[m] = (S.round_half_up(clip) - 1, np.abs(clip - y), (clip - y) ** 2)      # elementwise: resampling-invariant
    return y, out


def persuade_stats(y0, arr, rows) -> dict:
    r = {}
    for m, (cat, ae, se) in arr.items():
        r[f'qwk|{m}'] = S.qwk(y0[rows], cat[rows], 6)
        r[f'mae|{m}'] = float(ae[rows].mean())
        r[f'rmse|{m}'] = float(np.sqrt(se[rows].mean()))
    for k in ('qwk', 'mae', 'rmse'):
        r[f'{k}|M4'] = mean_seeds(r, f'{k}|')
    for k in ('qwk', 'mae'):
        for a, b in (('M4', 'M3'), ('M1', 'M2'), ('M2', 'M3')):
            r[f'{k}_diff|{a}-{b}'] = r[f'{k}|{a}'] - r[f'{k}|{b}']
    return r


def score_error_table(y, raw, lo, hi):
    """Descriptive errors by human score level; clipped continuous predictions."""
    e = np.clip(raw, lo, hi) - y
    return {str(v): {'n': int((y == v).sum()), 'mean_signed_error': float(e[y == v].mean()), 'mae': float(np.abs(e[y == v]).mean())}
            for v in np.unique(y)}


def mean_tables(tabs):
    return {k: {'n': tabs[0][k]['n'], **{f: float(np.mean([t[k][f] for t in tabs])) for f in tabs[0][k] if f != 'n'}} for k in tabs[0]}


def rq1(df, validation: bool, n_resamples=B):
    y, arr = persuade_arrays(df)
    design = S.make_design(df['duplicate_group_key'], dict(zip(df['duplicate_group_key'], df['prompt_name'])))
    point = persuade_stats(y - 1, arr, np.arange(len(df)))
    reps, sha = S.run_bootstrap(design, lambda r, _c: persuade_stats(y - 1, arr, r), n_resamples, SEED)
    lev = L3 if validation else LX
    why = 'QWK undefined (zero expected disagreement)'
    diffs = {k: pack(point[k], reps[k], lev, undefined_reason=why) for k in point if k.startswith('qwk_diff|')}
    res = {'universe': universe_info(design), 'draws_sha256': sha, 'n_essays': len(df), 'qwk_differences': diffs}
    if validation:
        res['supporting_mae_differences'] = {k: pack(point[k], reps[k], lev) for k in point if k.startswith('mae_diff|')}
        res['per_model'] = {k: point[k] for k in point if '_diff' not in k}
    else:
        res['per_model'] = {k: pack(point[k], reps[k], lev, undefined_reason=why) for k in point if '_diff' not in k}
    res['seed_variation'] = {k: S.seed_variation([point[f'{k}|{m}'] for m in M4S]) for k in ('qwk', 'mae', 'rmse')}
    tabs = {m: score_error_table(y, df[m].to_numpy(float), 1, 6) for m in arr}
    res['errors_by_human_score'] = {**{m: tabs[m] for m in ('M1', 'M2', 'M3')}, 'M4': mean_tables([tabs[m] for m in M4S])}
    res['confusion_true_by_predicted_1to6'] = {
        m: pd.crosstab(y, arr[m][0] + 1).reindex(index=range(1, 7), columns=range(1, 7), fill_value=0).to_numpy().tolist() for m in arr}
    return res, reps, design


# ---------------------------------------------------------------------------------------------------- RQ2 H2 + E6 traits
OUTPUTS = [f'{mode}|{m}' for mode in MODES for m in ('M2', *M4S)]


def ellipse_matrix(df):
    cols = OUTPUTS + ['overall', 'essay_words'] + [f'trait_{t}' for t in TRAITS]
    return cols, np.column_stack([S._num(df[c].to_numpy(), c) for c in cols])


def _corr(R, i, j, constant):
    return np.nan if constant[i] or constant[j] else S.pearson(R[:, i], R[:, j])


def with_means(r, stem):
    """Adds '<mode>|M4' = mean of three seed statistics for keys '<stem><mode>|M4_seed*'."""
    for mode in MODES:
        r[f'{stem}{mode}|M4'] = mean_seeds(r, f'{stem}{mode}|')


def ellipse_stats(cols, M, prompts, levels, rows) -> dict:
    """Shared per-resample ranks and one projection for all outputs (equivalence to S.spearman and
    S.partial_rank_association is tested). ln(words) is monotone, so rank(words) = rank(ln words)."""
    X, p = M[rows], prompts[rows]
    ix = {c: k for k, c in enumerate(cols)}
    const = np.ptp(X, axis=0) == 0
    R = rankdata(X, axis=0)
    r = {}
    for o in OUTPUTS:
        r[f'rho|{o}'] = _corr(R, ix[o], ix['overall'], const)
        for t in TRAITS:
            r[f'trait|{t}|{o}'] = _corr(R, ix[o], ix[f'trait_{t}'], const)
    for t in TRAITS:
        r[f'human|{t}'] = _corr(R, ix[f'trait_{t}'], ix['overall'], const)
    Z = np.column_stack([np.ones(len(rows)), R[:, ix['overall']], R[:, ix['essay_words']], (p[:, None] == np.arange(1, len(levels))).astype(float)])
    E = R - Z @ np.linalg.lstsq(Z, R, rcond=None)[0]
    for o in OUTPUTS:
        for t in TRAITS:
            r[f'partial|{t}|{o}'] = _corr(E, ix[o], ix[f'trait_{t}'], const)
    with_means(r, 'rho|')
    for t in TRAITS:
        with_means(r, f'trait|{t}|')
        with_means(r, f'partial|{t}|')
    order = np.argsort(p, kind='stable')
    cuts = np.searchsorted(p[order], np.arange(len(levels) + 1))
    within = np.full((len(levels), len(OUTPUTS)), np.nan)
    for g in range(len(levels)):
        sub = X[order[cuts[g]:cuts[g + 1]]]
        if len(sub) < 2:
            continue
        c, Rg = np.ptp(sub, axis=0) == 0, rankdata(sub, axis=0)
        for k, o in enumerate(OUTPUTS):
            within[g, k] = _corr(Rg, ix[o], ix['overall'], c)
    ok = np.isfinite(within)
    for k, o in enumerate(OUTPUTS):
        r[f'macro|{o}'] = float(within[ok[:, k], k].mean()) if ok[:, k].any() else np.nan
        r[f'macro_dropped|{o}'] = float((~ok[:, k]).sum())
    with_means(r, 'macro|')
    for m in ('M2', 'M4'):
        for k in ('rho', 'macro'):
            r[f'{k}_diff|{m}'] = r[f'{k}|target_retrained|{m}'] - r[f'{k}|direct_transfer|{m}']
    return r


def ellipse_all(df, n_resamples=B):
    cols, M = ellipse_matrix(df)
    levels = sorted(set(df['prompt']))
    prompts = np.array([levels.index(p) for p in df['prompt']])
    design = S.make_design(df['text_id_kaggle'], dict(zip(df['text_id_kaggle'], df['prompt'])))
    point = ellipse_stats(cols, M, prompts, levels, np.arange(len(df)))
    reps, sha = S.run_bootstrap(design, lambda r, _c: ellipse_stats(cols, M, prompts, levels, r), n_resamples, SEED)
    common = {'universe': universe_info(design), 'draws_sha256': sha, 'n_essays': len(df)}
    why = 'constant variable'
    finals = [f'{mode}|{m}' for mode in MODES for m in ('M2', 'M4')]
    h2 = {**common, 'h2_spearman_target_minus_transfer': {m: pack(point[f'rho_diff|{m}'], reps[f'rho_diff|{m}'], L2, undefined_reason=why) for m in ('M2', 'M4')},
          'spearman_points': {k[4:]: v for k, v in point.items() if k.startswith('rho|')},
          'secondary_macro': {'points': {k[6:]: v for k, v in point.items() if k.startswith('macro|')},
                              'difference_target_minus_transfer': {m: pack(point[f'macro_diff|{m}'], reps[f'macro_diff|{m}'], LX, undefined_reason=why) for m in ('M2', 'M4')},
                              'prompts_dropped_in_point': {k[14:]: v for k, v in point.items() if k.startswith('macro_dropped|')},
                              'prompt_replicates_dropped_total': {k[14:]: float(v.sum()) for k, v in reps.items() if k.startswith('macro_dropped|')}},
          'seed_variation': {mode: S.seed_variation([point[f'rho|{mode}|{m}'] for m in M4S]) for mode in MODES}}
    pw = {}
    for p in levels:
        d = df[df['prompt'] == p]
        v = {o: S.spearman(d[o].to_numpy(), d['overall'].to_numpy()) for o in OUTPUTS}
        with_means(v, '')
        pw[p] = {'n': len(d), **{k: (None if np.isnan(x) else x) for k, x in v.items()}}
    h2['secondary_promptwise_spearman_point_only'] = pw
    tr = {**common, 'spearman': {}, 'partial_rank': {}, 'human_trait_vs_overall_context': {t: point[f'human|{t}'] for t in TRAITS}, 'seed_variation': {}}
    for t in TRAITS:
        for name, stem in (('spearman', 'trait'), ('partial_rank', 'partial')):
            tr[name][t] = {o: pack(point[f'{stem}|{t}|{o}'], reps[f'{stem}|{t}|{o}'], LX, undefined_reason='constant variable or zero residual variance') for o in finals}
            tr['seed_variation'][f'{name}|{t}'] = {mode: S.seed_variation([point[f'{stem}|{t}|{mode}|{m}'] for m in M4S]) for mode in MODES}
    return h2, tr, reps, design


def rq2_errors(df):
    y = df['overall'].to_numpy(float)
    cols = {m: f'target_retrained|{m}' for m in ('M2', *M4S, 'CTRL-MEAN', 'CTRL-LEN')}
    per, tabs, prom = {}, {}, {}
    for m, c in cols.items():
        raw = df[c].to_numpy(float)
        mae, rmse = S.mae_rmse_clipped(y, raw, 1, 5)
        rho = S.spearman(raw, y)
        per[m] = {'qwk9': S.ellipse_qwk9(y, raw), 'mae': mae, 'rmse': rmse, 'spearman': None if np.isnan(rho) else rho}
        tabs[m] = score_error_table(y, raw, 1, 5)
        prom[m] = {p: {'n': len(d), 'mae': S.mae_rmse_clipped(d['overall'].to_numpy(), d[c].to_numpy(), 1, 5)[0]} for p, d in df.groupby('prompt')}
    per['M4'] = {k: float(np.mean([per[m][k] for m in M4S])) for k in per['M2']}
    for t in (tabs, prom):
        t['M4'] = mean_tables([t[m] for m in M4S])
    return {'n_essays': len(df), 'per_model': per, 'seed_variation': {k: S.seed_variation([per[m][k] for m in M4S]) for k in per['M2']},
            'errors_by_overall': tabs, 'mae_by_prompt': prom, 'intervals': 'none (C10: point estimates only)'}


# ---------------------------------------------------------------------------------------------------------- RQ3 discourse
EFFECTS = ['M2', *M4S, 'M4']


def prepare_discourse(el: pd.DataFrame, per_model: pd.DataFrame) -> pd.DataFrame:
    """Attach per-seed effects; require the saved seed means to equal the mean of per-seed values; explicit eligibility."""
    df = el.reset_index(drop=True).copy()
    key = ['essay_id_comp', 'source_row']
    df['eligible_D'] = df['D_excluded_reason'].isna()
    df['eligible_A'] = df['A_excluded_reason'].isna()
    if (df['eligible_A'] & ~df['eligible_D']).any():
        raise RunError('A-eligible element without D')
    want = set(map(tuple, df.loc[df['eligible_D'], key].to_numpy()))
    for m in ['M2', *M4S]:
        d = per_model[per_model['model'] == m]
        if d.duplicated(key).any() or set(map(tuple, d[key].to_numpy())) != want:
            raise RunError(f'{m}: per-model element keys differ from D-eligible elements')
        d = d.rename(columns={'D': f'{m}_Dv', 'A': f'{m}_Av', 'D_clipped_diag': f'{m}_Dc', 'A_clipped_diag': f'{m}_Ac'})
        df = df.merge(d[key + [f'{m}_{s}' for s in ('Dv', 'Av', 'Dc', 'Ac')]], on=key, how='left', validate='one_to_one')
    out = df[[c for c in el.columns] + ['eligible_D', 'eligible_A']].copy()
    saved = {('M2', 'Dv'): 'M2_D', ('M2', 'Av'): 'M2_A', ('M2', 'Dc'): 'M2_D_clipped_diag', ('M2', 'Ac'): 'M2_A_clipped_diag',
             ('M4', 'Dv'): 'M4_D_seedmean', ('M4', 'Av'): 'M4_A_seedmean', ('M4', 'Dc'): 'M4_D_clipped_diag_seedmean', ('M4', 'Ac'): 'M4_A_clipped_diag_seedmean'}
    for s in ('Dv', 'Av', 'Dc', 'Ac'):
        elig = df['eligible_D' if s[0] == 'D' else 'eligible_A'].to_numpy()
        for m in ['M2', *M4S]:
            v = df[f'{m}_{s}'].to_numpy(float)
            if not np.array_equal(np.isfinite(v), elig):
                raise RunError(f'{m}_{s}: finite values do not coincide with the frozen eligibility status')
            out[f'{m}|{s}'] = v
        for m in ('M2', 'M4'):
            ref = df[saved[m, s]].to_numpy(float)
            calc = out[f'M2|{s}'].to_numpy() if m == 'M2' else np.mean([out[f'{k}|{s}'].to_numpy() for k in M4S], axis=0)
            if not np.array_equal(np.isfinite(ref), elig) or np.abs(ref[elig] - calc[elig]).max() > 1e-12:
                raise RunError(f'{m}_{s}: saved element value differs from per-model rows')
            out[f'{m}|{s}'] = ref
    if (out['element_words'] < 1).any() or (out['essay_words'] < 1).any():
        raise RunError('word counts must be >= 1')
    out['ln_element_words'], out['ln_essay_words'] = np.log(out['element_words'].astype(float)), np.log(out['essay_words'].astype(float))
    return out


def regression_design(d):
    X, names = S.treatment_design({c: d[c].to_numpy() for c in [*CATEGORICAL, *NUMERIC]}, CATEGORICAL, NUMERIC, len(d))
    E, A = 'effectiveness[Effective]', 'effectiveness[Adequate]'
    return X, names, {'Effective-Ineffective': S.contrast_vector(names, E, None), 'Adequate-Ineffective': S.contrast_vector(names, A, None),
                      'Effective-Adequate': S.contrast_vector(names, E, A)}


def support_table(d):
    return {t: {c: {'elements': int(len(x)), 'essays': int(x['essay_id_comp'].nunique())} for c in CLASSES
                for x in [d[(d['discourse_type'] == t) & (d['effectiveness'] == c)]]} for t in TYPES}


def panel_all(panel: pd.DataFrame, regression: bool, n_resamples=B):
    """Group means, discrimination and (main only) regression in one pass over one draw matrix for the panel's essays."""
    d = panel.reset_index(drop=True)
    essays = d['essay_id_comp'].to_numpy()
    design = S.make_design(essays, dict(zip(essays, d['prompt'])))
    cls, typ = d['effectiveness'].to_numpy(), d['discourse_type'].to_numpy()
    elig = {'D': d['eligible_D'].to_numpy(), 'A': d['eligible_A'].to_numpy()}
    masks = {(e, c): elig[e] & (cls == c) for e in elig for c in CLASSES}
    val = {f'{m}|{s}': d[f'{m}|{s}'].to_numpy(float) for m in EFFECTS for s in ('Dv', 'Av', 'Dc', 'Ac')}
    ei = elig['A'] & np.isin(cls, ['Effective', 'Ineffective'])
    groups = {'pooled': ei, **{t: ei & (typ == t) for t in TYPES}}
    pos = cls == 'Effective'
    groups = {g: m for g, m in groups.items() if (m & pos).any() and (m & ~pos).any()}
    reg_ok, full = False, None
    if regression:
        a = np.where(elig['A'])[0]
        X, names, con = regression_design(d.iloc[a])
        where = np.full(len(d), -1)
        where[a] = np.arange(len(a))
        full = {m: S.ols_contrasts(X, val[f'{m}|Av'][a], con) for m in EFFECTS}
        reg_ok = all(f['full_rank'] for f in full.values())                                     # C6 full-sample gate

    def stat(rows, _c=None, models=('M2', 'M4')):
        r = {}
        for (e, c), mask in masks.items():
            k = rows[mask[rows]]
            for m in models:
                for s in (f'{e}v', f'{e}c'):
                    r[f'mean|{m}|{s}|{c}'] = float(val[f'{m}|{s}'][k].mean()) if k.size else np.nan
        for g, mask in groups.items():
            k = rows[mask[rows]]
            y = pos[k]
            r[f'nE|{g}'], r[f'nI|{g}'] = float(y.sum()), float((~y).sum())
            prev = S.prevalence(y)
            both = y.any() and not y.all()
            r[f'prevalence|{g}'] = prev if both else np.nan                # reference on the same replicates as AUROC/AP
            for m in models:
                v = val[f'{m}|Av'][k]
                ap = S.average_precision(v, y) if both else np.nan         # an absent class makes the endpoint undefined
                r[f'auroc|{m}|{g}'], r[f'ap|{m}|{g}'], r[f'ap_minus_prevalence|{m}|{g}'] = S.auroc(v, y), ap, ap - prev
        if reg_ok:
            k = rows[elig['A'][rows]]
            for m in models:
                f = S.ols_contrasts(X[where[k]], val[f'{m}|Av'][k], con)
                for c, v in f['contrasts'].items():
                    r[f'ols|{m}|{c}'] = v
            r['ols_rank'] = float(f['rank'])
            r['ols_condition'] = f['condition_number'] if np.isfinite(f['condition_number']) else np.nan
        return r

    allrows = np.arange(len(d))
    point, seedpt = stat(allrows), stat(allrows, models=tuple(M4S))
    reps, sha = S.run_bootstrap(design, stat, n_resamples, SEED)
    common = {'universe': universe_info(design), 'draws_sha256': sha, 'n_elements': len(d), 'n_essays': int(len(set(essays))),
              'eligible_elements': {e: int(v.sum()) for e, v in elig.items()},
              'exclusions': {e: d[f'{e}_excluded_reason'].dropna().value_counts().to_dict() for e in ('D', 'A')}}
    g_out = {**common, 'weighting': 'element-weighted means with essay-clustered uncertainty', 'classes': {}}
    for e in ('A', 'D'):
        for c in CLASSES:
            mask = masks[e, c]
            gate = interval_gate(design, set(essays[mask]))
            for m in ('M2', 'M4'):
                v = val[f'{m}|{e}v'][mask]
                q = np.percentile(v, [5, 25, 50, 75, 95]).tolist() if v.size else None
                kw = dict(gate=gate, undefined_reason=f'no {c} element in replicate')
                rec = {'elements': int(mask.sum()), 'mean': pack(point[f'mean|{m}|{e}v|{c}'], reps[f'mean|{m}|{e}v|{c}'], LX, **kw),
                       'element_sd': float(v.std(ddof=1)) if v.size > 1 else None, 'percentiles_5_25_50_75_95': q,
                       'share_positive': float((v > 0).mean()) if v.size else None,
                       'clipped_diagnostic_mean': pack(point[f'mean|{m}|{e}c|{c}'], reps[f'mean|{m}|{e}c|{c}'], LX, **kw)}
                if m == 'M4':
                    rec['seed_variation'] = S.seed_variation([seedpt[f'mean|{k}|{e}v|{c}'] for k in M4S]) if v.size else None
                g_out['classes'][f'{m}|{e}|{c}'] = rec
    dis = {**common, 'direction': 'higher A = Effective (fixed)', 'endpoints': {},
           'types_without_both_classes': [t for t in TYPES if t not in groups]}
    for g, mask in groups.items():
        gate = interval_gate(design, set(essays[mask]))
        rec = {'n_effective': int((mask & pos).sum()), 'n_ineffective': int((mask & ~pos).sum()),
               'essays_effective': len(set(essays[mask & pos])), 'essays_ineffective': len(set(essays[mask & ~pos])), 'prevalence': point[f'prevalence|{g}'],
               'replicates_without_effective': int((reps[f'nE|{g}'] == 0).sum()), 'replicates_without_ineffective': int((reps[f'nI|{g}'] == 0).sum())}
        for m in ('M2', 'M4'):
            rec[m] = {k: pack(point[f'{k}|{m}|{g}'], reps[f'{k}|{m}|{g}'], LX, gate=gate, undefined_reason='a class is absent in replicate')
                      for k in ('auroc', 'ap', 'ap_minus_prevalence')}
        rec['M4_seed_variation'] = {k: S.seed_variation([seedpt[f'{k}|{m}|{g}'] for m in M4S]) for k in ('auroc', 'ap')}
        dis['endpoints'][g] = rec
    reg = None
    if regression:
        ae = set(essays[elig['A']])
        reg = {**common, 'contributing_essays': len(ae), 'weighting': 'unweighted elements (element-weighted estimand), essay clusters resampled',
               'coefficient_names': names, 'support_A_eligible': support_table(d[elig['A']]), 'full_sample_full_rank': reg_ok, 'fits': {}}
        for m in EFFECTS:
            f = full[m]
            reg['fits'][m] = {k: f[k] for k in ('n', 'p', 'rank', 'full_rank', 'condition_number', 'singular_value_tolerance', 'estimable')}
            if np.isinf(f['condition_number']):
                reg['fits'][m]['condition_number'] = 'infinite (exactly singular design)'
            reg['fits'][m]['coefficients_point_only'] = dict(zip(names, f['beta'].tolist())) if f['full_rank'] else None
        if reg_ok:
            gate = interval_gate(design, ae)
            reg['contrasts'] = {m: {c: pack(full[m]['contrasts'][c], reps[f'ols|{m}|{c}'], L2 if c == 'Effective-Ineffective' else LX, gate=gate,
                                            undefined_reason='contrast not estimable in replicate') for c in con} for m in ('M2', 'M4')}
            reg['M4_seed_variation'] = {c: S.seed_variation([full[m]['contrasts'][c] for m in M4S]) for c in con}
            reg['replicate_diagnostics'] = {'rank_deficient_replicates': int((reps['ols_rank'] < len(names)).sum()), 'min_rank': int(reps['ols_rank'].min()),
                                            'max_finite_condition_number': float(np.nanmax(reps['ols_condition']))}
        else:
            reg['status'] = 'STOPPED: full-sample design rank deficient; formula unchanged; requires review'
    return g_out, dis, reg, reps, design


def within_essay(panel: pd.DataFrame, n_resamples=B):
    d = panel[panel['eligible_A']]                                                  # explicit frozen-status filter
    diffs = {m: S.within_essay_differences(d['essay_id_comp'].to_numpy(), d['discourse_type'].to_numpy(), d['effectiveness'].to_numpy(),
                                           d[f'{m}|Av'].to_numpy()) for m in EFFECTS}
    ids = sorted(diffs['M2'])
    if any(sorted(v) != ids for v in diffs.values()):
        raise RunError('eligible essays differ across models')
    res = {'n_panel_essays': int(panel['essay_id_comp'].nunique()), 'n_eligible_essays': len(ids), 'A_ineligible_elements_removed': int((~panel['eligible_A']).sum()),
           'weighting': 'class means in cell; equal types in essay; equal essays', 'conditional_on': 'essays with an A-eligible same-type Effective/Ineffective pair'}
    if not ids:
        return {**res, 'status': 'no eligible essay'}, {}, None
    V = {m: np.array([diffs[m][e] for e in ids]) for m in EFFECTS}
    pm = dict(zip(d['essay_id_comp'], d['prompt']))
    design = S.make_design(ids, {e: pm[e] for e in ids})
    gate = interval_gate(design, ids)
    res['universe'] = universe_info(design)
    reps = {}
    if gate['blocked_reason'] is None:
        reps, res['draws_sha256'] = S.run_bootstrap(design, lambda r, _c: {m: float(V[m][r].mean()) for m in ('M2', 'M4')}, n_resamples, SEED)
    res['mean_difference'] = {m: pack(float(V[m].mean()), reps.get(m), LX, gate=gate) for m in ('M2', 'M4')}
    res['positive_essays'] = {m: {'count': int((V[m] > 0).sum()), 'proportion': float((V[m] > 0).mean())} for m in ('M2', 'M4')}
    res['M4_seed_variation'] = S.seed_variation([V[m].mean() for m in M4S])
    res['essay_differences'] = {e: {m: float(V[m][i]) for m in ('M2', 'M4')} for i, e in enumerate(ids)}
    return res, reps, design


# ------------------------------------------------------------------------------------------------- costs / prompt diagnostics
def prompt_qwk(df):
    y, arr = persuade_arrays(df)
    out = {}
    for p in sorted(set(df['prompt_name'])):
        k = np.where(df['prompt_name'].to_numpy() == p)[0]
        v = {m: S.qwk(y[k] - 1, arr[m][0][k], 6) for m in arr}
        v['M4'] = mean_seeds(v)
        out[p] = {'n': int(k.size), **{m: (None if np.isnan(x) else x) for m, x in v.items()}}
    return out


def cost_files():
    """Saved cost evidence -> accepted sha256 (RUN-001/002/XAI-002 manifests, RUN-001 pinned historical hashes)."""
    m1, m2, mx = (I.load_manifest(f'{r}/manifest.json', n) for r, n in ((I.RUN001, 1504), (I.RUN002, 127), (I.XAI002, 81)))
    f = {f'{I.RUN001}/benchmark/{b}.json': m1 for b in ['M1', 'M2', 'M3', *M4S]}
    f.update({f'{I.RUN001}/{x}': m1 for x in ('metrics/M1_alpha_search.json', 'metrics/M3_alpha_search.json', 'metrics/historical_validation.json',
                                              'features/m1_train_extraction_record.json', 'features/m1_validation_extraction_record.json',
                                              'features/m3_train/invocation_000.json', 'features/m3_validation/invocation_000.json')})
    f.update({k: m2 for k in m2 if k.endswith('/run_manifest.json') or k.endswith('m2_alpha_search.json')})
    f[f'{I.XAI002}/score_invocation_000.json'] = mx
    out = {k: m[k][0] for k, m in f.items()}
    rc = json.loads((ROOT / I.RUN001 / 'run_config.json').read_text())
    for s in SEEDS:
        k = f'seed{s}_run_manifest'
        out[rc['historical_artifact_paths']['M4'][k]] = rc['historical_artifact_sha256']['M4'][k]
    return out


def costs():
    files = cost_files()
    for rel, sha in files.items():
        I.verify_sha(rel, sha)
    J = lambda rel: json.loads((ROOT / rel).read_text())
    bench = {}
    for b in ['M1', 'M2', 'M3', *M4S]:
        j = J(f'{I.RUN001}/benchmark/{b}.json')
        bench[b] = {k: j[k] for k in ('device', 'batch_size', 'essays', 'timed_passes', 'cold_load_seconds', 'median_seconds_per_essay', 'p95_seconds_per_essay', 'throughput_essays_per_second')}
        bench[b].update(listed_artifact_bytes=sum(j['artifact_bytes'].values()), listed_artifacts=list(j['artifact_bytes']),
                        process_peak_rss_bytes=j['memory']['process_peak_rss_bytes'])
    num = ('cold_load_seconds', 'median_seconds_per_essay', 'p95_seconds_per_essay', 'throughput_essays_per_second', 'listed_artifact_bytes', 'process_peak_rss_bytes')
    bench['M4_mean_of_seeds'] = {k: float(np.mean([bench[m][k] for m in M4S])) for k in num}
    fit = lambda rel: {str(c['alpha']): c['fit_seconds'] for c in J(rel)['candidates'] if 'fit_seconds' in c}
    ellm = [k for k in files if k.startswith(I.RUN002) and k.endswith('/run_manifest.json')]
    dev = {'M1_feature_extraction_seconds': {s: J(f'{I.RUN001}/features/m1_{s}_extraction_record.json')['seconds'] for s in ('train', 'validation')},
           'M1_ridge_fit_seconds_by_alpha': fit(f'{I.RUN001}/metrics/M1_alpha_search.json'),
           'M3_feature_extraction_seconds': {s: J(f'{I.RUN001}/features/m3_{s}/invocation_000.json')['elapsed_seconds'] for s in ('train', 'validation')},
           'M3_ridge_fit_seconds_by_alpha': fit(f'{I.RUN001}/metrics/M3_alpha_search.json'),
           'HISTORICAL_M2_runtime_seconds_total': J(f'{I.RUN001}/metrics/historical_validation.json')['M2']['historical_total_runtime_seconds'],
           'HISTORICAL_M4_selected_run_wall_seconds': {J(k)['run_id']: J(k)['wall_seconds'] for k in files if 'encoder001_runs' in k}}
    v = J(f'{I.RUN002}/m2/m2_alpha_search.json')
    tgt = {'M4_run_wall_seconds': {J(k)['run_id']: J(k)['wall_seconds'] for k in ellm},
           'M2_vectorizer_fit_transform_seconds': v['vectorizer']['fit_transform_train_seconds']}
    tgt['M4_total_search_wall_seconds'] = float(sum(tgt['M4_run_wall_seconds'].values()))
    xai = {}
    for r in J(f'{I.XAI002}/score_invocation_000.json')['log']:
        if 'seconds' in r:
            xai[r['model']] = xai.get(r['model'], 0.0) + r['seconds']
    return {'benchmark_persuade_train_sample': bench, 'persuade_development': dev, 'ellipse_retraining': tgt, 'discourse_scoring_seconds': xai,
            'verified_files_sha256': files,
            'limitations': ['Apple M4 Pro; M1/M2 timed on CPU, M3/M4 on MPS: device differs by approach',
                            'RUN-002 timings had disclosed CPU contention (12:16-12:19 UTC) and unexplained run-to-run variation; XAI-002/RUN-003 also overlapped CPU work',
                            'listed artifact bytes are incomplete deployment footprints (M1 excludes its NLP package); no total deployment-size comparison',
                            'process peak RSS is not peak accelerator memory',
                            'historical October training times are separate and not comparable with the December timings; selected seeds only, not the full historical search']}


# --------------------------------------------------------------------------------------------------------- gate / commands
def check_config(cfg, root=None):
    """Verify every pinned protocol, input and code hash BEFORE any loader call."""
    root = root or ROOT
    if not cfg['status']['implementation'].startswith('R1 ACCEPTED'):
        raise RunError('implementation status not accepted')
    n = 0
    for sec in ('protocol_sha256', 'inputs_sha256', 'additional_inputs_sha256', 'code_sha256'):
        if not isinstance(cfg[sec], dict) or not cfg[sec]:
            raise RunError(f'{sec} not populated')
        for rel, sha in cfg[sec].items():
            if sha256_file(root / rel) != sha:
                raise RunError(f'pinned hash mismatch ({sec}): {rel}')
            n += 1
    return n


def clean(o):
    """JSON conversion: NaN -> null (undefined); infinity is invalid and raises."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        if np.isinf(o):
            raise RunError('infinite value in results')
        return None if np.isnan(o) else float(o)
    return o


def save(name, obj):
    with open(OUT / name, 'x') as f:
        json.dump(clean(obj), f, indent=1, allow_nan=False)
        f.write('\n')


def save_reps(name, reps, design):
    (OUT / 'replicates').mkdir(exist_ok=True)
    with open(OUT / f'replicates/{name}.npz', 'xb') as f:
        np.savez_compressed(f, **reps)
    save(f'replicates/{name}_universe.json', {'cluster_order': design.cluster_ids, 'stratum_of_cluster': design.strata,
                                              'regenerate': f'analysis_stats.draw_resamples(design, {B}, {SEED})'})


def load_discourse():
    el = I.discourse_elements()
    rel = f'{I.XAI002}/effects_per_model.jsonl'
    I.verify(I.load_manifest(f'{I.XAI002}/manifest.json', 81), [rel])
    return prepare_discourse(el, pd.DataFrame([json.loads(l) for l in open(ROOT / rel)]))


def in_panel(df, name):
    return df[df['panels'].map(lambda p: name in p)].reset_index(drop=True)


def freeze():
    cfg = json.loads(CONFIG.read_text())
    n = check_config(cfg)
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / 'execution_config.json').write_bytes(CONFIG.read_bytes())
    (OUT / 'preflight_endpoint_definitions.json').write_bytes(PREFLIGHT.read_bytes())
    import scipy, sklearn, matplotlib
    save('run_record.json', {'run_id': RUN_ID, 'frozen_utc': time.strftime('%FT%TZ', time.gmtime()), 'pinned_hashes_checked': n,
                             'execution_config_sha256': sha256_file(OUT / 'execution_config.json'), 'n_resamples': B, 'seed': SEED,
                             'environment': {'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__, 'scipy': scipy.__version__,
                                             'sklearn': sklearn.__version__, 'pandas': pd.__version__, 'matplotlib': matplotlib.__version__, 'cpu_count': os.cpu_count()}})
    print('frozen', OUT.relative_to(ROOT), n, 'hashes checked')


def frozen_config():
    cfg = json.loads((OUT / 'execution_config.json').read_text())
    if sha256_file(OUT / 'execution_config.json') != json.loads((OUT / 'run_record.json').read_text())['execution_config_sha256']:
        raise RunError('run-local config changed')
    check_config(cfg)
    return cfg


def run():
    frozen_config()
    if (OUT / 'rq1_validation.json').exists():
        raise RunError('outputs exist; use a new run id')
    T, t0 = {}, time.time()

    def lap(k):
        nonlocal t0
        T[k] = time.time() - t0
        t0 = time.time()
        print(f'{k}: {T[k]:.1f}s', flush=True)
    va, te, el, dis = I.persuade_validation(), I.persuade_test(), I.ellipse_test(), load_discourse()
    lap('load')
    r, reps, d = rq1(va, True)
    r['caveat'] = 'Selected-validation inference: conditional on fitted models selected on these essays; selection uncertainty not included. MAE is a separate supporting family.'
    save('rq1_validation.json', r); save_reps('rq1_validation', reps, d); lap('rq1_validation')
    r, reps, d = rq1(te, False)
    r['caveat'] = 'Descriptive extension on the historically exposed test set; exploratory 95% intervals; not a test of H1.'
    h = json.loads((ROOT / 'results/final_eval001/bootstrap.json').read_text())
    r['historical_M4_minus_M2_unchanged'] = {'source': 'results/final_eval001/bootstrap.json', 'primary': h['primary'], 'secondary_per_system_M2': h['secondary_per_system']['TEXT001-RIDGE-a1'],
                                             'note': 'October unstratified design; cited unchanged, not recomputed or replaced by the new exploratory per-model intervals'}
    save('rq1_test_extension.json', r); save_reps('rq1_test_extension', reps, d); lap('rq1_test_extension')
    h2, tr, reps, d = ellipse_all(el)
    save('rq2_h2.json', h2); save('rq3_traits.json', tr); save_reps('ellipse', reps, d); lap('rq2_h2+rq3_traits')
    save('rq2_errors.json', rq2_errors(el)); lap('rq2_errors')
    G, D, W = {}, {}, {}
    for p in ('main', 'supplement'):
        pn = in_panel(dis, p)
        G[p], D[p], reg, reps, d = panel_all(pn, p == 'main')
        save_reps(f'discourse_{p}', reps, d)
        if reg is not None:
            save('rq3_regression.json', reg)
        W[p], wr, wd = within_essay(pn)
        if wr:
            save_reps(f'within_{p}', wr, wd)
        lap(f'discourse_{p}')
    save('rq3_groups.json', G); save('rq3_discrimination.json', D); save('rq3_within_essay.json', W)
    c = costs()
    c['prompt_diagnostics_point_only'] = {'persuade_validation_qwk': prompt_qwk(va), 'persuade_test_qwk': prompt_qwk(te), 'ellipse_spearman': 'rq2_h2.json: secondary_promptwise_spearman_point_only'}
    save('costs_prompts.json', c); lap('costs_prompts')
    frozen_config()                                                            # code/config/input hashes unchanged at end of run
    save('timings.json', {'seconds': T, 'total_seconds': sum(T.values()), 'process': 'single process, CPU'})


def manifest():
    fs = sorted(p for base in (OUT, ROOT / 'figures/dec2026/ANA-001' / RUN_ID) for p in base.rglob('*') if p.is_file())
    m = {str(p.relative_to(ROOT)): {'sha256': sha256_file(p), 'bytes': p.stat().st_size} for p in fs}
    save('manifest.json', m)
    if len(I.load_manifest(str((OUT / 'manifest.json').relative_to(ROOT)), len(fs))) != I.verify(I.parse_manifest(m), list(m)):
        raise RunError('manifest count')
    print('manifest', len(fs), sha256_file(OUT / 'manifest.json'))


if __name__ == '__main__':
    {'freeze': freeze, 'run': run, 'manifest': manifest}[sys.argv[1]]()
