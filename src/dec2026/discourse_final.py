"""XAI-002: execute the frozen discourse-sensitivity workload on the accepted xai001_v2 FINAL panels (source models).

Protocol: EXPERIMENT_SPEC v1.0 E5 + A1/A2/A3; contract docs/dec2026/claude_tasks/XAI-002.md; release FINAL_EXECUTION_BUNDLE.md;
acceptance reports/dec2026/reviews/RUN-002_XAI-001_review_v1.md. All sampling, element, edit, boundary and control
decisions come unchanged from data/dec2026/xai001_v2/final (built by the accepted, frozen src/dec2026/discourse.py, which
is imported read-only). Nothing here resamples, re-edits, retunes or reads test outcomes to change any choice.

* Inputs: final_manifest.json (accepted hash) and its essays/elements files (hashes from the manifest); essay texts from
  the hash-verified approved test source; every edit regenerated from offsets and checked against edited_sha256.
* Jobs: one job per unique text (375 originals + every edit of every scorable element). The SAME job list (ids + text
  hashes) is scored by every model: source M2 (TEXT001-RIDGE-a1) and source M4 LR2e-5 epoch4 seeds 1-3.
* M4: accepted XAI-001 path - fresh full-content tokenisation, chunk budget 510, eval mode, micro-batch 1.
* Shards of SHARD texts per model, immutable; a shard is reused on resume only if its model identity, job ids and text
  hashes all match; otherwise the run stops.
* Endpoints (accepted XAI-001 definitions): D = f(orig) - f(target deleted); A = D - mean_j [f(orig) - f(control_j)];
  unclipped primary, [1,6]-clipped diagnostics; per-seed raw values kept; primary M4 element value = mean of seeds.
  empty_after_deletion -> no D, no A; insufficient_controls -> D only. Counts are verified, not assumed.
* Equivalence: original-essay scores vs normal source inference = the frozen October FINAL-EVAL-001 test predictions
  (M2 TEXT001-RIDGE-a1; M4 lr2e-5 seeds, micro-batch 8). Tolerances: M2 1e-9; M4 1e-4 (micro-batch/padding and MPS).
* Net subword change = len(tokens(original)) - len(tokens(edited)) after fresh retokenisation of both texts; this is a
  net count change, not the isolated span's token count. Recomputed here and compared with the manifest values.

Commands: freeze | score --device D | effects | verify | summarise | manifest
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import discourse as X
from .bundle01_common import ROOT, BundleError, sha256_file, sha256_json, sha256_text, spec_hashes
from .run002 import _env, utc, write_new

RUN_ID = 'xai002_20261206_v1'
OUT = ROOT / 'results/dec2026/XAI-002' / RUN_ID
PANEL = ROOT / 'data/dec2026/xai001_v2/final'
PANEL_MANIFEST_SHA = '1406a82f0bf96f6b6081cbb72b58d5fe677a0e2dfb3e6b2bc7f071246c13aa25'
EXPECTED = {'essays': 375, 'elements': 2181, 'edits': 8597, 'empty_after_deletion': 1, 'insufficient_controls': 41}
HIST = ROOT / 'results/final_eval001/predictions'
HIST_FREEZE = ROOT / 'results/final_eval001/prediction_freeze.json'
MODELS = ('M2', 'M4_seed1', 'M4_seed2', 'M4_seed3')
SHARD = 500
TOL = {'M2': 1e-9, 'M4': 1e-4}
CODE_FILES = ('src/dec2026/discourse_final.py', 'src/dec2026/discourse.py', 'src/dec2026/bundle01_common.py',
              'src/dec2026/run002.py', 'src/encoder001_model.py', 'src/encoder001_tokenization.py', 'src/encoder001_pilot.py')


class XaiError(BundleError):
    """Integrity failure: stop and report."""


# ------------------------------------------------------------------ frozen inputs
def load_panel():
    if sha256_file(PANEL / 'final_manifest.json') != PANEL_MANIFEST_SHA:
        raise XaiError('final panel manifest differs from the accepted hash')
    man = json.loads((PANEL / 'final_manifest.json').read_text())
    for f, h in man['files'].items():
        if sha256_file(PANEL / f) != h:
            raise XaiError(f'panel file {f} differs from its manifest hash')
    ess = [json.loads(l) for l in open(PANEL / 'essays.jsonl', encoding='utf-8')]
    els = [json.loads(l) for l in open(PANEL / 'elements.jsonl', encoding='utf-8')]
    return man, ess, els


def audit_counts(ess, els) -> dict:
    c = {'essays': len(ess), 'elements': len(els), 'edits': sum(len(e['edits']) for e in els),
         'empty_after_deletion': sum(e['edit_status'] == 'empty_after_deletion' for e in els),
         'insufficient_controls': sum(e['controls_status'] == 'insufficient_controls' for e in els)}
    if c != EXPECTED:
        raise XaiError(f'panel counts {c} differ from the accepted counts {EXPECTED}')
    if len({(e['essay_id_comp'], e['source_row']) for e in els}) != len(els):
        raise XaiError('duplicate element records')
    if len({e['essay_id_comp'] for e in ess}) != len(ess) or {e['essay_id_comp'] for e in els} - {e['essay_id_comp'] for e in ess}:
        raise XaiError('essay/element membership inconsistent')
    return c


def build_jobs(ess, els, texts_by_essay):
    """Deterministic job list: originals in essay-file order, then edits in element-file order. Returns (jobs, texts)."""
    jobs, texts = [], []
    for e in ess:
        t = texts_by_essay[e['essay_id_comp']]
        if sha256_text(t) != e['essay_sha256']:
            raise XaiError(f'{e["essay_id_comp"]}: essay text differs from the panel')
        jobs.append({'job_id': f'orig:{e["essay_id_comp"]}', 'kind': 'original', 'essay_id_comp': e['essay_id_comp'],
                     'text_sha256': e['essay_sha256']})
        texts.append(t)
    for el in els:
        base = texts_by_essay[el['essay_id_comp']]
        if el['edit_status'] != 'ok':
            if el['edits']:
                raise XaiError('excluded element carries edits')
            continue
        for ed in el['edits']:
            t = X.regenerate(base, ed)                      # raises unless sha256(regenerated) == edited_sha256
            jobs.append({'job_id': ed['edit_id'], 'kind': ed['kind'], 'essay_id_comp': el['essay_id_comp'],
                         'text_sha256': ed['edited_sha256']})
            texts.append(t)
    if len({j['job_id'] for j in jobs}) != len(jobs):
        raise XaiError('duplicate job ids')
    return jobs, texts


def panel_texts(ess):
    te = X.test_essays()['essays']
    return {e['essay_id_comp']: te[e['essay_id_comp']]['text'] for e in ess}


def cmd_freeze(_):
    path = OUT / 'run_config.json'
    if path.exists():
        raise XaiError('run_config.json exists')
    man, ess, els = load_panel()
    counts = audit_counts(ess, els)
    jobs, texts = build_jobs(ess, els, panel_texts(ess))
    ident = X.source_identities()
    write_new(OUT / 'jobs.json', {'jobs': jobs, 'sha256_of_jobs': sha256_json(jobs)})
    cfg = {'run_id': RUN_ID, 'frozen_utc': utc(), 'protocol': spec_hashes(),
           'release': {p: sha256_file(ROOT / p) for p in ('docs/dec2026/claude_tasks/XAI-002.md',
                                                          'docs/dec2026/claude_tasks/FINAL_EXECUTION_BUNDLE.md',
                                                          'reports/dec2026/reviews/RUN-002_XAI-001_review_v1.md')},
           'code_sha256': {p: sha256_file(ROOT / p) for p in CODE_FILES},
           'panel': {'final_manifest_sha256': PANEL_MANIFEST_SHA, 'files': man['files'], 'counts': counts},
           'input_sha256': {str(p.relative_to(ROOT)): sha256_file(p) for p in
                            [X.RUN001_SELECTION, X.TEST_PREPARED, X.MANIFESTS['test'], X.MEMBERSHIP, HIST_FREEZE,
                             *(ROOT / f'results/encoder001_runs/lr2e-5_seed{s}/best_epoch_weights.pt' for s in (1, 2, 3)),
                             *(HIST / f'{n}_test_predictions.csv' for n in ('TEXT001-RIDGE-a1', 'lr2e-5_seed1',
                                                                             'lr2e-5_seed2', 'lr2e-5_seed3'))]},
           'external_input_sha256': {str(X.TEST_RAW): X.TEST_RAW_SHA},
           'source_identities': ident, 'jobs': {'n': len(jobs), 'sha256': sha256_json(jobs),
                                                'texts_sha256': sha256_json([sha256_text(t) for t in texts])},
           'settings': {'models': MODELS, 'shard': SHARD, 'm4_micro_batch': 1, 'chunk_budget': 510, 'tolerances': TOL,
                        'device_m4': 'mps', 'device_m2': 'cpu'},
           'environment': _env()}
    write_new(path, cfg)
    print(json.dumps({'frozen': sha256_file(path), 'jobs': len(jobs), 'counts': counts}, indent=1))


def frozen():
    cfg = json.loads((OUT / 'run_config.json').read_text())
    for p, h in {**cfg['code_sha256'], **cfg['input_sha256']}.items():
        if sha256_file(ROOT / p) != h:
            raise XaiError(f'{p} changed since freeze')
    return cfg


def prepared():
    cfg = frozen()
    man, ess, els = load_panel()
    audit_counts(ess, els)
    jobs, texts = build_jobs(ess, els, panel_texts(ess))
    if sha256_json(jobs) != cfg['jobs']['sha256'] or sha256_json([sha256_text(t) for t in texts]) != cfg['jobs']['texts_sha256']:
        raise XaiError('regenerated jobs differ from the frozen job list')
    return cfg, ess, els, jobs, texts


# ------------------------------------------------------------------ scoring (immutable verified shards)
def model_identity(cfg, model) -> dict:
    i = cfg['source_identities']
    if model == 'M2':
        return {'model': 'M2', 'config_id': i['M2']['config_id'], 'artifacts_sha256': i['M2']['artifacts_sha256']}
    s = int(model[-1])
    return {'model': model, 'weights_sha256': i['M4']['weights_sha256'][f'seed{s}'], 'standardiser': i['M4']['standardiser'][f'seed{s}'],
            'micro_batch': 1, 'chunk_budget': 510}


def shard_ok(path, ident, jobs_sl) -> bool:
    if not path.exists():
        return False
    d = json.loads(path.read_text())
    if d['identity'] != ident or d['job_ids'] != [j['job_id'] for j in jobs_sl] or \
            d['text_sha256'] != [j['text_sha256'] for j in jobs_sl] or len(d['predictions']) != len(jobs_sl) or \
            not np.isfinite(d['predictions']).all():
        raise XaiError(f'{path}: existing shard does not verify; refusing to reuse or overwrite')
    return True


def cmd_score(a):
    import torch
    cfg, ess, els, jobs, texts = prepared()
    n_sh = math.ceil(len(jobs) / SHARD)
    log = []
    for model in MODELS:
        ident = model_identity(cfg, model)
        pending = [k for k in range(n_sh) if not shard_ok(OUT / f'predictions/{model}/shard_{k:03d}.json', ident,
                                                         jobs[k * SHARD:(k + 1) * SHARD])]
        if not pending:
            log.append({'model': model, 'status': 'all shards verified existing'})
            continue
        t0 = time.perf_counter()
        if model == 'M2':
            m2 = X.M2Source(cfg['source_identities']['M2'])
            f = lambda ts: (m2.predict(ts), {'n_chunks': None})
            dev = 'cpu'
        else:
            f = X.m4_source_predictor(cfg['source_identities']['M4'], int(model[-1]), a.device)
            dev = a.device
        load = time.perf_counter() - t0
        for k in pending:
            sl = slice(k * SHARD, (k + 1) * SHARD)
            s0 = time.perf_counter()
            p, info = f(texts[sl])
            sec = time.perf_counter() - s0
            p = np.asarray(p, float)
            if not np.isfinite(p).all():
                raise XaiError(f'{model} shard {k}: non-finite predictions')
            write_new(OUT / f'predictions/{model}/shard_{k:03d}.json',
                      {'identity': ident, 'job_ids': [j['job_id'] for j in jobs[sl]],
                       'text_sha256': [j['text_sha256'] for j in jobs[sl]], 'predictions': p.tolist(),
                       'seconds': sec, 'chunks': info['n_chunks'], 'device': dev, 'utc': utc()})
            log.append({'model': model, 'shard': k, 'texts': len(p), 'seconds': sec, 'chunks': info['n_chunks']})
            print(f'{model} shard {k + 1}/{n_sh} {sec:.1f}s', flush=True)
        log.append({'model': model, 'load_seconds': load, 'device': dev})
        if model != 'M2':
            del f
            if a.device == 'mps':
                torch.mps.empty_cache()
    n = len(list(OUT.glob('score_invocation_*.json')))
    write_new(OUT / f'score_invocation_{n:03d}.json', {'log': log, 'utc': utc(), 'device': a.device,
                                                       'mps_driver_allocated_bytes_end':
                                                           int(torch.mps.driver_allocated_memory()) if a.device == 'mps' else None})


def load_predictions(cfg, jobs) -> dict:
    out = {}
    n_sh = math.ceil(len(jobs) / SHARD)
    for model in MODELS:
        ident = model_identity(cfg, model)
        vals = []
        for k in range(n_sh):
            path = OUT / f'predictions/{model}/shard_{k:03d}.json'
            if not shard_ok(path, ident, jobs[k * SHARD:(k + 1) * SHARD]):
                raise XaiError(f'{model}: shard {k} missing')
            vals += json.loads(path.read_text())['predictions']
        out[model] = np.asarray(vals, float)
    return out


# ------------------------------------------------------------------ effects
def element_effects(el, f_orig, f_target, f_ctrl) -> dict:
    cl = lambda x: float(np.clip(x, 1, 6))
    D = f_orig - f_target
    ok = el['controls_status'] == 'ok'
    A = D - float(np.mean([f_orig - c for c in f_ctrl])) if ok else None
    Dc = cl(f_orig) - cl(f_target)
    Ac = Dc - float(np.mean([cl(f_orig) - cl(c) for c in f_ctrl])) if ok else None
    return {'f_original': float(f_orig), 'f_target_deleted': float(f_target), 'f_controls_deleted': [float(c) for c in f_ctrl],
            'D': float(D), 'A': A, 'D_clipped_diag': Dc, 'A_clipped_diag': Ac,
            'A_excluded_reason': None if ok else el['controls_status']}


def cmd_effects(_):
    cfg, ess, els, jobs, texts = prepared()
    P = load_predictions(cfg, jobs)
    idx = {j['job_id']: k for k, j in enumerate(jobs)}
    panels = {e['essay_id_comp']: e['panels'] for e in ess}
    tok, chunker = X.tokenizer_and_chunker()
    m2 = X.M2Source(cfg['source_identities']['M2'])
    orig_text = {j['essay_id_comp']: texts[k] for k, j in enumerate(jobs) if j['kind'] == 'original'}
    orig_ntok = {e: len(tok.encode_content(t)) for e, t in orig_text.items()}
    rows, elem, sub_mismatch, dec_err = [], [], 0, 0.0
    for el in els:
        base = {k: el[k] for k in ('essay_id_comp', 'source_row', 'discourse_type', 'effectiveness', 'edit_status',
                                   'controls_status', 'controls_boundary_matched', 'element_words', 'reserved_pair')}
        base['panels'] = panels[el['essay_id_comp']]
        base['overlap_flagged'] = bool(el['overlap_flags'])
        if el['edit_status'] != 'ok':
            elem.append({**base, 'D_excluded_reason': el['edit_status'], 'A_excluded_reason': el['edit_status']})
            continue
        ids = [ed['edit_id'] for ed in el['edits']]
        o = idx[f'orig:{el["essay_id_comp"]}']
        tgt = el['edits'][0]
        net = orig_ntok[el['essay_id_comp']] - len(tok.encode_content(texts[idx[tgt['edit_id']]]))
        sub_mismatch += int(net != tgt['removed_subwords'])
        dec = m2.difference_decomposition(orig_text[el['essay_id_comp']], texts[idx[tgt['edit_id']]])
        dec_err = max(dec_err, dec['abs_error'])
        cov = {'element_words': el['element_words'], 'relative_position_mid': el['relative_position_mid'],
               'boundary_disruption': el['boundary_disruption'], 'removed_chars': tgt['removed_chars'],
               'net_subword_change': net, 'chunk_change': tgt['chunk_change']}
        per = {}
        for model in MODELS:
            p = P[model]
            r = element_effects(el, p[o], p[idx[ids[0]]], [p[idx[i]] for i in ids[1:]])
            per[model] = r
            rows.append({**base, **cov, 'model': model, **r, **({'m2_D_decomposition': dec} if model == 'M2' else {})})
        m4 = [per[f'M4_seed{s}'] for s in (1, 2, 3)]
        a4 = [x['A'] for x in m4]
        elem.append({**base, **cov, 'M2_D': per['M2']['D'], 'M2_A': per['M2']['A'],
                     'M4_D_seedmean': float(np.mean([x['D'] for x in m4])),
                     'M4_A_seedmean': None if None in a4 else float(np.mean(a4)),
                     'M4_D_seed_sd': float(np.std([x['D'] for x in m4], ddof=1)),
                     'M2_D_clipped_diag': per['M2']['D_clipped_diag'], 'M2_A_clipped_diag': per['M2']['A_clipped_diag'],
                     'M4_D_clipped_diag_seedmean': float(np.mean([x['D_clipped_diag'] for x in m4])),
                     'M4_A_clipped_diag_seedmean': None if None in a4 else float(np.mean([x['A_clipped_diag'] for x in m4])),
                     'D_excluded_reason': None, 'A_excluded_reason': per['M2']['A_excluded_reason']})
    X.write_jsonl_new(OUT / 'effects_per_model.jsonl', rows)
    X.write_jsonl_new(OUT / 'effects_per_element.jsonl', elem)
    import pandas as pd
    with open(OUT / 'predictions_long.csv', 'x', encoding='utf-8', newline='') as fh:
        pd.DataFrame({'job_id': [j['job_id'] for j in jobs], 'kind': [j['kind'] for j in jobs],
                      'essay_id_comp': [j['essay_id_comp'] for j in jobs], 'text_sha256': [j['text_sha256'] for j in jobs],
                      **{m: P[m] for m in MODELS}}).to_csv(fh, index=False, lineterminator='\n', float_format='%.17g')
    write_new(OUT / 'effects_record.json', {'per_model_rows': len(rows), 'elements': len(elem),
                                            'net_subword_change_mismatch_vs_manifest': sub_mismatch,
                                            'm2_D_decomposition_max_abs_error': dec_err,
                                            'effects_per_model_sha256': sha256_file(OUT / 'effects_per_model.jsonl'),
                                            'effects_per_element_sha256': sha256_file(OUT / 'effects_per_element.jsonl'),
                                            'predictions_long_sha256': sha256_file(OUT / 'predictions_long.csv')})
    print(json.dumps({'rows': len(rows), 'elements': len(elem), 'subword_mismatch': sub_mismatch, 'dec_err': dec_err}, indent=1))


# ------------------------------------------------------------------ verification
def cmd_verify(_):
    """Independent D/A recomputation from the long prediction table, original-score equivalence with the frozen
    October source test predictions, cross-model job identity and seed alignment."""
    import pandas as pd
    cfg, ess, els, jobs, texts = prepared()
    pr = pd.read_csv(OUT / 'predictions_long.csv', dtype={'essay_id_comp': str}, float_precision='round_trip')
    if pr['job_id'].tolist() != [j['job_id'] for j in jobs] or pr['text_sha256'].tolist() != [j['text_sha256'] for j in jobs]:
        raise XaiError('long predictions differ from the frozen job list')
    P = load_predictions(cfg, jobs)
    for m in MODELS:
        if not np.array_equal(pr[m].to_numpy(float), P[m]):
            raise XaiError(f'{m}: long table differs from shards')
    look = pr.set_index('job_id')
    rows = [json.loads(l) for l in open(OUT / 'effects_per_model.jsonl', encoding='utf-8')]
    maxdiff, n_A = 0.0, Counter()
    for r in rows:
        e, sr, m = r['essay_id_comp'], r['source_row'], r['model']
        fo = look.loc[f'orig:{e}', m]
        ft = look.loc[f'{e}:{sr}:target', m]
        cs = [look.loc[f'{e}:{sr}:control{j}', m] for j in (1, 2, 3) if f'{e}:{sr}:control{j}' in look.index]
        D = fo - ft
        maxdiff = max(maxdiff, abs(D - r['D']))
        if r['A'] is not None:
            if len(cs) != 3:
                raise XaiError('A present without three controls')
            maxdiff = max(maxdiff, abs((D - sum(fo - c for c in cs) / 3) - r['A']))
            n_A[m] += 1
        elif cs:
            raise XaiError('controls exist but A missing')
    if maxdiff > 1e-12:
        raise XaiError(f'independent D/A recomputation differs by {maxdiff}')
    # original-score equivalence vs frozen October test inference
    freeze = json.loads(HIST_FREEZE.read_text())['prediction_sha256']
    eq = {}
    for m, f in (('M2', 'TEXT001-RIDGE-a1'), ('M4_seed1', 'lr2e-5_seed1'), ('M4_seed2', 'lr2e-5_seed2'), ('M4_seed3', 'lr2e-5_seed3')):
        path = HIST / f'{f}_test_predictions.csv'
        if sha256_file(path) != freeze[path.name]:
            raise XaiError(f'{path.name} differs from the October freeze')
        h = pd.read_csv(path, dtype={'essay_id_comp': str}, float_precision='round_trip').set_index('essay_id_comp')['prediction_raw']
        d = np.array([abs(look.loc[f'orig:{e["essay_id_comp"]}', m] - h.loc[e['essay_id_comp']]) for e in ess])
        tol = TOL['M2'] if m == 'M2' else TOL['M4']
        eq[m] = {'historical_file': path.name, 'n': len(d), 'max_abs_diff': float(d.max()), 'mean_abs_diff': float(d.mean()),
                 'tolerance': tol, 'within_tolerance': bool(d.max() <= tol)}
        if d.max() > tol:
            raise XaiError(f'{m}: original scores differ from normal source inference by {d.max()}')
    n_el_ok = sum(el['edit_status'] == 'ok' for el in els)
    expect_A = sum(el['controls_status'] == 'ok' for el in els)
    if len(rows) != len(MODELS) * n_el_ok or any(n_A[m] != expect_A for m in MODELS):
        raise XaiError('missing effect rows or A counts differ across models')
    write_new(OUT / 'verification.json', {'independent_D_A_max_abs_diff': maxdiff, 'rows_checked': len(rows),
                                          'A_rows_per_model': dict(n_A), 'elements_with_D': n_el_ok,
                                          'elements_with_A': expect_A, 'original_equivalence': eq,
                                          'cross_model_job_identity': 'one frozen job list (ids + text hashes) per shard, '
                                                                      'verified for every model',
                                          'utc': utc()})
    print(json.dumps({'maxdiff': maxdiff, 'equivalence': eq}, indent=1))


# ------------------------------------------------------------------ descriptive summaries (no thresholds, no tests)
def describe(vals):
    v = np.asarray([x for x in vals if x is not None], float)
    if not len(v):
        return {'n': 0}
    return {'n': int(len(v)), 'mean': float(v.mean()), 'sd': float(v.std(ddof=1)) if len(v) > 1 else None,
            'median': float(np.median(v)), 'q25': float(np.quantile(v, .25)), 'q75': float(np.quantile(v, .75))}


def cmd_summarise(_):
    elem = [json.loads(l) for l in open(OUT / 'effects_per_element.jsonl', encoding='utf-8')]
    rows = [json.loads(l) for l in open(OUT / 'effects_per_model.jsonl', encoding='utf-8')]
    panels = {'main': lambda x: 'main' in x['panels'], 'supplement': lambda x: 'supplement' in x['panels'],
              'union_unique': lambda x: True}
    cats = X.EFFECTIVENESS
    coverage, effects, per_seed = {}, {}, {}
    for pn, sel in panels.items():
        xs = [x for x in elem if sel(x)]
        coverage[pn] = {'essays': len({x['essay_id_comp'] for x in xs}), 'elements': len(xs)}
        for c in cats:
            cx = [x for x in xs if x['effectiveness'] == c]
            coverage[pn][c] = {'elements': len(cx), 'with_D': sum(x['D_excluded_reason'] is None for x in cx),
                               'with_A': sum(x['A_excluded_reason'] is None for x in cx),
                               'excluded_empty_after_deletion': sum(x['edit_status'] == 'empty_after_deletion' for x in cx),
                               'excluded_from_A_insufficient_controls': sum(x['controls_status'] == 'insufficient_controls'
                                                                            for x in cx),
                               'overlap_flagged': sum(x['overlap_flagged'] for x in cx), 'by_type': dict(Counter(x['discourse_type'] for x in cx))}
            for model, keys in (('M2', ('M2_D', 'M2_A', 'M2_D_clipped_diag', 'M2_A_clipped_diag')),
                                ('M4_seed_mean', ('M4_D_seedmean', 'M4_A_seedmean', 'M4_D_clipped_diag_seedmean',
                                                  'M4_A_clipped_diag_seedmean'))):
                effects.setdefault(pn, {}).setdefault(model, {})[c] = {
                    name: describe([x.get(k) for x in cx]) for name, k in zip(('D', 'A', 'D_clipped_diag', 'A_clipped_diag'), keys)}
        for model in ('M4_seed1', 'M4_seed2', 'M4_seed3'):
            rx = [r for r in rows if r['model'] == model and sel(r)]
            per_seed.setdefault(pn, {})[model] = {c: {'D': describe([r['D'] for r in rx if r['effectiveness'] == c]),
                                                      'A': describe([r['A'] for r in rx if r['effectiveness'] == c])}
                                                  for c in cats}
    ledger = [{'essay_id_comp': x['essay_id_comp'], 'source_row': x['source_row'], 'effectiveness': x['effectiveness'],
               'discourse_type': x['discourse_type'], 'panels': x['panels'],
               'reason': x['edit_status'] if x['edit_status'] != 'ok' else x['controls_status'],
               'excluded_from': 'D and A' if x['edit_status'] != 'ok' else 'A only'}
              for x in elem if x['edit_status'] != 'ok' or x['controls_status'] != 'ok']
    out = {'descriptive_only': True, 'coverage': coverage, 'effects_seed_mean_primary': effects, 'effects_per_seed': per_seed,
           'failure_ledger': ledger, 'scoring_failures': 0,
           'note': 'main = representative score-stratified panel; supplement = enriched E/I-pair panel (not a population '
                   'estimate); union_unique counts each element once (the essay in both panels is not double-counted). '
                   'No thresholds, AUROC or inference here (ANA-001). Model sensitivity is not evidence of learning benefit.'}
    write_new(OUT / 'summary.json', out)
    print(json.dumps({'coverage': coverage, 'ledger': len(ledger)}, indent=1))


def cmd_manifest(_):
    files = sorted(p for p in OUT.rglob('*') if p.is_file() and p.name != 'manifest.json')
    write_new(OUT / 'manifest.json', {str(p.relative_to(ROOT)): sha256_file(p) for p in files})
    print(f'{len(files)} files')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for c in ('freeze', 'effects', 'verify', 'summarise', 'manifest'):
        sub.add_parser(c)
    sub.add_parser('score').add_argument('--device', required=True)
    a = ap.parse_args(argv)
    {'freeze': cmd_freeze, 'score': cmd_score, 'effects': cmd_effects, 'verify': cmd_verify, 'summarise': cmd_summarise,
     'manifest': cmd_manifest}[a.cmd](a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
