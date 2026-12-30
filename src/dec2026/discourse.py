"""XAI-001: controlled discourse sensitivity — eligibility, score-blind sampling, edits, controls and pilot scoring.

Protocol: EXPERIMENT_SPEC v1.0 E5 + A1 (+A2/A3); release docs/dec2026/claude_tasks/NEXT_BUNDLE_02.md; contract XAI-001.md.
Models: ACCEPTED SOURCE finalists only (RUN-001 selection.json): M2 TEXT001-RIDGE-a1 and M4 LR 2e-5 seeds 1-3 epoch 4.

FROZEN ALGORITHMS (fixed before any model scoring; no model output is read by any sampling/edit function)
* Eligibility (A1): manifest rows with status 'unique' (exact unique recovered span, rated Effective/Adequate/Ineffective,
  no overlap with another eligible rated span — those are status 'overlapping' and excluded). Rated spans overlapping
  Unannotated / label-ineligible rows with recovered offsets are RETAINED and flagged (source rows, status, type, chars).
  Development essays must join split_membership.csv exactly once; pilot = approved VALIDATION essays only; the excluded
  duplicate essay (A1.1; ID read from the local exclusion manifest) can never be eligible. Final panels use only approved test ids whose text hash equals the manifest.
* Sampling: eligible essays (>= 1 eligible element) stratified by (prompt, human holistic score). Hamilton allocation
  of n (largest remainder; remainder ties by stratum key); within a stratum, essays in the order of one global
  np.random.RandomState(42) permutation of the sorted eligible ids. Pilot n=30 (validation); main n=300 (test).
  Supplement = every eligible test essay with a within-type Effective+Ineffective pair; union deduplicated.
* Elements: all eligible elements if <= 6. Otherwise one reserved within-type E/I pair (first discourse type in sorted
  order having both; its first Effective and first Ineffective element by start offset), then the remaining elements
  ordered by SHA256('XAI-001-element:'+essay+':'+source_row) until 6.
* Target edit: delete text[start:end] of the verified recovered span; boundary join (only documented normalisation):
  left.rstrip(' \\t') + sep + right.lstrip(' \\t') with sep = '' if either side is empty or touches a newline, else ' '.
* Controls: k = whitespace words of the span; candidate windows = k consecutive whitespace tokens (\\S+) whose character
  interval does not overlap the target span. Tier 1 = windows with the same sentence-boundary profile as the target
  (starts at a sentence start, ends at a sentence end); tier 2 = the rest. Order each tier by
  SHA256('XAI-001-control:'+essay+':'+source_row+':'+first_word_index); take tier 1 first, then tier 2, until 3.
  Candidates whose edited text equals the target edit or an already chosen control (repeated wording) are skipped.
  Fewer than 3 candidates => 'insufficient_controls': no controls, element excluded from A (kept for D) with reason.
  Same join rule for controls. A target deletion that leaves no non-whitespace text (a single span covering the whole
  essay) cannot be scored: the element is kept with edit_status 'empty_after_deletion', no edits, excluded from D and A.
  Sentence start: preceded only by whitespace, or previous non-space char in .!? (after
  stripping closing quotes/brackets), or the gap before it contains a newline. Sentence end: symmetric.
* Endpoints: D = f(original) - f(target deleted); A = D - mean_j [f(original) - f(control_j)]; unclipped primary,
  clipped [1,6] diagnostic; M4 seed values kept, primary = mean over the three seeds.

Commands: build-pilot | build-final | score-pilot --device D | summarise-pilot
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .bundle01_common import (ROOT, BundleError, EXCLUDED_DEV_ESSAY, check_unique_ids, historical_import,
                              load_persuade_development, sha256_file, sha256_json, sha256_text, spec_hashes)

EFFECTIVENESS = ('Effective', 'Adequate', 'Ineffective')
CAP, PILOT_N, MAIN_N, SEED, N_CONTROLS = 6, 30, 300, 42, 3
MANIFESTS = {'train': ROOT / 'data/dec2026/persuade_train_span_manifest.jsonl',
             'test': ROOT / 'data/dec2026/persuade_test_span_manifest.jsonl'}
MEMBERSHIP = ROOT / 'data/splits/split_membership.csv'
TEST_PREPARED = ROOT / 'results/final_eval001/data/test_essays_prepared.csv'
# Public release: official PERSUADE test CSV location from the environment (see README); hash check unchanged.
TEST_RAW = ROOT / os.environ.get('PERSUADE_TEST_CSV', 'data/raw/persuade/persuade_corpus_2.0_test.csv')
TEST_RAW_SHA = '8b4cbbda471b313e5d11da10d4fc2659defa1a8f710639e98d011e1c7141d3a6'
DATA_OUT = ROOT / 'data/dec2026/xai001_v2'   # v1 (pilot only) superseded: built before the empty-edit rule
RES = ROOT / 'results/dec2026/XAI-001/xai001_pilot_v1'
RUN001_SELECTION = ROOT / 'results/dec2026/RUN-001/run001_20261206_v1/selection.json'
CLOSERS = '"\'”’)]}'
EDGE_WS = ' \t'


class DiscourseError(BundleError):
    """Integrity failure: stop and report."""


def write_new(path, obj) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x', encoding='utf-8') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
        f.write('\n')
    return sha256_file(path)


def write_jsonl_new(path, rows) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    return sha256_file(path)


def hkey(*parts) -> str:
    return hashlib.sha256(':'.join(map(str, parts)).encode('utf-8')).hexdigest()


# ------------------------------------------------------------------ eligibility (A1)
def read_manifest(split) -> dict:
    by = defaultdict(list)
    with open(MANIFESTS[split], encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            by[r['essay_id_comp']].append(r)
    return by


def eligible_elements(rows, text) -> list[dict]:
    """Eligible rated elements of ONE essay, with A1.2 overlap flags; verifies hashes and slices."""
    if not rows:
        return []
    if any(r['essay_sha256'] != sha256_text(text) for r in rows):
        raise DiscourseError(f'{rows[0]["essay_id_comp"]}: essay text hash differs from the span manifest')
    elig = [r for r in rows if r['status'] == 'unique']
    others = [r for r in rows if r['status'] in ('unannotated', 'missing_or_invalid_label') and r['start'] is not None]
    out = []
    for r in elig:
        if r['effectiveness'] not in EFFECTIVENESS or r['discourse_type'] == 'Unannotated':
            raise DiscourseError(f'row {r["source_row"]}: unique status with invalid label/type')
        s, e = int(r['start']), int(r['end'])
        if sha256_text(text[s:e]) != r['annotation_sha256']:
            raise DiscourseError(f'row {r["source_row"]}: recovered slice differs from the annotation')
        flags = [{'source_row': o['source_row'], 'status': o['status'], 'discourse_type': o['discourse_type'],
                  'overlap_chars': min(e, int(o['end'])) - max(s, int(o['start']))}
                 for o in others if max(s, int(o['start'])) < min(e, int(o['end']))]
        out.append({'essay_id_comp': r['essay_id_comp'], 'source_row': r['source_row'], 'discourse_type': r['discourse_type'],
                    'effectiveness': r['effectiveness'], 'start': s, 'end': e, 'annotation_sha256': r['annotation_sha256'],
                    'overlap_flags': flags})
    for i, a in enumerate(out):                       # A1.2: eligible rated spans never overlap each other
        for b in out[i + 1:]:
            if max(a['start'], b['start']) < min(a['end'], b['end']):
                raise DiscourseError(f'eligible rated spans overlap: rows {a["source_row"]}/{b["source_row"]}')
    return sorted(out, key=lambda x: (x['start'], x['source_row']))


def membership() -> dict:
    with open(MEMBERSHIP, encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    ids = [r['essay_id_comp'] for r in rows]
    check_unique_ids(ids)
    m = {r['essay_id_comp']: r for r in rows}
    if EXCLUDED_DEV_ESSAY in m:
        raise DiscourseError('excluded essay present in approved membership')
    return m


def development_essays(split='validation') -> dict:
    """Approved validation essays (A1.1): manifest essays joined to membership; text from the hash-checked loader."""
    mem = membership()
    man = read_manifest('train')
    df = load_persuade_development(split)
    texts = dict(zip(df['essay_id_comp'], df['full_text']))
    scores = dict(zip(df['essay_id_comp'], df['true_score']))
    prompts = dict(zip(df['essay_id_comp'], df['prompt_name']))
    joined = {e for e in man if e in mem}
    not_joined = sorted(set(man) - joined)
    if set(not_joined) != {EXCLUDED_DEV_ESSAY}:
        raise DiscourseError(f'manifest essays without exactly-one membership: {not_joined[:5]}')
    out = {}
    for e in sorted(joined):
        if mem[e]['split'] != split:
            continue
        if e not in texts:
            raise DiscourseError(f'{e}: validation member missing from the loader')
        out[e] = {'text': texts[e], 'score': int(scores[e]), 'prompt': prompts[e], 'rows': man[e]}
    if set(out) != set(texts):
        raise DiscourseError('validation manifest essays differ from approved validation essays')
    return {'essays': out, 'manifest_essays_not_in_membership': not_joined}


def test_essays() -> dict:
    """Approved official test essays: prepared texts (id + exact text hash), human score/prompt from the hash-verified
    raw official test file; must be disjoint from development and match the span-manifest text hashes."""
    import pandas as pd
    if sha256_file(TEST_RAW) != TEST_RAW_SHA:
        raise DiscourseError('official test file hash differs')
    prep = pd.read_csv(TEST_PREPARED, dtype=str, na_filter=False, usecols=['essay_id_comp', 'prompt_name', 'full_text',
                                                                            'exact_text_sha256'])
    lab = pd.read_csv(TEST_RAW, dtype=str, na_filter=False, usecols=['essay_id_comp', 'holistic_essay_score', 'prompt_name'])
    g = lab.groupby('essay_id_comp').agg(lambda s: sorted(set(s)))
    if (g['holistic_essay_score'].map(len) != 1).any() or (g['prompt_name'].map(len) != 1).any():
        raise DiscourseError('test essay records disagree on score/prompt')
    mem = membership()
    man = read_manifest('test')
    out = {}
    for _, r in prep.iterrows():
        e = r['essay_id_comp']
        if e in mem:
            raise DiscourseError(f'test essay {e} in development membership')
        if sha256_text(r['full_text']) != r['exact_text_sha256']:
            raise DiscourseError(f'{e}: prepared text hash mismatch')
        if g.loc[e, 'prompt_name'][0] != r['prompt_name']:
            raise DiscourseError(f'{e}: prompt mismatch')
        out[e] = {'text': r['full_text'], 'score': int(g.loc[e, 'holistic_essay_score'][0]), 'prompt': r['prompt_name'],
                  'rows': man.get(e, [])}
    if len(out) != 10402 or set(man) != set(out):
        raise DiscourseError('test essays differ from the approved 10,402 / span manifest')
    return {'essays': out}


# ------------------------------------------------------------------ sampling (score-blind with respect to models)
def stratified_sample(essays: dict, n: int, seed: int = SEED) -> list[str]:
    """essays: id -> {'prompt','score'}. Hamilton allocation by (prompt, score); RandomState(seed) order within strata."""
    ids = sorted(essays)
    if n > len(ids):
        raise DiscourseError('sample larger than the eligible pool')
    perm = np.random.RandomState(seed).permutation(len(ids))
    order = {ids[p]: k for k, p in enumerate(perm)}
    strata = defaultdict(list)
    for e in ids:
        strata[(essays[e]['prompt'], int(essays[e]['score']))].append(e)
    total = len(ids)
    quota = {k: n * len(v) / total for k, v in strata.items()}
    alloc = {k: int(math.floor(q)) for k, q in quota.items()}
    rest = n - sum(alloc.values())
    for k in sorted(strata, key=lambda k: (-(quota[k] - alloc[k]), str(k)))[:rest]:
        alloc[k] += 1
    out = []
    for k in sorted(strata, key=str):
        out += sorted(strata[k], key=order.get)[:alloc[k]]
    return sorted(out)


def has_ei_pair(elements) -> bool:
    t = defaultdict(set)
    for x in elements:
        t[x['discourse_type']].add(x['effectiveness'])
    return any({'Effective', 'Ineffective'} <= v for v in t.values())


def select_elements(essay_id, elements, cap=CAP) -> list[dict]:
    if len(elements) <= cap:
        return [dict(x, reserved_pair=False) for x in elements]
    reserved = []
    t = defaultdict(lambda: defaultdict(list))
    for x in elements:
        t[x['discourse_type']][x['effectiveness']].append(x)
    for typ in sorted(t):
        if t[typ]['Effective'] and t[typ]['Ineffective']:
            reserved = [min(t[typ]['Effective'], key=lambda x: x['start']), min(t[typ]['Ineffective'], key=lambda x: x['start'])]
            break
    rid = {x['source_row'] for x in reserved}
    rest = sorted((x for x in elements if x['source_row'] not in rid),
                  key=lambda x: hkey('XAI-001-element', essay_id, x['source_row']))
    chosen = [dict(x, reserved_pair=True) for x in reserved] + [dict(x, reserved_pair=False) for x in rest[:cap - len(reserved)]]
    return sorted(chosen, key=lambda x: x['start'])


# ------------------------------------------------------------------ edits and controls
def join(left: str, right: str) -> tuple[str, dict]:
    L, Rt = left.rstrip(EDGE_WS), right.lstrip(EDGE_WS)
    sep = '' if (not L or not Rt or L.endswith('\n') or Rt.startswith('\n') or L.endswith('\r') or Rt.startswith('\r')) else ' '
    return L + sep + Rt, {'left_ws_removed': len(left) - len(L), 'right_ws_removed': len(right) - len(Rt), 'separator': sep}


def delete(text: str, s: int, e: int) -> tuple[str, dict]:
    if not (0 <= s < e <= len(text)):
        raise DiscourseError('invalid deletion interval')
    new, j = join(text[:s], text[e:])
    eff_s, eff_e = s - j['left_ws_removed'], e + j['right_ws_removed']
    # integrity: only [eff_s, eff_e) changed, replaced by the separator
    if new != text[:eff_s] + j['separator'] + text[eff_e:]:
        raise DiscourseError('edit changed text outside the intended interval')
    return new, {**j, 'deleted_start': s, 'deleted_end': e, 'effective_start': eff_s, 'effective_end': eff_e,
                 'removed_chars': e - s, 'removed_words': len(text[s:e].split()),
                 'removed_sha256': sha256_text(text[s:e]), 'edited_sha256': sha256_text(new),
                 'relative_position': s / len(text), 'edited_words': len(new.split())}


def words(text):
    return [(m.start(), m.end()) for m in re.finditer(r'\S+', text)]


def at_sentence_start(text, s) -> bool:
    before = text[:s]
    if before.strip() == '':
        return True
    gap = before[len(before.rstrip()):]
    if '\n' in gap:
        return True
    prev = before.rstrip().rstrip(CLOSERS)
    return bool(prev) and prev[-1] in '.!?' and gap != ''


def at_sentence_end(text, e) -> bool:
    after = text[e:]
    if after.strip() == '':
        return True
    if '\n' in after[:len(after) - len(after.lstrip())]:
        return True
    last = text[:e].rstrip(CLOSERS)
    return bool(last) and last[-1] in '.!?'


def profile(text, s, e):
    return (at_sentence_start(text, s), at_sentence_end(text, e))


def choose_controls(text, essay_id, el, n=N_CONTROLS) -> dict:
    s, e = el['start'], el['end']
    k = len(text[s:e].split())
    w = words(text)
    target_prof = profile(text, s, e)
    tier1, tier2 = [], []
    for i in range(len(w) - k + 1):
        cs, ce = w[i][0], w[i + k - 1][1]
        if max(cs, s) < min(ce, e):
            continue
        (tier1 if profile(text, cs, ce) == target_prof else tier2).append((i, cs, ce))
    key = lambda c: hkey('XAI-001-control', essay_id, el['source_row'], c[0])
    seen = {delete(text, s, e)[1]['edited_sha256']}
    picked, skipped_duplicate = [], 0
    for tier, matched in ((tier1, True), (tier2, False)):
        for c in sorted(tier, key=key):
            if len(picked) == n:
                break
            h = delete(text, c[1], c[2])[1]['edited_sha256']
            if h in seen:                       # identical edited text (repeated wording): not a distinct control
                skipped_duplicate += 1
                continue
            seen.add(h)
            picked.append((c, matched))
    status = 'ok' if len(picked) == n else 'insufficient_controls'
    return {'target_words': k, 'target_profile': list(target_prof), 'candidates_tier1': len(tier1),
            'candidates_tier2': len(tier2), 'skipped_duplicate_edits': skipped_duplicate, 'status': status,
            'boundary_matched': sum(m for _, m in picked) if status == 'ok' else None,
            'controls': [{'first_word_index': c[0], 'start': c[1], 'end': c[2], 'boundary_matched': m}
                         for c, m in picked] if status == 'ok' else []}


def build_essay_edits(essay_id, info, elements, tok=None, chunker=None) -> tuple[dict, list[dict]]:
    """Edits for the selected elements of one essay. Returns (essay record, element records with edits)."""
    text = info['text']
    ess = {'essay_id_comp': essay_id, 'essay_sha256': sha256_text(text), 'prompt': info['prompt'],
           'human_score': info['score'], 'words': len(text.split()), 'chars': len(text)}
    if tok is not None:
        n_tok = len(tok.encode_content(text))
        ess.update({'subwords': n_tok, 'chunks': len(chunker(n_tok))})
    recs = []
    keep = ('essay_id_comp', 'source_row', 'discourse_type', 'effectiveness', 'start', 'end', 'annotation_sha256',
            'overlap_flags', 'reserved_pair')
    for el in elements:
        tgt_text, tgt = delete(text, el['start'], el['end'])
        if not tgt_text.strip():
            recs.append({**{k: el[k] for k in keep}, 'element_words': tgt['removed_words'], 'edit_status': 'empty_after_deletion',
                         'controls_status': 'not_applicable', 'controls_boundary_matched': None, 'edits': [],
                         'excluded_target': tgt, '_texts': []})
            continue
        ctl = choose_controls(text, essay_id, el)
        edits = [{'edit_id': f'{essay_id}:{el["source_row"]}:target', 'kind': 'target', **tgt,
                  'boundary_profile': list(profile(text, el['start'], el['end']))}]
        texts = [tgt_text]
        for j, c in enumerate(ctl['controls']):
            ct, cinfo = delete(text, c['start'], c['end'])
            if max(c['start'], el['start']) < min(c['end'], el['end']):
                raise DiscourseError('control overlaps target')
            if cinfo['removed_words'] != ctl['target_words']:
                raise DiscourseError('control word count differs from target')
            edits.append({'edit_id': f'{essay_id}:{el["source_row"]}:control{j + 1}', 'kind': f'control{j + 1}', **cinfo,
                          'boundary_matched': c['boundary_matched'], 'first_word_index': c['first_word_index']})
            texts.append(ct)
        if len({x['edited_sha256'] for x in edits}) != len(edits):
            raise DiscourseError('edits are not distinct')
        if tok is not None:
            for ed, t in zip(edits, texts):
                n = len(tok.encode_content(t))
                ed.update({'edited_subwords': n, 'removed_subwords': ess['subwords'] - n, 'edited_chunks': len(chunker(n)),
                           'chunk_change': ess['chunks'] - len(chunker(n))})
        mid = (el['start'] + el['end']) / 2 / len(text)
        recs.append({**{k: el[k] for k in keep}, 'element_words': ctl['target_words'], 'edit_status': 'ok', 'relative_position_mid': mid,
                     'boundary_disruption': int(not all(profile(text, el['start'], el['end']))),
                     'controls_status': ctl['status'], 'controls_boundary_matched': ctl['boundary_matched'],
                     'control_candidates': {'tier1': ctl['candidates_tier1'], 'tier2': ctl['candidates_tier2'],
                                            'skipped_duplicate_edits': ctl['skipped_duplicate_edits']},
                     'edits': edits, '_texts': texts})
    return ess, recs


def tokenizer_and_chunker():
    historical_import()
    from encoder001_tokenization import DirectTokenizer, chunk_sizes
    return DirectTokenizer(ROOT / 'data/tokenizers/microsoft__deberta-v3-base/spm.model'), chunk_sizes


def build_panel(essays: dict, ids: list[str], panel_of: dict, keep_texts: bool):
    tok, chunker = tokenizer_and_chunker()
    ess_out, el_out, txt_out = [], [], []
    for e in ids:
        info = essays[e]
        els = select_elements(e, eligible_elements(info['rows'], info['text']))
        er, recs = build_essay_edits(e, info, els, tok, chunker)
        er['panels'] = panel_of[e]
        er['n_eligible_elements'] = len(eligible_elements(info['rows'], info['text']))
        ess_out.append(er)
        for r in recs:
            texts = r.pop('_texts')
            el_out.append(r)
            if keep_texts:
                txt_out += [{'edit_id': ed['edit_id'], 'edited_sha256': ed['edited_sha256'], 'text': t}
                            for ed, t in zip(r['edits'], texts)]
    return ess_out, el_out, txt_out


def counts(elements) -> dict:
    return {'elements': len(elements), 'by_effectiveness': dict(Counter(x['effectiveness'] for x in elements)),
            'by_type': dict(Counter(x['discourse_type'] for x in elements)),
            'edit_status': dict(Counter(x['edit_status'] for x in elements)),
            'controls_status': dict(Counter(x['controls_status'] for x in elements)),
            'controls_boundary_matched': dict(Counter(str(x['controls_boundary_matched']) for x in elements)),
            'with_overlap_flags': sum(bool(x['overlap_flags']) for x in elements),
            'reserved_pair_elements': sum(x['reserved_pair'] for x in elements),
            'edits': sum(len(x['edits']) for x in elements)}


def frozen_algorithm_record() -> dict:
    return {'module': 'src/dec2026/discourse.py', 'module_sha256': sha256_file(ROOT / 'src/dec2026/discourse.py'),
            'docstring_contract': __doc__, 'protocol': spec_hashes(), 'seed': SEED, 'cap': CAP, 'n_controls': N_CONTROLS,
            'inputs_sha256': {str(p.relative_to(ROOT)): sha256_file(p) for p in (MANIFESTS['train'], MANIFESTS['test'],
                                                                                 MEMBERSHIP, TEST_PREPARED)}}


def cmd_build_pilot(_):
    out = DATA_OUT / 'pilot'
    if out.exists():
        raise DiscourseError(f'{out} exists')
    dev = development_essays('validation')
    pool = {e: v for e, v in dev['essays'].items() if eligible_elements(v['rows'], v['text'])}
    ids = stratified_sample(pool, PILOT_N)
    ess, els, txt = build_panel(pool, ids, {e: ['pilot'] for e in ids}, keep_texts=True)
    rec = {'panel': 'pilot', 'split': 'validation (approved membership)', 'eligible_pool_essays': len(pool),
           'validation_essays': len(dev['essays']), 'excluded_essay_never_eligible': EXCLUDED_DEV_ESSAY not in pool,
           'manifest_essays_not_in_membership': dev['manifest_essays_not_in_membership'],
           'sampled_ids_sha256': sha256_json(ids), 'essays': len(ess), 'counts': counts(els),
           'algorithm': frozen_algorithm_record(), 'built_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    rec['files'] = {'essays.jsonl': write_jsonl_new(out / 'essays.jsonl', ess),
                    'elements.jsonl': write_jsonl_new(out / 'elements.jsonl', els),
                    'edited_texts.jsonl': write_jsonl_new(out / 'edited_texts.jsonl', txt)}
    write_new(out / 'pilot_manifest.json', rec)
    print(json.dumps({k: rec[k] for k in ('eligible_pool_essays', 'essays', 'counts')}, indent=1))


def cmd_build_final(_):
    out = DATA_OUT / 'final'
    if out.exists():
        raise DiscourseError(f'{out} exists')
    te = test_essays()['essays']
    pool = {}
    for e, v in te.items():
        el = eligible_elements(v['rows'], v['text'])
        if el:
            pool[e] = dict(v, _pair=has_ei_pair(el))
    main = stratified_sample(pool, MAIN_N)
    supp = sorted(e for e, v in pool.items() if v['_pair'])
    panel_of = defaultdict(list)
    for e in main:
        panel_of[e].append('main')
    for e in supp:
        panel_of[e].append('supplement')
    ids = sorted(panel_of)
    ess, els, _ = build_panel(pool, ids, panel_of, keep_texts=False)
    m_els = [x for x in els if 'main' in panel_of[x['essay_id_comp']]]
    s_els = [x for x in els if 'supplement' in panel_of[x['essay_id_comp']]]
    rec = {'panel': 'final (main + supplement), score-blind; NOT scored in XAI-001', 'eligible_pool_essays': len(pool),
           'main_essays': len(main), 'supplement_essays': len(supp), 'overlap_main_supplement': len(set(main) & set(supp)),
           'unique_essays': len(ids), 'main_ids_sha256': sha256_json(main), 'supplement_ids_sha256': sha256_json(supp),
           'counts_unique': counts(els), 'counts_main': counts(m_els), 'counts_supplement': counts(s_els),
           'note': 'supplement is an enriched panel (all within-type E/I pair essays), not representative; edited texts '
                   'are regenerated deterministically from the recorded offsets and verified against edited_sha256',
           'algorithm': frozen_algorithm_record(), 'built_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    rec['files'] = {'essays.jsonl': write_jsonl_new(out / 'essays.jsonl', ess),
                    'elements.jsonl': write_jsonl_new(out / 'elements.jsonl', els)}
    write_new(out / 'final_manifest.json', rec)
    print(json.dumps({k: rec[k] for k in ('eligible_pool_essays', 'main_essays', 'supplement_essays',
                                          'overlap_main_supplement', 'unique_essays', 'counts_unique')}, indent=1))


# ------------------------------------------------------------------ pilot scoring (source finalists)
def source_identities() -> dict:
    sel = json.loads(RUN001_SELECTION.read_text())
    fi = sel['finalist_identities']
    return {'M2': fi['M2'], 'M4': fi['M4'], 'selection_sha256': sha256_file(RUN001_SELECTION)}


class M2Source:
    """Accepted source M2 (TEXT001-RIDGE-a1): historical saved-artifact arithmetic, with per-term decomposition."""

    def __init__(self, ident):
        import scipy.sparse as sp
        from sklearn.feature_extraction.text import CountVectorizer
        fit = ROOT / 'results/text001/fitted'
        for k, f in (('vocabulary', fit / 'vocabulary_terms.json'), ('idf', fit / 'idf.npy'),
                     ('TEXT001-RIDGE-a1_model', fit / 'TEXT001-RIDGE-a1_model.npz'),
                     ('vectorizer_config', ROOT / 'configs/text001/tfidf_vectorizer.json')):
            if sha256_file(f) != ident['artifacts_sha256'][k]:
                raise DiscourseError(f'source M2 artifact {f} differs from RUN-001 selection')
        self.terms = json.loads((fit / 'vocabulary_terms.json').read_text(encoding='utf-8'))
        self.idf = np.load(fit / 'idf.npy', allow_pickle=False)
        z = np.load(fit / 'TEXT001-RIDGE-a1_model.npz', allow_pickle=False)
        self.coef, self.intercept = z['coef'], float(z['intercept'])
        kw = json.loads((ROOT / 'configs/text001/tfidf_vectorizer.json').read_text())['kwargs']
        self.cv = CountVectorizer(vocabulary=self.terms, lowercase=kw['lowercase'], token_pattern=kw['token_pattern'],
                                  ngram_range=tuple(kw['ngram_range']), dtype=np.float64, strip_accents=kw['strip_accents'])
        self.sp = sp

    def features(self, texts):
        X = self.cv.transform(list(texts)).tocsr().astype(np.float64)
        X.data = 1.0 + np.log(X.data)
        X = X.multiply(self.idf[None, :]).tocsr()
        n = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
        n[n == 0] = 1.0
        return (self.sp.diags(1.0 / n) @ X).tocsr()

    def predict(self, texts):
        return np.asarray(self.features(texts) @ self.coef).ravel() + self.intercept

    def decomposition_error(self, texts) -> float:
        X = self.features(texts)
        contrib = X.multiply(self.coef[None, :]).tocsr()
        recon = np.asarray(contrib.sum(axis=1)).ravel() + self.intercept
        return float(np.abs(recon - self.predict(texts)).max())

    def difference_decomposition(self, original, edited) -> dict:
        """Exact linear split of D = f(original) - f(edited) into per-term coefficient * feature-change contributions.
        'direct' = terms whose raw count changed (removed n-grams, or n-grams created at the join); 'renormalisation' =
        terms whose count is unchanged but whose weight moved because the L2 norm changed. Diagnostic only: these are
        model-arithmetic contributions, not writing-quality labels."""
        X = self.features([original, edited])
        Xo, Xe = X[0], X[1]
        Co = self.cv.transform([original, edited]).tocsr()
        delta = (Xo - Xe).toarray().ravel() * self.coef
        changed = np.flatnonzero((Co[0] - Co[1]).toarray().ravel())
        D = float(self.predict([original])[0] - self.predict([edited])[0])
        direct = float(delta[changed].sum())
        total = float(delta.sum())
        return {'D': D, 'sum_contributions': total, 'abs_error': abs(total - D), 'direct': direct,
                'renormalisation': total - direct, 'terms_count_changed': int(len(changed))}


def m4_source_predictor(ident, seed, device):
    import torch
    historical_import()
    from encoder001_model import EssayRegressor, from_z, load_pretrained_encoder, predict_z
    from encoder001_pilot import device_sync
    tok, _ = tokenizer_and_chunker()
    run = ROOT / f'results/encoder001_runs/lr2e-5_seed{seed}'
    w = run / 'best_epoch_weights.pt'
    if sha256_file(w) != ident['weights_sha256'][f'seed{seed}']:
        raise DiscourseError(f'source M4 seed {seed} weights differ from RUN-001 selection')
    st = ident['standardiser'][f'seed{seed}']
    model = EssayRegressor(load_pretrained_encoder(ROOT / 'data/models/microsoft__deberta-v3-base', device='cpu',
                                                   dtype=torch.float32))
    model.load_state_dict(torch.load(w, map_location='cpu', weights_only=True))
    model.to(device)
    sync = device_sync(device)

    def predict(texts):
        ids = [tok.encode_content(t) for t in texts]                    # fresh tokenisation of every text
        z, info = predict_z(model, ids, 1, device, 510, sync)           # batch 1: prediction independent of co-batched texts
        return from_z(z, st['mean'], st['std']), info
    return predict


def regenerate(essay_text, edit) -> str:
    t, info = delete(essay_text, edit['deleted_start'], edit['deleted_end'])
    if info['edited_sha256'] != edit['edited_sha256']:
        raise DiscourseError(f'{edit["edit_id"]}: regenerated edit differs from the manifest')
    return t


def load_panel(d: Path):
    ess = [json.loads(l) for l in open(d / 'essays.jsonl', encoding='utf-8')]
    els = [json.loads(l) for l in open(d / 'elements.jsonl', encoding='utf-8')]
    return ess, els


def cmd_score_pilot(a):
    import resource
    import torch
    out = RES
    if out.exists():
        raise DiscourseError(f'{out} exists')
    pm = json.loads((DATA_OUT / 'pilot/pilot_manifest.json').read_text())
    for f, h in pm['files'].items():
        if sha256_file(DATA_OUT / 'pilot' / f) != h:
            raise DiscourseError(f'pilot manifest file {f} changed')
    ess, els = load_panel(DATA_OUT / 'pilot')
    dev = development_essays('validation')['essays']
    stored = {r['edit_id']: r for r in map(json.loads, open(DATA_OUT / 'pilot/edited_texts.jsonl', encoding='utf-8'))}
    texts, keys = [], []
    for e in ess:
        t = dev[e['essay_id_comp']]['text']
        if sha256_text(t) != e['essay_sha256']:
            raise DiscourseError('pilot essay text changed')
        texts.append(t)
        keys.append(('orig', e['essay_id_comp']))
    for el in els:
        if el['edit_status'] != 'ok':
            continue
        base = dev[el['essay_id_comp']]['text']
        for ed in el['edits']:
            t = regenerate(base, ed)
            if stored[ed['edit_id']]['text'] != t:
                raise DiscourseError('stored edited text differs from the regenerated one')
            texts.append(t)
            keys.append(('edit', ed['edit_id']))
    ident = source_identities()
    timing, preds = {}, {}
    t0 = time.perf_counter()
    m2 = M2Source(ident['M2'])
    preds['M2'] = m2.predict(texts)
    timing['M2'] = {'seconds': time.perf_counter() - t0, 'texts': len(texts), 'device': 'cpu'}
    dec_err = m2.decomposition_error(texts)
    orig_text = {e['essay_id_comp']: texts[i] for i, e in enumerate(ess)}
    m2_dec = {}
    for el in els:
        if el['edit_status'] != 'ok':
            continue
        ed = el['edits'][0]
        m2_dec[(el['essay_id_comp'], el['source_row'])] = m2.difference_decomposition(
            orig_text[el['essay_id_comp']], regenerate(orig_text[el['essay_id_comp']], ed))
    dec_D_err = max(v['abs_error'] for v in m2_dec.values())
    for s in (1, 2, 3):
        t0 = time.perf_counter()
        f = m4_source_predictor(ident['M4'], s, a.device)
        load = time.perf_counter() - t0
        t1 = time.perf_counter()
        p, info = f(texts)
        preds[f'M4_seed{s}'] = p
        timing[f'M4_seed{s}'] = {'load_seconds': load, 'inference_seconds': time.perf_counter() - t1, 'texts': len(texts),
                                 'chunks': info['n_chunks'], 'device': a.device, 'micro_batch': 1}
        del f
        if a.device == 'mps':
            torch.mps.empty_cache()
    for k, v in preds.items():
        if not np.isfinite(v).all():
            raise DiscourseError(f'{k}: non-finite prediction')
    idx = {k: i for i, k in enumerate(keys)}
    rows = []
    for el in els:
        if el['edit_status'] != 'ok':
            continue
        o = idx[('orig', el['essay_id_comp'])]
        for model, p in preds.items():
            f_o = p[o]
            f_t = p[idx[('edit', el['edits'][0]['edit_id'])]]
            ctrl = [p[idx[('edit', ed['edit_id'])]] for ed in el['edits'][1:]]
            D = f_o - f_t
            A = D - float(np.mean([f_o - c for c in ctrl])) if el['controls_status'] == 'ok' else None
            cl = lambda x: float(np.clip(x, 1, 6))
            Dc = cl(f_o) - cl(f_t)
            Ac = Dc - float(np.mean([cl(f_o) - cl(c) for c in ctrl])) if el['controls_status'] == 'ok' else None
            rows.append({'essay_id_comp': el['essay_id_comp'], 'source_row': el['source_row'], 'model': model,
                         'effectiveness': el['effectiveness'], 'discourse_type': el['discourse_type'],
                         'f_original': float(f_o), 'f_target_deleted': float(f_t), 'f_controls_deleted': [float(c) for c in ctrl],
                         'D': float(D), 'A': A, 'D_clipped_diag': Dc, 'A_clipped_diag': Ac,
                         'A_excluded_reason': None if el['controls_status'] == 'ok' else el['controls_status'],
                         **({'m2_D_decomposition': m2_dec[(el['essay_id_comp'], el['source_row'])]} if model == 'M2' else {})})
    out.mkdir(parents=True)
    import pandas as pd
    pr = pd.DataFrame({'key': [f'{a_}|{b_}' for a_, b_ in keys], **{k: v for k, v in preds.items()}})
    rec = {'predictions.csv': None, 'effects_per_model.jsonl': write_jsonl_new(out / 'effects_per_model.jsonl', rows)}
    with open(out / 'predictions.csv', 'x', encoding='utf-8', newline='') as f:
        pr.to_csv(f, index=False, lineterminator='\n', float_format='%.17g')
    rec['predictions.csv'] = sha256_file(out / 'predictions.csv')
    run = {'pilot_manifest_sha256': sha256_file(DATA_OUT / 'pilot/pilot_manifest.json'), 'source_identities': ident,
           'texts_scored': len(texts), 'originals': len(ess), 'edits': len(texts) - len(ess), 'timing': timing,
           'm2_decomposition_max_abs_error': dec_err,
           'm2_D_decomposition_max_abs_error': dec_D_err, 'process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
           'mps_driver_allocated_bytes_end': int(torch.mps.driver_allocated_memory()) if a.device == 'mps' else None,
           'files': rec, 'code_sha256': sha256_file(ROOT / 'src/dec2026/discourse.py'),
           'note': 'pilot on 30 approved validation essays; engineering/feasibility evidence, not a final XAI result'}
    write_new(out / 'pilot_run.json', run)
    print(json.dumps({k: run[k] for k in ('texts_scored', 'timing', 'm2_decomposition_max_abs_error',
                                          'm2_D_decomposition_max_abs_error')}, indent=1))


def cmd_summarise_pilot(_):
    rows = [json.loads(l) for l in open(RES / 'effects_per_model.jsonl', encoding='utf-8')]
    by = defaultdict(dict)
    for r in rows:
        by[(r['essay_id_comp'], r['source_row'])][r['model']] = r
    elem = []
    for (e, sr), d in by.items():
        m4 = [d[f'M4_seed{s}'] for s in (1, 2, 3)]
        a4 = [x['A'] for x in m4]
        elem.append({'essay_id_comp': e, 'source_row': sr, 'effectiveness': d['M2']['effectiveness'],
                     'discourse_type': d['M2']['discourse_type'], 'M2_D': d['M2']['D'], 'M2_A': d['M2']['A'],
                     'M4_D_seedmean': float(np.mean([x['D'] for x in m4])),
                     'M4_A_seedmean': float(np.mean(a4)) if None not in a4 else None,
                     'M4_D_seed_sd': float(np.std([x['D'] for x in m4], ddof=1))})
    summ = {}
    for model, dk, ak in (('M2', 'M2_D', 'M2_A'), ('M4 (mean of seeds)', 'M4_D_seedmean', 'M4_A_seedmean')):
        summ[model] = {}
        for cat in EFFECTIVENESS:
            xs = [x for x in elem if x['effectiveness'] == cat]
            A = [x[ak] for x in xs if x[ak] is not None]
            summ[model][cat] = {'n_elements': len(xs), 'n_with_A': len(A),
                                'D_mean': float(np.mean([x[dk] for x in xs])) if xs else None,
                                'A_mean': float(np.mean(A)) if A else None, 'A_median': float(np.median(A)) if A else None}
    write_jsonl_new(RES / 'effects_per_element.jsonl', elem)
    write_new(RES / 'pilot_summary.json', {'descriptive_only': True, 'by_model_and_effectiveness': summ,
                                           'note': '30-essay validation pilot; descriptive engineering check; no inference, '
                                                   'no AUROC/threshold; seed values preserved in effects_per_model.jsonl'})
    print(json.dumps(summ, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for c in ('build-pilot', 'build-final', 'summarise-pilot'):
        sub.add_parser(c)
    p = sub.add_parser('score-pilot')
    p.add_argument('--device', required=True)
    a = ap.parse_args(argv)
    {'build-pilot': cmd_build_pilot, 'build-final': cmd_build_final, 'score-pilot': cmd_score_pilot,
     'summarise-pilot': cmd_summarise_pilot}[a.cmd](a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
