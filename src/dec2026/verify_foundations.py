"""COL-001 independent verifier for the frozen DEC-2026 data foundations.

Read-only with respect to every frozen/historical artifact. It re-derives the
critical facts with implementations deliberately different from
``foundations.py``/``audit_data.py`` (Decimal label parsing, regex-lookahead
occurrence counting, sweep-line overlap detection, exact-string shingles without
hashing, byte-level re-serialisation of frozen files) and compares them with the
persisted freeze. Only ``freeze_split`` is additionally *called* so that the
frozen membership can be shown to reproduce from the shipped code as well.

Run:  python -m dec2026.verify_foundations --out reports/dec2026/COL-001
Outputs (refuses to overwrite): verification.json, overlap_replay.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

# Public release: optional ELLIPSE staging copies (as passed to audit_data --ellipse-dir); was a fixed /tmp path.
STAGING = Path(os.environ.get('ELLIPSE_AUDIT_DIR', '/tmp'))

csv.field_size_limit(sys.maxsize)

# Spec v1.0 "Datasets and frozen data rules", transcribed independently of foundations.py.
SPEC_BLOCKED_PROMPTS = {
    'Distance learning', 'Grades for extracurricular activities', 'Community service',
    'Seeking multiple opinions', 'Cell phones at school', 'Mandatory extracurricular activities',
    'Summer projects'}
SPEC_FIELDS = ('Overall', 'Cohesion', 'Syntax', 'Vocabulary', 'Phraseology', 'Grammar', 'Conventions')
SPEC_LABELS = {'Effective', 'Adequate', 'Ineffective'}
EXPECTED = {'ellipse_retained': {'train': 3374, 'test': 2196},
            'partitions': {'train': 2683, 'validation': 691, 'test': 2196},
            'eligible_spans': {'train': 141399, 'test': 92098}, 'pair_test': 76,
            'preservation_files': 796, 'frozen_data_files': 10}


# ---------------------------------------------------------------- helpers
def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def text_sha(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def grid_check(raw):
    """String-level native-grid check with Decimal (no binary float rounding)."""
    if raw is None:
        return False, 'missing'
    s = raw.strip()
    if s == '':
        return False, 'empty'
    try:
        d = Decimal(s)
    except InvalidOperation:
        return False, 'unparseable'
    if not d.is_finite():
        return False, 'nonfinite'
    if d < 1 or d > 5:
        return False, 'out_of_range'
    if (d * 2) != (d * 2).to_integral_value():
        return False, 'off_grid'
    return True, 'ok'


def count_occurrences(text, needle):
    """Overlapping occurrence count via regex lookahead (independent of str.find chaining)."""
    return sum(1 for _ in re.finditer('(?=' + re.escape(needle) + ')', text))


def overlapping_indices(intervals):
    """Sweep line: return indices of half-open intervals that overlap any other."""
    order = sorted(range(len(intervals)), key=lambda i: intervals[i][0])
    active, marked = [], set()
    for i in order:
        s, e = intervals[i]
        active = [j for j in active if intervals[j][1] > s]
        if active:
            marked.add(i)
            marked.update(active)
        active.append(i)
    return marked


def expected_status(row, text):
    """Independent restatement of the spec's eligibility precedence (before overlap)."""
    if row['discourse_type'] == 'Unannotated':
        return 'unannotated'
    if row['discourse_effectiveness'] not in SPEC_LABELS:
        return 'missing_or_invalid_label'
    needle = row['discourse_text'].strip()
    if not needle:
        return 'empty'
    n = count_occurrences(text, needle)
    return 'not_found' if n == 0 else ('ambiguous' if n > 1 else 'unique')


def norm_ws(s):
    return ' '.join(s.split())


def norm_loose(s):
    return re.sub(r'[^a-z0-9]', '', s.lower())


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def round_half_up_fifth(n):
    """Validation size: half-up 20% bounded to [1, n-1] for n>=2, else 0 (Decimal arithmetic)."""
    if n < 2:
        return 0
    k = int((Decimal(n) / 5 + Decimal('0.5')).to_integral_value(rounding='ROUND_FLOOR'))
    return max(1, min(n - 1, k))


def check(results, name, ok, **detail):
    results[name] = {'pass': bool(ok), **detail}
    return ok


# ---------------------------------------------------------------- sections
def environment(root):
    env = {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
           'machine': platform.machine(), 'cwd': str(root),
           'venv': os.environ.get('VIRTUAL_ENV') or sys.prefix}
    for mod in ('pytest', 'numpy', 'pandas'):
        try:
            env[mod] = __import__(mod).__version__
        except Exception as exc:  # recorded, never fatal
            env[mod] = f'unavailable: {exc}'
    for key, cmd in [('cpu', ['sysctl', '-n', 'machdep.cpu.brand_string']),
                     ('memory_bytes', ['sysctl', '-n', 'hw.memsize'])]:
        try:
            env[key] = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
        except Exception as exc:
            env[key] = f'unavailable: {exc}'
    try:
        import spacy  # noqa: F401
        env['spacy'] = 'PRESENT (unexpected for COL-001)'
    except Exception:
        env['spacy'] = 'absent (expected; MOD-001 installs it)'
    return env


def hashes_section(root, manifest, res):
    out = {}
    tracked = ['docs/dec2026/EXPERIMENT_SPEC_v1.0.md', 'docs/dec2026/COLLABORATION_WORKFLOW.md',
               'docs/dec2026/claude_tasks/COL-001.md', 'src/dec2026/__init__.py',
               'src/dec2026/foundations.py', 'src/dec2026/audit_data.py', 'src/dec2026/verify_foundations.py',
               'tests/dec2026/test_foundations.py', 'tests/dec2026/test_foundations_hardening.py',
               'reports/dec2026/data_audit_manifest.json', 'reports/dec2026/preservation_before.json',
               'docs/final_eval001_inventory_frozen.json']
    out['foundation_files_sha256'] = {p: file_sha(root / p) for p in tracked if (root / p).exists()}
    check(res, 'audit_code_hash_matches_manifest',
          out['foundation_files_sha256']['src/dec2026/audit_data.py'] == manifest['code_sha256'],
          manifest=manifest['code_sha256'])

    # Frozen data: exact file set and hashes.
    data = root / 'data/dec2026'
    on_disk = {str(p.relative_to(root)) for p in data.rglob('*') if p.is_file() and p.name != '.DS_Store'}
    recorded = manifest['artifacts_sha256']
    mism = {p: {'recorded': h, 'actual': file_sha(root / p)} for p, h in recorded.items()
            if (root / p).exists() and file_sha(root / p) != h}
    check(res, 'frozen_data_hashes', not mism and on_disk == set(recorded)
          and len(recorded) == EXPECTED['frozen_data_files'],
          files=len(recorded), mismatches=mism, missing=sorted(set(recorded) - on_disk),
          unrecorded=sorted(on_disk - set(recorded)))

    # 796-file historical preservation inventory.
    pres = json.loads((root / 'reports/dec2026/preservation_before.json').read_text())
    bad, missing = [], []
    for p, h in pres.items():
        f = root / p
        if not f.exists():
            missing.append(p)
        elif file_sha(f) != h:
            bad.append(p)
    check(res, 'historical_preservation_796', len(pres) == EXPECTED['preservation_files'] and not bad and not missing,
          files=len(pres), mismatches=bad, missing=missing)

    # FINAL-EVAL-001 frozen inventory (artifacts, code, records).
    inv = json.loads((root / 'docs/final_eval001_inventory_frozen.json').read_text())
    inv_bad, n = [], 0
    for sec in ('artifacts_sha256', 'code_sha256', 'records_sha256'):
        for p, h in inv[sec].items():
            n += 1
            if not (root / p).exists() or file_sha(root / p) != h:
                inv_bad.append(p)
    # Pre-existing drift (before the 5 Dec preservation snapshot) is explained only if a byte-identical
    # frozen copy exists and the working file is AST-equivalent to it after removing docstrings.
    drift = {}
    for p in inv_bad:
        frozen_hash = {**inv['artifacts_sha256'], **inv['code_sha256'], **inv['records_sha256']}[p]
        copies = [str(c.relative_to(root)) for c in root.glob(f'publication/**/{Path(p).name}')
                  if file_sha(c) == frozen_hash]
        drift[p] = {'frozen_sha256': frozen_hash, 'working_sha256': file_sha(root / p) if (root / p).exists() else None,
                    'in_preservation_before_unchanged': p in pres and file_sha(root / p) == pres[p],
                    'byte_identical_frozen_copy': copies,
                    'ast_equivalent_ignoring_docstrings': bool(copies) and p.endswith('.py')
                    and _ast_sans_docstrings(root / p) == _ast_sans_docstrings(root / copies[0])}
    check(res, 'final_eval001_frozen_inventory', not inv_bad or all(
          d['in_preservation_before_unchanged'] and d['ast_equivalent_ignoring_docstrings'] for d in drift.values()),
          files=n, byte_mismatches=inv_bad, preexisting_drift=drift, not_hash_frozen=inv.get('not_hash_frozen'),
          note='pass = byte-identical, or pre-existing non-executable drift proven by AST equivalence to a frozen copy')
    return out


def _ast_sans_docstrings(path):
    import ast
    tree = ast.parse(Path(path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body \
                and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], 'value', None), ast.Constant) \
                and isinstance(node.body[0].value.value, str):
            node.body = node.body[1:] or [ast.Pass()]
    return ast.dump(tree, include_attributes=False)


def sources_section(root, manifest, res):
    """Raw source provenance against historical records."""
    out, gaps = {}, []
    hist = json.loads((root / 'results/partition_integrity.json').read_text())['files']
    for split, hkey in (('train', 'train'), ('test', 'test_csv')):
        rec = manifest['sources'][f'persuade_{split}']
        path = rec['path']
        actual = file_sha(path) if os.path.exists(path) else None
        out[f'persuade_{split}'] = {'path': path, 'actual': actual, 'manifest': rec['sha256'],
                                    'historical_2026_10_20': hist[hkey]['sha256'], 'historical_path': hist[hkey]['path']}
        check(res, f'persuade_{split}_source_hash', actual == rec['sha256'] == hist[hkey]['sha256'])
    for split in ('train', 'test'):
        rec = manifest['sources'][f'ellipse_{split}']
        raw = root / rec['path']
        actual = file_sha(raw)
        staged = STAGING / f'ellipse_{split}_audit.csv'
        staged_sha = file_sha(staged) if staged.exists() else None
        out[f'ellipse_{split}'] = {'raw': rec['path'], 'actual': actual, 'manifest': rec['sha256'],
                                   'staging_copy_/tmp': staged_sha, 'url': rec['url']}
        check(res, f'ellipse_{split}_raw_hash', actual == rec['sha256'] and staged_sha in (None, actual))
    zp = STAGING / 'ellipse_test_audit.zip'
    if zp.exists():
        import zipfile
        import zlib
        # The upstream zip is encrypted; compare the stored CRC-32 and size without extracting.
        raw_bytes = (root / manifest['sources']['ellipse_test']['path']).read_bytes()
        with zipfile.ZipFile(zp) as z:
            members = {i.filename: {'crc32': f'{i.CRC:08x}', 'size': i.file_size, 'encrypted': bool(i.flag_bits & 1)}
                       for i in z.infolist() if not i.is_dir()}
        raw_crc = {'crc32': f'{zlib.crc32(raw_bytes):08x}', 'size': len(raw_bytes)}
        out['ellipse_test_zip_/tmp'] = {'sha256': file_sha(zp), 'members': members, 'raw_test_csv': raw_crc}
        check(res, 'ellipse_test_zip_member_crc32_and_size_match_raw',
              any(m['crc32'] == raw_crc['crc32'] and m['size'] == raw_crc['size'] for m in members.values()),
              note='CRC-32 (not SHA-256) because the archive member is encrypted')
    gaps.append('ELLIPSE: no upstream commit SHA or publisher checksum was recorded at download (5 Dec 2026); '
                'the only pre-freeze record is the unversioned /tmp staging copy. Hash identity to the GitHub release '
                'cannot be shown offline. Recommend Codex records the upstream commit (no download made in COL-001).')
    gaps.append('ELLIPSE raw CSVs/rubric were staged in /tmp (volatile); data/dec2026/raw is now the only durable copy.')
    gaps.append('PERSUADE paths differ from Oct-2026 records; identity rests on SHA-256.')
    out['provenance_gaps'] = gaps
    return out


def labels_section(raw, res):
    out = {}
    all_ok = True
    for split, rows in raw.items():
        out[split] = {}
        for field in SPEC_FIELDS:
            reasons, values, cats = Counter(), Counter(), Counter()
            for r in rows:
                ok, why = grid_check(r.get(field))
                reasons[why] += 1
                values[r.get(field)] += 1
                if ok:
                    cats[int(Decimal(r[field].strip()) * 2) - 2] += 1
            ok_all = reasons == Counter({'ok': len(rows)})
            all_ok &= ok_all
            out[split][field] = {'records': len(rows), 'outcomes': dict(reasons),
                                 'observed_raw_strings': dict(sorted(values.items(), key=lambda kv: str(kv[0]))),
                                 'native_category_counts_0to8': {str(k): cats[k] for k in range(9)}}
    check(res, 'labels_native_grid_all_7_fields_both_releases', all_ok)
    return out


def ellipse_section(root, manifest, raw, source_texts, res):
    from .foundations import BLOCKED_PROMPTS, freeze_split  # called only for reproduction
    out = {}
    check(res, 'blocked_prompt_constant_matches_spec', set(BLOCKED_PROMPTS) == SPEC_BLOCKED_PROMPTS)
    data = root / 'data/dec2026'
    prompts = {s: Counter(r['prompt'] for r in rows) for s, rows in raw.items()}
    out['blocked_prompt_counts'] = {s: {p: prompts[s].get(p, 0) for p in sorted(SPEC_BLOCKED_PROMPTS)} for s in raw}
    check(res, 'every_blocked_prompt_present_by_exact_name',
          all(prompts[s].get(p, 0) > 0 for s in raw for p in SPEC_BLOCKED_PROMPTS))
    near_names = sorted({p for s in raw for p in prompts[s] if p not in SPEC_BLOCKED_PROMPTS and
                         any(norm_loose(p) == norm_loose(b) for b in SPEC_BLOCKED_PROMPTS)})
    check(res, 'no_spelling_variants_of_blocked_prompts_retained', not near_names, variants=near_names)

    ids = {s: [r['text_id_kaggle'] for r in rows] for s, rows in raw.items()}
    check(res, 'raw_ids_unique_and_disjoint', all(len(v) == len(set(v)) for v in ids.values())
          and not set(ids['train']) & set(ids['test']))
    retained = {s: [r for r in rows if r['prompt'] not in SPEC_BLOCKED_PROMPTS] for s, rows in raw.items()}
    out['retained'] = {s: len(v) for s, v in retained.items()}
    out['retained_prompts'] = {s: len({r['prompt'] for r in v}) for s, v in retained.items()}
    check(res, 'retained_counts_3374_2196', out['retained'] == EXPECTED['ellipse_retained']
          and out['retained_prompts'] == {'train': 37, 'test': 37}
          and {r['prompt'] for r in retained['train']} == {r['prompt'] for r in retained['test']})

    # Exclusion file = exactly the blocked-prompt rows.
    excl = json.loads((data / 'ellipse_exclusions.json').read_text())
    exp_ex = [{'id': r['text_id_kaggle'], 'official_split': s, 'prompt': r['prompt'], 'reason': 'shared_prompt'}
              for s in ('train', 'test') for r in raw[s] if r['prompt'] in SPEC_BLOCKED_PROMPTS]
    check(res, 'exclusions_file_exact', excl == exp_ex, entries=len(excl))

    # Frozen partitions: lineage and row-level identity to raw.
    frozen = {p: read_csv(data / f'ellipse_{p}.csv') for p in ('train', 'validation', 'test')}
    out['partitions'] = {p: len(v) for p, v in frozen.items()}
    raw_by_id = {r['text_id_kaggle']: (s, r) for s in raw for r in raw[s]}
    lineage_ok = all(raw_by_id[r['text_id_kaggle']][0] == ('test' if p == 'test' else 'train')
                     and raw_by_id[r['text_id_kaggle']][1] == r for p, rows in frozen.items() for r in rows)
    check(res, 'partition_counts_2683_691_2196', out['partitions'] == EXPECTED['partitions'])
    check(res, 'partition_rows_identical_to_raw_and_official_lineage', lineage_ok)
    check(res, 'train_plus_validation_equals_retained_train',
          sorted(r['text_id_kaggle'] for p in ('train', 'validation') for r in frozen[p])
          == sorted(r['text_id_kaggle'] for r in retained['train'])
          and sorted(r['text_id_kaggle'] for r in frozen['test']) == sorted(r['text_id_kaggle'] for r in retained['test']))
    # Disjointness: IDs, exact, whitespace-normalised and loose texts.
    dis = {}
    for name, fn in (('id', lambda r: r['text_id_kaggle']), ('exact', lambda r: r['full_text']),
                     ('normalised', lambda r: norm_ws(r['full_text'])), ('loose', lambda r: norm_loose(r['full_text']))):
        keys = [fn(r) for rows in frozen.values() for r in rows]
        dis[name] = len(keys) - len(set(keys))
    check(res, 'partitions_disjoint_ids_and_texts', not any(dis.values()), duplicate_keys=dis)

    # Source overlap: retained none; excluded matches reproduce manifest counts.
    s_norm = {norm_ws(t) for t in source_texts.values()}
    s_loose = {norm_loose(t) for t in source_texts.values()}
    s_exact = set(source_texts.values())
    src = {}
    for s in raw:
        src[s] = {'normalised_matches_all_rows': sum(norm_ws(r['full_text']) in s_norm for r in raw[s]),
                  'retained_exact': sum(r['full_text'] in s_exact for r in retained[s]),
                  'retained_normalised': sum(norm_ws(r['full_text']) in s_norm for r in retained[s]),
                  'retained_loose': sum(norm_loose(r['full_text']) in s_loose for r in retained[s]),
                  'matching_rows_in_blocked_prompts': sum(norm_ws(r['full_text']) in s_norm and
                                                          r['prompt'] in SPEC_BLOCKED_PROMPTS for r in raw[s])}
    out['persuade_exact_duplicate_screen'] = src
    check(res, 'no_retained_exact_or_normalised_persuade_duplicates',
          all(v['retained_exact'] == v['retained_normalised'] == v['retained_loose'] == 0 for v in src.values())
          and all(src[s]['normalised_matches_all_rows'] == manifest['ellipse'][s]['exact_normalised_matches_before']
                  for s in src))

    # Split regeneration: (a) shipped freeze_split, (b) independent allocation rule.
    shipped, exc = freeze_split(retained['train'])
    shuffled = list(retained['train'])
    random.Random(7).shuffle(shuffled)
    shipped2, _ = freeze_split(shuffled)
    frozen_member = {r['text_id_kaggle']: p for p in ('train', 'validation') for r in frozen[p]}
    strata = defaultdict(list)
    for r in retained['train']:
        strata[(r['prompt'], Decimal(r['Overall'].strip()))].append(r['text_id_kaggle'])
    indep, singles, rule_ok = {}, [], True
    for key in sorted(strata):
        members = sorted(strata[key], key=lambda i: hashlib.sha256(f'42:{i}'.encode()).digest())
        k = round_half_up_fifth(len(members))
        if len(members) == 1:
            singles.append({'prompt': key[0], 'score': float(key[1])})
        for pos, i in enumerate(members):
            indep[i] = 'validation' if pos < k else 'train'
        rule_ok &= sum(frozen_member[i] == 'validation' for i in members) == k
    check(res, 'split_regenerates_with_shipped_code', shipped == frozen_member == shipped2)
    check(res, 'split_regenerates_with_independent_rule', indep == frozen_member and rule_ok)
    check(res, 'singleton_strata_in_training_and_recorded',
          all(frozen_member[strata[(s['prompt'], Decimal(str(s['score'])))][0]] == 'train' for s in singles)
          and [{'prompt': e['prompt'], 'score': e['score']} for e in manifest['split_exceptions']] == singles,
          singleton_strata=len(singles), strata=len(strata))
    out['strata'] = {'count': len(strata), 'singletons': len(singles),
                     'n2_strata': sum(len(v) == 2 for v in strata.values())}

    # Byte-level reproduction of the frozen partition CSVs, membership and exclusion JSON.
    def csv_bytes(rows):
        buf = io.StringIO(newline='')
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
        return buf.getvalue().encode('utf-8')
    parts = {'train': [], 'validation': [], 'test': sorted(retained['test'], key=lambda r: r['text_id_kaggle'])}
    for r in retained['train']:
        parts[indep[r['text_id_kaggle']]].append(r)
    for p in ('train', 'validation'):
        parts[p].sort(key=lambda r: r['text_id_kaggle'])
    regen = {f'data/dec2026/ellipse_{p}.csv': hashlib.sha256(csv_bytes(rows)).hexdigest() for p, rows in parts.items()}
    membership = [{'id': r['text_id_kaggle'], 'split': p, 'prompt': r['prompt'], 'text_sha256': text_sha(r['full_text'])}
                  for p, rows in parts.items() for r in rows]
    js = lambda v: (json.dumps(v, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
    regen['data/dec2026/ellipse_membership.json'] = hashlib.sha256(js(membership)).hexdigest()
    regen['data/dec2026/ellipse_exclusions.json'] = hashlib.sha256(js(exp_ex)).hexdigest()
    regen_bad = {k: v for k, v in regen.items() if manifest['artifacts_sha256'][k] != v}
    check(res, 'membership_and_partition_bytes_reproduce_in_memory', not regen_bad, regenerated=regen, mismatches=regen_bad)
    out['membership_sha256_sorted_id_split'] = text_sha('\n'.join(f'{m["id"]}\t{m["split"]}' for m in
                                                                 sorted(membership, key=lambda m: m['id'])))
    return out, {p: rows for p, rows in frozen.items()}


def spans_section(root, manifest, res, source_rows):
    out = {}
    hist = {r['essay_id_comp']: r['split'] for r in read_csv(root / 'data/splits/split_membership.csv')}
    for split, rows in source_rows.items():
        texts, info = {}, {}
        disc_ids = Counter()
        embedded_newline_records = 0
        for i, r in enumerate(rows, 2):
            texts.setdefault(r['essay_id_comp'], set()).add(r['full_text'])
            disc_ids[r['discourse_id']] += 1
            embedded_newline_records += ('\n' in r['full_text'] or '\n' in r['discourse_text'])
        inconsistent = [e for e, t in texts.items() if len(t) != 1]
        man = {}
        dup_rows = 0
        with open(root / f'data/dec2026/persuade_{split}_span_manifest.jsonl', encoding='utf-8') as f:
            for line in f:
                m = json.loads(line)
                dup_rows += m['source_row'] in man
                man[m['source_row']] = m
        rownums_ok = sorted(man) == list(range(2, len(rows) + 2)) and not dup_rows
        field_mism, slice_mism, status_mism, offset_none_bad = 0, 0, Counter(), 0
        exp_status = {}
        by_essay = defaultdict(list)
        for i, r in enumerate(rows, 2):
            m = man.get(i)
            text = next(iter(texts[r['essay_id_comp']]))
            if m is None:
                continue
            if (m['essay_id_comp'], m['discourse_type'], m['effectiveness'], m['supplied_start'], m['supplied_end'],
                m['annotation_sha256'], m['essay_sha256']) != (
                    r['essay_id_comp'], r['discourse_type'], r['discourse_effectiveness'], r['discourse_start'],
                    r['discourse_end'], text_sha(r['discourse_text'].strip()), text_sha(text)):
                field_mism += 1
            st = expected_status(r, text)
            exp_status[i] = st
            if st == 'unique':
                needle = r['discourse_text'].strip()
                by_essay[r['essay_id_comp']].append((i, text.index(needle), text.index(needle) + len(needle)))
        for eid, spans in by_essay.items():
            for k in overlapping_indices([(s, e) for _, s, e in spans]):
                exp_status[spans[k][0]] = 'overlapping'
        recovered_eq_supplied = 0
        for i, r in enumerate(rows, 2):
            m = man.get(i)
            if m is None:
                continue
            if m['status'] != exp_status[i]:
                status_mism[f'{exp_status[i]}->{m["status"]}'] += 1
            if m['status'] == 'unique':
                text = next(iter(texts[r['essay_id_comp']]))
                if text[m['start']:m['end']] != r['discourse_text'].strip():  # direct string equality
                    slice_mism += 1
                recovered_eq_supplied += (str(m['start']), str(m['end'])) == (r['discourse_start'], r['discourse_end'])
            if m['status'] in ('empty', 'not_found', 'ambiguous') and (m['start'], m['end']) != (None, None):
                offset_none_bad += 1
        statuses = Counter(exp_status.values())
        labels = Counter(r['discourse_effectiveness'] for i, r in enumerate(rows, 2) if exp_status[i] == 'unique')
        types = defaultdict(lambda: defaultdict(set))
        for i, r in enumerate(rows, 2):
            if exp_status[i] == 'unique':
                types[r['essay_id_comp']][r['discourse_type']].add(r['discourse_effectiveness'])
        pairs = sorted(e for e, t in types.items() if any({'Effective', 'Ineffective'} <= v for v in t.values()))
        summ = manifest['spans'][split]
        # Observation: eligible spans overlapping recovered positions of label-excluded/unannotated spans.
        cross = 0
        unique_pos = defaultdict(list)
        for i, r in enumerate(rows, 2):
            m = man[i]
            if m['start'] is not None and exp_status[i] in ('unique', 'unannotated', 'missing_or_invalid_label'):
                unique_pos[r['essay_id_comp']].append((exp_status[i], m['start'], m['end']))
        for eid, sp in unique_pos.items():
            el = [x for x in sp if x[0] == 'unique']
            ot = [x for x in sp if x[0] != 'unique']
            cross += sum(any(max(a[1], b[1]) < min(a[2], b[2]) for b in ot) for a in el)
        out[split] = {
            'csv_records': len(rows), 'manifest_records': len(man), 'essays': len(texts),
            'inconsistent_essay_groups': len(inconsistent),
            'discourse_id_duplicated_values': sum(v > 1 for v in disc_ids.values()),
            'records_with_embedded_newlines': embedded_newline_records,
            'independent_statuses': dict(statuses), 'manifest_summary_statuses': summ['statuses'],
            'independent_eligible_labels': dict(labels), 'eligible_essays': len(types),
            'field_mismatches': field_mism, 'status_mismatches': dict(status_mism),
            'eligible_slice_mismatches': slice_mism, 'excluded_with_offsets': offset_none_bad,
            'eligible_recovered_equals_supplied_offsets': recovered_eq_supplied,
            'eligible_overlapping_unannotated_or_label_excluded_positions': cross,
            'pair_eligible_essays': len(pairs)}
        check(res, f'spans_{split}_source_record_numbers', rownums_ok and len(man) == len(rows),
              note='source_row = csv.DictReader record index + 2 (header is record 1); not physical lines')
        check(res, f'spans_{split}_fields_and_hashes_match_source', field_mism == 0 and not inconsistent)
        check(res, f'spans_{split}_statuses_independently_reproduced', not status_mism and statuses == Counter(summ['statuses']))
        check(res, f'spans_{split}_every_eligible_slice_equals_annotation', slice_mism == 0 and offset_none_bad == 0,
              eligible=statuses['unique'])
        check(res, f'spans_{split}_eligible_count', statuses['unique'] == EXPECTED['eligible_spans'][split]
              and dict(labels) == summ['eligible_labels'] and len(types) == summ['eligible_essays'])
        check(res, f'spans_{split}_pair_essays_reproduced', pairs == sorted(summ['within_type_extreme_pair_essays'])
              and (split != 'test' or len(pairs) == EXPECTED['pair_test']))
        if split == 'train':
            extra = sorted(set(texts) - set(hist))
            out[split]['essays_not_in_historical_dev_membership'] = extra
            out[split]['historical_dev_membership'] = dict(Counter(hist.values()))
            check(res, 'persuade_train_manifest_covers_historical_dev_pool', set(hist) <= set(texts),
                  extra_raw_essays=extra)
    return out


def shingle_set(text):
    w = re.findall(r'\w+', text.casefold())
    return {' '.join(w[i:i + 5]) for i in range(len(w) - 4)}


def overlap_replay(source_texts, frozen, res):
    """Exact-string 5-gram replay of the full near-duplicate screen (no hashing, no sampling)."""
    t0 = time.time()
    targets = [(p, r['text_id_kaggle'], shingle_set(r['full_text'])) for p in ('train', 'validation', 'test')
               for r in frozen[p]]
    inv = defaultdict(list)
    for idx, (_, _, sh) in enumerate(targets):
        for s in sh:
            inv[s].append(idx)

    def scan(name, queries, allowed):
        flags, best, compared = [], [], 0
        for qid, a in queries:
            counts = Counter(j for s in a for j in inv.get(s, ()) if targets[j][0] in allowed)
            for j, n in counts.items():
                compared += 1
                b = targets[j][2]
                union = len(a) + len(b) - n
                jac = n / union if union else 0.0
                small = min(len(a), len(b))
                con = n / small if small else 0.0
                rec = {'query': qid, 'target': f'{targets[j][0]}:{targets[j][1]}', 'shared': n,
                       'query_shingles': len(a), 'target_shingles': len(b), 'jaccard': round(jac, 6),
                       'containment': round(con, 6)}
                if jac >= .8 or (small >= 50 and con >= .9):
                    flags.append(rec)
                best.append(rec)
                if len(best) > 400:
                    best = sorted(best, key=lambda x: (-x['containment'], -x['jaccard']))[:20]
        best = sorted(best, key=lambda x: (-x['containment'], -x['jaccard']))[:20]
        return {'comparison': name, 'queries': len(queries), 'candidate_pairs_sharing_a_shingle': compared,
                'flags': flags, 'top20_by_containment': best,
                'max_jaccard': max((b['jaccard'] for b in best), default=0.0)}
    src_q = [(f'persuade_{s}:{e}', shingle_set(t)) for (s, e), t in source_texts.items()]
    runs = [scan('persuade(train+test) vs ellipse retained(train+validation+test)', src_q,
                 {'train', 'validation', 'test'})]
    del src_q
    runs.append(scan('ellipse test vs ellipse official train (train+validation)',
                     [(f'test:{e}', sh) for p, e, sh in targets if p == 'test'], {'train', 'validation'}))
    runs.append(scan('SUPPLEMENTARY ellipse validation vs ellipse train (not in audit_data.py)',
                     [(f'validation:{e}', sh) for p, e, sh in targets if p == 'validation'], {'train'}))
    for r in runs:
        r['max_jaccard'] = max([x['jaccard'] for x in r['top20_by_containment']] + [0.0])
    flags_main = sum(len(r['flags']) for r in runs[:2])
    check(res, 'near_duplicate_replay_zero_flags_matches_manifest', flags_main == 0,
          flags_by_comparison={r['comparison']: len(r['flags']) for r in runs},
          source_essays=len(source_texts), target_essays=len(targets))
    return {'definition': 'casefolded \\w+ tokens; contiguous word 5-grams as exact strings; '
                          'flag if Jaccard>=.80 or (min shingles>=50 and containment>=.90); full enumeration '
                          'via inverted index over all targets', 'seconds': round(time.time() - t0, 1),
            'source_essays': len(source_texts), 'target_essays': len(targets), 'runs': runs}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--out', required=True)
    ap.add_argument('--skip-overlap', action='store_true')
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vpath, opath = out / 'verification.json', out / 'overlap_replay.json'
    for p in (vpath, opath):
        if p.exists():
            raise FileExistsError(f'{p} exists; use a new output directory')
    t0 = time.time()
    manifest = json.loads((root / 'reports/dec2026/data_audit_manifest.json').read_text())
    res = {}
    result = {'task': 'COL-001', 'protocol': 'docs/dec2026/EXPERIMENT_SPEC_v1.0.md',
              'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              'command': ' '.join([sys.executable, '-m', 'dec2026.verify_foundations'] + (argv or sys.argv[1:])),
              'environment': environment(root)}
    result['hashes'] = hashes_section(root, manifest, res)
    result['sources'] = sources_section(root, manifest, res)
    raw = {s: read_csv(root / f'data/dec2026/raw/ellipse_{s}.csv') for s in ('train', 'test')}
    result['labels'] = labels_section(raw, res)
    source_rows, source_texts = {}, {}
    for s in ('train', 'test'):
        source_rows[s] = read_csv(manifest['sources'][f'persuade_{s}']['path'])
        for r in source_rows[s]:
            source_texts.setdefault((s, r['essay_id_comp']), r['full_text'])
    result['ellipse'], frozen = ellipse_section(root, manifest, raw, source_texts, res)
    result['spans'] = spans_section(root, manifest, res, source_rows)
    del source_rows
    if not a.skip_overlap:
        rep = overlap_replay(source_texts, frozen, res)
        opath.write_text(json.dumps(rep, indent=2) + '\n')
        result['overlap_replay'] = {'path': str(opath), 'sha256': file_sha(opath), 'seconds': rep['seconds'],
                                    'flags': {r['comparison']: len(r['flags']) for r in rep['runs']},
                                    'max_jaccard': {r['comparison']: r['max_jaccard'] for r in rep['runs']},
                                    'max_containment': {r['comparison']: (r['top20_by_containment'] or [{}])[0].get('containment', 0)
                                                        for r in rep['runs']}}
    result['checks'] = res
    result['all_checks_pass'] = all(v['pass'] for v in res.values())
    result['seconds'] = round(time.time() - t0, 1)
    result['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    vpath.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str) + '\n')
    print(json.dumps({'all_checks_pass': result['all_checks_pass'],
                      'failed': [k for k, v in res.items() if not v['pass']], 'seconds': result['seconds']}))
    return 0 if result['all_checks_pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
