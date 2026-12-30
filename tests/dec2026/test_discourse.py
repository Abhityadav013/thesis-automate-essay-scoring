"""XAI-001 tests: edit integrity, boundary join, word-count-matched controls with no target overlap, determinism,
split exclusion, A1 overlap handling, all effectiveness categories, element cap/reserved pair, failure paths, and the
exact M2 linear decomposition. CPU only; no model is trained and no test edit is scored."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pytest
from dec2026 import discourse as X
from dec2026.bundle01_common import sha256_text

TEXT = ('Phones should be allowed in school. They help students learn.\n\n'
        'However, some students misuse them. Teachers can set rules for this.\n'
        'In conclusion, phones are useful tools when used well.')


def el(text, frag, row, eff='Adequate', typ='Claim'):
    s = text.index(frag)
    return {'essay_id_comp': 'E1', 'source_row': row, 'discourse_type': typ, 'effectiveness': eff,
            'start': s, 'end': s + len(frag), 'annotation_sha256': sha256_text(frag), 'overlap_flags': []}


def mrow(text, frag, row, status='unique', eff='Adequate', typ='Claim'):
    s = text.index(frag) if frag is not None else None
    return {'essay_id_comp': 'E1', 'source_row': row, 'discourse_type': typ, 'effectiveness': eff, 'status': status,
            'essay_sha256': sha256_text(text), 'annotation_sha256': sha256_text(frag or ''),
            'start': s, 'end': None if s is None else s + len(frag)}


# ---------------------------------------------------------------- join and edit integrity
def test_join_rules():
    assert X.join('a  ', '  b') == ('a b', {'left_ws_removed': 2, 'right_ws_removed': 2, 'separator': ' '})
    assert X.join('a\n', ' b')[0] == 'a\nb'                 # newline at junction: no extra space
    assert X.join('a ', '\n\nb')[0] == 'a \n\nb'.replace('a ', 'a')
    assert X.join('', ' b')[0] == 'b' and X.join('a. ', '')[0] == 'a.'


def test_delete_changes_only_the_interval_and_records_counts():
    frag = 'They help students learn.'
    s = TEXT.index(frag)
    new, info = X.delete(TEXT, s, s + len(frag))
    assert frag not in new and new.startswith('Phones should be allowed in school.\n\nHowever')
    assert info['removed_words'] == 4 and info['removed_chars'] == len(frag)
    assert info['edited_sha256'] == sha256_text(new) and info['edited_words'] == len(TEXT.split()) - 4
    with pytest.raises(X.DiscourseError):
        X.delete(TEXT, 5, 5)
    with pytest.raises(X.DiscourseError):
        X.delete(TEXT, -1, 3)


def test_every_edit_regenerates_exactly():
    e = el(TEXT, 'Teachers can set rules for this.', 7)
    _, recs = X.build_essay_edits('E1', {'text': TEXT, 'prompt': 'P', 'score': 4}, [dict(e, reserved_pair=False)])
    for ed, t in zip(recs[0]['edits'], recs[0]['_texts']):
        assert X.regenerate(TEXT, ed) == t
    bad = dict(recs[0]['edits'][0], edited_sha256='0' * 64)
    with pytest.raises(X.DiscourseError):
        X.regenerate(TEXT, bad)


# ---------------------------------------------------------------- controls
def test_controls_word_matched_distinct_non_overlapping_and_deterministic():
    e = el(TEXT, 'However, some students misuse them.', 3)
    c1 = X.choose_controls(TEXT, 'E1', e)
    c2 = X.choose_controls(TEXT, 'E1', e)
    assert c1 == c2 and c1['status'] == 'ok' and len(c1['controls']) == 3
    assert len({c['first_word_index'] for c in c1['controls']}) == 3
    for c in c1['controls']:
        assert len(TEXT[c['start']:c['end']].split()) == c1['target_words'] == 5
        assert not max(c['start'], e['start']) < min(c['end'], e['end'])
    # tier 1 preferred: boundary-matched controls come first
    flags = [c['boundary_matched'] for c in c1['controls']]
    assert flags == sorted(flags, reverse=True)


def test_insufficient_controls_is_explicit():
    t = 'One two three four five six seven eight.'
    e = el(t, 'One two three four five', 1)
    c = X.choose_controls(t, 'E1', e)
    assert c['status'] == 'insufficient_controls' and c['controls'] == [] and c['boundary_matched'] is None
    _, recs = X.build_essay_edits('E1', {'text': t, 'prompt': 'P', 'score': 2}, [dict(e, reserved_pair=False)])
    assert recs[0]['controls_status'] == 'insufficient_controls' and len(recs[0]['edits']) == 1


def test_whole_essay_span_is_explicitly_excluded():
    t = '  The whole essay is one claim.  '
    e = el(t, 'The whole essay is one claim.', 1)
    _, recs = X.build_essay_edits('E1', {'text': t, 'prompt': 'P', 'score': 1}, [dict(e, reserved_pair=False)])
    r = recs[0]
    assert r['edit_status'] == 'empty_after_deletion' and r['edits'] == [] and r['_texts'] == []
    assert r['controls_status'] == 'not_applicable' and X.counts([{k: v for k, v in r.items() if k != '_texts'}])[
        'edit_status'] == {'empty_after_deletion': 1}


def test_duplicate_control_edits_are_skipped():
    t = 'the the the the the the the the. Another sentence here now.'
    e = el(t, 'Another sentence', 1)
    c = X.choose_controls(t, 'E1', e)
    texts = {X.delete(t, x['start'], x['end'])[0] for x in c['controls']}
    assert len(texts) == len(c['controls']) and c['skipped_duplicate_edits'] > 0


def test_sentence_profile():
    assert X.profile(TEXT, 0, TEXT.index('school.') + 7) == (True, True)
    s = TEXT.index('help')
    assert X.profile(TEXT, s, s + 4) == (False, False)
    s = TEXT.index('Teachers')
    assert X.at_sentence_start(TEXT, s) and X.at_sentence_start(TEXT, TEXT.index('In conclusion'))


# ---------------------------------------------------------------- eligibility (A1)
def test_eligibility_flags_unannotated_overlap_and_rejects_bad_slices():
    rows = [mrow(TEXT, 'Phones should be allowed in school.', 1, typ='Position'),
            mrow(TEXT, 'They help students learn.', 2, eff='Effective', typ='Evidence'),
            mrow(TEXT, 'help students', 3, status='unannotated', eff=None, typ='Unannotated'),
            mrow(TEXT, 'However, some students misuse them.', 4, status='overlapping'),
            mrow(TEXT, None, 5, status='ambiguous')]
    out = X.eligible_elements(rows, TEXT)
    assert [o['source_row'] for o in out] == [1, 2]
    assert out[1]['overlap_flags'] == [{'source_row': 3, 'status': 'unannotated', 'discourse_type': 'Unannotated',
                                        'overlap_chars': len('help students')}]
    assert out[0]['overlap_flags'] == []
    with pytest.raises(X.DiscourseError):                    # essay text changed
        X.eligible_elements(rows, TEXT + ' ')
    bad = [dict(rows[0], annotation_sha256='0' * 64)]
    with pytest.raises(X.DiscourseError):
        X.eligible_elements(bad, TEXT)
    clash = [rows[0], dict(mrow(TEXT, 'allowed in school.', 9))]
    with pytest.raises(X.DiscourseError):                    # eligible rated spans must never overlap
        X.eligible_elements(clash, TEXT)


# ---------------------------------------------------------------- element cap and reserved pair
def test_select_elements_cap_and_reserved_pair():
    els = [{'source_row': i, 'discourse_type': 'Claim' if i < 5 else 'Evidence',
            'effectiveness': ['Adequate', 'Effective', 'Ineffective'][i % 3], 'start': i * 10, 'end': i * 10 + 5}
           for i in range(10)]
    a = X.select_elements('E9', els)
    assert a == X.select_elements('E9', list(reversed(els))) and len(a) == X.CAP
    res = [x for x in a if x['reserved_pair']]
    assert {x['effectiveness'] for x in res} == {'Effective', 'Ineffective'} and len({x['discourse_type'] for x in res}) == 1
    assert res[0]['discourse_type'] == 'Claim'               # first type in sorted order having both
    assert len(X.select_elements('E9', els[:4])) == 4
    assert X.has_ei_pair(els) and not X.has_ei_pair([x for x in els if x['effectiveness'] != 'Ineffective'])


# ---------------------------------------------------------------- sampling
def test_stratified_sample_deterministic_proportional_and_score_blind():
    rng = np.random.RandomState(0)
    pool = {f'E{i:04d}': {'prompt': f'P{i % 3}', 'score': int(rng.randint(1, 7))} for i in range(500)}
    a = X.stratified_sample(pool, 40)
    assert a == X.stratified_sample(dict(reversed(list(pool.items()))), 40) and len(a) == len(set(a)) == 40
    # adding an unrelated field (e.g. a model output) cannot change the sample
    assert a == X.stratified_sample({k: dict(v, model_pred=rng.rand()) for k, v in pool.items()}, 40)
    for p in ('P0', 'P1', 'P2'):
        share = sum(pool[e]['prompt'] == p for e in pool) / 500
        assert abs(sum(pool[e]['prompt'] == p for e in a) - 40 * share) <= 3
    assert a != X.stratified_sample(pool, 40, seed=7)
    with pytest.raises(X.DiscourseError):
        X.stratified_sample(pool, 501)


# ---------------------------------------------------------------- real data: split exclusion and categories
@pytest.fixture(scope='module')
def dev():
    return X.development_essays('validation')


def test_pilot_pool_is_validation_only_and_excludes_duplicate(dev):
    mem = X.membership()
    assert dev['manifest_essays_not_in_membership'] == [X.EXCLUDED_DEV_ESSAY]
    assert X.EXCLUDED_DEV_ESSAY not in dev['essays']
    assert all(mem[e]['split'] == 'validation' for e in dev['essays'])


def test_real_validation_eligibility_has_all_categories(dev):
    cats, n_flag = set(), 0
    for e, v in list(dev['essays'].items())[:400]:
        for x in X.eligible_elements(v['rows'], v['text']):
            cats.add(x['effectiveness'])
            n_flag += bool(x['overlap_flags'])
    assert cats == set(X.EFFECTIVENESS)


# ---------------------------------------------------------------- M2 decomposition (accepted source model, CPU)
def test_m2_source_matches_run001_and_decomposes_exactly():
    from dec2026 import run001
    ident = X.source_identities()
    m2 = X.M2Source(ident['M2'])
    ref = run001._M2()
    texts = [TEXT, TEXT.replace('They help students learn.', ''), 'Short essay about cars.']
    assert np.abs(m2.predict(texts) - np.array([ref(t) for t in texts])).max() < 1e-12
    assert m2.decomposition_error(texts) < 1e-10
    d = m2.difference_decomposition(texts[0], texts[1])
    assert d['abs_error'] < 1e-10 and d['terms_count_changed'] > 0
    assert abs(d['direct'] + d['renormalisation'] - d['D']) < 1e-10


def test_m2_rejects_changed_artifact_identity():
    ident = X.source_identities()['M2']
    bad = json.loads(json.dumps(ident))
    bad['artifacts_sha256']['idf'] = '0' * 64
    with pytest.raises(X.DiscourseError):
        X.M2Source(bad)


def test_write_new_refuses_overwrite(tmp_path):
    X.write_new(tmp_path / 'a.json', {'x': 1})
    with pytest.raises(FileExistsError):
        X.write_new(tmp_path / 'a.json', {'x': 2})
    X.write_jsonl_new(tmp_path / 'b.jsonl', [{'x': 1}])
    with pytest.raises(FileExistsError):
        X.write_jsonl_new(tmp_path / 'b.jsonl', [])


# ---------------------------------------------------------------- pilot scoring plumbing (fake M4; no accelerator use)
def test_score_and_summarise_pilot_plumbing(tmp_path, monkeypatch):
    """Runs the real pilot scoring path on the frozen v2 pilot with the real source M2 and a deterministic fake M4
    (text-length function), into a temporary directory: checks D/A arithmetic, exclusions and seed averaging."""
    import argparse
    monkeypatch.setattr(X, 'RES', tmp_path / 'res')

    def fake_m4(ident, seed, device):
        return lambda texts: (np.array([len(t) / 500.0 + seed for t in texts]), {'n_chunks': len(texts)})
    monkeypatch.setattr(X, 'm4_source_predictor', fake_m4)
    X.cmd_score_pilot(argparse.Namespace(device='cpu'))
    run = json.loads((tmp_path / 'res/pilot_run.json').read_text())
    assert run['m2_decomposition_max_abs_error'] < 1e-10 and run['m2_D_decomposition_max_abs_error'] < 1e-10
    rows = [json.loads(l) for l in open(tmp_path / 'res/effects_per_model.jsonl')]
    els = [json.loads(l) for l in open(X.DATA_OUT / 'pilot/elements.jsonl')]
    ok = [e for e in els if e['edit_status'] == 'ok']
    assert len(rows) == 4 * len(ok) and run['texts_scored'] == 30 + sum(len(e['edits']) for e in ok)
    for r in rows:
        assert np.isclose(r['D'], r['f_original'] - r['f_target_deleted'])
        if r['A'] is None:
            assert r['A_excluded_reason'] == 'insufficient_controls' and r['f_controls_deleted'] == []
        else:
            assert len(r['f_controls_deleted']) == 3
            assert np.isclose(r['A'], r['D'] - np.mean([r['f_original'] - c for c in r['f_controls_deleted']]))
        if r['model'].startswith('M4'):          # fake: D = removed chars/500 (seed offset cancels)
            pass
    X.cmd_summarise_pilot(None)
    elem = [json.loads(l) for l in open(tmp_path / 'res/effects_per_element.jsonl')]
    assert len(elem) == len(ok)
    by = {(r['essay_id_comp'], r['source_row'], r['model']): r for r in rows}
    for e in elem:
        ds = [by[(e['essay_id_comp'], e['source_row'], f'M4_seed{s}')]['D'] for s in (1, 2, 3)]
        assert np.isclose(e['M4_D_seedmean'], np.mean(ds))
    s = json.loads((tmp_path / 'res/pilot_summary.json').read_text())
    assert set(s['by_model_and_effectiveness']['M2']) == set(X.EFFECTIVENESS)
    with pytest.raises(X.DiscourseError):         # never overwrites
        X.cmd_score_pilot(argparse.Namespace(device='cpu'))
