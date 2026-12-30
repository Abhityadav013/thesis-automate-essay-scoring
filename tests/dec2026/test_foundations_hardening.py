"""COL-001 additive hardening tests: edge cases not covered by test_foundations.py.

Known answers are written out by hand; no QWK here (DAT-002 owns it).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import pytest
from dec2026.foundations import (validate_human_score, ellipse_human_category, ellipse_prediction_category,
                                 resolve_span, resolve_essay, freeze_split)
from dec2026.verify_foundations import (grid_check, count_occurrences, overlapping_indices, round_half_up_fifth,
                                        expected_status)


# ---------- native score conversion
@pytest.mark.parametrize('value,cat', [(1.2499999, 0), (1.25, 1), (1.7499999, 1), (1.75, 2), (2.25, 3),
                                       (2.75, 4), (3.25, 5), (3.75, 6), (4.25, 7), (4.7499999, 7), (4.75, 8),
                                       (5.0000001, 8), (0.99, 0), ('3.6', 5), (-1e300, 0), (1e300, 8)])
def test_prediction_round_half_up_boundaries_and_clipping(value, cat):
    assert ellipse_prediction_category(value) == cat


@pytest.mark.parametrize('bad', [float('-inf'), float('inf'), float('nan'), 'nan', 'inf'])
def test_prediction_nonfinite_rejected(bad):
    with pytest.raises(ValueError):
        ellipse_prediction_category(bad)


@pytest.mark.parametrize('raw,expected', [('1', 0), ('1.0', 0), (' 3.5 ', 5), ('5.00', 8), ('2.5', 3)])
def test_human_string_forms_map_to_categories(raw, expected):
    assert ellipse_human_category(raw) == expected


@pytest.mark.parametrize('bad', ['-inf', 'NaN', '0.5', '5.5', '1.25', '4.75', '3,5', 'abc', None])
def test_human_label_fail_closed(bad):
    with pytest.raises((ValueError, TypeError)):
        validate_human_score(bad)


@pytest.mark.parametrize('raw,ok', [('3.5', True), ('1', True), ('5.0', True), ('4.9999999999999999999', False),
                                    ('', False), ('nan', False), ('Infinity', False), ('0.5', False), (None, False)])
def test_verifier_decimal_grid_is_stricter_than_float(raw, ok):
    assert grid_check(raw)[0] is ok


def test_float_parser_limitation_documented():
    # float('4.9999999999999999999') == 5.0, so the shipped check accepts it; the Decimal verifier does not.
    assert validate_human_score('4.9999999999999999999') == 5.0
    assert grid_check('4.9999999999999999999') == (False, 'off_grid')


# ---------- span resolver: Unicode, whitespace, repeats
def test_unicode_offsets_are_code_points():
    text = 'Café 😀 — the claim is clear.'
    r = resolve_span(text, 'the claim')
    assert r['status'] == 'unique' and text[r['start']:r['end']] == 'the claim'
    assert r['start'] == 9  # emoji is one code point


def test_combining_vs_precomposed_not_normalised():
    assert resolve_span('Café is open', 'Café')['status'] == 'not_found'


def test_internal_whitespace_not_repaired_but_edges_stripped():
    assert resolve_span('a  b c', 'a b')['status'] == 'not_found'
    assert resolve_span('x claim y', ' claim\t\n')['status'] == 'unique'
    assert resolve_span('x claim y', 'x claim')['status'] == 'not_found'


@pytest.mark.parametrize('text,needle,n', [('aaa', 'aa', 2), ('abab ab', 'ab', 3), ('ana banana', 'ana', 3),
                                           ('xyz', 'q', 0)])
def test_overlapping_repeats_ambiguous_and_counter_agrees(text, needle, n):
    assert count_occurrences(text, needle) == n
    status = resolve_span(text, needle)['status']
    assert status == {0: 'not_found', 1: 'unique'}.get(n, 'ambiguous')


# ---------- resolve_essay: labels, nesting, adjacency, offsets, groups
TEXT = 'Intro. First claim here. Second claim there. End.'


def r(ann, typ='Claim', label='Effective', start='0', end='1', text=TEXT, eid='E1'):
    return dict(essay_id_comp=eid, full_text=text, discourse_text=ann, discourse_type=typ,
                discourse_effectiveness=label, discourse_start=start, discourse_end=end)


@pytest.mark.parametrize('label', ['', None, 'adequate', 'Effective ', 'Unknown'])
def test_missing_or_invalid_labels_excluded(label):
    assert resolve_essay([r('First claim', label=label)])[0]['status'] == 'missing_or_invalid_label'


def test_nested_spans_both_excluded_adjacent_spans_kept():
    out = resolve_essay([r('First claim here.'), r('claim here'), r('Second claim there.')])
    assert [x['status'] for x in out] == ['overlapping', 'overlapping', 'unique']
    adj = resolve_essay([r('Intro'), r('. First'), r('Second')])
    assert [x['status'] for x in adj] == ['unique', 'unique', 'unique']
    assert adj[0]['end'] == adj[1]['start'] == 5  # touching endpoints are not overlap


def test_excluded_spans_do_not_trigger_overlap():
    out = resolve_essay([r('First claim'), r('First claim here', label='')])
    assert [x['status'] for x in out] == ['unique', 'missing_or_invalid_label']


def test_unannotated_takes_precedence_over_label_and_match():
    assert resolve_essay([r('nowhere', typ='Unannotated', label='')])[0]['status'] == 'unannotated'


def test_supplied_offsets_never_disambiguate_or_override():
    rows = [r('claim', start=str(TEXT.index('claim')), end=str(TEXT.index('claim') + 5))]
    assert resolve_essay(rows)[0]['status'] == 'ambiguous'
    wrong = resolve_essay([r('Second claim', start='0', end='12')])[0]
    assert (wrong['start'], wrong['supplied_start']) == (TEXT.index('Second claim'), '0')


def test_inconsistent_essay_groups_rejected():
    with pytest.raises(ValueError):
        resolve_essay([r('Intro'), r('Intro', eid='E2')])
    with pytest.raises(ValueError):
        resolve_essay([r('Intro'), r('Intro', text=TEXT + ' ')])
    assert resolve_essay([]) == []


def test_verifier_status_and_sweep_agree_with_resolver():
    rows = [r('First claim here.'), r('claim here'), r('Second claim there.'), r('claim'), r('zzz'), r('  '),
            r('End', label='x'), r('Intro', typ='Unannotated')]
    shipped = [x['status'] for x in resolve_essay(rows)]
    pre = [expected_status(x, TEXT) for x in rows]
    uniq = [i for i, s in enumerate(pre) if s == 'unique']
    spans = [(TEXT.index(rows[i]['discourse_text'].strip()),
              TEXT.index(rows[i]['discourse_text'].strip()) + len(rows[i]['discourse_text'].strip())) for i in uniq]
    for k in overlapping_indices(spans):
        pre[uniq[k]] = 'overlapping'
    assert pre == shipped == ['overlapping', 'overlapping', 'unique', 'ambiguous', 'not_found', 'empty',
                              'missing_or_invalid_label', 'unannotated']


def test_sweep_line_known_answers():
    assert overlapping_indices([(0, 5), (5, 9)]) == set()
    assert overlapping_indices([(0, 10), (2, 3), (20, 30)]) == {0, 1}
    assert overlapping_indices([(0, 3), (1, 4), (2, 5), (10, 11)]) == {0, 1, 2}


# ---------- split allocation
@pytest.mark.parametrize('n,k', [(1, 0), (2, 1), (3, 1), (4, 1), (7, 1), (8, 2), (12, 2), (13, 3), (17, 3),
                                 (18, 4), (100, 20)])
def test_validation_allocation_known_answers(n, k):
    rows = [dict(text_id_kaggle=f'{n}-{i}', full_text=f'text {n} {i}', prompt='p', Overall='3.5') for i in range(n)]
    members, exc = freeze_split(rows)
    assert list(members.values()).count('validation') == k == round_half_up_fifth(n)
    assert len(exc) == (n == 1)


def test_split_rejects_whitespace_duplicate_and_invalid_overall():
    base = [dict(text_id_kaggle='a', full_text='same  text', prompt='p', Overall='3'),
            dict(text_id_kaggle='b', full_text='same text\n', prompt='p', Overall='3')]
    with pytest.raises(ValueError):
        freeze_split(base)
    with pytest.raises(ValueError):
        freeze_split([dict(text_id_kaggle='a', full_text='t', prompt='p', Overall='3.25')])


def test_split_strata_use_numeric_score_and_seed_matters():
    rows = [dict(text_id_kaggle=str(i), full_text=f'e{i}', prompt='p', Overall=('3' if i % 2 else '3.0'))
            for i in range(10)]
    m, _ = freeze_split(rows)
    assert list(m.values()).count('validation') == 2  # '3' and '3.0' are one stratum
    many = [dict(text_id_kaggle=str(i), full_text=f'e{i}', prompt='p', Overall='3') for i in range(50)]
    assert freeze_split(many, seed=42)[0] != freeze_split(many, seed=43)[0]
