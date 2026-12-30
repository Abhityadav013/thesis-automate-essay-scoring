"""ANA-001 preflight: manifest refusal, exact-key joins and alignment of accepted saved source tables (no inference,
no outcome statistics computed)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
import pytest

from dec2026 import analysis_inputs as I
from dec2026 import analysis_stats as S

H = 'a' * 64


@pytest.mark.parametrize('bad', [
    {}, [], {'x.csv': 'abc'}, {'x.csv': H.upper()}, {'/abs/x.csv': H}, {'../x.csv': H},
    {'x.csv': {'sha256': H}}, {'x.csv': {'sha256': H, 'bytes': -1}}, {'x.csv': {'sha256': H, 'bytes': True}},
    {'x.csv': {'sha256': H, 'bytes': 1, 'extra': 0}}, {'x.csv': H, 'y.csv': {'sha256': H, 'bytes': 1}}, {'x.csv': 5}])
def test_malformed_manifest_refused(bad):
    with pytest.raises(I.InputError):
        I.parse_manifest(bad)


def test_both_accepted_manifest_schemas_and_count_check():
    assert I.parse_manifest({'a.csv': H}) == {'a.csv': (H, None)}
    assert I.parse_manifest({'a.csv': {'sha256': H, 'bytes': 3}}) == {'a.csv': (H, 3)}
    with pytest.raises(I.InputError):
        I.parse_manifest({'a.csv': H}, expected_entries=2)


def test_verify_refuses_changed_absent_or_resized_file(tmp_path, monkeypatch):
    monkeypatch.setattr(I, 'ROOT', tmp_path)
    (tmp_path / 'a.csv').write_text('x,y\n1,2\n')
    from dec2026.bundle01_common import sha256_file
    sha = sha256_file(tmp_path / 'a.csv')
    assert I.verify({'a.csv': (sha, 8)}, ['a.csv']) == 1
    with pytest.raises(I.InputError):
        I.verify({'a.csv': (sha, 9)}, ['a.csv'])
    with pytest.raises(I.InputError):
        I.verify({'a.csv': ('0' * 64, None)}, ['a.csv'])
    with pytest.raises(I.InputError):
        I.verify({'a.csv': (sha, None)}, ['b.csv'])


def test_accepted_manifests_parse_with_full_counts():
    for rel, n in [(f'{I.RUN001}/manifest.json', 1504), (f'{I.RUN002}/manifest.json', 127),
                   (f'{I.RUN003}/manifest.json', 1009), (f'{I.XAI002}/manifest.json', 81)]:
        assert len(I.load_manifest(rel, n)) == n


def test_join_exact_refusals_and_many_to_one():
    left = pd.DataFrame({'k': ['a', 'b', 'c']})
    right = pd.DataFrame({'k': ['a', 'b', 'c'], 'v': [1, 2, 3]})
    assert I.join_exact(left, right, 'k', ['v'])['v'].tolist() == [1, 2, 3]
    with pytest.raises(I.InputError):
        I.join_exact(left, pd.concat([right, right.iloc[:1]]), 'k', ['v'])        # duplicate right key
    with pytest.raises(I.InputError):
        I.join_exact(left, right.iloc[:2], 'k', ['v'])                             # missing key
    with pytest.raises(I.InputError):
        I.join_exact(left.iloc[:2], right, 'k', ['v'])                             # extra right key (one_to_one)
    many = pd.DataFrame({'k': ['a', 'a', 'c']})
    with pytest.raises(I.InputError):
        I.join_exact(many, right, 'k', ['v'])
    assert I.join_exact(many, right, 'k', ['v'], how_many='many_to_one')['v'].tolist() == [1, 1, 3]


def test_persuade_validation_source_tables_join():
    df = I.persuade_validation()
    assert len(df) == df['essay_id_comp'].nunique() == 3120 and df['prompt_name'].nunique() == 15
    assert df[['M1', 'M2', 'M3', 'M4_seed1', 'M4_seed2', 'M4_seed3']].notna().all().all()
    assert df['duplicate_group_key'].nunique() == 3120                            # clusters are single essays
    S.make_design(df['duplicate_group_key'], dict(zip(df['duplicate_group_key'], df['prompt_name'])))


def test_persuade_test_source_tables_join():
    df = I.persuade_test()
    assert len(df) == df['essay_id_comp'].nunique() == df['duplicate_group_key'].nunique() == 10402
    assert df['prompt_name'].notna().all() and df[['M1', 'M2', 'M3', 'M4_seed1']].notna().all().all()


def test_ellipse_tables_join_and_refuse_misaligned_partition():
    from dec2026 import ellipse_adapters as E
    part = E.load_partition('test', allow_test=True)
    df = I.ellipse_test(part)
    assert len(df) == 2196 and df['prompt'].nunique() == 37 and (df['essay_words'] > 0).all()
    assert {f'trait_{t}' for t in E.TRAITS} <= set(df) and len([c for c in df if '|' in c]) == 10
    bad = E.Partition(part.name, part.ids, part.texts, part.prompts, part.overall.copy(), part.overall_category, part.traits)
    bad.overall[0] = bad.overall[0] + 0.5 if bad.overall[0] < 5 else bad.overall[0] - 0.5
    with pytest.raises(I.InputError):
        I.ellipse_test(bad)


def test_discourse_effects_join_to_immutable_essay_metadata():
    df = I.discourse_elements()
    assert len(df) == 2181 and df['essay_id_comp'].nunique() == 375
    assert df[['prompt', 'human_score', 'essay_words']].notna().all().all() and (df['element_words'] >= 1).all()
    a_excl = df['A_excluded_reason'].value_counts(dropna=False).to_dict()
    assert a_excl.get('insufficient_controls') == 41 and a_excl.get('empty_after_deletion') == 1
    main = df[df['panels'].map(lambda p: 'main' in p)]
    sup = df[df['panels'].map(lambda p: 'supplement' in p)]
    assert main['essay_id_comp'].nunique() == 300 and sup['essay_id_comp'].nunique() == 76
    assert len(main) == 1735 and len(sup) == 451                                  # shared essay counted in both panels
    levels = json.loads((ROOT / 'configs/dec2026/ana001_preflight_config.json').read_text())
    h3 = next(e for e in levels['endpoints'] if e['id'] == 'RQ3-H3')
    assert set(df['discourse_type']) == {'Claim', 'Concluding Statement', 'Counterclaim', 'Evidence', 'Lead', 'Position', 'Rebuttal'}
    assert 'reference Claim' in h3['coding']['discourse_type'] and 'reference Ineffective' in h3['coding']['effectiveness']


def test_discourse_join_refuses_missing_essay_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(I, 'ROOT', tmp_path)
    (tmp_path / 'el.jsonl').write_text(json.dumps({'essay_id_comp': 'X', 'source_row': 1, 'panels': ['main']}) + '\n')
    (tmp_path / 'es.jsonl').write_text(json.dumps({'essay_id_comp': 'Y', 'prompt': 'p', 'human_score': 3, 'words': 9,
                                                   'panels': ['main']}) + '\n')
    with pytest.raises(I.InputError):
        I.discourse_elements('el.jsonl', 'es.jsonl', manifest=False)


def test_config_levels_and_endpoint_fields():
    cfg = json.loads((ROOT / 'configs/dec2026/ana001_preflight_config.json').read_text())
    assert cfg['resampling']['n_resamples'] == 5000 and cfg['resampling']['seed'] == 42
    for e in cfg['endpoints']:
        assert {'id', 'role', 'data', 'output'} <= set(e) and e['output'].startswith('results/dec2026/ANA-001/')
    ids = [e['id'] for e in cfg['endpoints']]
    assert len(ids) == len(set(ids))
