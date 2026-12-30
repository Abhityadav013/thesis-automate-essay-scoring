"""ANA-001 input loading: hash-verified reads of accepted saved predictions/effects and exact-key joins (no inference).

Every file read is checked against an accepted manifest/freeze record before use. Joins refuse missing, duplicate or
extra keys. Nothing here fits, scores or reruns a model.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from dec2026.bundle01_common import sha256_file

ROOT = Path(__file__).resolve().parents[2]
RUN001 = 'results/dec2026/RUN-001/run001_20261206_v1'
RUN002 = 'results/dec2026/RUN-002/run002_20261206_v1'
RUN003 = 'results/dec2026/RUN-003/run003_20261206_v1'
XAI002 = 'results/dec2026/XAI-002/xai002_20261206_v1'
PANEL = 'data/dec2026/xai001_v2/final'
HIST_FREEZE = 'results/final_eval001/prediction_freeze.json'
HIST_TEST_META = 'results/final_eval001/data/test_essays_prepared.csv'
SPLITS = 'data/splits/split_membership.csv'
SEEDS = (1, 2, 3)
_HEX = re.compile(r'^[0-9a-f]{64}$')


class InputError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------------- manifests
def parse_manifest(obj, expected_entries: int | None = None) -> dict:
    """Accept the two accepted manifest schemas: {path: sha256hex} or {path: {'sha256': hex, 'bytes': int}}.
    Refuse anything else (empty, mixed/unknown value types, bad hex, extra keys, absolute/parent paths, wrong count)."""
    if not isinstance(obj, dict) or not obj:
        raise InputError('manifest must be a non-empty object')
    out = {}
    for p, v in obj.items():
        if not isinstance(p, str) or p.startswith('/') or '..' in Path(p).parts:
            raise InputError(f'bad manifest path {p!r}')
        if isinstance(v, str):
            sha, size = v, None
        elif isinstance(v, dict) and set(v) == {'sha256', 'bytes'}:
            sha, size = v['sha256'], v['bytes']
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                raise InputError(f'bad byte size for {p}')
        else:
            raise InputError(f'unrecognised manifest record for {p}')
        if not isinstance(sha, str) or not _HEX.match(sha):
            raise InputError(f'bad sha256 for {p}')
        out[p] = (sha, size)
    kinds = {s is None for _, s in out.values()}
    if len(kinds) != 1:
        raise InputError('mixed manifest schemas')
    if expected_entries is not None and len(out) != expected_entries:
        raise InputError(f'manifest has {len(out)} entries, expected {expected_entries}')
    return out


def load_manifest(rel: str, expected_entries: int | None = None, expected_sha: str | None = None) -> dict:
    f = ROOT / rel
    if expected_sha is not None and sha256_file(f) != expected_sha:
        raise InputError(f'manifest file hash mismatch: {rel}')
    return parse_manifest(json.loads(f.read_text()), expected_entries)


def verify(manifest: dict, rels) -> int:
    """Check each requested file against its manifest record (sha and, where recorded, size). Returns checked count."""
    n = 0
    for rel in rels:
        if rel not in manifest:
            raise InputError(f'{rel} not in manifest')
        sha, size = manifest[rel]
        f = ROOT / rel
        if size is not None and f.stat().st_size != size:
            raise InputError(f'size mismatch {rel}')
        if sha256_file(f) != sha:
            raise InputError(f'sha256 mismatch {rel}')
        n += 1
    if n != len(list(rels)):
        raise InputError('checked count differs from requested count')
    return n


def verify_sha(rel: str, sha: str):
    if sha256_file(ROOT / rel) != sha:
        raise InputError(f'sha256 mismatch {rel}')


# -------------------------------------------------------------------------------------------------------------------- joins
def join_exact(left: pd.DataFrame, right: pd.DataFrame, key: str, right_cols, how_many: str = 'one_to_one') -> pd.DataFrame:
    """Join right_cols onto left by key. Refuses duplicate keys in right, left keys absent from right and (one_to_one)
    right keys absent from left. Left may repeat keys only for many_to_one."""
    if right[key].duplicated().any():
        raise InputError(f'duplicate {key} in right table')
    if how_many == 'one_to_one' and left[key].duplicated().any():
        raise InputError(f'duplicate {key} in left table')
    lk, rk = set(left[key]), set(right[key])
    if lk - rk:
        raise InputError(f'{len(lk - rk)} {key} values missing from right table')
    if how_many == 'one_to_one' and rk - lk:
        raise InputError(f'{len(rk - lk)} extra {key} values in right table')
    out = left.merge(right[[key, *right_cols]], on=key, how='left', validate='one_to_one' if how_many == 'one_to_one' else 'many_to_one')
    if len(out) != len(left):
        raise InputError('join changed row count')
    return out


def _csv(rel, idcol):
    return pd.read_csv(ROOT / rel, dtype={idcol: str, 'duplicate_group_key': str}, float_precision='round_trip')


def _aligned(frames: dict, idcol: str):
    ids = None
    for name, f in frames.items():
        if f[idcol].duplicated().any():
            raise InputError(f'{name}: duplicate ids')
        if ids is None:
            ids = f[idcol].tolist()
        elif f[idcol].tolist() != ids:
            raise InputError(f'{name}: ids/order differ from first table')
    return ids


# ----------------------------------------------------------------------------------------------------- PERSUADE validation
def persuade_validation() -> pd.DataFrame:
    """Selected source models on the 3,120 validation essays: M1 a0.1, M3 a100 (RUN-001), historical M2 a1 and M4
    LR2e-5 seeds1-3 epoch4 (hashes recorded in RUN-001 run_config). Adds prompt_name/duplicate_group_key from splits."""
    man = load_manifest(f'{RUN001}/manifest.json', 1504)
    new = {'M1': f'{RUN001}/predictions/M1_a0p1_validation_predictions.csv',
           'M3': f'{RUN001}/predictions/M3_a100_validation_predictions.csv'}
    verify(man, new.values())
    rc = json.loads((ROOT / RUN001 / 'run_config.json').read_text())
    hp, hs = rc['historical_artifact_paths'], rc['historical_artifact_sha256']
    hist = {'M2': ('M2', 'TEXT001-RIDGE-a1_validation_predictions')}
    hist.update({f'M4_seed{s}': ('M4', f'seed{s}_epoch4_validation_predictions') for s in SEEDS})
    files = dict(new)
    for name, (fam, key) in hist.items():
        verify_sha(hp[fam][key], hs[fam][key])
        files[name] = hp[fam][key]
    frames = {k: _csv(v, 'essay_id_comp') for k, v in files.items()}
    ids = _aligned(frames, 'essay_id_comp')
    y = frames['M1']['true_score'].to_numpy()
    for k, f in frames.items():
        if not np.array_equal(f['true_score'].to_numpy(), y):
            raise InputError(f'{k}: true_score differs')
    df = pd.DataFrame({'essay_id_comp': ids, 'true_score': y})
    for k, f in frames.items():
        df[k] = f['prediction_raw'].to_numpy(float)
    sp = pd.read_csv(ROOT / SPLITS, dtype=str)
    sp = sp[sp['split'] == 'validation']
    df = join_exact(df, sp, 'essay_id_comp', ['duplicate_group_key', 'prompt_name'])
    if len(df) != 3120:
        raise InputError('expected 3120 validation essays')
    return df


# ------------------------------------------------------------------------------------------------------- PERSUADE test (E2)
def persuade_test() -> pd.DataFrame:
    """Source test predictions: M1/M3 from RUN-003; historical M2 a1 / M4 LR2e-5 seeds from the October freeze.
    Labels from the RUN-003 tables (official CSV); prompt/duplicate group from the historical prepared test table."""
    man = load_manifest(f'{RUN003}/manifest.json', 1009)
    new = {'M1': f'{RUN003}/persuade_test/M1_a0p1_test_predictions.csv',
           'M3': f'{RUN003}/persuade_test/M3_a100_test_predictions.csv'}
    verify(man, new.values())
    fr = json.loads((ROOT / HIST_FREEZE).read_text())
    files = dict(new)
    for name, f in [('M2', 'TEXT001-RIDGE-a1_test_predictions.csv')] + \
                   [(f'M4_seed{s}', f'lr2e-5_seed{s}_test_predictions.csv') for s in SEEDS]:
        rel = f'results/final_eval001/predictions/{f}'
        verify_sha(rel, fr['prediction_sha256'][f])
        files[name] = rel
    frames = {k: _csv(v, 'essay_id_comp') for k, v in files.items()}
    ids = _aligned(frames, 'essay_id_comp')
    if not np.array_equal(frames['M1']['true_score'].to_numpy(), frames['M3']['true_score'].to_numpy()):
        raise InputError('M1/M3 test labels differ')
    df = pd.DataFrame({'essay_id_comp': ids, 'true_score': frames['M1']['true_score'].to_numpy()})
    for k, f in frames.items():
        df[k] = f['prediction_raw'].to_numpy(float)
    verify_sha(HIST_TEST_META, fr['prepared_test_table_sha256'])
    meta = pd.read_csv(ROOT / HIST_TEST_META, dtype=str, usecols=['essay_id_comp', 'prompt_name', 'duplicate_group_key'])
    df = join_exact(df, meta, 'essay_id_comp', ['duplicate_group_key', 'prompt_name'])
    if len(df) != 10402:
        raise InputError('expected 10402 test essays')
    return df


# ------------------------------------------------------------------------------------------------------- ELLIPSE test (E3/E4/E6)
ELLIPSE_FILES = {('direct_transfer', 'M2'): 'direct_transfer/source_M2_predictions.csv',
                 **{('direct_transfer', f'M4_seed{s}'): f'direct_transfer/source_M4_seed{s}_predictions.csv' for s in SEEDS},
                 ('target_retrained', 'M2'): 'target_retrained/target_M2_predictions.csv',
                 **{('target_retrained', f'M4_seed{s}'): f'target_retrained/target_M4_seed{s}_predictions.csv' for s in SEEDS},
                 ('target_retrained', 'CTRL-MEAN'): 'target_retrained/target_CTRL-MEAN_predictions.csv',
                 ('target_retrained', 'CTRL-LEN'): 'target_retrained/target_CTRL-LEN_predictions.csv'}


def ellipse_test(partition=None) -> pd.DataFrame:
    """One row per ELLIPSE test essay: prompt, Overall, six traits, whitespace word count and raw predictions
    '<mode>|<model>'. partition: an ellipse_adapters Partition (injected in tests); default loads test with allow_test."""
    man = load_manifest(f'{RUN003}/manifest.json', 1009)
    rels = {k: f'{RUN003}/ellipse_test/{v}' for k, v in ELLIPSE_FILES.items()}
    verify(man, rels.values())
    frames = {k: pd.read_csv(ROOT / v, dtype={'text_id_kaggle': str}, float_precision='round_trip') for k, v in rels.items()}
    ids = _aligned(frames, 'text_id_kaggle')
    if partition is None:
        from dec2026 import ellipse_adapters as E
        partition = E.load_partition('test', allow_test=True)
    from dec2026.ellipse_adapters import TRAITS
    base = pd.DataFrame({'text_id_kaggle': partition.ids, 'prompt': partition.prompts, 'overall': partition.overall,
                         'essay_words': [len(t.split()) for t in partition.texts],
                         **{f'trait_{t}': partition.traits[t] for t in TRAITS}})
    df = pd.DataFrame({'text_id_kaggle': ids})
    df = join_exact(df, base, 'text_id_kaggle', [c for c in base if c != 'text_id_kaggle'])
    for k, f in frames.items():
        if not np.array_equal(f['true_overall'].to_numpy(float), df['overall'].to_numpy(float)):
            raise InputError(f'{k}: true_overall differs from partition')
        if f['prompt'].tolist() != df['prompt'].tolist():
            raise InputError(f'{k}: prompt differs from partition')
        df[f'{k[0]}|{k[1]}'] = f['prediction_raw'].to_numpy(float)
    if len(df) != 2196:
        raise InputError('expected 2196 ELLIPSE test essays')
    return df


# ------------------------------------------------------------------------------------------------------- discourse (E5)
def discourse_elements(effects_rel=f'{XAI002}/effects_per_element.jsonl', essays_rel=f'{PANEL}/essays.jsonl',
                       manifest=True) -> pd.DataFrame:
    """Per-element effects (XAI-002) joined many-to-one to immutable essay metadata (prompt, human score, whitespace words)."""
    if manifest:
        verify(load_manifest(f'{XAI002}/manifest.json', 81), [effects_rel])
        panel_man = json.loads((ROOT / PANEL / 'final_manifest.json').read_text())
        rec = panel_man['files'].get('essays.jsonl') or panel_man['files'].get(essays_rel)
        if rec is None:
            raise InputError('essays.jsonl absent from panel manifest')
        verify_sha(essays_rel, rec['sha256'] if isinstance(rec, dict) else rec)
    el = pd.DataFrame([json.loads(l) for l in open(ROOT / effects_rel)])
    es = pd.DataFrame([json.loads(l) for l in open(ROOT / essays_rel)])
    es = es.rename(columns={'words': 'essay_words', 'panels': 'essay_panels'})
    df = join_exact(el, es, 'essay_id_comp', ['prompt', 'human_score', 'essay_words', 'essay_panels'], how_many='many_to_one')
    for _, r in df.iterrows():
        if not set(r['panels']) <= set(r['essay_panels']):
            raise InputError(f'element panel not in its essay panels: {r["essay_id_comp"]}')
    if df.duplicated(['essay_id_comp', 'source_row']).any():
        raise InputError('duplicate element keys')
    return df
