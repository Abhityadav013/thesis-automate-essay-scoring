"""XAI-002 tests (no real model scores any final test text here): accepted panel hashes and counts, job determinism
and cross-model identity, shard verification on resume, D/A arithmetic and exclusions, and the full
freeze -> score -> effects -> verify -> summarise path with deterministic FAKE models in a temporary directory."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pytest
from dec2026 import discourse as X
from dec2026 import discourse_final as F


@pytest.fixture(scope='module')
def panel():
    return F.load_panel()


def test_accepted_panel_counts_verified(panel):
    man, ess, els = panel
    assert F.audit_counts(ess, els) == F.EXPECTED
    assert sum('main' in e['panels'] for e in ess) == 300 and sum('supplement' in e['panels'] for e in ess) == 76
    with pytest.raises(F.XaiError):
        F.audit_counts(ess, els[:-1])
    bad = [dict(e) for e in els]
    bad[0] = dict(bad[0], controls_status='insufficient_controls')
    with pytest.raises(F.XaiError):
        F.audit_counts(ess, bad if els[0]['controls_status'] == 'ok' else els[:-1])


def test_jobs_deterministic_and_hash_checked(panel):
    _, ess, els = panel
    texts = F.panel_texts(ess)
    j1, t1 = F.build_jobs(ess, els, texts)
    j2, t2 = F.build_jobs(ess, els, texts)
    assert j1 == j2 and t1 == t2 and len(j1) == 375 + 8597
    assert all(X.sha256_text(t) == j['text_sha256'] for j, t in zip(j1, t1))
    e0 = ess[0]['essay_id_comp']
    with pytest.raises(F.XaiError):
        F.build_jobs(ess, els, {**texts, e0: texts[e0] + ' '})


def test_element_effects_arithmetic_and_exclusions():
    el = {'controls_status': 'ok'}
    r = F.element_effects(el, 4.0, 3.5, [3.9, 3.8, 4.1])
    assert np.isclose(r['D'], 0.5) and np.isclose(r['A'], 0.5 - np.mean([0.1, 0.2, -0.1]))
    r = F.element_effects(el, 6.5, 5.0, [6.4, 6.3, 6.6])
    assert np.isclose(r['D_clipped_diag'], 1.0) and r['D'] == 1.5              # clipping is diagnostic only
    r = F.element_effects({'controls_status': 'insufficient_controls'}, 4.0, 3.0, [])
    assert r['A'] is None and r['A_excluded_reason'] == 'insufficient_controls' and r['D'] == 1.0


def test_shard_reuse_requires_exact_match(tmp_path):
    jobs = [{'job_id': 'a', 'text_sha256': 'x'}, {'job_id': 'b', 'text_sha256': 'y'}]
    p = tmp_path / 's.json'
    assert not F.shard_ok(p, {'m': 1}, jobs)
    p.write_text(json.dumps({'identity': {'m': 1}, 'job_ids': ['a', 'b'], 'text_sha256': ['x', 'y'], 'predictions': [1.0, 2.0]}))
    assert F.shard_ok(p, {'m': 1}, jobs)
    for bad in ({'m': 2}, ):
        with pytest.raises(F.XaiError):
            F.shard_ok(p, bad, jobs)
    with pytest.raises(F.XaiError):
        F.shard_ok(p, {'m': 1}, [jobs[0], {'job_id': 'b', 'text_sha256': 'z'}])


class FakeM2:
    def __init__(self, ident):
        pass

    def predict(self, texts):
        return np.array([len(t) / 1000.0 for t in texts])

    def difference_decomposition(self, a, b):
        return {'abs_error': 0.0}


def test_full_path_with_fake_models(tmp_path, monkeypatch):
    import argparse
    monkeypatch.setattr(F, 'OUT', tmp_path / 'xai002')
    monkeypatch.setattr(X, 'M2Source', FakeM2)
    monkeypatch.setattr(X, 'm4_source_predictor',
                        lambda ident, s, d: (lambda ts: (np.array([len(t.split()) / 100.0 + s for t in ts]), {'n_chunks': len(ts)})))
    F.cmd_freeze(None)
    F.cmd_score(argparse.Namespace(device='cpu'))
    F.cmd_score(argparse.Namespace(device='cpu'))                     # resume: every shard verified, nothing rewritten
    F.cmd_effects(None)
    with pytest.raises(F.XaiError, match='differ from normal source inference'):   # fakes != real inference
        F.cmd_verify(None)
    monkeypatch.setattr(F, 'TOL', {'M2': 1e9, 'M4': 1e9})
    F.cmd_verify(None)
    v = json.loads((tmp_path / 'xai002/verification.json').read_text())
    assert v['independent_D_A_max_abs_diff'] < 1e-12 and v['elements_with_D'] == 2180 and v['elements_with_A'] == 2139
    assert set(v['A_rows_per_model'].values()) == {2139}
    rec = json.loads((tmp_path / 'xai002/effects_record.json').read_text())
    assert rec['net_subword_change_mismatch_vs_manifest'] == 0 and rec['per_model_rows'] == 4 * 2180
    F.cmd_summarise(None)
    s = json.loads((tmp_path / 'xai002/summary.json').read_text())
    cov = s['coverage']
    assert cov['union_unique']['essays'] == 375 and cov['union_unique']['elements'] == 2181          # not double counted
    assert cov['main']['essays'] == 300 and cov['supplement']['essays'] == 76
    assert sum(cov['union_unique'][c]['excluded_from_A_insufficient_controls'] for c in X.EFFECTIVENESS) == 41
    assert sum(cov['union_unique'][c]['excluded_empty_after_deletion'] for c in X.EFFECTIVENESS) == 1
    assert len(s['failure_ledger']) == 42
    # fake M4: D = removed words/100 exactly (seed offset cancels) - checks seed alignment and averaging
    el = [json.loads(l) for l in open(tmp_path / 'xai002/effects_per_element.jsonl')]
    ok = [x for x in el if x['D_excluded_reason'] is None]
    assert all(abs(x['M4_D_seed_sd']) < 1e-12 for x in ok)
