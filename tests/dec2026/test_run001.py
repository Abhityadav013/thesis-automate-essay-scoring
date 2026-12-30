"""RUN-001 helper tests: finalist selection (all winner families, distinctness, A3 boundary, no chaining, order,
invalid metrics), M4 mean-of-seeds, timing-sample rule, shard preflight, historical metric conversion and the
historical-prediction recomputation guard. Synthetic inputs only (no corpus, no fitting)."""
import hashlib
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import numpy as np
import pytest
from dec2026 import run001 as R


def C(m, q, e=.5, t=.01):
    return {'model_id': m, 'qwk': q, 'mae': e, 'seconds_per_essay': t}


def sel(*cs):
    out = R.select_finalists(list(cs))
    return out['predictive_finalist'], out['interpretable_finalist']


# ---------------------------------------------------------------- winner families and distinctness
def test_neural_winner_interpretable_is_best_of_m1_m2():
    assert sel(C('M1', .70), C('M2', .80), C('M3', .75), C('M4', .86)) == ('M4', 'M2')
    assert sel(C('M1', .82), C('M2', .80), C('M3', .85), C('M4', .70)) == ('M3', 'M1')


def test_m1_or_m2_winner_then_other_is_alternative_no_forced_neural():
    assert sel(C('M1', .90), C('M2', .60), C('M3', .89), C('M4', .88)) == ('M1', 'M2')
    assert sel(C('M1', .50), C('M2', .90), C('M3', .89), C('M4', .88)) == ('M2', 'M1')


def test_interpretable_ties_recomputed_in_remaining_set():
    # M2 wins overall on MAE; M1 is alternative even though it ties M2 and M3 is close
    assert sel(C('M1', .80, .6), C('M2', .80, .5), C('M3', .79995, .1), C('M4', .7), ) == ('M3', 'M2')
    # top QWK M4 with M1/M2 lower: interpretable tie M1 vs M2 within 1e-4 of THEIR top -> MAE
    assert sel(C('M1', .80, .4), C('M2', .80005, .5), C('M3', .7), C('M4', .9)) == ('M4', 'M1')


def test_tie_breakers_mae_then_timing_then_id():
    assert sel(C('M1', .8, .5, .02), C('M2', .8, .5, .01), C('M3', .1), C('M4', .1)) == ('M2', 'M1')
    assert sel(C('M1', .8, .5, .01), C('M2', .8, .5, .01), C('M3', .1), C('M4', .1)) == ('M1', 'M2')
    assert sel(C('M3', .8, .5, .01), C('M4', .8, .5, .01), C('M1', .1), C('M2', .2))[0] == 'M3'


def test_a3_exact_boundary_and_no_chaining():
    # lower-MAE M3 exactly 0.0001 below the top does not displace M4
    assert sel(C('M4', .8, .9), C('M3', .7999, .01), C('M1', .1), C('M2', .2))[0] == 'M4'
    assert sel(C('M4', .8, .9), C('M3', .7999000001, .01), C('M1', .1), C('M2', .2))[0] == 'M3'
    out = R.select_finalists([C('M4', .8, .9), C('M3', .79991, .9), C('M2', .79982, .01), C('M1', .1)])
    assert out['predictive_finalist'] == 'M3' and out['trace']['predictive']['tied_with_top'] == ['M3', 'M4']


def test_order_independence_over_all_permutations():
    cs = [C('M1', .80, .45), C('M2', .80005, .5), C('M3', .79995, .40, .02), C('M4', .7999, .1)]
    # top M2 .80005; M1 ties (diff .00005), M3 exactly .0001 below is NOT tied; M1 wins on MAE, M2 is alternative
    res = {sel(*p) for p in itertools.permutations(cs)}
    assert res == {('M1', 'M2')}


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), None, True, '0.8'])
def test_invalid_metrics_rejected(bad):
    for field in ('qwk', 'mae', 'seconds_per_essay'):
        cs = [C('M1', .8), C('M2', .7), C('M3', .6), C('M4', .5)]
        cs[2][field] = bad
        with pytest.raises(R.BundleError):
            R.select_finalists(cs)


def test_candidate_set_must_be_exactly_m1_to_m4_and_timing_positive():
    with pytest.raises(R.RunError):
        R.select_finalists([C('M1', .8), C('M2', .7), C('M3', .6)])
    with pytest.raises(R.RunError):
        R.select_finalists([C('M1', .8), C('M2', .7), C('M3', .6), C('M3', .5)])
    with pytest.raises(R.RunError):
        R.select_finalists([C('M1', .8, t=0), C('M2', .7), C('M3', .6), C('M4', .5)])


def test_m4_mean_of_three_seed_metrics_not_best_seed():
    m = R.m4_mean_of_seeds([{'qwk': .86, 'mae': .42, 'seconds_per_essay': .1},
                            {'qwk': .87, 'mae': .40, 'seconds_per_essay': .3},
                            {'qwk': .85, 'mae': .44, 'seconds_per_essay': .2}])
    assert np.isclose(m['qwk'], .86) and np.isclose(m['mae'], .42) and np.isclose(m['seconds_per_essay'], .2)
    with pytest.raises(R.RunError):
        R.m4_mean_of_seeds([{'qwk': .8}] * 2)
    with pytest.raises(R.RunError):
        R.m4_mean_of_seeds([{'qwk': .8}, {'qwk': float('nan')}, {'qwk': .8}])


# ---------------------------------------------------------------- timing sample
def test_timing_sample_rule_is_deterministic_score_blind_and_order_free():
    ids = [f'ID{i:04d}' for i in range(300)]
    s = R.timing_sample(ids)
    exp = sorted(ids, key=lambda i: hashlib.sha256(('RUN-001-timing:' + i).encode()).hexdigest())[:100]
    assert s == exp and len(set(s)) == 100
    assert R.timing_sample(list(reversed(ids))) == s
    with pytest.raises(R.BundleError):
        R.timing_sample(ids + ['ID0001'])


# ---------------------------------------------------------------- shard preflight
def _touch(d, *names):
    for n in names:
        (d / n).write_text('{}')


def test_shard_preflight_complete_and_incomplete(tmp_path):
    assert R.shard_preflight(tmp_path / 'missing')['complete'] == []
    _touch(tmp_path, 'plan.json', 'shard_00000.npz', 'shard_00000.json', 'shard_00000_stats.json', 'invocation_000.json')
    assert R.shard_preflight(tmp_path)['complete'] == [0]
    for partial in (('shard_00001.npz',), ('shard_00001.npz', 'shard_00001.json'), ('shard_00001_stats.json',)):
        d = tmp_path / ('p' + str(len(partial)) + partial[0][-8:-4])
        d.mkdir()
        _touch(d, 'plan.json', *partial)
        with pytest.raises(R.RunError, match='incomplete'):
            R.shard_preflight(d)
    d = tmp_path / 'stray'
    d.mkdir()
    _touch(d, 'shard_00000.npz.tmp')
    with pytest.raises(R.RunError):
        R.shard_preflight(d)


def test_shard_stats_must_be_measured(tmp_path):
    (tmp_path / 'plan.json').write_text(json.dumps({'shard_size': 2}))
    (tmp_path / 'shard_00000_stats.json').write_text(json.dumps({'ids': ['a', 'b'], 'seconds': 1.5,
                                                                   'essays': [{'chunks': 1, 'tokens': 3}] * 2}))
    (tmp_path / 'shard_00001_stats.json').write_text(json.dumps({'ids': ['c'], 'seconds': None,
                                                                   'essays': [{'chunks': 1, 'tokens': 3}]}))
    with pytest.raises(R.RunError, match='measured runtime'):
        R.verify_shard_stats(tmp_path, ['a', 'b', 'c'])
    (tmp_path / 'shard_00001_stats.json').write_text(json.dumps({'ids': ['c'], 'seconds': .5,
                                                                   'essays': [{'chunks': 2, 'tokens': 9}]}))
    assert R.verify_shard_stats(tmp_path, ['a', 'b', 'c'])['chunks'] == 4
    with pytest.raises(R.RunError, match='ids differ'):
        R.verify_shard_stats(tmp_path, ['a', 'x', 'c'])


# ---------------------------------------------------------------- historical metric semantics (PERSUADE 1..6)
def test_known_metric_conversion_half_up_and_clipping():
    t = R.prediction_table(['a', 'b', 'c', 'd', 'e'], [1, 2, 3, 6, 4], [0.2, 2.5, 3.49999, 6.7, 4.5])
    assert t['prediction_integer'].tolist() == [1, 3, 3, 6, 5]
    assert t['prediction_clipped'].tolist() == [1.0, 2.5, 3.49999, 6.0, 4.5]
    m = R.persuade_metrics([1, 2, 3, 6, 4], [0.2, 2.5, 3.49999, 6.7, 4.5])
    assert np.isclose(m['mae_clipped'], (0 + .5 + .49999 + 0 + .5) / 5) and m['raw_outside_1_6'] == 2
    assert R.persuade_metrics([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6])['qwk'] == 1.0
    with pytest.raises(Exception):
        R.persuade_metrics([1, 2], [1, float('nan')])


def test_recompute_refuses_misaligned_historical_predictions(tmp_path, monkeypatch):
    import pandas as pd
    va = pd.DataFrame({'essay_id_comp': ['a', 'b', 'c'], 'true_score': [1, 3, 6]})
    f = tmp_path / 'p.csv'
    R.prediction_table(['a', 'b', 'c'], [1, 3, 6], [1.2, 3.0, 5.5]).to_csv(f, index=False)
    monkeypatch.setattr(R, 'ROOT', tmp_path)
    r = R._recompute('p.csv', va)
    assert r['stored_clipped_integer_consistent'] and r['n'] == 3
    R.prediction_table(['a', 'c', 'b'], [1, 6, 3], [1.2, 5.5, 3.0]).to_csv(f, index=False)
    with pytest.raises(R.RunError, match='ids/order'):
        R._recompute('p.csv', va)
    R.prediction_table(['a', 'b', 'c'], [1, 4, 6], [1.2, 3.0, 5.5]).to_csv(f, index=False)
    with pytest.raises(R.RunError, match='true scores'):
        R._recompute('p.csv', va)


def test_write_new_never_overwrites(tmp_path):
    R.write_new(tmp_path / 'x.json', {'a': 1})
    with pytest.raises(FileExistsError):
        R.write_new(tmp_path / 'x.json', {'a': 2})
