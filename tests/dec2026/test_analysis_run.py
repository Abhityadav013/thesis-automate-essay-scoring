"""ANA-001 runner integration tests on SYNTHETIC data only (no real-data statistic)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
import pytest

from dec2026 import analysis_run as A
from dec2026 import analysis_stats as S


def persuade(n=240, seed=0):
    g = np.random.default_rng(seed)
    y = g.integers(1, 7, n)
    return pd.DataFrame({'essay_id_comp': [f'e{i:03d}' for i in range(n)], 'duplicate_group_key': [f'g{i:03d}' for i in range(n)], 'prompt_name': [f'p{i % 4}' for i in range(n)], 'true_score': y,
                         **{m: y + g.normal(0, s, n) for m, s in (('M1', 1.2), ('M2', 1.0), ('M3', 1.1), ('M4_seed1', .5), ('M4_seed2', .9), ('M4_seed3', 1.6))}})


def ellipse(n=180, seed=1):
    g = np.random.default_rng(seed)
    y = g.integers(2, 11, n) / 2
    d = {'text_id_kaggle': [f't{i:03d}' for i in range(n)], 'prompt': [f'q{i % 5}' for i in range(n)], 'overall': y, 'essay_words': g.integers(50, 400, n)}
    d.update({f'trait_{t}': np.clip(np.round((y + g.normal(0, .5, n)) * 2) / 2, 1, 5) for t in A.TRAITS})
    d.update({o: y + g.normal(0, .4 + .1 * i, n) for i, o in enumerate(A.OUTPUTS)})
    return pd.DataFrame({**d, 'target_retrained|CTRL-MEAN': 3.0, 'target_retrained|CTRL-LEN': 2 + d['essay_words'] / 400})


def discourse(n_essays=60, seed=2):
    """Elements and per-model rows in the XAI-002 schema; some A-ineligible and one D-ineligible element."""
    g = np.random.default_rng(seed)
    el, pm = [], []
    for e in range(n_essays):
        for j in range(6):
            i = e * 6 + j
            reason = 'empty_after_deletion' if i == 5 else ('insufficient_controls' if i % 37 == 3 else None)
            r = {'essay_id_comp': f'e{e:02d}', 'source_row': i, 'discourse_type': A.TYPES[int(g.integers(7))], 'effectiveness': A.CLASSES[int(g.integers(3))], 'panels': ['main'],
                 'D_excluded_reason': reason if reason == 'empty_after_deletion' else None, 'A_excluded_reason': reason, 'element_words': int(g.integers(1, 60)),
                 'relative_position_mid': float(g.random()), 'boundary_disruption': int(g.integers(2)), 'chunk_change': int(g.integers(2)), 'prompt': f'p{e % 3}',
                 'human_score': 1 + e % 6, 'essay_words': 200 + 7 * e}
            vals = {}
            for m in ['M2', *A.M4S]:
                if reason != 'empty_after_deletion':
                    v = {'D': g.normal(.2, .1), 'A': None if reason else g.normal(0, .1)}
                    v.update(D_clipped_diag=v['D'] * .9, A_clipped_diag=None if reason else v['A'] * .9)
                    vals[m] = v
                    pm.append({'essay_id_comp': r['essay_id_comp'], 'source_row': i, 'model': m, **v})
            for k, kk in (('D', 'D'), ('A', 'A'), ('D_clipped_diag', 'D_clipped_diag'), ('A_clipped_diag', 'A_clipped_diag')):
                ok = bool(vals) and vals['M2'][k] is not None
                r[f'M2_{kk}'] = vals['M2'][k] if ok else None
                r[f'M4_{kk}_seedmean'] = float(np.mean([vals[m][k] for m in A.M4S])) if ok else None
            el.append(r)
    return pd.DataFrame(el), pd.DataFrame(pm)


@pytest.fixture(scope='module')
def disc():
    return A.prepare_discourse(*discourse())


def test_rq1_wiring_seed_means_and_paired_draws():
    df = persuade()
    r, reps, des = A.rq1(df, True, 40)
    y = df['true_score'].to_numpy()
    q = {m: S.persuade_qwk(y, df[m].to_numpy()) for m in ['M1', 'M2', 'M3', *A.M4S]}
    d = r['qwk_differences']
    assert d['qwk_diff|M4-M3']['point'] == pytest.approx(np.mean([q[m] for m in A.M4S]) - q['M3'], abs=1e-12)
    assert d['qwk_diff|M1-M2']['point'] == pytest.approx(q['M1'] - q['M2']) and d['qwk_diff|M2-M3']['point'] == pytest.approx(q['M2'] - q['M3'])
    ens = S.persuade_qwk(y, df[A.M4S].mean(axis=1).to_numpy())
    assert abs(r['per_model']['qwk|M4'] - ens) > 1e-3                                  # seed mean, not ensemble
    assert d['qwk_diff|M4-M3']['level'] == A.L3 and set(r['supporting_mae_differences']) == {'mae_diff|M4-M3', 'mae_diff|M1-M2', 'mae_diff|M2-M3'}
    draws, sha = S.draw_resamples(des, 40, 42)
    assert sha == r['draws_sha256']
    for b in (0, 17, 39):                                                                 # all models on the same materialised draw
        x = df.iloc[S.materialise(des, draws[b])]
        v = {m: S.persuade_qwk(x['true_score'].to_numpy(), x[m].to_numpy()) for m in q}
        assert reps['qwk_diff|M4-M3'][b] == pytest.approx(np.mean([v[m] for m in A.M4S]) - v['M3'], abs=1e-12)
        m, s = S.mae_rmse_clipped(x['true_score'].to_numpy(), x['M1'].to_numpy(), 1, 6)
        assert reps['mae|M1'][b] == pytest.approx(m) and reps['rmse|M1'][b] == pytest.approx(s)
    t, _, _ = A.rq1(df, False, 10)
    assert t['qwk_differences']['qwk_diff|M4-M3']['level'] == 0.95 and 'supporting_mae_differences' not in t


def test_rq1_identical_models_zero():
    df = persuade()
    for m in A.M4S:
        df[m] = df['M3']
    r, reps, _ = A.rq1(df, True, 30)
    assert np.abs(reps['qwk_diff|M4-M3']).max() < 1e-15 and abs(r['qwk_differences']['qwk_diff|M4-M3']['point']) < 1e-15


def test_shared_rank_optimisation_equals_approved_helpers():
    df = ellipse()
    cols, M = A.ellipse_matrix(df)
    lev = sorted(set(df['prompt']))
    pr = np.array([lev.index(p) for p in df['prompt']])
    for rows in (np.arange(len(df)), np.random.default_rng(3).integers(0, len(df), len(df))):
        r, x = A.ellipse_stats(cols, M, pr, lev, rows), df.iloc[rows]
        for o in A.OUTPUTS:
            assert r[f'rho|{o}'] == pytest.approx(S.spearman(x[o].to_numpy(), x['overall'].to_numpy()), abs=1e-12)
            for t in A.TRAITS:
                assert r[f'trait|{t}|{o}'] == pytest.approx(S.spearman(x[o].to_numpy(), x[f'trait_{t}'].to_numpy()), abs=1e-12)
                p = S.partial_rank_association(x[o].to_numpy(), x[f'trait_{t}'].to_numpy(), [x['overall'].to_numpy(), np.log(x['essay_words'].to_numpy())], x['prompt'].to_numpy(), lev)
                assert r[f'partial|{t}|{o}'] == pytest.approx(p, abs=1e-11)
            assert r[f'macro|{o}'] == pytest.approx(np.mean([S.spearman(g[o].to_numpy(), g['overall'].to_numpy()) for _, g in x.groupby('prompt')]), abs=1e-12)
        for m in ('M2', 'M4'):
            src = lambda mode: r[f'rho|{mode}|M2'] if m == 'M2' else np.mean([r[f'rho|{mode}|{k}'] for k in A.M4S])
            assert r[f'rho_diff|{m}'] == pytest.approx(src('target_retrained') - src('direct_transfer'), abs=1e-15)


def test_ellipse_constant_output_and_dropped_prompts_are_counted():
    df = ellipse()
    df['direct_transfer|M2'] = 2.0
    df.loc[df['prompt'] == 'q0', 'target_retrained|M2'] = 3.0                            # one prompt undefined
    h2, tr, _, _ = A.ellipse_all(df, 30)
    d = h2['h2_spearman_target_minus_transfer']
    assert d['M2']['point'] is None and d['M2']['n_undefined'] == 30 and d['M2']['interval_status'] == 'unavailable: point estimate undefined'
    assert d['M4']['interval_reported'] and d['M4']['level'] == 0.975
    assert h2['secondary_macro']['prompts_dropped_in_point']['target_retrained|M2'] == 1
    assert h2['secondary_macro']['prompt_replicates_dropped_total']['target_retrained|M2'] == 30
    assert tr['partial_rank']['Syntax']['direct_transfer|M2']['point'] is None
    json.dumps(A.clean(h2), allow_nan=False)


def test_rq2_errors_native_scale_and_constant_control():
    df = ellipse()
    r = A.rq2_errors(df)
    assert r['per_model']['CTRL-MEAN']['spearman'] is None and r['per_model']['CTRL-MEAN']['qwk9'] == 0
    assert r['per_model']['M4']['qwk9'] == pytest.approx(np.mean([S.ellipse_qwk9(df['overall'].to_numpy(), df[f'target_retrained|{m}'].to_numpy()) for m in A.M4S]))


def test_discourse_eligibility_and_join_refusals():
    el, pm = discourse()
    d = A.prepare_discourse(el, pm)
    assert int((~d['eligible_D']).sum()) == 1 and d.loc[~d['eligible_A'], 'M2|Av'].isna().all() and d.loc[d['eligible_A'], 'M4|Av'].notna().all()
    assert np.allclose(d.loc[d['eligible_A'], 'ln_element_words'], np.log(d.loc[d['eligible_A'], 'element_words']))
    with pytest.raises(A.RunError):
        A.prepare_discourse(el, pm.iloc[1:])                                             # missing per-model key
    bad = el.copy()
    bad.loc[0, 'M4_A_seedmean'] += 1e-6
    with pytest.raises(A.RunError):
        A.prepare_discourse(bad, pm)                                                     # saved seed mean not the mean
    bad = el.copy()
    bad.loc[0, 'A_excluded_reason'] = 'insufficient_controls'
    with pytest.raises(A.RunError):
        A.prepare_discourse(bad, pm)                                                     # status and finite values disagree


def test_panel_endpoints_match_direct_calculation(disc):
    g, dis, reg, reps, des = A.panel_all(disc, True, 25)
    a = disc[disc['eligible_A']]
    ei = a[a['effectiveness'] != 'Adequate']
    for m in ('M2', 'M4'):
        assert dis['endpoints']['pooled'][m]['auroc']['point'] == pytest.approx(S.auroc(ei[f'{m}|Av'].to_numpy(), (ei['effectiveness'] == 'Effective').to_numpy()))
        for c in A.CLASSES:
            assert g['classes'][f'{m}|A|{c}']['mean']['point'] == pytest.approx(a.loc[a['effectiveness'] == c, f'{m}|Av'].mean())
    assert g['classes']['M2|D|Adequate']['elements'] >= g['classes']['M2|A|Adequate']['elements'] and g['exclusions']['D'] == {'empty_after_deletion': 1}
    X = pd.get_dummies(a[['effectiveness', 'discourse_type']]).astype(float).drop(columns=['effectiveness_Ineffective', 'discourse_type_Claim'])
    X = np.c_[np.ones(len(a)), X, np.log(a['element_words']), np.log(a['essay_words']), a[A.NUMERIC[2:]].astype(float)]
    beta = np.linalg.lstsq(X, a['M4|Av'].to_numpy(float), rcond=None)[0]                 # columns: 1, Adequate, Effective, ...
    c = reg['contrasts']['M4']
    assert c['Effective-Ineffective']['point'] == pytest.approx(beta[2]) and c['Effective-Adequate']['point'] == pytest.approx(beta[2] - beta[1])
    assert c['Effective-Ineffective']['level'] == 0.975 and c['Adequate-Ineffective']['level'] == 0.95 and reg['fits']['M4']['n'] == len(a)
    x = disc.iloc[S.materialise(des, S.draw_resamples(des, 25, 42)[0][4])]               # duplicated essays carry every element
    x = x[x['eligible_A']]
    X, _, con = A.regression_design(x)
    assert reps['ols|M2|Effective-Ineffective'][4] == pytest.approx(S.ols_contrasts(X, x['M2|Av'].to_numpy(), con)['contrasts']['Effective-Ineffective'], abs=1e-12)
    assert reps['mean|M4|Av|Effective'][4] == pytest.approx(x.loc[x['effectiveness'] == 'Effective', 'M4|Av'].mean())


def test_reversed_direction_is_retained(disc):
    d = disc.copy()
    for m in A.EFFECTS:
        d[f'{m}|Av'] = np.where(d['eligible_A'], np.where(d['effectiveness'] == 'Effective', -1.0, 1.0) + d['source_row'] * 1e-5, np.nan)
    _, dis, reg, _, _ = A.panel_all(d, True, 5)
    assert dis['endpoints']['pooled']['M2']['auroc']['point'] == 0.0 and reg['contrasts']['M2']['Effective-Ineffective']['point'] < -1.9


def test_full_sample_rank_failure_stops_regression_only(disc):
    d = disc.copy()
    d['chunk_change'] = 0
    g, dis, reg, _, _ = A.panel_all(d, True, 5)
    assert reg['full_sample_full_rank'] is False and 'contrasts' not in reg and reg['status'].startswith('STOPPED')
    assert g['classes'] and dis['endpoints']['pooled']['M4']['auroc']['point'] is not None
    json.dumps(A.clean(reg), allow_nan=False)


def test_reporting_gates():
    des = S.make_design(['a', 'b', 'c', 'd'], {'a': 's1', 'b': 's1', 'c': 's2', 'd': 's3'})
    assert A.interval_gate(des, ['a', 'c'])['blocked_reason'] is None and A.interval_gate(des, ['a', 'c'])['contributing_singleton_strata'] == 1
    assert 'singleton' in A.interval_gate(des, ['c', 'd'])['blocked_reason'] and '1 contributing' in A.interval_gate(des, ['a'])['blocked_reason']
    r = A.pack(0.3, None, .95, gate=A.interval_gate(des, ['a']))
    assert r['point'] == 0.3 and r['ci_low'] is None
    x = np.linspace(0, 1, 5000)
    x[:250] = np.nan
    assert A.pack(0.5, x, .95)['interval_reported']                                       # exactly 4750 valid
    x[250] = np.nan
    r = A.pack(0.5, x, .95, undefined_reason='why')
    assert r['point'] == 0.5 and r['interval_status'] == 'unavailable: insufficient valid replicates' and r['undefined_reasons'] == {'why': 251}
    x[300] = np.inf
    with pytest.raises(S.StatsError):
        A.pack(0.5, x, .95)
    with pytest.raises(A.RunError):
        A.clean({'x': float('inf')})


def test_absent_class_replicates_counted(disc):
    d = disc.copy()
    d['effectiveness'] = 'Effective'
    i = d.index[d['eligible_A']][0]
    d.loc[i, 'effectiveness'] = 'Ineffective'
    _, dis, _, reps, des = A.panel_all(d, False, 200)
    e = dis['endpoints']['pooled']
    miss = int((~(S.draw_resamples(des, 200, 42)[0] == des.cluster_ids.index(d.loc[i, 'essay_id_comp'])).any(axis=1)).sum())
    assert e['replicates_without_ineffective'] == e['M2']['auroc']['n_undefined'] == e['M2']['ap']['n_undefined'] == miss > 0
    assert e['M2']['auroc']['point'] is not None and not e['M2']['auroc']['interval_reported']


def test_within_essay_filters_ineligible_and_single_essay_is_point_only(disc):
    r, reps, des = A.within_essay(disc, 50)
    a = disc[disc['eligible_A'] & (disc['effectiveness'] != 'Adequate')]
    c = a.pivot_table(index=['essay_id_comp', 'discourse_type'], columns='effectiveness', values='M4|Av').dropna()
    e = (c['Effective'] - c['Ineffective']).groupby('essay_id_comp').mean()
    assert r['n_eligible_essays'] == len(e) == des.n_clusters and r['mean_difference']['M4']['point'] == pytest.approx(e.mean())
    one, reps, _ = A.within_essay(disc[disc['essay_id_comp'] == e.index[0]], 50)
    assert one['mean_difference']['M2']['point'] is not None and one['mean_difference']['M2']['ci_low'] is None and not reps


def test_config_gate_refuses_pending_or_changed_hash(tmp_path):
    from dec2026.bundle01_common import sha256_file
    (tmp_path / 'f').write_text('x')
    h = {'f': sha256_file(tmp_path / 'f')}
    cfg = {'status': {'implementation': 'R1 ACCEPTED'}, 'protocol_sha256': h, 'inputs_sha256': h, 'additional_inputs_sha256': h, 'code_sha256': h}
    assert A.check_config(cfg, tmp_path) == 4
    for bad in ({**cfg, 'code_sha256': 'PENDING'}, {**cfg, 'inputs_sha256': {'f': '0' * 64}}, {**cfg, 'status': {'implementation': 'CORRECTION R1 PENDING'}}):
        with pytest.raises(A.RunError):
            A.check_config(bad, tmp_path)


def test_tables_and_figures_trace_to_source(disc, tmp_path):
    from dec2026 import analysis_figures as V
    df = ellipse()
    h2, tr, _, _ = A.ellipse_all(df, 20)
    g, dis, reg, _, _ = A.panel_all(disc, True, 20)
    w, _, _ = A.within_essay(disc, 20)
    bench = {m: {k: 1.0 for k in ('median_seconds_per_essay', 'p95_seconds_per_essay', 'throughput_essays_per_second', 'cold_load_seconds', 'process_peak_rss_bytes', 'listed_artifact_bytes')}
             for m in ('M1', 'M2', 'M3', 'M4_mean_of_seeds')}
    src = A.clean({'val': A.rq1(persuade(), True, 20)[0], 'test': A.rq1(persuade(), False, 20)[0], 'h2': h2, 'tr': tr, 'err': A.rq2_errors(df), 'reg': reg, 'grp': {'main': g, 'supplement': g},
                   'dis': {'main': dis, 'supplement': dis}, 'win': {'main': w, 'supplement': w}, 'cost': {'benchmark_persuade_train_sample': bench}})
    T = V.build_tables(src)
    figs = V.make_figures(T)
    assert len(figs) == 6 and V.check_plotted(figs, src) > 60
    src['h2']['h2_spearman_target_minus_transfer']['M2']['point'] += 1e-9                  # mismatch is detected
    with pytest.raises(A.RunError):
        V.check_plotted(figs, src)


def test_end_to_end_run_verify_figures_on_synthetic(monkeypatch, tmp_path):
    """Whole command path with injected synthetic inputs: run -> independent verification -> tables/figures -> manifest."""
    from dec2026 import analysis_figures as V
    from dec2026 import analysis_verify as K
    el, pm = discourse()
    el['panels'] = [['main'] if int(e[1:]) < 40 else ['supplement'] for e in el['essay_id_comp']]
    real = A.ROOT
    monkeypatch.setattr(A, 'OUT', tmp_path / 'results/out')
    (tmp_path / 'results/out').mkdir(parents=True)
    monkeypatch.setattr(A, 'B', 60)
    for f in ('rq1', 'ellipse_all', 'panel_all', 'within_essay'):                         # default arguments bind B at definition
        g = getattr(A, f)
        monkeypatch.setattr(g, '__defaults__', (60,))
    monkeypatch.setattr(A, 'frozen_config', lambda: None)
    monkeypatch.setattr(A, 'load_discourse', lambda: A.prepare_discourse(el, pm))
    monkeypatch.setattr(A.I, 'persuade_validation', lambda: persuade())
    monkeypatch.setattr(A.I, 'persuade_test', lambda: persuade(300, 5))
    monkeypatch.setattr(A.I, 'ellipse_test', lambda: ellipse())
    bench = {m: {k: 1.5 for k in ('median_seconds_per_essay', 'p95_seconds_per_essay', 'throughput_essays_per_second', 'cold_load_seconds', 'process_peak_rss_bytes', 'listed_artifact_bytes')}
             for m in ('M1', 'M2', 'M3', 'M4_mean_of_seeds')}
    monkeypatch.setattr(A, 'costs', lambda: {'benchmark_persuade_train_sample': bench})
    A.run()
    K.verify(accepted=False)
    assert json.loads((A.OUT / 'verification.json').read_text())['total_checks'] > 500
    with pytest.raises(A.RunError):
        A.run()                                                                          # never overwrites
    monkeypatch.setattr(A, 'ROOT', tmp_path)
    V.main()
    assert len(list((tmp_path / 'figures').rglob('*.png'))) == 6 and len(list((A.OUT / 'tables').glob('*.csv'))) == 10
    assert real != A.ROOT
