"""Independent checks of one saved ANA-001 run (python -m dec2026.analysis_verify): sklearn/scipy/lstsq/pandas point
estimates, accepted saved metrics, the first 20 replicates of each universe, intervals from saved replicates, draw hashes."""
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

from dec2026 import analysis_inputs as I
from dec2026 import analysis_run as A
from dec2026 import analysis_stats as S
from dec2026.bundle01_common import sha256_file


def against_accepted(J, near):
    """Point estimates vs metrics already accepted in RUN-001, RUN-003 and the October evaluation."""
    sel = {c['model_id']: c for c in json.loads((A.ROOT / I.RUN001 / 'selection.json').read_text())['candidates']}
    for m in sel:
        near('accepted_RUN001_selection', J('rq1_validation.json')['per_model'][f'qwk|{m}'], sel[m]['qwk']); near('accepted_RUN001_selection', J('rq1_validation.json')['per_model'][f'mae|{m}'], sel[m]['mae'])
    ht = J('rq1_test_extension.json')
    near('historical_M4_minus_M2_point', ht['per_model']['qwk|M4']['point'] - ht['per_model']['qwk|M2']['point'], ht['historical_M4_minus_M2_unchanged']['primary']['qwk_difference']['point'])
    h2, er = J('rq2_h2.json'), J('rq2_errors.json')
    man = I.load_manifest(f'{I.RUN003}/manifest.json', 1009)
    for o in A.OUTPUTS + ['target_retrained|CTRL-LEN']:
        mode, m = o.split('|')
        rel = f'{I.RUN003}/ellipse_test/{mode}/{"source" if mode == "direct_transfer" else "target"}_{m}_metrics.json'
        I.verify(man, [rel])
        acc = json.loads((A.ROOT / rel).read_text())['evaluation']['metrics']
        if o in A.OUTPUTS:
            near('accepted_RUN003_spearman', h2['spearman_points'][o], acc['spearman']['value'])
        if mode == 'target_retrained':
            for k, kk in (('qwk9', 'qwk_native9'), ('mae', 'mae'), ('rmse', 'rmse'), ('spearman', 'spearman')):
                near('accepted_RUN003_errors', er['per_model'][m][k], acc[kk]['value'])


def verify(accepted=True):
    """Independent checks: sklearn/scipy/lstsq points, accepted saved metrics, first 20 replicates by explicit
    materialisation, interval recomputation from saved replicates, draw hashes."""
    A.frozen_config()
    J = lambda n: json.loads((A.OUT / n).read_text())
    log = {}

    def near(name, a, b, tol=1e-9):
        d = float(abs(a - b))
        log.setdefault(name, {'checks': 0, 'max_abs_diff': 0.0, 'tolerance': tol})
        log[name]['checks'] += 1
        log[name]['max_abs_diff'] = max(log[name]['max_abs_diff'], d)
        if not d <= tol:
            raise A.RunError(f'{name}: {a} vs {b}')

    def ci(name, rec, reps):
        x = reps[np.isfinite(reps)]
        if rec['interval_reported']:
            lo, hi = np.quantile(x, [(1 - rec['level']) / 2, (1 + rec['level']) / 2])
            near(name, rec['ci_low'], lo); near(name, rec['ci_high'], hi)
        if len(x) != rec['n_valid'] or (rec['interval_reported'] != (len(x) >= 0.95 * A.B and rec['point'] is not None)):
            raise A.RunError(f'{name}: interval gate/count')

    def draws(tag, design_sha, design):
        dr, sha = S.draw_resamples(design, A.B, A.SEED)
        if sha != design_sha or J(f'replicates/{tag}_universe.json')['cluster_order'] != design.cluster_ids:
            raise A.RunError(f'{tag}: draws not reproduced')
        log[f'draws_{tag}'] = {'checks': 1, 'sha256': sha}
        pos = [np.concatenate([design.members[g] for g in row]) for row in dr[:20]]
        return pos
    if accepted:
        against_accepted(J, near)
    ri = lambda x: np.floor(np.clip(x, 1, 6) + 0.5).astype(int)
    k6 = lambda y, x: cohen_kappa_score(y, ri(x), weights='quadratic', labels=list(range(1, 7)))
    for tag, df in (('rq1_validation', I.persuade_validation()), ('rq1_test_extension', I.persuade_test())):
        r, z = J(f'{tag}.json'), np.load(A.OUT / f'replicates/{tag}.npz')
        des = S.make_design(df['duplicate_group_key'], dict(zip(df['duplicate_group_key'], df['prompt_name'])))

        def q(x):
            v = {m: k6(x['true_score'], x[m].to_numpy()) for m in ['M1', 'M2', 'M3', *A.M4S]}
            a = {m: float(np.abs(np.clip(x[m], 1, 6) - x['true_score']).mean()) for m in v}
            for t in (v, a):
                t['M4'] = np.mean([t[m] for m in A.M4S])
            return v, a
        v, a = q(df)
        pm = lambda k: r['per_model'][k]['point'] if isinstance(r['per_model'][k], dict) else r['per_model'][k]
        for m in v:
            near(f'{tag}_points_sklearn', pm(f'qwk|{m}'), v[m]); near(f'{tag}_points_sklearn', pm(f'mae|{m}'), a[m])
        for k, rec in {**r['qwk_differences'], **r.get('supporting_mae_differences', {})}.items():
            s, t = k.split('|')[1].split('-')
            src = v if k.startswith('qwk') else a
            near(f'{tag}_differences', rec['point'], src[s] - src[t]); ci(f'{tag}_intervals', rec, z[k])
        if tag == 'rq1_test_extension':
            for k, rec in r['per_model'].items():
                ci(f'{tag}_intervals', rec, z[k])
        for b, rows in enumerate(draws(tag, r['draws_sha256'], des)):
            vb, ab = q(df.iloc[rows])
            near(f'{tag}_replicates', z['qwk_diff|M4-M3'][b], vb['M4'] - vb['M3']); near(f'{tag}_replicates', z['qwk_diff|M1-M2'][b], vb['M1'] - vb['M2'])
            near(f'{tag}_replicates', z['qwk_diff|M2-M3'][b], vb['M2'] - vb['M3']); near(f'{tag}_replicates', z['mae_diff|M4-M3'][b], ab['M4'] - ab['M3'])
    df = I.ellipse_test()
    h2, tr, z = J('rq2_h2.json'), J('rq3_traits.json'), np.load(A.OUT / 'replicates/ellipse.npz')
    levels = sorted(set(df['prompt']))

    def rho(x, a, b):
        return spearmanr(x[a], x[b]).statistic

    def part(x, a, t):
        Z = np.column_stack([np.ones(len(x)), rankdata(x['overall']), rankdata(np.log(x['essay_words'])), *[(x['prompt'] == p).to_numpy(float) for p in levels[1:]]])
        Q, _ = np.linalg.qr(Z)
        e = [v - Q @ (Q.T @ v) for v in (rankdata(x[a]), rankdata(x[t]))]
        return np.corrcoef(*e)[0, 1]
    ms = lambda f, x, mode, t: np.mean([f(x, f'{mode}|{m}', t) for m in A.M4S])
    two = lambda f, x, o, t: f(x, o, t) if o.endswith('M2') else ms(f, x, o.split('|')[0], t)
    for m in ('M2', 'M4'):
        near('h2_points_scipy', h2['h2_spearman_target_minus_transfer'][m]['point'], two(rho, df, f'target_retrained|{m}', 'overall') - two(rho, df, f'direct_transfer|{m}', 'overall'))
        ci('h2_intervals', h2['h2_spearman_target_minus_transfer'][m], z[f'rho_diff|{m}'])
        ci('h2_intervals', h2['secondary_macro']['difference_target_minus_transfer'][m], z[f'macro_diff|{m}'])
        g = lambda o: np.nanmean([two(rho, x, o, 'overall') for _, x in df.groupby('prompt')])
        near('macro_points_scipy', h2['secondary_macro']['difference_target_minus_transfer'][m]['point'], g(f'target_retrained|{m}') - g(f'direct_transfer|{m}'))
    for t in A.TRAITS:
        for o, rec in tr['spearman'][t].items():
            near('trait_points_scipy', rec['point'], two(rho, df, o, f'trait_{t}')); ci('trait_intervals', rec, z[f'trait|{t}|{o}'])
        for o, rec in tr['partial_rank'][t].items():
            near('trait_partial_points_qr', rec['point'], two(part, df, o, f'trait_{t}')); ci('trait_intervals', rec, z[f'partial|{t}|{o}'])
    des = S.make_design(df['text_id_kaggle'], dict(zip(df['text_id_kaggle'], df['prompt'])))
    for b, rows in enumerate(draws('ellipse', h2['draws_sha256'], des)):
        x = df.iloc[rows]
        for m in ('M2', 'M4'):
            near('h2_replicates', z[f'rho_diff|{m}'][b], two(rho, x, f'target_retrained|{m}', 'overall') - two(rho, x, f'direct_transfer|{m}', 'overall'))
            near('trait_replicates', z[f'partial|Syntax|target_retrained|{m}'][b], two(part, x, f'target_retrained|{m}', 'trait_Syntax'))

    full = A.load_discourse()
    G, D, W, R = (J(f'rq3_{n}.json') for n in ('groups', 'discrimination', 'within_essay', 'regression'))

    def ols(x, m):
        X = pd.DataFrame({'1': 1.0, 'E': x['effectiveness'] == 'Effective', 'A': x['effectiveness'] == 'Adequate', **{t: x['discourse_type'] == t for t in A.TYPES[1:]},
                          'a': np.log(x['element_words']), 'b': np.log(x['essay_words']), **{c: x[c] for c in A.NUMERIC[2:]}}).astype(float).to_numpy()
        return np.linalg.lstsq(X, x[f'{m}|Av'].to_numpy(float), rcond=None)[0]
    for p in ('main', 'supplement'):
        d, z = A.in_panel(full, p), np.load(A.OUT / f'replicates/discourse_{p}.npz')
        for k, rec in G[p]['classes'].items():
            m, e, c = k.split('|')
            x = d[d[f'{e}_excluded_reason'].isna() & (d['effectiveness'] == c)]
            near('group_points', rec['mean']['point'], x[f'{m}|{e}v'].mean()); ci('group_intervals', rec['mean'], z[f'mean|{m}|{e}v|{c}'])
        ei = d[d['A_excluded_reason'].isna() & (d['effectiveness'] != 'Adequate')]
        for g, rec in D[p]['endpoints'].items():
            x = ei if g == 'pooled' else ei[ei['discourse_type'] == g]
            y = x['effectiveness'] == 'Effective'
            for m in ('M2', 'M4'):
                near('discrimination_points_sklearn', rec[m]['auroc']['point'], roc_auc_score(y, x[f'{m}|Av'])); near('discrimination_points_sklearn', rec[m]['ap']['point'], average_precision_score(y, x[f'{m}|Av']))
                for k in ('auroc', 'ap', 'ap_minus_prevalence'):
                    if 'n_valid' in rec[m][k]:
                        ci('discrimination_intervals', rec[m][k], z[f'{k}|{m}|{g}'])
        des = S.make_design(d['essay_id_comp'], dict(zip(d['essay_id_comp'], d['prompt'])))
        for b, rows in enumerate(draws(f'discourse_{p}', G[p]['draws_sha256'], des)):
            x = d.iloc[rows]
            x = x[x['A_excluded_reason'].isna()]
            e = x[x['effectiveness'] != 'Adequate']
            for m in ('M2', 'M4'):
                near('discourse_replicates', z[f'auroc|{m}|pooled'][b], roc_auc_score(e['effectiveness'] == 'Effective', e[f'{m}|Av']))
                near('discourse_replicates', z[f'mean|{m}|Av|Adequate'][b], x.loc[x['effectiveness'] == 'Adequate', f'{m}|Av'].mean())
                if p == 'main' and R['full_sample_full_rank']:
                    near('regression_replicates', z[f'ols|{m}|Effective-Ineffective'][b], ols(x, m)[1], 1e-8)
        if p == 'main' and R['full_sample_full_rank']:
            x = d[d['A_excluded_reason'].isna()]
            for m in ('M2', 'M4'):
                beta = ols(x, m)
                for c, v in (('Effective-Ineffective', beta[1]), ('Adequate-Ineffective', beta[2]), ('Effective-Adequate', beta[1] - beta[2])):
                    near('regression_points_lstsq', R['contrasts'][m][c]['point'], v, 1e-8); ci('regression_intervals', R['contrasts'][m][c], z[f'ols|{m}|{c}'])
        x = d[d['A_excluded_reason'].isna() & (d['effectiveness'] != 'Adequate')]
        for m in ('M2', 'M4'):
            c = x.pivot_table(index=['essay_id_comp', 'discourse_type'], columns='effectiveness', values=f'{m}|Av', aggfunc='mean').dropna()
            near('within_points_pandas', W[p]['mean_difference'][m]['point'], (c['Effective'] - c['Ineffective']).groupby('essay_id_comp').mean().mean())
            if 'n_valid' in W[p]['mean_difference'][m]:
                ci('within_intervals', W[p]['mean_difference'][m], np.load(A.OUT / f'replicates/within_{p}.npz')[m])
    A.save('verification.json', {'all_passed': True, 'verifier_sha256': sha256_file(__file__), 'checks': log, 'total_checks': sum(v['checks'] for v in log.values())})
    print('verified', sum(v['checks'] for v in log.values()), 'checks')


if __name__ == '__main__':
    verify()
