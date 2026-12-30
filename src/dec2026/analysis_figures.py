"""ANA-001 tables and figures, built only from the saved result JSON of one run (no statistics computed here).

  python -m dec2026.analysis_figures          tables + figures
  python -m dec2026.analysis_figures r2       figures only, redrawn into <run_id>_r2 with their own check record

Every table row carries its source file and key path. After drawing, marker positions and interval ends are read back from
the matplotlib artists and compared with the JSON values at those paths; axis labels are compared with the row labels.
"""
from __future__ import annotations

import csv
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from dec2026 import analysis_run as A

COLOUR = {'M2': '#257de0', 'M4': '#f47230', 'contrast': '#257de0'}
MARKER = {'M2': 'o', 'M4': 's', 'contrast': 'o'}
INK, MUTED, GRID = '#191919', '#666666', '#e3e3e3'
MODE = {'direct_transfer': 'Direct transfer', 'target_retrained': 'Target-retrained'}
F = {'val': 'rq1_validation.json', 'test': 'rq1_test_extension.json', 'h2': 'rq2_h2.json', 'err': 'rq2_errors.json', 'reg': 'rq3_regression.json', 'grp': 'rq3_groups.json',
     'dis': 'rq3_discrimination.json', 'win': 'rq3_within_essay.json', 'tr': 'rq3_traits.json', 'cost': 'costs_prompts.json'}


def at(src, path):
    o = src[path[0]]
    for k in path[1:]:
        o = o[k]
    return o


def row(src, table, label, series, path):
    """One table row from a packed estimate (dict with point/ci) or a bare number."""
    o = at(src, path)
    d = o if isinstance(o, dict) else {'point': o}
    return {'table': table, 'label': label, 'series': series, 'point': d['point'], 'ci_low': d.get('ci_low'), 'ci_high': d.get('ci_high'), 'level': d.get('level'),
            'n_valid': d.get('n_valid'), 'n_undefined': d.get('n_undefined'), 'interval_status': d.get('interval_status', 'point only'),
            'source_file': F[path[0]], 'source_path': json.dumps(path[1:])}


def build_tables(src):
    T, R = {}, lambda *a: row(src, *a)
    pairs = ('M4-M3', 'M1-M2', 'M2-M3')
    nice = lambda p: p.replace('-', ' − ')
    T['rq1_contrasts'] = [R('validation QWK (planned)', nice(p), 'contrast', ['val', 'qwk_differences', f'qwk_diff|{p}']) for p in pairs] + \
                         [R('validation MAE (supporting)', nice(p), 'contrast', ['val', 'supporting_mae_differences', f'mae_diff|{p}']) for p in pairs] + \
                         [R('test QWK (exploratory extension)', nice(p), 'contrast', ['test', 'qwk_differences', f'qwk_diff|{p}']) for p in pairs]
    T['rq1_models'] = [R(f'{n} {k}', m, m, [s, 'per_model', f'{k}|{m}']) for s, n in (('val', 'validation'), ('test', 'test')) for k in ('qwk', 'mae', 'rmse') for m in ('M1', 'M2', 'M3', 'M4')]
    T['rq2_h2'] = [R('Spearman difference (planned)', f'{m}: retrained − transfer', m, ['h2', 'h2_spearman_target_minus_transfer', m]) for m in ('M2', 'M4')] + \
                  [R('macro within-prompt difference (exploratory)', f'{m}: retrained − transfer', m, ['h2', 'secondary_macro', 'difference_target_minus_transfer', m]) for m in ('M2', 'M4')] + \
                  [R('Spearman by mode', MODE[mode], m, ['h2', 'spearman_points', f'{mode}|{m}']) for mode in A.MODES for m in ('M2', 'M4')]
    T['rq2_errors'] = [R(k, m, m, ['err', 'per_model', m, k]) for k in ('qwk9', 'mae', 'rmse', 'spearman') for m in ('M2', 'M4', 'CTRL-MEAN', 'CTRL-LEN')]
    if src['reg']['full_sample_full_rank']:
        T['rq3_regression'] = [R('adjusted contrast', nice(c), m, ['reg', 'contrasts', m, c]) for c in ('Effective-Ineffective', 'Adequate-Ineffective', 'Effective-Adequate') for m in ('M2', 'M4')]
    T['rq3_groups'] = [R(f'{p} mean {e}', c, m, ['grp', p, 'classes', f'{m}|{e}|{c}', 'mean']) for p in ('main', 'supplement') for e in ('A', 'D') for c in A.CLASSES for m in ('M2', 'M4')]
    T['rq3_within_essay'] = [R(p, f"{n} (n = {src['win'][p]['n_eligible_essays']} essay{'s' if src['win'][p]['n_eligible_essays'] != 1 else ''})", m, ['win', p, 'mean_difference', m])
                             for p, n in (('main', 'Main'), ('supplement', 'Supplement')) for m in ('M2', 'M4')]
    T['rq3_discrimination'] = []
    for p in ('main', 'supplement'):
        for g, e in src['dis'][p]['endpoints'].items():
            lab = f"{'All types' if g == 'pooled' else g} ({e['n_effective']} E / {e['n_ineffective']} I)"
            T['rq3_discrimination'] += [R(f'{p} {k}', lab, m, ['dis', p, 'endpoints', g, m, k]) for k in ('auroc', 'ap', 'ap_minus_prevalence') for m in ('M2', 'M4')]
            T['rq3_discrimination'].append(R(f'{p} prevalence', lab, 'reference', ['dis', p, 'endpoints', g, 'prevalence']))
    T['rq3_traits'] = [R(f'{k}|{mode}', t, m, ['tr', k, t, f'{mode}|{m}']) for k in ('spearman', 'partial_rank') for mode in A.MODES for t in A.TRAITS for m in ('M2', 'M4')]
    T['costs'] = [R(k, m, m, ['cost', 'benchmark_persuade_train_sample', m, k]) for k in ('median_seconds_per_essay', 'p95_seconds_per_essay', 'throughput_essays_per_second', 'cold_load_seconds', 'process_peak_rss_bytes', 'listed_artifact_bytes')
                  for m in ('M1', 'M2', 'M3', 'M4_mean_of_seeds')]
    return T


def forest(ax, rows, title, xlabel, ref=None):
    """Horizontal point/interval plot. Hollow marker = defined point without a reported interval. Returns drawn artists."""
    labels = list(dict.fromkeys(r['label'] for r in rows))
    series = list(dict.fromkeys(r['series'] for r in rows))
    off = {s: 0.0 if len(series) == 1 else (i - (len(series) - 1) / 2) * 0.3 for i, s in enumerate(series)}
    drawn = []
    for r in rows:
        y, has, c = labels.index(r['label']) + off[r['series']], r['ci_low'] is not None, COLOUR[r['series']]
        bar = ax.plot([r['ci_low'], r['ci_high']], [y, y], color=c, lw=2, solid_capstyle='round', zorder=2)[0] if has else None
        mk = ax.plot([r['point']], [y], MARKER[r['series']], ms=7, mfc=c if has else 'white', mec=c, mew=1.5, zorder=3)[0]
        drawn.append((r, mk, bar))
    if ref is not None:
        ax.axvline(ref, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.4, -0.6)
    ax.set_title(title, loc='left', fontsize=10, color=INK)
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.tick_params(length=0, labelsize=9, colors=INK)
    ax.xaxis.set_major_locator(MaxNLocator(5))                       # few ticks: labels must not collide
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    return ax, labels, drawn


def legend(fig, hollow=False):
    h = [Line2D([], [], color=COLOUR[m], marker=MARKER[m], lw=2, ms=7, label=n) for m, n in (('M2', 'M2 (TF-IDF Ridge)'), ('M4', 'M4 (fine-tuned DeBERTa, mean over seeds)'))]
    if hollow:
        h.append(Line2D([], [], color=MUTED, marker='o', mfc='white', lw=0, ms=7, label='point only (no interval reported)'))
    fig.legend(handles=h, loc='outside lower center', ncol=3, frameon=False, fontsize=9)


def make_figures(T):
    sel = lambda t, name: [r for r in T[t] if r['table'] == name]
    figs, new = {}, lambda r, c, h, **k: plt.subplots(r, c, figsize=(10, h), layout='constrained', squeeze=False, **k)
    f, ax = new(1, 2, 2.7)
    figs['fig_rq1_contrasts'] = (f, [forest(ax[0, 0], sel('rq1_contrasts', 'validation QWK (planned)'), 'PERSUADE validation: planned contrasts', 'QWK difference (98.33% interval)', 0),
                                     forest(ax[0, 1], sel('rq1_contrasts', 'test QWK (exploratory extension)'), 'PERSUADE test: exploratory extension', 'QWK difference (95% interval)', 0)])
    f, ax = new(1, 2, 2.6)
    figs['fig_rq2_transfer'] = (f, [forest(ax[0, 0], sel('rq2_h2', 'Spearman by mode'), 'ELLIPSE test: rank agreement with Overall', 'Spearman correlation (point estimates)'),
                                    forest(ax[0, 1], sel('rq2_h2', 'Spearman difference (planned)'), 'Planned H2 contrasts', 'Spearman difference (97.5% interval)', 0)])
    legend(f, True)
    if 'rq3_regression' in T:
        f, ax = new(1, 2, 3.0)
        figs['fig_rq3_adjusted_sensitivity'] = (f, [forest(ax[0, 0], T['rq3_regression'], 'Main panel: adjusted contrasts in A', 'Difference in A, score points\n(Effective − Ineffective 97.5%; others 95%)', 0),
                                                    forest(ax[0, 1], T['rq3_within_essay'],
                                                           'Within essay and type: Effective − Ineffective', 'Difference in A, score points (95% interval)', 0)])
        legend(f, True)
    f, ax = new(2, 2, 4.6, sharex='row')
    figs['fig_rq3_group_means'] = (f, [forest(ax[i, j], sel('rq3_groups', f'{p} mean {e}'), f'{n}: mean {e}', f'{d} (95% interval)', 0)
                                       for i, (e, d) in enumerate((('A', 'Control-adjusted sensitivity A, score points'), ('D', 'Deletion effect D, score points')))
                                       for j, (p, n) in enumerate((('main', 'Main panel'), ('supplement', 'Enriched supplement')))])
    legend(f)
    f, ax = new(1, 2, 4.6)
    figs['fig_rq3_discrimination'] = (f, [forest(ax[0, j], sel('rq3_discrimination', f'{p} auroc'), n, 'AUROC, Effective vs Ineffective (95% interval)', 0.5)
                                          for j, (p, n) in enumerate((('main', 'Main panel'), ('supplement', 'Enriched supplement')))])
    for a in ax.flat:
        a.set_xlim(-0.03, 1.03)
    legend(f, True)
    f, ax = new(2, 2, 6.2, sharex='row')
    figs['fig_rq3_traits'] = (f, [forest(ax[i, j], sel('rq3_traits', f'{k}|{mode}'), f'{MODE[mode]}: {n}', f'{x} (95% interval, exploratory)', 0 if k == 'partial_rank' else None)
                                  for i, (k, n, x) in enumerate((('spearman', 'trait correlation', 'Spearman correlation'), ('partial_rank', 'given Overall, length, prompt', 'Partial rank association')))
                                  for j, mode in enumerate(A.MODES)])
    legend(f)
    return figs


def check_plotted(figs, src):
    """Artists and axis labels vs the JSON source at each row's recorded path."""
    back = {v: k for k, v in F.items()}
    n = 0
    for name, (fig, axes) in figs.items():
        fig.canvas.draw()
        for ax, labels, drawn in axes:
            if [t.get_text() for t in ax.get_yticklabels()] != labels:
                raise A.RunError(f'{name}: axis labels differ')
            for r, mk, bar in drawn:
                o = at(src, [back[r['source_file']], *json.loads(r['source_path'])])
                o = o if isinstance(o, dict) else {'point': o}
                if mk.get_xdata()[0] != o['point'] or round(mk.get_ydata()[0]) != labels.index(r['label']) or \
                        (bar is None) != (o.get('ci_low') is None) or (bar is not None and list(bar.get_xdata()) != [o['ci_low'], o['ci_high']]):
                    raise A.RunError(f'{name}: plotted value differs from source for {r["label"]}')
                n += 1
    return n


def main():
    src = {k: json.loads((A.OUT / f).read_text()) for k, f in F.items()}
    T = build_tables(src)
    (A.OUT / 'tables').mkdir()
    for name, rows in T.items():
        with open(A.OUT / f'tables/{name}.csv', 'x', newline='') as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    back = {v: k for k, v in F.items()}
    nt = 0
    for name in T:                                                    # re-read CSV and compare with JSON at the recorded path
        for r in csv.DictReader(open(A.OUT / f'tables/{name}.csv', newline='')):
            o = at(src, [back[r['source_file']], *json.loads(r['source_path'])])
            o = o if isinstance(o, dict) else {'point': o}
            for k in ('point', 'ci_low', 'ci_high'):
                if (float(r[k]) if r[k] else None) != o.get(k):
                    raise A.RunError(f'{name}: table value differs from source')
            nt += 1
    figs = make_figures(T)
    n = check_plotted(figs, src)
    dst = A.ROOT / 'figures/dec2026/ANA-001' / A.RUN_ID
    dst.mkdir(parents=True)
    for name, (fig, _) in figs.items():
        for ext in ('png', 'svg'):
            fig.savefig(dst / f'{name}.{ext}', dpi=200, facecolor='white')
    A.save('figure_table_check.json', {'plotted_estimates_equal_to_source': n, 'table_rows_equal_to_source': nt, 'figures': list(figs), 'tables': list(T),
                                       'command': 'python -m dec2026.analysis_figures', 'code_sha256': A.sha256_file(__file__)})
    print('figures', len(figs), 'plotted estimates checked', n, 'table rows checked', nt)


def redraw(revision):
    src = {k: json.loads((A.OUT / f).read_text()) for k, f in F.items()}
    figs = make_figures(build_tables(src))
    n = check_plotted(figs, src)
    dst = A.ROOT / 'figures/dec2026/ANA-001' / f'{A.RUN_ID}_{revision}'
    dst.mkdir(parents=True)
    for name, (fig, _) in figs.items():
        for ext in ('png', 'svg'):
            fig.savefig(dst / f'{name}.{ext}', dpi=200, facecolor='white')
    rec = {'plotted_estimates_equal_to_source': n, 'code_sha256': A.sha256_file(__file__), 'run_manifest_sha256': A.sha256_file(A.OUT / 'manifest.json'),
           'files_sha256': {p.name: A.sha256_file(p) for p in sorted(dst.iterdir())}}
    with open(dst / 'figure_check.json', 'x') as f:
        json.dump(rec, f, indent=1)
    print('redrawn', len(figs), 'figures; plotted estimates checked', n)


if __name__ == '__main__':
    redraw(sys.argv[1]) if len(sys.argv) > 1 else main()
