# Accuracy-energy Pareto analysis on the motif tasks from the repeated grouped CV (15 splits).
# Energies are model projections (hw_model.py). GraphTM uses the readout fixed beforehand (PRE).
# The random forest is excluded because the cost model has no tree-ensemble estimate.
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
sys.path.insert(0, './bench')
import hw_model
from hw_model import linear_counts, graphtm_ap, gkm_counts_cost, cons_scan_cost
from nested_sel import selected, selected_tuned
from hw_eval import seq_stats, rcv, PRE, cnn_cost

R = './results'
TASKS = [('Synth-spacing', 'Synthetic gap'), ('Ecoli-shuf', 'E. coli, shuffled neg.'),
         ('MouseTATA-shuf', 'Mouse TATA, shuffled neg.'), ('HumanNonTATA-shuf', 'Human non-TATA, shuffled neg.'),
         ('Ecoli-native', 'E. coli, native neg.'), ('Bsub-native', 'B. subtilis, native neg.'),
         ('MouseTATA-native', 'Mouse TATA, native neg.')]
STY = {'Comp-LR': ('#9e9e9e', 'o'), 'Cons-LR': ('#78c679', '<'), 'kmer-LR': ('#6a51a3', 's'), 'gkm-LR': ('#bcbddc', 'h'),
       'gkm-SVM': ('#807dba', 'H'), 'PosOH-LR': ('#41ab5d', 'D'),
       'CNN': ('#4292c6', '^'), 'CNN24': ('#08519c', 'v'), 'CNN-pos': ('#9ecae1', 'X'),
       'DeePromoter': ('#252525', 'P'), 'GraphTM': ('#d94801', '*'),
       'GraphTM-C': ('#f16913', 'p'), 'FPTM': ('#ce1256', 'd'), 'G-FPTM': ('#a50f15', 'o')}
FPTM_MODELS = ('GraphTM-C', 'FPTM', 'G-FPTM')   # from fptm_hw.py (Graph FPTM study)


def energy(name, m, recs):
    N = seq_stats(name)[0]
    if m == 'Comp-LR':
        return linear_counts(N, 4, 1)['total_pJ']
    if m == 'kmer-LR':
        ks = [int(r['feat'][1:]) for r in recs]; k = max(set(ks), key=ks.count)
        return linear_counts(N, 4 ** k, 1)['total_pJ']
    if m == 'PosOH-LR':
        return linear_counts(N, 4 * N, 1)['total_pJ']
    if m == 'Cons-LR':
        bact = name.startswith(('Ecoli', 'Bsub'))
        return cons_scan_cost(N, (6, 6) if bact else (8, 7), 5 if bact else 4, pair_spacers=5 if bact else 0)['total_pJ']
    if m in ('gkm-LR', 'gkm-SVM'):   # gkm-SVM with a linear kernel on normalized counts has a primal weight vector
        fs = [r['feat'] for r in recs]; f = max(set(fs), key=fs.count)       # e.g. 'g8k4'
        l, k = int(f[1:f.index('k')]), int(f[f.index('k') + 1:])
        return gkm_counts_cost(N, l, k)['total_pJ']
    if m in ('CNN', 'CNN24', 'CNN-pos', 'DeePromoter'):
        return cnn_cost(m, name, N)['total_pJ']
    wb = int(np.ceil(np.log2(max(x['max_abs_weight'] for x in recs) + 1))) + 1
    return float(np.mean([graphtm_ap(N, 2 * (N - 1), r['n_literals'] // 2, r['cfg']['C'], 2, r['cfg']['depth'], 2,
                                     0, 0, wb, r['cfg'].get('cap', 0) < 0)['total_pJ'] for r in recs]))


def front_of(pts):
    return [m for m, (a, e, s) in pts.items()
            if not any((a2 >= a and e2 <= e and (a2 > a or e2 < e)) for m2, (a2, e2, s2) in pts.items() if m2 != m)]


def analyse(corner=None):
    saved = dict(hw_model.E)
    if corner:
        ec, sc = corner
        hw_model.E['e_cmp'] = ec * 1e-3
        for k in ('add8', 'mul8', 'addf', 'mulf', 'sram8k', 'sram32k', 'sram1m', 'e_wr'):
            hw_model.E[k] /= sc
    out = {}
    for d, _ in TASKS:
        pts = {}
        fh = None
        if os.path.exists(f'{R}/fptm_summary.json'):
            import fptm_hw
            from fptm_results import final
            G = final(d); FL = final(d, flat=True)
            if G and FL:
                fh = fptm_hw.evaluate(d)
                summ = json.load(open(f'{R}/fptm_summary.json')).get(d, {})
                # first seed for every model, so that each point is one training run per split
                pts['G-FPTM'] = (fh['acc1'], fh['nJ'], fh['acc1_sd'])
                pts['FPTM'] = (fh['flat_acc1'], fh['flat_nJ'], fh['flat_acc1_sd'])
                from fptm_report import gtm_budget
                bud = gtm_budget(d)
                if fh['gtmC_nJ'] is not None and bud:
                    ab = [b['acc'] for b in bud.values()]
                    pts['GraphTM-C'] = (float(np.mean(ab)), fh['gtmC_nJ'], float(np.std(ab)))
        for m in STY:
            if m in FPTM_MODELS:
                continue
            recs = (selected_tuned(d) or selected(d)) if m == 'GraphTM' else rcv(d, m)
            if recs:
                acc = [100 * r['test'] for r in recs]
                pts[m] = (float(np.mean(acc)), energy(d, m, recs) / 1e3, float(np.std(acc)))
        out[d] = dict(points=pts, front=front_of(pts))
    hw_model.E.clear(); hw_model.E.update(saved)
    return out


if __name__ == '__main__':
    if os.environ.get('PLOT_ONLY'):
        _j = json.load(open(f'{R}/pareto_rcv.json')); nominal = _j['nominal']; pess = _j['pessimistic_2fJ_cmos2']
    else:
        nominal = analyse(); pess = analyse((2.0, 2.0))
        json.dump(dict(nominal=nominal, pessimistic_2fJ_cmos2=pess), open(f'{R}/pareto_rcv.json', 'w'), indent=1)
    for d, _ in TASKS:
        print(d, 'nominal front:', [m for m in nominal[d]['front']], '| pessimistic:', pess[d]['front'])
    SHORT = {'Synth-spacing': 'Synthetic gap', 'Ecoli-shuf': 'E. coli, shuffled', 'MouseTATA-shuf': 'Mouse TATA, shuffled',
             'HumanNonTATA-shuf': 'Human, shuffled', 'Ecoli-native': 'E. coli, native', 'Bsub-native': 'B. subtilis, native',
             'MouseTATA-native': 'Mouse TATA, native'}
    fig = plt.figure(figsize=(7.4, 8.2))
    gs = GridSpec(4, 3, height_ratios=[0.42, 1, 1, 1], figure=fig, hspace=0.62, wspace=0.40)
    axl = fig.add_subplot(gs[0, :]); axl.axis('off')
    handles = {}
    from matplotlib.ticker import LogLocator, LogFormatterSciNotation, FuncFormatter

    def fmt_e(x, _):
        return f'{x:g}'

    def draw(ax, d, zoom=None, xl=None):
        pts = nominal[d]['points']; fr = nominal[d]['front']
        keep = {m: v for m, v in pts.items() if (not zoom or v[0] >= zoom[0]) and (not xl or xl[0] <= v[1] <= xl[1])}
        for m, (a, e, s) in keep.items():
            c, mk = STY[m]
            g = m in ('GraphTM', 'G-FPTM')
            top = m == 'Cons-LR'
            h = ax.errorbar(e, a, yerr=s, fmt=mk, color=c, ms=(8 if m == 'G-FPTM' else 9) if g else (7 if top else 6),
                            capsize=2, mec='k' if g or m == 'GraphTM-C' or top else c, mew=0.8 if g else 0.6,
                            alpha=1.0 if g or m == 'GraphTM-C' or top else 0.85,
                            zorder=12 if m == 'GraphTM-C' else (10 if g else (8 if top else 3)))
            if not zoom:
                handles[m] = h
            if m in fr:
                ax.plot(e, a, 'o', ms=14, mfc='none', mec='#d94801', mew=1.2, zorder=13)
        f2 = sorted((pts[m][1], pts[m][0]) for m in fr if m in keep)
        ax.step([e for e, a in f2], [a for e, a in f2], where='post', color='#d94801', lw=0.8, ls='--', alpha=0.7)
        ax.set_xscale('log')
        es = [v[1] for v in keep.values()]
        lo, hi = (xl if xl else (min(es) / 2.4, max(es) * 2.4))
        ax.set_xlim(lo, hi)
        if not zoom:
            ys = [v[0] - v[2] for v in keep.values()] + [v[0] + v[2] for v in keep.values()]
            pad = 0.12 * (max(ys) - min(ys)); ax.set_ylim(min(ys) - pad, max(ys) + pad)
        cand = [0.1, 1, 10, 100] if not xl else [1, 1.5, 2, 3, 4]
        from matplotlib.ticker import FixedLocator, NullFormatter
        ax.xaxis.set_major_locator(FixedLocator([c for c in cand if lo <= c <= hi]))
        ax.xaxis.set_major_formatter(FuncFormatter(fmt_e))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=0.3)
    for i, (d, dl) in enumerate(TASKS):
        r, c0 = 1 + i // 3, i % 3
        ax = fig.add_subplot(gs[r, c0])
        draw(ax, d)
        ax.set_title(SHORT.get(d, dl), fontsize=13.5)
        if c0 == 0:
            ax.set_ylabel('Test accuracy (%)', fontsize=13)
        if r == 3:
            ax.set_xlabel('Projected energy (nJ)', fontsize=13)
        ax.tick_params(labelsize=12)
    # enlarged views in the two empty slots
    for c0, (d, dl, zoom, xl, yl) in enumerate([('Synth-spacing', 'Synthetic, enlarged', (97.0,), (1.6, 4.6), (98.9, 100.3)),
                                                 ('Bsub-native', 'B. subtilis, enlarged', (86.0,), (1.4, 3.2), (86.5, 95.0))]):
        ax = fig.add_subplot(gs[3, 1 + c0])
        draw(ax, d, zoom=zoom, xl=xl); ax.set_ylim(*yl)
        ax.set_title(dl, fontsize=13.5); ax.tick_params(labelsize=12)
        ax.set_xlabel('Projected energy (nJ)', fontsize=13)
    ring = plt.Line2D([], [], marker='o', ms=12, mfc='none', mec='#d94801', mew=1.2, ls='')
    hl = list(handles.values()) + [plt.Line2D([], [], color='#d94801', lw=0.8, ls='--'), ring]
    axl.legend(hl, [{'GraphTM-C': 'GraphTM, C sel.', 'G-FPTM': 'Graph FPTM', 'FPTM': 'Flat FPTM'}.get(k, k)
                    for k in handles] + ['Pareto front', 'On the front'], loc='center', ncol=5, frameon=False,
               fontsize=12, columnspacing=1.0, handletextpad=0.4)
    fig.savefig(f'{R}/fig_pareto.png', dpi=200, bbox_inches='tight'); fig.savefig(f'{R}/fig_pareto.pdf', bbox_inches='tight')
