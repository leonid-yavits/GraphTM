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
from hw_model import linear_counts, graphtm_ap, gkm_counts_cost
from nested_sel import selected
from hw_eval import seq_stats, rcv, PRE, cnn_cost

R = './results'
TASKS = [('Synth-spacing', 'Synthetic gap'), ('Ecoli-shuf', 'E. coli, shuffled neg.'),
         ('MouseTATA-shuf', 'Mouse TATA, shuffled neg.'), ('HumanNonTATA-shuf', 'Human non-TATA, shuffled neg.'),
         ('Ecoli-native', 'E. coli, native neg.'), ('Bsub-native', 'B. subtilis, native neg.'),
         ('MouseTATA-native', 'Mouse TATA, native neg.')]
STY = {'Comp-LR': ('#9e9e9e', 'o'), 'kmer-LR': ('#6a51a3', 's'), 'gkm-LR': ('#bcbddc', 'h'), 'PosOH-LR': ('#41ab5d', 'D'),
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
    if m == 'gkm-LR':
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
                pts['G-FPTM'] = (fh['acc'], fh['nJ'], float(np.std([g['acc'] for g in G])))
                pts['FPTM'] = (fh['flat_acc'], fh['flat_nJ'], float(np.std([g['acc'] for g in FL])))
                if fh['gtmC_nJ'] is not None and 'bud_acc' in summ:
                    pts['GraphTM-C'] = (summ['bud_acc'], fh['gtmC_nJ'], 0.0)
        for m in STY:
            if m in FPTM_MODELS:
                continue
            recs = selected(d) if m == 'GraphTM' else rcv(d, m)
            if recs:
                acc = [100 * r['test'] for r in recs]
                pts[m] = (float(np.mean(acc)), energy(d, m, recs) / 1e3, float(np.std(acc)))
        out[d] = dict(points=pts, front=front_of(pts))
    hw_model.E.clear(); hw_model.E.update(saved)
    return out


if __name__ == '__main__':
    nominal = analyse(); pess = analyse((2.0, 2.0))
    json.dump(dict(nominal=nominal, pessimistic_2fJ_cmos2=pess), open(f'{R}/pareto_rcv.json', 'w'), indent=1)
    for d, _ in TASKS:
        print(d, 'nominal front:', [m for m in nominal[d]['front']], '| pessimistic:', pess[d]['front'])
    fig = plt.figure(figsize=(7.4, 7.6))
    gs = GridSpec(4, 3, height_ratios=[0.16, 1, 1, 1], figure=fig, hspace=0.62, wspace=0.32)
    axl = fig.add_subplot(gs[0, :]); axl.axis('off')
    handles = {}
    for i, (d, dl) in enumerate(TASKS):
        r, c0 = 1 + i // 3, i % 3
        ax = fig.add_subplot(gs[r, c0])
        for m, (a, e, s) in nominal[d]['points'].items():
            c, mk = STY[m]
            g = m in ('GraphTM', 'G-FPTM')   # tsetlin models on top, baselines slightly transparent
            h = ax.errorbar(e, a, yerr=s, fmt=mk, color=c, ms=(9 if m == 'G-FPTM' else 10) if g else 6, capsize=2,
                            mec='k' if g or m == 'GraphTM-C' else c, mew=0.8 if g else 0.6, alpha=1.0 if g or m == 'GraphTM-C' else 0.8,
                            zorder=12 if m == 'GraphTM-C' else (10 if g else 3))
            handles[m] = h
        fr = sorted((nominal[d]['points'][m][1], nominal[d]['points'][m][0]) for m in nominal[d]['front'])
        ax.step([e for e, a in fr], [a for e, a in fr], where='post', color='#d94801', lw=0.8, ls='--', alpha=0.7)
        ax.set_xscale('log'); ax.set_title(dl, fontsize=11); ax.grid(alpha=0.3)
        if r == 3 or (r == 2 and c0 >= 1):
            ax.set_xlabel('Projected energy (nJ/seq.)', fontsize=10.5)
        if c0 == 0:
            ax.set_ylabel('Test accuracy (%)', fontsize=10.5)
        ax.tick_params(labelsize=10)
    hl = list(handles.values()) + [plt.Line2D([], [], color='#d94801', lw=0.8, ls='--')]
    axl.legend(hl, [{'GraphTM-C': 'GraphTM, C sel.', 'G-FPTM': 'Graph FPTM', 'DeePromoter': 'DeePromoter'}.get(k, k)
                    for k in handles] + ['Pareto front'], loc='center', ncol=5, frameon=False, fontsize=10)
    fig.savefig(f'{R}/fig_pareto.png', dpi=200, bbox_inches='tight'); fig.savefig(f'{R}/fig_pareto.pdf', bbox_inches='tight')
