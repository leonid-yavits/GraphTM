# Accuracy vs projected inference energy on the histogram-proof motif tasks.
# Energies are model projections (hw_model.py); accuracies are 5-fold test means.
import json, collections, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
sys.path.insert(0, './bench')
from hw_model import linear_counts, cnn1d, cnn1d_pos, gin_mac, graphtm_ap
from hw_eval import seq_stats

R = './results'
rows = [json.loads(l) for fn in ['seq_baselines.jsonl', 'seq_gtm_eval.jsonl'] for l in open(f'{R}/{fn}')]
by = collections.defaultdict(list)
seen = set()
for r in rows:
    key = (r['dataset'], r['model'], r['fold'])
    if key in seen:
        continue  # duplicate fold record from a resumed or parallel run: keep the first
    seen.add(key)
    by[(r['dataset'], r['model'])].append(r)
TASKS = [('Synth-spacing', 'Synthetic gap'), ('Ecoli-shuf', 'E. coli, shuffled neg.'),
         ('MouseTATA-shuf', 'Mouse TATA, shuffled neg.'), ('HumanNonTATA-shuf', 'Human non-TATA, shuffled neg.'),
         ('Ecoli-native', 'E. coli, native neg.'), ('Bsub-native', 'B. subtilis, native neg.')]
STY = {'Comp-LR': ('#9e9e9e', 'o'), 'kmer-LR': ('#6a51a3', 's'), 'PosOH-LR': ('#41ab5d', 'D'),
       'CNN': ('#4292c6', '^'), 'CNN24': ('#08519c', 'v'), 'GIN': ('#252525', 'P'),
       'CNN-pos': ('#9ecae1', 'X'), 'GraphTM': ('#d94801', '*'), 'GraphTM-thr': ('#fdae6b', 'h')}


def energy(name, m, recs):
    N, Ed, V, K = seq_stats(name)
    if m == 'Comp-LR':
        return linear_counts(N, 4, 1)['total_pJ']
    if m == 'kmer-LR':
        ks = [r['k'] for r in recs]; k = max(set(ks), key=ks.count)
        return linear_counts(N, 4 ** k, 1)['total_pJ']
    if m == 'PosOH-LR':
        return linear_counts(N, 4 * N, 1)['total_pJ']
    if m in ('CNN', 'CNN24'):
        return cnn1d(N, 2, w=12 if m == 'CNN' else 24)['total_pJ']
    if m == 'CNN-pos':
        return cnn1d_pos(N, 2)['total_pJ']
    if m == 'GIN':
        return gin_mac(N, Ed, V, 2, fp32=False)['total_pJ']
    r0 = recs[0]; cfg = r0['cfg']
    wb = int(np.ceil(np.log2(max(x['max_abs_weight'] for x in recs) + 1))) + 1
    msg = r0['n_msg_literals'] // 2 if cfg['depth'] > 1 else 0
    return graphtm_ap(N, Ed, r0['n_literals'] // 2, cfg['C'], 2, cfg['depth'], 2, msg, 0, wb,
                      cfg.get('cap', 0) < 0)['total_pJ']


fig = plt.figure(figsize=(10.5, 6.4))
gs = GridSpec(3, 3, height_ratios=[0.12, 1, 1], figure=fig, hspace=0.55, wspace=0.3)
axl = fig.add_subplot(gs[0, :]); axl.axis('off')
handles = {}
for i, (d, dl) in enumerate(TASKS):
    ax = fig.add_subplot(gs[1 + i // 3, i % 3])
    for m, (c, mk) in STY.items():
        L = by.get((d, m), [])
        if len(L) < 5:
            continue
        t = np.array([x['test'] for x in L]) * 100
        e = energy(d, m, L) / 1e3
        h = ax.errorbar(e, t.mean(), yerr=t.std(), fmt=mk, color=c, ms=8 if mk == '*' else 6, capsize=2, label=m, alpha=0.85)
        handles[m] = h
    ax.set_xscale('log'); ax.set_title(dl, fontsize=9); ax.grid(alpha=0.3)
    ax.set_xlabel('Projected energy (nJ/sequence)', fontsize=8); ax.set_ylabel('Test acc. (%)', fontsize=8)
    ax.tick_params(labelsize=7)
axl.legend(list(handles.values()), list(handles.keys()), loc='center', ncol=9, frameon=False, fontsize=7.5)
fig.savefig(f'{R}/fig_pareto_legacy.png', dpi=200, bbox_inches='tight')  # Fig. 3 comes from pareto_rcv.py
print('saved')
