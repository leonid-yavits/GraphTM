# Figures: (a) test accuracy per dataset and model, (b) accuracy vs inference model size.
# Legends live in dedicated GridSpec rows (user preference), never fig.legend().
import json, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

R = './results'
rows = []
for fn in ['baselines.jsonl', 'gtm_eval.jsonl']:
    try:
        rows += [json.loads(l) for l in open(f'{R}/{fn}')]
    except FileNotFoundError:
        pass
by = collections.defaultdict(list)
for r in rows:
    by[(r['dataset'], r['model'])].append(r)

DS = ['MUTAG', 'PTC', 'PROTEINS', 'NCI1', 'IMDBBINARY', 'IMDBMULTI']
DSL = ['MUTAG', 'PTC', 'PROTEINS', 'NCI1', 'IMDB-B', 'IMDB-M']
MODELS = ['BagOfTags-LR', 'WL-SVM', 'GCN', 'SAGE', 'GIN', 'GraphTM', 'GraphTM-thr']
ML = ['Bag-of-labels LR', 'WL-subtree SVM', 'GCN', 'GraphSAGE', 'GIN', 'GraphTM', 'GraphTM-thr']
COL = ['#9e9e9e', '#6a51a3', '#4292c6', '#41ab5d', '#08519c', '#fdae6b', '#d94801']
plt.rcParams.update({'font.size': 11})

# (a) grouped bars
fig = plt.figure(figsize=(11, 4.6))
gs = GridSpec(2, 1, height_ratios=[0.12, 1], figure=fig, hspace=0.05)
axl = fig.add_subplot(gs[0]); ax = fig.add_subplot(gs[1]); axl.axis('off')
w = 0.115
for j, (m, lab, c) in enumerate(zip(MODELS, ML, COL)):
    mu, sd = [], []
    for d in DS:
        L = by.get((d, m), [])
        t = np.array([x['test'] for x in L]) * 100 if L else np.array([np.nan])
        mu.append(np.nanmean(t)); sd.append(np.nanstd(t) if L else 0)
    x = np.arange(len(DS)) + (j - (len(MODELS) - 1) / 2) * w
    ax.bar(x, mu, w, yerr=sd, color=c, label=lab, capsize=2, error_kw=dict(lw=0.8))
ax.set_xticks(np.arange(len(DS))); ax.set_xticklabels(DSL)
ax.set_ylabel('Test accuracy (%)'); ax.set_ylim(30, 100); ax.grid(axis='y', alpha=0.3)
h, l = ax.get_legend_handles_labels()
axl.legend(h, l, loc='center', ncol=7, frameon=False, fontsize=9.5)
fig.savefig(f'{R}/fig_accuracy.png', dpi=180, bbox_inches='tight')

# (b) accuracy vs inference model size (kbit), one panel per dataset
fig = plt.figure(figsize=(12, 8.0))
gs = GridSpec(3, 3, height_ratios=[0.12, 1, 1], figure=fig, hspace=0.62, wspace=0.28)
axl = fig.add_subplot(gs[0, :]); axl.axis('off')
handles = {}
for i, (d, dl) in enumerate(zip(DS, DSL)):
    ax = fig.add_subplot(gs[1 + i // 3, i % 3])
    for m, lab, c in zip(MODELS, ML, COL):
        L = by.get((d, m), [])
        if not L or not any(k in L[0] for k in ('model_bits', 'model_bits_dense', 'params')):
            continue
        kb = np.mean([x.get('model_bits', x.get('model_bits_dense', 32 * x.get('params', 0))) for x in L]) / 1e3
        t = np.array([x['test'] for x in L]) * 100
        hnd = ax.errorbar(kb, t.mean(), yerr=t.std(), fmt='o', color=c, ms=7, capsize=3, label=lab)
        handles[lab] = hnd
    ax.set_xscale('log'); ax.set_title(dl); ax.grid(alpha=0.3)
    ax.set_xlabel('Inference model size (kbit)'); ax.set_ylabel('Test acc. (%)')
axl.legend(list(handles.values()), list(handles.keys()), loc='center', ncol=len(handles), frameon=False, fontsize=9.5)
fig.savefig(f'{R}/fig_size_vs_acc.png', dpi=180, bbox_inches='tight')
print('saved')
