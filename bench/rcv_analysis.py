# Analysis of the repeated grouped CV on the motif tasks: accuracy, AUROC, MCC, F1, the
# Nadeau-Bengio corrected resampled t-test (15 paired folds, n_test/n_train = 1/4), and a
# Friedman test with Nemenyi critical difference over the seven tasks.
import json, glob, os, collections, sys
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, matthews_corrcoef, f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

R = './results'
D = f'{R}/rcv'
TASKS = ['Synth-spacing', 'Ecoli-shuf', 'MouseTATA-shuf', 'HumanNonTATA-shuf', 'Ecoli-native', 'Bsub-native',
         'MouseTATA-native']
TL = {'Synth-spacing': 'Synthetic gap', 'Ecoli-shuf': 'E.\\,coli, shuf.', 'MouseTATA-shuf': 'Mouse TATA, shuf.',
      'HumanNonTATA-shuf': 'Human non-TATA, shuf.', 'Ecoli-native': 'E.\\,coli, native',
      'Bsub-native': 'B.\\,subtilis, native', 'MouseTATA-native': 'Mouse TATA, native'}
MODELS = ['Comp-LR', 'kmer-LR', 'gkm-LR', 'PosOH-LR', 'kmer-RF', 'CNN', 'CNN24', 'CNN-pos', 'DeePromoter',
          'GraphTM', 'GraphTM-thr']


def load(task, model):
    if model == 'GraphTM-nested':
        sys.path.insert(0, './bench')
        from nested_sel import selected
        L = selected(task)
        if not L:
            return None
        recs = {(r['rep'], r['fold']): r for r in L}
    else:
        f = f'{D}/{task}_{model}.jsonl'
        if not os.path.exists(f):
            return None
        recs = {}
        for l in open(f):
            r = json.loads(l); recs.setdefault((r['rep'], r['fold']), r)
        if len(recs) < 15:
            return None
    out = []
    for (rep, fold), r in sorted(recs.items()):
        p = np.load(r['preds'] if model == 'GraphTM-nested' else f'{D}/preds/{task}_{model}_{rep}_{fold}.npz')
        y, s, pr = p['y'], p['score'], p['pred']
        out.append(dict(rep=rep, fold=fold, val=r['val'], acc=100 * np.mean(pr == y),
                        auc=100 * roc_auc_score(y, s), mcc=matthews_corrcoef(y, pr), f1=100 * f1_score(y, pr),
                        n_te=len(y)))
    return out


def corrected_t(a, b, ratio=0.2 / 0.72):   # test share / training share (72% after inner split)
    """Nadeau and Bengio (2003) corrected resampled t-test for repeated k-fold CV."""
    d = np.asarray(a) - np.asarray(b); n = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / n + ratio) * var)
    return t, 2 * stats.t.sf(abs(t), n - 1)


def load_fptm(task, flat):
    sys.path.insert(0, './bench'); sys.path.insert(0, './cpugtm')
    from fptm_results import final, labels
    G = final(task, flat=flat, y=labels(task))
    if len(G) < 15:
        return None
    return [dict(rep=g['rep'], fold=g['fold'], val=g['val'], acc=g['acc'], auc=g['auc_m'], mcc=g['mcc_m'],
                 f1=g['f1_m'], n_te=g['n_te']) for g in G]


res = {t: {m: load(t, m) for m in MODELS + ['GraphTM-nested']} for t in TASKS}
for t in TASKS:
    res[t]['FPTM'] = load_fptm(t, True); res[t]['G-FPTM'] = load_fptm(t, False)
# GraphTM readout per task, fixed beforehand from the mean validation accuracy of the preliminary
# 5-fold run (no test data): threshold readout on human non-TATA and mouse TATA (native negatives)
PRE = {'Synth-spacing': 'GraphTM', 'Ecoli-shuf': 'GraphTM', 'MouseTATA-shuf': 'GraphTM',
       'HumanNonTATA-shuf': 'GraphTM-thr', 'Ecoli-native': 'GraphTM', 'Bsub-native': 'GraphTM',
       'MouseTATA-native': 'GraphTM-thr'}
# GraphTM: configuration (window, readout) selected inside each split on the inner validation set
sel = {t: ('GraphTM-nested' if res[t].get('GraphTM-nested') else None) for t in TASKS}
pre_sel = {t: PRE[t] for t in TASKS}
summary = {}
for t in TASKS:
    summary[t] = {}
    for m in MODELS + ['GraphTM-sel', 'GraphTM-pre', 'FPTM', 'G-FPTM']:
        L = (res[t][sel[t]] if m == 'GraphTM-sel' and sel[t] else
             res[t].get(pre_sel[t]) if m == 'GraphTM-pre' else res[t].get(m))
        if not L:
            continue
        summary[t][m] = {k: (float(np.mean([x[k] for x in L])), float(np.std([x[k] for x in L])))
                         for k in ('acc', 'auc', 'mcc', 'f1')}
tests = []
for t in TASKS:
    g = res[t].get(sel[t]) if sel[t] else None
    if not g:
        continue
    for m in MODELS:
        if m.startswith('GraphTM') or not res[t].get(m):
            continue
        for k in ('acc', 'mcc'):
            tt, p = corrected_t([x[k] for x in g], [x[k] for x in res[t][m]])
            tests.append(dict(task=t, a='GraphTM-sel', b=m, metric=k,
                              delta=float(np.mean([x[k] for x in g]) - np.mean([x[k] for x in res[t][m]])),
                              p=float(p)))
# Holm correction over the family of GraphTM-versus-baseline tests (all tasks) for each metric
for k in ('acc', 'mcc'):
    fam = sorted([x for x in tests if x['metric'] == k], key=lambda x: x['p'])
    m = len(fam); run = 0.0
    for i, x in enumerate(fam):
        run = max(run, min(1.0, (m - i) * x['p'])); x['p_holm'] = run
# configurations chosen by the nested selection
sys.path.insert(0, './bench')
from nested_sel import selected
chosen = {t: collections.Counter(r['cfgtag'] for r in selected(t)) for t in TASKS}
json.dump(dict(selected=sel, chosen=chosen, summary=summary, tests=tests), open(f'{R}/rcv_summary.json', 'w'), indent=1)

# ------------------------------------------------------------- tables
cols = [m for m in MODELS if m not in ('GraphTM', 'GraphTM-thr')] + ['GraphTM-sel', 'FPTM', 'G-FPTM']
lab = {'GraphTM-sel': 'GraphTM', 'gkm-LR': 'gkm-LR', 'kmer-RF': 'kmer-RF', 'kmer-GBM': 'kmer-GBM', 'DeePromoter': 'DeePr.',
       'Comp-LR': 'Comp-LR', 'kmer-LR': 'kmer-LR', 'PosOH-LR': 'PosOH-LR', 'CNN': 'CNN', 'CNN24': 'CNN24',
       'CNN-pos': 'CNN-pos', 'FPTM': 'FPTM', 'G-FPTM': 'G-FPTM'}


def table(metric, fmt, tasks, fname):
    L = [r'\begin{tabular}{l' + 'c' * len(cols) + '}', r'\toprule',
         'Task & ' + ' & '.join(lab[c] for c in cols) + r' \\', r'\midrule']
    for t in tasks:
        S = summary[t]
        best = max(S[c][metric][0] for c in cols if c in S)
        cells = []
        for c in cols:
            if c not in S:
                cells.append('--'); continue
            m, s = S[c][metric]
            txt = fmt(m, s)
            nd = 3 if metric == 'mcc' else 1
            cells.append(f'\\textbf{{{txt}}}' if round(m, nd) == round(best, nd) else txt)
        L.append(TL[t] + ' & ' + ' & '.join(cells) + r' \\')
        if t == 'HumanNonTATA-shuf' and tasks is TASKS:
            L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{R}/{fname}', 'w').write('\n'.join(L))
    return '\n'.join(L)


if all(summary[t] for t in TASKS):
    print(table('acc', lambda m, s: f'{m:.1f}$\\pm${s:.1f}', TASKS, 'tab_seq_rcv.tex'))
    print(table('acc', lambda m, s: f'{m:.1f}', TASKS, 'tab_seq_rcv_mean.tex'))   # main-text version (means only)
    print(table('mcc', lambda m, s: f'{m:.3f}', ['Ecoli-native', 'Bsub-native', 'MouseTATA-native'], 'tab_mcc.tex'))
    print(table('auc', lambda m, s: f'{m:.1f}', TASKS, 'tab_auc.tex'))

# ------------------------------------------------------------- Friedman / Nemenyi
cd_models = [c for c in cols if all(c in summary[t] for t in TASKS)]
if len(cd_models) >= 3 and all(summary[t] for t in TASKS):
    A = np.array([[summary[t][m]['acc'][0] for m in cd_models] for t in TASKS])
    ranks = np.array([stats.rankdata(-row) for row in A])
    avg = ranks.mean(0)
    chi, pf = stats.friedmanchisquare(*A.T)
    k, N = len(cd_models), len(TASKS)
    FF = (N - 1) * chi / (N * (k - 1) - chi)                    # Iman-Davenport statistic
    pff = stats.f.sf(FF, k - 1, (k - 1) * (N - 1))
    q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
         11: 3.219, 12: 3.268}[k]                               # Demsar (2006), Table 5, alpha = 0.05
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    json.dump(dict(models=cd_models, avg_rank=avg.tolist(), friedman_chi2=chi, friedman_p=pf, cd=cd,
                   iman_davenport_F=FF, iman_davenport_p=pff),
              open(f'{R}/cd.json', 'w'), indent=1)
    print('Friedman', chi, pf, 'ImanDavenport', FF, pff, 'CD', cd, dict(zip(cd_models, np.round(avg, 2))))
    # CD diagram: average ranks on a line, CD bar in a dedicated row
    order = np.argsort(avg)
    fig = plt.figure(figsize=(7.0, 2.9))
    gs = GridSpec(2, 1, height_ratios=[0.22, 1], figure=fig, hspace=0.05)
    axc = fig.add_subplot(gs[0]); axc.axis('off')
    axc.set_xlim(0.5, k + 0.5); axc.set_ylim(0, 1)
    axc.plot([1, 1 + cd], [0.5, 0.5], color='k', lw=2)
    axc.text(1 + cd / 2, 0.75, f'CD = {cd:.2f}', ha='center', va='bottom', fontsize=10)
    ax = fig.add_subplot(gs[1])
    ax.set_xlim(0.5, k + 0.5); ax.set_ylim(0, len(cd_models) + 1.4)
    ax.set_xticks(range(1, k + 1)); ax.xaxis.tick_top(); ax.tick_params(labelsize=10)
    ax.set_yticks([])
    for sp in ('left', 'right', 'bottom'):
        ax.spines[sp].set_visible(False)
    for i, j in enumerate(order):
        yy = len(cd_models) - i
        ax.plot([avg[j], avg[j]], [len(cd_models) + 1.4, yy], color='0.4', lw=0.8)
        left = i < (len(order) + 1) // 2
        xt = 0.55 if left else k + 0.45
        ax.plot([avg[j], xt], [yy, yy], color='0.4', lw=0.8)
        ax.text(xt, yy, f' {lab[cd_models[j]]} ({avg[j]:.2f}) ' if left else f' {lab[cd_models[j]]} ({avg[j]:.2f}) ',
                ha='right' if left else 'left', va='center', fontsize=10,
                color='#d94801' if cd_models[j] in ('GraphTM-sel', 'G-FPTM') else 'k')
    # cliques: groups of models whose rank difference is below CD
    s = sorted(avg); yb = len(cd_models) + 1.1
    for a in range(len(s)):
        b = max(i for i in range(len(s)) if s[i] - s[a] < cd)
        if b > a and (a == 0 or max(i for i in range(len(s)) if s[i] - s[a - 1] < cd) < b):
            ax.plot([s[a] - 0.05, s[b] + 0.05], [yb, yb], color='k', lw=2.5); yb -= 0.35
    fig.savefig(f'{R}/fig_cd.png', dpi=200, bbox_inches='tight'); fig.savefig(f'{R}/fig_cd.pdf', bbox_inches='tight')
