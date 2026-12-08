# Emit LaTeX tables straight from the per-fold logs (no manual transcription).
import json, collections, sys
sys.path.insert(0, './bench')
import numpy as np

R = './results'
rows = []
for fn in ['baselines.jsonl', 'gtm_eval.jsonl']:
    rows += [json.loads(l) for l in open(f'{R}/{fn}')]
by = collections.defaultdict(list)
seen = set()
for r in rows:
    k = (r['dataset'], r['model'], r['fold'])
    if k in seen:
        continue
    seen.add(k)
    by[(r['dataset'], r['model'])].append(r)
# GraphTM-thr (m=6), three seeds: fold-wise mean test accuracy
for d in ['MUTAG', 'PTC', 'PROTEINS', 'NCI1', 'IMDBBINARY', 'IMDBMULTI']:
    S = [{r['fold']: r for r in by.get((d, m), [])} for m in ('GraphTM-thr6', 'GraphTM-thr6-s100', 'GraphTM-thr6-s200')]
    if all(len(x) == 10 for x in S):
        by[(d, 'GraphTM-thr6-avg')] = [dict(fold=f, dataset=d, test=float(np.mean([x[f]['test'] for x in S])))
                                       for f in range(10)]
# Tuned GNNs: per fold, the configuration with the best inner-validation accuracy
GNN_GRID = {'GIN': ['GIN', 'GIN-h32L5', 'GIN-h64L3', 'GIN-lr3'],
            'GCN': ['GCN', 'GCN-h32L5', 'GCN-h64L5', 'GCN-lr3'],
            'SAGE': ['SAGE', 'SAGE-h32L5', 'SAGE-h64L5', 'SAGE-lr3']}
GNN_GRID['GNN'] = sum(GNN_GRID.values(), [])
for d in ['MUTAG', 'PTC', 'PROTEINS', 'NCI1', 'IMDBBINARY', 'IMDBMULTI']:
    for base, grid_ in GNN_GRID.items():
        folds_ = {}
        for m in grid_:
            for r in by.get((d, m), []):
                folds_.setdefault(r['fold'], []).append(r)
        # configurations available on all 10 folds of this dataset (the widened grid was run on
        # MUTAG, PTC, IMDB-B, and IMDB-M only, for compute reasons)
        avail = [m for m in grid_ if len(by.get((d, m), [])) == 10]
        folds_ = {f: [r for r in v if r['model'] in avail] for f, v in folds_.items()}
        if avail and len(folds_) == 10:
            by[(d, f'{base}-tuned')] = [max(v, key=lambda r: r['val']) for _, v in sorted(folds_.items())]
            by[(d, f'{base}-tuned')][0]['n_configs'] = len(avail)

DS = ['MUTAG', 'PTC', 'PROTEINS', 'NCI1', 'IMDBBINARY', 'IMDBMULTI']
DSL = ['MUTAG', 'PTC', 'PROTEINS', 'NCI1', 'IMDB-B', 'IMDB-M']
MAIN = [('BagOfTags-LR', 'Labels LR'), ('BagOfTagsDeg-LR', 'Labels+degree LR'),
        ('BagOfTagsDeg-RF', 'Labels+degree RF'), ('BagOfTagsDeg-GBM', 'Labels+degree GBM'),
        ('WL-SVM', 'WL-subtree SVM'), ('GCN-tuned', 'GCN, tuned'),
        ('SAGE-tuned', 'GraphSAGE, tuned'), ('GIN-tuned', 'GIN, tuned'),
        ('GNN-tuned', 'Best GNN on validation'),
        ('GraphTM', 'GraphTM (published readout)'),
        ('GraphTM-thr', r'GraphTM-thr, $m=4$ (4-bit counter)'),
        ('GraphTM-thr6-avg', r'GraphTM-thr, $m=6$ (ours, 3 seeds)')]



def sg(x):
    """Signed value with a typographic minus sign."""
    return f'{x:+.1f}'.replace('-', '$-$')

def cell(d, m, best):
    L = by.get((d, m), [])
    if len(L) < 10:
        return '--' if not L else f'({len(L)} folds)'
    t = np.array([x['test'] for x in L]) * 100
    s = f'{t.mean():.1f}$\\pm${t.std():.1f}'
    return f'\\textbf{{{s}}}' if abs(t.mean() - best) < 1e-9 else s


def acc_table():
    best = {}
    for d in DS:
        best[d] = max((np.mean([x['test'] for x in by[(d, m)]]) * 100 for m, _ in MAIN
                       if len(by.get((d, m), [])) == 10), default=-1)
    lines = [r'\begin{tabular}{l' + 'c' * len(DS) + '}', r'\toprule',
             'Model & ' + ' & '.join(DSL) + r' \\', r'\midrule']
    for m, lab in MAIN:
        lines.append(lab + ' & ' + ' & '.join(cell(d, m, best[d]) for d in DS) + r' \\')
        if m == 'GNN-tuned':
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


def size_table():
    lines = [r'\begin{tabular}{l' + 'c' * len(DS) + '}', r'\toprule',
             'Model & ' + ' & '.join(DSL) + r' \\', r'\midrule']
    for m, lab in [('BagOfTags-LR', 'Bag-of-labels LR (fp32)'), ('GCN', 'GCN (fp32)'), ('SAGE', 'GraphSAGE (fp32)'), ('GIN', 'GIN (fp32)'),
                   ('GraphTM', 'GraphTM, dense masks'), ('GraphTM-thr', 'GraphTM-thr, dense masks')]:
        cells = []
        for d in DS:
            L = by.get((d, m), [])
            if not L:
                cells.append('--'); continue
            b = np.mean([x.get('model_bits', x.get('model_bits_dense', 32 * x.get('params', 0))) for x in L]) / 1e3
            cells.append(f'{b:.1f}' if b < 10 else f'{b:.0f}')
        lines.append(lab + ' & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


def ablation_table():
    from stats_common import ctest
    pairs = [('MUTAG', 'GraphTM', 'GraphTM-d2', ''), ('PTC', 'GraphTM', 'GraphTM-d2', ''),
             ('PROTEINS', 'GraphTM', 'GraphTM-d2', ''), ('NCI1', 'GraphTM-match', 'GraphTM', ''), ('IMDBBINARY', 'GraphTM-d1', 'GraphTM', ''),
             ('IMDBMULTI', 'GraphTM', 'GraphTM-d2', ''), ('NCI1', 'GraphTM-thr6', 'GraphTM-thr6-d2', r', thr.\ $m{=}6$ (first seed)')]
    lines = [r'\begin{tabular}{lcccc}', r'\toprule', r'Dataset & Depth 1 & Depth 2 & $\Delta$ & $p$ \\', r'\midrule']
    for d, m1, m2, tag in pairs:
        A = {x['fold']: x['test'] for x in by.get((d, m1), [])}; B = {x['fold']: x['test'] for x in by.get((d, m2), [])}
        f = sorted(set(A) & set(B))
        if len(f) < 10:
            continue
        a = np.array([A[i] for i in f]) * 100; b = np.array([B[i] for i in f]) * 100
        lines.append(f'{DSL[DS.index(d)]}{tag} & {a.mean():.1f} & {b.mean():.1f} & {sg(b.mean() - a.mean())} & {ctest(b, a):.3f} \\\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


open(f'{R}/tab_accuracy.tex', 'w').write(acc_table())
open(f'{R}/tab_size_tu_gnn.tex', 'w').write(size_table())  # tab_size.tex is the Graph FPTM size table (fptm_report.py)
open(f'{R}/tab_ablation.tex', 'w').write(ablation_table())
print(acc_table()); print(size_table()); print(ablation_table())


def readout_table():
    """Single-factor readout ablation at the GraphTM-thr configuration. Existential and m=6 use the
    fold-wise mean over three seeds; m=4 has one seed and is paired with the first existential seed."""
    from stats_common import ctest
    match = {'MUTAG': 'GraphTM', 'IMDBBINARY': 'GraphTM-d1'}
    def fold_mean(d, models):
        S = [{r['fold']: r['test'] for r in by.get((d, m), [])} for m in models]
        if not all(len(x) == 10 for x in S):
            return None
        return np.array([np.mean([x[f] for x in S]) for f in range(10)]) * 100
    lines = [r'\begin{tabular}{lcccccc}', r'\toprule',
             r'& \multicolumn{4}{c}{Three seeds} & \multicolumn{2}{c}{One seed} \\',
             r'\cmidrule(lr){2-5}\cmidrule(lr){6-7}',
             r'Dataset & Exist. & $m{=}6$ & $\Delta$ & $p$ & $m{=}4$ & $p$ \\', r'\midrule']
    for d, dl in zip(DS, DSL):
        ex0 = match.get(d, 'GraphTM-match')
        e3 = fold_mean(d, [ex0, 'GraphTM-exist-s100', 'GraphTM-exist-s200'])
        t3 = fold_mean(d, ['GraphTM-thr6', 'GraphTM-thr6-s100', 'GraphTM-thr6-s200'])
        e1 = fold_mean(d, [ex0]); t4 = fold_mean(d, ['GraphTM-thr'])
        if e3 is None or t3 is None:
            continue
        p3 = ctest(t3, e3)
        p4 = ctest(t4, e1)
        lines.append(f'{dl} & {e3.mean():.1f} & {t3.mean():.1f} & {sg(t3.mean() - e3.mean())} & {p3:.3f} & '
                     f'{t4.mean():.1f} & {p4:.3f} \\\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


open(f'{R}/tab_readout.tex', 'w').write(readout_table())
print(readout_table())
