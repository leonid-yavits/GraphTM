# LaTeX table of training-accuracy ceilings under set (existence) vs multiset (count)
# Weisfeiler-Lehman colour features, h = 0..3. Reuses ceiling.py logic.
import sys
from collections import Counter
import numpy as np
sys.path.insert(0, './bench')
from data import load
from ceiling import wl_colours, bound

DS = [('MUTAG', 'MUTAG'), ('PTC', 'PTC'), ('PROTEINS', 'PROTEINS'), ('NCI1', 'NCI1')]
lines = [r'\begin{tabular}{lc' + 'cc' * 4 + '}', r'\toprule',
         r'& & \multicolumn{2}{c}{$h=0$} & \multicolumn{2}{c}{$h=1$} & \multicolumn{2}{c}{$h=2$} & \multicolumn{2}{c}{$h=3$} \\',
         r'Dataset & Majority & set & count & set & count & set & count & set & count \\', r'\midrule']
import copy
rows_spec = []
for name, lab in DS:
    rows_spec.append((name, lab, False)); rows_spec.append((name, lab + ' + deg.', True))
for name, lab, deg in rows_spec:
    graphs, y, V, K, folds = load(name)
    if deg:  # node label augmented with the 4-level degree code used by GraphTM: min(degree, 4)
        graphs = copy.deepcopy(graphs)
        for g in graphs:
            g['tags'] = [t * 5 + min(len(a), 4) for t, a in zip(g['tags'], g['adj'])]
    W = wl_colours(graphs, 3)
    cells = [f'{np.bincount(y).max() / len(y) * 100:.1f}']
    for h in range(4):
        bs, _ = bound([frozenset(c) for c in W[h]], y)
        bm, _ = bound([tuple(sorted(Counter(c).items())) for c in W[h]], y)
        cells += [f'{bs * 100:.1f}', f'{bm * 100:.1f}']
    lines.append(lab + ' & ' + ' & '.join(cells) + r' \\')
    if deg and name != 'NCI1':
        lines.append(r'\addlinespace')
lines += [r'\bottomrule', r'\end{tabular}']
open('./results/tab_ceiling.tex', 'w').write('\n'.join(lines))
print('\n'.join(lines))
