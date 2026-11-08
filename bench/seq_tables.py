# Accuracy table for the DNA motif tasks, straight from the per-fold logs.
import json, collections, os, sys
import numpy as np
R = './results'
rows = []
for fn in ['seq_baselines.jsonl', 'seq_gtm_eval.jsonl']:
    if os.path.exists(f'{R}/{fn}'):
        rows += [json.loads(l) for l in open(f'{R}/{fn}')]
by = collections.defaultdict(list)
seen = set()
for r in rows:
    key = (r['dataset'], r['model'], r['fold'])
    if key in seen:
        continue  # duplicate fold record from a resumed or parallel run: keep the first
    seen.add(key)
    by[(r['dataset'], r['model'])].append(r)
TASKS = [('Synth-spacing', 'Synthetic gap'), ('Ecoli-shuf', 'E.\\,coli, shuf.'), ('MouseTATA-shuf', 'Mouse TATA, shuf.'),
         ('HumanNonTATA-shuf', 'Human non-TATA, shuf.'), ('Ecoli-native', 'E.\\,coli, native'),
         ('Bsub-native', 'B.\\,subtilis, native'), ('MouseTATA-native', 'Mouse TATA, native')]
MODELS = [('Comp-LR', 'Comp-LR'), ('kmer-LR', 'kmer-LR'), ('PosOH-LR', 'PosOH-LR'), ('CNN', 'CNN'),
          ('CNN24', 'CNN24'), ('CNN-pos', 'CNN-pos'), ('GIN', 'GIN'), ('GraphTM', 'GraphTM'),
          ('GraphTM-thr', 'GraphTM-thr')]


def stat(d, m):
    L = by.get((d, m), [])
    if len(L) < 5:
        return None
    t = np.array([x['test'] for x in L]) * 100
    return t.mean(), t.std()


def table():
    lines = [r'\begin{tabular}{l' + 'c' * len(MODELS) + '}', r'\toprule',
             'Task & ' + ' & '.join(l for _, l in MODELS) + r' \\', r'\midrule']
    for d, dl in TASKS:
        st = {m: stat(d, m) for m, _ in MODELS}
        best = max((v[0] for v in st.values() if v), default=None)
        cells = []
        for m, _ in MODELS:
            v = st[m]
            if v is None:
                cells.append('--'); continue
            s = f'{v[0]:.1f}$\\pm${v[1]:.1f}'
            cells.append(f'\\textbf{{{s}}}' if abs(v[0] - best) < 1e-9 else s)
        lines.append(dl + ' & ' + ' & '.join(cells) + r' \\')
        if d == 'HumanNonTATA-shuf':
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


if __name__ == '__main__':
    t = table()
    open(f'{R}/tab_seq.tex', 'w').write(t)
    for d, _ in TASKS:
        print(d, {m: (None if stat(d, m) is None else tuple(round(x, 1) for x in stat(d, m))) for m, _ in MODELS})
    for d, _ in TASKS:
        for m in ['GraphTM', 'GraphTM-thr']:
            L = by.get((d, m), [])
            if L:
                print(d, m, L[0]['cfg'], 'folds', len(L))
