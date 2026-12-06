# Summary of the Graph FPTM training-length and specificity sensitivity (fptm_epochs.py).
# For each task and s, the test accuracy at the epoch with the best inner-validation accuracy within budgets
# of 20 (DNA) or 40 (TU) epochs, the budget of the main study, and of 100 and 300 epochs; the paired change
# against the main-study budget over the five folds or splits; the included literals at the selected epoch.
# Writes results/fptm_epochs/summary.json and results/tab_fptm_epochs.tex.
import json, os, sys
import numpy as np
sys.path.insert(0, './bench')
from fptm_epochs import TU

R = './results/fptm_epochs'
ORDER = ['MUTAG', 'PTC', 'PROTEINS', 'NCI1', 'IMDBBINARY', 'IMDBMULTI', 'Synth-spacing', 'Ecoli-shuf',
         'MouseTATA-shuf', 'HumanNonTATA-shuf', 'Ecoli-native', 'Bsub-native', 'MouseTATA-native']
LAB = {'MUTAG': 'MUTAG', 'PTC': 'PTC', 'PROTEINS': 'PROTEINS', 'NCI1': 'NCI1', 'IMDBBINARY': 'IMDB-B',
       'IMDBMULTI': 'IMDB-M', 'Synth-spacing': 'Synthetic gap', 'Ecoli-shuf': 'E.\\,coli, shuf.',
       'MouseTATA-shuf': 'Mouse TATA, shuf.', 'HumanNonTATA-shuf': 'Human non-TATA, shuf.',
       'Ecoli-native': 'E.\\,coli, native', 'Bsub-native': 'B.\\,subtilis, native',
       'MouseTATA-native': 'Mouse TATA, native'}


def sel(r, E):
    v = np.array(r['val'][:E])
    e = int(np.argmax(v))
    return 100 * r['test'][e], r['included_literals'][e], e


def main():
    out = {}
    for t in ORDER:
        fn = f'{R}/{t}.jsonl'
        if not os.path.exists(fn):
            continue
        recs = {}
        for r in map(json.loads, open(fn)):
            recs[(r['fold'], r['s'])] = r
        E0 = 40 if t in TU else 20
        for s in (1, 2):
            rs = [recs[k] for k in sorted(recs) if k[1] == s]
            if len(rs) < 5:
                continue
            row = dict(n=len(rs), base_epochs=E0, clauses=rs[0]['C'] * (2 if t not in ('IMDBMULTI',) else 3))
            for E in (E0, 100, 300):
                a = np.array([sel(r, E)[0] for r in rs])
                row[f'acc{E}'] = float(a.mean())
                row[f'lit{E}'] = float(np.mean([sel(r, E)[1] for r in rs]))
                if E != E0:
                    d = a - np.array([sel(r, E0)[0] for r in rs])
                    row[f'd{E}'] = float(d.mean()); row[f'd{E}_min'] = float(d.min()); row[f'd{E}_max'] = float(d.max())
                    row[f'd{E}_up'] = int((d > 0).sum()); row[f'd{E}_down'] = int((d < 0).sum())
            row['best_epoch300'] = float(np.mean([sel(r, 300)[2] + 1 for r in rs]))
            out[f'{t}/s{s}'] = row
    json.dump(out, open(f'{R}/summary.json', 'w'), indent=1)
    sg = lambda x: (f'+{x:.1f}' if x > 0.05 else (f'$-${-x:.1f}' if x < -0.05 else '0.0'))
    L = [r'\begin{tabular}{lccccccc}', r'\toprule',
         r'& \multicolumn{3}{c}{$s=2$} & \multicolumn{3}{c}{$s=1$} & \\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
         r'Task & Base & 100 & 300 & Base & 100 & 300 & Epoch \\', r'\midrule']
    for t in ORDER:
        a, b = out.get(f'{t}/s2'), out.get(f'{t}/s1')
        if not a or not b:
            continue
        L.append(f"{LAB[t]} & {a[f'acc{a['base_epochs']}']:.1f} & {sg(a['d100'])} & {sg(a['d300'])} & "
                 f"{b[f'acc{b['base_epochs']}']:.1f} & {sg(b['d100'])} & {sg(b['d300'])} & {a['best_epoch300']:.0f} \\\\")
        if t == 'IMDBMULTI':
            L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    open('./results/tab_fptm_epochs.tex', 'w').write('\n'.join(L))
    for k, v in out.items():
        print(k, {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items()})


if __name__ == '__main__':
    main()
