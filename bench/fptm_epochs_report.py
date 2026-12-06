# Summary of the Graph FPTM training-length and specificity sensitivity (fptm_epochs.py).
# For each task and s, the test accuracy at the epoch with the best inner-validation accuracy within budgets
# of 20 (DNA) or 40 (TU) epochs, the budget of the main study, and of 100 and 300 epochs; the paired change
# against the main-study budget over the five folds or splits; the included literals at the selected epoch.
# GraphTM at the configuration of the main comparison (gtm_epochs.py) is evaluated with the same budgets, and the
# gap (Graph FPTM, s = 2, minus GraphTM) is reported at the main-study budget and at 300 epochs.
# Writes results/fptm_epochs/summary.json and results/tab_fptm_epochs.tex.
import json, os, sys
import numpy as np
sys.path.insert(0, './bench')
from fptm_epochs import TU

R = './results/fptm_epochs'
RG = './results/gtm_epochs'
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
        fg = f'{RG}/{t}.jsonl'
        g = sorted(map(json.loads, open(fg)), key=lambda r: r['fold']) if os.path.exists(fg) else []
        f2 = [recs[(r['fold'], 2)] for r in g if (r['fold'], 2) in recs]
        if len(g) >= 5 and len(f2) == len(g):
            row = dict(n=len(g), base_epochs=E0)
            for E in (E0, 100, 300):
                a = np.array([sel(r, E)[0] for r in g])
                gap = np.array([sel(r, E)[0] for r in f2]) - a
                row[f'acc{E}'] = float(a.mean()); row[f'lit{E}'] = float(np.mean([sel(r, E)[1] for r in g]))
                row[f'gap{E}'] = float(gap.mean()); row[f'gap{E}_min'] = float(gap.min())
                row[f'gap{E}_max'] = float(gap.max()); row[f'gap{E}_pos'] = int((gap > 0).sum())
                if E != E0:
                    d = a - np.array([sel(r, E0)[0] for r in g])
                    row[f'd{E}'] = float(d.mean()); row[f'd{E}_up'] = int((d > 0).sum()); row[f'd{E}_down'] = int((d < 0).sum())
            row['best_epoch300'] = float(np.mean([sel(r, 300)[2] + 1 for r in g]))
            out[f'{t}/gtm'] = row
    json.dump(out, open(f'{R}/summary.json', 'w'), indent=1)
    sg = lambda x: (f'+{x:.1f}' if x > 0.05 else (f'$-${-x:.1f}' if x < -0.05 else '0.0'))
    L = [r'\begin{tabular}{lccccccccc}', r'\toprule',
         r'& \multicolumn{3}{c}{Graph FPTM, $s=2$} & \multicolumn{2}{c}{Graph FPTM, $s=1$} '
         r'& \multicolumn{2}{c}{GraphTM} & \multicolumn{2}{c}{Gap, $s=2$} \\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}',
         r'Task & Base & 100 & 300 & Base & 300 & Base & 300 & Base & 300 \\', r'\midrule']
    for t in ORDER:
        a, b, g = out.get(f'{t}/s2'), out.get(f'{t}/s1'), out.get(f'{t}/gtm')
        if not a or not b or not g:
            continue
        E0 = a['base_epochs']
        L.append(f"{LAB[t]} & {a[f'acc{E0}']:.1f} & {sg(a['d100'])} & {sg(a['d300'])} & "
                 f"{b[f'acc{E0}']:.1f} & {sg(b['d300'])} & {g[f'acc{E0}']:.1f} & {sg(g['d300'])} & "
                 f"{sg(g[f'gap{E0}'])} & {sg(g['gap300'])} \\\\")
        if t == 'IMDBMULTI':
            L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    open('./results/tab_fptm_epochs.tex', 'w').write('\n'.join(L))
    for k, v in out.items():
        print(k, {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items()})


if __name__ == '__main__':
    main()
