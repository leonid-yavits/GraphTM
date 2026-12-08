# Exclusion-count check (Dec 2026 revision): the selected configuration of every split, first seed,
# retrained with e in {1, 4} (the study uses e = 2), on two promoter tasks. Validation and test accuracy.
# Writes results/fptm_study/echeck/<task>.jsonl.
import sys, os, json, time
import numpy as np
sys.path.insert(0, './bench'); sys.path.insert(0, './cpugtm')
from fptm_study import data_for, all_splits, OUT, append, load, base_epochs
from fptm_results import final
from fptm_graph import GraphFPTM

for name in sys.argv[1].split(','):
    D, y, F, K, folds = data_for(name, False)
    G = {(g['rep'], g['fold']): g for g in final(name)}
    path = f'{OUT}/echeck/{name}.jsonl'
    have = {(r['rep'], r['fold'], r['e']) for r in load(path)}
    E0 = base_epochs(name)
    for rep, f, seed, tr, va, te in all_splits(name, y, folds):
        cfg = G[(rep, f)]['cfg']
        T = int(round(np.sqrt(cfg['C'] * cfg['LF'])))
        for e in (1, 4):
            if (rep, f, e) in have:
                continue
            tm = GraphFPTM(K, F, cfg['C'], T, cfg['LF'], e, m=cfg['m'], L=16, seed=seed)
            best = None
            for ep in range(E0):
                tm.fit_epoch(D, y, tr)
                a_va = float(np.mean(tm.predict(D, va) == y[va]))
                if best is None or a_va > best[0]:
                    best = (a_va, float(np.mean(tm.predict(D, te) == y[te])))
            append(path, dict(dataset=name, rep=rep, fold=f, e=e, cfg=cfg, val=best[0], test=best[1]))
        print('echeck', name, rep, f, flush=True)
