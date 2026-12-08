# Numbers quoted in the text about Graph FPTM against all other models (rebuilt Dec 2026).
# TU: corrected resampled t-test of Graph FPTM (first seed) against every model of the
# accuracy table, Holm over all of these comparisons. DNA: the same against every model of the motif
# table, Holm over all comparisons. Also: Friedman ranks without the synthetic task, one-seed test on
# E. coli native, control and selection counts. Writes results/fptm_textstats.json.
import json, sys, collections
import numpy as np
from scipy import stats
sys.path.insert(0, './bench'); sys.path.insert(0, './cpugtm')
from stats_common import ctest, holm, TU_RATIO
from fptm_results import final, labels, TU as TUL, DNA
R = './results'
out = {}

# ---------------------------------------------------------------- TU
import stats as ST       # builds the per-fold TU dictionary (baselines, tuned GNNs, GraphTM)
TUM = ['BagOfTags-LR', 'BagOfTagsDeg-LR', 'BagOfTagsDeg-RF', 'BagOfTagsDeg-GBM', 'WL-SVM', 'GCN-tuned', 'SAGE-tuned',
       'GIN-tuned', 'GNN-tuned', 'GraphTM-thr6']
tests = []
for d in TUL:
    # first seed of every TM, so that each model has one training run per fold
    G = {g['fold']: g['acc1'] for g in final(d)}
    FL = {g['fold']: g['acc1'] for g in final(d, flat=True)}
    for m in TUM + ['FPTM-flat']:
        B = FL if m == 'FPTM-flat' else {f: 100 * v for f, v in ST.TU.get((d, m), {}).items()}
        if len(B) < 10:
            continue
        a = [G[f] for f in range(10)]; b = [B[f] for f in range(10)]
        dd = np.array(b) - np.array(a)
        se = np.sqrt((1 / 10 + TU_RATIO) * dd.var(ddof=1))
        tests.append(dict(task=d, model=m, lead=float(dd.mean()), ci_hi=float(dd.mean() + stats.t.ppf(0.975, 9) * se),
                          p=ctest(a, b)))
for t, p in zip(tests, holm([t['p'] for t in tests])):
    t['p_holm'] = p
out['tu_tests'] = tests

# ---------------------------------------------------------------- DNA
sys.argv = ['x']
import importlib
RA = importlib.import_module('rcv_analysis')
dna = []
for t in DNA:
    g = RA.res[t]['G-FPTM']
    for m in [c for c in RA.cols if c != 'G-FPTM']:
        L = RA.res[t][RA.sel[t]] if m == 'GraphTM-sel' else RA.res[t].get(m)
        if not L:
            continue
        for k in ('acc',):
            tt, p = RA.corrected_t([x[k] for x in g], [x[k] for x in L])
            dna.append(dict(task=t, model=m, delta=float(np.mean([x[k] for x in g]) - np.mean([x[k] for x in L])),
                            p=float(p)))
for t, p in zip(dna, holm([t['p'] for t in dna])):
    t['p_holm'] = p
out['dna_tests'] = dna
# Friedman without the synthetic task
models = [c for c in RA.cols if all(c in RA.summary[t] for t in RA.TASKS)]
T6 = [t for t in RA.TASKS if t != 'Synth-spacing']
A = np.array([[RA.summary[t][m]['acc'][0] for m in models] for t in T6])
rk = np.array([stats.rankdata(-r) for r in A]).mean(0)
out['ranks_no_synth'] = dict(zip(models, rk.tolist()))
cdj = json.load(open(f'{R}/cd.json'))
out['friedman'] = dict(chi2=cdj['friedman_chi2'], p=cdj['friedman_p'], ranks=dict(zip(cdj['models'], cdj['avg_rank'])))
json.dump(out, open(f'{R}/fptm_textstats.json', 'w'), indent=1)

# ---------------------------------------------------------------- printout
print('TU: Graph FPTM significantly less accurate (Holm < 0.05):')
for t in tests:
    if t['p_holm'] < 0.05 and t['lead'] > 0:
        print('  ', t['task'], t['model'], round(t['lead'], 1), round(t['p_holm'], 4))
print('TU: largest lead per dataset (not significant):')
for d in TUL:
    L = [t for t in tests if t['task'] == d]
    b = max(L, key=lambda t: t['lead'])
    print('  ', d, b['model'], round(b['lead'], 1), 'ci_hi', round(b['ci_hi'], 1), 'p_holm', round(b['p_holm'], 3))
print('DNA significant (Holm):')
for t in dna:
    if t['p_holm'] < 0.05:
        print('  ', t['task'], t['model'], round(t['delta'], 1), round(t['p_holm'], 4))
cnt = collections.Counter(t['model'] for t in dna if t['p_holm'] < 0.05 and t['delta'] > 0)
print('G-FPTM significantly better than, tasks:', dict(cnt))
print('ranks without synthetic:', {k: round(v, 2) for k, v in out['ranks_no_synth'].items()})
