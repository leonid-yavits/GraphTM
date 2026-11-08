# Paired significance tests over the TU folds: corrected resampled t-test (Wilcoxon kept for reference).
import json, collections, sys
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, './bench')
from stats_common import ctest, holm
R = './results'


VAL = collections.defaultdict(dict)


def load(files):
    by = collections.defaultdict(dict)
    for fn in files:
        for l in open(f'{R}/{fn}'):
            r = json.loads(l)
            k = (r['dataset'], r['model'])
            by[k].setdefault(r['fold'], r['test'])   # keep first record per fold
            VAL[k].setdefault(r['fold'], r.get('val'))
    return by


TU = load(['baselines.jsonl', 'gtm_eval.jsonl'])
for _d in ['MUTAG', 'PTC', 'PROTEINS', 'NCI1', 'IMDBBINARY', 'IMDBMULTI']:
    _S = [TU.get((_d, m), {}) for m in ('GraphTM-thr6', 'GraphTM-thr6-s100', 'GraphTM-thr6-s200')]
    if all(len(x) == 10 for x in _S):
        TU[(_d, 'GraphTM-thr6-avg')] = {f: float(np.mean([x[f] for x in _S])) for f in range(10)}
GNN_GRID = {'GIN': ['GIN', 'GIN-h32L5', 'GIN-h64L3', 'GIN-lr3'],
            'GCN': ['GCN', 'GCN-h32L5', 'GCN-h64L5', 'GCN-lr3'],
            'SAGE': ['SAGE', 'SAGE-h32L5', 'SAGE-h64L5', 'SAGE-lr3']}
GNN_GRID['GNN'] = sum(GNN_GRID.values(), [])
for _d in ['MUTAG', 'PTC', 'PROTEINS', 'NCI1', 'IMDBBINARY', 'IMDBMULTI']:
    for base, grid_ in GNN_GRID.items():
        avail = [m for m in grid_ if len(TU.get((_d, m), {})) == 10]
        if avail:
            TU[(_d, f'{base}-tuned')] = {f: TU[(_d, max(avail, key=lambda m: VAL[(_d, m)][f]))][f] for f in range(10)}
SQ = load(['seq_baselines.jsonl', 'seq_gtm_eval.jsonl'])


def cmp(by, d, a, b):
    A, B = by.get((d, a), {}), by.get((d, b), {})
    f = sorted(set(A) & set(B))
    if len(f) < 5:
        return None
    x = np.array([A[i] for i in f]) * 100; y = np.array([B[i] for i in f]) * 100
    diff = x - y
    pw = 1.0 if np.allclose(diff, 0) else wilcoxon(x, y).pvalue
    return dict(dataset=d, a=a, b=b, n=len(f), mean_a=x.mean(), mean_b=y.mean(), delta=diff.mean(), p=ctest(x, y),
                p_wilcoxon=pw)


res = []
for d, a, b in [('MUTAG', 'GraphTM-d2', 'GraphTM'), ('PTC', 'GraphTM-d2', 'GraphTM'),
                ('IMDBBINARY', 'GraphTM', 'GraphTM-d1'), ('IMDBMULTI', 'GraphTM-d2', 'GraphTM')]:
    res.append(('depth2_vs_depth1', cmp(TU, d, a, b)))
res.append(('depth2_vs_depth1', cmp(TU, 'NCI1', 'GraphTM', 'GraphTM-match')))
res.append(('depth2_vs_depth1', cmp(SQ, 'Ecoli-shuf', 'GraphTM-d2', 'GraphTM')))
match = {'MUTAG': 'GraphTM', 'IMDBBINARY': 'GraphTM-d1'}
for d in ['MUTAG', 'PTC', 'PROTEINS', 'NCI1', 'IMDBBINARY', 'IMDBMULTI']:
    res.append(('thr_vs_matched_exist', cmp(TU, d, 'GraphTM-thr', match.get(d, 'GraphTM-match'))))
    res.append(('thr_vs_GIN', cmp(TU, d, 'GraphTM-thr', 'GIN')))
    res.append(('thr_vs_bag', cmp(TU, d, 'GraphTM-thr', 'BagOfTags-LR')))
    res.append(('thr_vs_bagdeg', cmp(TU, d, 'GraphTM-thr', 'BagOfTagsDeg-LR')))
    res.append(('thr6_vs_matched_exist', cmp(TU, d, 'GraphTM-thr6', match.get(d, 'GraphTM-match'))))
    res.append(('thr6_vs_thr4', cmp(TU, d, 'GraphTM-thr6', 'GraphTM-thr')))
    res.append(('thr6_vs_GIN', cmp(TU, d, 'GraphTM-thr6', 'GIN')))
    res.append(('thr6_vs_bag', cmp(TU, d, 'GraphTM-thr6', 'BagOfTags-LR')))
    res.append(('thr6_vs_bagdeg', cmp(TU, d, 'GraphTM-thr6', 'BagOfTagsDeg-LR')))
    for m in ('GIN', 'GCN', 'SAGE', 'GIN-tuned', 'GCN-tuned', 'SAGE-tuned', 'GNN-tuned', 'WL-SVM', 'BagOfTags-LR',
              'BagOfTagsDeg-LR', 'BagOfTagsDeg-RF', 'BagOfTagsDeg-GBM', 'GraphTM'):
        res.append((f'thr6avg_vs_{m}', cmp(TU, d, 'GraphTM-thr6-avg', m)))
for d in ['Synth-spacing', 'Ecoli-shuf', 'MouseTATA-shuf', 'HumanNonTATA-shuf', 'Ecoli-native', 'Bsub-native',
          'MouseTATA-native']:
    for m in ['kmer-LR', 'PosOH-LR', 'CNN', 'CNN24', 'CNN-pos']:
        for g in ['GraphTM', 'GraphTM-thr']:
            res.append((f'motif_{g}_vs_{m}', cmp(SQ, d, g, m)))
out = [dict(test=t, **r) for t, r in res if r]
# Holm correction over the family of GraphTM-thr (three-seed mean) versus the baselines of Table 1
# (tuned GNNs, best GNN on validation, WL kernel, histogram models): 9 baselines x 6 datasets = 54 tests
FAM_B = ('GIN-tuned', 'GCN-tuned', 'SAGE-tuned', 'GNN-tuned', 'WL-SVM', 'BagOfTags-LR', 'BagOfTagsDeg-LR',
         'BagOfTagsDeg-RF', 'BagOfTagsDeg-GBM')
fam = [o for o in out if o['test'] in tuple(f'thr6avg_vs_{m}' for m in FAM_B)]
print('Holm family size', len(fam))
for o, ph in zip(fam, holm([o['p'] for o in fam])):
    o['p_holm'] = ph
# seed sensitivity: the same tests with each single GraphTM-thr seed
for o in fam:
    o['p_single_seeds'] = [cmp(TU, o['dataset'], sd, o['b'])['p'] for sd in ('GraphTM-thr6', 'GraphTM-thr6-s100', 'GraphTM-thr6-s200')]
    o['delta_single_seeds'] = [cmp(TU, o['dataset'], sd, o['b'])['delta'] for sd in ('GraphTM-thr6', 'GraphTM-thr6-s100', 'GraphTM-thr6-s200')]
json.dump(out, open(f'{R}/stats.json', 'w'), indent=1)
for o in out:
    if o['test'].startswith('motif') and 'GraphTM-thr' in o['test']:
        continue
    print(f"{o['test']:28s} {o['dataset']:18s} {o['a']:>12s} {o['mean_a']:6.2f} vs {o['b']:>15s} {o['mean_b']:6.2f}  d={o['delta']:+6.2f}  p={o['p']:.3f}  n={o['n']}")
