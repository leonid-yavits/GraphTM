# Accuracy-energy Pareto membership per motif task (mean 5-fold test accuracy vs projected energy).
# A model is on the front if no other model is at least as accurate and at most as costly,
# with one of the two strict.
import json, collections, sys
import numpy as np
sys.path.insert(0, './bench')
from hw_model import linear_counts, cnn1d, cnn1d_pos, gin_mac, graphtm_ap
from hw_eval import seq_stats

R = './results'
rows = [json.loads(l) for fn in ['seq_baselines.jsonl', 'seq_gtm_eval.jsonl'] for l in open(f'{R}/{fn}')]
by = collections.defaultdict(list); seen = set()
for r in rows:
    k = (r['dataset'], r['model'], r['fold'])
    if k in seen:
        continue
    seen.add(k); by[(r['dataset'], r['model'])].append(r)
MODELS = ['Comp-LR', 'kmer-LR', 'PosOH-LR', 'CNN', 'CNN24', 'CNN-pos', 'GIN', 'GraphTM', 'GraphTM-thr']


def energy(name, m, recs):
    N, Ed, V, K = seq_stats(name)
    if m == 'Comp-LR':
        return linear_counts(N, 4, 1)['total_pJ']
    if m == 'kmer-LR':
        ks = [r['k'] for r in recs]; k = max(set(ks), key=ks.count)
        return linear_counts(N, 4 ** k, 1)['total_pJ']
    if m == 'PosOH-LR':
        return linear_counts(N, 4 * N, 1)['total_pJ']
    if m in ('CNN', 'CNN24'):
        return cnn1d(N, 2, w=12 if m == 'CNN' else 24)['total_pJ']
    if m == 'CNN-pos':
        return cnn1d_pos(N, 2)['total_pJ']
    if m == 'GIN':
        return gin_mac(N, Ed, V, 2, fp32=False)['total_pJ']
    r0 = recs[0]; cfg = r0['cfg']
    wb = int(np.ceil(np.log2(max(x['max_abs_weight'] for x in recs) + 1))) + 1
    msg = r0['n_msg_literals'] // 2 if cfg['depth'] > 1 else 0
    return graphtm_ap(N, Ed, r0['n_literals'] // 2, cfg['C'], 2, cfg['depth'], 2, msg, 0, wb,
                      cfg.get('cap', 0) < 0)['total_pJ']


import os, hw_model
CORNER = os.environ.get('CORNER')   # e.g. "10,4": e_cmp in fJ, CMOS divisor
if CORNER:
    ec, sc = map(float, CORNER.split(','))
    hw_model.E['e_cmp'] = ec * 1e-3
    for k in ('add8', 'mul8', 'addf', 'mulf', 'sram8k', 'sram32k', 'sram1m'):
        hw_model.E[k] /= sc
out = {}
for d in ['Synth-spacing', 'Ecoli-shuf', 'MouseTATA-shuf', 'HumanNonTATA-shuf', 'Ecoli-native', 'Bsub-native',
          'MouseTATA-native']:
    pts = {}
    sel = {o['dataset']: o['model_name'] for o in json.load(open(f'{R}/hw_eval.json'))}
    for m in MODELS:
        if m.startswith('GraphTM') and m != sel[d]:
            continue   # only the validation-selected readout (as mapped in tab_hw)
        L = by.get((d, m), [])
        if len(L) == 5:
            pts[m] = (100 * np.mean([r['test'] for r in L]), energy(d, m, L) / 1e3)
    front = [m for m, (a, e) in pts.items()
             if not any((a2 >= a and e2 <= e and (a2 > a or e2 < e)) for m2, (a2, e2) in pts.items() if m2 != m)]
    out[d] = dict(points=pts, front=front)
    print(d, 'front:', ', '.join(f'{m} ({pts[m][0]:.1f}%, {pts[m][1]:.3g} nJ)' for m in sorted(front, key=lambda m: pts[m][1])))
json.dump(out, open(f'{R}/pareto' + ('_corner' if CORNER else '') + '.json', 'w'), indent=1)
