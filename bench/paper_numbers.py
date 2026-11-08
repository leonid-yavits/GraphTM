# Numbers quoted in the paper text, recomputed from the logs and hardware JSON.
import json, collections
import numpy as np
R = './results'


def load(files):
    by = collections.defaultdict(dict)
    for fn in files:
        for l in open(f'{R}/{fn}'):
            r = json.loads(l)
            by[(r['dataset'], r['model'])].setdefault(r['fold'], 100 * r['test'])
    return by


SQ = load(['seq_baselines.jsonl', 'seq_gtm_eval.jsonl'])
TU = load(['baselines.jsonl', 'gtm_eval.jsonl'])
mean = lambda by, d, m: np.mean(list(by[(d, m)].values())) if len(by.get((d, m), {})) >= 5 else None

T = ['Synth-spacing', 'Ecoli-shuf', 'MouseTATA-shuf', 'HumanNonTATA-shuf', 'Ecoli-native', 'Bsub-native',
     'MouseTATA-native']
B = ['Comp-LR', 'kmer-LR', 'PosOH-LR', 'CNN', 'CNN24', 'CNN-pos', 'GIN']
print('== motif: best model, GraphTM (better readout), gap, fold wins of best over GraphTM')
for t in T:
    m = {k: mean(SQ, t, k) for k in B + ['GraphTM', 'GraphTM-thr'] if mean(SQ, t, k) is not None}
    g = max(['GraphTM', 'GraphTM-thr'], key=lambda k: m[k])
    bb = max(B, key=lambda k: m.get(k, -1))
    wins = sum(SQ[(t, bb)][f] > SQ[(t, g)][f] for f in range(5))
    print(f'{t:18s} best {bb:8s} {m[bb]:.2f} | {g} {m[g]:.2f} | gap {m[bb]-m[g]:+.2f} | best>GTM on {wins}/5 folds'
          f' | CNN-pos {m.get("CNN-pos", float("nan")):.2f} CNN {m["CNN"]:.2f} PosOH {m["PosOH-LR"]:.2f}')

print('== TU: published GraphTM gap to best GNN; thr gap to GIN; fraction closed')
GNN = ['GCN', 'SAGE', 'GIN']
for d in ['MUTAG', 'PTC', 'PROTEINS', 'NCI1', 'IMDBBINARY', 'IMDBMULTI']:
    pub, thr, gin = mean(TU, d, 'GraphTM'), mean(TU, d, 'GraphTM-thr'), mean(TU, d, 'GIN')
    bg = max(mean(TU, d, k) for k in GNN)
    print(f'{d:10s} pub {pub:.2f} bestGNN {bg:.2f} gap {bg-pub:.2f} | thr {thr:.2f} GIN {gin:.2f} '
          f'gap {gin-thr:.2f} | closed {(1-(gin-thr)/(gin-pub))*100 if gin>pub else float("nan"):.0f}%')

hw = json.load(open(f'{R}/hw_eval.json'))
sens = json.load(open(f'{R}/hw_sensitivity.json'))
par = json.load(open(f'{R}/pareto.json'))
print('== HW motif ratios (best CNN / AP), CNN kbit, CNN MACs')
for o in hw:
    if o['cnn8_nJ']:
        s = [x for x in sens if x['dataset'] == o['dataset']][0]
        print(f"{o['dataset']:18s} {o['cnn_name']:8s} {o['cnn8_nJ']/o['ap_nJ']:.1f}x  kbit {o['cnn8_kbit']:.0f} "
              f"| e10 batched {s['ratio_e10_bB']:.1f} b1 {s['ratio_e10_b1']:.1f} | front {o['dataset'] in par and any(m.startswith('GraphTM') for m in par[o['dataset']]['front'])}")
