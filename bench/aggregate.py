# Aggregate per-fold JSONL logs into mean +/- std tables (CSV + printed).
import json, sys, collections
import numpy as np

R = './results'
rows = []
for fn in ['baselines.jsonl', 'gtm_eval.jsonl']:
    try:
        rows += [json.loads(l) for l in open(f'{R}/{fn}')]
    except FileNotFoundError:
        pass

DS = ['MUTAG', 'PTC', 'PROTEINS', 'NCI1', 'IMDBBINARY', 'IMDBMULTI']
by = collections.defaultdict(list)
for r in rows:
    by[(r['dataset'], r['model'])].append(r)

models = sorted({m for (_, m) in by}, key=lambda m: ['BagOfTags-LR', 'WL-SVM', 'GCN', 'SAGE', 'GIN'].index(m)
                if m in ['BagOfTags-LR', 'WL-SVM', 'GCN', 'SAGE', 'GIN'] else 10)
out = ['dataset,model,folds,test_mean,test_std,val_mean,train_s_per_fold,infer_ms_per_graph,model_kbit']
for d in DS:
    for m in models:
        L = by.get((d, m))
        if not L:
            continue
        t = np.array([x['test'] for x in L]) * 100
        v = np.array([x['val'] for x in L]) * 100
        tr = np.mean([x.get('train_time_s', np.nan) for x in L])
        inf = np.mean([x.get('infer_ms_per_graph', np.nan) for x in L])
        mb = np.mean([x.get('model_bits', x.get('model_bits_dense', np.nan)) for x in L]) / 1e3
        out.append(f'{d},{m},{len(L)},{t.mean():.1f},{t.std():.1f},{v.mean():.1f},{tr:.1f},{inf:.3f},{mb:.1f}')
open(f'{R}/summary.csv', 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
