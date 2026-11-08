# Pick the GraphTM configuration with the highest mean inner-validation accuracy
# (ties broken toward lower depth, then fewer extra features, then s=10).
import json, sys, collections
import numpy as np

name = sys.argv[1]
acc = collections.defaultdict(list)
for l in open('./results/gtm_select.jsonl'):
    r = json.loads(l)
    if r['dataset'] == name:
        acc[json.dumps(r['cfg'], sort_keys=True)].append(r['val'])
ranked = sorted(acc.items(), key=lambda kv: (-np.mean(kv[1]), json.loads(kv[0])['depth'],
                                            json.loads(kv[0])['deg'], abs(json.loads(kv[0])['s'] - 10)))
if len(sys.argv) > 2:
    for k, v in ranked:
        print(f'{np.mean(v):.3f}', k, file=sys.stderr)
print(ranked[0][0])
