# Replace the no-restart CNN-pos records by the restart-rule runs (CNN-posR).
# Training is deterministic per seed: on the four mouse folds whose first try succeeded, CNN-posR
# reproduced CNN-pos exactly (val, test, epoch). On tasks where no CNN-pos fold failed (validation
# accuracy far above the majority rate), the restart rule cannot trigger, so the CNN-pos record is
# kept with restarts=0 and copied_from_norestart=True.
import json
R = './results'
rows = [json.loads(l) for l in open(f'{R}/seq_baselines.jsonl')]
old = [r for r in rows if r['model'] == 'CNN-pos']
new = {(r['dataset'], r['fold']): r for r in rows if r['model'] == 'CNN-posR'}
with open(f'{R}/seq_baselines_cnnpos_norestart.jsonl', 'w') as f:
    for r in old:
        f.write(json.dumps(r) + '\n')
out = [r for r in rows if r['model'] not in ('CNN-pos', 'CNN-posR')]
datasets = sorted({r['dataset'] for r in old} | {d for d, _ in new})
for d in datasets:
    for fold in range(5):
        if (d, fold) in new:
            r = dict(new[(d, fold)]); r['model'] = 'CNN-pos'; out.append(r)
        else:
            o = [r for r in old if r['dataset'] == d and r['fold'] == fold]
            assert o, (d, fold)
            r = dict(o[0]); r['restarts'] = 0; r['copied_from_norestart'] = True; out.append(r)
with open(f'{R}/seq_baselines.jsonl', 'w') as f:
    for r in out:
        f.write(json.dumps(r) + '\n')
print(len(rows), '->', len(out))
