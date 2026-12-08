# Loaders for the Graph FPTM study (fptm_study.py): per fold or split, the selected configuration, the
# three-seed test metrics, the first-seed metrics, and the controls.
import json, os, collections
import numpy as np
from sklearn.metrics import roc_auc_score, matthews_corrcoef, f1_score

S = './results/fptm_study'
TU = ['MUTAG', 'PTC', 'PROTEINS', 'NCI1', 'IMDBBINARY', 'IMDBMULTI']
DNA = ['Synth-spacing', 'Ecoli-shuf', 'MouseTATA-shuf', 'HumanNonTATA-shuf', 'Ecoli-native', 'Bsub-native',
       'MouseTATA-native']


def _load(path):
    return list(map(json.loads, open(path))) if os.path.exists(path) else []


def pick(cands):
    return max(cands, key=lambda r: (r['val'], -r['cfg']['C'], -r['cfg']['LF'], -r['cfg']['m']))


def selection(task, flat=False):
    by = collections.defaultdict(list)
    for r in _load(f"{S}/{'flat_select' if flat else 'select'}/{task}.jsonl"):
        by[(r['rep'], r['fold'])].append(r)
    return dict(by)


def metrics(y, score):
    """score: (n, K) class scores. Ties go to the first class, as in GraphFPTM.predict."""
    score = np.asarray(score)
    pred = np.argmax(score, axis=1)
    out = dict(acc=100 * float(np.mean(pred == y)))
    if score.shape[1] == 2:
        d = score[:, 1] - score[:, 0]
        out.update(auc=100 * float(roc_auc_score(y, d)) if len(set(y)) > 1 else float('nan'),
                   mcc=float(matthews_corrcoef(y, pred)), f1=100 * float(f1_score(y, pred)))
    return out


def final(task, flat=False, y=None):
    """List per split (sorted by rep, fold): dict(rep, fold, cfg, seeds=[records], acc (3-seed mean),
    acc1 (first seed), auc, mcc, f1 (means over seeds), lit, nonempty)."""
    recs = collections.defaultdict(dict)
    for r in _load(f"{S}/{'flat_final' if flat else 'final'}/{task}.jsonl"):
        recs[(r['rep'], r['fold'])][r['seed_offset']] = r
    out = []
    for key in sorted(recs):
        sd = recs[key]
        if len(sd) < 3:
            return []
        seeds = [sd[o] for o in (0, 100, 200)]
        row = dict(rep=key[0], fold=key[1], cfg=seeds[0]['cfg'], tag=seeds[0]['tag'], seeds=seeds,
                   acc=100 * float(np.mean([s['test'] for s in seeds])), acc1=100 * seeds[0]['test'],
                   val=float(np.mean([s['val'] for s in seeds])),
                   lit=float(np.mean([s['included_literals'] for s in seeds])), lit1=seeds[0]['included_literals'],
                   nonempty=float(np.mean([s['clauses_nonempty'] for s in seeds])), T=seeds[0]['T'])
        if y is not None:
            ms = [metrics(y[np.asarray(s['te'])], s['score']) for s in seeds]
            for k in ms[0]:
                row[k + '_m'] = float(np.mean([m[k] for m in ms]))
                row[k + '_1'] = float(ms[0][k])
            row['n_te'] = len(seeds[0]['te'])
        out.append(row)
    return out


def ctrl(task, seeds=False):
    """{(rep, fold, control): first-seed record}; with seeds=True, {(rep, fold, control): [records of seed
    offsets 0, 100, 200]} for the controls that have all three."""
    recs = _load(f'{S}/ctrl/{task}.jsonl')
    if not seeds:
        return {(r['rep'], r['fold'], r['control']): r for r in recs if r.get('seed_offset', 0) == 0}
    by = collections.defaultdict(dict)
    for r in recs:
        by[(r['rep'], r['fold'], r['control'])][r.get('seed_offset', 0)] = r
    return {k: [v[o] for o in (0, 100, 200)] for k, v in by.items() if all(o in v for o in (0, 100, 200))}


def labels(task):
    if task in TU:
        from data import load
        return np.asarray(load(task)[1])
    from seqdata import task as tk, CAP
    return np.asarray(tk(task, max_per_class=CAP.get(task))[1])
