# Nested GraphTM selection on the motif tasks: per split, the configuration (window w, readout) with
# the highest inner-validation accuracy among the six depth-1 candidates; ties go to the smaller
# window and then to the existential readout. Returns records with the test predictions.
import json, os
import numpy as np

D = './results/rcv_nested'
ORDER = [f'w{w}-{ro}' for w in (3, 6, 11) for ro in ('pub', 'thr')]


def all_records(task):
    f = f'{D}/{task}.jsonl'
    if not os.path.exists(f):
        return {}
    out = {}
    for r in map(json.loads, open(f)):
        out.setdefault((r['rep'], r['fold']), {})[r['cfgtag']] = r
    return out


# Reduced grid (readout only, window of the preliminary search) on the four slowest tasks
REDUCED = {'Synth-spacing': ['w11-pub', 'w11-thr'], 'MouseTATA-native': ['w3-pub', 'w3-thr'],
           'MouseTATA-shuf': ['w3-pub', 'w3-thr'], 'HumanNonTATA-shuf': ['w11-pub', 'w6-thr']}


def selected(task):
    """List of 15 selected records (sorted by rep, fold), or [] if the grid is incomplete."""
    recs = all_records(task)
    order = REDUCED.get(task, ORDER)
    if len(recs) < 15 or any(not all(t in v for t in order) for v in recs.values()):
        return []
    out = []
    for key in sorted(recs):
        cand = recs[key]
        best = max(order, key=lambda t: (cand[t]['val'], -order.index(t)))
        r = dict(cand[best]); r['model'] = 'GraphTM'
        r['preds'] = f'{D}/preds/{task}_{best}_{key[0]}_{key[1]}.npz'
        out.append(r)
    return out


def selected_tuned(task):
    """GraphTM with the margin T and specificity s also selected on validation (11 settings, Dec 2026
    revision): per split, the nested-selected record or the ts/tsx record with the best validation accuracy
    (ties to the main setting). Each record carries 'y', 'score', 'pred' arrays for the test fold.
    Returns [] if the grid is incomplete."""
    import numpy as np
    base = {(r['rep'], r['fold']): r for r in selected(task)}
    f = f'./results/gtm_extra/ts/{task}.jsonl'
    if not base or not os.path.exists(f):
        return []
    alt = {}
    for r in map(json.loads, open(f)):
        alt.setdefault((r['rep'], r['fold']), {})[r['tag']] = r
    out = []
    for k in sorted(base):
        a = alt.get(k, {})
        if len(a) < 10:
            return []
        b = base[k]
        best = max([(b['val'], 1, 'T2s10')] + [(r['val'], 0, t) for t, r in a.items()])
        if best[2] == 'T2s10':
            p = np.load(b['preds'])
            r = dict(b, tag='T2s10', y=p['y'], score=p['score'], pred=p['pred'])
        else:
            r = dict(a[best[2]]); sc = np.asarray(r['score'], float)
            p = np.load(b['preds'])
            assert np.array_equal(np.asarray(r['te']), p['idx'])
            r.update(y=p['y'], score=sc, pred=(sc > 0).astype(int), model='GraphTM')
        out.append(r)
    return out
