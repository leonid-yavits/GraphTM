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
