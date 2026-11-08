# Does the threshold readout use counts?
# Retrains GraphTM-thr (m=6) on the TU folds with the logged configuration and seeds, and at the
# validation-selected epoch records: (i) test accuracy; (ii) test accuracy when every clause is read
# existentially at inference (k_j = 1 for all j); (iii) test accuracy when the clauses with k_j > 1 are
# removed (weights set to zero); (iv) the share of the absolute clause weight carried by clauses with
# k_j > 1, overall and among the 20 highest-weight clauses.
import sys, json, os
import numpy as np
import numba
sys.path.insert(0, './cpugtm'); sys.path.insert(0, './bench')
from data import load, inner_split
from gtm_encode import to_graphs
from cpu_tm import MultiClassGraphTsetlinMachineCPU as TM

OUT = './results/tu_thr_analysis.jsonl'
EPOCHS = 40


def cfg_for(name):
    for l in open('./results/gtm_eval.jsonl'):
        r = json.loads(l)
        if r['dataset'] == name and r['model'] == 'GraphTM-thr6':
            return r['cfg']


def acc(tm, g, y):
    return float(np.mean(tm.predict(g) == y))


def probe(tm, gte, yte, m):
    C = tm.clause_weights.shape[1]
    k = np.array([1 << (c % m) for c in range(C)])
    out = dict(test=acc(tm, gte, yte))
    cap = tm.readout_cap; tm.readout_cap = 0
    out['test_exist_infer'] = acc(tm, gte, yte); tm.readout_cap = cap
    W = tm.clause_weights.copy(); tm.clause_weights[:, k > 1] = 0
    out['test_drop_k_gt1'] = acc(tm, gte, yte); tm.clause_weights[:] = W
    wabs = np.abs(W).sum(0)
    out['share_k_gt1'] = float(wabs[k > 1].sum() / max(wabs.sum(), 1))
    top = np.argsort(-wabs)[:20]
    out['share_k_gt1_top20'] = float(np.mean(k[top] > 1))
    out['k_top20'] = [int(x) for x in k[top]]
    return out


if __name__ == '__main__':
    numba.set_num_threads(1)
    done = set()
    if os.path.exists(OUT):
        done = {(r['dataset'], r['fold'], r['seed_offset']) for r in map(json.loads, open(OUT))}
    for name in sys.argv[1].split(','):
        graphs, y, V, K, folds = load(name)
        cfg = cfg_for(name); m = -cfg['cap']
        for off in (0, 100, 200):
            for f, (trf, te) in enumerate(folds):
                if (name, f, off) in done:
                    continue
                tr, va = inner_split(trf, y, seed=f)
                gtr = to_graphs(graphs, tr, V, degree=cfg['deg'])
                gva = to_graphs(graphs, va, V, init_with=gtr)
                gte = to_graphs(graphs, te, V, init_with=gtr)
                tm = TM(cfg['C'], cfg['T'], cfg['s'], depth=cfg['depth'], one_hot_encoding=True,
                        max_included_literals=cfg['mil'], readout_cap=cfg['cap'], seed=f + off)
                best = dict(val=-1)
                for ep in range(EPOCHS):
                    tm.fit(gtr, y[tr], epochs=1, shuffle=True)
                    a = acc(tm, gva, y[va])
                    if a > best['val']:
                        best = dict(val=a, epoch=ep, **probe(tm, gte, y[te], m))
                rec = dict(dataset=name, fold=f, seed_offset=off, **best)
                with open(OUT, 'a') as fh:
                    fh.write(json.dumps(rec) + '\n')
                print(name, f, off, {k_: v for k_, v in best.items() if k_ != 'k_top20'}, flush=True)
