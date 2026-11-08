# Matched random-removal control for the threshold-readout probe.
# Retrains GraphTM-thr (m=6, first seed) on the TU folds exactly as bench/tu_thr_analysis.py does and, at
# the validation-selected epoch, records the probes of that script plus a control: the same number of
# clauses as there are clauses with k_j > 1 is removed uniformly at random (NDRAW draws). If the drop
# from removing the k_j > 1 clauses is larger than the drop from removing equally many random clauses,
# the loss is due to the thresholded clauses rather than to the smaller clause budget.
import sys, json, os
import numpy as np
import numba
sys.path.insert(0, './cpugtm'); sys.path.insert(0, './bench')
from data import load, inner_split
from gtm_encode import to_graphs
from cpu_tm import MultiClassGraphTsetlinMachineCPU as TM
from tu_thr_analysis import cfg_for, acc, probe, EPOCHS

OUT = './results/tu_thr_control.jsonl'
NDRAW = 20


def control(tm, gte, yte, m, seed):
    C = tm.clause_weights.shape[1]
    k = np.array([1 << (c % m) for c in range(C)])
    n_drop = int((k > 1).sum())
    rng = np.random.default_rng(seed)
    W = tm.clause_weights.copy()
    accs = []
    for _ in range(NDRAW):
        idx = rng.choice(C, n_drop, replace=False)
        tm.clause_weights[:, idx] = 0
        accs.append(acc(tm, gte, yte))
        tm.clause_weights[:] = W
    return dict(n_drop=n_drop, n_clauses=C, test_drop_random=float(np.mean(accs)),
                test_drop_random_draws=accs)


def summary():
    # k>1 removal versus random removal: corrected resampled t-test over the 10 folds
    import collections
    from stats_common import ctest
    by = collections.defaultdict(list)
    for r in map(json.loads, open(OUT)):
        by[r['dataset']].append(r)
    out = {}
    for d, L in by.items():
        L = sorted(L, key=lambda r: r['fold'])
        t = np.array([r['test'] for r in L]) * 100
        k = np.array([r['test_drop_k_gt1'] for r in L]) * 100
        rd = np.array([r['test_drop_random'] for r in L]) * 100
        out[d] = dict(test=t.mean(), drop_k=(k - t).mean(), drop_rand=(rd - t).mean(),
                      k_minus_rand=(k - rd).mean(), p=ctest(k, rd),
                      draw_sd=float(np.mean([np.std(r['test_drop_random_draws']) * 100 for r in L])),
                      n_k_below=int((k < rd).sum()))
    json.dump(out, open(OUT.replace('.jsonl', '_summary.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__' and sys.argv[1] == 'summary':
    summary()
elif __name__ == '__main__':
    numba.set_num_threads(1)
    done = set()
    if os.path.exists(OUT):
        done = {(r['dataset'], r['fold']) for r in map(json.loads, open(OUT))}
    off = 0
    for name in sys.argv[1].split(','):
        graphs, y, V, K, folds = load(name)
        cfg = cfg_for(name); m = -cfg['cap']
        for f, (trf, te) in enumerate(folds):
            if (name, f) in done:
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
                    best = dict(val=a, epoch=ep, **probe(tm, gte, y[te], m),
                                **control(tm, gte, y[te], m, seed=1000 + f))
            rec = dict(dataset=name, fold=f, seed_offset=off, **best)
            with open(OUT, 'a') as fh:
                fh.write(json.dumps(rec) + '\n')
            print(name, f, {k_: v for k_, v in best.items() if k_ not in ('k_top20', 'test_drop_random_draws')},
                  flush=True)
