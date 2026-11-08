# GraphTM on the GIN 10-fold splits, same protocol as the baselines.
# Stage 1 (select): grid search on the inner validation split of folds 1 and 2.
# Stage 2 (eval):   the selected configuration is trained on every fold; the epoch is
#                   chosen on that fold's inner validation split; test accuracy is logged.
# Every result is appended to a JSONL log immediately.
import sys, time, json, os, itertools
import numpy as np
import numba
sys.path.insert(0, './cpugtm'); sys.path.insert(0, './bench')
from data import load, inner_split, SOCIAL
from gtm_encode import to_graphs
from cpu_tm import MultiClassGraphTsetlinMachineCPU as TM

NT = int(os.environ.get('GTM_THREADS', '1'))
OUT = './results'
os.makedirs(OUT, exist_ok=True)


def log(fname, rec):
    with open(f'{OUT}/{fname}', 'a') as f:
        f.write(json.dumps(rec) + '\n')


def train_eval(graphs, y, V, tr, va, te, cfg, epochs, seed):
    gtr = to_graphs(graphs, tr, V, degree=cfg['deg'])
    gva = to_graphs(graphs, va, V, init_with=gtr)
    gte = to_graphs(graphs, te, V, init_with=gtr) if te is not None else None
    tm = TM(cfg['C'], cfg['T'], cfg['s'], depth=cfg['depth'], one_hot_encoding=True,
            max_included_literals=cfg['mil'], readout_cap=cfg.get('cap', 0), seed=seed)
    best = dict(val=-1); t_train = 0.0
    for ep in range(epochs):
        t0 = time.time(); tm.fit(gtr, y[tr], epochs=1, shuffle=True); t_train += time.time() - t0
        a_va = float(np.mean(tm.predict(gva) == y[va]))
        if a_va > best['val']:
            best = dict(val=a_va, epoch=ep)
            if gte is not None:
                best['test'] = float(np.mean(tm.predict(gte) == y[te]))
                best['model_bits_dense'] = int(tm.model_bits())
                inc = tm.include_counts()
                best['included_literals'] = int(sum(int(x.sum()) for x in inc))
                best['clauses_nonempty'] = int(np.sum(sum(inc) > 0))
                best['n_literals'] = int(tm.n_literals); best['n_msg_literals'] = int(tm.n_msg_literals)
                best['max_abs_weight'] = int(np.abs(tm.clause_weights).max())
                # single-thread inference latency on the test fold
                numba.set_num_threads(1); t1 = time.time(); tm.predict(gte)
                best['infer_ms_per_graph'] = (time.time() - t1) / len(te) * 1e3
                numba.set_num_threads(NT)
    best['train_time_s'] = t_train
    return best


def grid(name):
    degs = [0] if name in SOCIAL else [0, 4]
    C = 500
    # larger datasets: reduced grid (s fixed to 10) to fit the CPU budget
    ss = [10.0] if name in ('PROTEINS', 'NCI1') else [5.0, 10.0, 20.0]
    return [dict(C=C, T=C // 2, s=s, depth=d, mil=16, deg=dg)
            for dg, d, s in itertools.product(degs, [1, 2, 3], ss)]


if __name__ == '__main__':
    name, stage = sys.argv[1], sys.argv[2]
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    graphs, y, V, K, folds = load(name)
    numba.set_num_threads(NT)
    if stage == 'select':
        done = set()
        if os.path.exists(f'{OUT}/gtm_select.jsonl'):
            for l in open(f'{OUT}/gtm_select.jsonl'):
                r = json.loads(l)
                done.add((r['dataset'], r['fold'], json.dumps(r['cfg'], sort_keys=True)))
        for cfg in grid(name):
            vals = []
            for f in (0, 1):
                if (name, f, json.dumps(cfg, sort_keys=True)) in done:
                    continue
                tr, va = inner_split(folds[f][0], y, seed=f)
                r = train_eval(graphs, y, V, tr, va, None, cfg, epochs, seed=f)
                vals.append(r['val'])
                log('gtm_select.jsonl', dict(dataset=name, fold=f, cfg=cfg, **r))
            print(name, cfg, np.round(vals, 3), flush=True)
    else:  # eval with config passed as JSON in argv[4]
        cfg = json.loads(sys.argv[4]); tag = sys.argv[5] if len(sys.argv) > 5 else 'GraphTM'
        done = set()
        if os.path.exists(f'{OUT}/gtm_eval.jsonl'):
            for l in open(f'{OUT}/gtm_eval.jsonl'):
                r = json.loads(l)
                if r['dataset'] == name and r['model'] == tag:
                    done.add(r['fold'])
        for f, (trf, te) in enumerate(folds):
            if f in done:
                continue
            tr, va = inner_split(trf, y, seed=f)
            r = train_eval(graphs, y, V, tr, va, te, cfg, epochs, seed=f + int(os.environ.get('SEED_OFFSET', 0)))
            log('gtm_eval.jsonl', dict(dataset=name, model=tag, fold=f, cfg=cfg, **r))
            print(name, tag, f, r.get('val'), r.get('test'), flush=True)
