# Power-law class rebalancing (suggested by A. Hnilov, Dec 2026) on the two imbalanced DNA tasks.
# Classes are ranked by training-set count (largest first); an example of the class with rank i is presented
# stochastic_round(i ** ALPHA) times in a row in each epoch. ALPHA = 0 is the unbalanced baseline.
# Graph FPTM at the fixed configuration of fptm_epochs.py, GraphTM at the configuration of the main
# comparison, first five splits, 300 epochs, accuracy logged after every epoch.
# Usage: rebal_test.py <fptm|gtm> <task[,task...]> <alpha[,alpha...]> [epochs]
# Records: results/rebal/<model>_<task>.jsonl
import sys, os, json, time
import numpy as np
sys.path.insert(0, './bench'); sys.path.insert(0, './cpugtm')

OUT = './results/rebal'
os.makedirs(OUT, exist_ok=True)


def class_weight(y, tr, alpha):
    K = int(y.max()) + 1
    cnt = np.bincount(y[tr], minlength=K)
    w = np.zeros(K)
    for rank, k in enumerate(np.argsort(-cnt, kind='stable')):
        w[k] = (rank + 1) ** alpha
    return w


def mcc(y, p):
    tp = np.sum((p == 1) & (y == 1)); tn = np.sum((p == 0) & (y == 0))
    fp = np.sum((p == 1) & (y == 0)); fn = np.sum((p == 0) & (y == 1))
    d = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / d) if d > 0 else 0.0


def run(model, name, alphas, epochs):
    fn = f'{OUT}/{model}_{name}.jsonl'
    have = {(r['fold'], r['alpha']) for r in map(json.loads, open(fn))} if os.path.exists(fn) else set()
    if model == 'fptm':
        from fptm_epochs import dna_data, splits_for, CFG_DNA
        from fptm_graph import GraphFPTM
        D, y, F, K = dna_data(name)
        sp = splits_for(name, y, 5)
        cfg = dict(CFG_DNA); T = int(round(np.sqrt(cfg['C'] * cfg['LF'])))
    else:
        from gtm_epochs import prepare
        from cpu_tm import MultiClassGraphTsetlinMachineCPU as TM
        cfg, y, sp = prepare(name, 5)
    y = np.asarray(y, np.int64)
    for item in sp:
        if model == 'fptm':
            (rep, f), seed, tr, va, te = item
        else:
            f, seed, tr, va, te, gtr, gva, gte = item
        for a in alphas:
            if (f, a) in have:
                continue
            w = class_weight(y, tr, a)
            val, test, mv, mt = [], [], [], []
            t0 = time.time()
            if model == 'fptm':
                tm = GraphFPTM(K, F, cfg['C'], T, cfg['LF'], 2, m=cfg['m'], L=16, seed=seed)
            else:
                tm = TM(cfg['C'], cfg['T'], cfg['s'], depth=cfg['depth'], one_hot_encoding=True,
                        max_included_literals=cfg['mil'], readout_cap=cfg.get('cap', 0), seed=seed)
                rng = np.random.default_rng(seed)
                ytr = y[tr]; wtr = w[ytr]
            for ep in range(epochs):
                if model == 'fptm':
                    tm.fit_epoch(D, y, tr, class_weight=None if a == 0 else w)
                    pv, pt = tm.predict(D, va), tm.predict(D, te)
                else:
                    perm = rng.permutation(len(tr))
                    reps = np.floor(wtr[perm]).astype(int) + (rng.random(len(perm)) < wtr[perm] % 1).astype(int)
                    tm.fit_order(gtr, ytr, np.repeat(perm, reps))
                    pv, pt = tm.predict(gva), tm.predict(gte)
                val.append(float(np.mean(pv == y[va]))); test.append(float(np.mean(pt == y[te])))
                mv.append(mcc(y[va], pv)); mt.append(mcc(y[te], pt))
            rec = dict(model=model, dataset=name, fold=f, seed=seed, alpha=a, weights=w.tolist(), epochs=epochs,
                       val=val, test=test, val_mcc=mv, test_mcc=mt, train_time_s=time.time() - t0)
            with open(fn, 'a') as fh:
                fh.write(json.dumps(rec) + '\n')
            b = lambda E: int(np.argmax(val[:E]))
            print(model, name, f, a, {E: (round(test[b(E)], 3), round(mt[b(E)], 3)) for E in (20, 100, 300) if E <= epochs},
                  round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    model = sys.argv[1]
    alphas = [float(x) for x in sys.argv[3].split(',')]
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    for t in sys.argv[2].split(','):
        run(model, t, alphas, epochs)
