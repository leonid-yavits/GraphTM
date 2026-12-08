# Training-length sensitivity of GraphTM, the counterpart of fptm_epochs.py (review by A. Hnilov, Dec 2026).
# The GraphTM configuration of the main comparison, the first five folds or splits, 300 epochs.
# Validation and test accuracy are logged after every epoch, so that any budget can be evaluated
# with the epoch selected on the inner validation set.
# Usage: gtm_epochs.py <task[,task...]> [epochs] [splits]
# Records: results/gtm_epochs/<task>.jsonl
import sys, os, json, time
import numpy as np
sys.path.insert(0, './cpugtm'); sys.path.insert(0, './bench')
from cpu_tm import MultiClassGraphTsetlinMachineCPU as TM

OUT = './results/gtm_epochs'
os.makedirs(OUT, exist_ok=True)
TU = {'MUTAG', 'PTC', 'PROTEINS', 'NCI1', 'IMDBBINARY', 'IMDBMULTI'}
# GraphTM variant of the main comparison per DNA task (results/rcv)
DNA_MODEL = {'Synth-spacing': 'GraphTM', 'Ecoli-shuf': 'GraphTM', 'Ecoli-native': 'GraphTM',
             'MouseTATA-shuf': 'GraphTM', 'Bsub-native': 'GraphTM',
             'MouseTATA-native': 'GraphTM-thr', 'HumanNonTATA-shuf': 'GraphTM-thr'}


def cfg_for(name):
    if name in TU:
        for l in open('./results/gtm_eval.jsonl'):
            r = json.loads(l)
            if r['dataset'] == name and r['model'] == 'GraphTM-thr6':
                return r['cfg']
    r = json.loads(open(f'./results/rcv/{name}_{DNA_MODEL[name]}.jsonl').readline())
    return r['cfg']


def prepare(name, n_splits):
    cfg = cfg_for(name)
    out = []
    if name in TU:
        from data import load, inner_split
        from gtm_encode import to_graphs
        graphs, y, V, K, folds = load(name)
        for f in range(n_splits):
            trf, te = folds[f]
            tr, va = inner_split(trf, y, seed=f)
            gtr = to_graphs(graphs, tr, V, degree=cfg['deg'])
            out.append((f, f, tr, va, te, gtr, to_graphs(graphs, va, V, init_with=gtr),
                        to_graphs(graphs, te, V, init_with=gtr)))
    else:
        from seqdata import task, CAP
        from motif_rcv import splits, inner
        from seq_gtm import encode
        seqs, y = task(name, max_per_class=CAP.get(name))
        sp, g = splits(name, y, 0)
        for f in range(n_splits):
            trf, te = sp[f]
            tr, va = inner(trf, y, g, f)
            gtr = encode(seqs, tr, cfg['w'], cfg['pos'])
            out.append((f, f, tr, va, te, gtr, encode(seqs, va, cfg['w'], cfg['pos'], init_with=gtr),
                        encode(seqs, te, cfg['w'], cfg['pos'], init_with=gtr)))
    return cfg, np.asarray(y), out


def run(name, epochs, n_splits):
    fn = f'{OUT}/{name}.jsonl'
    have = {r['fold'] for r in map(json.loads, open(fn))} if os.path.exists(fn) else set()
    if all(f in have for f in range(n_splits)):
        return
    cfg, y, sp = prepare(name, n_splits)
    for f, seed, tr, va, te, gtr, gva, gte in sp:
        if f in have:
            continue
        tm = TM(cfg['C'], cfg['T'], cfg['s'], depth=cfg['depth'], one_hot_encoding=True,
                max_included_literals=cfg['mil'], readout_cap=cfg.get('cap', 0), seed=seed)
        val, test, nlit = [], [], []
        t0 = time.time()
        for ep in range(epochs):
            tm.fit(gtr, y[tr], epochs=1, shuffle=True)
            val.append(float(np.mean(tm.predict(gva) == y[va])))
            test.append(float(np.mean(tm.predict(gte) == y[te])))
            nlit.append(int(sum(int(x.sum()) for x in tm.include_counts())))
        rec = dict(dataset=name, fold=f, seed=seed, cfg=cfg, epochs=epochs, val=val, test=test,
                   included_literals=nlit, train_time_s=time.time() - t0)
        with open(fn, 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
        b = lambda E: test[int(np.argmax(val[:E]))]
        print(name, f, {E: round(b(E), 3) for E in (20, 40, 100, 200, 300) if E <= epochs},
              round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    tasks = sys.argv[1].split(',')
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    n_splits = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    for t in tasks:
        run(t, epochs, n_splits)
