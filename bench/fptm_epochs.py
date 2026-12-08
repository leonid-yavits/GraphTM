# Sensitivity of Graph FPTM to the training length and the specificity s (review by A. Hnilov, Dec 2026).
# One fixed configuration per task family, the first five folds or splits, s in {1, 2}, 300 epochs.
# Validation and test accuracy are logged after every epoch, so that budgets of 20, 40, 100, 200 and 300
# epochs can be evaluated with the epoch selected on the inner validation set.
# Usage: fptm_epochs.py <task[,task...]> <s[,s...]> [epochs] [splits]
# Records: results/fptm_epochs/<task>.jsonl
import sys, os, json, time
import numpy as np
sys.path.insert(0, './bench'); sys.path.insert(0, './cpugtm')
from fptm_graph import GraphFPTM, pack

OUT = './results/fptm_epochs'
os.makedirs(OUT, exist_ok=True)
TU = {'MUTAG', 'PTC', 'PROTEINS', 'NCI1', 'IMDBBINARY', 'IMDBMULTI'}
WIN = {'Synth-spacing': (11, 0), 'Ecoli-shuf': (3, 1), 'Ecoli-native': (3, 1), 'MouseTATA-shuf': (3, 1),
       'MouseTATA-native': (3, 1), 'Bsub-native': (6, 1), 'HumanNonTATA-shuf': (11, 1),
       'HumanNonTATA-shuf@w6': (6, 1)}
NB = 10
CFG_DNA = dict(C=200, LF=4, m=0)     # most frequent choices of the full study: L_F = 4, maximum readout
CFG_TU = dict(C=100, LF=4, m=6)      # threshold readout (chosen in 47 of 60 TU folds in the main study)


def dna_data(name):
    from seqdata import task, CAP
    base = name.split('@')[0]          # 'HumanNonTATA-shuf@w6': the same task with another window
    seqs, y = task(base, max_per_class=CAP.get(base))
    w, pos = WIN[name]
    syms = [f'{c}@{o}' for c in 'ACGT' for o in range(-w, w + 1)] + [f'P{b}' for b in range(NB)]
    sid = {s: i for i, s in enumerate(syms)}
    F = len(syms)
    L = len(seqs[0])
    B = np.zeros((len(seqs) * L, F), dtype=bool)
    for g, s in enumerate(seqs):
        for j in range(L):
            r = g * L + j
            for o in range(-w, w + 1):
                if 0 <= j + o < L:
                    B[r, sid[f'{s[j + o]}@{o}']] = True
            if pos:
                B[r, sid[f'P{min(NB - 1, j * NB // L)}']] = True
    starts = np.arange(len(seqs), dtype=np.int64) * L
    cnts = np.full(len(seqs), L, dtype=np.int64)
    return (pack(B), starts, cnts), np.asarray(y, np.int64), F, 2


def tu_data(name):
    from data import load, SOCIAL
    graphs, y, V, K, folds = load(name)
    deg = 0 if name in SOCIAL else 4
    F = V + deg
    rows = []
    starts, cnts = [], []
    for gr in graphs:
        starts.append(len(rows)); cnts.append(len(gr['tags']))
        for u, a in enumerate(gr['adj']):
            b = np.zeros(F, dtype=bool)
            b[gr['tags'][u]] = True
            for k in range(1, min(len(a), deg) + 1):
                b[V + k - 1] = True
            rows.append(b)
    B = np.array(rows)
    return (pack(B), np.array(starts, np.int64), np.array(cnts, np.int64)), np.asarray(y, np.int64), F, K, folds


def splits_for(name, y, n_splits, folds=None):
    out = []
    if name in TU:
        from data import inner_split
        for f in range(n_splits):
            trf, te = folds[f]
            tr, va = inner_split(trf, y, seed=f)
            out.append(((0, f), f, tr, va, te))
    else:
        from motif_rcv import splits, inner
        sp, g = splits(name, y, 0)
        for f in range(n_splits):
            trf, te = sp[f]
            seed = f
            tr, va = inner(trf, y, g, seed)
            out.append(((0, f), seed, tr, va, te))
    return out


def run(name, s_list, epochs, n_splits):
    if name in TU:
        D, y, F, K, folds = tu_data(name); cfg = CFG_TU
    else:
        D, y, F, K = dna_data(name); folds = None; cfg = CFG_DNA
    T = int(round(np.sqrt(cfg['C'] * cfg['LF'])))
    fn = f'{OUT}/{name}.jsonl'
    have = {(r['fold'], r['s']) for r in map(json.loads, open(fn))} if os.path.exists(fn) else set()
    for (rep, f), seed, tr, va, te in splits_for(name, y, n_splits, folds):
        for s in s_list:
            if (f, s) in have:
                continue
            tm = GraphFPTM(K, F, cfg['C'], T, cfg['LF'], s, m=cfg['m'], L=16, seed=seed)
            val, test, nlit = [], [], []
            t0 = time.time()
            for ep in range(epochs):
                tm.fit_epoch(D, y, tr)
                val.append(float(np.mean(tm.predict(D, va) == y[va])))
                test.append(float(np.mean(tm.predict(D, te) == y[te])))
                nlit.append(tm.stats()['included_literals'])
            rec = dict(dataset=name, fold=f, seed=seed, s=s, F=F, T=T, **cfg, epochs=epochs, val=val, test=test,
                       included_literals=nlit, train_time_s=time.time() - t0)
            with open(fn, 'a') as fh:
                fh.write(json.dumps(rec) + '\n')
            b = lambda E: test[int(np.argmax(val[:E]))]
            print(name, f, 's', s, {E: round(b(E), 3) for E in (20, 40, 100, 200, 300) if E <= epochs},
                  round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    tasks = sys.argv[1].split(',')
    s_list = [int(x) for x in sys.argv[2].split(',')]
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    n_splits = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    for t in tasks:
        run(t, s_list, epochs, n_splits)
