# Label-permutation control for the interpretability evaluation.
# For each of the 15 splits of the E. coli tasks, GraphTM is retrained with the configuration that the
# nested selection chose for that split, but with the training and validation labels randomly
# permuted (seed = 1000 * rep + fold + 7). The top-20 promoter clauses are dumped exactly as for the
# real models, so that the consensus-match rate and the positional profile have a null reference that
# keeps the encoding, the position bins, and the clause budget.
import sys, os, json
import numpy as np
sys.path.insert(0, './cpugtm'); sys.path.insert(0, './bench')
from seqdata import task, CAP
from motif_rcv import splits, inner, run_gtm
from nested_sel import selected

OUT = './results/interp_perm'
os.makedirs(OUT, exist_ok=True)

for name in sys.argv[1].split(','):
    seqs, y = task(name, max_per_class=CAP.get(name))
    sel = {(r['rep'], r['fold']): r for r in selected(name)}
    f = f'{OUT}/{name}.jsonl'
    have = {(r['rep'], r['fold']) for r in map(json.loads, open(f))} if os.path.exists(f) else set()
    for rep in range(3):
        sp, g = splits(name, y, rep)
        for fold, (trf, te) in enumerate(sp):
            if (rep, fold) in have:
                continue
            seed = 1000 * rep + fold
            tr, va = inner(trf, y, g, seed)
            rng = np.random.default_rng(seed + 7)
            yp = y.copy()
            idx = np.concatenate([tr, va]); yp[idx] = rng.permutation(y[idx])
            cfg = sel[(rep, fold)]['cfg']
            b = run_gtm(seqs, yp, tr, va, te, cfg, seed, dump=True)
            b.pop('score')
            rec = dict(dataset=name, rep=rep, fold=fold, cfg=cfg, **b)
            with open(f, 'a') as fh:
                fh.write(json.dumps(rec) + '\n')
            print(name, rep, fold, round(b['val'], 3), flush=True)
