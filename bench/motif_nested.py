# Nested GraphTM selection on the DNA motif tasks.
# For every split of the repeated grouped CV (3 x 5), each candidate configuration is trained on the
# inner training set; its epoch is chosen on the grouped inner validation set and its test score is
# recorded. The configuration with the best inner-validation accuracy is then selected per split, so
# no information from the outer test folds enters the selection.
# Grid: window w in {3, 6, 11} x readout in {existential (cap 0), threshold m=6 (cap -6)}, depth 1.
# Other settings (C=500, T=250, s=10, max included literals 16, position feature) as in motif_rcv.py.
# Runs whose configuration equals the earlier fixed (PRE) choice are reused from results/rcv.
# Usage: motif_nested.py <task[,task...]>
import sys, os, json, time
import numpy as np
sys.path.insert(0, './cpugtm'); sys.path.insert(0, './bench')
from seqdata import task, CAP
from motif_rcv import splits, inner, gtm_cfg, run_gtm

OUT = './results/rcv_nested'
os.makedirs(f'{OUT}/preds', exist_ok=True)
GRID = [(w, ro) for w in (3, 6, 11) for ro in ('pub', 'thr')]
PRE = {'HumanNonTATA-shuf': 'thr', 'MouseTATA-native': 'thr'}   # fixed choice of the earlier protocol
DUMP = {'Ecoli-shuf', 'Ecoli-native', 'Bsub-native'}
# Reduced grid (compute budget): on these tasks only the readout is selected inside each split; each
# readout keeps the window of the preliminary search.
REDUCED = {'Synth-spacing', 'MouseTATA-native', 'MouseTATA-shuf', 'HumanNonTATA-shuf'}


def tag(w, ro):
    return f'w{w}-{ro}'


def done(name):
    f = f'{OUT}/{name}.jsonl'
    if not os.path.exists(f):
        return set()
    return {(r['rep'], r['fold'], r['cfgtag']) for r in map(json.loads, open(f))}


def reuse(name):
    """Records of the earlier fixed-configuration run, keyed by (rep, fold, cfgtag)."""
    ro = PRE.get(name, 'pub')
    model = 'GraphTM-thr' if ro == 'thr' else 'GraphTM'
    f = f'./results/rcv/{name}_{model}.jsonl'
    out = {}
    for r in map(json.loads, open(f)):
        cfg = r['cfg']
        if cfg['depth'] == 1:
            out[(r['rep'], r['fold'], tag(cfg['w'], ro))] = r
    return out


def run(name):
    seqs, y = task(name, max_per_class=CAP.get(name))
    base = {ro: gtm_cfg(name, ro) for ro in ('pub', 'thr')}
    have = done(name); old = reuse(name)
    grid = ([(base['pub']['w'], 'pub'), (base['thr']['w'], 'thr')] if name in REDUCED else GRID)
    for rep in range(3):
        sp, g = splits(name, y, rep)
        for fold, (trf, te) in enumerate(sp):
            seed = 1000 * rep + fold
            tr, va = inner(trf, y, g, seed)
            for w, ro in grid:
                t = tag(w, ro)
                if (rep, fold, t) in have:
                    continue
                cfg = dict(base[ro]); cfg.update(w=w, depth=1, cap=-6 if ro == 'thr' else 0)
                rec = dict(dataset=name, rep=rep, fold=fold, cfgtag=t, cfg=cfg)
                if (rep, fold, t) in old:
                    o = old[(rep, fold, t)]
                    p = np.load(f'./results/rcv/preds/{name}_{o["model"]}_{rep}_{fold}.npz')
                    score = p['score']
                    rec.update({k: o[k] for k in ('val', 'epoch', 'included_literals', 'n_literals',
                                                  'max_abs_weight') if k in o})
                    if 'clauses' in o:
                        rec['clauses'] = o['clauses']
                    rec['reused'] = True; rec['train_time_s'] = o.get('train_time_s')
                else:
                    t0 = time.time()
                    b = run_gtm(seqs, y, tr, va, te, cfg, seed, dump=True if name in DUMP else None)
                    score = np.asarray(b.pop('score'), dtype=float)
                    rec.update(b); rec['train_time_s'] = time.time() - t0
                pred = (score > 0).astype(int)
                rec['test'] = float(np.mean(pred == y[te]))
                np.savez_compressed(f'{OUT}/preds/{name}_{t}_{rep}_{fold}.npz', idx=te, y=y[te], score=score,
                                    pred=pred)
                with open(f'{OUT}/{name}.jsonl', 'a') as fh:
                    fh.write(json.dumps(rec) + '\n')
                print(name, rep, fold, t, round(rec['val'], 3), round(rec['test'], 3), flush=True)


if __name__ == '__main__':
    for name in sys.argv[1].split(','):
        run(name)
