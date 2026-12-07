# GraphTM runs that accompany the Graph FPTM study (rebuilt Dec 2026).
#   seeds   DNA tasks: the per-split selected GraphTM configuration (nested_sel.py) retrained with the split
#           seed + 100 and + 200 (20 epochs), so that GraphTM and Graph FPTM both average three seeds.
#           (TU: the three seeds already exist as GraphTM-thr6, -s100, -s200 in results/gtm_eval.jsonl.)
#   budget  Clause budget C in {40, 200} with T = C/2 and s = 10 at the configuration of the main
#           comparison, first seed (C = 500 is the main run). Used for the size comparison.
# Usage: gtm_extra.py <seeds|budget> <task[,task...]>
# Records: results/gtm_extra/<stage>/<task>.jsonl
import sys, os, json, time
import numpy as np
sys.path.insert(0, './cpugtm'); sys.path.insert(0, './bench')

OUT = './results/gtm_extra'
TU = {'MUTAG', 'PTC', 'PROTEINS', 'NCI1', 'IMDBBINARY', 'IMDBMULTI'}


def load(path):
    return list(map(json.loads, open(path))) if os.path.exists(path) else []


def append(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a') as fh:
        fh.write(json.dumps(rec) + '\n')


def dna_run(name, stage):
    from seqdata import task, CAP
    from motif_rcv import splits, inner, run_gtm
    from nested_sel import selected
    seqs, y = task(name, max_per_class=CAP.get(name)); y = np.asarray(y)
    sel = {(r['rep'], r['fold']): r for r in selected(name)}
    assert len(sel) == 15, name
    path = f'{OUT}/{stage}/{name}.jsonl'
    have = {(r['rep'], r['fold'], r['tag']) for r in load(path)}
    for rep in range(3):
        sp, g = splits(name, y, rep)
        for f in range(5):
            trf, te = sp[f]
            seed = 1000 * rep + f
            tr, va = inner(trf, y, g, seed)
            base = sel[(rep, f)]['cfg']
            jobs = ([(f's{o}', dict(base), seed + o) for o in (100, 200)] if stage == 'seeds' else
                    [(f'C{C}', dict(base, C=C, T=C // 2), seed) for C in (40, 200)])
            for tag, cfg, sd in jobs:
                if (rep, f, tag) in have:
                    continue
                t0 = time.time()
                b = run_gtm(seqs, y, tr, va, te, cfg, sd)
                sc = np.asarray(b.pop('score'), float)
                rec = dict(dataset=name, rep=rep, fold=f, seed=sd, tag=tag, cfg=cfg, te=te.tolist(),
                           test=float(np.mean((sc > 0).astype(int) == y[te])), score=sc.tolist(),
                           train_time_s=time.time() - t0, **b)
                append(path, rec)
            print(stage, name, rep, f, flush=True)


def tu_run(name):
    from data import load as tload, inner_split
    from run_gtm import train_eval
    cfg0 = [r['cfg'] for r in map(json.loads, open('./results/gtm_eval.jsonl'))
            if r['dataset'] == name and r['model'] == 'GraphTM-thr6'][0]
    graphs, y, V, K, folds = tload(name)
    path = f'{OUT}/budget/{name}.jsonl'
    have = {(r['fold'], r['tag']) for r in load(path)}
    for f in range(10):
        trf, te = folds[f]
        tr, va = inner_split(trf, y, seed=f)
        for C in (40, 200):
            if (f, f'C{C}') in have:
                continue
            cfg = dict(cfg0, C=C, T=C // 2)
            t0 = time.time()
            b = train_eval(graphs, y, V, tr, va, te, cfg, 40, seed=f)
            append(path, dict(dataset=name, rep=0, fold=f, seed=f, tag=f'C{C}', cfg=cfg,
                              **b))
        print('budget', name, f, flush=True)


if __name__ == '__main__':
    stage = sys.argv[1]
    for t in sys.argv[2].split(','):
        if t in TU:
            assert stage == 'budget'
            tu_run(t)
        else:
            dna_run(t, stage)
