# GraphTM runs that accompany the Graph FPTM study (rebuilt Dec 2026).
#   seeds   DNA tasks: the per-split selected GraphTM configuration (nested_sel.py) retrained with the split
#           seed + 100 and + 200 (20 epochs), so that GraphTM and Graph FPTM both average three seeds.
#   ts      Margin and specificity grid T/C in {1/4, 1/2, 1} x s in {2, 5, 10} at the selected configuration
#           (C = 500, selected window and readout), first seed; T = C/2, s = 10 is the main run. Selected on
#           validation inside each split (tuning-effort control, Dec 2026 revision).
#   tsx     Extension of the ts grid beyond its corner: (T = 2C, s = 2) and (T = C, s = 1.5).
#   tsseeds Seeds +100 and +200 of the configuration selected on validation over the 11 settings.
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
    path = f'{OUT}/{"ts" if stage == "tsx" else stage}/{name}.jsonl'
    have = {(r['rep'], r['fold'], r['tag']) for r in load(path)}
    for rep in range(3):
        sp, g = splits(name, y, rep)
        for f in range(5):
            trf, te = sp[f]
            seed = 1000 * rep + f
            tr, va = inner(trf, y, g, seed)
            base = sel[(rep, f)]['cfg']
            if stage == 'seeds':
                jobs = [(f's{o}', dict(base), seed + o) for o in (100, 200)]
            elif stage == 'ts':
                jobs = [(f'T{a}s{sv}', dict(base, T=int(base['C'] * a / 4), s=float(sv)), seed)
                        for a in (1, 2, 4) for sv in (2, 5, 10) if not (a == 2 and sv == 10)]
            elif stage == 'tsx':      # extension beyond the corner T = C, s = 2 of the first grid
                jobs = [('T8s2', dict(base, T=2 * base['C'], s=2.0), seed),
                        ('T4s1.5', dict(base, T=base['C'], s=1.5), seed)]
            else:
                jobs = [(f'C{C}', dict(base, C=C, T=C // 2), seed) for C in (40, 200)]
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


def ts_choice(name):
    """{(rep, fold): (tag, cfg)} of the T and s grid selected on validation; the main configuration
    (T = C/2, s = 10) wins ties. Requires the complete 'ts' stage."""
    sys.path.insert(0, './bench')
    from fptm_report import gtm_ref
    base = gtm_ref(name)
    alt = {}
    for r in load(f'{OUT}/ts/{name}.jsonl'):
        alt.setdefault((r['rep'], r['fold']), {})[r['tag']] = r
    out = {}
    for k, b in base.items():
        a = alt.get(k, {})
        assert len(a) == 10, (name, k, len(a))
        best = max([(b['val'], 1, 'T2s10', None)] + [(r['val'], 0, t, r['cfg']) for t, r in a.items()])
        out[k] = (best[2], best[3])
    return out


def tsseeds(name):
    """Seeds +100 and +200 of the configuration selected by ts_choice (the main configuration already
    has them)."""
    ch = ts_choice(name)
    path = f'{OUT}/tsseeds/{name}.jsonl'
    have = {(r['rep'], r['fold'], r['tag']) for r in load(path)}
    if name in TU:
        from data import load as tload, inner_split
        from run_gtm import train_eval
        graphs, y, V, K, folds = tload(name)
        for f in range(10):
            tag, cfg = ch[(0, f)]
            if cfg is None:
                continue
            trf, te = folds[f]; tr, va = inner_split(trf, y, seed=f)
            for o in (100, 200):
                if (0, f, f'{tag}_s{o}') in have:
                    continue
                b = train_eval(graphs, y, V, tr, va, te, cfg, 40, seed=f + o)
                append(path, dict(dataset=name, rep=0, fold=f, seed=f + o, tag=f'{tag}_s{o}', cfg=cfg, **b))
            print('tsseeds', name, f, flush=True)
        return
    from seqdata import task, CAP
    from motif_rcv import splits, inner, run_gtm
    seqs, y = task(name, max_per_class=CAP.get(name)); y = np.asarray(y)
    for rep in range(3):
        sp, g = splits(name, y, rep)
        for f in range(5):
            tag, cfg = ch[(rep, f)]
            if cfg is None:
                continue
            trf, te = sp[f]; seed = 1000 * rep + f
            tr, va = inner(trf, y, g, seed)
            for o in (100, 200):
                if (rep, f, f'{tag}_s{o}') in have:
                    continue
                t0 = time.time()
                b = run_gtm(seqs, y, tr, va, te, cfg, seed + o)
                sc = np.asarray(b.pop('score'), float)
                append(path, dict(dataset=name, rep=rep, fold=f, seed=seed + o, tag=f'{tag}_s{o}', cfg=cfg,
                                  te=te.tolist(), test=float(np.mean((sc > 0).astype(int) == y[te])),
                                  train_time_s=time.time() - t0, **b))
            print('tsseeds', name, rep, f, flush=True)


def tu_run(name, stage='budget'):
    from data import load as tload, inner_split
    from run_gtm import train_eval
    cfg0 = [r['cfg'] for r in map(json.loads, open('./results/gtm_eval.jsonl'))
            if r['dataset'] == name and r['model'] == 'GraphTM-thr6'][0]
    graphs, y, V, K, folds = tload(name)
    path = f'{OUT}/{"ts" if stage == "tsx" else stage}/{name}.jsonl'
    have = {(r['fold'], r['tag']) for r in load(path)}
    if stage == 'ts':
        grid = [(f'T{a}s{sv}', dict(cfg0, T=int(cfg0['C'] * a / 4), s=float(sv)))
                for a in (1, 2, 4) for sv in (2, 5, 10) if not (a == 2 and sv == 10)]
    elif stage == 'tsx':
        grid = [('T8s2', dict(cfg0, T=2 * cfg0['C'], s=2.0)), ('T4s1.5', dict(cfg0, T=cfg0['C'], s=1.5))]
    else:
        grid = [(f'C{C}', dict(cfg0, C=C, T=C // 2)) for C in (40, 200)]
    for f in range(10):
        trf, te = folds[f]
        tr, va = inner_split(trf, y, seed=f)
        for tag, cfg in grid:
            if (f, tag) in have:
                continue
            t0 = time.time()
            b = train_eval(graphs, y, V, tr, va, te, cfg, 40, seed=f)
            append(path, dict(dataset=name, rep=0, fold=f, seed=f, tag=tag, cfg=cfg, **b))
        print(stage, name, f, flush=True)


if __name__ == '__main__':
    stage = sys.argv[1]
    for t in sys.argv[2].split(','):
        if stage == 'tsseeds':
            tsseeds(t); continue
        if t in TU:
            assert stage in ('budget', 'ts', 'tsx')
            tu_run(t, stage)
        else:
            dna_run(t, stage)
