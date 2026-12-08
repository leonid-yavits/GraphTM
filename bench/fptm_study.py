# Full Graph FPTM study with the released implementation (fptm_graph.py), Dec 2026.
# Protocol (Supplementary Section S3 of the manuscript):
#   select  18 configurations per fold or split: C in {20, 100, 200} clauses per class, L_F in {1, 4, 16},
#           maximum (m = 0) or threshold (m = 6) readout, s = 2, L = 16, T = round(sqrt(C L_F)).
#           Each trains with the split seed for the base budget (40 epochs TU, 20 DNA); the epoch with the
#           best inner-validation accuracy is kept.
#   final   The configuration with the best inner-validation accuracy (ties: fewer clauses, smaller L_F,
#           maximum readout) is trained with three seeds (split seed, +100, +200) for the base budget
#           (FINAL_EPOCHS overrides it); the epoch with the best inner-validation accuracy is kept. The
#           split-seed run repeats the selection run and also stores the model.
#   ctrl    Matched control (all three seeds with CTRL_ALL_SEEDS=1) (selected C, T, readout, L_F = 1). The selected control (best of the
#           L_F = 1 configurations) and the readout controls are read from the selection logs.
#   flat    Flat FPTM: one node per graph (TU: thermometer code of each node-label count and of the degree
#           histogram, thresholds 1, 2, 4, 8, 16; DNA: one-hot sequence). Grid C x L_F, m = 0, selection
#           as above, final with three seeds.
# Optional class rebalancing (rebal_test.py): REBAL = {task: alpha}.
# Usage: fptm_study.py <stage> <task[,task...]>
# Records: results/fptm_study/<stage>/<task>.jsonl, models in results/fptm_study/models/
import sys, os, json, time, itertools
import numpy as np
sys.path.insert(0, './bench'); sys.path.insert(0, './cpugtm')
from fptm_graph import GraphFPTM, pack
from fptm_epochs import dna_data, tu_data, TU

OUT = './results/fptm_study'
FINAL_EPOCHS = int(os.environ.get('FINAL_EPOCHS', '0'))   # 0: the base budget of the task
REBAL = json.loads(os.environ.get('REBAL', '{}'))
GRID = [dict(C=C, LF=LF, m=m) for C, LF, m in itertools.product((20, 100, 200), (1, 4, 16), (0, 6))]
FLAT_GRID = [dict(C=C, LF=LF, m=0) for C, LF in itertools.product((20, 100, 200), (1, 4, 16))]
SEEDS = (0, 100, 200)


def tagof(c):
    return f"C{c['C']}-L{c['LF']}-m{c['m']}"


def base_epochs(name):
    return 40 if name in TU else 20


def flat_data(name):
    if name in TU:
        from data import load
        graphs, y, V, K, folds = load(name)
        th = (1, 2, 4, 8, 16)
        maxdeg = max(len(a) for gr in graphs for a in gr['adj'])
        nd = min(maxdeg, 20) + 1
        F = (V + nd) * len(th)
        B = np.zeros((len(graphs), F), dtype=bool)
        for g, gr in enumerate(graphs):
            cnt = np.bincount(np.asarray(gr['tags']), minlength=V)
            deg = np.bincount(np.minimum([len(a) for a in gr['adj']], nd - 1), minlength=nd)
            h = np.concatenate([cnt, deg])
            for t, v in enumerate(th):
                B[g, t::len(th)] = h >= v
        D = (pack(B), np.arange(len(graphs), dtype=np.int64), np.ones(len(graphs), dtype=np.int64))
        return D, np.asarray(y, np.int64), F, K, folds
    from seqdata import task, CAP
    seqs, y = task(name, max_per_class=CAP.get(name))
    L = len(seqs[0]); F = 4 * L
    B = np.zeros((len(seqs), F), dtype=bool)
    for g, s in enumerate(seqs):
        for j, c in enumerate(s):
            if c in 'ACGT':
                B[g, 4 * j + 'ACGT'.index(c)] = True
    D = (pack(B), np.arange(len(seqs), dtype=np.int64), np.ones(len(seqs), dtype=np.int64))
    return D, np.asarray(y, np.int64), F, 2, None


def all_splits(name, y, folds):
    """[(rep, fold, seed, tr, va, te)]: TU 10 folds; DNA 3 x 5 repeated cross-validation."""
    out = []
    if name in TU:
        from data import inner_split
        for f in range(10):
            trf, te = folds[f]
            tr, va = inner_split(trf, y, seed=f)
            out.append((0, f, f, tr, va, te))
    else:
        from motif_rcv import splits, inner
        for rep in range(3):
            sp, g = splits(name.split('@')[0], y, rep)
            for f in range(5):
                trf, te = sp[f]
                seed = 1000 * rep + f
                tr, va = inner(trf, y, g, seed)
                out.append((rep, f, seed, tr, va, te))
    return out


def class_weight(y, tr, alpha):
    K = int(y.max()) + 1
    cnt = np.bincount(y[tr], minlength=K)
    w = np.zeros(K)
    for rank, k in enumerate(np.argsort(-cnt, kind='stable')):
        w[k] = (rank + 1) ** alpha
    return w


def train(D, y, K, F, cfg, seed, tr, va, te, epochs, alpha=0.0, keep_model=False):
    T = int(round(np.sqrt(cfg['C'] * cfg['LF'])))
    tm = GraphFPTM(K, F, cfg['C'], T, cfg['LF'], 2, m=cfg['m'], L=16, seed=seed)
    w = class_weight(y, tr, alpha) if alpha else None
    val, test, best = [], [], None
    for ep in range(epochs):
        tm.fit_epoch(D, y, tr, class_weight=w)
        a_va = float(np.mean(tm.predict(D, va) == y[va]))
        sc = tm.scores(D, te)
        a_te = float(np.mean(np.argmax(sc, axis=1) == y[te]))
        val.append(a_va); test.append(a_te)
        if best is None or a_va > best['val']:
            st = tm.stats()
            best = dict(val=a_va, epoch=ep, test=a_te, score=sc.tolist(), **st)
            if keep_model:
                best['_model'] = (tm.incP.copy(), tm.incN.copy(), tm.ninc.copy())
    return dict(T=T, val_curve=val, test_curve=test, **best)


def append(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a') as fh:
        fh.write(json.dumps(rec) + '\n')


def load(path):
    return list(map(json.loads, open(path))) if os.path.exists(path) else []


def pick(cands):
    """Best inner-validation accuracy; ties: fewer clauses, smaller L_F, maximum readout."""
    return max(cands, key=lambda r: (r['val'], -r['cfg']['C'], -r['cfg']['LF'], -r['cfg']['m']))


def data_for(name, flat):
    if flat:
        return flat_data(name)
    if name in TU:
        return tu_data(name)
    D, y, F, K = dna_data(name)
    return D, y, F, K, None


def run(stage, name):
    flat = stage.startswith('flat')
    D, y, F, K, folds = data_for(name, flat)
    sp = all_splits(name, y, folds)
    if os.environ.get('SPLIT_MOD'):        # 'k/n': this process handles every n-th split, from k
        k, n = map(int, os.environ['SPLIT_MOD'].split('/'))
        sp = sp[k::n]
    alpha = float(REBAL.get(name, 0.0))
    E0 = base_epochs(name)
    EF = FINAL_EPOCHS or E0
    sel_stage = 'flat_select' if flat else 'select'
    grid = FLAT_GRID if flat else GRID
    if stage in ('select', 'flat_select'):
        path = f'{OUT}/{stage}/{name}.jsonl'
        have = {(r['rep'], r['fold'], r['tag']) for r in load(path)}
        for rep, f, seed, tr, va, te in sp:
            for cfg in grid:
                if (rep, f, tagof(cfg)) in have:
                    continue
                t0 = time.time()
                r = train(D, y, K, F, cfg, seed, tr, va, te, E0, alpha)
                append(path, dict(dataset=name, rep=rep, fold=f, seed=seed, tag=tagof(cfg), cfg=cfg, alpha=alpha,
                                  epochs=E0, train_time_s=time.time() - t0, **r))
            print(stage, name, rep, f, flush=True)
        return
    sel = {}
    for r in load(f'{OUT}/{sel_stage}/{name}.jsonl'):
        sel.setdefault((r['rep'], r['fold']), []).append(r)
    if stage in ('final', 'flat_final'):
        path = f'{OUT}/{stage}/{name}.jsonl'
        have = {(r['rep'], r['fold'], r['seed_offset']) for r in load(path)}
        for rep, f, seed, tr, va, te in sp:
            c = sel[(rep, f)]
            assert len(c) == len(grid), (name, rep, f, len(c))
            cfg = pick(c)['cfg']
            for off in SEEDS:
                if (rep, f, off) in have:
                    continue
                t0 = time.time()
                r = train(D, y, K, F, cfg, seed + off, tr, va, te, EF, alpha, keep_model=(off == 0))
                mod = r.pop('_model', None)
                if mod is not None:
                    mp = f'{OUT}/models/{stage}_{name}_{rep}_{f}.npz'
                    os.makedirs(os.path.dirname(mp), exist_ok=True)
                    np.savez_compressed(mp, incP=mod[0], incN=mod[1], ninc=mod[2], F=F, K=K, T=r['T'], **cfg)
                append(path, dict(dataset=name, rep=rep, fold=f, seed=seed + off, seed_offset=off, tag=tagof(cfg),
                                  cfg=cfg, alpha=alpha, epochs=EF, te=te.tolist(),
                                  train_time_s=time.time() - t0, **r))
            print(stage, name, rep, f, tagof(cfg), flush=True)
        return
    if stage == 'perm':
        # Permuted-label control of the interpretability study: the selected configuration, first seed,
        # trained on randomly permuted training and validation labels; the model is stored.
        path = f'{OUT}/perm/{name}.jsonl'
        have = {(r['rep'], r['fold']) for r in load(path)}
        for rep, f, seed, tr, va, te in sp:
            if (rep, f) in have:
                continue
            cfg = pick(sel[(rep, f)])['cfg']
            rng = np.random.default_rng(10000 + seed)
            yp = y.copy(); trva = np.concatenate([tr, va]); yp[trva] = rng.permutation(y[trva])
            t0 = time.time()
            r = train(D, yp, K, F, cfg, seed, tr, va, te, EF, alpha, keep_model=True)
            mod = r.pop('_model')
            mp = f'{OUT}/models/perm_{name}_{rep}_{f}.npz'
            os.makedirs(os.path.dirname(mp), exist_ok=True)
            np.savez_compressed(mp, incP=mod[0], incN=mod[1], ninc=mod[2], F=F, K=K, T=r['T'], yperm=yp, **cfg)
            r.pop('score', None)
            append(path, dict(dataset=name, rep=rep, fold=f, seed=seed, tag=tagof(cfg), cfg=cfg, alpha=alpha,
                              epochs=EF, train_time_s=time.time() - t0, **r))
            print(stage, name, rep, f, flush=True)
        return
    if stage == 'ctrl':
        path = f'{OUT}/ctrl/{name}.jsonl'
        have = {(r['rep'], r['fold'], r['control'], r.get('seed_offset', 0)) for r in load(path)}
        offs = SEEDS if os.environ.get('CTRL_ALL_SEEDS') else (0,)
        for rep, f, seed, tr, va, te in sp:
            c = sel[(rep, f)]
            s = pick(c)['cfg']
            Ts = int(round(np.sqrt(s['C'] * s['LF'])))
            jobs = {'matched': dict(C=s['C'], LF=1, m=s['m'], T=Ts)}
            if os.environ.get('CTRL_SEL_L1'):
                jobs['selected_L1'] = pick([r for r in c if r['cfg']['LF'] == 1])['cfg']
            if EF != E0:
                jobs.update({'selected_L1': pick([r for r in c if r['cfg']['LF'] == 1])['cfg'],
                             'readout_max': pick([r for r in c if r['cfg']['m'] == 0])['cfg'],
                             'readout_thr': pick([r for r in c if r['cfg']['m'] == 6])['cfg']})
            for ctl, cfg in jobs.items():
              for off in (offs if ctl in ('matched', 'selected_L1') else (0,)):
                if (rep, f, ctl, off) in have:
                    continue
                t0 = time.time()
                if ctl == 'matched':
                    tm_cfg = dict(C=cfg['C'], LF=1, m=cfg['m'])
                    r = train_fixed_T(D, y, K, F, tm_cfg, cfg['T'], seed + off, tr, va, te, EF, alpha)
                else:
                    r = train(D, y, K, F, cfg, seed + off, tr, va, te, EF, alpha)
                append(path, dict(dataset=name, rep=rep, fold=f, seed=seed + off, seed_offset=off, control=ctl,
                                  cfg=cfg, alpha=alpha, epochs=EF, train_time_s=time.time() - t0, **r))
            print(stage, name, rep, f, flush=True)


def train_fixed_T(D, y, K, F, cfg, T, seed, tr, va, te, epochs, alpha=0.0):
    tm = GraphFPTM(K, F, cfg['C'], T, cfg['LF'], 2, m=cfg['m'], L=16, seed=seed)
    w = class_weight(y, tr, alpha) if alpha else None
    val, test, best = [], [], None
    for ep in range(epochs):
        tm.fit_epoch(D, y, tr, class_weight=w)
        a_va = float(np.mean(tm.predict(D, va) == y[va]))
        sc = tm.scores(D, te)
        a_te = float(np.mean(np.argmax(sc, axis=1) == y[te]))
        val.append(a_va); test.append(a_te)
        if best is None or a_va > best['val']:
            best = dict(val=a_va, epoch=ep, test=a_te, score=sc.tolist(), **tm.stats())
    return dict(T=T, val_curve=val, test_curve=test, **best)


if __name__ == '__main__':
    for t in sys.argv[2].split(','):
        run(sys.argv[1], t)
