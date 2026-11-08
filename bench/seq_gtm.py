# GraphTM on the DNA motif tasks. A sequence becomes a path graph: one node per position,
# 'Left'/'Right' edge types (as in the GraphTM sequence demo). Node symbols: the nucleotide at
# each offset of a window [-w, w] around the node ('A@-2', ...) and, optionally, a coarse
# position bin ('P3'). One-hot symbol and message encoding.
# Stage 'select': grid on the inner validation split of fold 1. Stage 'eval': 5-fold CV.
import sys, os, json, time, itertools
import numpy as np
import numba
sys.path.insert(0, './cpugtm'); sys.path.insert(0, './bench')
from graphs_cpu import Graphs
from cpu_tm import MultiClassGraphTsetlinMachineCPU as TM
from seqdata import task, folds, CAP
from data import inner_split

numba.set_num_threads(1)
OUT = './results'
NB = 10  # position bins


def encode(seqs, idx, w, pos, init_with=None):
    sub = [seqs[i] for i in idx]
    if init_with is None:
        syms = [f'{c}@{o}' for c in 'ACGT' for o in range(-w, w + 1)] + [f'P{b}' for b in range(NB)]
        g = Graphs(len(sub), symbols=syms, one_hot_encoding=True)
    else:
        g = Graphs(len(sub), init_with=init_with)
    for i, s in enumerate(sub):
        g.set_number_of_graph_nodes(i, len(s))
    g.prepare_node_configuration()
    for i, s in enumerate(sub):
        L = len(s)
        for j in range(L):
            g.add_graph_node(i, j, (j > 0) + (j < L - 1))
    g.prepare_edge_configuration()
    for i, s in enumerate(sub):
        L = len(s)
        for j in range(L):
            if j > 0:
                g.add_graph_node_edge(i, j, j - 1, 'Left')
            if j < L - 1:
                g.add_graph_node_edge(i, j, j + 1, 'Right')
            for o in range(-w, w + 1):
                if 0 <= j + o < L:
                    g.add_graph_node_property(i, j, f'{s[j + o]}@{o}')
            if pos:
                g.add_graph_node_property(i, j, f'P{min(NB - 1, j * NB // L)}')
    g.encode()
    return g


def train_eval(seqs, y, tr, va, te, cfg, epochs, seed):
    gtr = encode(seqs, tr, cfg['w'], cfg['pos'])
    gva = encode(seqs, va, cfg['w'], cfg['pos'], init_with=gtr)
    gte = encode(seqs, te, cfg['w'], cfg['pos'], init_with=gtr) if te is not None else None
    tm = TM(cfg['C'], cfg['T'], cfg['s'], depth=cfg['depth'], one_hot_encoding=True,
            max_included_literals=cfg['mil'], readout_cap=cfg['cap'], seed=seed)
    best = dict(val=-1); tt = 0.0
    for ep in range(epochs):
        t0 = time.time(); tm.fit(gtr, y[tr], epochs=1, shuffle=True); tt += time.time() - t0
        a = float(np.mean(tm.predict(gva) == y[va]))
        if a > best['val']:
            best = dict(val=a, epoch=ep)
            if gte is not None:
                best['test'] = float(np.mean(tm.predict(gte) == y[te]))
                best['model_bits_dense'] = int(tm.model_bits())
                inc = tm.include_counts()
                best['included_literals'] = int(sum(int(x.sum()) for x in inc))
                best['included_per_layer'] = [int(x.sum()) for x in inc]
                best['n_literals'] = int(tm.n_literals); best['n_msg_literals'] = int(tm.n_msg_literals)
                best['max_abs_weight'] = int(np.abs(tm.clause_weights).max())
                best['n_nodes'] = int(len(seqs[0]))
    best['train_time_s'] = tt
    return best


def grid(name, cap):
    pos_opts = [0] if name == 'Synth-spacing' else [1]
    wd = [(3, 1), (6, 1), (11, 1), (3, 2), (6, 2)]
    return [dict(C=500, T=250, s=10.0, depth=d, mil=16, w=w, pos=p, cap=cap)
            for (w, d), p in itertools.product(wd, pos_opts)]


def logged(fn):
    return [json.loads(l) for l in open(f'{OUT}/{fn}')] if os.path.exists(f'{OUT}/{fn}') else []


if __name__ == '__main__':
    name, stage, cap = sys.argv[1], sys.argv[2], int(sys.argv[3])
    tag = 'GraphTM-thr' if cap < 0 else 'GraphTM'
    seqs, y = task(name, max_per_class=CAP.get(name))
    F5 = folds(y)
    if stage == 'select':
        done = {json.dumps(r['cfg'], sort_keys=True) for r in logged('seq_gtm_select.jsonl') if r['dataset'] == name}
        tr, va = inner_split(F5[0][0], y, seed=0)
        for cfg in grid(name, cap):
            if json.dumps(cfg, sort_keys=True) in done:
                continue
            r = train_eval(seqs, y, tr, va, None, cfg, 12, seed=0)
            with open(f'{OUT}/seq_gtm_select.jsonl', 'a') as f:
                f.write(json.dumps(dict(dataset=name, model=tag, cfg=cfg, **r)) + '\n')
            print(name, tag, cfg, round(r['val'], 3), f"{r['train_time_s']:.0f}s", flush=True)
    else:
        cands = [r for r in logged('seq_gtm_select.jsonl') if r['dataset'] == name and r['model'] == tag]
        # best validation; ties toward lower depth, then smaller window
        cfg = sorted(cands, key=lambda r: (-r['val'], r['cfg']['depth'], r['cfg']['w']))[0]['cfg']
        if len(sys.argv) > 4:  # forced override, e.g. depth ablation
            cfg = dict(cfg, **json.loads(sys.argv[4])); tag = sys.argv[5]
        done = {r['fold'] for r in logged('seq_gtm_eval.jsonl') if r['dataset'] == name and r['model'] == tag}
        for f, (trf, te) in enumerate(F5):
            if f in done:
                continue
            tr, va = inner_split(trf, y, seed=f)
            r = train_eval(seqs, y, tr, va, te, cfg, 20, seed=f)
            with open(f'{OUT}/seq_gtm_eval.jsonl', 'a') as fh:
                fh.write(json.dumps(dict(dataset=name, model=tag, fold=f, cfg=cfg, **r)) + '\n')
            print(name, tag, f, round(r['val'], 3), round(r['test'], 3), flush=True)
