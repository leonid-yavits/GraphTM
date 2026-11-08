# Clean inference-throughput measurement (run on an otherwise idle machine, 1 thread).
# For each dataset: train GIN and the selected GraphTM on fold 1, then time inference over
# the test fold, both per graph (batch 1) and batched (whole test fold, best of 5 runs).
import sys, time, json, os
import numpy as np
import torch, numba
from torch_geometric.loader import DataLoader
sys.path.insert(0, './cpugtm'); sys.path.insert(0, './bench')
from data import load, inner_split
from gtm_encode import to_graphs
from cpu_tm import MultiClassGraphTsetlinMachineCPU as TM
import run_baselines as rb

torch.set_num_threads(1); numba.set_num_threads(1)
OUT = './results/timing.jsonl'


def best_of(fn, n=5):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return min(ts)


for name in sys.argv[1].split(','):
    graphs, y, V, K, folds = load(name)
    tr, va = inner_split(folds[0][0], y, seed=0); te = folds[0][1]
    # GIN
    data = rb.to_pyg(graphs, V)
    torch.manual_seed(0)
    model = rb.GIN(V, K); opt = torch.optim.Adam(model.parameters(), lr=0.01)
    ltr = DataLoader([data[i] for i in tr], batch_size=32, shuffle=True)
    for ep in range(30):
        model.train()
        for d in ltr:
            opt.zero_grad(); torch.nn.functional.cross_entropy(model(d), d.y).backward(); opt.step()
    model.eval()
    l1 = list(DataLoader([data[i] for i in te], batch_size=1))
    lb = list(DataLoader([data[i] for i in te], batch_size=len(te)))
    with torch.no_grad():
        t1 = best_of(lambda: [model(d) for d in l1], 3)
        tb = best_of(lambda: [model(d) for d in lb], 5)
    gin = dict(per_graph_ms=t1 / len(te) * 1e3, batched_us_per_graph=tb / len(te) * 1e6)
    # GraphTM (selected config)
    cfg = json.loads(os.popen(f'python3 ./bench/select_best.py {name}').read())
    gtr = to_graphs(graphs, tr, V, degree=cfg['deg']); gte = to_graphs(graphs, te, V, init_with=gtr)
    tm = TM(cfg['C'], cfg['T'], cfg['s'], depth=cfg['depth'], one_hot_encoding=True,
            max_included_literals=cfg['mil'], seed=0)
    tm.fit(gtr, y[tr], epochs=10, shuffle=True)
    tm.predict(gte)  # JIT warm-up
    tb_tm = best_of(lambda: tm.predict(gte), 5)
    # per-graph: score each graph separately
    subs = [to_graphs(graphs, [i], V, init_with=gtr) for i in te[:50]]
    t1_tm = best_of(lambda: [tm.predict(g) for g in subs], 3) / len(subs)
    gtm = dict(per_graph_ms=t1_tm * 1e3, batched_us_per_graph=tb_tm / len(te) * 1e6, cfg=cfg)
    rec = dict(dataset=name, GIN=gin, GraphTM=gtm)
    open(OUT, 'a').write(json.dumps(rec) + '\n')
    print(rec, flush=True)
