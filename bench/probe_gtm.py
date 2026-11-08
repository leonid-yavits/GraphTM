# Quick probe: GraphTM accuracy/time on fold 1 of a dataset for a few configs.
import sys, time, itertools
import numpy as np
sys.path.insert(0, './cpugtm'); sys.path.insert(0, './bench')
from data import load, inner_split
from gtm_encode import to_graphs
from cpu_tm import MultiClassGraphTsetlinMachineCPU as TM

name = sys.argv[1]
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 20
graphs, y, V, K, folds = load(name)
tr, te = folds[0]
tr, va = inner_split(tr, y, seed=0)
DEG = int(sys.argv[4]) if len(sys.argv) > 4 else 0
gtr = to_graphs(graphs, tr, V, degree=DEG)
gva = to_graphs(graphs, va, V, init_with=gtr)
gte = to_graphs(graphs, te, V, init_with=gtr)
configs = [dict(C=c, T=t, s=s, depth=d, msg=m, mil=mil, cap=cap) for (c, t, s, d, m, mil, cap) in eval(sys.argv[3])]
for cfg in configs:
    tm = TM(cfg['C'], cfg['T'], cfg['s'], depth=cfg['depth'], one_hot_encoding=(cfg['msg'] == 'onehot'),
            message_size=256, message_bits=2, max_included_literals=cfg['mil'], readout_cap=cfg['cap'], seed=0)
    t0 = time.time(); best = (0, 0, 0)
    for ep in range(epochs):
        tm.fit(gtr, y[tr], epochs=1, shuffle=True)
        a_tr = np.mean(tm.predict(gtr) == y[tr]); a_va = np.mean(tm.predict(gva) == y[va])
        a_te = np.mean(tm.predict(gte) == y[te])
        if a_va > best[0]:
            best = (a_va, a_te, ep)
        print(f"{cfg} ep{ep:2d} tr {a_tr:.3f} va {a_va:.3f} te {a_te:.3f} t {time.time()-t0:.1f}s", flush=True)
    print('BEST', cfg, best, flush=True)
