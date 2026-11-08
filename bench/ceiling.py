# Upper bound on training accuracy for any classifier that only sees the SET (existence)
# vs the MULTISET (counts) of Weisfeiler-Lehman node colours after h refinement rounds.
# GraphTM with the published existential readout and depth d sees at most set-type
# information of a (d-1)-hop neighbourhood, so the 'set' column bounds what it can fit.
import sys, numpy as np
from collections import Counter, defaultdict
sys.path.insert(0, './bench')
from data import load

def wl_colours(graphs, h):
    cols = [list(g['tags']) for g in graphs]
    out = [cols]
    for _ in range(h):
        table, new = {}, []
        for g, c in zip(graphs, cols):
            nc = []
            for u in range(len(c)):
                # set semantics of neighbour colours (existence), as messages are OR-bundled
                key = (c[u], tuple(sorted(set(c[v] for v in g['adj'][u]))))
                nc.append(table.setdefault(key, len(table)))
            new.append(nc)
        cols = new; out.append(cols)
    return out

def bound(keys, y):
    groups = defaultdict(list)
    for k, l in zip(keys, y): groups[k].append(l)
    return sum(max(Counter(v).values()) for v in groups.values()) / len(y), len(groups)

for name in sys.argv[1:]:
    graphs, y, V, K, folds = load(name)
    maj = np.bincount(y).max() / len(y)
    W = wl_colours(graphs, 4)
    row = [f'{name:10s} maj {maj:.3f}']
    for h in range(5):
        sk = [frozenset(c) for c in W[h]]
        mk = [tuple(sorted(Counter(c).items())) for c in W[h]]
        bs, ns = bound(sk, y); bm, nm = bound(mk, y)
        row.append(f'h{h}: set {bs:.3f}({ns}) mset {bm:.3f}({nm})')
    print(' | '.join(row), flush=True)
