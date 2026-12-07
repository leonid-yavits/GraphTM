# Worked example of a Graph FPTM decision (Supplementary Section S5): the correctly classified E. coli
# promoter with the median class-score margin in the first split with native negatives, first seed.
import json, sys, numpy as np
sys.path.insert(0, './bench'); sys.path.insert(0, './cpugtm')
from fptm_study import data_for, all_splits, OUT
from fptm_hw import hamming_parts
from interp_fptm import top_clauses, symbols, bits_of
from fptm_graph import GraphFPTM
from seqdata import task, CAP

t = 'Ecoli-native'
D, y, F, K, folds = data_for(t, False)
seqs, _ = task(t, max_per_class=CAP.get(t))
rep, f, seed, tr, va, te = all_splits(t, y, folds)[0]
z = dict(np.load(f'{OUT}/models/final_{t}_{rep}_{f}.npz'))
syms = symbols(t); LF = int(z['LF'])
tm = GraphFPTM(K, F, int(z['C']), int(z['T']), LF, 2, m=int(z['m']))
tm.incP[:] = z['incP']; tm.incN[:] = z['incN']; tm.ninc[:] = z['ninc']
sc = tm.scores(D, te); marg = sc[:, 1] - sc[:, 0]
ok = [i for i in range(len(te)) if y[te[i]] == 1 and marg[i] > 0]
i = sorted(ok, key=lambda i: marg[i])[len(ok) // 2]; g = te[i]
X, st, cnt = D
rows = X[st[g]:st[g] + cnt[g]]
top = top_clauses(z, D, y, tr, syms)
Ch = z['incP'].shape[2]
# map top clauses back to their indices
idx = []
for cl in top:
    for j in range(Ch):
        if z['ninc'][1, 0, j] > 0 and [syms[b] for b in bits_of(z['incP'][1, 0, j], F)] == cl['pos'] and \
                [syms[b] for b in bits_of(z['incN'][1, 0, j], F)] == cl['neg'] and j not in idx:
            idx.append(j); break
res = []
for j in idx:
    h = hamming_parts(z, rows, 1, 0, j); n = int(z['ninc'][1, 0, j])
    v = np.maximum(min(n, LF) - h, 0); best = int(np.argmax(v))
    pos_lits = set(bits_of(z['incP'][1, 0, j], F)); neg_lits = set(bits_of(z['incN'][1, 0, j], F))
    binlits = [b for b in pos_lits if syms[b].startswith('P')]
    bin_fail = any(not ((int(rows[best, b >> 6]) >> (b & 63)) & 1) for b in binlits)
    res.append(dict(j=j, vote=int(v[best]), n=n, failed=int(h[best]), pos=best - 60, bin_fail=bool(bin_fail),
                    contra=bool(pos_lits & neg_lits)))
voting = [r for r in res if r['vote'] > 0]
s = seqs[g]
print('margin', int(marg[i]), 'voting', len(voting), 'of', len(res))
print('votes', sorted(r['vote'] for r in voting), 'failed', sorted(r['failed'] for r in voting), 'n', min(r['n'] for r in voting), max(r['n'] for r in voting))
print('positions', sorted(r['pos'] for r in voting))
print('bin_fail', sum(r['bin_fail'] for r in voting), 'contra', sum(r['contra'] for r in voting))
print('seq -25..0', s[35:61], ' -12..-7:', s[48:54], ' -20..-15:', s[40:46])
json.dump(dict(margin=int(marg[i]), clauses=res, seq=s), open('./results/example_fptm.json', 'w'), indent=1)
