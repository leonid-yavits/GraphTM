# Train GraphTM (selected config) on E. coli promoters vs shuffled negatives, fold 1, and print the
# highest-weighted clauses for the promoter class as readable windows (included literals only).
import sys, json
import numpy as np
sys.path.insert(0, './cpugtm'); sys.path.insert(0, './bench')
from seq_gtm import encode, task, folds, inner_split, NB
from cpu_tm import MultiClassGraphTsetlinMachineCPU as TM

name = 'Ecoli-shuf'
seqs, y = task(name)
F5 = folds(y)
tr, va = inner_split(F5[0][0], y, seed=0); te = F5[0][1]
cfg = dict(C=500, T=250, s=10.0, depth=1, mil=16, w=3, pos=1, cap=0)
gtr = encode(seqs, tr, cfg['w'], cfg['pos']); gte = encode(seqs, te, cfg['w'], cfg['pos'], init_with=gtr)
tm = TM(cfg['C'], cfg['T'], cfg['s'], depth=1, one_hot_encoding=True, max_included_literals=16, seed=0)
best = (-1, None)
for ep in range(20):
    tm.fit(gtr, y[tr], epochs=1, shuffle=True)
acc = float(np.mean(tm.predict(gte) == y[te]))
inv = {v: k for k, v in gtr.symbol_id.items()}
H = gtr.hypervector_size
inc = np.unpackbits(np.ascontiguousarray(tm.ta_state[:, :, -1]).view(np.uint8), axis=1, bitorder='little')[:, :2 * H]
w = tm.clause_weights[1] - tm.clause_weights[0]   # promoter evidence
out = []
for c in np.argsort(-w)[:12]:
    pos_lits = [inv[i] for i in np.nonzero(inc[c, :H])[0]]
    neg_lits = [inv[i] for i in np.nonzero(inc[c, H:])[0]]
    win = ['.'] * (2 * cfg['w'] + 1); pb = []
    for l in pos_lits:
        if l.startswith('P'):
            pb.append(l)
        else:
            ch, o = l.split('@'); win[int(o) + cfg['w']] = ch
    out.append(dict(clause=int(c), weight=int(w[c]), window=''.join(win), pos_bins=pb,
                    negated=neg_lits[:6], n_neg=len(neg_lits)))
    print(out[-1])
print('test acc fold1', acc)
json.dump(dict(acc=acc, clauses=out), open('./results/ecoli_clauses.json', 'w'), indent=1)
