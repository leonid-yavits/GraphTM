# Graph FPTM on the AP (rebuilt Dec 2026): projected cost (tab_hw.tex), sensitivity (tab_sens_fptm.tex),
# functional simulation of the graded-vote mapping with search errors (tab_apsim.tex), and the
# accuracy-energy points of Graph FPTM, flat FPTM, and GraphTM with a selected clause budget for the
# Pareto analysis (fptm_hw.json). Uses the first-seed models stored by fptm_study.py (stage final).
import json, sys, math, glob, os, collections
import numpy as np
sys.path.insert(0, './bench'); sys.path.insert(0, './cpugtm')
import hw_model as H
from hw_eval import tu_stats, seq_stats, tu_in_bits
from fptm_results import final, TU, DNA, labels
from fptm_report import gtm_budget, gtm_ref, nfeat, LAB

R = './results'
M = './results/fptm_study/models'
ORDER = TU + DNA


def stats(t):
    return tu_stats(t) if t in TU else seq_stats(t)


def model(prefix, t, rep, f):
    z = np.load(f'{M}/{prefix}_{t}_{rep}_{f}.npz')
    return {k: z[k] for k in z.files}


def contra(z):
    """Contradictory literal pairs p (x and NOT x both included) per clause, shape (K, 2, C)."""
    return popcount64(z['incP'] & z['incN']).sum(axis=-1)


def searches(z):
    """Searches per model: a clause with c0 = min(n, L_F) and p contradictory pairs masks those p columns
    (each fails on every node) and runs max(c0 - p, 0) searches; an empty clause runs none."""
    n = z['ninc']; LF = int(z['LF']); p = contra(z)
    S = np.maximum(np.minimum(n, LF) - p, 0)
    S[n == 0] = 0
    return int(S.sum()), int((n == 0).sum())


def clause_stats(z):
    n = z['ninc']; LF = int(z['LF']); p = contra(z); ne = n > 0
    return dict(nonempty=int(ne.sum()), contra=int(((p > 0) & ne).sum()),
                dead=int(((p >= np.minimum(n, LF)) & ne).sum()), S_naive=int(np.minimum(n[ne], LF).sum()))


def ap_cost(t, z, N, flat=False):
    Nn, Ed, V, K = stats(t)
    Ni = 1 if flat else int(round(Nn))
    inb = tu_in_bits(int(round(Nn)), Ed, V) if t in TU else 2 * int(round(Nn))
    F = int(z['F']); C = int(z['C']); LF = int(z['LF']); thr = int(z['m']) > 0 and not flat
    S, n_empty = searches(z)
    bits = K * C * (2 * F + math.ceil(math.log2(LF + 1)))
    return H.fptm_ap(Ni, F, K, S, bits, thr, in_bits=inb), S, n_empty, bits


def evaluate(t):
    G = final(t); FL = final(t, flat=True)
    Nn, Ed, V, K = stats(t); Ni = int(round(Nn))
    rows = []
    for g in G:
        z = model('final', t, g['rep'], g['fold'])
        c, S, ne, bits = ap_cost(t, z, Ni)
        cs = clause_stats(z)
        Fz = int(z['F']); thr = int(z['m']) > 0
        dig = H.fptm_digital(Ni, Fz, K, cs['nonempty'], S, bits, thr,
                             in_bits=tu_in_bits(Ni, Ed, V) if t in TU else None)['total_pJ']
        rows.append(dict(pJ=c['total_pJ'], dig=dig, us=c['us_per_graph'], S=S, empty=ne, bits=bits, br=c['energy_pJ'],
                         nonempty=cs['nonempty'], contra=cs['contra'], dead=cs['dead'], S_naive=cs['S_naive'],
                         Ch=int(z['ninc'].size), acc=g['acc'], acc1=g['acc1']))
    fl = []
    for g in FL:
        z = model('flat_final', t, g['rep'], g['fold'])
        c, S, ne, bits = ap_cost(t, z, Ni, flat=True)
        fl.append(dict(pJ=c['total_pJ'], acc=g['acc'], acc1=g['acc1']))
    # GraphTM with the clause budget selected on validation, on the AP
    bud = gtm_budget(t); ref = gtm_ref(t)
    gc = []
    for k, b in bud.items():
        r = ref[k]['rec']; cfg = r['cfg']
        F = r['n_literals'] // 2
        wb = int(math.ceil(math.log2(r['max_abs_weight'] + 1))) + 1
        inb = tu_in_bits(Ni, Ed, V) if t in TU else None
        gc.append(H.graphtm_ap(Ni, Ed, F, b['C'], K, 1, 1 if t in TU else 2, 0, 0, wb, cfg.get('cap', 0) < 0,
                               in_bits=inb)['total_pJ'])
    br = {k: float(np.mean([r['br'][k] for r in rows])) for k in rows[0]['br']}
    tot = sum(br.values())
    return dict(task=t, N=Ni, nJ=float(np.mean([r['pJ'] for r in rows])) / 1e3,
                ns=float(np.mean([r['us'] for r in rows])) * 1e3, S=float(np.mean([r['S'] for r in rows])),
                S_per_clause=float(np.mean([r['S'] / max(r['nonempty'], 1) for r in rows])),
                empty=float(np.mean([r['empty'] for r in rows])),
                empty_frac=float(np.mean([r['empty'] / r['Ch'] for r in rows])),
                contra_frac=float(np.mean([r['contra'] / max(r['nonempty'], 1) for r in rows])),
                dead_frac=float(np.mean([r['dead'] / max(r['nonempty'], 1) for r in rows])),
                S_naive=float(np.mean([r['S_naive'] for r in rows])),
                acc1=float(np.mean([r['acc1'] for r in rows])), kbit=float(np.mean([r['bits'] for r in rows])) / 1e3,
                flat_nJ=float(np.mean([r['pJ'] for r in fl])) / 1e3 if fl else None,
                gtmC_nJ=float(np.mean(gc)) / 1e3 if gc else None,
                share={k: v / tot for k, v in br.items()}, acc=float(np.mean([r['acc'] for r in rows])),
                flat_acc=float(np.mean([r['acc'] for r in fl])) if fl else None,
                flat_acc1=float(np.mean([r['acc1'] for r in fl])) if fl else None,
                acc1_sd=float(np.std([r['acc1'] for r in rows])),
                flat_acc1_sd=float(np.std([r['acc1'] for r in fl])) if fl else None,
                dig_nJ=float(np.mean([r['dig'] for r in rows])) / 1e3,
                meas_share=float(np.mean([r['br']['clause search'] / r['pJ'] for r in rows])))


# ------------------------------------------------------------------ functional simulation
def key_mask(z, k, p, j):
    """CAM search key and care mask of clause (k, p, j): an included positive literal searches for 1, an
    included negated literal for 0; excluded and contradictory columns are masked. Returns (key, care, pairs)."""
    incP = z['incP'][k, p, j]; incN = z['incN'][k, p, j]
    both = incP & incN
    care = (incP | incN) & ~both
    key = incP & care
    return key, care, int(popcount64(both).sum())


def masked_distance(X, key, care):
    """Masked Hamming distance between the search key and every stored row (one row per node)."""
    d = np.zeros(X.shape[0], dtype=np.int64)
    for w in range(X.shape[1]):
        d += popcount64((X[:, w] ^ key[w]) & care[w])
    return d


def popcount64(a):
    a = a.astype(np.uint64)
    a = a - ((a >> np.uint64(1)) & np.uint64(0x5555555555555555))
    a = (a & np.uint64(0x3333333333333333)) + ((a >> np.uint64(2)) & np.uint64(0x3333333333333333))
    a = (a + (a >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((a * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)


def prepare(z, D, idx):
    """Per clause: the masked Hamming distance of every test row to its key (computed once), the number of
    searches c0 - p, k_j, sign, and class. Empty clauses are kept with distance None."""
    X, starts, cnts = D
    K = z['incP'].shape[0]; Ch = z['incP'].shape[2]; LF = int(z['LF']); m = int(z['m'])
    rows = np.concatenate([np.arange(starts[g], starts[g] + cnts[g]) for g in idx])
    gid = np.repeat(np.arange(len(idx)), cnts[idx])
    Xs = X[rows]; ng = cnts[idx]
    cl = []
    for k in range(K):
        for p in range(2):
            for j in range(Ch):
                kj = 1 if m == 0 else (1 << (j % m))
                n = int(z['ninc'][k, p, j])
                if n == 0:
                    cl.append((k, 1 if p == 0 else -1, kj, None, LF)); continue
                key, care, pairs = key_mask(z, k, p, j)
                c0 = min(n, LF) - pairs
                if c0 <= 0:
                    continue
                cl.append((k, 1 if p == 0 else -1, kj, masked_distance(Xs, key, care).astype(np.int16), c0))
    return dict(cl=cl, gid=gid, ng=ng, n=len(idx), K=K, LF=LF)


def simulate(P, eps=0.0, kind='tag', rng=None):
    """Class scores formed from search outcomes only. Clause j is a key and care mask over the stored node
    rows; with c0 = min(n, L_F) and p masked contradictory pairs it runs c0 - p searches at tolerance
    t = 0 .. c0 - p - 1; a row is tagged when its masked Hamming distance to the key is at most t; the graph
    vote is the number of searches whose readout fires (maximum: any tag of the graph; threshold: at least
    k_j tags). The class score is the sum of positive minus negative clause votes. Errors: 'tag' flips each
    row-level tag decision with probability eps; 'dist' shifts the sensed distance by +-1 with probability
    eps, drawn independently per search."""
    gid, ng, n = P['gid'], P['ng'], P['n']
    score = np.zeros((n, P['K']), dtype=np.int64)
    for k, sgn, kj, h, c0 in P['cl']:
        if h is None:
            score[:, k] += sgn * c0 * (ng >= kj); continue
        vote = np.zeros(n, dtype=np.int64)
        for tt in range(c0):
            if kind == 'dist' and eps > 0:
                d = rng.random(len(h)) < eps
                tag = (h + np.where(d, rng.choice([-1, 1], len(h)), 0)) <= tt
            else:
                tag = h <= tt
                if kind == 'tag' and eps > 0:
                    tag = tag ^ (rng.random(len(h)) < eps)
            cnt = np.bincount(gid, weights=tag, minlength=n)
            vote += (cnt >= kj)
        score[:, k] += sgn * vote
    return score


EPS = (0.0001, 0.001, 0.01, 0.05)


def apsim(t):
    """Functional simulation on every split (first-seed model of each split): exactness against the software
    class scores, and the accuracy change under random tag errors and distance (tolerance boundary) errors,
    one random draw per split; mean and standard deviation over the splits."""
    from fptm_study import data_for, all_splits
    from fptm_graph import GraphFPTM
    D, y, F, K, folds = data_for(t, False)
    per = collections.defaultdict(list); n_exact = 0; nodes = []
    sp = all_splits(t, y, folds)
    for i, (rep, f, seed, tr, va, te) in enumerate(sp):
        z = model('final', t, rep, f)
        tm = GraphFPTM(K, F, int(z['C']), int(z['T']), int(z['LF']), 2, m=int(z['m']))
        tm.incP[:] = z['incP']; tm.incN[:] = z['incN']; tm.ninc[:] = z['ninc']
        sw = tm.scores(D, te)
        P = prepare(z, D, te)
        sim = simulate(P)
        n_exact += bool(np.array_equal(sw, sim))
        base = 100 * np.mean(np.argmax(sim, 1) == y[te]); nodes.append(float(np.mean(D[2][te])))
        for kind in ('tag', 'dist'):
            for eps in (EPS if kind == 'tag' else EPS[1:]):
                rng = np.random.default_rng(1000 * i + int(eps * 1e4) + (7 if kind == 'dist' else 0))
                a = 100 * np.mean(np.argmax(simulate(P, eps, kind, rng), 1) == y[te])
                per[f'{kind}_{eps}'].append(float(a - base))
        print('apsim', t, rep, f, flush=True)
    out = dict(task=t, nodes=float(np.mean(nodes)), exact=n_exact, splits=len(sp))
    for k, v in per.items():
        out[k] = float(np.mean(v)); out[k + '_sd'] = float(np.std(v))
    return out


def sg(x):
    return '0.0' if abs(x) < 0.05 else (f'+{x:.1f}' if x > 0 else f'$-${-x:.1f}')


def main(do_sim=True):
    hw = {o['dataset']: o for o in json.load(open(f'{R}/hw_eval.json'))}
    res = {}
    for t in ORDER:
        if final(t) and final(t, flat=True):
            res[t] = evaluate(t)
    # ---- tab_hw
    L = [r'\begin{tabular}{lrrrrrrrrrrr}', r'\toprule',
         r'& & \multicolumn{4}{c}{Graph FPTM on AP} & \multicolumn{3}{c}{AP, nJ} & \multicolumn{3}{c}{Digital, int8 or linear} \\',
         r'\cmidrule(lr){3-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}',
         r'Task & $N$ & nJ & searches & ns & kbit & GraphTM & $C$ sel. & FPTM & GIN8/CNN8 & DeePr8 & Linear \\', r'\midrule']
    for t in ORDER:
        if t not in res:
            continue
        o = res[t]; h = hw[t]
        base = h['gin8_nJ'] if t in TU else h['cnn8_nJ']
        deep = f"{h['deep8_nJ']:.0f}" if h.get('deep8_nJ') else '--'
        bfmt = f'{base:.1f}'
        L.append(f"{LAB[t]} & {o['N']} & {o['nJ']:.2f} & {o['S']:.0f} & {o['ns']:.0f} & {o['kbit']:.1f} & {h['ap_nJ']:.2f} & "
                 f"{o['gtmC_nJ']:.2f} & {o['flat_nJ']:.2f} & {bfmt} & {deep} & {h['lin_nJ']:.2f} \\\\")
        if t == 'IMDBMULTI':
            L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{R}/tab_hw.tex', 'w').write('\n'.join(L))
    # ---- sensitivity
    sens = sensitivity(res, hw)
    # ---- functional simulation
    sim = {}
    if do_sim:
        for t in ORDER:
            if t in res:
                sim[t] = apsim(t); print('apsim', sim[t], flush=True)
        L = [r'\begin{tabular}{lccccccccc}', r'\toprule',
             r'& & & \multicolumn{4}{c}{Random tag errors} & \multicolumn{3}{c}{Distance errors} \\',
             r'\cmidrule(lr){4-7}\cmidrule(lr){8-10}',
             r'Task & Nodes & Exact & 0.01\% & 0.1\% & 1\% & 5\% & 0.1\% & 1\% & 5\% \\', r'\midrule']
        for t in ORDER:
            if t not in sim:
                continue
            s = sim[t]
            L.append(f"{LAB[t]} & {s['nodes']:.0f} & {s['exact']}/{s['splits']} & " +
                     ' & '.join(sg(s[f'tag_{e}']) for e in EPS) + ' & ' +
                     ' & '.join(sg(s[f'dist_{e}']) for e in EPS[1:]) + r' \\')
            if t == 'IMDBMULTI':
                L.append(r'\midrule')
        L += [r'\bottomrule', r'\end{tabular}']
        open(f'{R}/tab_apsim.tex', 'w').write('\n'.join(L))
    if not do_sim and os.path.exists(f'{R}/fptm_hw.json'):
        sim = json.load(open(f'{R}/fptm_hw.json')).get('apsim', {})
    json.dump(dict(cost=res, sens=sens, apsim=sim), open(f'{R}/fptm_hw.json', 'w'), indent=1)
    return res


def sensitivity(res, hw):
    """Ratio baseline/AP under: nominal; searches with tolerance > 0 at twice the energy; search x5; x10;
    CMOS constants halved; search x10 with CMOS halved."""
    import hw_eval
    CM = ('add8', 'mul8', 'addf', 'mulf', 'sram8k', 'sram32k', 'sram1m', 'e_wr')
    BASE = dict(H.E)
    cases = [('Nominal (0.2 fJ per bit per search)', 1, 1, False), ('Tolerance searches at twice the energy', 1, 1, True),
             ('Search energy $\\times 5$', 5, 1, False), ('Search energy $\\times 10$', 10, 1, False),
             ('CMOS constants halved', 1, 2, False), ('Search $\\times 10$, CMOS halved', 10, 2, False)]
    out = []
    for name, ec, cd, tol2 in cases:
        H.E.update(BASE)
        for k in CM:
            H.E[k] = BASE[k] / cd
        H.E['e_cmp'] = BASE['e_cmp'] * ec
        row = dict(case=name, tu=[], dna={})
        for t in res:
            Nn, Ed, V, K = stats(t); Ni = int(round(Nn))
            ap = []
            for g in final(t):
                z = model('final', t, g['rep'], g['fold'])
                c, S, ne, bits = ap_cost(t, z, Ni)
                pj = c['total_pJ']
                if tol2:   # searches at t > 0, sum over clauses of max(c0 - p - 1, 0), charged twice
                    n = z['ninc']; c = np.maximum(np.minimum(n, int(z['LF'])) - contra(z), 0); c[n == 0] = 0
                    pj += int(np.maximum(c - 1, 0).sum()) * Ni * int(z['F']) * H.E['e_cmp']
                ap.append(pj)
            apj = float(np.mean(ap))
            if t in TU:
                g8 = H.gin_mac(Ni, Ed, V, K, fp32=False, in_bits=tu_in_bits(Ni, Ed, V))['total_pJ']
                row['tu'].append(g8 / apj)
            else:
                from hw_eval import best_cnn
                row['dna'][t] = best_cnn(t, Ni)[1]['total_pJ'] / apj
        out.append(row)
    H.E.update(BASE)
    L = [r'\begin{tabular}{lcccccccc}', r'\toprule', r'& TU, GIN8/AP & \multicolumn{7}{c}{DNA, CNN8/AP} \\',
         r'\cmidrule(lr){2-2}\cmidrule(lr){3-9}',
         r'Case & range & Synth. & E.\,coli sh. & Mouse sh. & Human sh. & E.\,coli nat. & B.\,sub.\ nat. & Mouse nat. \\', r'\midrule']

    def f(x):
        return f'{x:.2f}' if x < 1 else (f'{x:.1f}' if x < 100 else f'{x:.0f}')
    for r in out:
        tu = f"{f(min(r['tu']))}--{f(max(r['tu']))}" if r['tu'] else '--'
        L.append(f"{r['case']} & {tu} & " + ' & '.join(f(r['dna'][t]) if t in r['dna'] else '--' for t in DNA) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{R}/tab_sens_fptm.tex', 'w').write('\n'.join(L))
    return out


if __name__ == '__main__':
    r = main(do_sim='nosim' not in sys.argv)
    for t, o in r.items():
        print(t, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items() if k != 'share'})
