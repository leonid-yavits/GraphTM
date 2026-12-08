# Interpretability of Graph FPTM and GraphTM on E. coli promoters (revision of Dec 2026).
# Faithful clause rendering: per window offset o, a clause with positive letters P_o and negated letters N_o
# fails |P_o| - [x in P_o] + [x in N_o] literals when the sequence has letter x there (one-hot coding).
# The allowed set A_o is the set of letters with the fewest failures; the minimum is a fixed failure count.
# The position bins are rendered the same way. A clause with c0 = min(n, L_F) (GraphTM: c0 = 1) and fixed
# failures >= c0 never votes ("dead"). An offset is informative if |A_o| <= 2 (one letter or an IUPAC pair).
# Matching (lenient k = 3, strict k = 4): the clause is positional (at most 3 allowed bins), some anchor in an
# allowed bin aligns the window to the hexamer so that every constrained offset inside it allows the
# consensus letter, and at least k informative offsets fall inside it. Decoys: the 19 other arrangements of
# the letters of the consensus. Top clauses for BOTH models: the 20 non-empty promoter clauses with the
# largest difference between their mean graph vote on the training promoters and on the training negatives
# (Graph FPTM: positive clauses of the promoter class; GraphTM: clauses with a positive promoter weight,
# retrained with the stored seed and configuration of the selected model). Split-level bootstrap intervals.
# Writes results/interp_fptm.json, tab_interp.tex, fig_profile.{png,pdf}, fig_profile_gtm.{png,pdf}.
import re, json, sys, os, itertools, collections
import numpy as np
sys.path.insert(0, './bench'); sys.path.insert(0, './cpugtm')
import interp_eval as IE
from interp_fptm import symbols, bits_of, profile_fig
from fptm_graph import clause_votes
from fptm_study import data_for, all_splits, OUT
from fptm_results import final

R = './results'
TASKS = ('Ecoli-shuf', 'Ecoli-native')
L, OFF, NB = IE.L, IE.OFF, IE.NB
MAXBINS = 3


# ------------------------------------------------------------------ rendering and matching
def render(pos, neg, c0):
    P, N = collections.defaultdict(set), collections.defaultdict(set); PB, NBs = set(), set()
    for s in pos:
        if s.startswith('P'):
            PB.add(int(s[1:]))
        else:
            ch, o = s.split('@'); P[int(o)].add(ch)
    for s in neg:
        if s.startswith('P'):
            NBs.add(int(s[1:]))
        else:
            ch, o = s.split('@'); N[int(o)].add(ch)
    win, fixed = {}, 0
    for o in set(P) | set(N):
        cost = {x: len(P[o]) - (x in P[o]) + (x in N[o]) for x in 'ACGT'}
        m = min(cost.values()); fixed += m
        A = frozenset(x for x in 'ACGT' if cost[x] == m)
        if len(A) < 4:
            win[o] = A
    cb = {b: len(PB) - (b in PB) + (b in NBs) for b in range(NB)}
    mb = min(cb.values()); fixed += mb
    bins = frozenset(b for b in range(NB) if cb[b] == mb)
    return dict(win=win, bins=bins, fixed=fixed, dead=fixed >= c0, c0=c0,
                contra=sum(len(P[o] & N[o]) for o in P) + len(PB & NBs),
                multi=any(len(P[o]) > 1 for o in P))


def informative(rc):
    return sum(1 for A in rc['win'].values() if len(A) <= 2)


def match(rc, box, kmin, win=None):
    if rc['dead'] or len(rc['bins']) > MAXBINS:
        return False
    win = rc['win'] if win is None else win
    cons, start = IE.BOXES[box] if isinstance(box, str) else box
    for b in rc['bins']:
        lo, hi = IE.bin_range(b)
        if hi < start - 4 or lo > start + 5 + 4:
            continue
        for anchor in range(lo, hi + 1):
            ok, inside = True, 0
            for o, A in win.items():
                p = anchor + o - start
                if 0 <= p < 6:
                    if cons[p] not in A:
                        ok = False; break
                    inside += len(A) <= 2
            if ok and inside >= kmin:
                return True
    return False


def profile(cls):
    fp = np.zeros((4, L))
    for cl in cls:
        rc = cl['rc']
        if rc['dead'] or len(rc['bins']) > MAXBINS or cl['score'] <= 0:
            continue
        for b in rc['bins']:
            lo, hi = IE.bin_range(b); span = (hi - lo + 1) * len(rc['bins'])
            for anchor in range(lo, hi + 1):
                for o, A in rc['win'].items():
                    if len(A) > 2:
                        continue
                    q = anchor + o - OFF
                    if 0 <= q < L:
                        for ch in A:
                            fp['ACGT'.index(ch), q] += cl['score'] / span / len(A)
    return fp


# ------------------------------------------------------------------ top clauses of both models
def fptm_top(t, perm=False, top=20):
    D, y, F, K, folds = data_for(t, False)
    syms = symbols(t)
    out = []
    for rep, f, seed, tr, va, te in all_splits(t, y, folds):
        z = np.load(f"{OUT}/models/{'perm' if perm else 'final'}_{t}_{rep}_{f}.npz")
        z = {k: z[k] for k in z.files}
        yy = z['yperm'] if perm else y
        LF = int(z['LF']); m = int(z['m'])
        v = clause_votes(z['incP'], z['incN'], z['ninc'], D[0], D[1], D[2], np.asarray(tr, np.int64), LF, m, 1, 0)
        yt = yy[tr]; score = v[yt == 1].mean(0) - v[yt == 0].mean(0)
        cand = sorted([j for j in range(v.shape[1]) if z['ninc'][1, 0, j] > 0], key=lambda j: -score[j])
        cls = []
        for j in cand[:top]:
            pos = [syms[i] for i in bits_of(z['incP'][1, 0, j], F)]; neg = [syms[i] for i in bits_of(z['incN'][1, 0, j], F)]
            cls.append(dict(score=float(score[j]), pos=pos, neg=neg,
                            rc=render(pos, neg, min(int(z['ninc'][1, 0, j]), LF))))
        out.append(dict(rep=rep, fold=f, clauses=cls))
    return out


def gtm_all_clauses(t, rep, f, cfg, seed, seqs, y, tr, va):
    from seq_gtm import encode
    from cpu_tm import MultiClassGraphTsetlinMachineCPU as TM
    gtr = encode(seqs, tr, cfg['w'], cfg['pos'])
    gva = encode(seqs, va, cfg['w'], cfg['pos'], init_with=gtr)
    tm = TM(cfg['C'], cfg['T'], cfg['s'], depth=cfg['depth'], one_hot_encoding=True,
            max_included_literals=cfg['mil'], readout_cap=cfg['cap'], seed=seed)
    best = dict(val=-1)
    for ep in range(20):
        tm.fit(gtr, y[tr], epochs=1, shuffle=True)
        a = float(np.mean(tm.predict(gva) == y[va]))
        if a > best['val']:
            inv = {v_: k for k, v_ in gtr.symbol_id.items()}
            H = gtr.hypervector_size
            inc = np.unpackbits(np.ascontiguousarray(tm.ta_state[:, :, -1]).view(np.uint8), axis=1,
                                bitorder='little')[:, :2 * H]
            w = tm.clause_weights[1] - tm.clause_weights[0]
            cls = [dict(idx=int(c), weight=int(w[c]), pos=[inv[i] for i in np.nonzero(inc[c, :H])[0]],
                        neg=[inv[i] for i in np.nonzero(inc[c, H:])[0]]) for c in range(len(w))]
            best = dict(val=a, epoch=ep, clauses=cls)
    return best


def node_sets(seqs, idx, w, pos):
    out = []
    for i in idx:
        s = seqs[i]; Ls = len(s); nodes = []
        for j in range(Ls):
            S = {f'{s[j + o]}@{o}' for o in range(-w, w + 1) if 0 <= j + o < Ls}
            if pos:
                S.add(f'P{min(NB - 1, j * NB // Ls)}')
            nodes.append(S)
        out.append(nodes)
    return out


def gtm_top(t, top=20, tuned=False):
    from seqdata import task, CAP
    from motif_rcv import splits, inner
    from nested_sel import selected, selected_tuned
    cache = f'{R}/interp_r1/{t}_gtm{"_tuned" if tuned else ""}.json'
    if os.path.exists(cache):
        return json.load(open(cache))
    seqs, y = task(t, max_per_class=CAP.get(t)); y = np.asarray(y)
    sel = {(r['rep'], r['fold']): r for r in selected(t)}
    tsel = {(r['rep'], r['fold']): r for r in selected_tuned(t)} if tuned else {}
    out = []
    for rep in range(3):
        sp, g = splits(t, y, rep)
        for f in range(5):
            trf, te = sp[f]; tr, va = inner(trf, y, g, 1000 * rep + f)
            s0 = sel[(rep, f)]; cfg = tsel[(rep, f)]['cfg'] if tuned else s0['cfg']
            b = gtm_all_clauses(t, rep, f, cfg, 1000 * rep + f, seqs, y, tr, va)
            stored = [(c['weight'], sorted(c['pos'])) for c in s0['clauses']] if not tuned else []
            mine = sorted(b['clauses'], key=lambda c: -c['weight'])[:len(stored)]
            same = sum((c['weight'], sorted(c['pos'])) in stored for c in mine)
            NS = node_sets(seqs, tr, cfg['w'], cfg['pos'])
            m = -cfg['cap'] if cfg['cap'] < 0 else 0
            cand = []
            for c in b['clauses']:
                if c['weight'] <= 0 or not (c['pos'] or c['neg']):
                    continue
                P, Ng = set(c['pos']), set(c['neg'])
                kj = 1 if m == 0 else 1 << (c['idx'] % m)
                outp = np.array([sum(P <= S and not (Ng & S) for S in nodes) >= kj for nodes in NS], float)
                c['score'] = float(outp[y[tr] == 1].mean() - outp[y[tr] == 0].mean())
                cand.append(c)
            cand.sort(key=lambda c: -c['score'])
            out.append(dict(rep=rep, fold=f, reproduced=same, n_stored=len(stored), clauses=cand[:top],
                            by_weight=sorted(cand, key=lambda c: -c['weight'])[:top]))
            print('gtm', t, rep, f, 'reproduced', same, '/', len(stored), flush=True)
    os.makedirs(f'{R}/interp_r1', exist_ok=True)
    json.dump(out, open(cache, 'w'))
    return out


def gtm_render(recs, key='clauses'):
    return [dict(rep=r['rep'], fold=r['fold'],
                 clauses=[dict(score=c['score'], pos=c['pos'], neg=c['neg'], rc=render(c['pos'], c['neg'], 1))
                          for c in r[key]]) for r in recs]


# ------------------------------------------------------------------ statistics
def rates(recs, box, kmin):
    """Per split: number of matching top clauses and number of clauses."""
    return np.array([[sum(match(c['rc'], box, kmin) for c in r['clauses']), len(r['clauses'])] for r in recs])


def decoy_table(recs, kmin):
    cons, st = IE.BOXES['-10']
    perms = sorted(set(''.join(p) for p in itertools.permutations(cons)))
    return {pm: rates(recs, (pm, st), kmin) for pm in perms}


def summarize(recs, rng, nboot=2000):
    o = dict(n=sum(len(r['clauses']) for r in recs))
    cl = [c for r in recs for c in r['clauses']]
    o['dead'] = float(np.mean([c['rc']['dead'] for c in cl]))
    o['contra'] = float(np.mean([c['rc']['contra'] > 0 for c in cl]))
    o['multi'] = float(np.mean([c['rc']['multi'] for c in cl]))
    o['positional'] = float(np.mean([len(c['rc']['bins']) <= MAXBINS for c in cl]))
    o['informative'] = float(np.mean([informative(c['rc']) for c in cl]))
    o['lit'] = float(np.mean([len(c['pos']) + len(c['neg']) for c in cl]))
    o['lit_pos'] = float(np.mean([len(c['pos']) for c in cl]))
    cons = IE.BOXES['-10'][0]
    for kmin, tag in ((3, 'lenient'), (4, 'strict')):
        D = decoy_table(recs, kmin)
        tot = {k: v.sum(0) for k, v in D.items()}
        frac = {k: v[0] / v[1] for k, v in tot.items()}
        best = max((v, k) for k, v in frac.items() if k != cons)
        rank = 1 + sum(1 for k, v in frac.items() if k != cons and v > frac[cons])
        ties = sum(1 for k, v in frac.items() if k != cons and v == frac[cons])
        # split-level bootstrap of the ratio consensus / best decoy
        S = len(recs); bs = []
        for _ in range(nboot):
            ix = rng.integers(0, S, S)
            fr = {k: v[ix, 0].sum() / v[ix, 1].sum() for k, v in D.items()}
            bd = max(v for k, v in fr.items() if k != cons)
            bs.append(fr[cons] / bd if bd > 0 else np.inf)
        bs = np.array(bs)
        o[tag] = dict(match=float(frac[cons]), hits=int(tot[cons][0]), best_decoy=float(best[0]), decoy_seq=best[1],
                      decoy_hits=int(tot[best[1]][0]), ratio=float(frac[cons] / best[0]) if best[0] > 0 else None,
                      ci=[float(np.percentile(bs[np.isfinite(bs)], 2.5)), float(np.percentile(bs[np.isfinite(bs)], 97.5))],
                      rank=rank, ties=ties, splits_any=int((D[cons][:, 0] > 0).sum()), boot=bs.tolist())
        m35 = rates(recs, '-35', kmin).sum(0)
        o[tag]['m35'] = float(m35[0] / m35[1])
    fps = [profile(r['clauses']).ravel() for r in recs]
    cors = [np.corrcoef(a, b)[0, 1] for a, b in itertools.combinations(fps, 2) if a.std() > 0 and b.std() > 0]
    o['profile_r'] = float(np.mean(cors)) if cors else None
    return o, np.mean([f.reshape(4, L) for f in fps], 0)


def main():
    rng = np.random.default_rng(0)
    res, profs = {}, {'fptm': {}, 'gtm': {}}
    for t in TASKS:
        F = fptm_top(t); Fp = fptm_top(t, perm=True)
        Graw0 = gtm_top(t); Graw = gtm_top(t, tuned=True)
        G = gtm_render(Graw); Gw = gtm_render(Graw, 'by_weight'); G0 = gtm_render(Graw0)
        for name, recs in (('fptm', F), ('fptm_perm', Fp), ('gtm', G), ('gtm_by_weight', Gw), ('gtm_main', G0)):
            o, p = summarize(recs, rng)
            res[f'{t}/{name}'] = o
            if name in profs:
                profs[name][t] = p
        for tag in ('lenient', 'strict'):
            a = np.array(res[f'{t}/fptm'][tag]['boot']); b = np.array(res[f'{t}/gtm'][tag]['boot'])
            ok = np.isfinite(a) & np.isfinite(b)
            d = a[ok] - b[ok]   # independent resamples: interval of the difference, for reference only
            res[f'{t}/diff_{tag}'] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        res[f'{t}/gtm_reproduced'] = [r['reproduced'] for r in Graw0]
        from nested_sel import selected_tuned
        res[f'{t}/gtm_tuned_cfg'] = [{'rep': r['rep'], 'fold': r['fold'], 'tag': r['tag'], 'T': r['cfg']['T'],
                                      's': r['cfg']['s'], 'w': r['cfg']['w'], 'cap': r['cfg']['cap'],
                                      'val': r['val']} for r in selected_tuned(t)]
        cons = 'TATAAT'
        for kmin, tag in ((3, 'lenient'), (4, 'strict')):
            DF = decoy_table(F, kmin); DG = decoy_table(G, kmin); rg = np.random.default_rng(1); d = []
            for _ in range(4000):
                ix = rg.integers(0, len(F), len(F))

                def ratio(D):
                    fr = {k: v[ix, 0].sum() / v[ix, 1].sum() for k, v in D.items()}
                    bd = max(v for k, v in fr.items() if k != cons)
                    return fr[cons] / bd if bd > 0 else np.nan
                d.append(ratio(DF) - ratio(DG))
            d = np.array(d); d = d[np.isfinite(d)]
            res[f'{t}/paired_diff_{tag}'] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        print(t, json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ('lenient', 'strict')}
                             if isinstance(v, dict) else v for k, v in res.items() if k.startswith(t)}), flush=True)
    for k in list(res):
        if isinstance(res[k], dict):
            for tag in ('lenient', 'strict'):
                res[k][tag].pop('boot', None)
    json.dump(res, open(f'{R}/interp_fptm.json', 'w'), indent=1)
    profile_fig(profs['fptm'], 'fig_profile', 'Clause score')
    profile_fig(profs['gtm'], 'fig_profile_gtm', 'Clause score')

    def pc(x):
        return f'{100 * x:.1f}'

    def prof_r(o):
        return '--' if o['profile_r'] is None else f"{o['profile_r']:.2f}"

    def ci(c):
        return f'[{c[0]:.2f}, {c[1]:.2f}]'
    T = [r'\begin{tabular}{llcccccccc}', r'\toprule',
         r'& & Informative & \multicolumn{3}{c}{Lenient rule} & \multicolumn{3}{c}{Strict rule} & Profile \\',
         r'\cmidrule(lr){4-6}\cmidrule(lr){7-9}',
         r'Negatives & Model & offsets & Match (\%) & Hits/decoy & Ratio [95\% CI] & Match (\%) & Hits/decoy & Ratio [95\% CI] & $r$ \\',
         r'\midrule']
    for t, neg in (('Ecoli-shuf', 'Shuffled'), ('Ecoli-native', 'Native')):
        for i, (model, ml) in enumerate((('gtm', 'GraphTM'), ('gtm_by_weight', 'GraphTM by weight'),
                                         ('gtm_main', 'GraphTM, $s{=}10$'), ('fptm', 'G-FPTM'),
                                         ('fptm_perm', 'G-FPTM, perm.'))):
            o = res[f'{t}/{model}']; a, b = o['lenient'], o['strict']

            def rt(x):
                return '--' if x['ratio'] is None else f"{x['ratio']:.2f} {ci(x['ci'])}"
            T.append(f"{neg if i == 0 else ''} & {ml} & {o['informative']:.1f} & {pc(a['match'])} & {a['hits']}/{a['decoy_hits']} & "
                     f"{rt(a)} & {pc(b['match'])} & {b['hits']}/{b['decoy_hits']} & {rt(b)} & "
                     f"{prof_r(o)} \\\\")
        if t == 'Ecoli-shuf':
            T.append(r'\midrule')
    T += [r'\bottomrule', r'\end{tabular}']
    open(f'{R}/tab_interp.tex', 'w').write(re.sub(r'-0\.00(?!\d)', '0.00', '\n'.join(T)))  # no negative zero
    print('\n'.join(T))


if __name__ == '__main__':
    main()
