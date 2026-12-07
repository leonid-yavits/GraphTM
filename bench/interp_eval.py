# Quantitative interpretability evaluation of GraphTM on E. coli promoters (shuffled and native
# negatives). Uses the top-20 promoter clauses dumped in each of the 15 repeated-CV folds.
#  - consensus match: a clause matches the -10 box (TATAAT, -12..-7) or the -35 box (TTGACA, -35..-30)
#    if its position bin overlaps the box region (+-4 nt) and its constrained window nucleotides align,
#    without mismatch, to the hexamer with at least 3 constrained positions inside it;
#  - stability: mean pairwise Jaccard similarity of the top-20 (window, bin) signatures across folds;
#  - profile: clause-weight mass per nucleotide and promoter position (bins spread uniformly).
import json, itertools, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

R = './results'
L, NB, OFF = 81, 10, -60          # index 0 is position -60, index 80 is +20
BOXES = {'-10': ('TATAAT', -12), '-35': ('TTGACA', -35)}


def bin_range(b):
    idx = [j for j in range(L) if min(NB - 1, j * NB // L) == b]
    return idx[0] + OFF, idx[-1] + OFF


def parse(cl, w):
    win = {}; bins = []
    for lit in cl['pos']:
        if lit.startswith('P'):
            bins.append(int(lit[1:]))
        else:
            ch, o = lit.split('@'); win[int(o)] = ch
    return win, bins


def matches(win, bins, box):
    cons, start = BOXES[box] if isinstance(box, str) else box
    for b in bins:
        lo, hi = bin_range(b)
        if hi < start - 4 or lo > start + 5 + 4:
            continue
        # try every anchor position inside the bin and every alignment of the window to the hexamer
        for anchor in range(lo, hi + 1):
            ok, inside = True, 0
            for o, ch in win.items():
                p = anchor + o - start          # index into the hexamer
                if 0 <= p < 6:
                    if cons[p] != ch:
                        ok = False; break
                    inside += 1
            if ok and inside >= 3:
                return True
    return False


def matches_k(win, bins, box, kmin):
    cons, start = BOXES[box] if isinstance(box, str) else box
    for b in bins:
        lo, hi = bin_range(b)
        if hi < start - 4 or lo > start + 5 + 4:
            continue
        for anchor in range(lo, hi + 1):
            ok, inside = True, 0
            for o, ch in win.items():
                p = anchor + o - start
                if 0 <= p < 6:
                    if cons[p] != ch:
                        ok = False; break
                    inside += 1
            if ok and inside >= kmin:
                return True
    return False


def runs(win):
    """Contiguous runs of constrained offsets in a clause window."""
    offs = sorted(win); out = []; cur = [offs[0]] if offs else []
    for a, b in zip(offs, offs[1:]):
        if b == a + 1:
            cur.append(b)
        else:
            out.append(cur); cur = [b]
    if cur:
        out.append(cur)
    return out


def null_rates(cls, rng, kind, n=200, kmin=3):
    """Expected match fraction under a null that redraws the constrained letters of each clause.
    kind='comp': i.i.d. letters from the composition of the whole clause set;
    kind='perm': random permutation of the clause's own letters (keeps per-clause composition);
    kind='rot' : random circular rotation of every contiguous run (keeps the dinucleotides of each
                 run, up to the wrap-around pair)."""
    parsed = [parse(cl, None) for cl in cls]
    letters = [ch for win, _ in parsed for ch in win.values()]
    freq = np.array([letters.count(c) for c in 'ACGT'], float); freq /= freq.sum()
    out = {'-10': 0.0, '-35': 0.0}
    for _ in range(n):
        for win, bins in parsed:
            if kind == 'comp':
                rw = {o: 'ACGT'[rng.choice(4, p=freq)] for o in win}
            elif kind == 'perm':
                offs = list(win); vals = [win[o] for o in offs]; rng.shuffle(vals); rw = dict(zip(offs, vals))
            else:
                rw = {}
                for r_ in runs(win):
                    v = [win[o] for o in r_]; k = int(rng.integers(len(v))); v = v[k:] + v[:k]
                    rw.update(zip(r_, v))
            for bx in BOXES:
                out[bx] += matches_k(rw, bins, bx, kmin)
    return {k: v / (n * len(cls)) for k, v in out.items()}


def clause_profile(cls):
    fp = np.zeros((4, L))
    for cl in cls:
        win, bins = parse(cl, None)
        if cl['weight'] <= 0:
            continue
        for b in bins:
            lo, hi = bin_range(b); span = hi - lo + 1
            for anchor in range(lo, hi + 1):
                for o, ch in win.items():
                    q = anchor + o - OFF
                    if 0 <= q < L:
                        fp['ACGT'.index(ch), q] += cl['weight'] / span
    return fp


def match_stats(recs, kmin):
    frac = {'-10': [], '-35': []}; anyhit = {'-10': 0, '-35': 0}
    for r in recs:
        hit = {bx: sum(matches_k(*parse(cl, None), bx, kmin) for cl in r['clauses']) for bx in BOXES}
        for bx in BOXES:
            frac[bx].append(hit[bx] / len(r['clauses'])); anyhit[bx] += hit[bx] > 0
    return frac, anyhit


def analyse(task, recs, perm=None):
    rng = np.random.default_rng(0)
    out = dict(task=task, folds=len(recs), acc_mean=float(np.mean([r['test'] for r in recs]) * 100),
               configs=dict(__import__('collections').Counter(r.get('cfgtag', '') for r in recs)))
    # share of top clauses that include at least one positive position-bin literal (the match rule needs one)
    out['bin_share'] = float(np.mean([bool(parse(cl, None)[1]) for r in recs for cl in r['clauses']]))
    if perm:
        out['permlabel_bin_share'] = float(np.mean([bool(parse(cl, None)[1]) for r in perm for cl in r['clauses']]))
    for kmin, tag in ((3, ''), (4, '_strict')):
        frac, anyhit = match_stats(recs, kmin)
        for bx, nm in (('-10', 'm10'), ('-35', 'm35')):
            out[f'frac_{nm}{tag}'] = float(np.mean(frac[bx])); out[f'folds_any_{nm}{tag}'] = int(anyhit[bx])
        for kind in ('comp', 'perm', 'rot'):
            nl = [null_rates(r['clauses'], rng, kind, n=100 if kind != 'comp' else 200, kmin=kmin) for r in recs]
            for bx, nm in (('-10', 'm10'), ('-35', 'm35')):
                out[f'null_{kind}_{nm}{tag}'] = float(np.mean([x[bx] for x in nl]))
        if perm:
            pf, pa = match_stats(perm, kmin)
            for bx, nm in (('-10', 'm10'), ('-35', 'm35')):
                out[f'permlabel_{nm}{tag}'] = float(np.mean(pf[bx])); out[f'permlabel_folds_any_{nm}{tag}'] = int(pa[bx])
                # one-sided Mann-Whitney test, real versus label-permuted splits
                from scipy.stats import mannwhitneyu
                fr, _ = match_stats(recs, kmin)
                out[f'permlabel_p_{nm}{tag}'] = float(mannwhitneyu(fr[bx], pf[bx], alternative='greater').pvalue)
    # decoy hexamers (lenient rule)
    decoy = {}
    for bx, (cons, st) in BOXES.items():
        perms = sorted(set(''.join(p) for p in itertools.permutations(cons)))
        rates = {pm: np.mean([matches_k(*parse(cl, None), (pm, st), 3) for r in recs for cl in r['clauses']])
                 for pm in perms}
        order = sorted(rates, key=lambda k: (-rates[k], k != cons))
        ties = sum(1 for k in perms if k != cons and abs(rates[k] - rates[cons]) < 1e-12)
        decoy[bx] = dict(rank=order.index(cons) + 1, n=len(perms), ties=ties,
                         best_decoy=float(max(v for k, v in rates.items() if k != cons)),
                         best_decoy_seq=[k for k in order if k != cons][0])
    out['decoy'] = decoy
    sigs = [set((tuple(sorted(parse(cl, None)[0].items())), tuple(parse(cl, None)[1])) for cl in r['clauses'])
            for r in recs]
    jac = [len(a & b) / len(a | b) for a, b in itertools.combinations(sigs, 2)]
    fps = [clause_profile(r['clauses']).ravel() for r in recs]
    cors = [np.corrcoef(a, b)[0, 1] for a, b in itertools.combinations(fps, 2)]
    out.update(jaccard_mean=float(np.mean(jac)), jaccard_std=float(np.std(jac)),
               profile_r_mean=float(np.mean(cors)), profile_r_min=float(np.min(cors)))
    if perm:
        pps = [clause_profile(r['clauses']).ravel() for r in perm]
        pc = [np.corrcoef(a, b)[0, 1] for a, b in itertools.combinations(pps, 2) if a.std() > 0 and b.std() > 0]
        out.update(permlabel_profile_r_mean=float(np.mean(pc)) if pc else None,
                   permlabel_acc_val=float(np.mean([r['val'] for r in perm]) * 100))
    prof = np.mean([f.reshape(4, L) for f in fps], 0)
    return out, prof


def posoh_weights(task):
    """Weights of the position-specific linear model (PosOH-LR), retrained per split with the C
    chosen on the inner validation set in the repeated CV."""
    from seqdata import task as load_task, CAP
    from motif_rcv import splits, inner, onehot
    from sklearn.linear_model import LogisticRegression
    seqs, y = load_task(task, max_per_class=CAP.get(task))
    X = onehot(seqs).reshape(len(y), -1)
    Cs = {(r['rep'], r['fold']): r['C'] for r in map(json.loads, open(f'{R}/rcv/{task}_PosOH-LR.jsonl'))}
    W = []
    for rep in range(3):
        sp, g = splits(task, y, rep)
        for fold, (trf, te) in enumerate(sp):
            tr, va = inner(trf, y, g, 1000 * rep + fold)
            clf = LogisticRegression(C=Cs[(rep, fold)], max_iter=3000).fit(X[tr], y[tr])
            W.append(clf.coef_.reshape(4, L))
    return W


def posoh_stats(W, gtm_prof):
    out = {}
    for bx, (cons, st) in BOXES.items():
        hits = []
        for w in W:
            seg = w[:, st - OFF:st - OFF + 6]
            hits.append(sum('ACGT'[int(np.argmax(seg[:, j]))] == cons[j] for j in range(6)))
        out[f'argmax_match_{bx}'] = float(np.mean(hits)); out[f'argmax_match_{bx}_min'] = int(min(hits))
    cors = [np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in itertools.combinations(W, 2)]
    out['weight_r_mean'] = float(np.mean(cors)); out['weight_r_min'] = float(np.min(cors))
    mw = np.mean(W, 0); pos = np.clip(mw, 0, None)
    out['r_with_graphtm_profile'] = float(np.corrcoef(pos.ravel(), gtm_prof.ravel())[0, 1])
    return out


def main():
    sys.path.insert(0, './bench'); sys.path.insert(0, './cpugtm')
    from nested_sel import selected
    import os
    res = []; profs = {}
    for t in ('Ecoli-shuf', 'Ecoli-native'):
        recs = selected(t)
        if not recs:
            continue
        pf = f'{R}/interp_perm/{t}.jsonl'
        perm = [json.loads(l) for l in open(pf)] if os.path.exists(pf) else None
        if perm is not None and len(perm) < 15:
            perm = None
        o, p = analyse(t, recs, perm)
        o['posoh'] = posoh_stats(posoh_weights(t), p)
        res.append(o); profs[t] = p; print(json.dumps(o, indent=1))
    json.dump(res, open(f'{R}/interp.json', 'w'), indent=1)

    if profs:
        fig = plt.figure(figsize=(7.2, 1.4 + 1.6 * len(profs)))
        gs = GridSpec(len(profs) + 1, 1, height_ratios=[1] * len(profs) + [0.12], figure=fig, hspace=1.6)
        xs = np.arange(L) + OFF
        for i, (t, P) in enumerate(profs.items()):
            ax = fig.add_subplot(gs[i])
            im = ax.imshow(P, aspect='auto', cmap='Greens', extent=(xs[0] - 0.5, xs[-1] + 0.5, 3.5, -0.5))
            ax.set_yticks(range(4)); ax.set_yticklabels(list('ACGT'), fontsize=10)
            ax.set_title({'Ecoli-shuf': 'E. coli, shuffled negatives', 'Ecoli-native': 'E. coli, native negatives'}[t],
                         fontsize=11, pad=18)
            for bx, (cons, st) in BOXES.items():   # bracket above the panel marks each consensus hexamer
                ax.plot([st - 0.5, st + 5.5], [-0.95, -0.95], color='#d94801', lw=3, clip_on=False,
                        solid_capstyle='butt')
                ax.text(st + 2.5, -1.25, f'{bx} {cons}', ha='center', va='bottom', fontsize=9.5, color='#d94801',
                        clip_on=False)
            ax.tick_params(labelsize=10)
            ax.set_xlabel('Position relative to the transcription start site (nt)', fontsize=10)
            cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.025); cb.ax.tick_params(labelsize=9.5)
            cb.set_label('Clause weight', fontsize=9.5)
        axl = fig.add_subplot(gs[-1]); axl.axis('off')
        axl.legend([plt.Line2D([0], [0], color='#d94801', lw=3)],
                   ['Consensus -35 (TTGACA) and -10 (TATAAT) hexamers'], loc='center', frameon=False, fontsize=10)
        fig.savefig(f'{R}/fig_profile_gtm_only.png', dpi=200, bbox_inches='tight'); fig.savefig(f'{R}/fig_profile_gtm_only.pdf', bbox_inches='tight')

    lab = {'Ecoli-shuf': 'Shuffled neg.', 'Ecoli-native': 'Native neg.'}


    def pc(x):
        return '--' if x is None else f'{100 * x:.1f}'


    T = [r'\begin{tabular}{lcccccccc}', r'\toprule',
         r'& \multicolumn{5}{c}{$-10$ element, top-20 clauses (\%)} & & & \\',
         r'\cmidrule(lr){2-6}',
         r'Negatives & Match & Permuted & Clause & Strict & Best & Rank of & Splits & Profile $r$ \\',
         r'& & labels & shuffle & rule & decoy & \texttt{TATAAT} & (strict) & (perm.) \\', r'\midrule']
    for o in res:
        d10 = o['decoy']['-10']
        pr = o.get('permlabel_profile_r_mean')
        T.append(f"{lab[o['task']]} & {pc(o['frac_m10'])} & {pc(o.get('permlabel_m10'))} & {pc(o['null_perm_m10'])} & "
                 f"{pc(o['frac_m10_strict'])} & {pc(d10['best_decoy'])} & {d10['rank']}/{d10['n']} & "
                 f"{o['folds_any_m10_strict']}/{o['folds']} & {o['profile_r_mean']:.2f} "
                 f"({'--' if pr is None else f'{pr:.2f}'}) \\\\")
    T += [r'\bottomrule', r'\end{tabular}']
    open(f'{R}/tab_interp_gtm.tex', 'w').write('\n'.join(T))
    print('\n'.join(T))


if __name__ == '__main__':
    main()
