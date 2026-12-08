# Interpretability of Graph FPTM and GraphTM on E. coli promoters (rebuilt Dec 2026).
# Graph FPTM clauses have no weights: every positive clause of the promoter class is scored by its mean graph
# vote on the training promoters minus its mean graph vote on the training negatives, and the 20
# highest-scoring non-empty clauses of the first seed are kept; the score replaces the weight in the profile.
# GraphTM: the top-20 clauses by promoter weight stored by motif_nested.py. Controls: permuted-label models,
# clause shuffle, run rotation, decoy hexamers (interp_eval.py). Legacy analysis: main() writes *_legacy
# files only. The paper's interpretability results come from interp_r1.py.
import json, sys, os, itertools
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
sys.path.insert(0, './bench'); sys.path.insert(0, './cpugtm')
import interp_eval as IE
from fptm_graph import clause_votes
from fptm_study import data_for, all_splits, OUT
from fptm_results import final, selection, pick
from fptm_epochs import WIN, NB

R = './results'
TASKS = ('Ecoli-shuf', 'Ecoli-native')


def symbols(t):
    w, pos = WIN[t]
    return [f'{c}@{o}' for c in 'ACGT' for o in range(-w, w + 1)] + [f'P{b}' for b in range(NB)]


def bits_of(mask, F):
    return [i for i in range(F) if (int(mask[i >> 6]) >> (i & 63)) & 1]


def top_clauses(z, D, y, tr, syms, top=20):
    F = len(syms); LF = int(z['LF']); m = int(z['m'])
    v = clause_votes(z['incP'], z['incN'], z['ninc'], D[0], D[1], D[2], np.asarray(tr, np.int64), LF, m, 1, 0)
    yt = y[tr]
    score = v[yt == 1].mean(0) - v[yt == 0].mean(0)
    cand = [j for j in range(v.shape[1]) if z['ninc'][1, 0, j] > 0]
    cand.sort(key=lambda j: -score[j])
    out = []
    for j in cand[:top]:
        out.append(dict(weight=float(score[j]), pos=[syms[i] for i in bits_of(z['incP'][1, 0, j], F)],
                        neg=[syms[i] for i in bits_of(z['incN'][1, 0, j], F)], n=int(z['ninc'][1, 0, j])))
    return out


def fptm_recs(t, perm=False):
    D, y, F, K, folds = data_for(t, False)
    syms = symbols(t)
    G = {(g['rep'], g['fold']): g for g in final(t)}
    P = {(r['rep'], r['fold']): r for r in map(json.loads, open(f'{OUT}/perm/{t}.jsonl'))} if perm else {}
    recs = []
    for rep, f, seed, tr, va, te in all_splits(t, y, folds):
        z = np.load(f"{OUT}/models/{'perm' if perm else 'final'}_{t}_{rep}_{f}.npz")
        z = {k: z[k] for k in z.files}
        yy = z['yperm'] if perm else y
        r = dict(rep=rep, fold=f, clauses=top_clauses(z, D, yy, tr, syms),
                 test=(P[(rep, f)]['test'] if perm else G[(rep, f)]['seeds'][0]['test']),
                 val=(P[(rep, f)]['val'] if perm else G[(rep, f)]['seeds'][0]['val']))
        recs.append(r)
    return recs


def nt_per_clause(recs):
    return float(np.mean([len(IE.parse(cl, None)[0]) for r in recs for cl in r['clauses']]))


def strict_decoy(recs):
    cons, st = IE.BOXES['-10']
    perms = sorted(set(''.join(p) for p in itertools.permutations(cons)))
    rates = {pm: np.mean([IE.matches_k(*IE.parse(cl, None), (pm, st), 4) for r in recs for cl in r['clauses']])
             for pm in perms}
    best = max((v, k) for k, v in rates.items() if k != cons)
    return dict(best=float(best[0]), seq=best[1], cons=float(rates[cons]), n=sum(len(r['clauses']) for r in recs),
                hits=int(round(rates[cons] * sum(len(r['clauses']) for r in recs))),
                hits_decoy=int(round(best[0] * sum(len(r['clauses']) for r in recs))))


def gtm_perm(t):
    pf = f'{R}/interp_perm/{t}.jsonl'
    perm = [json.loads(l) for l in open(pf)] if os.path.exists(pf) else None
    return perm if perm and len(perm) >= 15 else None


def profile_fig(profs, fname, label):
    L, OFF = IE.L, IE.OFF
    fig = plt.figure(figsize=(7.2, 1.4 + 1.6 * len(profs)))
    gs = GridSpec(len(profs) + 1, 1, height_ratios=[1] * len(profs) + [0.12], figure=fig, hspace=1.6)
    xs = np.arange(L) + OFF
    for i, (t, P) in enumerate(profs.items()):
        ax = fig.add_subplot(gs[i])
        im = ax.imshow(P, aspect='auto', cmap='Greens', extent=(xs[0] - 0.5, xs[-1] + 0.5, 3.5, -0.5))
        ax.set_yticks(range(4)); ax.set_yticklabels(list('ACGT'), fontsize=10)
        ax.set_title({'Ecoli-shuf': 'E. coli, shuffled negatives', 'Ecoli-native': 'E. coli, native negatives'}[t],
                     fontsize=11, pad=18)
        for bx, (cons, st) in IE.BOXES.items():
            ax.plot([st - 0.5, st + 5.5], [-0.95, -0.95], color='#d94801', lw=3, clip_on=False, solid_capstyle='butt')
            ax.text(st + 2.5, -1.25, f'{bx} {cons}', ha='center', va='bottom', fontsize=9.5, color='#d94801',
                    clip_on=False)
        ax.tick_params(labelsize=10)
        ax.set_xlabel('Position relative to the transcription start site (nt)', fontsize=10)
        cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.025); cb.ax.tick_params(labelsize=9.5)
        cb.set_label(label, fontsize=9.5)
    axl = fig.add_subplot(gs[-1]); axl.axis('off')
    axl.legend([plt.Line2D([0], [0], color='#d94801', lw=3)], ['Consensus -35 (TTGACA) and -10 (TATAAT) hexamers'],
               loc='center', frameon=False, fontsize=10)
    fig.savefig(f'{R}/{fname}.png', dpi=200, bbox_inches='tight'); fig.savefig(f'{R}/{fname}.pdf', bbox_inches='tight')
    plt.close(fig)


def main():
    from nested_sel import selected
    res = {}; profs = {'fptm': {}, 'gtm': {}}
    for t in TASKS:
        for model in ('gtm', 'fptm'):
            if model == 'fptm':
                recs = fptm_recs(t); perm = fptm_recs(t, perm=True)
            else:
                recs = selected(t); perm = gtm_perm(t)
            o, p = IE.analyse(t, recs, perm)
            o['nt_per_clause'] = nt_per_clause(recs)
            o['strict_decoy'] = strict_decoy(recs)
            o['n_clauses'] = sum(len(r['clauses']) for r in recs)
            o['lit_per_clause'] = float(np.mean([len(cl['pos']) + len(cl['neg']) for r in recs for cl in r['clauses']]))
            o['posoh'] = IE.posoh_stats(IE.posoh_weights(t), p)
            res[f'{t}/{model}'] = o; profs[model][t] = p
            print(t, model, json.dumps({k: v for k, v in o.items() if not isinstance(v, dict)}), flush=True)
    json.dump(res, open(f'{R}/interp_fptm_legacy.json', 'w'), indent=1)  # legacy analysis; the paper uses interp_r1.py
    profile_fig(profs['fptm'], 'fig_profile_legacy', 'Clause score')
    profile_fig(profs['gtm'], 'fig_profile_gtm_legacy', 'Clause weight')

    def pc(x):
        return '--' if x is None else f'{100 * x:.1f}'
    T = [r'\begin{tabular}{llccccccccccc}', r'\toprule',
         r'& & & \multicolumn{5}{c}{Lenient rule} & \multicolumn{4}{c}{Strict rule} & \\',
         r'\cmidrule(lr){4-8}\cmidrule(lr){9-12}',
         r'Negatives & Model & nt per & Match & Permuted & Clause & Best & Ratio & Match & Best & Ratio & Splits & Profile $r$ \\',
         r'& & clause & & labels & shuffle & decoy & to decoy & & decoy & to decoy & & (perm.) \\', r'\midrule']
    for t, neg in (('Ecoli-shuf', 'Shuffled'), ('Ecoli-native', 'Native')):
        for i, (model, ml) in enumerate((('gtm', 'GraphTM'), ('fptm', 'G-FPTM'))):
            o = res[f'{t}/{model}']; d = o['decoy']['-10']; sd = o['strict_decoy']
            pr = o.get('permlabel_profile_r_mean')
            rl = o['frac_m10'] / d['best_decoy'] if d['best_decoy'] > 0 else float('nan')
            rs = o['frac_m10_strict'] / sd['best'] if sd['best'] > 0 else float('nan')
            T.append(f"{neg if i == 0 else ''} & {ml} & {o['nt_per_clause']:.1f} & {pc(o['frac_m10'])} & "
                     f"{pc(o.get('permlabel_m10'))} & {pc(o['null_perm_m10'])} & {pc(d['best_decoy'])} & {rl:.2f} & "
                     f"{pc(o['frac_m10_strict'])} & {pc(sd['best'])} & {rs:.2f} & {o['folds_any_m10_strict']}/{o['folds']} & "
                     f"{o['profile_r_mean']:.2f} ({'--' if pr is None else f'{pr:.2f}'}) \\\\")
    T += [r'\bottomrule', r'\end{tabular}']
    open(f'{R}/tab_interp_legacy.tex', 'w').write('\n'.join(T))
    print('\n'.join(T))


if __name__ == '__main__':
    main()
