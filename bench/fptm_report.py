# Tables of the Graph FPTM study (rebuilt Dec 2026 with fptm_study.py and gtm_extra.py):
#   tab_fptm.tex            Graph FPTM against GraphTM (three seeds), matched L_F = 1 control (first seed)
#   tab_fptm_controls.tex   selected L_F = 1 control, readout controls, flat FPTM, selected L_F
#   tab_fptm_sel.tex        included literals, information density, selected readout
#   tab_size.tex            model size against GraphTM with the clause budget selected on validation
#   tab_wmatch.tex          GraphTM restricted to the window of Graph FPTM
#   tab_accuracy_fptm.tex   TU rows of Graph FPTM and flat FPTM for tab_accuracy.tex
# and results/fptm_summary.json with every number used in the text.
import json, os, sys, math, collections
import numpy as np
sys.path.insert(0, './bench'); sys.path.insert(0, './cpugtm')
from fptm_results import final, selection, ctrl, labels, pick, TU, DNA
from stats_common import ctest, holm

R = './results'
ORDER = TU + DNA
LAB = {'MUTAG': 'MUTAG', 'PTC': 'PTC', 'PROTEINS': 'PROTEINS', 'NCI1': 'NCI1', 'IMDBBINARY': 'IMDB-B',
       'IMDBMULTI': 'IMDB-M', 'Synth-spacing': 'Synthetic gap', 'Ecoli-shuf': 'E.\\,coli, shuf.',
       'MouseTATA-shuf': 'Mouse TATA, shuf.', 'HumanNonTATA-shuf': 'Human non-TATA, shuf.',
       'Ecoli-native': 'E.\\,coli, native', 'Bsub-native': 'B.\\,subtilis, native',
       'MouseTATA-native': 'Mouse TATA, native'}
RATIO = {t: (0.1 / 0.81 if t in TU else 0.2 / 0.72) for t in ORDER}
WIN = {'Synth-spacing': 11, 'Ecoli-shuf': 3, 'Ecoli-native': 3, 'MouseTATA-shuf': 3, 'MouseTATA-native': 3,
       'Bsub-native': 6, 'HumanNonTATA-shuf': 11}


def sg(x, nd=1):
    if abs(x) < 0.5 * 10 ** -nd:
        return f'{0:.{nd}f}'
    return f'+{x:.{nd}f}' if x > 0 else f'$-${-x:.{nd}f}'


def pf(p):
    return '$<$0.001' if p < 0.001 else (f'{p:.4f}' if 0.045 <= p < 0.055 else f'{p:.3f}')


# ------------------------------------------------------------------ GraphTM reference per fold or split
def gtm_tu(task):
    """{fold: dict(acc (3-seed mean), acc1, lit, kbit, rec)} for GraphTM-thr (m = 6)."""
    by = collections.defaultdict(dict)
    for l in open(f'{R}/gtm_eval.jsonl'):
        r = json.loads(l)
        if r['dataset'] == task and r['model'] in ('GraphTM-thr6', 'GraphTM-thr6-s100', 'GraphTM-thr6-s200'):
            by[r['fold']].setdefault(r['model'], r)
    out = {}
    for f, d in by.items():
        if len(d) == 3:
            r0 = d['GraphTM-thr6']
            out[(0, f)] = dict(acc=100 * np.mean([x['test'] for x in d.values()]), acc1=100 * r0['test'],
                               val=r0['val'], lit=r0['included_literals'], kbit=r0['model_bits_dense'] / 1e3,
                               C=r0['cfg']['C'], rec=r0)
    return out


def gtm_bits(r, K):
    C = r['cfg']['C']
    wb = int(math.ceil(math.log2(r['max_abs_weight'] + 1))) + 1
    return r['n_literals'] * C + K * C * wb


def gtm_dna(task):
    from nested_sel import selected
    sel = {(r['rep'], r['fold']): r for r in selected(task)}
    ext = collections.defaultdict(dict)
    for l in open(f'{R}/gtm_extra/seeds/{task}.jsonl') if os.path.exists(f'{R}/gtm_extra/seeds/{task}.jsonl') else []:
        r = json.loads(l); ext[(r['rep'], r['fold'])][r['tag']] = r
    out = {}
    for k, r0 in sel.items():
        p = np.load(r0['preds'])
        a0 = 100 * np.mean(p['pred'] == p['y'])
        e = ext.get(k, {})
        accs = [a0] + [100 * e[t]['test'] for t in ('s100', 's200') if t in e]
        out[k] = dict(acc=float(np.mean(accs)), n_seeds=len(accs), acc1=a0, val=r0['val'],
                      lit=r0['included_literals'], kbit=gtm_bits(r0, 2) / 1e3, C=r0['cfg']['C'], rec=r0)
    return out


def gtm_ref(task):
    return gtm_tu(task) if task in TU else gtm_dna(task)


def gtm_budget(task):
    """GraphTM with C in {40, 200, 500} selected on validation (first seed); ties to fewer clauses."""
    base = gtm_ref(task)
    K = labels(task).max() + 1
    alt = collections.defaultdict(dict)
    f = f'{R}/gtm_extra/budget/{task}.jsonl'
    for l in open(f) if os.path.exists(f) else []:
        r = json.loads(l); alt[(r['rep'], r['fold'])][r['tag']] = r
    out = {}
    for k, b in base.items():
        a = alt.get(k, {})
        if len(a) < 2:
            return {}
        cands = [(b['val'], -500, b['acc1'], 500, b['kbit'])]
        for t, r in a.items():
            bits = r['model_bits_dense'] if 'model_bits_dense' in r else gtm_bits(r, K)
            cands.append((r['val'], -r['cfg']['C'], 100 * r['test'], r['cfg']['C'], bits / 1e3))
        v, _, acc, C, kbit = max(cands)
        out[k] = dict(acc=acc, C=C, kbit=kbit)
    return out


# ------------------------------------------------------------------ Graph FPTM
def fptm_bits(cfg, K, F):
    return K * cfg['C'] * (2 * F + math.ceil(math.log2(cfg['LF'] + 1)))


def nfeat(task):
    if task in TU:
        from data import load, SOCIAL
        V = load(task)[2]
        return V + (0 if task in SOCIAL else 4)
    w = WIN[task]
    return 4 * (2 * w + 1) + 10


def main():
    S = {}
    for t in ORDER:
        y = labels(t); K = int(y.max()) + 1; F = nfeat(t)
        G = final(t, y=y)
        if not G:
            print('missing final', t); continue
        sel = selection(t); ref = gtm_ref(t); C = ctrl(t); flat = final(t, flat=True)
        keys = [(g['rep'], g['fold']) for g in G]
        if not all(k in ref for k in keys):
            print('missing GraphTM', t); continue
        g_acc = [g['acc'] for g in G]; r_acc = [ref[k]['acc'] for k in keys]
        row = dict(task=t, K=K, F=F, n=len(G), gfptm=float(np.mean(g_acc)), gfptm_sd=float(np.std(g_acc)),
                   gtm=float(np.mean(r_acc)), gtm_seeds=int(min(ref[k].get('n_seeds', 3) for k in keys)),
                   p_main=ctest(g_acc, r_acc, RATIO[t]), gfptm1=float(np.mean([g['acc1'] for g in G])))
        for mk in ('auc_m', 'mcc_m', 'f1_m'):
            if mk in G[0]:
                row[mk[:-2]] = float(np.mean([g[mk] for g in G]))
        m1 = [100 * C[k + ('matched',)]['test'] for k in keys if k + ('matched',) in C]
        if len(m1) == len(keys):
            row['matched'] = float(np.mean(m1)); row['p_matched'] = ctest([g['acc1'] for g in G], m1, RATIO[t])
        L1 = [100 * pick([r for r in sel[k] if r['cfg']['LF'] == 1])['test'] for k in keys]
        row['sel_L1'] = float(np.mean(L1)); row['p_sel_L1'] = ctest([g['acc1'] for g in G], L1, RATIO[t])
        row['ro_max'] = float(np.mean([100 * pick([r for r in sel[k] if r['cfg']['m'] == 0])['test'] for k in keys]))
        row['ro_thr'] = float(np.mean([100 * pick([r for r in sel[k] if r['cfg']['m'] == 6])['test'] for k in keys]))
        row['n_LF'] = dict(collections.Counter(g['cfg']['LF'] for g in G))
        row['n_m'] = dict(collections.Counter(g['cfg']['m'] for g in G))
        row['n_C'] = dict(collections.Counter(g['cfg']['C'] for g in G))
        if flat:
            row['flat'] = float(np.mean([f['acc'] for f in flat])); row['flat_sd'] = float(np.std([f['acc'] for f in flat]))
            for mk in ('auc_m', 'mcc_m'):
                if y is not None:
                    pass
        row['lit'] = float(np.mean([g['lit'] for g in G])); row['gtm_lit'] = float(np.mean([ref[k]['lit'] for k in keys]))
        kb = [fptm_bits(g['cfg'], K, F) / 1e3 for g in G]
        row['kbit'] = float(np.mean(kb)); row['gtm_kbit'] = float(np.mean([ref[k]['kbit'] for k in keys]))
        row['dens'] = row['gfptm'] / row['kbit']; row['gtm_dens'] = row['gtm'] / row['gtm_kbit']
        row['clauses'] = float(np.mean([K * g['cfg']['C'] for g in G]))
        row['nonempty'] = float(np.mean([g['nonempty'] for g in G]))
        bud = gtm_budget(t)
        if bud:
            row['bud_acc'] = float(np.mean([bud[k]['acc'] for k in keys]))
            row['bud_C'] = float(np.mean([bud[k]['C'] for k in keys]))
            row['bud_kbit'] = float(np.mean([bud[k]['kbit'] for k in keys]))
            row['mem_ratio'] = row['bud_kbit'] / row['kbit']
            row['dens_ratio'] = (row['gfptm1'] / row['kbit']) / (row['bud_acc'] / row['bud_kbit'])
        if t in DNA:
            wm = wmatch(t, keys)
            if wm:
                row.update(wm); row['p_wmatch'] = ctest(g_acc, wm['_same'], RATIO[t]); del row['_same']
        S[t] = row
    # Holm families over the 13 tasks
    for fam in ('p_main', 'p_matched', 'p_sel_L1'):
        ts = [t for t in ORDER if t in S and fam in S[t]]
        for t, p in zip(ts, holm([S[t][fam] for t in ts])):
            S[t][fam + '_holm'] = p
    json.dump(S, open(f'{R}/fptm_summary.json', 'w'), indent=1)
    tables(S)
    return S


def wmatch(t, keys):
    """GraphTM on the window of Graph FPTM: best readout within that window among the nested candidates."""
    from nested_sel import all_records, selected
    recs = all_records(t); sel = {(r['rep'], r['fold']): r for r in selected(t)}
    w = WIN[t]; same = []
    for k in keys:
        cands = [r for tag, r in recs[k].items() if tag.startswith(f'w{w}-')]
        if not cands:
            return None
        b = max(cands, key=lambda r: (r['val'], r['cfgtag'].endswith('pub')))
        p = np.load(f"./results/rcv_nested/preds/{t}_{b['cfgtag']}_{k[0]}_{k[1]}.npz")
        same.append(100 * np.mean(p['pred'] == p['y']))
    selw = [100 * np.mean(np.load(sel[k]['preds'])['pred'] == np.load(sel[k]['preds'])['y']) for k in keys]
    return dict(w=w, gtm_selw=float(np.mean(selw)), gtm_samew=float(np.mean(same)), _same=same)


def tables(S):
    rows = [t for t in ORDER if t in S]
    # ---- main comparison
    L = [r'\begin{tabular}{lccccccc}', r'\toprule',
         r'& \multicolumn{4}{c}{Graph FPTM against GraphTM} & \multicolumn{3}{c}{$L_F{=}1$ control, first seed} \\',
         r'\cmidrule(lr){2-5}\cmidrule(lr){6-8}',
         r'Task & GraphTM & G-FPTM & $\Delta$ & $p_{\mathrm{Holm}}$ & G-FPTM & $L_F{=}1$ & $p_{\mathrm{Holm}}$ \\', r'\midrule']
    for t in rows:
        s = S[t]; d = s['gfptm'] - s['gtm']
        gf = f"{s['gfptm']:.1f}"
        if s['p_main_holm'] < 0.05 and d > 0:
            gf = f'\\textbf{{{gf}}}'
        L.append(f"{LAB[t]} & {s['gtm']:.1f} & {gf} & {sg(d)} & {pf(s['p_main_holm'])} & {s['gfptm1']:.1f} & "
                 f"{s.get('matched', float('nan')):.1f} & {pf(s.get('p_matched_holm', 1.0))} \\\\")
        if t == 'IMDBMULTI':
            L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{R}/tab_fptm.tex', 'w').write('\n'.join(L))
    # ---- controls
    L = [r'\begin{tabular}{lcccccccc}', r'\toprule',
         r'& \multicolumn{5}{c}{Test accuracy (\%)} & & \multicolumn{2}{c}{Selected $L_F$ (splits)} \\',
         r'\cmidrule(lr){2-6}\cmidrule(lr){8-9}',
         r'Task & G-FPTM & $L_F{=}1$ sel. & $p_{\mathrm{Holm}}$ & max & thr. & flat FPTM & 4 & 16 \\', r'\midrule']
    for t in rows:
        s = S[t]
        L.append(f"{LAB[t]} & {s['gfptm1']:.1f} & {s['sel_L1']:.1f} & {pf(s['p_sel_L1_holm'])} & {s['ro_max']:.1f} & "
                 f"{s['ro_thr']:.1f} & {s.get('flat', float('nan')):.1f} & {s['n_LF'].get(4, 0)} & {s['n_LF'].get(16, 0)} \\\\")
        if t == 'IMDBMULTI':
            L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{R}/tab_fptm_controls.tex', 'w').write('\n'.join(L))
    # ---- selection, literals, density
    L = [r'\begin{tabular}{lcccccc}', r'\toprule',
         r'& \multicolumn{2}{c}{Included literals} & \multicolumn{2}{c}{Information density (\%/kbit)} & \multicolumn{2}{c}{Selected readout (splits)} \\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
         r'Task & GraphTM & G-FPTM & GraphTM & G-FPTM & max & thr. \\', r'\midrule']
    for t in rows:
        s = S[t]
        L.append(f"{LAB[t]} & {s['gtm_lit']:.0f} & {s['lit']:.0f} & {s['gtm_dens']:.2f} & {s['dens']:.2f} & "
                 f"{s['n_m'].get(0, 0)} & {s['n_m'].get(6, 0)} \\\\")
        if t == 'IMDBMULTI':
            L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{R}/tab_fptm_sel.tex', 'w').write('\n'.join(L))
    # ---- size
    if all('bud_acc' in S[t] for t in rows):
        L = [r'\begin{tabular}{lcccccccc}', r'\toprule',
             r'& \multicolumn{3}{c}{GraphTM, $C$ selected} & \multicolumn{3}{c}{G-FPTM} & & \multicolumn{1}{c}{Density ratio} \\',
             r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
             r'Task & Acc. (\%) & Clauses & kbit & Acc. (\%) & Clauses & kbit & Memory ratio & G-FPTM/GraphTM \\', r'\midrule']
        for t in rows:
            s = S[t]
            L.append(f"{LAB[t]} & {s['bud_acc']:.1f} & {s['bud_C']:.0f} & {s['bud_kbit']:.1f} & {s['gfptm1']:.1f} & "
                     f"{s['clauses']:.0f} & {s['kbit']:.1f} & {s['mem_ratio']:.2f} & {s['dens_ratio']:.2f} \\\\")
            if t == 'IMDBMULTI':
                L.append(r'\midrule')
        L += [r'\bottomrule', r'\end{tabular}']
        open(f'{R}/tab_size.tex', 'w').write('\n'.join(L))
    # ---- window control
    L = [r'\begin{tabular}{lcccccc}', r'\toprule', r'& & \multicolumn{2}{c}{GraphTM} & & & \\',
         r'\cmidrule(lr){3-4}', r'Task & $w$ & selected $w$ & same $w$ & G-FPTM & $\Delta$ & $p$ \\', r'\midrule']
    for t in rows:
        s = S[t]
        if 'gtm_samew' not in s:
            continue
        L.append(f"{LAB[t]} & {s['w']} & {s['gtm_selw']:.1f} & {s['gtm_samew']:.1f} & {s['gfptm']:.1f} & "
                 f"{sg(s['gfptm'] - s['gtm_samew'])} & {pf(s['p_wmatch'])} \\\\")
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{R}/tab_wmatch.tex', 'w').write('\n'.join(L))
    # ---- TU accuracy rows
    tu = [t for t in TU if t in S]
    if len(tu) == 6:
        a = ' & '.join(f"{S[t]['flat']:.1f}$\\pm${S[t]['flat_sd']:.1f}" if 'flat' in S[t] else '--' for t in tu)
        b = ' & '.join(f"{S[t]['gfptm']:.1f}$\\pm${S[t]['gfptm_sd']:.1f}" for t in tu)
        open(f'{R}/tab_accuracy_fptm.tex', 'w').write(
            f'FPTM, flat histogram (3 seeds) & {a} \\\\\nGraph FPTM (ours, 3 seeds) & {b} \\\\\n')


if __name__ == '__main__':
    S = main()
    for t, s in S.items():
        print(t, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
