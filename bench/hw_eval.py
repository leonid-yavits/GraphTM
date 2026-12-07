import math
# Apply the analytical AP / GIN cost model to the trained GraphTM-thr configurations.
import json, sys, collections
import numpy as np
sys.path.insert(0, './bench')
from hw_model import graphtm_ap, gin_mac, linear_counts, cnn1d, cnn1d_pos, deepromoter, graphtm_digital
import os
from data import load
R = './results'


def tu_stats(name):
    graphs, y, V, K, _ = load(name)
    N = np.mean([len(g['tags']) for g in graphs])
    Ed = np.mean([sum(len(a) for a in g['adj']) for g in graphs])
    return N, Ed, V, K


def seq_stats(name):
    from seqdata import task, CAP
    seqs, y = task(name, max_per_class=CAP.get(name))
    N = len(seqs[0])
    return N, 2 * (N - 1), 4, 2


RCV = f'{R}/rcv'
PRE = {'Synth-spacing': 'GraphTM', 'Ecoli-shuf': 'GraphTM', 'MouseTATA-shuf': 'GraphTM',
       'HumanNonTATA-shuf': 'GraphTM-thr', 'Ecoli-native': 'GraphTM', 'Bsub-native': 'GraphTM',
       'MouseTATA-native': 'GraphTM-thr'}


def rcv(name, model):
    f = f'{RCV}/{name}_{model}.jsonl'
    if not os.path.exists(f):
        return []
    d = {}
    for l in open(f):
        r = json.loads(l); d.setdefault((r['rep'], r['fold']), r)
    return list(d.values()) if len(d) == 15 else []


def cnn_cost(m, name, N):
    if m == 'CNN-pos':
        return cnn1d_pos(N, 2)
    if m == 'DeePromoter':
        return deepromoter(N, 2, (27, 14) if ('TATA' in name and 'Non' not in name) else (27, 14, 7))
    return cnn1d(N, 2, w=12 if m == 'CNN' else 24)


def best_cnn(name, N):
    """Cost of the CNN (width 12, width 24, position-aware) with the best mean validation accuracy in
    the repeated CV. DeePromoter is reported separately."""
    val = {m: np.mean([r['val'] for r in rcv(name, m)]) for m in ('CNN', 'CNN24', 'CNN-pos')
           if rcv(name, m)}
    m = max(val, key=val.get)
    return m, cnn_cost(m, name, N)


def rows_for(logfile, model):
    by = collections.defaultdict(list); seen = set()
    for l in open(f'{R}/{logfile}'):
        r = json.loads(l)
        if r['model'] == model and (r['dataset'], r['fold']) not in seen:
            seen.add((r['dataset'], r['fold'])); by[r['dataset']].append(r)
    return by


def tu_in_bits(N, Ed, V):
    """Raw graph input: node labels plus a directed edge list."""
    return N * int(np.ceil(np.log2(max(V, 2)))) + Ed * int(np.ceil(np.log2(max(N, 2))))


def gtm_costs(r, Ni, Ed, K, n_edge_types, inb, wb):
    cfg = r['cfg']; F = r['n_literals'] // 2; depth = cfg['depth']; C = cfg['C']
    msg_feats = (r['n_msg_literals'] // 2) if depth > 1 else 0
    thr = cfg.get('cap', 0) < 0
    lit = r['included_literals'] / C
    ap = graphtm_ap(Ni, Ed, F, C, K, depth, n_edge_types, msg_feats, 0, wb, thr, in_bits=inb)
    dig = graphtm_digital(Ni, F, C, K, wb, thr, in_bits=inb)
    dsp = graphtm_digital(Ni, F, C, K, wb, thr, in_bits=inb, lit=lit)
    return ap, dig, dsp, F, lit


def evaluate(name, recs, stats, n_edge_types):
    N, Ed, V, K = stats
    r0 = recs[0]; cfg = r0['cfg']
    depth = cfg['depth']; C = cfg['C']
    wb = int(np.ceil(np.log2(max(x['max_abs_weight'] for x in recs) + 1))) + 1
    Ni = int(round(N))
    inb = tu_in_bits(Ni, Ed, V) if n_edge_types == 1 else None
    per = [gtm_costs(r, Ni, Ed, K, n_edge_types, inb, wb) for r in recs]
    # costs averaged over splits (the configuration may differ between splits)
    ap = dict(total_pJ=float(np.mean([p[0]['total_pJ'] for p in per])),
              energy_pJ={k: float(np.mean([p[0]['energy_pJ'][k] for p in per])) for k in per[0][0]['energy_pJ']},
              us_per_graph=float(np.mean([p[0]['us_per_graph'] for p in per])),
              cycles_per_batch=float(np.mean([p[0]['cycles_per_batch'] for p in per])),
              batch=per[0][0]['batch'], model_bits=float(np.mean([p[0]['model_bits'] for p in per])),
              array_bits=float(np.mean([p[0]['array_bits'] for p in per])))
    dig = dict(total_pJ=float(np.mean([p[1]['total_pJ'] for p in per])))
    dsp = dict(total_pJ=float(np.mean([p[2]['total_pJ'] for p in per])))
    F = float(np.mean([p[3] for p in per])); lit = float(np.mean([p[4] for p in per]))
    g32 = gin_mac(Ni, Ed, V, K, fp32=True, in_bits=inb)
    g8 = gin_mac(Ni, Ed, V, K, fp32=False, in_bits=inb)
    acc = np.mean([x['test'] for x in recs]) * 100
    if n_edge_types == 1:   # TU graphs: label-histogram LR
        # the label histogram reads ceil(log2 V) bits per node label (the AP also reads the edge list)
        lin = linear_counts(Ni, V, K if K > 2 else 1, in_bits=Ni * math.ceil(math.log2(max(V, 2))))
        lin_name = 'Bag-LR'
        cnn = None; cnn_name = None; deep = None
    else:                   # DNA: the more accurate of k-mer LR and PosOH-LR
        km = rcv(name, 'kmer-LR'); po = rcv(name, 'PosOH-LR')
        if np.mean([r['val'] for r in po]) > np.mean([r['val'] for r in km]):
            lin = linear_counts(Ni, 4 * Ni, 1); lin_name = 'PosOH-LR'
        else:
            ks = [int(r['feat'][1:]) for r in km]; k = max(set(ks), key=ks.count)
            lin = linear_counts(Ni, 4 ** k, 1); lin_name = f'{k}-mer LR'
        cnn_name, cnn = best_cnn(name, Ni)
        deep = cnn_cost('DeePromoter', name, Ni) if rcv(name, 'DeePromoter') else None
    extra = dict(cnn_name=cnn_name, lin_name=lin_name, model_name=recs[0]['model'], lin_nJ=lin['total_pJ'] / 1e3, lin_kbit=lin['model_bits'] / 1e3,
                 cnn8_nJ=(cnn['total_pJ'] / 1e3 if cnn else None),
                 cnn8_kbit=(cnn['model_bits'] / 1e3 if cnn else None),
                 deep8_nJ=(deep['total_pJ'] / 1e3 if deep else None),
                 deep8_kbit=(deep['model_bits'] / 1e3 if deep else None))
    return dict(**extra, dataset=name, N=Ni, F=F, depth=depth, C=C, wbits=wb, acc=acc,
                ap_nJ=ap['total_pJ'] / 1e3, ap_breakdown=ap['energy_pJ'], ap_us=ap['us_per_graph'],
                dig_nJ=dig['total_pJ'] / 1e3, digsp_nJ=dsp['total_pJ'] / 1e3, lit_per_clause=lit,
                F_max=int(max(r['n_literals'] // 2 for r in recs)),
                configs=dict(collections.Counter(r.get('cfgtag', '') for r in recs)),
                recs=[dict(cfg=r['cfg'], n_literals=r['n_literals'], n_msg_literals=r.get('n_msg_literals', 0),
                           included_literals=r['included_literals']) for r in recs],
                ap_cycles_batch=ap['cycles_per_batch'], ap_batch=ap['batch'],
                ap_model_kbit=ap['model_bits'] / 1e3, ap_array_Mbit=ap['array_bits'] / 1e6,
                gin32_nJ=g32['total_pJ'] / 1e3, gin8_nJ=g8['total_pJ'] / 1e3, gin_macs=g32['macs'],
                gin32_kbit=g32['model_bits'] / 1e3, gin8_kbit=g8['model_bits'] / 1e3,
                gin_us=g32['us_per_graph'], gin32_breakdown=g32['energy_pJ'])


if __name__ == '__main__':
    out = []
    # main threshold model (m=6), costs averaged over the three seeds and 10 folds
    tu = rows_for('gtm_eval.jsonl', 'GraphTM-thr6')
    for sd in ('GraphTM-thr6-s100', 'GraphTM-thr6-s200'):
        for d, L in rows_for('gtm_eval.jsonl', sd).items():
            tu[d] = tu.get(d, []) + L
    for d in ['MUTAG', 'PTC', 'PROTEINS', 'NCI1', 'IMDBBINARY', 'IMDBMULTI']:
        if d in tu:
            out.append(evaluate(d, tu[d], tu_stats(d), 1))
    import os
    for d in ['Synth-spacing', 'Ecoli-shuf', 'MouseTATA-shuf', 'HumanNonTATA-shuf', 'Ecoli-native',
              'Bsub-native', 'MouseTATA-native']:
        from nested_sel import selected
        recs = selected(d)
        if recs:   # configuration selected inside each split
            out.append(evaluate(d, recs, seq_stats(d), 2))
    json.dump(out, open(f'{R}/hw_eval.json', 'w'), indent=1)
    lab = {'IMDBBINARY': 'IMDB-B', 'IMDBMULTI': 'IMDB-M', 'Synth-spacing': 'Synthetic', 'Ecoli-shuf': 'E.\\,coli shuf.',
           'MouseTATA-shuf': 'Mouse shuf.', 'HumanNonTATA-shuf': 'Human shuf.', 'Ecoli-native': 'E.\\,coli nat.',
           'Bsub-native': 'B.\\,sub.\\ nat.', 'MouseTATA-native': 'Mouse nat.'}
    lines = [r'\begin{tabular}{lrrrrrrrrrr}', r'\toprule',
             r'& & \multicolumn{3}{c}{GraphTM on AP} & \multicolumn{6}{c}{Digital datapath, nJ/graph} \\',
             r'\cmidrule(lr){3-5}\cmidrule(lr){6-11}',
             r'& & & & & \multicolumn{2}{c}{GraphTM} & & & & \\',
             r'\cmidrule(lr){6-7}',
             r'Task & $N$ & nJ & ns & kbit & dense & sparse & GIN8 & CNN8 & DeePr8 & Linear \\', r'\midrule']
    for i, o in enumerate(out):
        if i > 0 and o['dataset'] == 'Synth-spacing':
            lines.append(r'\midrule')
        cnn = f"\\hyp{{{o['cnn8_nJ']:.1f}}}" if o['cnn8_nJ'] is not None else '--'
        deepc = f"\\hyp{{{o['deep8_nJ']:.0f}}}" if o.get('deep8_nJ') else '--'
        # GIN is a baseline only on the TU graphs; the motif rows show no GIN cost
        gin = f"\\hyp{{{o['gin8_nJ']:.0f}}}" if o['cnn8_nJ'] is None else '--'
        lines.append(f"{lab.get(o['dataset'], o['dataset'])} & {o['N']} & \\hyp{{{o['ap_nJ']:.2f}}} & "
                     f"\\hyp{{{o['ap_us'] * 1e3:.1f}}} & {o['ap_model_kbit']:.0f} & \\hyp{{{o['dig_nJ']:.2f}}} & \\hyp{{{o['digsp_nJ']:.2f}}} & "
                     f"{gin} & {cnn} & {deepc} & \\hyp{{{o['lin_nJ']:.3f}}} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    open(f'{R}/tab_hw_gtm.tex', 'w').write('\n'.join(lines))
    print('\n'.join(lines))
    for o in out:
        print(o['dataset'], {k: round(v, 1) for k, v in o['ap_breakdown'].items()})
