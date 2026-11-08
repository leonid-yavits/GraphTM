# Sensitivity of the projected AP advantage (HD-CAM-grounded constants).
# Varies the AP compare energy (measured 0.2 fJ/bit/search at 65 nm; scaled to 45 nm; 5x and 10x
# margins for AP-specific tag logic), the batch size (batch 1: no amortization of the model fetch),
# a common scaling of all CMOS constants (baselines and AP periphery), and a baseline weight-fetch
# batch of 256 independent of the AP batch. Also reports batch-1
# latency and array area (HD-CAM bank area per bit, including peripherals).
import json, sys
import numpy as np
sys.path.insert(0, './bench')
import hw_model as H
from hw_eval import tu_stats, seq_stats, best_cnn, tu_in_bits

R = './results'
out = json.load(open(f'{R}/hw_eval.json'))
CMOS_KEYS = ('add8', 'mul8', 'addf', 'mulf', 'sram8k', 'sram32k', 'sram1m', 'e_wr')
BASE = dict(H.E)


def setup(e_cmp_fJ, cmos_div, wr_mult=1.0, fused=True, base_batch=None):
    H.E.update(BASE)
    H.FUSED = fused
    H.BASE_BATCH = base_batch
    for k in CMOS_KEYS:
        H.E[k] = BASE[k] / cmos_div
    H.E['e_cmp'] = e_cmp_fJ * 1e-3
    H.E['e_wr'] *= wr_mult


def costs(o, seq, st, batch1):
    """AP and reference costs averaged over the per-split GraphTM configurations."""
    N, Ed, V, K = st
    Ni = int(round(N)); saved = H.R_ROWS
    if batch1:
        H.R_ROWS = Ni
    inb = None if seq else tu_in_bits(Ni, Ed, V)
    aps = []
    for r in o['recs']:
        cfg = r['cfg']; thr = cfg.get('cap', 0) < 0
        msg = (r['n_msg_literals'] // 2) if cfg['depth'] > 1 else 0
        aps.append(H.graphtm_ap(Ni, Ed, r['n_literals'] // 2, cfg['C'], K, cfg['depth'], 2 if seq else 1, msg, 0,
                                o['wbits'], thr, in_bits=inb))
    ap = dict(total_pJ=float(np.mean([a['total_pJ'] for a in aps])),
              cycles_per_batch=float(np.mean([a['cycles_per_batch'] for a in aps])))
    ref = best_cnn(o['dataset'], Ni)[1] if seq else H.gin_mac(Ni, Ed, V, K, fp32=False, in_bits=inb)
    H.R_ROWS = saved
    return ap, ref


CASES = [('0.2~fJ (measured, 65~nm)', 0.2, 1, False), ('0.2~fJ, batch 1', 0.2, 1, True),
         ('0.1~fJ (scaled to 45~nm)', 0.1, 1, False),
         ('1~fJ ($5\\times$ margin)', 1.0, 1, False), ('1~fJ, batch 1', 1.0, 1, True),
         ('2~fJ ($10\\times$ margin)', 2.0, 1, False), ('2~fJ, batch 1', 2.0, 1, True),
         ('0.2~fJ, CMOS $\\div2$', 0.2, 2, False), ('2~fJ, CMOS $\\div2$', 2.0, 2, False),
         ('0.2~fJ, CAM write $\\times2$', 0.2, 1, False, 2.0), ('2~fJ, CAM write $\\times2$', 2.0, 1, False, 2.0),
         ('0.2~fJ, CNN without conv.-pool fusion', 0.2, 1, False, 1.0, False),
         ('0.2~fJ, baselines at batch 256', 0.2, 1, False, 1.0, True, 256)]
rows = []
for o in out:
    seq = o['cnn8_nJ'] is not None
    st = seq_stats(o['dataset']) if seq else tu_stats(o['dataset'])
    rec = dict(dataset=o['dataset'], ref='CNN8' if seq else 'GIN8')
    for i, case in enumerate(CASES):
        lab, e, div, b1 = case[:4]; wr = case[4] if len(case) > 4 else 1.0
        setup(e, div, wr, case[5] if len(case) > 5 else True, case[6] if len(case) > 6 else None)
        ap, ref = costs(o, seq, st, b1)
        rec[f'case{i}'] = ref['total_pJ'] / ap['total_pJ']
    setup(0.2, 1)
    ap1, ref1 = costs(o, seq, st, True)
    rec['ap_latency_b1_us'] = ap1['cycles_per_batch'] / H.F_AP * 1e6
    rec['ref_latency_us'] = ref1['macs'] / H.MAC_PER_CYCLE / H.F_CLK * 1e6
    rec['array_kbit'] = H.R_ROWS * o['F'] / 1e3
    rec['area_mm2'] = H.R_ROWS * o['F'] * H.AREA_PER_BIT_MM2
    rows.append(rec)
H.E.update(BASE)
json.dump(dict(cases=[c[0] for c in CASES], rows=rows), open(f'{R}/hw_sensitivity.json', 'w'), indent=1)


def rng(key, sel):
    v = [r[key] for r in rows if sel(r)]
    return min(v), max(v)


def fmt(a, b, d):
    return f'{a:.{d}f}--{b:.{d}f}$\\times$'


lines = [r'\begin{tabular}{lcc}', r'\toprule', r'AP compare energy, assumption & TU: GIN8/AP & Motifs: CNN8/AP \\',
         r'\midrule']
for i, case in enumerate(CASES):
    lab = case[0]
    t = rng(f'case{i}', lambda r: r['ref'] == 'GIN8'); m = rng(f'case{i}', lambda r: r['ref'] == 'CNN8')
    lines.append(f'{lab} & {fmt(*t, 0)} & {fmt(*m, 1)} \\\\')
lines.append(r'\midrule')
la = rng('ap_latency_b1_us', lambda r: True)
lt = rng('ref_latency_us', lambda r: r['ref'] == 'GIN8'); lm = rng('ref_latency_us', lambda r: r['ref'] == 'CNN8')
lines.append(f'Latency, batch 1 ($\\mu$s): AP at 125~MHz & \\multicolumn{{2}}{{c}}{{{la[0]:.1f}--{la[1]:.1f}}} \\\\')
lines.append(f'Latency, batch 1 ($\\mu$s): baseline at 1~GHz & {lt[0]:.1f}--{lt[1]:.1f} & {lm[0]:.2f}--{lm[1]:.2f} \\\\')
ar = rng('area_mm2', lambda r: True)
lines.append(f'AP array area, 4096 rows (mm$^2$) & \\multicolumn{{2}}{{c}}{{{ar[0]:.2f}--{ar[1]:.2f}}} \\\\')
lines += [r'\bottomrule', r'\end{tabular}']
open(f'{R}/tab_sens.tex', 'w').write('\n'.join(lines))
print('\n'.join(lines))
