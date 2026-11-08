# Split-level tests of the -10 match rate on E. coli (lenient rule, top-20 promoter clauses).
#  - real versus clause-shuffle null and versus the best decoy (TAATAT): one-sided Wilcoxon signed-rank
#    over the 15 splits, and the counts of splits above, tied, and below;
#  - splits with at least one match, real versus permuted-label models: one-sided Fisher exact test over
#    the 15 splits and, because the 15 splits of three repetitions reuse the same sequences, within each
#    repetition (5 disjoint test folds) separately.
import json, sys, os
import numpy as np
from scipy.stats import wilcoxon, fisher_exact
sys.path.insert(0, './bench'); sys.path.insert(0, './cpugtm')
from interp_eval import parse, matches_k, null_rates, BOXES, R
from nested_sel import selected

out = {}
for t in ('Ecoli-shuf', 'Ecoli-native'):
    recs = selected(t)
    perm = [json.loads(l) for l in open(f'{R}/interp_perm/{t}.jsonl')]
    rng = np.random.default_rng(0)
    st = BOXES['-10'][1]
    real = np.array([np.mean([matches_k(*parse(cl, None), '-10', 3) for cl in r['clauses']]) for r in recs])
    shuf = np.array([null_rates(r['clauses'], rng, 'perm', n=100, kmin=3)['-10'] for r in recs])
    dec = np.array([np.mean([matches_k(*parse(cl, None), ('TAATAT', st), 3) for cl in r['clauses']]) for r in recs])
    rp = np.array([np.mean([matches_k(*parse(cl, None), '-10', 3) for cl in r['clauses']]) for r in perm])
    reps = [r.get('rep', i // 5) for i, r in enumerate(recs)]
    preps = [r.get('rep', i // 5) for i, r in enumerate(perm)]
    per_rep = {}
    for k in sorted(set(reps)):
        a = int(sum((real[i] > 0) for i in range(len(recs)) if reps[i] == k))
        n = sum(1 for x in reps if x == k)
        b = int(sum((rp[i] > 0) for i in range(len(perm)) if preps[i] == k))
        m = sum(1 for x in preps if x == k)
        per_rep[str(k)] = dict(real_any=a, n=n, perm_any=b, m=m,
                               p_fisher=float(fisher_exact([[a, n - a], [b, m - b]], alternative='greater')[1]))
    out[t] = dict(real=float(real.mean()), shuf=float(shuf.mean()), dec=float(dec.mean()),
                  p_vs_shuffle=float(wilcoxon(real, shuf, alternative='greater').pvalue),
                  p_vs_decoy=float(wilcoxon(real, dec, alternative='greater', zero_method='wilcox').pvalue),
                  n_real_gt_shuf=int((real > shuf).sum()), n_real_gt_dec=int((real > dec).sum()),
                  n_tie=int(np.isclose(real, dec).sum()), n_real_lt_dec=int((real < dec - 1e-12).sum()),
                  real_any=int((real > 0).sum()), perm_any=int((rp > 0).sum()), per_rep=per_rep)
a = out['Ecoli-shuf']['real_any']; b = out['Ecoli-shuf']['perm_any']
out['fisher_15_0'] = float(fisher_exact([[a, 15 - a], [b, 15 - b]], alternative='greater')[1])
json.dump(out, open(f'{R}/interp_tests.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
