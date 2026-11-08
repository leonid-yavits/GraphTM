# DNA motif tasks for the GraphTM study.
# Real data: promoter sets distributed with Umarov & Solovyev (PLoS ONE 2017),
# github.com/solovictor/CNNPromoterData (E. coli sigma70 from RegulonDB, B. subtilis from DBTBS,
# eukaryotic promoters from EPDnew). Two kinds of negatives:
#   native  - the non-promoter fragments shipped with the data (composition may differ);
#   shuf    - dinucleotide-preserving shuffles of the positives (Altschul-Erickson), so that
#             mono- and dinucleotide counts carry no class information.
# Synthetic: spaced motif pair; positives hold motif A and motif B at a fixed gap, negatives hold
# the same two motifs at a different random gap, so k-mer counts are uninformative.
import numpy as np
from sklearn.model_selection import StratifiedKFold

ROOT = './data_dl/promoters'
ALPHA = 'ACGT'


def read_fa(f):
    seqs, cur = [], []
    for l in open(f'{ROOT}/{f}'):
        l = l.strip()
        if l.startswith('>'):
            if cur:
                seqs.append(''.join(cur)); cur = []
        elif l:
            cur.append(l.upper())
    if cur:
        seqs.append(''.join(cur))
    return [s for s in seqs if set(s) <= set(ALPHA)]


def dinuc_shuffle(s, rng):
    """Altschul-Erickson dinucleotide shuffle via a random Eulerian path."""
    if len(s) < 3:
        return s
    edges = {}
    for a, b in zip(s[:-1], s[1:]):
        edges.setdefault(a, []).append(b)
    last = s[-1]
    while True:
        # Wilson's algorithm
        in_tree = {last}
        nxt = {}
        ok = True
        for v in edges:
            u = v
            while u not in in_tree:
                if u not in edges:
                    ok = False; break
                nxt[u] = edges[u][rng.integers(len(edges[u]))]
                u = nxt[u]
            if not ok:
                break
            u = v
            while u not in in_tree:
                in_tree.add(u); u = nxt[u]
        if ok:
            break
    lists = {}
    for v, out in edges.items():
        out = list(out)
        if v in nxt:
            out.remove(nxt[v])
            rng.shuffle(out)
            out.append(nxt[v])
        else:
            rng.shuffle(out)
        lists[v] = out
    res, u = [s[0]], s[0]
    ptr = {v: 0 for v in lists}
    for _ in range(len(s) - 1):
        b = lists[u][ptr[u]]; ptr[u] += 1
        res.append(b); u = b
    return ''.join(res)


def synthetic_spacing(n=3000, L=100, gap=10, seed=0):
    rng = np.random.default_rng(seed)
    A, B = 'TTGACA', 'TATAAT'
    seqs, y = [], []
    for i in range(n):
        s = list(rng.choice(list(ALPHA), size=L))
        lab = i % 2
        g = gap if lab == 1 else int(rng.choice([g for g in range(2, 25) if abs(g - gap) > 2]))
        start = int(rng.integers(0, L - len(A) - g - len(B)))
        s[start:start + 6] = A
        s[start + 6 + g:start + 12 + g] = B
        seqs.append(''.join(s)); y.append(lab)
    return seqs, np.array(y)


def task(name, seed=0, max_per_class=None):
    rng = np.random.default_rng(seed)
    spec = {
        'Ecoli-native': ('Ecoli_prom.fa', 'Ecoli_non_prom.fa'),
        'Ecoli-shuf': ('Ecoli_prom.fa', None),
        'Bsub-native': ('Bacillus_prom.fa', 'Bacillus_non_prom.fa'),
        'MouseTATA-native': ('Mouse_tata_dbtss.fa', 'Mouse_nonprom.fa'),
        'MouseTATA-shuf': ('Mouse_tata_dbtss.fa', None),
        'HumanNonTATA-shuf': ('human_non_tata.fa', None),
    }
    if name == 'Synth-spacing':
        return synthetic_spacing(seed=seed)
    pf, nf = spec[name]
    pos = read_fa(pf)
    if max_per_class and len(pos) > max_per_class:
        pos = [pos[i] for i in rng.choice(len(pos), max_per_class, replace=False)]
    if nf is None:
        neg = [dinuc_shuffle(s, rng) for s in pos]
    else:
        neg = read_fa(nf)
        L = len(pos[0])
        neg = [s for s in neg if len(s) == L] or [s[:L] for s in neg]
        cap = max_per_class or len(neg)
        if len(neg) > cap:
            neg = [neg[i] for i in rng.choice(len(neg), cap, replace=False)]
    seqs = pos + neg
    y = np.array([1] * len(pos) + [0] * len(neg))
    return seqs, y


def folds(y, k=5, seed=0):
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


TASKS = ['Synth-spacing', 'Ecoli-shuf', 'Ecoli-native', 'Bsub-native', 'MouseTATA-shuf',
         'MouseTATA-native', 'HumanNonTATA-shuf']
CAP = {'MouseTATA-native': 1354, 'HumanNonTATA-shuf': 1500}

if __name__ == '__main__':
    from collections import Counter
    rng = np.random.default_rng(1)
    s = 'ACGTTGACAACGTATAATGGCC'
    t = dinuc_shuffle(s, rng)
    pairs = lambda x: Counter(zip(x[:-1], x[1:]))
    assert pairs(s) == pairs(t) and s[0] == t[0] and s[-1] == t[-1], (s, t)
    for n in TASKS:
        seqs, y = task(n, max_per_class=CAP.get(n))
        print(n, len(seqs), int(y.sum()), len(seqs[0]))
