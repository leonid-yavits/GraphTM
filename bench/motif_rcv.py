# Repeated, grouped cross-validation on the DNA motif tasks (journal protocol).
#  - 3 repetitions x 5 folds (StratifiedKFold / StratifiedGroupKFold with random_state = rep).
#  - Shuffled-negative tasks: each positive and its dinucleotide-shuffled twin share a group, so they
#    always fall in the same fold and in the same inner split.
#  - 10% inner validation split (grouped where applicable) for epoch / C / k selection.
#  - Model seed = 1000 * rep + fold. Test scores are stored for AUROC, MCC, and F1.
# Usage: motif_rcv.py <task[,task...]> <model[,model...]> [reps]
import sys, os, json, time, itertools
import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
sys.path.insert(0, './cpugtm'); sys.path.insert(0, './bench')
from seqdata import task, CAP

OUT = './results/rcv'
os.makedirs(f'{OUT}/preds', exist_ok=True)
SHUF = {'Ecoli-shuf', 'MouseTATA-shuf', 'HumanNonTATA-shuf'}
IDX = {c: i for i, c in enumerate('ACGT')}


def groups_for(name, y):
    n = len(y)
    if name in SHUF:                 # seqs = pos + twins, twin i belongs to positive i
        npos = int(y.sum())
        return np.arange(n) % npos
    return np.arange(n)


def splits(name, y, rep):
    g = groups_for(name, y)
    cv = (StratifiedGroupKFold(5, shuffle=True, random_state=rep) if name in SHUF
          else StratifiedKFold(5, shuffle=True, random_state=rep))
    return list(cv.split(np.zeros(len(y)), y, g)), g


def inner(trf, y, g, seed, frac=0.1):
    """Hold out ~10% of the training groups, stratified by label of the group's first member."""
    rng = np.random.default_rng(seed)
    ug = np.unique(g[trf]); first = {}
    for i in trf:
        first.setdefault(g[i], y[i])
    val_g = []
    for c in (0, 1):
        gs = np.array([u for u in ug if first[u] == c])
        if len(gs):
            val_g.extend(rng.choice(gs, size=max(1, int(round(frac * len(gs)))), replace=False))
    vm = np.isin(g[trf], np.array(val_g))
    return trf[~vm], trf[vm]


def onehot(seqs):
    X = np.zeros((len(seqs), 4, len(seqs[0])), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, c in enumerate(s):
            X[i, IDX[c], j] = 1
    return X


def kmer_counts(seqs, k):
    D = {''.join(p): i for i, p in enumerate(itertools.product('ACGT', repeat=k))}
    X = np.zeros((len(seqs), len(D)), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j in range(len(s) - k + 1):
            X[i, D[s[j:j + k]]] += 1
    return X


def gkm_counts(seqs, l, k):
    """Gapped k-mer counts (Ghandi et al., 2014): for every window of length l and every choice of k
    informative positions, count the k-letter word at those positions (l=k gives plain k-mers)."""
    idx = np.array([[IDX[c] for c in s] for s in seqs], dtype=np.int64)
    n, L = idx.shape
    masks = list(itertools.combinations(range(l), k))
    X = np.zeros((n, len(masks) * 4 ** k), dtype=np.float32)
    pw = 4 ** np.arange(k)
    rows = np.arange(n)
    for mi, m in enumerate(masks):
        off = mi * 4 ** k
        for st in range(L - l + 1):
            code = (idx[:, [st + j for j in m]] * pw).sum(1)
            np.add.at(X, (rows, off + code), 1)
    return X


# Knowledge-based consensus scan (Cons-LR, revision Dec 2026): mismatch-tolerant IUPAC scan of the known
# promoter elements, followed by logistic regression. Bacterial (sigma70 / sigmaA): -35 TTGACA and -10 TATAAT
# (Harley and Reynolds, 1987), spacer 15 to 19 nt; index 0 is position -60. Eukaryotic: TATA box TATAWAWR
# (Bucher, 1990) and initiator YYANWYY (Javahery et al., 1994); index 0 is position -200.
IUPAC = {'A': 'A', 'C': 'C', 'G': 'G', 'T': 'T', 'W': 'AT', 'R': 'AG', 'Y': 'CT', 'N': 'ACGT'}
CONS = {'bact': dict(off=-60, motifs=[('TTGACA', -35), ('TATAAT', -12)], pair=True),
        'euk': dict(off=-200, motifs=[('TATAWAWR', -31), ('YYANWYY', -2)], pair=False)}


def motif_scores(seqs, motif):
    """(n, L - len + 1) number of motif positions whose IUPAC set contains the sequence letter."""
    idx = np.array([[IDX[c] for c in s_] for s_ in seqs], dtype=np.int64)
    n, L = idx.shape; m = len(motif)
    ok = np.array([[c in IUPAC[ch] for c in 'ACGT'] for ch in motif])      # (m, 4)
    out = np.zeros((n, L - m + 1), dtype=np.int64)
    for j in range(m):
        out += ok[j][idx[:, j:L - m + 1 + j]]
    return out


def cons_features(name, seqs):
    kind = 'bact' if name.startswith(('Ecoli', 'Bsub')) else 'euk'
    c = CONS[kind]; feats = []; sc = []
    for motif, pos in c['motifs']:
        S = motif_scores(seqs, motif); st = pos - c['off']
        feats += [S.max(1), S[:, max(0, st - 4):st + 5].max(1)]; sc.append(S)
    if c['pair']:
        a, b = sc; best = np.zeros(len(seqs), dtype=np.int64)
        for sp in range(15, 20):
            d = 6 + sp
            best = np.maximum(best, (a[:, :a.shape[1] - d] + b[:, d:d + a.shape[1] - d]).max(1))
        feats.append(best)
    X = np.stack(feats, 1).astype(np.float32)
    return X


def gkm_kernel(X):
    """Normalized linear kernel on gapped k-mer counts, the gkm-SVM kernel for these (l, k)."""
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    return Xn @ Xn.T


def pick(models_and_scores):
    return max(models_and_scores, key=lambda t: t[0])


# ---------------------------------------------------------------- torch models
def torch_models():
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.set_num_threads(1)

    class CNN(nn.Module):
        def __init__(self, nf=64, w=12):
            super().__init__()
            self.conv = nn.Conv1d(4, nf, w)
            self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(nf, 32), nn.ReLU(), nn.Linear(32, 2))

        def forward(self, x):
            return self.fc(F.relu(self.conv(x)).max(dim=2).values)

    class CNNPos(nn.Module):
        def __init__(self, L, nf=64, w=12, pool=4):
            super().__init__()
            self.conv = nn.Conv1d(4, nf, w); self.pool = nn.MaxPool1d(pool)
            n = nf * ((L - w + 1) // pool)
            self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(n, 32), nn.ReLU(), nn.Linear(32, 2))

        def forward(self, x):
            return self.fc(self.pool(F.relu(self.conv(x))).flatten(1))

    class DeePromoter(nn.Module):
        """Oubounyt et al., Front. Genet. 2019: parallel convolutions (kernels 27, 14, 7; 27 and 14
        for TATA promoters), max-pool 6, dropout 0.5, concatenation, BiLSTM(32), dropout 0.5,
        dense 128, dropout 0.5. The filter count is not stated in the paper; we use 32 per branch."""
        def __init__(self, L, kernels, nf=32):
            super().__init__()
            self.convs = nn.ModuleList([nn.Conv1d(4, nf, k) for k in kernels])
            self.pool = nn.MaxPool1d(6); self.drop = nn.Dropout(0.5)
            T = sum((L - k + 1) // 6 for k in kernels)
            self.lstm = nn.LSTM(nf, 32, batch_first=True, bidirectional=True)
            self.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(T * 64, 128), nn.ReLU(), nn.Dropout(0.5),
                                    nn.Linear(128, 2))

        def forward(self, x):
            h = torch.cat([self.drop(self.pool(F.relu(c(x)))) for c in self.convs], dim=2)  # (B, nf, T)
            o, _ = self.lstm(h.transpose(1, 2))
            return self.fc(o.flatten(1))

    def train(model, X, y, tr, va, te, epochs, lr=1e-3, bs=64):
        Xt = torch.tensor(X); yt = torch.tensor(y)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        best = dict(val=-1)
        for ep in range(epochs):
            model.train()
            perm = torch.tensor(tr)[torch.randperm(len(tr))]
            for b in range(0, len(perm), bs):
                idx = perm[b:b + bs]
                opt.zero_grad(); F.cross_entropy(model(Xt[idx]), yt[idx]).backward(); opt.step()
            model.eval()
            with torch.no_grad():
                a = float((model(Xt[va]).argmax(1).numpy() == y[va]).mean())
                if a > best['val']:
                    lo = model(Xt[te]).numpy()
                    best = dict(val=a, epoch=ep, score=(lo[:, 1] - lo[:, 0]))
        return best
    return torch, CNN, CNNPos, DeePromoter, train


# ---------------------------------------------------------------- GraphTM
def gtm_cfg(name, readout):
    rows = [json.loads(l) for l in open('./results/seq_gtm_select.jsonl')]
    tag = 'GraphTM-thr' if readout == 'thr' else 'GraphTM'
    c = [r for r in rows if r['dataset'] == name and r['model'] == tag]
    cfg = dict(sorted(c, key=lambda r: (-r['val'], r['cfg']['depth'], r['cfg']['w']))[0]['cfg'])
    if readout == 'thr':
        cfg['cap'] = -6          # six threshold levels, as in the main TU model
    return cfg


def run_gtm(seqs, y, tr, va, te, cfg, seed, dump=None):
    from seq_gtm import encode
    from cpu_tm import MultiClassGraphTsetlinMachineCPU as TM
    gtr = encode(seqs, tr, cfg['w'], cfg['pos'])
    gva = encode(seqs, va, cfg['w'], cfg['pos'], init_with=gtr)
    gte = encode(seqs, te, cfg['w'], cfg['pos'], init_with=gtr)
    tm = TM(cfg['C'], cfg['T'], cfg['s'], depth=cfg['depth'], one_hot_encoding=True,
            max_included_literals=cfg['mil'], readout_cap=cfg['cap'], seed=seed)
    best = dict(val=-1)
    for ep in range(20):
        tm.fit(gtr, y[tr], epochs=1, shuffle=True)
        a = float(np.mean(tm.predict(gva) == y[va]))
        if a > best['val']:
            sc = tm.score(gte)
            best = dict(val=a, epoch=ep, score=(sc[:, 1] - sc[:, 0]).astype(float),
                        included_literals=int(sum(int(x.sum()) for x in tm.include_counts())),
                        n_literals=int(tm.n_literals), max_abs_weight=int(np.abs(tm.clause_weights).max()))
            if dump is not None:
                best['clauses'] = clause_dump(tm, gtr, cfg)
    return best


def clause_dump(tm, gtr, cfg, top=20):
    inv = {v: k for k, v in gtr.symbol_id.items()}
    H = gtr.hypervector_size
    inc = np.unpackbits(np.ascontiguousarray(tm.ta_state[:, :, -1]).view(np.uint8), axis=1,
                        bitorder='little')[:, :2 * H]
    w = tm.clause_weights[1] - tm.clause_weights[0]
    out = []
    for c in np.argsort(-w)[:top]:
        out.append(dict(weight=int(w[c]), pos=[inv[i] for i in np.nonzero(inc[c, :H])[0]],
                        neg=[inv[i] for i in np.nonzero(inc[c, H:])[0]]))
    return out


# ---------------------------------------------------------------- main loop
def done(name, model):
    f = f'{OUT}/{name}_{model}.jsonl'
    return {(json.loads(l)['rep'], json.loads(l)['fold']) for l in open(f)} if os.path.exists(f) else set()


def run(name, model, reps):
    seqs, y = task(name, max_per_class=CAP.get(name))
    L = len(seqs[0])
    skip = done(name, model)
    need = [(r, f) for r in range(reps) for f in range(5) if (r, f) not in skip]
    if not need:
        return
    OH = onehot(seqs) if model in ('CNN', 'CNN24', 'CNN-pos', 'DeePromoter') else None
    K = {k: kmer_counts(seqs, k) for k in range(2, 7)} if model in ('kmer-LR', 'kmer-RF', 'kmer-GBM') else None
    if model == 'gkm-LR':
        K = {f'g{l}k{k}': gkm_counts(seqs, l, k) for l, k in ((6, 4), (8, 4))}
    if model == 'gkm-SVM':
        K = {f'g{l}k{k}': gkm_kernel(gkm_counts(seqs, l, k)) for l, k in ((6, 4), (8, 4))}
    if model in ('CNN', 'CNN24', 'CNN-pos', 'DeePromoter'):
        torch, CNN, CNNPos, DeePromoter, train = torch_models()
    for rep in range(reps):
        sp, g = splits(name, y, rep)
        for fold, (trf, te) in enumerate(sp):
            if (rep, fold) in skip:
                continue
            seed = 1000 * rep + fold
            tr, va = inner(trf, y, g, seed)
            t0 = time.time(); rec = dict(dataset=name, model=model, rep=rep, fold=fold)
            if model in ('Comp-LR', 'PosOH-LR', 'kmer-LR', 'gkm-LR'):
                feats = ({'comp': onehot(seqs).sum(2)} if model == 'Comp-LR' else
                         {'pos': onehot(seqs).reshape(len(y), -1)} if model == 'PosOH-LR' else
                         K if model == 'gkm-LR' else
                         {f'k{k}': X for k, X in K.items()})
                cands = []
                for fk, X in feats.items():
                    for C in [1e-3, 1e-2, 1e-1, 1, 10]:
                        clf = LogisticRegression(C=C, max_iter=3000).fit(X[tr], y[tr])
                        cands.append((clf.score(X[va], y[va]), fk, C, clf))
                a, fk, C, clf = pick(cands)
                rec.update(val=a, feat=fk, C=C, score=clf.decision_function(feats[fk][te]))
            elif model == 'gkm-SVM':
                from sklearn.svm import SVC
                cands = []
                for fk, G in K.items():
                    for C in [1e-2, 1e-1, 1, 10]:
                        clf = SVC(C=C, kernel='precomputed').fit(G[np.ix_(tr, tr)], y[tr])
                        cands.append((clf.score(G[np.ix_(va, tr)], y[va]), fk, C, clf))
                a, fk, C, clf = pick(cands)
                rec.update(val=a, feat=fk, C=C, n_sv=int(clf.n_support_.sum()),
                           score=clf.decision_function(K[fk][np.ix_(te, tr)]))
            elif model == 'Cons-LR':
                from sklearn.preprocessing import StandardScaler
                from sklearn.pipeline import make_pipeline
                X = cons_features(name, seqs); cands = []
                for C in [1e-3, 1e-2, 1e-1, 1, 10]:
                    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[tr], y[tr])
                    cands.append((clf.score(X[va], y[va]), C, clf))
                a, C, clf = pick(cands)
                rec.update(val=a, C=C, score=clf.decision_function(X[te]))
            elif model in ('kmer-RF', 'kmer-GBM'):
                cands = []
                for k in (3, 4, 5):
                    X = K[k]
                    clf = (RandomForestClassifier(500, n_jobs=1, random_state=seed) if model == 'kmer-RF'
                           else HistGradientBoostingClassifier(max_iter=300, random_state=seed))
                    clf.fit(X[tr], y[tr])
                    cands.append((clf.score(X[va], y[va]), k, clf))
                a, k, clf = pick(cands)
                rec.update(val=a, feat=f'k{k}', score=clf.predict_proba(K[k][te])[:, 1])
            elif model in ('CNN', 'CNN24'):
                torch.manual_seed(seed)
                b = train(CNN(w=12 if model == 'CNN' else 24), OH, y, tr, va, te, 60)
                rec.update(b)
            elif model == 'CNN-pos':
                maj = max(np.mean(y[va]), 1 - np.mean(y[va]))
                best = None
                for tri in range(3):          # restart rule for failed training
                    torch.manual_seed(seed + 100 * tri)
                    b = train(CNNPos(L), OH, y, tr, va, te, 60)
                    b['restarts'] = tri
                    if best is None or b['val'] > best['val']:
                        best = b
                    if b['val'] > maj + 0.02:
                        break
                rec.update(best)
            elif model == 'DeePromoter':
                torch.manual_seed(seed)
                ks = (27, 14) if 'TATA' in name and 'Non' not in name else (27, 14, 7)
                b = train(DeePromoter(L, ks), OH, y, tr, va, te, 30, bs=64)   # reduced budget, see paper
                rec.update(b)
            elif model in ('GraphTM', 'GraphTM-thr'):
                cfg = gtm_cfg(name, 'thr' if model.endswith('thr') else 'pub')
                b = run_gtm(seqs, y, tr, va, te, cfg, seed,
                            dump=True if name in ('Ecoli-shuf', 'Ecoli-native', 'Bsub-native') else None)
                rec.update(b); rec['cfg'] = cfg
            score = np.asarray(rec.pop('score'), dtype=float)
            pred = (score > 0).astype(int) if model not in ('kmer-RF', 'kmer-GBM') else (score > 0.5).astype(int)
            rec['test'] = float(np.mean(pred == y[te]))
            rec['train_time_s'] = time.time() - t0
            np.savez_compressed(f'{OUT}/preds/{name}_{model}_{rep}_{fold}.npz', idx=te, y=y[te], score=score,
                                pred=pred)
            with open(f'{OUT}/{name}_{model}.jsonl', 'a') as fh:
                fh.write(json.dumps(rec) + '\n')
            print(name, model, rep, fold, round(rec['val'], 3), round(rec['test'], 3),
                  f"{rec['train_time_s']:.0f}s", flush=True)


if __name__ == '__main__':
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    for name in sys.argv[1].split(','):
        for model in sys.argv[2].split(','):
            run(name, model, reps)
