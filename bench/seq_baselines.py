# Baselines for the DNA motif tasks (5-fold stratified CV, 10% inner validation):
#   Comp-LR   logistic regression on nucleotide composition (the "bag-of-labels" baseline)
#   kmer-LR   logistic regression on k-mer counts, k in {2,...,6} chosen on validation
#   PosOH-LR  logistic regression on the flattened one-hot sequence (a linear, PWM-like model)
#   CNN       1-D CNN (conv 64 x 12, ReLU, global max pool, dense), DeepBind-style
#   CNN-pos   conv 64 x 12, max-pool 4, flatten, dense: a position-aware CNN
#   CNN24     same with filter width 24 (receptive field covers the synthetic motif pair)
#   GIN       GIN on the path graph of the sequence (one-hot nucleotide node features)
import sys, json, os, time, itertools
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, './bench')
from seqdata import task, folds, CAP
from data import inner_split

torch.set_num_threads(1)
LOG = './results/seq_baselines.jsonl'
IDX = {c: i for i, c in enumerate('ACGT')}


def log(r):
    with open(LOG, 'a') as f:
        f.write(json.dumps(r) + '\n')


def done(name, model):
    if not os.path.exists(LOG):
        return set()
    return {json.loads(l)['fold'] for l in open(LOG)
            if json.loads(l)['dataset'] == name and json.loads(l)['model'] == model}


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


def fit_lr(Xtr, ytr, Xva, yva):
    best = (-1, None)
    for C in [1e-3, 1e-2, 1e-1, 1, 10]:
        clf = LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr)
        a = clf.score(Xva, yva)
        if a > best[0]:
            best = (a, clf)
    return best


class CNNPos(nn.Module):
    """Position-aware CNN: conv 64 x 12, ReLU, max-pool 4, flatten, dense (keeps coarse position)."""
    def __init__(self, L, nf=64, w=12, pool=4):
        super().__init__()
        self.conv = nn.Conv1d(4, nf, w); self.pool = nn.MaxPool1d(pool)
        n = nf * ((L - w + 1) // pool)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(n, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x):
        return self.fc(self.pool(F.relu(self.conv(x))).flatten(1))


class CNN(nn.Module):
    def __init__(self, nf=64, w=12):
        super().__init__()
        self.conv = nn.Conv1d(4, nf, w)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(nf, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x):
        return self.fc(F.relu(self.conv(x)).max(dim=2).values)


def train_torch(model, Xtr, ytr, Xva, yva, Xte, yte, epochs=60, graph=False, loaders=None):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3 if not graph else 1e-2, weight_decay=1e-5)
    best = (-1, 0, 0); t0 = time.time()
    if not graph:
        Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr)
        Xva_t, Xte_t = torch.tensor(Xva), torch.tensor(Xte)
    for ep in range(epochs):
        model.train()
        if graph:
            for d in loaders[0]:
                opt.zero_grad(); F.cross_entropy(model(d), d.y).backward(); opt.step()
        else:
            perm = torch.randperm(len(ytr_t))
            for b in range(0, len(perm), 64):
                idx = perm[b:b + 64]
                opt.zero_grad(); F.cross_entropy(model(Xtr_t[idx]), ytr_t[idx]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            if graph:
                a_va = acc_loader(model, loaders[1])
            else:
                a_va = (model(Xva_t).argmax(1).numpy() == yva).mean()
            if a_va > best[0]:
                a_te = acc_loader(model, loaders[2]) if graph else (model(Xte_t).argmax(1).numpy() == yte).mean()
                best = (float(a_va), float(a_te), ep)
    return best, time.time() - t0


def acc_loader(model, loader):
    c = n = 0
    for d in loader:
        c += (model(d).argmax(1) == d.y).sum().item(); n += d.y.numel()
    return c / n


def run(name, models):
    seqs, y = task(name, max_per_class=CAP.get(name))
    F5 = folds(y)
    OH = onehot(seqs)
    K = {k: kmer_counts(seqs, k) for k in range(2, 7)} if 'kmer-LR' in models else {}
    comp = OH.sum(2)
    if 'GIN' in models:
        from torch_geometric.data import Data
        from torch_geometric.loader import DataLoader
        import run_baselines as rb
        L = len(seqs[0])
        src = list(range(L - 1)) + list(range(1, L)); dst = list(range(1, L)) + list(range(L - 1))
        ei = torch.tensor([src, dst])
        gdata = [Data(x=torch.tensor(OH[i].T), edge_index=ei, y=torch.tensor([int(y[i])])) for i in range(len(y))]
    for m in models:
        skip = done(name, m)
        for f, (trf, te) in enumerate(F5):
            if f in skip:
                continue
            tr, va = inner_split(trf, y, seed=f)
            t0 = time.time(); rec = dict(dataset=name, model=m, fold=f)
            if m == 'Comp-LR':
                a, clf = fit_lr(comp[tr], y[tr], comp[va], y[va])
                rec.update(val=a, test=float(clf.score(comp[te], y[te])), params=int(clf.coef_.size + 1))
            elif m == 'kmer-LR':
                best = (-1, None, None)
                for k, X in K.items():
                    a, clf = fit_lr(X[tr], y[tr], X[va], y[va])
                    if a > best[0]:
                        best = (a, clf, k)
                a, clf, k = best
                rec.update(val=a, test=float(clf.score(K[k][te], y[te])), k=k, params=int(clf.coef_.size + 1))
            elif m == 'PosOH-LR':
                X = OH.reshape(len(y), -1)
                a, clf = fit_lr(X[tr], y[tr], X[va], y[va])
                rec.update(val=a, test=float(clf.score(X[te], y[te])), params=int(clf.coef_.size + 1))
            elif m == 'CNN-posR':
                # restart rule: retrain with a new seed (up to 3 tries) if validation accuracy
                # does not exceed the validation majority rate by 2 points (failed training)
                maj = max(np.mean(y[va]), 1 - np.mean(y[va]))
                best = None
                for tri in range(3):
                    torch.manual_seed(f + 100 * tri)
                    model = CNNPos(OH.shape[2])
                    (a, at, ep), tt = train_torch(model, OH[tr], y[tr], OH[va], y[va], OH[te], y[te])
                    if best is None or a > best[0]:
                        best = (a, at, ep, tri)
                    if a > maj + 0.02:
                        break
                a, at, ep, tri = best
                rec.update(val=a, test=at, epoch=ep, restarts=tri, params=sum(p.numel() for p in model.parameters()))
            elif m in ('CNN', 'CNN24', 'CNN-pos'):
                torch.manual_seed(f)
                model = CNNPos(OH.shape[2]) if m == 'CNN-pos' else CNN(w=12 if m == 'CNN' else 24)
                (a, at, ep), tt = train_torch(model, OH[tr], y[tr], OH[va], y[va], OH[te], y[te])
                rec.update(val=a, test=at, epoch=ep, params=sum(p.numel() for p in model.parameters()))
            elif m == 'GIN':
                torch.manual_seed(f)
                model = rb.GIN(4, 2)
                ld = (DataLoader([gdata[i] for i in tr], batch_size=64, shuffle=True),
                      DataLoader([gdata[i] for i in va], batch_size=256),
                      DataLoader([gdata[i] for i in te], batch_size=256))
                (a, at, ep), tt = train_torch(model, None, None, None, y[va], None, y[te], epochs=60, graph=True, loaders=ld)
                rec.update(val=a, test=at, epoch=ep, params=sum(p.numel() for p in model.parameters()))
            rec['train_time_s'] = time.time() - t0
            rec['model_bits'] = 32 * rec['params']
            log(rec)
            print(name, m, f, round(rec['val'], 3), round(rec['test'], 3), flush=True)


if __name__ == '__main__':
    for name in sys.argv[1].split(','):
        run(name, sys.argv[2].split(','))
