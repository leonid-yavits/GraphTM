# Baselines on the GIN 10-fold splits: GIN, GCN, GraphSAGE (PyTorch Geometric),
# WL-subtree kernel SVM, and a structure-agnostic bag-of-tags logistic regression.
# Protocol (identical for every model): for each outer fold, 10% of the training fold
# (stratified) is held out for model selection; the selected model is scored once on the
# outer test fold. Results are appended to a JSONL log after every fold.
import sys, time, json, os
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, GCNConv, SAGEConv, global_add_pool, global_mean_pool
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from collections import Counter
sys.path.insert(0, './bench')
from data import load, inner_split

LOG = './results/baselines.jsonl'
os.makedirs(os.path.dirname(LOG), exist_ok=True)
torch.set_num_threads(1)


def log(rec):
    with open(LOG, 'a') as f:
        f.write(json.dumps(rec) + '\n')


def to_pyg(graphs, V):
    out = []
    for g in graphs:
        src = [u for u, a in enumerate(g['adj']) for v in a]
        dst = [v for u, a in enumerate(g['adj']) for v in a]
        x = F.one_hot(torch.tensor(g['tags']), V).float()
        out.append(Data(x=x, edge_index=torch.tensor([src, dst], dtype=torch.long).reshape(2, -1),
                        y=torch.tensor([g['y']])))
    return out


class GIN(nn.Module):
    # Xu et al., ICLR 2019: GIN-0 style, 2-layer MLPs with BN, sum readout of every layer
    def __init__(self, din, K, h=64, layers=5, drop=0.5):
        super().__init__()
        self.convs, self.bns = nn.ModuleList(), nn.ModuleList()
        for i in range(layers - 1):
            mlp = nn.Sequential(nn.Linear(din if i == 0 else h, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Linear(h, h))
            self.convs.append(GINConv(mlp, train_eps=False)); self.bns.append(nn.BatchNorm1d(h))
        self.lins = nn.ModuleList([nn.Linear(din, K)] + [nn.Linear(h, K) for _ in range(layers - 1)])
        self.drop = drop

    def forward(self, d):
        x, ei, b = d.x, d.edge_index, d.batch
        hs = [x]
        for conv, bn in zip(self.convs, self.bns):
            x = F.relu(bn(conv(x, ei))); hs.append(x)
        return sum(F.dropout(lin(global_add_pool(h, b)), self.drop, self.training) for h, lin in zip(hs, self.lins))


class GCNSAGE(nn.Module):
    def __init__(self, din, K, conv='gcn', h=64, layers=3, drop=0.5):
        super().__init__()
        C = GCNConv if conv == 'gcn' else SAGEConv
        self.convs = nn.ModuleList([C(din if i == 0 else h, h) for i in range(layers)])
        self.head = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, K))

    def forward(self, d):
        x, ei, b = d.x, d.edge_index, d.batch
        for c in self.convs:
            x = F.relu(c(x, ei))
        return self.head(torch.cat([global_mean_pool(x, b), global_add_pool(x, b)], 1))


def acc(model, loader):
    model.eval(); c = n = 0
    with torch.no_grad():
        for d in loader:
            c += (model(d).argmax(1) == d.y).sum().item(); n += d.y.numel()
    return c / n


def done_folds(name, model):
    if not os.path.exists(LOG):
        return set()
    out = set()
    for l in open(LOG):
        r = json.loads(l)
        if r['dataset'] == name and r['model'] == model:
            out.add(r['fold'])
    return out


def run_gnn(name, kind, data, y, V, K, folds, epochs, seed=0, bs=32):
    skip = done_folds(name, kind)
    for f, (trf, te) in enumerate(folds):
        if f in skip:
            continue
        tr, va = inner_split(trf, y, seed=f)
        torch.manual_seed(seed + f); np.random.seed(seed + f)
        # kind = BASE[-hHLL][-lr3]; defaults: GIN h64 L5, GCN/SAGE h64 L3, lr 1e-2
        parts = kind.split('-'); base = parts[0]
        h, L = (64, 5) if base == 'GIN' else (64, 3)
        lr = 0.01
        for p in parts[1:]:
            if p.startswith('h') and 'L' in p:
                h, L = int(p[1:p.index('L')]), int(p[p.index('L') + 1:])
            elif p == 'lr3':
                lr = 0.001
        if base == 'GIN':
            model = GIN(V, K, h=h, layers=L)
        else:
            model = GCNSAGE(V, K, conv='gcn' if base == 'GCN' else 'sage', h=h, layers=L)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sch = torch.optim.lr_scheduler.StepLR(opt, max(10, min(50, epochs // 2)), 0.5)
        ltr = DataLoader([data[i] for i in tr], batch_size=bs, shuffle=True)
        lva = DataLoader([data[i] for i in va], batch_size=128)
        lte = DataLoader([data[i] for i in te], batch_size=128)
        best = (-1, 0, 0); t0 = time.time()
        for ep in range(epochs):
            model.train()
            for d in ltr:
                opt.zero_grad(); loss = F.cross_entropy(model(d), d.y); loss.backward(); opt.step()
            sch.step()
            a_va = acc(model, lva)
            if a_va > best[0]:
                best = (a_va, acc(model, lte), ep)
        t_train = time.time() - t0
        # single-thread inference latency over the test fold, batch of 1 graph
        torch.set_num_threads(1); model.eval(); l1 = DataLoader([data[i] for i in te], batch_size=1)
        t1 = time.time()
        with torch.no_grad():
            for d in l1:
                model(d)
        lat = (time.time() - t1) / len(te); torch.set_num_threads(1)
        params = sum(p.numel() for p in model.parameters())
        log(dict(dataset=name, model=kind, fold=f, val=best[0], test=best[1], epoch=best[2],
                 train_time_s=t_train, infer_ms_per_graph=lat * 1e3, params=params, model_bits=params * 32,
                 epochs=epochs, batch=bs))
        print(name, kind, f, best, f'{t_train:.0f}s', flush=True)


def wl_features(graphs, h):
    cols = [list(g['tags']) for g in graphs]
    feats = [Counter(('0', c) for c in col) for col in cols]
    table = {}
    for it in range(1, h + 1):
        new = []
        for g, c, ft in zip(graphs, cols, feats):
            nc = [table.setdefault((c[u], tuple(sorted(c[v] for v in g['adj'][u]))), len(table)) for u in range(len(c))]
            ft.update((str(it), x) for x in nc); new.append(nc)
        cols = new
    return feats


def run_wl(name, graphs, y, folds):
    if len(done_folds(name, 'WL-SVM')) == 10:
        return
    feats_h = {}
    for h in range(0, 6):
        fe = wl_features(graphs, h)
        keys = {k: i for i, k in enumerate({k for f in fe for k in f})}
        from scipy.sparse import csr_matrix
        r_, c_, v_ = [], [], []
        for i, f in enumerate(fe):
            for k, v in f.items():
                r_.append(i); c_.append(keys[k]); v_.append(v)
        M = csr_matrix((v_, (r_, c_)), shape=(len(graphs), len(keys)), dtype=np.float64)
        Kmat = (M @ M.T).toarray(); d = np.sqrt(np.diag(Kmat)); feats_h[h] = (Kmat / np.outer(d, d), M)
    for f, (trf, te) in enumerate(folds):
        tr, va = inner_split(trf, y, seed=f); best = (-1, None); t0 = time.time()
        for h in feats_h:
            Km = feats_h[h][0]
            for C in [1e-2, 1e-1, 1, 10, 100]:
                clf = SVC(kernel='precomputed', C=C).fit(Km[np.ix_(tr, tr)], y[tr])
                a = clf.score(Km[np.ix_(va, tr)], y[va])
                if a > best[0]:
                    best = (a, (h, C), clf)
        (h, C), clf = best[1], best[2]
        Km = feats_h[h][0]
        t_train = time.time() - t0
        a_te = clf.score(Km[np.ix_(te, tr)], y[te])
        log(dict(dataset=name, model='WL-SVM', fold=f, val=best[0], test=a_te, h=h, C=C,
                 train_time_s=t_train, n_support=int(clf.n_support_.sum()),
                 wl_feature_dim=int(feats_h[h][1].shape[1])))
        print(name, 'WL', f, best[0], a_te, (h, C), flush=True)


def run_bag_tree(name, graphs, y, V, folds, kind):
    """Random forest or gradient boosting on label + degree histograms (same features as Bag+deg LR)."""
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    tag = f'BagOfTagsDeg-{kind}'
    if len(done_folds(name, tag)) == 10:
        return
    M = np.zeros((len(graphs), V + 11))
    for i, g in enumerate(graphs):
        for u, t in enumerate(g['tags']):
            M[i, t] += 1
            M[i, V + min(len(g['adj'][u]), 10)] += 1
    for f, (trf, te) in enumerate(folds):
        tr, va = inner_split(trf, y, seed=f); best = (-1, None)
        grid = [dict(max_features=m) for m in ('sqrt', 0.5)] if kind == 'RF' else [dict(learning_rate=l) for l in (0.05, 0.1)]
        for hp in grid:
            clf = (RandomForestClassifier(500, random_state=f, n_jobs=1, **hp) if kind == 'RF'
                   else HistGradientBoostingClassifier(max_iter=300, random_state=f, **hp)).fit(M[tr], y[tr])
            a = clf.score(M[va], y[va])
            if a > best[0]:
                best = (a, clf)
        log(dict(dataset=name, model=tag, fold=f, val=best[0], test=best[1].score(M[te], y[te])))


def run_bag(name, graphs, y, V, folds, with_degree=False):
    tag = 'BagOfTagsDeg-LR' if with_degree else 'BagOfTags-LR'
    if len(done_folds(name, tag)) == 10:
        return
    M = np.zeros((len(graphs), V + (11 if with_degree else 0)))
    for i, g in enumerate(graphs):
        for u, t in enumerate(g['tags']):
            M[i, t] += 1
            if with_degree:
                M[i, V + min(len(g['adj'][u]), 10)] += 1
    for f, (trf, te) in enumerate(folds):
        tr, va = inner_split(trf, y, seed=f); best = (-1, None)
        for C in [1e-2, 1e-1, 1, 10, 100]:
            clf = LogisticRegression(C=C, max_iter=5000).fit(M[tr], y[tr])
            a = clf.score(M[va], y[va])
            if a > best[0]:
                best = (a, clf)
        log(dict(dataset=name, model=tag, fold=f, val=best[0], test=best[1].score(M[te], y[te]),
                 params=int(best[1].coef_.size + best[1].intercept_.size)))


if __name__ == '__main__':
    datasets = sys.argv[1].split(',')
    models = sys.argv[2].split(',')
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 150
    bs = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    for name in datasets:
        graphs, y, V, K, folds = load(name)
        data = to_pyg(graphs, V)
        for m in models:
            if m.split('-')[0] in ('GIN', 'GCN', 'SAGE'):
                run_gnn(name, m, data, y, V, K, folds, epochs, bs=bs)
            elif m == 'WL':
                run_wl(name, graphs, y, folds)
            elif m == 'BAG':
                run_bag(name, graphs, y, V, folds)
            elif m == 'BAGDEG':
                run_bag(name, graphs, y, V, folds, with_degree=True)
            elif m in ('BAGDEG-RF', 'BAGDEG-GBM'):
                run_bag_tree(name, graphs, y, V, folds, m.split('-')[1])
