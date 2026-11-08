# Loader for the TU graph-classification benchmarks in the format and 10-fold splits
# distributed with the GIN paper code (github.com/weihua916/powerful-gnns, dataset.zip).
import numpy as np

ROOT = './datasets/dataset'
SOCIAL = {'IMDBBINARY', 'IMDBMULTI', 'COLLAB', 'REDDITBINARY', 'REDDITMULTI5K'}


def load(name, max_degree_tag=None):
    """Returns graphs (list of dict: tags, adj list, label) and the 10 GIN folds.

    Node features follow the GIN convention: node tags for bioinformatics data,
    node degree as tag for social data. Tags are re-indexed to 0..V-1.
    """
    with open(f'{ROOT}/{name}/{name}.txt') as f:
        lines = f.read().split('\n')
    p = 0
    G = int(lines[p]); p += 1
    graphs, label_map, tag_map = [], {}, {}
    for _ in range(G):
        n, l = map(int, lines[p].split()); p += 1
        if l not in label_map:
            label_map[l] = len(label_map)
        tags, adj = [], []
        for j in range(n):
            row = lines[p].split(); p += 1
            m = int(row[1])
            nb = [int(x) for x in row[2:2 + m]]
            tags.append(int(row[0]))
            adj.append(nb)
        if name in SOCIAL:
            tags = [len(a) for a in adj]
        graphs.append({'tags': tags, 'adj': adj, 'y': label_map[l]})
    # symmetrise adjacency (files are undirected; guard against one-sided entries)
    for g in graphs:
        s = [set(a) for a in g['adj']]
        for u, a in enumerate(g['adj']):
            for v in a:
                s[v].add(u)
        for u in range(len(s)):
            s[u].discard(u)
        g['adj'] = [sorted(x) for x in s]
    alltags = sorted({t for g in graphs for t in g['tags']})
    if max_degree_tag is not None and name in SOCIAL:
        alltags = sorted({min(t, max_degree_tag) for t in alltags})
        for g in graphs:
            g['tags'] = [min(t, max_degree_tag) for t in g['tags']]
    tag_map = {t: i for i, t in enumerate(alltags)}
    for g in graphs:
        g['tags'] = [tag_map[t] for t in g['tags']]
    folds = []
    for k in range(1, 11):
        tr = np.loadtxt(f'{ROOT}/{name}/10fold_idx/train_idx-{k}.txt', dtype=np.int64)
        te = np.loadtxt(f'{ROOT}/{name}/10fold_idx/test_idx-{k}.txt', dtype=np.int64)
        folds.append((tr, te))
    y = np.array([g['y'] for g in graphs])
    return graphs, y, len(tag_map), len(label_map), folds


def inner_split(train_idx, y, seed, frac=0.1):
    """Stratified hold-out of `frac` of the training fold for model selection."""
    rng = np.random.default_rng(seed)
    val = []
    for c in np.unique(y[train_idx]):
        idx = train_idx[y[train_idx] == c]
        k = max(1, int(round(frac * len(idx))))
        val.extend(rng.choice(idx, size=k, replace=False))
    val = np.array(sorted(val))
    tr = np.setdiff1d(train_idx, val)
    return tr, val


def stats(name):
    graphs, y, V, K, folds = load(name)
    n = [len(g['tags']) for g in graphs]
    e = [sum(len(a) for a in g['adj']) / 2 for g in graphs]
    return dict(name=name, graphs=len(graphs), classes=K, tags=V, avg_nodes=np.mean(n),
                max_nodes=max(n), avg_edges=np.mean(e),
                fold_cover=len(np.unique(np.concatenate([f[1] for f in folds]))))


if __name__ == '__main__':
    for d in ['MUTAG', 'PTC', 'PROTEINS', 'NCI1', 'IMDBBINARY', 'IMDBMULTI']:
        print(stats(d))
