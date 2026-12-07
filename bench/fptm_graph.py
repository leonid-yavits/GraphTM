# Graph FPTM (re-implementation, Dec 2026). Fuzzy-Pattern Tsetlin Machine (Hnilov, reference Julia code
# BooBSD/FuzzyPatternTM, commit e25a51e, src/FuzzyPatternTM.jl) extended to graphs as in Section 3.3 of the
# manuscript:
#   node vote v = max(min(n, LF) - h, 0) for n > 0 included literals with h of them false, and LF for an
#   empty clause; graph vote = k_j-th largest node vote (k_j = 1, or 2^(j mod m) with the threshold
#   readout), 0 on graphs with fewer than k_j nodes; class score = sum of positive minus negative votes.
# Feedback (reference rules, 256 states, include at state >= 128, start at 127, L = literal limit for
# strengthening, s = random exclusions on a non-voting clause): applied on one node drawn at random among the
# nodes whose vote reaches the graph vote.
import numpy as np
import numba as nb

INC = 128
SMAX = 255


@nb.njit(cache=True)
def popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@nb.njit(cache=True)
def node_vote(incP, incN, n, X, node, LF):
    if n == 0:
        return LF
    h = 0
    for w in range(X.shape[1]):
        x = X[node, w]
        h += popcount(incP[w] & ~x) + popcount(incN[w] & x)
    c0 = n if n < LF else LF
    v = c0 - h
    return v if v > 0 else 0


@nb.njit(cache=True)
def graph_vote(incP, incN, n, X, st, cnt, LF, kj, hist, pick):
    """Returns (graph vote, chosen node). The chosen node is drawn uniformly among nodes whose vote
    reaches the graph vote (only when pick is True and the vote is positive)."""
    if cnt < kj:
        return 0, -1
    if n == 0:
        node = st + np.random.randint(cnt) if pick else -1
        return LF, node
    for v in range(LF + 1):
        hist[v] = 0
    for u in range(cnt):
        hist[node_vote(incP, incN, n, X, st + u, LF)] += 1
    acc = 0
    g = 0
    for v in range(LF, -1, -1):
        acc += hist[v]
        if acc >= kj:
            g = v
            break
    if g == 0 or not pick:
        return g, -1
    # reservoir sampling among nodes with vote >= g
    seen = 0
    node = -1
    for u in range(cnt):
        if node_vote(incP, incN, n, X, st + u, LF) >= g:
            seen += 1
            if np.random.randint(seen) == 0:
                node = st + u
    return g, node


@nb.njit(cache=True)
def refresh(stP, stN, incP, incN, F):
    W = incP.shape[0]
    for w in range(W):
        incP[w] = np.uint64(0)
        incN[w] = np.uint64(0)
    n = 0
    for i in range(F):
        if stP[i] >= INC:
            incP[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
            n += 1
        if stN[i] >= INC:
            incN[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
            n += 1
    return n


@nb.njit(cache=True)
def class_score(k, incP, incN, ninc, X, st, cnt, LF, m, hist):
    Ch = incP.shape[2]
    s = 0
    for p in range(2):
        sg = 1 if p == 0 else -1
        for j in range(Ch):
            kj = 1 if m == 0 else (1 << (j % m))
            v, _ = graph_vote(incP[k, p, j], incN[k, p, j], ninc[k, p, j], X, st, cnt, LF, kj, hist, False)
            s += sg * v
    return s


@nb.njit(cache=True)
def bit(X, node, i):
    return (X[node, i >> 6] >> np.uint64(i & 63)) & np.uint64(1)


@nb.njit(cache=True)
def feedback(k, positive, stP, stN, incP, incN, ninc, X, st, cnt, F, T, LF, L, s, m, hist):
    f = class_score(k, incP, incN, ninc, X, st, cnt, LF, m, hist)
    if f > T:
        f = T
    if f < -T:
        f = -T
    upd = ((T - f) if positive else (T + f)) / (2.0 * T)
    p1 = 0 if positive else 1      # clauses receiving Type I
    p2 = 1 - p1                    # clauses receiving Type II
    Ch = incP.shape[2]
    for j in range(Ch):             # Type I
        if np.random.random() < upd:
            kj = 1 if m == 0 else (1 << (j % m))
            g, node = graph_vote(incP[k, p1, j], incN[k, p1, j], ninc[k, p1, j], X, st, cnt, LF, kj, hist, True)
            cP = stP[k, p1, j]
            cN = stN[k, p1, j]
            if g > 0:
                if ninc[k, p1, j] <= L:
                    for i in range(F):
                        if bit(X, node, i):
                            if cP[i] < SMAX:
                                cP[i] += 1
                        else:
                            if cN[i] < SMAX:
                                cN[i] += 1
                for i in range(F):
                    b = bit(X, node, i)
                    if b == 0 and cP[i] < INC and cP[i] > 0:
                        cP[i] -= 1
                    if b == 1 and cN[i] < INC and cN[i] > 0:
                        cN[i] -= 1
            else:
                for _ in range(s):
                    i = np.random.randint(F)
                    if cP[i] > 0:
                        cP[i] -= 1
                    i = np.random.randint(F)
                    if cN[i] > 0:
                        cN[i] -= 1
            ninc[k, p1, j] = refresh(cP, cN, incP[k, p1, j], incN[k, p1, j], F)
    for j in range(Ch):             # Type II
        if np.random.random() < upd:
            kj = 1 if m == 0 else (1 << (j % m))
            g, node = graph_vote(incP[k, p2, j], incN[k, p2, j], ninc[k, p2, j], X, st, cnt, LF, kj, hist, True)
            if g > 0:
                cP = stP[k, p2, j]
                cN = stN[k, p2, j]
                for i in range(F):
                    b = bit(X, node, i)
                    if b == 0 and cP[i] < INC:
                        cP[i] += 1
                    if b == 1 and cN[i] < INC:
                        cN[i] += 1
                ninc[k, p2, j] = refresh(cP, cN, incP[k, p2, j], incN[k, p2, j], F)


@nb.njit(cache=True)
def seed_rng(seed):
    # Numba keeps its own generator state, so the seed is set inside compiled code.
    np.random.seed(seed)


@nb.njit(cache=True)
def fit_epoch(stP, stN, incP, incN, ninc, X, starts, cnts, y, idx, F, T, LF, L, s, m, K, do_shuffle):
    hist = np.zeros(LF + 1, dtype=np.int64)
    order = idx.copy()
    if do_shuffle:
        np.random.shuffle(order)
    others = np.zeros(K - 1, dtype=np.int64)
    for gi in order:
        yy = y[gi]
        feedback(yy, True, stP, stN, incP, incN, ninc, X, starts[gi], cnts[gi], F, T, LF, L, s, m, hist)
        q = 0
        for k in range(K):
            if k != yy:
                others[q] = k
                q += 1
        np.random.shuffle(others)
        for k in others:
            feedback(k, False, stP, stN, incP, incN, ninc, X, starts[gi], cnts[gi], F, T, LF, L, s, m, hist)


@nb.njit(cache=True)
def scores(incP, incN, ninc, X, starts, cnts, idx, LF, m, K):
    hist = np.zeros(LF + 1, dtype=np.int64)
    out = np.zeros((len(idx), K), dtype=np.int64)
    for q in range(len(idx)):
        gi = idx[q]
        for k in range(K):
            out[q, k] = class_score(k, incP, incN, ninc, X, starts[gi], cnts[gi], LF, m, hist)
    return out


@nb.njit(cache=True)
def clause_votes(incP, incN, ninc, X, starts, cnts, idx, LF, m, k, p):
    """Graph votes of the clauses of class k and polarity p (0 positive, 1 negative): (len(idx), C/2)."""
    hist = np.zeros(LF + 1, dtype=np.int64)
    Ch = incP.shape[2]
    out = np.zeros((len(idx), Ch), dtype=np.int64)
    for q in range(len(idx)):
        gi = idx[q]
        for j in range(Ch):
            kj = 1 if m == 0 else (1 << (j % m))
            v, _ = graph_vote(incP[k, p, j], incN[k, p, j], ninc[k, p, j], X, starts[gi], cnts[gi], LF, kj, hist, False)
            out[q, j] = v
    return out


@nb.njit(cache=True)
def rand_uniform(n):
    return np.random.random(n)


@nb.njit(cache=True)
def predict(incP, incN, ninc, X, starts, cnts, idx, LF, m, K):
    hist = np.zeros(LF + 1, dtype=np.int64)
    out = np.zeros(len(idx), dtype=np.int64)
    for q in range(len(idx)):
        gi = idx[q]
        best = -(1 << 62)
        for k in range(K):
            sc = class_score(k, incP, incN, ninc, X, starts[gi], cnts[gi], LF, m, hist)
            if sc > best:
                best = sc
                out[q] = k
    return out


class GraphFPTM:
    def __init__(self, K, F, C, T, LF, s, m=0, L=16, seed=0):
        Ch = C // 2
        self.K, self.F, self.T, self.LF, self.s, self.m, self.L = K, F, int(T), int(LF), int(s), int(m), int(L)
        W = (F + 63) // 64
        self.stP = np.full((K, 2, Ch, F), INC - 1, dtype=np.uint8)
        self.stN = np.full((K, 2, Ch, F), INC - 1, dtype=np.uint8)
        self.incP = np.zeros((K, 2, Ch, W), dtype=np.uint64)
        self.incN = np.zeros((K, 2, Ch, W), dtype=np.uint64)
        self.ninc = np.zeros((K, 2, Ch), dtype=np.int64)
        seed_rng(seed)

    def fit_epoch(self, D, y, idx, class_weight=None):
        """One epoch in random order. class_weight (optional, per class): each example is presented
        stochastic_round(weight of its class) times in a row (power-law rebalancing of the FPTM reference)."""
        X, starts, cnts = D
        idx = np.asarray(idx, np.int64)
        if class_weight is None:
            fit_epoch(self.stP, self.stN, self.incP, self.incN, self.ninc, X, starts, cnts, y, idx,
                      self.F, self.T, self.LF, self.L, self.s, self.m, self.K, True)
            return
        perm = idx[np.argsort(rand_uniform(len(idx)), kind='stable')]
        w = np.asarray(class_weight, np.float64)[y[perm]]
        reps = np.floor(w).astype(np.int64) + (rand_uniform(len(perm)) < (w - np.floor(w))).astype(np.int64)
        fit_epoch(self.stP, self.stN, self.incP, self.incN, self.ninc, X, starts, cnts, y, np.repeat(perm, reps),
                  self.F, self.T, self.LF, self.L, self.s, self.m, self.K, False)

    def scores(self, D, idx):
        X, starts, cnts = D
        return scores(self.incP, self.incN, self.ninc, X, starts, cnts, np.asarray(idx, np.int64), self.LF, self.m, self.K)

    def predict(self, D, idx):
        X, starts, cnts = D
        return predict(self.incP, self.incN, self.ninc, X, starts, cnts, np.asarray(idx, np.int64), self.LF, self.m, self.K)

    def stats(self):
        return dict(clauses=int(self.ninc.size), clauses_nonempty=int((self.ninc > 0).sum()),
                    included_literals=int(self.ninc.sum()))


def pack(node_bits):
    """node_bits: (N, F) bool -> (N, W) uint64."""
    N, F = node_bits.shape
    W = (F + 63) // 64
    pad = np.zeros((N, W * 64), dtype=np.uint8)
    pad[:, :F] = node_bits
    by = np.packbits(pad.reshape(N, W * 8, 8)[:, :, ::-1], axis=2).reshape(N, W * 8)
    return by.view('<u8').reshape(N, W).copy()
