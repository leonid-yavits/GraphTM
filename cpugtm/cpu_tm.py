# CPU (numba) port of the Graph Tsetlin Machine.
#
# Faithful port of the CUDA kernels in cair/GraphTsetlinMachine
# (GraphTsetlinMachine/kernels.py and tm.py, commit c6129e1, Apr 2026),
# Copyright (c) 2025 Ole-Christoffer Granmo, MIT License.
#
# Data layout is kept identical to the CUDA version: literals are packed in
# 32-bit words, and each word of Tsetlin automata (TAs) is stored as
# STATE_BITS bit planes. The include action of a TA is its most significant
# state bit. The original Graphs class (graphs.py) is reused unchanged.

import numpy as np
from numba import njit, prange

INT_SIZE = 32
U32 = np.uint32
FULL = np.uint32(0xFFFFFFFF)


def _filter(literals):
    r = literals % INT_SIZE
    if r != 0:
        return np.uint32((~(0xFFFFFFFF << r)) & 0xFFFFFFFF)
    return FULL


# ---------------------------------------------------------------------------
# Bit-plane increment / decrement of 32 TAs at once (kernels.py: inc / dec)
# ---------------------------------------------------------------------------
@njit(cache=True, inline='always')
def _inc(ta, chunk, active, SB):
    carry = active
    for b in range(SB):
        if carry == 0:
            break
        carry_next = ta[chunk, b] & carry
        ta[chunk, b] = ta[chunk, b] ^ carry
        carry = carry_next
    if carry > 0:
        for b in range(SB):
            ta[chunk, b] |= carry


@njit(cache=True, inline='always')
def _dec(ta, chunk, active, SB):
    carry = active
    for b in range(SB):
        if carry == 0:
            break
        carry_next = (~ta[chunk, b]) & carry
        ta[chunk, b] = ta[chunk, b] ^ carry
        carry = carry_next
    if carry > 0:
        for b in range(SB):
            ta[chunk, b] &= ~carry


@njit(cache=True, inline='always')
def _rand_bits(p):
    # 32 independent Bernoulli(p) bits, as in curand_uniform(...) <= 1/s
    v = np.uint32(0)
    for b in range(32):
        if np.random.random() <= p:
            v |= np.uint32(1) << np.uint32(b)
    return v


@njit(cache=True)
def _update_clause(ta, s, target_sign, clause_output, node, n_incl, max_incl,
                   X, chunks, SB, boost):
    # kernels.py: update_clause / update_clause_message
    if target_sign > 0:
        p = 1.0 / s
        # Bernoulli(p) feedback bits over all literals. Positions are drawn by
        # geometric skipping, which gives the same i.i.d. distribution as the
        # per-bit curand draws of the CUDA kernel at a fraction of the cost.
        pos = np.random.geometric(p) - 1
        for k in range(chunks):
            fb = np.uint32(0)
            hi = (k + 1) * 32
            while pos < hi:
                fb |= np.uint32(1) << np.uint32(pos - k * 32)
                pos += np.random.geometric(p)
            x = X[node, k] if clause_output else np.uint32(0)
            if clause_output and n_incl <= max_incl:
                if boost == 1:
                    _inc(ta, k, x, SB)
                else:
                    _inc(ta, k, x & (~fb), SB)
                _dec(ta, k, (~x) & fb, SB)
            else:
                _dec(ta, k, fb, SB)
    elif target_sign < 0 and clause_output:
        for k in range(chunks):
            _inc(ta, k, (~X[node, k]) & (~ta[k, SB - 1]), SB)


# ---------------------------------------------------------------------------
# Forward pass for one graph (kernels.py: calculate_messages,
# prepare/exchange/encode_messages, calculate_messages_conditional, evaluate)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _count_includes(ta, chunks, SB, filt):
    c = 0
    for k in range(chunks - 1):
        v = ta[k, SB - 1]
        while v:
            v &= v - np.uint32(1)
            c += 1
    v = ta[chunks - 1, SB - 1] & filt
    while v:
        v &= v - np.uint32(1)
        c += 1
    return c


@njit(cache=True)
def _forward(ta_state, msg_ta, X, node_type, n_node_types, n_nodes,
             n_edges, edge_off, edges, hv, clause_weights, depth,
             msg_size, filt, mfilt, SB, out, msg_X, n_incl, class_sum, readout_cap):
    # readout_cap == 0: published GraphTM readout (clause fires if true on ANY node).
    # readout_cap  > 0: counting readout (our variant, NOT in the published GraphTM):
    #                   clause contributes w * min(#true nodes, readout_cap).
    C = ta_state.shape[0]
    LA = ta_state.shape[1]
    MC = msg_X.shape[2]
    MB = hv.shape[1]
    K = clause_weights.shape[0]

    # Layer 0
    for c in range(C):
        n_incl[c] = _count_includes(ta_state[c], LA, SB, filt)
        ct = c % n_node_types
        for n in range(n_nodes):
            ok = node_type[n] == ct
            if ok:
                for k in range(LA - 1):
                    inc = ta_state[c, k, SB - 1]
                    if (inc & X[n, k]) != inc:
                        ok = False
                        break
                if ok:
                    inc = ta_state[c, LA - 1, SB - 1] & filt
                    if (inc & X[n, LA - 1]) != inc:
                        ok = False
            out[c, n] = ok

    # Deeper layers
    for d in range(depth - 1):
        # prepare_messages: positive message literals 0, negated literals 1
        for n in range(n_nodes):
            for k in range(MC):
                msg_X[d, n, k] = 0
            for b in range(msg_size, 2 * msg_size):
                msg_X[d, n, b // 32] |= np.uint32(1) << np.uint32(b % 32)
        # exchange_messages
        for c in range(C):
            for src in range(n_nodes):
                if out[c, src]:
                    for i in range(n_edges[src]):
                        dst = edges[edge_off[src] + i, 0]
                        et = edges[edge_off[src] + i, 1]
                        for bi in range(MB):
                            sb = (hv[c, bi] + et) % msg_size
                            msg_X[d, dst, sb // 32] |= np.uint32(1) << np.uint32(sb % 32)
                            nb = msg_size + sb
                            msg_X[d, dst, nb // 32] &= ~(np.uint32(1) << np.uint32(nb % 32))
        # calculate_messages_conditional
        for c in range(C):
            ta = msg_ta[d, c]
            n_incl[c] += _count_includes(ta, MC, SB, mfilt)
            ct = c % n_node_types
            for n in range(n_nodes):
                if not out[c, n]:
                    continue
                ok = node_type[n] == ct
                if ok:
                    for k in range(MC - 1):
                        inc = ta[k, SB - 1]
                        if (inc & msg_X[d, n, k]) != inc:
                            ok = False
                            break
                    if ok:
                        inc = ta[MC - 1, SB - 1] & mfilt
                        if (inc & msg_X[d, n, MC - 1]) != inc:
                            ok = False
                out[c, n] = ok

    # evaluate: clause fires if true on any node
    for k in range(K):
        class_sum[k] = 0
    for c in range(C):
        cnt = 0
        for n in range(n_nodes):
            if out[c, n]:
                cnt += 1
                if readout_cap == 0:
                    break
        if readout_cap < 0:
            # threshold readout (our variant): clause c fires iff at least
            # 2^(c mod m) nodes satisfy it, m = -readout_cap; contributes w once
            if cnt >= (1 << (c % (-readout_cap))):
                for k in range(K):
                    class_sum[k] += clause_weights[k, c]
        elif cnt > 0:
            if readout_cap > 0 and cnt > readout_cap:
                cnt = readout_cap
            for k in range(K):
                class_sum[k] += clause_weights[k, c] * cnt


@njit(cache=True, parallel=True)
def _fit_epoch(order, ta_state, msg_ta, Xall, node_type_all, n_node_types,
               n_graph_nodes, node_index, n_edges_all, edge_index_all, edges,
               hv, clause_weights, Y, depth, msg_size, filt, mfilt, SB, T, q,
               s_tuple, max_incl, boost, negative_clauses, max_nodes, readout_cap):
    C = ta_state.shape[0]
    K = clause_weights.shape[0]
    MC = msg_ta.shape[2] if depth > 1 else 1
    out = np.zeros((C, max_nodes), dtype=np.bool_)
    msg_X = np.zeros((max(depth - 1, 1), max_nodes, MC), dtype=np.uint32)
    n_incl = np.zeros(C, dtype=np.int64)
    class_sum = np.zeros(K, dtype=np.int64)
    clause_node = np.zeros(C, dtype=np.int64)
    upd = np.zeros((K, C), dtype=np.int64)
    LA = ta_state.shape[1]
    INTMAX = 2147483647

    for e in order:
        ni = node_index[e]
        nn = n_graph_nodes[e]
        X = Xall[ni:ni + nn]
        nt = node_type_all[ni:ni + nn]
        ne = n_edges_all[ni:ni + nn]
        eo = edge_index_all[ni:ni + nn] - edge_index_all[ni]
        eg = edges[edge_index_all[ni]:]
        _forward(ta_state, msg_ta, X, nt, n_node_types, nn, ne, eo, eg, hv,
                 clause_weights, depth, msg_size, filt, mfilt, SB, out, msg_X,
                 n_incl, class_sum, readout_cap)

        # select_clause_node
        for c in range(C):
            cnt = 0
            for n in range(nn):
                if out[c, n]:
                    cnt += 1
            if cnt == 0 or (readout_cap < 0 and cnt < (1 << (c % (-readout_cap)))):
                clause_node[c] = -1
            else:
                r = np.random.randint(0, cnt)
                for n in range(nn):
                    if out[c, n]:
                        if r == 0:
                            clause_node[c] = n
                            break
                        r -= 1

        # select_clause_updates (also updates clause weights)
        for c in range(C):
            for k in range(K):
                lcs = class_sum[k]
                if lcs > T:
                    lcs = T
                elif lcs < -T:
                    lcs = -T
                target = 1 - 2 * (1 if lcs > Y[e, k] else 0)
                w = clause_weights[k, c]
                sign = (1 if w >= 0 else 0) - (1 if w < 0 else 0)
                err = abs(Y[e, k] - lcs)
                skip = False
                if target == -1 and np.random.random() > q / max(1, K - 1):
                    skip = True
                elif np.random.random() > err / (2.0 * T):
                    skip = True
                if skip:
                    upd[k, c] = 0
                else:
                    upd[k, c] = target * sign
                    if target * sign > 0 and clause_node[c] != -1 and abs(w) < INTMAX:
                        clause_weights[k, c] += sign
                    elif target * sign < 0 and clause_node[c] != -1:
                        clause_weights[k, c] -= sign
                        if negative_clauses == 0 and clause_weights[k, c] < 1:
                            clause_weights[k, c] = 1

        # TA updates, parallel over clauses
        for c in prange(C):
            co = clause_node[c] != -1
            node = clause_node[c] if co else 0
            for k in range(K):
                _update_clause(ta_state[c], s_tuple[0], upd[k, c], co, node,
                               n_incl[c], max_incl, X, LA, SB, boost)
            for d in range(depth - 1):
                for k in range(K):
                    _update_clause(msg_ta[d, c], s_tuple[d + 1], upd[k, c], co,
                                   node, n_incl[c], max_incl, msg_X[d], MC, SB,
                                   boost)


@njit(cache=True, parallel=True)
def _score_all(ta_state, msg_ta, Xall, node_type_all, n_node_types,
               n_graph_nodes, node_index, n_edges_all, edge_index_all, edges,
               hv, clause_weights, depth, msg_size, filt, mfilt, SB, max_nodes,
               transform, readout_cap):
    G = n_graph_nodes.shape[0]
    C = ta_state.shape[0]
    K = clause_weights.shape[0]
    MC = msg_ta.shape[2] if depth > 1 else 1
    scores = np.zeros((G, K), dtype=np.int64)
    fired_all = np.zeros((G, C), dtype=np.bool_) if transform else np.zeros((1, 1), dtype=np.bool_)
    for e in prange(G):
        out = np.zeros((C, max_nodes), dtype=np.bool_)
        msg_X = np.zeros((max(depth - 1, 1), max_nodes, MC), dtype=np.uint32)
        n_incl = np.zeros(C, dtype=np.int64)
        class_sum = np.zeros(K, dtype=np.int64)
        ni = node_index[e]
        nn = n_graph_nodes[e]
        _forward(ta_state, msg_ta, Xall[ni:ni + nn], node_type_all[ni:ni + nn],
                 n_node_types, nn, n_edges_all[ni:ni + nn],
                 edge_index_all[ni:ni + nn] - edge_index_all[ni],
                 edges[edge_index_all[ni]:], hv, clause_weights, depth,
                 msg_size, filt, mfilt, SB, out, msg_X, n_incl, class_sum, readout_cap)
        for k in range(K):
            scores[e, k] = class_sum[k]
        if transform:
            for c in range(C):
                f = False
                for n in range(nn):
                    if out[c, n]:
                        f = True
                        break
                fired_all[e, c] = f
    return scores, fired_all


class MultiClassGraphTsetlinMachineCPU:
    """CPU port of MultiClassGraphTsetlinMachine (same hyperparameters)."""

    def __init__(self, number_of_clauses, T, s, q=1.0, max_included_literals=None,
                 boost_true_positive_feedback=1, number_of_state_bits=8, depth=1,
                 message_size=256, message_bits=2, one_hot_encoding=False, seed=None,
                 readout_cap=0):
        self.C = int(number_of_clauses)
        self.T = int(T)
        self.depth = int(depth)
        self.s = tuple(s) if isinstance(s, (tuple, list)) else (float(s),) * self.depth
        self.q = float(q)
        self.max_included_literals = max_included_literals
        self.boost = int(boost_true_positive_feedback)
        self.SB = int(number_of_state_bits)
        self.message_size = int(message_size)
        self.message_bits = int(message_bits)
        self.one_hot_encoding = one_hot_encoding
        self.negative_clauses = 1
        self.readout_cap = int(readout_cap)
        self.rng = np.random.default_rng(seed)
        if seed is not None:
            _seed_numba(int(seed))
        if one_hot_encoding:
            self.message_bits = 1
            self.hv = np.zeros((self.C, 1), dtype=np.int64)
        else:
            self.hv = np.zeros((self.C, self.message_bits), dtype=np.int64)
            for i in range(self.C):
                self.hv[i, :] = self.rng.choice(self.message_size, size=self.message_bits, replace=False)
        self.initialized = False

    # -- setup ---------------------------------------------------------------
    def _init(self, graphs, K):
        if self.one_hot_encoding:
            ne = max(1, len(graphs.edge_type_id))
            self.message_size = self.C * ne
            for i in range(self.C):
                self.hv[i, 0] = i * ne
        self.K = K
        self.n_features = graphs.hypervector_size
        self.n_literals = 2 * self.n_features
        self.LA = (self.n_literals - 1) // 32 + 1
        self.n_msg_literals = 2 * self.message_size
        self.MC = (self.n_msg_literals - 1) // 32 + 1
        self.filt = _filter(self.n_literals)
        self.mfilt = _filter(self.n_msg_literals)
        if self.max_included_literals is None:
            self.max_included_literals = self.n_literals
        # prepare(): states 2^(SB-1)-1 (exclude, adjacent to boundary)
        self.ta_state = np.zeros((self.C, self.LA, self.SB), dtype=np.uint32)
        self.ta_state[:, :, :self.SB - 1] = FULL
        self.msg_ta = np.zeros((max(self.depth - 1, 1), self.C, self.MC, self.SB), dtype=np.uint32)
        self.msg_ta[:, :, :, :self.SB - 1] = FULL
        # NEGATIVE_CLAUSES == 1: random +/-1 initial weights
        self.clause_weights = (1 - 2 * self.rng.integers(0, 2, size=(K, self.C))).astype(np.int64)
        self.initialized = True

    @staticmethod
    def _arrays(graphs):
        edges = graphs.edge.astype(np.int64) if graphs.edge.size else np.zeros((1, 2), dtype=np.int64)
        return (graphs.X, graphs.node_type.astype(np.int64), max(1, graphs.number_of_node_types()),
                graphs.number_of_graph_nodes.astype(np.int64), graphs.node_index.astype(np.int64),
                graphs.number_of_graph_node_edges.astype(np.int64), graphs.edge_index.astype(np.int64),
                edges)

    # -- API -----------------------------------------------------------------
    def fit(self, graphs, Y, epochs=1, incremental=True, shuffle=False):
        K = int(np.max(Y) + 1) if not self.initialized else self.K
        if not self.initialized:
            self._init(graphs, K)
        encY = np.empty((Y.shape[0], K), dtype=np.int64)
        for i in range(K):
            encY[:, i] = np.where(Y == i, self.T, -self.T)
        X, nt, nnt, ngn, ni, nea, eia, edges = self._arrays(graphs)
        max_nodes = int(ngn.max())
        for _ in range(epochs):
            order = self.rng.permutation(len(Y)) if shuffle else np.arange(len(Y))
            _fit_epoch(order.astype(np.int64), self.ta_state, self.msg_ta, X, nt, nnt, ngn, ni, nea,
                       eia, edges, self.hv, self.clause_weights, encY, self.depth,
                       self.message_size, self.filt, self.mfilt, self.SB, self.T, self.q,
                       np.array(self.s, dtype=np.float64), int(self.max_included_literals),
                       self.boost, self.negative_clauses, max_nodes, self.readout_cap)

    def fit_order(self, graphs, Y, order):
        """One epoch over the graphs in the given order (repeats allowed)."""
        K = int(np.max(Y) + 1) if not self.initialized else self.K
        if not self.initialized:
            self._init(graphs, K)
        encY = np.empty((Y.shape[0], K), dtype=np.int64)
        for i in range(K):
            encY[:, i] = np.where(Y == i, self.T, -self.T)
        X, nt, nnt, ngn, ni, nea, eia, edges = self._arrays(graphs)
        _fit_epoch(np.asarray(order, np.int64), self.ta_state, self.msg_ta, X, nt, nnt, ngn, ni, nea,
                   eia, edges, self.hv, self.clause_weights, encY, self.depth,
                   self.message_size, self.filt, self.mfilt, self.SB, self.T, self.q,
                   np.array(self.s, dtype=np.float64), int(self.max_included_literals),
                   self.boost, self.negative_clauses, int(ngn.max()), self.readout_cap)

    def score(self, graphs, transform=False):
        X, nt, nnt, ngn, ni, nea, eia, edges = self._arrays(graphs)
        sc, fired = _score_all(self.ta_state, self.msg_ta, X, nt, nnt, ngn, ni, nea, eia, edges,
                               self.hv, self.clause_weights, self.depth, self.message_size,
                               self.filt, self.mfilt, self.SB, int(ngn.max()), transform,
                               self.readout_cap)
        return (sc, fired) if transform else sc

    def predict(self, graphs):
        return np.argmax(self.score(graphs), axis=1)

    # -- inference model size -------------------------------------------------
    def model_bits(self, weight_bits=None):
        """Bits needed for inference: include masks + clause weights + message codes."""
        inc0 = self.n_literals * self.C
        incm = (self.depth - 1) * self.n_msg_literals * self.C
        if weight_bits is None:
            wmax = int(np.abs(self.clause_weights).max())
            weight_bits = int(np.ceil(np.log2(wmax + 1))) + 1
        wb = self.K * self.C * weight_bits
        return inc0 + incm + wb

    def include_counts(self):
        """Number of included literals per clause, per layer (sparsity)."""
        layer0 = np.unpackbits(np.ascontiguousarray(self.ta_state[:, :, -1]).view(np.uint8), axis=1, bitorder='little')[:, :self.n_literals].sum(1)
        res = [layer0]
        for d in range(self.depth - 1):
            res.append(np.unpackbits(np.ascontiguousarray(self.msg_ta[d, :, :, -1]).view(np.uint8), axis=1,
                                     bitorder='little')[:, :self.n_msg_literals].sum(1))
        return res


@njit(cache=True)
def _seed_numba(seed):
    np.random.seed(seed)
