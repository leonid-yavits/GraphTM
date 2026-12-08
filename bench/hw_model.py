# Analytical hardware model: GraphTM inference on a CAM-based associative processor (AP) versus
# int8 CNN, GNN, and linear models on a MAC-based digital datapath. Operation counts are exact for
# the trained configurations; energies use published per-operation constants and are projections.
#
# Constants: Horowitz, ISSCC 2014 (45 nm): 8b add 0.03 pJ, 8b mult 0.2 pJ, fp32 add 0.9 pJ,
#   fp32 mult 3.7 pJ; 64-bit SRAM access 10 / 20 / 100 pJ for 8 KB / 32 KB / 1 MB.
#   Garzon et al., IEEE JSSC 2025 (HD-CAM, 65 nm, measured): 0.2 fJ per bit per search at 1.2 V and
#   125 MHz; 512 x 64-bit bank of 0.21 mm^2 including peripherals; 10T bitcell with an SRAM core.
# Assumptions: R = 4096 rows, one node per row, B = floor(R / N) graphs per clause broadcast; the
#   compare is charged on every stored bit (masked columns included); column masking and the tag
#   register / tag count are assumed, not part of the measured macro; MAC array 256 MAC/cycle, 1 GHz.
import json, sys, math, collections
import numpy as np
sys.path.insert(0, './bench')

# AP constants: measured CMOS CAM search energy of the fabricated 65 nm HD-CAM
# macro, about 0.2 fJ/bit/search at 1.2 V and 125 MHz (Garzon et al., IEEE JSSC 60(8), 2025);
# its 512 x 64-bit bank occupies 0.21 mm^2 including peripherals. The HD-CAM bitcell has an SRAM
# core, so a CAM write is an SRAM write: 10 pJ per 64 bits (Horowitz, 8 KB SRAM, 45 nm).
E = dict(add8=0.03, mul8=0.2, addf=0.9, mulf=3.7, sram8k=10.0, sram32k=20.0, sram1m=100.0,
         e_cmp=0.2e-3, e_wr=10.0 / 64)  # pJ
R_ROWS, F_CLK, MAC_PER_CYCLE = 4096, 1e9, 256
F_AP = 125e6                       # measured HD-CAM search frequency
BASE_BATCH = None   # baseline weight-fetch batch; None: same batch as the AP (R_ROWS // N)


def base_batch(N):
    return BASE_BATCH if BASE_BATCH else max(1, R_ROWS // N)
AREA_PER_BIT_MM2 = 0.21 / (512 * 64)   # HD-CAM bank area per bit, including peripherals


def input_fetch(in_bits):
    """Reading the raw input (2 bits per nucleotide, or node labels and edges) from a 32 KB SRAM."""
    return in_bits / 64 * E['sram32k']


def sram64(bits_total_model):
    """Energy per 64-bit access for an SRAM sized to hold the model (Horowitz points)."""
    kb = bits_total_model / 8 / 1024
    if kb <= 8:
        return E['sram8k']
    if kb <= 32:
        return E['sram32k']
    # log-linear interpolation between 32 KB (20 pJ) and 1 MB (100 pJ)
    t = (math.log2(min(kb, 1024)) - 5) / 5
    return E['sram32k'] + t * (E['sram1m'] - E['sram32k'])


def graphtm_ap(N, Edir, F, C, K, depth, n_edge_types, msg_feats, incl_bits, wbits, thr, in_bits=None):
    """Per-graph energy (pJ), cycles per batch, storage bits for GraphTM on the AP."""
    W0 = F                        # positive features only; negated literals use compare value 0
    Wm = msg_feats                # message features per layer (one-hot: C * edge types)
    B = max(1, R_ROWS // N)
    e = collections.OrderedDict()
    e['input fetch'] = input_fetch(2 * N if in_bits is None else in_bits)
    e['load (write node features)'] = N * W0 * E['e_wr']
    e['clause search, layer 0'] = C * N * W0 * E['e_cmp']
    msg_w = 0.0; msg_c = 0.0
    for _ in range(depth - 1):
        msg_w += C * n_edge_types * N * E['e_wr']          # 1 message bit per tagged row (upper bound N)
        msg_c += C * N * Wm * E['e_cmp']
    e['message writes'] = msg_w
    e['clause search, message layers'] = msg_c
    # readout: existential = responder detect (OR); threshold = saturating count of N tags
    e['tag readout (count/OR)'] = C * (N - 1) * E['add8'] if thr else C * N * E['add8'] / 8
    e['class sums'] = K * C * E['add8']
    model_bits = C * (2 * W0 + (depth - 1) * 2 * Wm) + K * C * wbits
    e['model fetch (amortized)'] = model_bits / 64 * sram64(model_bits) / B
    # input load: one row (node) written per cycle, B*N rows per batch; then one compare and one
    # tag count per clause, plus message steps; class sums: K*C additions per graph on one
    # 64-wide accumulator, i.e. B*K*C/64 cycles per batch
    cycles_batch = (B * N + C * (1 + 1) + (depth - 1) * C * (n_edge_types + 1) + B * K * C // 64
                    + (math.ceil(math.log2(max(N, 2))) if thr else 0))   # popcount-tree latency
    return dict(energy_pJ=dict(e), total_pJ=sum(e.values()), batch=B,
                cycles_per_batch=cycles_batch, us_per_graph=cycles_batch / F_AP / B * 1e6,
                model_bits=model_bits, array_bits=R_ROWS * (W0 + (depth - 1) * Wm))


def gin_mac(N, Edir, V, K, h=64, layers=5, fp32=True, in_bits=None):
    convs = layers - 1
    macs = N * (V * h + h * h) + (convs - 1) * N * 2 * h * h + layers * h * K
    adds = (Edir + N) * V + (convs - 1) * (Edir + N) * h + N * (V + convs * h)
    params = (V * h + h + h * h + h + 4 * h) + (convs - 1) * (2 * h * h + 2 * h + 4 * h) + V * K + K + convs * (h * K + K)
    bits = 32 if fp32 else 8
    mac_e = (E['mulf'] + E['addf']) if fp32 else (E['mul8'] + E['add8'])
    add_e = E['addf'] if fp32 else E['add8']
    model_bits = params * bits
    B = base_batch(N)
    act_bits = layers * 2 * N * h * bits
    e = collections.OrderedDict()
    e['input fetch'] = input_fetch(2 * N if in_bits is None else in_bits)
    e['MACs'] = macs * mac_e
    e['aggregation/readout adds'] = adds * add_e
    e['activation SRAM'] = act_bits / 64 * E['sram32k']
    e['model fetch (amortized)'] = model_bits / 64 * sram64(model_bits) / B
    return dict(energy_pJ=dict(e), total_pJ=sum(e.values()), macs=macs, params=params,
                model_bits=model_bits, us_per_graph=macs / MAC_PER_CYCLE / F_CLK * 1e6)


if __name__ == '__main__':
    print(json.dumps(graphtm_ap(18, 40, 11, 500, 2, 1, 1, 0, 0, 8, True), indent=1))
    print(json.dumps(gin_mac(18, 40, 7, 2), indent=1))


def linear_counts(N, D, K, count_ops=None, fp32=False, in_bits=None):
    """Logistic regression on a count vector of dimension D built from N items (label histogram,
    k-mer counts): N counter increments + D*K MACs + amortized weight fetch."""
    bits = 32 if fp32 else 8
    mac_e = (E['mulf'] + E['addf']) if fp32 else (E['mul8'] + E['add8'])
    model_bits = (D + 1) * K * bits
    B = base_batch(N)
    # a count vector built from N items has at most N non-zero entries, so at most N*K MACs
    in_bits = 2 * N if in_bits is None else in_bits   # 2 bits per nucleotide by default
    e = (input_fetch(in_bits) + N * E['add8'] + min(D, N) * K * mac_e
         + model_bits / 64 * sram64(model_bits) / B)
    return dict(total_pJ=e, model_bits=model_bits)


FUSED = True   # convolution fused with pooling: only pooled activations pass through SRAM


def cnn1d(N, K, nf=64, w=12, fp32=False):
    bits = 32 if fp32 else 8
    mac_e = (E['mulf'] + E['addf']) if fp32 else (E['mul8'] + E['add8'])
    # one-hot input: the first layer is a weight lookup plus w additions per output (no multiplies)
    conv_adds = (N - w + 1) * nf * w
    macs = nf * 32 + 32 * K
    params = nf * 4 * w + nf + nf * 32 + 32 + 32 * K + K
    model_bits = params * bits
    B = base_batch(N)
    act = (nf if FUSED else (N - w + 1) * nf) * bits          # global max pooling
    add_e = E['addf'] if fp32 else E['add8']
    e = (input_fetch(2 * N) + conv_adds * add_e + macs * mac_e + act / 64 * E['sram32k']
         + model_bits / 64 * sram64(model_bits) / B)
    macs = macs + conv_adds   # reported operation count (additions in the first layer)
    return dict(total_pJ=e, macs=macs, model_bits=model_bits, params=params)


def cnn1d_pos(N, K, nf=64, w=12, pool=4, fp32=False):
    """Position-aware CNN: conv, max-pool, flatten, dense(32), dense(K)."""
    bits = 32 if fp32 else 8
    mac_e = (E['mulf'] + E['addf']) if fp32 else (E['mul8'] + E['add8'])
    flat = nf * ((N - w + 1) // pool)
    conv_adds = (N - w + 1) * nf * w          # one-hot input: lookup plus additions
    macs = flat * 32 + 32 * K
    params = nf * 4 * w + nf + flat * 32 + 32 + 32 * K + K
    model_bits = params * bits
    B = base_batch(N)
    act = (flat if FUSED else (N - w + 1) * nf) * bits        # max pooling of width `pool`
    add_e = E['addf'] if fp32 else E['add8']
    e = (input_fetch(2 * N) + conv_adds * add_e + macs * mac_e + act / 64 * E['sram32k']
         + model_bits / 64 * sram64(model_bits) / B)
    macs = macs + conv_adds
    return dict(total_pJ=e, macs=macs, model_bits=model_bits, params=params)


def deepromoter(N, K, kernels=(27, 14, 7), nf=32, hid=32, fp32=False):
    """DeePromoter-style model: parallel one-hot convolutions (lookup plus additions), max-pool 6,
    BiLSTM(hid), dense 128, dense K."""
    bits = 32 if fp32 else 8
    mac_e = (E['mulf'] + E['addf']) if fp32 else (E['mul8'] + E['add8'])
    add_e = E['addf'] if fp32 else E['add8']
    conv_adds = sum((N - k + 1) * nf * k for k in kernels)
    T = sum((N - k + 1) // 6 for k in kernels)
    lstm_macs = 2 * T * 4 * hid * (nf + hid)            # two directions, four gates
    dense_macs = T * 2 * hid * 128 + 128 * K
    macs = lstm_macs + dense_macs
    params = (sum(nf * 4 * k + nf for k in kernels) + 2 * 4 * hid * (nf + hid + 1)
              + T * 2 * hid * 128 + 128 + 128 * K + K)
    model_bits = params * bits
    B = base_batch(N)
    act = ((T * nf if FUSED else sum((N - k + 1) * nf for k in kernels)) + T * 2 * hid) * bits
    e = (input_fetch(2 * N) + conv_adds * add_e + macs * mac_e + act / 64 * E['sram32k']
         + model_bits / 64 * sram64(model_bits) / B)
    return dict(total_pJ=e, macs=macs + conv_adds, model_bits=model_bits, params=params)


def graphtm_digital(N, F, C, K, wbits, thr, in_bits=None, lit=None):
    """Same trained GraphTM on a conventional digital datapath (substrate control, an estimate).
    Clause masks are held stationary in registers; each node's F feature bits are read from a
    32 KB SRAM once and compared with every clause. Dense variant (lit=None): ceil(F/8) 8-bit
    operations per clause and node. Sparse variant: only the lit included literals of a clause are
    tested, ceil(lit/8) 8-bit operations per clause and node, with lit the mean number of included
    literals per clause. Horowitz add8 energy is the proxy for an 8-bit AND-compare. Readout, class
    sums, input fetch, and model fetch are charged as for the AP."""
    B = max(1, R_ROWS // N)
    e = collections.OrderedDict()
    e['input fetch'] = input_fetch(2 * N if in_bits is None else in_bits)
    e['feature SRAM'] = N * F / 64 * E['sram32k']
    e['clause evaluation'] = N * C * math.ceil((F if lit is None else lit) / 8) * E['add8']
    e['tag readout (count/OR)'] = C * (N - 1) * E['add8'] if thr else C * N * E['add8'] / 8
    e['class sums'] = K * C * E['add8']
    model_bits = C * 2 * F + K * C * wbits
    e['model fetch (amortized)'] = model_bits / 64 * sram64(model_bits) / B
    return dict(energy_pJ=dict(e), total_pJ=sum(e.values()))


def fptm_digital(N, F, K, n_clauses, S, model_bits, thr, in_bits=None):
    """Same trained Graph FPTM on a conventional digital datapath (substrate control, an estimate).
    Each node's F feature bits are read from a 32 KB SRAM once; for every non-empty clause and node, the
    failed-literal count is a masked compare and a popcount over the dense mask, charged as 2 ceil(F/8)
    8-bit operations; the node vote max(c0 - h, 0) is one more. Readout: maximum, N comparisons per clause;
    threshold, a histogram of the node votes (N increments) and a scan of S/n_clauses bins. Class sums,
    input fetch, and model fetch as for the AP. Horowitz add8 is the proxy for every 8-bit operation."""
    B = max(1, R_ROWS // N)
    e = collections.OrderedDict()
    e['input fetch'] = input_fetch(2 * N if in_bits is None else in_bits)
    e['feature SRAM'] = N * F / 64 * E['sram32k']
    e['clause evaluation'] = n_clauses * N * (2 * math.ceil(F / 8) + 1) * E['add8']
    e['readout'] = (n_clauses * N + S) * E['add8'] if thr else n_clauses * N * E['add8']
    e['class sums'] = n_clauses * E['add8']
    e['model fetch (amortized)'] = model_bits / 64 * sram64(model_bits) / B
    return dict(energy_pJ=dict(e), total_pJ=sum(e.values()))


def cons_scan_cost(N, motifs, n_feats, pair_spacers=0):
    """Consensus scan with logistic regression: (N - m + 1) m 8-bit compare-adds per motif, a running
    maximum, pair sums over the spacers, and n_feats MACs."""
    e = input_fetch(2 * N)
    for m in motifs:
        e += (N - m + 1) * (m + 1) * E['add8']
    e += pair_spacers * N * 2 * E['add8'] + n_feats * (E['mul8'] + E['add8'])
    return dict(total_pJ=e, model_bits=(n_feats + 1) * 8)


def gkm_counts_cost(N, l, k, fp32=False):
    """Logistic regression on gapped k-mer counts: (N-l+1)*C(l,k) counter increments, at most that
    many non-zero features times one MAC, and the amortized weight fetch."""
    bits = 32 if fp32 else 8
    mac_e = (E['mulf'] + E['addf']) if fp32 else (E['mul8'] + E['add8'])
    items = (N - l + 1) * math.comb(l, k)
    D = math.comb(l, k) * 4 ** k
    model_bits = (D + 1) * bits
    B = base_batch(N)
    e = (input_fetch(2 * N) + items * E['add8'] + min(D, items) * mac_e
         + model_bits / 64 * sram64(model_bits) / B)
    return dict(total_pJ=e, model_bits=model_bits)


def fptm_ap(N, F, K, S, model_bits, thr, in_bits=None, S_extra_exact=0):
    """Per-graph energy (pJ), cycles per batch, for Graph FPTM (or flat FPTM with N = 1) on the AP.
    S: searches per batch, the sum of c0 = min(n_j, L_F) over the non-empty clauses; each search with
    Hamming tolerance t = 0 .. c0 - 1 is charged at the measured compare energy on every stored bit.
    Per graph: S tag reductions (threshold count: N - 1 additions; maximum readout: a responder test,
    charged as N/8 additions, as for GraphTM) and S accumulator updates (8-bit additions).
    model_bits: K C (2F + ceil(log2(L_F + 1))). Clauses without included literals add L_F without a search.
    S_extra_exact: additional exact searches (e.g., one per empty clause, for a sensitivity case)."""
    B = max(1, R_ROWS // N)
    Sx = S + S_extra_exact
    e = collections.OrderedDict()
    e['input fetch'] = input_fetch(2 * N if in_bits is None else in_bits)
    e['load (write node features)'] = N * F * E['e_wr']
    e['clause search'] = Sx * N * F * E['e_cmp']
    e['tag readout (count/OR)'] = Sx * (N - 1) * E['add8'] if thr else Sx * N * E['add8'] / 8
    e['class sums'] = Sx * E['add8']
    e['model fetch (amortized)'] = model_bits / 64 * sram64(model_bits) / B
    cycles_batch = B * N + 2 * Sx + B * Sx // 64 + (math.ceil(math.log2(max(N, 2))) if thr else 0)
    return dict(energy_pJ=dict(e), total_pJ=sum(e.values()), batch=B, cycles_per_batch=cycles_batch,
                us_per_graph=cycles_batch / F_AP / B * 1e6, model_bits=model_bits, array_bits=R_ROWS * F)
