import sys
import numpy as np
sys.path.insert(0, './cpugtm')
from graphs_cpu import Graphs


def to_graphs(graphs, idx, V, init_with=None, hv_size=None, hv_bits=2, seed=0, degree=0):
    """Encode TU graphs as GraphTM input: one node per atom/vertex, its tag as a symbol,
    one undirected edge type ('Plain', added in both directions)."""
    sub = [graphs[i] for i in idx]
    if init_with is None:
        symbols = [f'T{t}' for t in range(V)] + [f'D{k}' for k in range(1, degree + 1)]
        if hv_size is None:
            g = Graphs(len(sub), symbols=symbols, one_hot_encoding=True)
        else:
            g = Graphs(len(sub), symbols=symbols, hypervector_size=hv_size, hypervector_bits=hv_bits, seed=seed)
    else:
        g = Graphs(len(sub), init_with=init_with)
        degree = sum(1 for k in init_with.symbol_id if k.startswith('D'))
    for i, gr in enumerate(sub):
        g.set_number_of_graph_nodes(i, len(gr['tags']))
    g.prepare_node_configuration()
    for i, gr in enumerate(sub):
        for u, a in enumerate(gr['adj']):
            g.add_graph_node(i, u, len(a))
    g.prepare_edge_configuration()
    for i, gr in enumerate(sub):
        for u, a in enumerate(gr['adj']):
            for v in a:
                g.add_graph_node_edge(i, u, v, 'Plain')
            g.add_graph_node_property(i, u, f"T{gr['tags'][u]}")
            # optional thermometer code of node degree: D1..Dk set if degree >= k
            for k in range(1, min(len(a), degree) + 1):
                g.add_graph_node_property(i, u, f'D{k}')
    g.encode()
    return g
