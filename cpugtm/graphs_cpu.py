# Graph container for the CPU Graph Tsetlin Machine.
# Re-implementation of the Graphs class in cair/GraphTsetlinMachine (graphs.py),
# keeping the same encoding: each node holds a hypervector of size H stored as
# 2H literals (H positive features, then H negated features), packed in uint32 words.
# A symbol sets `hypervector_bits` positions; one_hot_encoding uses one bit per symbol.

import numpy as np


class Graphs:
    def __init__(self, number_of_graphs, hypervector_size=128, hypervector_bits=2,
                 one_hot_encoding=False, symbols=None, init_with=None, seed=None):
        self.number_of_graphs = number_of_graphs
        self.number_of_graph_nodes = np.zeros(number_of_graphs, dtype=np.uint32)
        self.graph_node_id = [dict() for _ in range(number_of_graphs)]
        if init_with is None:
            rng = np.random.default_rng(seed)
            self.edge_type_id, self.node_type_id = {}, {}
            self.symbol_id = {s: i for i, s in enumerate(symbols)}
            self.one_hot_encoding = one_hot_encoding
            if one_hot_encoding:
                self.hypervector_size = len(self.symbol_id)
                self.hypervector_bits = 1
                self.hypervectors = np.arange(len(self.symbol_id), dtype=np.int64)[:, None]
            else:
                self.hypervector_size = hypervector_size
                self.hypervector_bits = hypervector_bits
                self.hypervectors = np.zeros((len(self.symbol_id), hypervector_bits), dtype=np.int64)
                for i in range(len(self.symbol_id)):
                    self.hypervectors[i] = rng.choice(hypervector_size, size=hypervector_bits, replace=False)
        else:
            self.edge_type_id = init_with.edge_type_id
            self.node_type_id = init_with.node_type_id
            self.symbol_id = init_with.symbol_id
            self.one_hot_encoding = init_with.one_hot_encoding
            self.hypervector_size = init_with.hypervector_size
            self.hypervector_bits = init_with.hypervector_bits
            self.hypervectors = init_with.hypervectors
        self.number_of_hypervector_chunks = (self.hypervector_size * 2 - 1) // 32 + 1

    def set_number_of_graph_nodes(self, graph_id, n):
        self.number_of_graph_nodes[graph_id] = n

    def prepare_node_configuration(self):
        self.node_index = np.zeros(self.number_of_graphs, dtype=np.uint32)
        self.node_index[1:] = np.add.accumulate(self.number_of_graph_nodes[:-1])
        self.max_number_of_graph_nodes = int(self.number_of_graph_nodes.max())
        self.number_of_nodes = int(self.number_of_graph_nodes.sum())
        self.node_type = np.zeros(self.number_of_nodes, dtype=np.uint32)
        self.number_of_graph_node_edges = np.zeros(self.number_of_nodes, dtype=np.uint32)
        self.graph_node_edge_counter = np.zeros(self.number_of_nodes, dtype=np.uint32)
        self.edge_index = np.zeros(self.number_of_nodes, dtype=np.uint32)
        self.X = np.zeros((self.number_of_nodes, self.number_of_hypervector_chunks), dtype=np.uint32)
        H = self.hypervector_size
        for k in range(H, 2 * H):  # negated features start as True
            self.X[:, k // 32] |= np.uint32(1 << (k % 32))

    def add_graph_node(self, graph_id, node_name, number_of_graph_node_edges, node_type_name='Plain'):
        if node_type_name not in self.node_type_id:
            self.node_type_id[node_type_name] = len(self.node_type_id)
        d = self.graph_node_id[graph_id]
        if node_name not in d:
            d[node_name] = len(d)
        idx = self.node_index[graph_id] + d[node_name]
        self.node_type[idx] = self.node_type_id[node_type_name]
        self.number_of_graph_node_edges[idx] = number_of_graph_node_edges

    def number_of_node_types(self):
        return len(self.node_type_id)

    def prepare_edge_configuration(self):
        self.edge_index[1:] = np.add.accumulate(self.number_of_graph_node_edges[:-1])
        self.edge = np.zeros((int(self.number_of_graph_node_edges.sum()), 2), dtype=np.uint32)

    def add_graph_node_edge(self, graph_id, src_name, dst_name, edge_type_name):
        s = self.graph_node_id[graph_id][src_name]
        idx = self.node_index[graph_id] + s
        if self.graph_node_edge_counter[idx] >= self.number_of_graph_node_edges[idx]:
            raise ValueError(f"Too many edges added to node {src_name} of graph {graph_id}")
        if edge_type_name not in self.edge_type_id:
            self.edge_type_id[edge_type_name] = len(self.edge_type_id)
        e = self.edge_index[idx] + self.graph_node_edge_counter[idx]
        self.edge[e, 0] = self.graph_node_id[graph_id][dst_name]
        self.edge[e, 1] = self.edge_type_id[edge_type_name]
        self.graph_node_edge_counter[idx] += 1

    def add_graph_node_property(self, graph_id, node_name, symbol):
        row = self.node_index[graph_id] + self.graph_node_id[graph_id][node_name]
        H = self.hypervector_size
        for k in self.hypervectors[self.symbol_id[symbol]]:
            k = int(k)
            self.X[row, k // 32] |= np.uint32(1 << (k % 32))
            j = k + H
            self.X[row, j // 32] &= np.uint32(~(1 << (j % 32)) & 0xFFFFFFFF)

    def encode(self):
        if np.any(self.graph_node_edge_counter != self.number_of_graph_node_edges):
            raise ValueError("Some nodes miss edges")
        self.encoded = True
