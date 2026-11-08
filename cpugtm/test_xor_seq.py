# Validation of the CPU port on the two reference demos of cair/GraphTsetlinMachine:
# NoisyXORDemo.py and SequenceClassificationDemo.py (same graph construction and defaults,
# fewer examples to keep CPU time modest).
import sys, random, time, json
import numpy as np

sys.path.insert(0, './cpugtm')
from graphs_cpu import Graphs
from cpu_tm import MultiClassGraphTsetlinMachineCPU as TM

random.seed(1); np.random.seed(1)


def xor_graphs(n, init_with=None, noise=0.0):
    g = Graphs(n, symbols=['A', 'B'], hypervector_size=32, hypervector_bits=2) if init_with is None \
        else Graphs(n, init_with=init_with)
    for i in range(n):
        g.set_number_of_graph_nodes(i, 2)
    g.prepare_node_configuration()
    for i in range(n):
        g.add_graph_node(i, 'Node 1', 1); g.add_graph_node(i, 'Node 2', 1)
    g.prepare_edge_configuration()
    for i in range(n):
        g.add_graph_node_edge(i, 'Node 1', 'Node 2', 'Plain')
        g.add_graph_node_edge(i, 'Node 2', 'Node 1', 'Plain')
    Y = np.empty(n, dtype=np.uint32)
    for i in range(n):
        x1, x2 = random.choice('AB'), random.choice('AB')
        g.add_graph_node_property(i, 'Node 1', x1); g.add_graph_node_property(i, 'Node 2', x2)
        Y[i] = 0 if x1 == x2 else 1
        if np.random.rand() <= noise:
            Y[i] = 1 - Y[i]
    g.encode()
    return g, Y


def seq_graphs(n, init_with=None, noise=0.0, L=10, classes=3):
    g = Graphs(n, symbols=['A'], hypervector_size=256, hypervector_bits=2) if init_with is None \
        else Graphs(n, init_with=init_with)
    for i in range(n):
        g.set_number_of_graph_nodes(i, np.random.randint(classes, L + 1))
    g.prepare_node_configuration()
    for i in range(n):
        for j in range(g.number_of_graph_nodes[i]):
            ne = 1 if j in (0, g.number_of_graph_nodes[i] - 1) else 2
            g.add_graph_node(i, j, ne)
    g.prepare_edge_configuration()
    Y = np.empty(n, dtype=np.uint32)
    for i in range(n):
        m = g.number_of_graph_nodes[i]
        for j in range(m):
            if j > 0:
                g.add_graph_node_edge(i, j, j - 1, 'Left')
            if j < m - 1:
                g.add_graph_node_edge(i, j, j + 1, 'Right')
        Y[i] = np.random.randint(classes)
        pos = np.random.randint(m - Y[i])
        for p in range(Y[i] + 1):
            g.add_graph_node_property(i, pos + p, 'A')
        if np.random.rand() <= noise:
            Y[i] = np.random.choice(np.setdiff1d(np.arange(classes), [Y[i]]))
    g.encode()
    return g, Y


if __name__ == '__main__':
    gtr, ytr = xor_graphs(5000, noise=0.01)
    gte, yte = xor_graphs(5000, init_with=gtr)
    tm = TM(10, 100, 1.0, depth=2, message_size=256, message_bits=2, max_included_literals=4, seed=1)
    for ep in range(5):
        t0 = time.time(); tm.fit(gtr, ytr, epochs=1); t1 = time.time()
        rec = dict(task='noisy-xor', depth=2, epoch=ep, train=float(np.mean(tm.predict(gtr)==ytr)),
                   test_noise_free=float(np.mean(tm.predict(gte)==yte)))
        print(rec, flush=True); open('./results/validation.jsonl', 'a').write(json.dumps(rec) + '\n')

    gtr, ytr = seq_graphs(8000, noise=0.01)
    gte, yte = seq_graphs(4000, init_with=gtr)
    tm = TM(60, 600, 1.0, depth=3, message_size=256, message_bits=2, max_included_literals=4, seed=1)
    for ep in range(10):
        t0 = time.time(); tm.fit(gtr, ytr, epochs=1); t1 = time.time()
        rec = dict(task='sequence-count', depth=3, epoch=ep, train=float(np.mean(tm.predict(gtr)==ytr)),
                   test_noise_free=float(np.mean(tm.predict(gte)==yte)))
        print(rec, flush=True); open('./results/validation.jsonl', 'a').write(json.dumps(rec) + '\n')
