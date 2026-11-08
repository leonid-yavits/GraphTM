# Synthetic relational check: random trees with 10-30 nodes, node tags 0..4; label = 1 iff some edge
# joins a tag-0 node and a tag-1 node. Usage: validate_relational.py <n_train> <epochs>. Logs to results.
import json
import sys, numpy as np
sys.path.insert(0, './cpugtm'); sys.path.insert(0, './bench')
from gtm_encode import to_graphs
from cpu_tm import MultiClassGraphTsetlinMachineCPU as TM
rng = np.random.default_rng(0)
def make(n):
    gs=[]
    while len(gs)<n:
        m=rng.integers(10,31); tags=rng.integers(0,5,m).tolist()
        adj=[set() for _ in range(m)]
        for u in range(1,m):  # random tree (no extra edges)
            v=rng.integers(0,u); adj[u].add(v); adj[v].add(u)
        y=int(any((tags[u],tags[v])==(0,1) for u in range(m) for v in adj[u]))
        gs.append({'tags':tags,'adj':[sorted(a) for a in adj],'y':y})
    return gs
G=make(3000); y=np.array([g['y'] for g in G]); print('pos frac', y.mean())
tr=np.arange(int(sys.argv[1])); te=np.arange(2000,3000)
gtr=to_graphs(G,tr,5); gte=to_graphs(G,te,5,init_with=gtr)
for d,mil in [(1,8),(2,8)]:
    seed=int(sys.argv[3]) if len(sys.argv)>3 else 0
    tm=TM(200,100,10.0,depth=d,one_hot_encoding=True,max_included_literals=mil,seed=seed)
    for ep in range(int(sys.argv[2])):
        tm.fit(gtr,y[tr],epochs=1,shuffle=True)
    rec=dict(task='relational-edge', seed=seed, n_train=len(tr), epochs=int(sys.argv[2]), depth=d, clauses=200, T=100, s=10.0,
             train=float(np.mean(tm.predict(gtr)==y[tr])), test=float(np.mean(tm.predict(gte)==y[te])), pos_frac=float(y.mean()))
    print(rec, flush=True)
    open('./results/validation.jsonl','a').write(json.dumps(rec)+'\n')
