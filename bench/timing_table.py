import json
R = './results'
DSL = {'MUTAG': 'MUTAG', 'PTC': 'PTC', 'PROTEINS': 'PROTEINS', 'NCI1': 'NCI1',
       'IMDBBINARY': 'IMDB-B', 'IMDBMULTI': 'IMDB-M'}
recs = [json.loads(l) for l in open(f'{R}/timing.jsonl')]
lines = [r'\begin{tabular}{lcccc}', r'\toprule',
         r'& \multicolumn{2}{c}{Per graph, batch 1 (ms)} & \multicolumn{2}{c}{Batched ($\mu$s/graph)} \\',
         r'Dataset & GIN & GraphTM & GIN & GraphTM \\', r'\midrule']
for r in recs:
    g, t = r['GIN'], r['GraphTM']
    lines.append(f"{DSL[r['dataset']]} & {g['per_graph_ms']:.2f} & {t['per_graph_ms']:.2f} & "
                 f"{g['batched_us_per_graph']:.1f} & {t['batched_us_per_graph']:.1f} \\\\")
lines += [r'\bottomrule', r'\end{tabular}']
open(f'{R}/tab_timing.tex', 'w').write('\n'.join(lines))
print('\n'.join(lines))
