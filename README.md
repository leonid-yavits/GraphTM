# GraphTM and Graph FPTM: benchmark and in-memory deployment analysis

Code, per-split logs, and analysis scripts for the manuscript
"A fuzzy-pattern Graph Tsetlin Machine for interpretable DNA motif classification and its mapping onto
content-addressable memory" (Harel Shrot, Artem Hnilov, Leonid Yavits). The manuscript is under review.

The repository contains:

- a CPU (Numba) port of the Graph Tsetlin Machine (GraphTM) CUDA kernels of
  [cair/GraphTsetlinMachine](https://github.com/cair/GraphTsetlinMachine) (commit c6129e1), with the
  learning rules unchanged;
- the threshold readout, our modification, in which clause $j$ fires only when at least
  $2^{(j \bmod m)}$ nodes satisfy it;
- the benchmark on six TU graph datasets and seven DNA motif tasks, with all baselines;
- the statistical analysis (corrected resampled t-test, Holm correction, Friedman and Nemenyi tests);
- the interpretability evaluation on *E. coli* promoters;
- the analytical cost model of GraphTM inference on a CAM-based associative processor;
- Graph FPTM, a graph extension of the Fuzzy-Pattern Tsetlin Machine, and its training-length study.

## Layout

| Path | Content |
|---|---|
| `cpugtm/cpu_tm.py` | CPU port of GraphTM. `readout_cap=0`: published (existential) readout. `readout_cap=-m`: threshold readout. |
| `cpugtm/graphs_cpu.py` | Graph container with the encoding of the original `Graphs` class. |
| `cpugtm/test_xor_seq.py` | Reproduces the reference Noisy-XOR and sequence demonstrations. |
| `bench/data.py` | TU datasets with the 10-fold splits of the GIN code, inner 90/10 split. |
| `bench/run_baselines.py` | GIN, GCN, GraphSAGE, WL-subtree SVM, and histogram models on the TU datasets. |
| `bench/run_gtm.py`, `select_best.py` | GraphTM selection and 10-fold evaluation on the TU datasets. |
| `bench/tu_thr_analysis.py`, `tu_thr_control.py` | Probes of the threshold readout and the random-removal control. |
| `bench/ceiling.py`, `ceiling_table.py` | Training-accuracy ceilings of label-set and label-count classifiers. |
| `bench/seqdata.py` | DNA motif tasks: promoter sets, dinucleotide-preserving shuffles, synthetic spacing task. |
| `bench/motif_rcv.py`, `seq_baselines.py` | Repeated 3x5 cross-validation of the motif baselines. |
| `bench/motif_nested.py`, `nested_sel.py` | GraphTM candidates per split and per-split selection on inner validation. |
| `bench/stats.py`, `stats_common.py`, `gen_tables.py` | TU significance tests and tables. |
| `bench/rcv_analysis.py` | Motif tables, significance tests, Friedman and Nemenyi tests, critical-difference figure. |
| `bench/interp_eval.py`, `interp_perm.py`, `interp_tests.py` | Interpretability evaluation, permuted-label control, split-level tests. |
| `bench/hw_model.py`, `hw_eval.py`, `hw_sensitivity.py`, `pareto_rcv.py` | Analytical cost model, its evaluation, sensitivity cases, and Pareto analysis. |
| `bench/pipeline.sh`, `lane_*.sh` | Command lines of the training runs. |
| `results/` | Logs, summaries, generated tables, and figures (see below). |

### Results

| Path | Content |
|---|---|
| `results/baselines.jsonl`, `gtm_eval.jsonl` | TU per-fold logs, one JSON record per fold. |
| `results/rcv/*.jsonl`, `rcv/preds/*.npz` | Motif per-split logs and test predictions of the baselines. |
| `results/rcv_nested/` | GraphTM candidates per split and their test predictions. |
| `results/interp_perm/` | Top-20 clauses of the permuted-label GraphTM models. |
| `results/*.json`, `tab_*.tex`, `fig_*` | Summaries, tables, and figures. |
| `results/*.out` | Console logs, including partial runs stopped when the protocol was revised. |

`baselines_contended_mutag.jsonl` holds MUTAG GIN and GCN runs that were discarded because of CPU contention.
Their accuracy is valid, but their timing is not. They were rerun.

## Graph FPTM

| Path | Content |
|---|---|
| `bench/fptm_graph.py` | Graph FPTM (Numba). FPTM clauses of [BooBSD/FuzzyPatternTM](https://github.com/BooBSD/FuzzyPatternTM) (commit e25a51e) evaluated on every node; graph vote = $k_j$-th largest node vote; feedback on one node that reaches the graph vote. |
| `bench/fptm_study.py` | Full study: 18-configuration grid per fold or split (`select`), selected configuration with three seeds (`final`), matched $L_F=1$ control (`ctrl`), flat FPTM (`flat_select`, `flat_final`), permuted-label models (`perm`). |
| `bench/gtm_extra.py` | GraphTM runs of the comparison: two further seeds on the DNA tasks, clause budgets of 40 and 200. |
| `bench/fptm_report.py`, `fptm_results.py` | Comparison, controls, selection, size, and window tables; `results/fptm_summary.json`. |
| `bench/fptm_hw.py` | Graph FPTM on the AP: cost, sensitivity, functional simulation with search errors. |
| `bench/interp_r1.py` | Interpretability of both models on *E. coli* promoters (Section 5.3, Table S5, Fig. 2); writes `interp_fptm.json`, `tab_interp.tex`, and the profile figures. |
| `bench/interp_fptm.py` | Helper functions; its own `main()` is a legacy analysis that writes `*_legacy` files only. |
| `bench/rebal_test.py` | Power-law class rebalancing on the two imbalanced DNA tasks (no gain; not used). |
| `bench/fptm_epochs.py`, `gtm_epochs.py`, `fptm_epochs_report.py` | Training-length study, 300 epochs, both models, first five splits. |
| `results/fptm_study/` | Per-run logs (JSON lines, per-epoch accuracies, test scores) and first-seed models (`models/*.npz`). |

In the reference FPTM code the specificity is `s = round(F/S)`, with `F` the number of features.
Our `s = 2` (the exclusion count e of the paper) therefore corresponds to `S = F/2`, and `s = 1` to `S = F`.
Runs are deterministic for a given seed: the split-seed run of the selected configuration repeats its
selection run exactly.

```bash
export GTM_THREADS=1
for st in select final ctrl flat_select flat_final; do python3 bench/fptm_study.py $st MUTAG; done
python3 bench/gtm_extra.py budget MUTAG
python3 bench/fptm_report.py && python3 bench/fptm_hw.py && python3 bench/rcv_analysis.py
```

## Requirements

Python 3.13 and the packages in `requirements.txt`, which lists the versions used for the reported
results. GraphTM runs on the CPU. The GNN and CNN baselines use PyTorch and PyTorch Geometric.

## Data

The datasets are public and are not redistributed here. `get_data.sh` downloads them into the
expected paths:

- TU datasets: `dataset.zip` of [weihua916/powerful-gnns](https://github.com/weihua916/powerful-gnns),
  unpacked to `datasets/dataset`;
- promoter sets of Umarov and Solovyev (2017):
  [solovictor/CNNPromoterData](https://github.com/solovictor/CNNPromoterData), cloned to `data_dl/promoters`.

## Reproducing the results

All scripts use paths relative to the repository root. Run them from there.

The tables, statistics, and cost estimates are regenerated from the logs in `results/` without
retraining:

```bash
python3 bench/gen_tables.py        # TU tables (GNN size table: tab_size_tu_gnn.tex)
python3 bench/fptm_report.py       # Table 1, controls, selection, size (tab_size.tex), window tables
python3 bench/fptm_textstats.py    # numbers quoted in the text
python3 bench/fptm_hw.py nosim     # Table 3 and AP simulation table (stored simulation results)
python3 bench/interp_r1.py         # Section 5.3, Table S5, Fig. 2
python3 bench/fptm_epochs_report.py  # training-length table
python3 bench/stats.py             # TU significance tests
python3 bench/rcv_analysis.py      # motif tables, tests, critical-difference figure
python3 bench/interp_tests.py      # split-level interpretability tests
python3 bench/hw_eval.py           # projected inference cost
python3 bench/hw_sensitivity.py    # cost-model sensitivity cases
python3 bench/pareto_rcv.py        # accuracy-energy Pareto analysis and Fig. 3 (PLOT_ONLY=1 redraws from pareto_rcv.json)
```

`hw_eval.py` and `pareto_rcv.py` also read sequence lengths from the promoter data, so run
`get_data.sh` first. Run from the repository root, these scripts reproduce the files in `results/` byte for byte.
The PDF figures differ only in their embedded time stamps.

The training runs are recorded as command lines in `bench/pipeline.sh` and `bench/lane_*.sh`.
GraphTM training runs single-threaded (`GTM_THREADS=1`).

## Notes

- The hardware figures are analytical projections. Only the CAM compare energy is a silicon
  measurement (65 nm). The other constants are 45 nm estimates (Horowitz, ISSCC 2014).

## License

MIT License, see `LICENSE`. `cpugtm/` is derived from cair/GraphTsetlinMachine, which is also
distributed under the MIT License. Its copyright notice is kept in `cpugtm/LICENSE_GraphTsetlinMachine`.
