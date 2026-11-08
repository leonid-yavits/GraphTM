#!/bin/bash
# Ablations on the histogram-proof motif tasks: no position bins; forced depth 2 (E. coli only, cost).
cd "$(dirname "$0")/.."
for d in Ecoli-shuf MouseTATA-shuf; do
  python3 -u bench/seq_gtm.py $d eval 0 '{"pos": 0}' GraphTM-nopos 2>&1 | grep --line-buffered -v -i warn
done
python3 -u bench/seq_gtm.py Ecoli-shuf eval 0 '{"depth": 2}' GraphTM-d2 2>&1 | grep --line-buffered -v -i warn
echo ABL_DONE
