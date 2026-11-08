#!/bin/bash
cd "$(dirname "$0")/.."
for s in 1 2 3 4 5; do
  NUMBA_NUM_THREADS=1 python3 -u bench/validate_relational.py 150 100 $s 2>&1 | grep -v -i warn
  NUMBA_NUM_THREADS=1 python3 -u bench/validate_relational.py 2000 30 $s 2>&1 | grep -v -i warn
done
echo VAL_DONE
