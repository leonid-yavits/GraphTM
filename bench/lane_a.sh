#!/bin/bash
cd "$(dirname "$0")/.."
for d in "$@"; do
  for cap in 0 -4; do python3 -u bench/seq_gtm.py $d select $cap 2>&1 | grep --line-buffered -v -i warn; done
  for cap in 0 -4; do python3 -u bench/seq_gtm.py $d eval $cap 2>&1 | grep --line-buffered -v -i warn; done
done
echo LANE_DONE
