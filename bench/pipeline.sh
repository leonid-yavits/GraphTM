#!/bin/bash
# Runs after the small-dataset grid: evaluate selected configs, then grid+eval the large sets.
cd "$(dirname "$0")/.."
export GTM_THREADS=1
while pgrep -f "run_gtm.py .* select" > /dev/null; do sleep 20; done
for d in MUTAG PTC IMDBBINARY IMDBMULTI; do
  cfg=$(python3 bench/select_best.py $d)
  echo "EVAL $d $cfg"
  python3 -u bench/run_gtm.py $d eval 40 "$cfg" GraphTM 2>&1 | grep --line-buffered -v -i warn
done
for d in PROTEINS NCI1; do
  python3 -u bench/run_gtm.py $d select 30 2>&1 | grep --line-buffered -v -i warn
  cfg=$(python3 bench/select_best.py $d)
  echo "EVAL $d $cfg"
  python3 -u bench/run_gtm.py $d eval 30 "$cfg" GraphTM 2>&1 | grep --line-buffered -v -i warn
done
echo PIPELINE_DONE
