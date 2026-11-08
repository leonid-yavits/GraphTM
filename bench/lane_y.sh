#!/bin/bash
cd "$(dirname "$0")/.."
export GTM_THREADS=1
# A. single-factor readout ablation: published readout at the GraphTM-thr configuration
python3 -u bench/run_gtm.py PTC eval 40 '{"C": 500, "T": 250, "deg": 4, "depth": 1, "mil": 16, "s": 10.0, "cap": 0}' GraphTM-match 2>&1 | grep --line-buffered -v -i warn
python3 -u bench/run_gtm.py PROTEINS eval 40 '{"C": 500, "T": 250, "deg": 4, "depth": 1, "mil": 16, "s": 10.0, "cap": 0}' GraphTM-match 2>&1 | grep --line-buffered -v -i warn
python3 -u bench/run_gtm.py IMDBMULTI eval 40 '{"C": 500, "T": 250, "deg": 0, "depth": 1, "mil": 16, "s": 10.0, "cap": 0}' GraphTM-match 2>&1 | grep --line-buffered -v -i warn
python3 -u bench/run_gtm.py NCI1 eval 30 '{"C": 500, "T": 250, "deg": 4, "depth": 1, "mil": 16, "s": 10.0, "cap": 0}' GraphTM-match 2>&1 | grep --line-buffered -v -i warn
# D. logged validation runs
python3 -u cpugtm/test_xor_seq.py 2>&1 | grep --line-buffered -v -i warn
python3 -u bench/validate_relational.py 150 100 2>&1 | grep --line-buffered -v -i warn
python3 -u bench/validate_relational.py 2000 15 2>&1 | grep --line-buffered -v -i warn
# C. position-aware CNN on the promoter tasks
OMP_NUM_THREADS=1 python3 -u bench/seq_baselines.py Ecoli-shuf,Ecoli-native,Bsub-native,MouseTATA-shuf,MouseTATA-native,HumanNonTATA-shuf CNN-pos 2>&1 | grep --line-buffered -v -i warn
echo LANE_Y_DONE
