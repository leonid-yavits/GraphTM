#!/bin/bash
# Round-1 revision lane A
cd /home/claude/graphtm
while pgrep -f "fptm_study.py ctrl HumanNonTATA" >/dev/null; do sleep 30; done
CTRL_ALL_SEEDS=1 CTRL_SEL_L1=1 python3 bench/fptm_study.py ctrl HumanNonTATA-shuf,Ecoli-native,Bsub-native,MUTAG,PTC,PROTEINS
python3 bench/gtm_extra.py ts HumanNonTATA-shuf,Bsub-native,MUTAG,PTC,PROTEINS,NCI1
echo LANE_A_DONE
