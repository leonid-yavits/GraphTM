#!/bin/bash
# Round-1 revision lane B
cd /home/claude/graphtm
while pgrep -f "fptm_study.py ctrl MouseTATA-native" >/dev/null; do sleep 30; done
CTRL_ALL_SEEDS=1 CTRL_SEL_L1=1 python3 bench/fptm_study.py ctrl MouseTATA-native,MouseTATA-shuf,Ecoli-shuf,Synth-spacing,NCI1,IMDBBINARY,IMDBMULTI
python3 bench/gtm_extra.py ts MouseTATA-native,MouseTATA-shuf,Ecoli-shuf,Ecoli-native,Synth-spacing,IMDBBINARY,IMDBMULTI
echo LANE_B_DONE
