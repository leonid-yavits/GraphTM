#!/bin/bash
cd /home/claude/graphtm
while pgrep -f "lane_r1d.sh" >/dev/null || pgrep -f "lane_r1e.sh" >/dev/null; do sleep 60; done
python3 bench/gtm_extra.py tsseeds HumanNonTATA-shuf,MouseTATA-native,Bsub-native,MUTAG,PTC,PROTEINS,NCI1 > logs/tsseeds_1.log 2>&1 &
python3 bench/gtm_extra.py tsseeds MouseTATA-shuf,Ecoli-shuf,Ecoli-native,Synth-spacing,IMDBBINARY,IMDBMULTI > logs/tsseeds_2.log 2>&1
wait
echo LANE_F_DONE
