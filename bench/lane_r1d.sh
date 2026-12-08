#!/bin/bash
cd /home/claude/graphtm
while pgrep -f "lane_r1a.sh" >/dev/null; do sleep 60; done
python3 bench/gtm_extra.py tsx MouseTATA-native,HumanNonTATA-shuf,Bsub-native,MUTAG,PTC,PROTEINS,NCI1
echo LANE_D_DONE
