#!/bin/bash
cd /home/claude/graphtm
while pgrep -f "lane_r1b.sh" >/dev/null || pgrep -f "lane_r1c.sh" >/dev/null; do sleep 60; done
python3 bench/gtm_extra.py tsx MouseTATA-shuf,Ecoli-shuf,Ecoli-native,Synth-spacing,IMDBBINARY,IMDBMULTI
echo LANE_E_DONE
