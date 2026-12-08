#!/bin/bash
cd /home/claude/graphtm
while pgrep -f "lane_r1a.sh" >/dev/null; do sleep 60; done
python3 bench/gtm_extra.py ts Synth-spacing,IMDBBINARY,IMDBMULTI
echo LANE_C_DONE
