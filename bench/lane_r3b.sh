#!/bin/bash
cd /home/claude/graphtm
while kill -0 242 2>/dev/null; do sleep 30; done
python3 bench/gtm_extra.py ts Ecoli-native,IMDBBINARY,IMDBMULTI
python3 bench/gtm_extra.py tsx MouseTATA-shuf,Ecoli-shuf,Ecoli-native,IMDBBINARY,IMDBMULTI,Synth-spacing
python3 bench/gtm_extra.py tsseeds MouseTATA-shuf,Ecoli-shuf,Ecoli-native,IMDBBINARY,IMDBMULTI,Synth-spacing
echo LANE_DONE
