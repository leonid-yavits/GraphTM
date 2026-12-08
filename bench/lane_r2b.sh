#!/bin/bash
cd /home/claude/graphtm
python3 bench/gtm_extra.py ts Ecoli-native,IMDBBINARY,IMDBMULTI
python3 bench/gtm_extra.py tsx MouseTATA-shuf,Ecoli-shuf,Ecoli-native,IMDBBINARY,IMDBMULTI
python3 bench/gtm_extra.py tsseeds MouseTATA-shuf,Ecoli-shuf,Ecoli-native,IMDBBINARY,IMDBMULTI
echo LANE_DONE
