#!/bin/bash
cd /home/claude/graphtm
while kill -0 241 2>/dev/null; do sleep 30; done
python3 bench/gtm_extra.py ts NCI1
python3 bench/gtm_extra.py tsx HumanNonTATA-shuf,MouseTATA-native,Bsub-native,MUTAG,PTC,PROTEINS,NCI1
python3 bench/gtm_extra.py tsseeds HumanNonTATA-shuf,MouseTATA-native,Bsub-native,MUTAG,PTC,PROTEINS,NCI1
echo LANE_DONE
