#!/bin/bash
cd /home/claude/graphtm
python3 bench/gtm_extra.py ts NCI1,Synth-spacing
python3 bench/gtm_extra.py tsx HumanNonTATA-shuf,MouseTATA-native,Bsub-native,MUTAG,PTC,PROTEINS,NCI1,Synth-spacing
python3 bench/gtm_extra.py tsseeds HumanNonTATA-shuf,MouseTATA-native,Bsub-native,MUTAG,PTC,PROTEINS,NCI1,Synth-spacing
echo LANE_DONE
