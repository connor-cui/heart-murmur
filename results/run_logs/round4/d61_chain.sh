#!/bin/bash
# D61: waits for the rep5 pipeline, then runs the single confirmatory contrast.
cd "D:/Connor's_Drive/heart-murmur"
export OMP_NUM_THREADS=2
L=results/run_logs/round4
while [ ! -f $L/REP5_PIPELINE_DONE ]; do sleep 120; done
.venv/Scripts/python.exe code/analysis/round4/d61.py > $L/d61.log 2>&1 || exit 1
touch $L/D61_CHAIN_DONE
