#!/bin/bash
# D63 after D62. Restartable: partitions already fitted are skipped.
cd "D:/Connor's_Drive/heart-murmur"
export OMP_NUM_THREADS=6
L=results/run_logs/round4
until [ -f $L/REP6_PIPELINE_DONE ]; do sleep 30; done
echo "== start $(date)" >> $L/d63.log
.venv/Scripts/python.exe -W ignore code/analysis/round4/d63.py >> $L/d63.log 2>&1 || exit 1
echo "== done $(date)" >> $L/d63.log
touch $L/D63_DONE
