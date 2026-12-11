#!/bin/bash
cd "D:/Connor's_Drive/heart-murmur"
export OMP_NUM_THREADS=1
.venv/Scripts/python.exe code/analysis/round4/run_rep4_expert.py > results/run_logs/round4/rep4_expert.log 2>&1
echo "exit $?" >> results/run_logs/round4/rep4_expert.log
