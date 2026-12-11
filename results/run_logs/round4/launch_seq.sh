#!/bin/bash
cd "D:/Connor's_Drive/heart-murmur"
export OMP_NUM_THREADS=1
L=results/run_logs/round4
for p in primary rep1 rep2 rep3; do
  .venv/Scripts/python.exe code/analysis/round4/d52.py $p > $L/d52_$p.log 2>&1; echo "exit $?" >> $L/d52_$p.log
done
.venv/Scripts/python.exe code/analysis/round4/run_rep4_expert.py > $L/rep4_expert.log 2>&1; echo "exit $?" >> $L/rep4_expert.log
.venv/Scripts/python.exe code/analysis/round4/d52.py rep4 > $L/d52_rep4.log 2>&1; echo "exit $?" >> $L/d52_rep4.log
.venv/Scripts/python.exe code/analysis/round4/d52_readout.py > $L/d52_readout.log 2>&1; echo "exit $?" >> $L/d52_readout.log
touch $L/D52_DONE
