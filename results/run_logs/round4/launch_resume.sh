#!/bin/bash
# Resume after the 2026-12-11 stop: rep4 expert fit, D52 rep4 + readout, then D53 and D54 in sequence.
cd "D:/Connor's_Drive/heart-murmur"
export OMP_NUM_THREADS=1
L=results/run_logs/round4
.venv/Scripts/python.exe code/analysis/round4/run_rep4_expert.py > $L/rep4_expert.log 2>&1; echo "exit $?" >> $L/rep4_expert.log
.venv/Scripts/python.exe code/analysis/round4/d52.py rep4 > $L/d52_rep4.log 2>&1; echo "exit $?" >> $L/d52_rep4.log
.venv/Scripts/python.exe code/analysis/round4/d52_readout.py > $L/d52_readout.log 2>&1; echo "exit $?" >> $L/d52_readout.log
touch $L/D52_DONE
bash $L/launch_d53.sh
bash $L/launch_d54.sh
