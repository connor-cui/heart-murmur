#!/bin/bash
# Round 4 chain A (restartable; every step skips work already saved): rep4 expert fit, D52 rep4 + readout, D53, D54.
cd "D:/Connor's_Drive/heart-murmur"
export OMP_NUM_THREADS=1
L=results/run_logs/round4
E=results/experiments/round4
py=.venv/Scripts/python.exe
$py code/analysis/round4/run_rep4_expert.py >> $L/rep4_expert.log 2>&1 || exit 1
[ -f $E/rep4/d52.npz ] || { $py code/analysis/round4/d52.py rep4 >> $L/d52_rep4.log 2>&1 || exit 1; }
[ -f $L/D52_DONE ] || { $py code/analysis/round4/d52_readout.py > $L/d52_readout.log 2>&1 || exit 1; touch $L/D52_DONE; }
for p in primary rep1 rep2 rep3 rep4; do $py code/analysis/round4/d53.py $p >> $L/d53_$p.log 2>&1 || exit 1; done
touch $L/D53_DONE
for p in primary rep1 rep2 rep3 rep4; do $py code/analysis/round4/d54.py $p >> $L/d54_$p.log 2>&1 || exit 1; done
$py code/analysis/round4/d53_d54_readout.py > $L/d53_d54_readout.log 2>&1 || exit 1
touch $L/D54_DONE $L/CHAIN_A_DONE
