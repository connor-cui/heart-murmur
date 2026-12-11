#!/bin/bash
cd "D:/Connor's_Drive/heart-murmur"
export OMP_NUM_THREADS=1
L=results/run_logs/round4
while [ ! -f $L/D53_DONE ]; do sleep 60; done
for p in primary rep1 rep2 rep3 rep4; do
  .venv/Scripts/python.exe code/analysis/round4/d54.py $p > $L/d54_$p.log 2>&1; echo "exit $?" >> $L/d54_$p.log
done
.venv/Scripts/python.exe code/analysis/round4/d53_d54_readout.py > $L/d53_d54_readout.log 2>&1; echo "exit $?" >> $L/d53_d54_readout.log
touch $L/D54_DONE
