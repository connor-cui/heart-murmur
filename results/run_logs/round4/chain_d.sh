#!/bin/bash
# Round 4 chain D (restartable): D57 on five partitions (rep4 waits for its cell), readout after D55 and D56.
cd "D:/Connor's_Drive/heart-murmur"
export OMP_NUM_THREADS=2
L=results/run_logs/round4
py=.venv/Scripts/python.exe
for p in primary rep1 rep2 rep3 rep4; do
  $py code/analysis/round4/d57.py $p >> $L/d57_$p.log 2>&1 || exit 1
done
while [ ! -f $L/D55_DONE ] || [ ! -f $L/D56_DONE ]; do sleep 300; done
$py code/analysis/round4/d57_readout.py > $L/d57_readout.log 2>&1 || exit 1
touch $L/D57_DONE $L/CHAIN_D_DONE
