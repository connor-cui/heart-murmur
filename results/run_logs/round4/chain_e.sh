#!/bin/bash
# Round 4 chain E (restartable): D58 on five partitions (rep4 waits for its cell), readout after D57.
cd "D:/Connor's_Drive/heart-murmur"
export OMP_NUM_THREADS=2
L=results/run_logs/round4
py=.venv/Scripts/python.exe
for p in primary rep1 rep2 rep3 rep4; do
  $py code/analysis/round4/d58.py $p >> $L/d58_$p.log 2>&1 || exit 1
done
while [ ! -f $L/D57_DONE ]; do sleep 300; done
$py code/analysis/round4/d58_readout.py > $L/d58_readout.log 2>&1 || exit 1
touch $L/D58_DONE $L/CHAIN_E_DONE
