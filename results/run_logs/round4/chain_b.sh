#!/bin/bash
# Round 4 chain B (restartable): D55 on five partitions (rep4 waits for the rep4 expert cell), then the readout.
cd "D:/Connor's_Drive/heart-murmur"
export OMP_NUM_THREADS=2
L=results/run_logs/round4
py=.venv/Scripts/python.exe
for p in primary rep1 rep2 rep3 rep4; do
  while [ ! -f "$($py -c "import sys;sys.path.insert(0,'code/analysis/overnight/grid');import csimple_ref as c,runner as r;print(r.cell_path(c.ref_cell('expert'),'$p','real'))")" ]; do sleep 120; done
  $py code/analysis/round4/d55.py $p >> $L/d55_$p.log 2>&1 || exit 1
done
$py code/analysis/round4/d55_readout.py > $L/d55_readout.log 2>&1 || exit 1
touch $L/D55_DONE $L/CHAIN_B_DONE
