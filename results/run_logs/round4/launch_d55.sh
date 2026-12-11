#!/bin/bash
cd "D:/Connor's_Drive/heart-murmur"
export OMP_NUM_THREADS=2
L=results/run_logs/round4
for p in primary rep1 rep2 rep3 rep4; do
  while [ ! -f "$(.venv/Scripts/python.exe -c "import sys;sys.path.insert(0,'code/analysis/overnight/grid');import csimple_ref as c,runner as r;print(r.cell_path(c.ref_cell('expert'),'$p','real'))")" ]; do sleep 120; done
  .venv/Scripts/python.exe code/analysis/round4/d55.py $p > $L/d55_$p.log 2>&1; echo "exit $?" >> $L/d55_$p.log
done
.venv/Scripts/python.exe code/analysis/round4/d55_readout.py > $L/d55_readout.log 2>&1; echo "exit $?" >> $L/d55_readout.log
touch $L/D55_DONE
