#!/bin/bash
# Round 4 chain C (restartable): D56 pretraining once, then five partitions (rep4 waits for its cell), readout after D55.
cd "D:/Connor's_Drive/heart-murmur"
export OMP_NUM_THREADS=2
L=results/run_logs/round4
py=.venv/Scripts/python.exe
O=data/external/datasets
while [ ! -f $O/outside_features.npz ]; do sleep 120; done
[ -f $O/d56_encoder.pt ] && [ -f $O/d56_pca.npz ] || { $py code/analysis/round4/d56.py pretrain >> $L/d56_pretrain.log 2>&1 || exit 1; }
for p in primary rep1 rep2 rep3 rep4; do
  while [ ! -f "$($py -c "import sys;sys.path.insert(0,'code/analysis/overnight/grid');import csimple_ref as c,runner as r;print(r.cell_path(c.ref_cell('expert'),'$p','real'))")" ]; do sleep 120; done
  $py code/analysis/round4/d56.py $p >> $L/d56_$p.log 2>&1 || exit 1
done
while [ ! -f $L/D55_DONE ]; do sleep 300; done
$py code/analysis/round4/d56_readout.py > $L/d56_readout.log 2>&1 || exit 1
touch $L/D56_DONE $L/CHAIN_C_DONE
