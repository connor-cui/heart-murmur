#!/bin/bash
# D61: fresh partition rep5 (rank 5 by label counts only), D42 finder marks, features, C-simple reference (plain finder).
# Restartable: each step skips work already saved.
cd "D:/Connor's_Drive/heart-murmur"
export OMP_NUM_THREADS=2
L=results/run_logs/round4
py=.venv/Scripts/python.exe
echo "== start $(date)" >> $L/rep5_pipeline.log
if [ ! -f data/splits_rep5/outer_folds.csv ]; then
  HM_SPLIT_TAG=rep5 PYTHONPATH=code/src $py -m heart_murmur.support.data.splits --rank 5 >> $L/rep5_pipeline.log 2>&1 || exit 1
fi
[ -f data/interim/overnight/marks/plain_rep5.csv.gz ] || { $py code/analysis/overnight/grid/finder_marks.py marks plain rep5 2 >> $L/rep5_pipeline.log 2>&1 || exit 1; }
[ -f data/interim/overnight/frontend/plain_rep5__none.npz ] || $py code/analysis/overnight/grid/frontend_extract.py plain_rep5__none 2 >> $L/rep5_pipeline.log 2>&1 || exit 1
$py -c "import os,sys; os.chdir(\"D:/Connor's_Drive/heart-murmur\"); sys.path.insert(0,'code/analysis/overnight/grid'); import csimple_ref as c; print(c.run_ref('plain','rep5'), flush=True)" >> $L/rep5_pipeline.log 2>&1 || exit 1
echo "== done $(date)" >> $L/rep5_pipeline.log
touch $L/REP5_PIPELINE_DONE
