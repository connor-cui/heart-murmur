#!/bin/bash
# D62: fresh partition rep6, then C-simple, MR and the B4 contrast. Restartable: saved work is skipped.
cd "D:/Connor's_Drive/heart-murmur"
export OMP_NUM_THREADS=6
L=results/run_logs/round4
py=.venv/Scripts/python.exe
echo "== start $(date)" >> $L/rep6_pipeline.log
[ -f data/splits_rep6/outer_folds.csv ] || HM_SPLIT_TAG=rep6 PYTHONPATH=code/src $py -m heart_murmur.support.data.splits --rank 6 >> $L/rep6_pipeline.log 2>&1 || exit 1
$py -W ignore code/analysis/round4/d62.py >> $L/rep6_pipeline.log 2>&1 || exit 1
echo "== done $(date)" >> $L/rep6_pipeline.log
touch $L/REP6_PIPELINE_DONE
