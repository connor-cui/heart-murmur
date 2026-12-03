#!/usr/bin/env bash
# D44: C-simple-plus on three partitions, then each idea alone on primary, then the readout.
cd "D:/Connor's_Drive/heart-murmur"
for job in "plus primary" "plus rep1" "plus rep2" "extra primary" "timing primary"; do
  set -- $job
  for attempt in 1 2 3; do
    echo "== $1 $2 try $attempt $(date)"
    OMP_NUM_THREADS=2 .venv/Scripts/python.exe -u -W ignore code/analysis/c_simple_plus.py $1 $2 > "results/run_logs/d44/$1_$2.log" 2>&1 && break
    tail -n 3 "results/run_logs/d44/$1_$2.log"; sleep 300   # usually out of memory: wait and retry
  done
  tail -n 2 "results/run_logs/d44/$1_$2.log"
done
.venv/Scripts/python.exe code/analysis/d44_readout.py > results/run_logs/d44/readout.log 2>&1
echo "== done $(date)"
