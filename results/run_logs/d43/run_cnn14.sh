#!/usr/bin/env bash
# D43 fix A: the two CNN14 + AdaBN runs, one after the other (restarted 2026-12-03 after the session ended mid-run)
cd "D:/Connor's_Drive/heart-murmur"
for c in m_cnn14_8k_adabn m_cnn14_8k_adabn_750; do
  echo "== $c $(date)"
  PYTHONPATH=code/src OMP_NUM_THREADS=4 .venv/Scripts/python.exe -u -W ignore -m heart_murmur.run.train_test_model_m \
    --config code/configs/model_m/$c.yaml --full-mode --user-authorized > "results/run_logs/d43/$c.log" 2>&1
  echo "exit $? $(date)"
done
