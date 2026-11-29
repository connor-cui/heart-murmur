#!/usr/bin/env bash
# Rerun of B0-cw on partition rep2 after an out-of-memory failure (2026-11-18 13:05; 5.8 GB machine).
# Waits for code/scripts/past_runs/repeated_partitions.sh to finish, then reruns with joblib capped at 2 worker processes
# (LOKY_MAX_CPU_COUNT=2) and XGBoost at 2 threads. Same config and code; only parallelism differs.
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/Scripts/python.exe
export PYTHONPATH=code/src HF_HUB_DISABLE_TELEMETRY=1 HM_DATASET=circor HM_SPLIT_TAG=rep2
export LOKY_MAX_CPU_COUNT=2 OMP_NUM_THREADS=2
AUTH="--full-mode --user-authorized"
LOG=results/run_logs/repeated_partitions
step() {
  local name="$1"; shift
  if [ -f "$LOG/$name.done" ]; then echo "== $name (done, skipped)"; return 0; fi
  echo "== $name start $(date '+%T')"
  if ! "$@" > "$LOG/$name.log" 2>&1; then echo "FAILED: $name (see $LOG/$name.log)"; return 1; fi
  date '+%F %T' > "$LOG/$name.done"; echo "== $name done $(date '+%T')"
}
until grep -q "REPS_DONE" "$LOG/reps.txt"; do sleep 30; done
step b0cw_rep2 $PY -W ignore -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b0_class_weighted.yaml $AUTH || exit 1
M=$(ls -d results/experiments/*_m_attention_mtl_full_split-rep2 | tail -1); B1=$(ls -d results/experiments/*_b1_ast_probe_full_split-rep2 | tail -1)
B0=$(ls -d results/experiments/*_b0_class_weighted_full_split-rep2 | tail -1)
step cmp_b0cw_rep2 $PY -W ignore -m heart_murmur.run.compare_models --reference "$B0" --runs "$M" "$B1" --out results/tables/repeated_partitions/rep2/vs_b0cw
echo "RERUN_DONE $(date '+%F %T')"
