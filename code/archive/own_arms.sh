#!/usr/bin/env bash
# D37: model C with the student's own CS4320 code (C-own), the P3-style presence readout, and, only if
# C-own passes the D37 rule on the primary partition, C-own on the two replicate partitions.
# Resumable (.done markers in results/run_logs/own_arms/). One step at a time.
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
export PYTHONPATH=code/src HF_HUB_DISABLE_TELEMETRY=1 HM_DATASET=circor OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
AUTH="--full-mode --user-authorized"
W=${COURSE_WORKERS:-3}
LOG=results/run_logs/own_arms; mkdir -p "$LOG"
step() {
  local name="$1"; shift
  if [ -f "$LOG/$name.done" ]; then echo "== $name (done, skipped)"; return 0; fi
  echo "== $name start $(date '+%T')"
  if ! "$@" > "$LOG/$name.log" 2>&1; then echo "FAILED: $name (see $LOG/$name.log)"; return 1; fi
  date '+%F %T' > "$LOG/$name.done"; echo "== $name done $(date '+%T')"
}
run_dir() { ls -d results/experiments/*_"$1"_full$2 2>/dev/null | grep -v _failed_ | tail -1; }
OUT=results/tables/own_methods

unset HM_SPLIT_TAG
M=results/experiments/20261117-215827_m_attention_mtl_full
C=$(run_dir c_cycle "")
step c_own_primary $PY -W ignore -m heart_murmur.run.train_test_model_c --config code/archive/c_own.yaml $AUTH --workers $W || exit 1
CO=$(run_dir c_own "")
step cmp_vs_c_primary $PY -W ignore -m heart_murmur.run.compare_models --reference $C --runs $CO --out $OUT/primary/vs_c || exit 1
step cmp_vs_m_primary $PY -W ignore -m heart_murmur.run.compare_models --reference $M --runs $CO --out $OUT/primary/vs_m || exit 1
step presence $PY -W ignore code/archive/own_presence_readout.py $W || exit 1
step rule_primary $PY -W ignore code/archive/own_rule.py primary || exit 1

if grep -q '"passes": true' $OUT/primary/rule.json; then
  for tag in rep1 rep2; do
    export HM_SPLIT_TAG=$tag
    step "c_own_$tag" $PY -W ignore -m heart_murmur.run.train_test_model_c --config code/archive/c_own.yaml $AUTH --workers $W || exit 1
    CR=$(run_dir c_cycle "_split-$tag"); COR=$(run_dir c_own "_split-$tag")
    step "cmp_vs_c_$tag" $PY -W ignore -m heart_murmur.run.compare_models --reference "$CR" --runs "$COR" --out $OUT/$tag/vs_c || exit 1
    step "rule_$tag" $PY -W ignore code/archive/own_rule.py $tag || exit 1
  done
  unset HM_SPLIT_TAG
else
  echo "== C-own does not pass on the primary partition: replicate partitions not run (D37)"
fi
echo "OWN_DONE $(date '+%F %T')"
