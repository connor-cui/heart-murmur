#!/usr/bin/env bash
# D29: cycle-synchronous front end. All four arms on the primary partition; the candidate (m_cycle_ast) on
# rep1/rep2 as well (decision rule needs all three). Then paired comparisons against M on each partition.
# Resumable (.done markers in results/run_logs/cycle_arms/). One step at a time (5.8 GB RAM). Do not edit while running.
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/Scripts/python.exe
export PYTHONPATH=code/src HF_HUB_DISABLE_TELEMETRY=1 HM_DATASET=circor LOKY_MAX_CPU_COUNT=2
AUTH="--full-mode --user-authorized"
LOG=results/run_logs/cycle_arms; mkdir -p "$LOG"
step() {
  local name="$1"; shift
  if [ -f "$LOG/$name.done" ]; then echo "== $name (done, skipped)"; return 0; fi
  echo "== $name start $(date '+%T')"
  if ! "$@" > "$LOG/$name.log" 2>&1; then echo "FAILED: $name (see $LOG/$name.log)"; return 1; fi
  date '+%F %T' > "$LOG/$name.done"; echo "== $name done $(date '+%T')"
}
run_dir() { ls -d results/experiments/*_"$1"_full$2 2>/dev/null | grep -v _failed_ | tail -1; }
# primary partition
unset HM_SPLIT_TAG
for c in m_cycle_ast m_cycle m_cycle_auto m_cycle_ast_auto; do
  step "${c}_primary" $PY -W ignore -m heart_murmur.run.train_test_model_m --config $(ls code/configs/*/$c.yaml) $AUTH
done
M=results/experiments/20261117-215827_m_attention_mtl_full
RUNS=""; for c in m_cycle_ast m_cycle m_cycle_auto m_cycle_ast_auto; do d=$(run_dir $c ""); [ -n "$d" ] && RUNS="$RUNS $d"; done
step cmp_primary $PY -W ignore -m heart_murmur.run.compare_models --reference $M --runs $RUNS --out results/tables/cycle_arms/primary
# replicate partitions: candidate only
for tag in rep1 rep2; do
  export HM_SPLIT_TAG=$tag
  step "m_cycle_ast_$tag" $PY -W ignore -m heart_murmur.run.train_test_model_m --config code/configs/model_m/m_cycle_ast.yaml $AUTH
  MR=$(run_dir m_attention_mtl "_split-$tag"); CR=$(run_dir m_cycle_ast "_split-$tag")
  step "cmp_$tag" $PY -W ignore -m heart_murmur.run.compare_models --reference "$MR" --runs "$CR" --out results/tables/cycle_arms/$tag
done
unset HM_SPLIT_TAG
echo "CYCLE_DONE $(date '+%F %T')"
