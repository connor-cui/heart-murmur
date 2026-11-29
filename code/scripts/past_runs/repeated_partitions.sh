#!/usr/bin/env bash
# D28 repeated-partition check: B1, M and B0-cw on partitions rep1 (seed 6) and rep2 (seed 45), one at a time,
# then the paired comparisons per partition. Resumable via .done markers in results/run_logs/repeated_partitions/.
# Usage: bash code/scripts/past_runs/repeated_partitions.sh     Do not edit while running.
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/Scripts/python.exe
export PYTHONPATH=code/src HF_HUB_DISABLE_TELEMETRY=1 HM_DATASET=circor
AUTH="--full-mode --user-authorized"
LOG=results/run_logs/repeated_partitions; mkdir -p "$LOG"
step() {
  local name="$1"; shift
  if [ -f "$LOG/$name.done" ]; then echo "== $name (done, skipped)"; return 0; fi
  echo "== $name start $(date '+%T')"
  if ! "$@" > "$LOG/$name.log" 2>&1; then echo "FAILED: $name (see $LOG/$name.log)"; return 1; fi
  date '+%F %T' > "$LOG/$name.done"; echo "== $name done $(date '+%T')"
}
latest() { ls -d results/experiments/*_"$1"_full_split-"$2" 2>/dev/null | tail -1; }
for tag in rep1 rep2; do
  export HM_SPLIT_TAG=$tag
  step "b1_$tag"    $PY -W ignore -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b1_ast_probe.yaml $AUTH
  step "m_$tag"     $PY -W ignore -m heart_murmur.run.train_test_model_m --config code/configs/model_m/m_attention_mtl.yaml $AUTH
  step "b0cw_$tag"  $PY -W ignore -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b0_class_weighted.yaml $AUTH
  M=$(latest m_attention_mtl $tag); B1=$(latest b1_ast_probe $tag); B0=$(latest b0_class_weighted $tag)
  if [ -n "$M" ] && [ -n "$B1" ] && [ -n "$B0" ]; then
    step "cmp_b0cw_$tag" $PY -W ignore -m heart_murmur.run.compare_models --reference "$B0" --runs "$M" "$B1" --out results/tables/repeated_partitions/$tag/vs_b0cw
    step "cmp_b1_$tag"   $PY -W ignore -m heart_murmur.run.compare_models --reference "$B1" --runs "$M" --out results/tables/repeated_partitions/$tag/vs_b1
  else
    echo "SKIP compare $tag: missing run (M=$M B1=$B1 B0=$B0)"
  fi
done
unset HM_SPLIT_TAG
echo "REPS_DONE $(date '+%F %T')"
