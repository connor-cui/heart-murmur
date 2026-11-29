#!/usr/bin/env bash
# D32: clinical Outcome task. out_only and m_out on all three partitions, then
#   Q1 m_out vs out_only (Outcome, run_compare), Q2 vs murmur rule (code/analysis/outcome_readouts.py),
#   Q3 m_out vs M (murmur primary endpoint, run_compare).
# Resumable (.done markers in results/run_logs/outcome_arms/). One step at a time. Do not edit while running.
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/Scripts/python.exe
export PYTHONPATH=code/src HF_HUB_DISABLE_TELEMETRY=1 HM_DATASET=circor LOKY_MAX_CPU_COUNT=2
AUTH="--full-mode --user-authorized"
LOG=results/run_logs/outcome_arms; mkdir -p "$LOG"
step() {
  local name="$1"; shift
  if [ -f "$LOG/$name.done" ]; then echo "== $name (done, skipped)"; return 0; fi
  echo "== $name start $(date '+%T')"
  if ! "$@" > "$LOG/$name.log" 2>&1; then echo "FAILED: $name (see $LOG/$name.log)"; return 1; fi
  date '+%F %T' > "$LOG/$name.done"; echo "== $name done $(date '+%T')"
}
run_dir() { ls -d results/experiments/*_"$1"_full$2 2>/dev/null | grep -v _failed_ | tail -1; }
for tag in primary rep1 rep2; do
  if [ "$tag" = primary ]; then unset HM_SPLIT_TAG; SFX=""; M=results/experiments/20261117-215827_m_attention_mtl_full
  else export HM_SPLIT_TAG=$tag; SFX="_split-$tag"; M=$(run_dir m_attention_mtl "$SFX"); fi
  step "out_only_$tag" $PY -W ignore -m heart_murmur.run.train_test_model_m --config code/configs/model_m/out_only.yaml $AUTH
  step "m_out_$tag"    $PY -W ignore -m heart_murmur.run.train_test_model_m --config code/configs/model_m/m_out.yaml $AUTH
  MO=$(run_dir m_out "$SFX"); OO=$(run_dir out_only "$SFX")
  step "q1_$tag" $PY -W ignore -m heart_murmur.run.compare_models --reference "$OO" --runs "$MO" --out results/tables/outcome_arms/$tag/q1_mout_vs_outonly
  step "q2_$tag" $PY -W ignore code/analysis/outcome_readouts.py --m "$M" --mout "$MO" --outonly "$OO" --out results/tables/outcome_arms/$tag/q2_vs_murmur_rule.json
  step "q3_$tag" $PY -W ignore -m heart_murmur.run.compare_models --reference "$M" --runs "$MO" --out results/tables/outcome_arms/$tag/q3_mout_vs_m
done
unset HM_SPLIT_TAG
echo "OUT_DONE $(date '+%F %T')"
