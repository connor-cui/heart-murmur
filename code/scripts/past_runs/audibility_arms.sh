#!/usr/bin/env bash
# D30: per-spot audibility supervision. m_aud on all three partitions (decision rule), m_cycle_aud on the
# primary partition (explanatory), paired comparisons against M, and location analysis on m_aud.
# Resumable (.done markers in results/run_logs/audibility_arms/). One step at a time. Do not edit while running.
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/Scripts/python.exe
export PYTHONPATH=code/src HF_HUB_DISABLE_TELEMETRY=1 HM_DATASET=circor LOKY_MAX_CPU_COUNT=2
AUTH="--full-mode --user-authorized"
LOG=results/run_logs/audibility_arms; mkdir -p "$LOG"
step() {
  local name="$1"; shift
  if [ -f "$LOG/$name.done" ]; then echo "== $name (done, skipped)"; return 0; fi
  echo "== $name start $(date '+%T')"
  if ! "$@" > "$LOG/$name.log" 2>&1; then echo "FAILED: $name (see $LOG/$name.log)"; return 1; fi
  date '+%F %T' > "$LOG/$name.done"; echo "== $name done $(date '+%T')"
}
run_dir() { ls -d results/experiments/*_"$1"_full$2 2>/dev/null | grep -v _failed_ | tail -1; }
unset HM_SPLIT_TAG
step m_aud_primary       $PY -W ignore -m heart_murmur.run.train_test_model_m --config code/configs/model_m/m_aud.yaml $AUTH
step m_cycle_aud_primary $PY -W ignore -m heart_murmur.run.train_test_model_m --config code/configs/model_m/m_cycle_aud.yaml $AUTH
M=results/experiments/20261117-215827_m_attention_mtl_full
step cmp_primary $PY -W ignore -m heart_murmur.run.compare_models --reference $M --runs $(run_dir m_aud "") $(run_dir m_cycle_aud "") --out results/tables/audibility_arms/primary
step loc_primary $PY -W ignore -m heart_murmur.run.location_check --run $(run_dir m_aud "") $AUTH
for tag in rep1 rep2; do
  export HM_SPLIT_TAG=$tag
  step "m_aud_$tag" $PY -W ignore -m heart_murmur.run.train_test_model_m --config code/configs/model_m/m_aud.yaml $AUTH
  step "cmp_$tag"   $PY -W ignore -m heart_murmur.run.compare_models --reference "$(run_dir m_attention_mtl "_split-$tag")" --runs "$(run_dir m_aud "_split-$tag")" --out results/tables/audibility_arms/$tag
done
unset HM_SPLIT_TAG
echo "AUD_DONE $(date '+%F %T')"
