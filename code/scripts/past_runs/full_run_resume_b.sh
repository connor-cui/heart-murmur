#!/usr/bin/env bash
# Resume of code/scripts/past_runs/full_run.sh, started 2026-11-17 ~23:05.
# Why: B1 was killed for lack of memory (5.8 GB machine) while lane A ran in parallel. B1 is the arm that
# attributes M's gain (representation vs joint model), so it runs first; lane A's b0_auto was stopped
# ~10 min in and re-runs afterwards. Steps now run ONE AT A TIME. Same .done markers; finished steps skip.
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/Scripts/python.exe
export PYTHONPATH=code/src HF_HUB_DISABLE_TELEMETRY=1 HM_DATASET=circor
AUTH="--full-mode --user-authorized"
LOG=results/run_logs/full_run
step() {
  local name="$1"; shift
  if [ -f "$LOG/$name.done" ]; then echo "== $name (done, skipped)"; return 0; fi
  echo "== $name start $(date '+%T')"
  if ! "$@" > "$LOG/$name.log" 2>&1; then echo "FAILED: $name (see $LOG/$name.log)"; return 1; fi
  date '+%F %T' > "$LOG/$name.done"; echo "== $name done $(date '+%T')"
}
[ -f "$LOG/b1.log" ] && mv "$LOG/b1.log" "$LOG/b1_oom_attempt1.log"
step b1          $PY -W ignore -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b1_ast_probe.yaml $AUTH
step b0_auto     $PY -W ignore -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b0_auto_s1.yaml $AUTH
step emb_cnn14   $PY -W ignore -m heart_murmur.methods.features.ast_embeddings --max-patients 0 --threads 6 --encoder panns_cnn14_8k
for c in m_cnn14_8k m_auto_s1 m_audio_only; do
  step "$c"      $PY -W ignore -m heart_murmur.run.train_test_model_m --config $(ls code/configs/*/$c.yaml) $AUTH
done
step b0_audio    $PY -W ignore -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b0_audio_only.yaml $AUTH
echo "RESUME_DONE $(date '+%F %T')"
