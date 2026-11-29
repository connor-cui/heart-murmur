#!/usr/bin/env bash
# FULL real-data run (class project; user-authorised 2026-11-17, see docs/compliance_review.md).
# Resumable: each finished step leaves a .done marker in results/run_logs/full_run/ and is skipped next time.
# Two lanes run in parallel: (A) MFCC baselines, (B) embeddings + unified-model arms.
# Usage: bash code/scripts/past_runs/full_run.sh      Do not edit while running.
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/Scripts/python.exe
export PYTHONPATH=code/src HF_HUB_DISABLE_TELEMETRY=1 HM_DATASET=circor
AUTH="--full-mode --user-authorized"
LOG=results/run_logs/full_run; mkdir -p "$LOG"
step() {
  local name="$1"; shift
  if [ -f "$LOG/$name.done" ]; then echo "== $name (done, skipped)"; return 0; fi
  echo "== $name start $(date '+%T')"
  if ! "$@" > "$LOG/$name.log" 2>&1; then echo "FAILED: $name (see $LOG/$name.log)"; return 1; fi
  date '+%F %T' > "$LOG/$name.done"; echo "== $name done $(date '+%T')"
}
lane_a() {
  step mfcc        $PY -W ignore -m heart_murmur.methods.features.mfcc_features --max-patients 0 --workers 4 || return 1
  step b0_cw       $PY -W ignore -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b0_class_weighted.yaml $AUTH || return 1
  step b0          $PY -W ignore -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b0_late_fusion.yaml $AUTH || return 1
  step b0_heard    $PY -W ignore -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b0_heard_at_spot.yaml $AUTH || return 1
  step segcheck    $PY -W ignore -m heart_murmur.run.heartbeat_detector_check $AUTH || return 1
  step b0_auto     $PY -W ignore -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b0_auto_s1.yaml $AUTH || return 1
  step b0_audio    $PY -W ignore -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b0_audio_only.yaml $AUTH || return 1
}
lane_b() {
  step emb_ast     $PY -W ignore -m heart_murmur.methods.features.ast_embeddings --max-patients 0 --threads 6 || return 1
  for c in m_attention_mtl m_mean_pool m_hier_B m_single_task_grading m_no_loc_aux; do
    step "$c"      $PY -W ignore -m heart_murmur.run.train_test_model_m --config $(ls code/configs/*/$c.yaml) $AUTH || return 1
  done
  step b1          $PY -W ignore -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b1_ast_probe.yaml $AUTH || return 1
  step emb_cnn14   $PY -W ignore -m heart_murmur.methods.features.ast_embeddings --max-patients 0 --threads 6 --encoder panns_cnn14_8k || return 1
  for c in m_cnn14_8k m_auto_s1 m_audio_only; do
    step "$c"      $PY -W ignore -m heart_murmur.run.train_test_model_m --config $(ls code/configs/*/$c.yaml) $AUTH || return 1
  done
}
lane_a > "$LOG/lane_a.txt" 2>&1 &
lane_b > "$LOG/lane_b.txt" 2>&1 &
wait
echo "FULL_RUN_LANES_DONE $(date '+%F %T')" >> "$LOG/lane_b.txt"
