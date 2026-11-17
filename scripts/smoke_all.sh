#!/usr/bin/env bash
# Preparation-mode smoke test of every runner/config (<= 20 patients, no metrics).
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export PYTHONPATH=src HF_HUB_DISABLE_TELEMETRY=1
for c in m_attention_mtl m_mean_pool m_single_task_grading m_no_loc_aux m_hier_B; do
  $PY -W ignore -m hm.run_multispot --config configs/$c.yaml 2>&1 | grep -E "smoke test|Error|Traceback|fold=0 seed=0"
done
$PY -W ignore -m hm.run_late_fusion --config configs/b0_late_fusion.yaml 2>&1 | grep -E "smoke test|Error|Traceback|task="
for c in b0_class_weighted b0_heard_at_spot; do
  $PY -W ignore -m hm.run_late_fusion --config configs/$c.yaml --tasks grading 2>&1 | grep -E "smoke test|Error|Traceback"
done
echo ALL_SMOKE_DONE
