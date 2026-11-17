#!/usr/bin/env bash
# End-to-end positive control on SYNTHETIC CirCor-format data (no patients).
# Runs every pipeline stage including metrics, inside data/interim/synthetic_ws (git-ignored).
# Do not edit while running.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export PYTHONPATH=src HF_HUB_DISABLE_TELEMETRY=1
export HM_WORKSPACE="$PWD/data/interim/synthetic_ws" HM_DATASET_VERSION=synthetic-v1
if [ ! -f "$HM_WORKSPACE/data/splits/outer_folds.csv" ]; then
  rm -rf "$HM_WORKSPACE"
  $PY -W ignore -m hm.data.synthetic --out "$HM_WORKSPACE" --n 120
  $PY -W ignore -m hm.data.build_tables
  $PY -W ignore -m hm.data.make_patients > /dev/null
  $PY -W ignore -m hm.data.splits > /dev/null
fi
for c in b0_late_fusion b0_class_weighted b1_ast_probe; do
  echo "== $c"; $PY -W ignore -m hm.run_late_fusion --config configs/$c.yaml 2>&1 | grep -E "^\{|Error|Traceback|mode="
done
for c in m_attention_mtl m_mean_pool m_hier_B; do
  echo "== $c"; $PY -W ignore -m hm.run_multispot --config configs/$c.yaml 2>&1 | grep -E "^\{|Error|Traceback|mode="
done
E="$HM_WORKSPACE/experiments"
M=$(ls -d "$E"/*_m_attention_mtl_synthetic | tail -1)
echo "== location"; $PY -W ignore -m hm.run_location_analysis --run "$M" 2>&1 | tail -8
echo "== compare"
$PY -W ignore -m hm.run_compare --reference $(ls -d "$E"/*_b0_late_fusion_synthetic | tail -1) \
  --runs $(ls -d "$E"/*_b0_class_weighted_synthetic | tail -1) $(ls -d "$E"/*_b1_ast_probe_synthetic | tail -1) \
         "$M" $(ls -d "$E"/*_m_mean_pool_synthetic | tail -1) $(ls -d "$E"/*_m_hier_B_synthetic | tail -1) \
  --out "$HM_WORKSPACE/results/tables/synthetic_comparison" --n-boot 300 2>&1 | tail -40
echo SYNTHETIC_E2E_DONE
