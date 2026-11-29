#!/usr/bin/env bash
# Synthetic positive AND negative control for the whole pipeline (no real patients).
#   positive: data/interim/synthetic_ws      planted murmur signal  -> arms should beat chance clearly
#   negative: data/interim/synthetic_null    same labels, NO murmur  -> attribute metrics must be ~chance
# Usage: bash code/scripts/checks/synthetic_e2e.sh            (FRESH=1 to regenerate the data)
# Do not edit while running (bash reads scripts incrementally).
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/Scripts/python.exe
export PYTHONPATH=code/src HF_HUB_DISABLE_TELEMETRY=1   # datasets are selected by name (code/configs/datasets.yaml)
LOGDIR="results/run_logs/setup/synthetic_e2e"; mkdir -p "$LOGDIR"

step() {  # step <name> <command...>: run, keep the full log, stop everything on failure.
  # Resumable: a step that already succeeded (marker file) is skipped, so an interrupted session can
  # simply re-run this script. Delete a marker (or use FRESH=1) to redo a step.
  local name="$1"; shift
  if [ -f "$LOGDIR/$name.done" ] && [ "${FRESH:-0}" != "1" ]; then echo "== $name (done earlier, skipped)"; return; fi
  echo "== $name"
  if ! "$@" > "$LOGDIR/$name.log" 2>&1; then echo "FAILED: $name (see $LOGDIR/$name.log)"; tail -5 "$LOGDIR/$name.log"; exit 1; fi
  date '+%F %T' > "$LOGDIR/$name.done"
  grep -E "^\{|mode=|verified|prep mode|n_recordings" "$LOGDIR/$name.log" | tail -3 || true
}

make_ws() {  # make_ws <registry name>: (re)generate that synthetic dataset if needed
  export HM_DATASET="$1"
  local dir; dir=$($PY -c "from heart_murmur.support.paths_and_helpers import WORKSPACE, ROOT; print(WORKSPACE.relative_to(ROOT).as_posix())")
  if [ "${FRESH:-0}" = "1" ] || [ ! -f "$dir/data/splits/outer_folds.csv" ]; then
    rm -rf "$dir"; rm -f "$LOGDIR/$1"-*.done
    step "$1-generate" $PY -W ignore -m heart_murmur.support.data.synthetic --from-registry
    step "$1-build"    $PY -W ignore -m heart_murmur.support.data.build_tables
    step "$1-patients" $PY -W ignore -m heart_murmur.support.data.make_patients
    step "$1-splits"   $PY -W ignore -m heart_murmur.support.data.splits
  fi
}
last() { ls -d "$($PY -c "from heart_murmur.support.paths_and_helpers import WORKSPACE, ROOT; print(WORKSPACE.relative_to(ROOT).as_posix())")/results/experiments/"*_"$1"_synthetic | tail -1; }

# ---------------- positive control
make_ws synthetic
step pos-segmentation $PY -W ignore -m heart_murmur.run.heartbeat_detector_check
for c in b0_late_fusion b0_class_weighted b1_ast_probe b0_auto_s1; do step "pos-$c" $PY -W ignore -m heart_murmur.run.train_test_baseline_b0 --config $(ls code/configs/*/$c.yaml); done
for c in m_attention_mtl m_mean_pool m_hier_B m_single_task_grading m_no_loc_aux m_cnn14_8k m_auto_s1; do step "pos-$c" $PY -W ignore -m heart_murmur.run.train_test_model_m --config $(ls code/configs/*/$c.yaml); done
step pos-location $PY -W ignore -m heart_murmur.run.location_check --run "$(last m_attention_mtl)"
step pos-compare $PY -W ignore -m heart_murmur.run.compare_models --reference "$(last b0_late_fusion)" \
  --runs "$(last b0_class_weighted)" "$(last b1_ast_probe)" "$(last b0_auto_s1)" "$(last m_attention_mtl)" \
         "$(last m_mean_pool)" "$(last m_hier_B)" "$(last m_no_loc_aux)" "$(last m_cnn14_8k)" "$(last m_auto_s1)" \
  --n-boot 300

# ---------------- negative control (labels kept, no murmur sound)
make_ws synthetic_null
step neg-b0_late_fusion $PY -W ignore -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b0_late_fusion.yaml
step neg-m_attention_mtl $PY -W ignore -m heart_murmur.run.train_test_model_m --config code/configs/model_m/m_attention_mtl.yaml
echo SYNTHETIC_E2E_DONE
