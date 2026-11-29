#!/usr/bin/env bash
# D34: course-methods model C. C-cycle on all three partitions (the adoption rule needs all three);
# C-ast and C-cycle-auto on the primary partition (explanatory, restored in D36), plus the D36 learning curve. Then paired comparisons against M and
# B0-cw on each partition, the per-family table, location and the grade-stratum readouts.
# Resumable (.done markers in results/run_logs/course_arms/). One step at a time (5.8 GB RAM).
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
export PYTHONPATH=code/src HF_HUB_DISABLE_TELEMETRY=1 HM_DATASET=circor OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
AUTH="--full-mode --user-authorized"
W=${COURSE_WORKERS:-3}  # D35: ~50 min per partition with 3 workers (the low-memory LDA removed the out-of-memory failures)
LOG=results/run_logs/course_arms; mkdir -p "$LOG"
step() {
  local name="$1"; shift
  if [ -f "$LOG/$name.done" ]; then echo "== $name (done, skipped)"; return 0; fi
  echo "== $name start $(date '+%T')"
  if ! "$@" > "$LOG/$name.log" 2>&1; then echo "FAILED: $name (see $LOG/$name.log)"; return 1; fi
  date '+%F %T' > "$LOG/$name.done"; echo "== $name done $(date '+%T')"
}
run_dir() { ls -d results/experiments/*_"$1"_full$2 2>/dev/null | grep -v _failed_ | tail -1; }
fams() { local d="$1"; ls -d "$d"/families/* 2>/dev/null | tr '\n' ' '; }

# ---- primary partition: candidate, then its comparisons (needed for the D34 rule)
unset HM_SPLIT_TAG
M=results/experiments/20261117-215827_m_attention_mtl_full
B0=results/experiments/20261117-164557_b0_class_weighted_full
step c_cycle_primary $PY -W ignore -m heart_murmur.run.train_test_model_c --config code/configs/model_c/c_cycle.yaml $AUTH --workers $W
C=$(run_dir c_cycle "")
step cmp_vs_m_primary     $PY -W ignore -m heart_murmur.run.compare_models --reference $M  --runs $C --out results/tables/course_arms/primary/vs_m
step cmp_vs_b0_primary    $PY -W ignore -m heart_murmur.run.compare_models --reference $B0 --runs $C --out results/tables/course_arms/primary/vs_b0cw
step loc_primary          $PY -W ignore -m heart_murmur.run.location_check --run $C $AUTH
step cmp_families_primary $PY -W ignore -m heart_murmur.run.compare_models --reference $M --runs $(fams $C) --out results/tables/course_arms/primary/families_vs_m

# ---- replicate partitions: C-cycle only (the rule needs all three)
for tag in rep1 rep2; do
  export HM_SPLIT_TAG=$tag
  step "c_cycle_$tag" $PY -W ignore -m heart_murmur.run.train_test_model_c --config code/configs/model_c/c_cycle.yaml $AUTH --workers $W
  MR=$(run_dir m_attention_mtl "_split-$tag"); BR=$(run_dir b0_class_weighted "_split-$tag"); CR=$(run_dir c_cycle "_split-$tag")
  step "cmp_vs_m_$tag"  $PY -W ignore -m heart_murmur.run.compare_models --reference "$MR" --runs "$CR" --out results/tables/course_arms/$tag/vs_m
  step "cmp_vs_b0_$tag" $PY -W ignore -m heart_murmur.run.compare_models --reference "$BR" --runs "$CR" --out results/tables/course_arms/$tag/vs_b0cw
done
unset HM_SPLIT_TAG
step readouts $PY -W ignore code/analysis/model_c_readouts.py

# ---- explanatory arms (primary partition). Dropped in the D34 scope note (~10 h each), restored in D36
# now that a run takes ~50 min. Compared against C-cycle (isolates features / segmentation) and against M
# (C-ast vs M isolates the classifiers with the AST features held fixed).
for c in c_ast c_cycle_auto; do
  step "${c}_primary" $PY -W ignore -m heart_murmur.run.train_test_model_c --config $(ls code/configs/*/$c.yaml) $AUTH --workers $W
done
RUNS=""; for c in c_ast c_cycle_auto; do d=$(run_dir $c ""); [ -n "$d" ] && RUNS="$RUNS $d"; done
step cmp_explanatory_vs_c_primary $PY -W ignore -m heart_murmur.run.compare_models --reference $C --runs $RUNS --out results/tables/course_arms/primary/explanatory_vs_c
step cmp_explanatory_primary      $PY -W ignore -m heart_murmur.run.compare_models --reference $M --runs $RUNS --out results/tables/course_arms/primary/explanatory_vs_m
# ---- D36: learning curve and L2 grid-edge check (primary partition; reads the saved C-cycle selections)
step learning_curve $PY -W ignore code/analysis/model_c_learning_curve.py $W
echo "COURSE_DONE $(date '+%F %T')"
