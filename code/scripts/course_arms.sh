#!/usr/bin/env bash
# D34: course-methods model C. C-cycle on all three partitions (the adoption rule needs all three);
# C-ast and C-cycle-auto on the primary partition (explanatory). Then paired comparisons against M and
# B0-cw on each partition, the per-family table, location and the grade-stratum readouts.
# Resumable (.done markers in results/run_logs/course_arms/). One step at a time (5.8 GB RAM).
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
export PYTHONPATH=code/src HF_HUB_DISABLE_TELEMETRY=1 HM_DATASET=circor OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
AUTH="--full-mode --user-authorized"
W=${COURSE_WORKERS:-4}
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

# ---- primary partition
unset HM_SPLIT_TAG
for c in c_cycle c_ast c_cycle_auto; do
  step "${c}_primary" $PY -W ignore -m hm.run_course --config code/configs/$c.yaml $AUTH --workers $W
done
M=results/experiments/20261117-215827_m_attention_mtl_full
B0=results/experiments/20261117-164557_b0_class_weighted_full
C=$(run_dir c_cycle "")
RUNS=""; for c in c_cycle c_ast c_cycle_auto; do d=$(run_dir $c ""); [ -n "$d" ] && RUNS="$RUNS $d"; done
step cmp_vs_m_primary   $PY -W ignore -m hm.run_compare --reference $M  --runs $RUNS --out results/tables/course_arms/primary/vs_m
step cmp_vs_b0_primary  $PY -W ignore -m hm.run_compare --reference $B0 --runs $C    --out results/tables/course_arms/primary/vs_b0cw
step loc_primary        $PY -W ignore -m hm.run_location_analysis --run $C $AUTH

# ---- replicate partitions: C-cycle only
for tag in rep1 rep2; do
  export HM_SPLIT_TAG=$tag
  step "c_cycle_$tag" $PY -W ignore -m hm.run_course --config code/configs/c_cycle.yaml $AUTH --workers $W
  MR=$(run_dir m_attention_mtl "_split-$tag"); BR=$(run_dir b0_class_weighted "_split-$tag"); CR=$(run_dir c_cycle "_split-$tag")
  step "cmp_vs_m_$tag"  $PY -W ignore -m hm.run_compare --reference "$MR" --runs "$CR" --out results/tables/course_arms/$tag/vs_m
  step "cmp_vs_b0_$tag" $PY -W ignore -m hm.run_compare --reference "$BR" --runs "$CR" --out results/tables/course_arms/$tag/vs_b0cw
done
unset HM_SPLIT_TAG

# ---- explanatory: every family of C-cycle against M (primary partition), then the readouts
step cmp_families_primary $PY -W ignore -m hm.run_compare --reference $M --runs $(fams $C) --out results/tables/course_arms/primary/families_vs_m
step readouts $PY -W ignore code/analysis/course_readouts.py
echo "COURSE_DONE $(date '+%F %T')"
