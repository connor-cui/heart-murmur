#!/usr/bin/env bash
# Commit and push each finished step of a run script as soon as its .done marker appears (user request,
# 2026-11-26). Stages only result paths, never docs. Exits after the run's final line (DONE or FAILED).
#   bash code/scripts/helpers/commit_steps.sh <log dir> <final marker> <path> [<path> ...]
#   e.g. bash code/scripts/helpers/commit_steps.sh results/run_logs/own_arms OWN_DONE results/experiments results/tables/own_methods
set -uo pipefail
cd "$(dirname "$0")/../../.."
LOGDIR="$1"; FINAL="$2"; shift 2
PATHS=("$LOGDIR" "$@")
STATE="$LOGDIR/.committed"; touch "$STATE"
PY=.venv/Scripts/python.exe
GIT=(git -c user.name="heart-murmur project" -c user.email="noreply@localhost")

summary() {  # one line of key numbers for a finished step, if it has any
  local name="$1"
  case "$name" in
    rule_*) "$PY" -c "import json,sys;d=json.load(open(sys.argv[1]));p=d['primary_endpoint'];print(f\"C-own - C-cycle {p['diff']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}]; passes={d['passes']}; prediction agreement {d['prediction_agreement']:.3f}\")" \
              "results/tables/own_methods/${name#rule_}/rule.json" 2>/dev/null ;;
    presence) "$PY" -c "import json;d=json.load(open('results/tables/own_methods/presence_summary.json'));print(f\"presence AUC own {d['auc_own']:.3f} vs M {d['auc_M']:.3f}, diff CI [{d['auc_own_minus_M_ci'][0]:+.3f}, {d['auc_own_minus_M_ci'][1]:+.3f}]\")" 2>/dev/null ;;
    *) "$PY" -c "import json,re,sys;t=open(sys.argv[1]).read();m=re.search(r'\"primary_macro\": \{\s*\"overall\": ([0-9.]+)',t);print(f'primary endpoint {float(m.group(1)):.3f}') if m else None" "$LOGDIR/$name.log" 2>/dev/null ;;
  esac
}

while true; do
  for f in "$LOGDIR"/*.done; do
    [ -e "$f" ] || continue
    name=$(basename "$f" .done)
    grep -qx "$name" "$STATE" && continue
    "${GIT[@]}" add -- "${PATHS[@]}" 2>/dev/null
    if "${GIT[@]}" diff --cached --quiet; then echo "$name" >> "$STATE"; continue; fi
    msg="$(summary "$name")"
    if "${GIT[@]}" commit -q -m "D37 run: step $name finished${msg:+ ($msg)}" -m "Automatic commit by code/scripts/helpers/commit_steps.sh when the step's .done marker appeared." -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"; then
      echo "$name" >> "$STATE"
      "${GIT[@]}" push -q origin HEAD 2>>"$LOGDIR/commit_steps_err.txt" || echo "push failed for $name (will retry)" >> "$LOGDIR/commit_steps_err.txt"
    fi
  done
  "${GIT[@]}" push -q origin HEAD 2>/dev/null  # retry any push that failed
  if grep -qE "$FINAL|FAILED" "$LOGDIR/out.txt" 2>/dev/null; then
    sleep 5
    "${GIT[@]}" add -- "${PATHS[@]}" 2>/dev/null
    "${GIT[@]}" diff --cached --quiet || { "${GIT[@]}" commit -q -m "D37 run: finished ($(grep -E "$FINAL|FAILED|not run" "$LOGDIR/out.txt" | tail -1))" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"; "${GIT[@]}" push -q origin HEAD; }
    exit 0
  fi
  sleep 60
done
