#!/bin/bash
# Round 4 auto-commit: every 20 minutes, commit and push new round-4 results, logs and tables (only these paths),
# after the protected-file check. Stops after the commit that follows all five CHAIN_*_DONE markers.
# Log: results/run_logs/round4/autocommit.log
cd "D:/Connor's_Drive/heart-murmur" || exit 1
L=results/run_logs/round4
GIT=(git -c user.name="heart-murmur project" -c user.email="noreply@localhost")
PATHS=(results/experiments/round4 results/run_logs/round4 results/tables/round4)
while true; do
  done_all=1
  for c in A B C D E; do [ -f $L/CHAIN_${c}_DONE ] || done_all=0; done
  if .venv/Scripts/python.exe code/analysis/overnight/check_protected.py check >> $L/autocommit.log 2>&1; then
    "${GIT[@]}" add -- "${PATHS[@]}" 2>> $L/autocommit.log
    if ! "${GIT[@]}" diff --cached --quiet; then
      n=$("${GIT[@]}" diff --cached --name-only | wc -l)
      "${GIT[@]}" commit -q -m "Round 4 auto-commit: $n new or updated result files" \
        -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" >> $L/autocommit.log 2>&1
      if ! "${GIT[@]}" push -q origin master >> $L/autocommit.log 2>&1; then
        "${GIT[@]}" fetch -q origin && "${GIT[@]}" merge -q --no-edit origin/master >> $L/autocommit.log 2>&1 \
          && "${GIT[@]}" push -q origin master >> $L/autocommit.log 2>&1
      fi
      echo "$(date) committed $n files" >> $L/autocommit.log
    fi
  else
    echo "$(date) protected check FAILED, nothing committed" >> $L/autocommit.log
  fi
  [ $done_all = 1 ] && { echo "$(date) all chains done, stopping" >> $L/autocommit.log; exit 0; }
  sleep 1200
done
