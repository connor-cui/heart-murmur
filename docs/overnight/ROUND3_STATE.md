# Round 3 (D51) — STATE

Read this first after any crash or new session. Update it at every step. Never touch
`code/model_c_simple/model_c_simple.py` or the protected inputs; run
`.venv/Scripts/python.exe code/analysis/overnight/check_protected.py check` before every commit.

## Steps
| # | Step | Status | Output / log |
|---|------|--------|--------------|
| 1 | Declare D51 in docs/decisions.md | DONE 2026-12-10 | commit with this file |
| 2 | Make rep4 split (`HM_SPLIT_TAG=rep4 ... splits --rank 4`) | DONE (seed 59), commit b033325 | data/splits_rep4/, results/run_logs/round3/make_rep4.log |
| 3 | Finder marks plain rep4 | RUNNING (rep4_pipeline.sh) | data/interim/overnight/marks/plain_rep4.csv.gz, results/run_logs/round3/rep4_pipeline.log |
| 4 | Front end plain_rep4__none (full, ~3 h) | queued in rep4_pipeline.sh | data/interim/overnight/frontend/plain_rep4__none.npz |
| 5 | C-simple reference cell on rep4 (`csimple_ref.run_ref`) | queued in rep4_pipeline.sh (~100 min) | results/experiments/overnight_grid/rep4_real/cells/ |
| 6 | Write round3/chain.py (steps A, B, C) | DONE; `chain.py all check`: step A == D50 R0 + T on all 4 partitions | code/analysis/overnight/round3/chain.py |
| 7 | Run B on primary, rep1, rep2, rep3 | RUNNING (run.sh, 2 lanes, ~70 min per partition) | results/experiments/round3/<p>/B.npz |
| 8 | Run C (TabICL timing) on primary, rep1, rep2, rep3 | RUNNING (run.sh, 3rd lane) | results/experiments/round3/<p>/C.npz |
| 9 | Run B and C on rep4 | queued in run.sh (waits for the rep4 ref cell) | |
| 10 | Score all contrasts on 5 partitions | queued in run.sh (4-partition score first, then all) | results/tables/overnight/round3/ |
| 11 | Write D51 result, STATE.md, progress_log, ai_log | pending | |

## Running jobs (started 2026-12-10 ~15:35-15:50 EST, detached via WMI)
- `/d/claude_runs/heart_round3/rep4_pipeline.sh` (PID 7524): marks -> front end -> rep4 ref cell. Log `results/run_logs/round3/rep4_pipeline.log`.
- `/d/claude_runs/heart_round3/run.sh` (PID 28516): B and C on 4 partitions, 4-partition score, then rep4 B, C and the final score. Log `results/run_logs/round3/run.log`.
- `/d/claude_runs/heart_round3/autocommit.sh` (PID 35540): every 15 min hash check + commit/push of Round 3 outputs; stops when `results/run_logs/round3/DONE` exists.

## To resume after a crash
1. Check which processes still run: `powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='bash.exe'\" | Select ProcessId, CommandLine"`.
2. Rename any partial outputs? Not needed: every output is written atomically, so a killed job leaves no partial file.
3. Relaunch whatever is not running (each skips finished work), detached:
   `Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\Program Files\Gitinash.exe" /d/claude_runs/heart_round3/<script>.sh'}`
   for `rep4_pipeline.sh`, `run.sh` and `autocommit.sh`.
4. When `run.log` says "all done": read `results/tables/overnight/round3/chain_contrasts.json`, write the D51 result into docs/decisions.md, update STATE.md, progress_log.md and ai_log.md, then `touch results/run_logs/round3/DONE`.

## Notes
