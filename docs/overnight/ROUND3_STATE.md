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

## Running jobs (relaunched 2026-12-10 ~16:15 EST; each its own WMI process, new process group, no window)
- `rep4_pipeline.sh`: front end plain_rep4__none -> rep4 C-simple ref cell (marks already done). Log `results/run_logs/round3/rep4_pipeline.log`.
- `lane.sh b primary rep2`, `lane.sh b rep1 rep3`, `lane.sh b rep4` (waits for the rep4 ref cell): step B heads. Logs `results/run_logs/round3/lane_b_*.log`.
- `lane.sh c primary rep1 rep2 rep3 rep4`: step C TabICL timing head. Log `lane_c_*.log`.
- `finish.sh`: scores the 4 old partitions when their heads exist, then all 5. Exit lines go to `run.log`.
- `autocommit.sh`: every 15 min hash check + commit/push of Round 3 outputs; stops at `results/run_logs/round3/DONE`.

## To resume after a crash
1. See what still runs: PowerShell `Get-CimInstance Win32_Process -Filter "Name='bash.exe'" | Select ProcessId, CommandLine`.
2. Partial outputs: none to clean up. Every output is written atomically, so a killed job leaves no partial file.
3. Relaunch only what is missing (every script skips finished files), from PowerShell:
   `$s = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{CreateFlags=[uint32]0x08000200; ShowWindow=[uint16]0}`
   `Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:/Program Files/Git/bin/bash.exe" /d/claude_runs/heart_round3/<script and args>'; ProcessStartupInformation=$s}`
   Scripts: `rep4_pipeline.sh`, the four `lane.sh ...` lines above, `finish.sh`, `autocommit.sh`.
4. When `run.log` says "all done": read `results/tables/overnight/round3/chain_contrasts.json`, write the D51 result into docs/decisions.md, update STATE.md, progress_log.md and ai_log.md, then create `results/run_logs/round3/DONE`.

## Notes
- 2026-12-10 16:02: the first launch (one run.sh with background lanes, one shared hidden console) lost every job but one to an interrupt (exit 130); no error in any log. Relaunched each lane as its own process group. rep4 marks had finished (S1 F1 0.894). First autocommit loop also failed: `git add` aborts when one path is missing; fixed to add only existing paths.
- 2026-12-10: at the student's request, comments in code/model_c_simple/model_c_simple.py were rewritten (Claude and authorship tags removed, one-line section bullets). The parsed code (AST) is identical, so results cannot change. Its SHA-256 in results/run_logs/overnight/protected_hashes.txt was updated to the new file (f2bcbdb7cad9...).
