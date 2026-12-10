# Round 3 (D51) — STATE

Read this first after any crash or new session. Update it at every step. Never touch
`code/model_c_simple/model_c_simple.py` or the protected inputs; run
`.venv/Scripts/python.exe code/analysis/overnight/check_protected.py check` before every commit.

## Steps
| # | Step | Status | Output / log |
|---|------|--------|--------------|
| 1 | Declare D51 in docs/decisions.md | DONE 2026-12-10 | commit with this file |
| 2 | Make rep4 split (`HM_SPLIT_TAG=rep4 ... splits --rank 4`) | pending | data/splits_rep4/, results/run_logs/round3/make_rep4.log |
| 3 | Finder marks plain rep4 | pending | data/interim/overnight/marks/plain_rep4.csv.gz, results/run_logs/round3/rep4_pipeline.log |
| 4 | Front end plain_rep4__none (full, ~3 h) | pending | data/interim/overnight/frontend/plain_rep4__none.npz |
| 5 | C-simple reference cell on rep4 (`csimple_ref.run_ref`) | pending | results/experiments/overnight_grid/rep4_real/cells/ |
| 6 | Write round3/chain.py (steps A, B, C) | pending | code/analysis/overnight/round3/chain.py |
| 7 | Run B on primary, rep1, rep2, rep3 | pending | results/experiments/round3/<p>/B.npz |
| 8 | Run C (TabICL timing) on primary, rep1, rep2, rep3 | pending | results/experiments/round3/<p>/C.npz |
| 9 | Run B and C on rep4 | pending | |
| 10 | Score all contrasts on 5 partitions | pending | results/tables/overnight/round3/ |
| 11 | Write D51 result, STATE.md, progress_log, ai_log | pending | |

## Running jobs
(none)

## Notes
