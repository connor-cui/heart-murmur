# Next actions (resume here)

Updated 2026-12-03. The history is in `docs/progress_log.md` (what happened, by date) and `docs/decisions.md` (D1–D44, each declared before its result). This file only says where things stand and what is next.

**Current mode: FULL, authorised by the user for the CS4320 class project (2026-11-17, `docs/compliance_review.md`).** No ISEF forms have been signed. If the project ever goes to ISEF, the real-data runs predate the forms and that must be disclosed, never backdated. Commands run from the project root in Git Bash, with the project Python `.venv/Scripts/python.exe` and `PYTHONPATH=code/src`.

## Where things stand
- **Presented model: C-simple** (D39, D41), in one plain file: `code/model_c_simple/model_c_simple.py`. **Claude does not change this file** (student's instruction). It has uncommitted edits that are the student's; commit them yourself when you are ready.
- **Fully automatic C-simple** (D42, post hoc): with the trained heartbeat finder it matches the experts'-marks version on all three partitions.
- **D43, fixes for the failed neural networks (primary partition, explanatory):**
  - Fix A, CNN14 + AdaBN: rule met (+0.143 over the broken CNN14), still below M (−0.090).
  - Fix B, 5-CNN ensemble: rule met (+0.052 over the single CNN), level with M (+0.026, CI includes 0).
  - Fix C, M with the trained finder: rule not met (+0.035, lower bound −0.006).
- **D44, C-simple-plus** (extra partial-spot children and where-in-systole features): declared and committed (`947699b`). Its runs have finished (`results/run_logs/d44/readout.log`), but the results are not yet written into the docs or committed.

## Open items
1. **D43 fix A, 750 Hz split** (`m_cnn14_8k_adabn_750`, explanatory): started 2026-12-03 11:37 as a detached process; it first builds its own CNN14 embeddings. When `results/experiments/2026*_m_cnn14_8k_adabn_750_full/metrics.json` exists, rerun the readout and diagnostics and add the split to D43 and `REPORT.md` §3:
   ```bash
   .venv/Scripts/python.exe code/analysis/d43_fixes_readout.py
   .venv/Scripts/python.exe code/analysis/diagnostic_metrics.py
   ```
   If the run stops with no `exit` line in `results/run_logs/d43/run_cnn14.out`, it was killed, not crashed: rerun `bash results/run_logs/d43/run_cnn14.sh` unchanged (it reruns fix A first, about 3 minutes, which is harmless).
2. **D44:** judge the readout against the rule in D44 (lower bound above 0 on primary, and above 0 on rep1 and rep2), then record it in `docs/decisions.md`, `docs/progress_log.md` and `REPORT.md`, and commit the run logs and `results/tables/diagnostics/d44_c_simple_plus.json`.
3. **Student decisions** (only you can make these):
   - Sign off or annotate the primary endpoint and δ in `docs/evaluation_protocol.md`. Results are visible, so say honestly when you did it.
   - Commit your own edits to `model_c_simple.py` and `docs/course_timeline.md` when ready.
   - Decide what to do with two untracked files of unknown origin: `agents/literature/r.json` and `results/run_logs/own_arms/.committed`.
   - Write your own conclusions, abstract and presentation (class AI policy, `docs/ai_log.md`).
4. **Still not done, from earlier plans** (`docs/gaps_and_next_steps.md`): calibration for presence and location, Wilson intervals, more negative-control seeds, the TRIPOD+AI checklist, a head-to-head with the published attribute models on the same folds.

## Running heavy jobs on this laptop
- 5.8 GB RAM, often under 1 GB free while other projects' jobs run. Run one heavy job at a time.
- Jobs started from a Claude session die when that session ends. Start long runs as a separate process (D28 used a WMI-created process), and keep every killed or failed attempt under a `_failed_<reason>` name.
- Every runner stamps `manifest.json` with the git commit at the end of the run (cosmetic, known since review 4).
