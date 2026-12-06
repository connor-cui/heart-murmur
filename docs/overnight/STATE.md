# Overnight run — STATE

**2026-12-06 (latest): Phase 7 DONE. All grids 110/110 on primary, rep1, rep2, rep3; all analyses exit 0.**
D46 verdict: **Inconclusive** for both contrasts (`results/tables/overnight/d46_verdict.json`, decisions.md "D46 result",
REPORT.md "Pre-registered method grid"). Deployable: +0.018 / +0.048 / +0.050 / −0.013 (lower 95% > 0 on 2 of 4).
Literature: `agents/literature/reports/Research grade audit and future work.md` and
`Murmur method combinations and new methods.md`. **D50 Round 2 DONE (2026-12-06):** C1 (murmur-only heads) and C2 (physics block) both Inconclusive;
C-simple stays the named model. Exploratory joint timing x shape decoding on R0 helped on 4/4 partitions. Descriptive
analyses in `results/tables/overnight/round2/descriptive/`. R3 (TabICL, exploratory) DONE: beat R1 on 4/4 partitions
(+0.034 to +0.088 murmur-only, mostly timing); vs R0 −0.004 / +0.026 / +0.015 / +0.072.
Next: declare Round 3 (physics block on all-children heads + joint decoding + TabICL on all children) before running.
Phases 4–6 (D47–D49) not run; now post hoc. Still open: C-simple permutation nulls 3–5, the 750 Hz CNN14 rerun.


**2026-12-05 12:30: second session end (~04:10). All jobs died again; resuming now.**
Progress at the stop: primary real 110/110 cells DONE; null1 grid + full null analysis DONE
(results/tables/overnight/primary_null1/); primary real analysis was mid-way (repeats cached in
results/experiments/overnight_grid/primary_real/repeats/) → rerun `analyze.py --partition primary --labels real`;
rep1 59/110, rep2 1, rep3 1 cells. Front ends done: expert, fixed, plain_primary, plain_rep1-3, wiener_primary,
plain_primary__fdenoise. Still needed: wiener_rep1-3 and plain_rep1-3__fdenoise (`--minimal`).
**Final project deliverables (student's CS4320 report)**: `final_project/` — report.md → Final_Report.docx
(build_report_docx.py), Final_Presentation.pptx (build_slides.py), Code_Submission.zip, figures (make_figures.py).
AI-credit section left blank for the student. Real-label grid result to be added to the report when analyzed.
Never edit/stage `code/model_c_simple/model_c_simple.py`. Commit + push after every step.

**TO RESUME AFTER ANY SESSION END (one command):** `bash /d/claude_runs/heart_overnight/resume_all.sh` (run as a
background job). It restarts the auto-commit loop, the remaining front ends, the rep2/rep3 grids and every
analysis that has not printed `exit 0`. Before it: rename stale `*.running` / `*.failed.json` markers (see bugfixes.log).
Session ends so far: 2026-12-04 ~15:13, 2026-12-05 ~04:10, 2026-12-05 ~15:30.

**Live progress:** `docs/overnight/PROGRESS.md` is rewritten and auto-committed + pushed every 10 minutes by
`bash /d/claude_runs/heart_overnight/autocommit.sh` (session job; restart it after a session ends). It stages only
the run's own output folders; it never stages `code/model_c_simple/model_c_simple.py`.
**Results so far:** null control (primary_null1) nested 0.275 / deployable 0.266 vs chance 0.271; best fixed 0.319
(+0.044 winner's curse). Primary real deployable contrast: nested 0.665 vs C-simple (trained finder) 0.647,
+0.018 [−0.013, +0.050] (90% [−0.007, +0.045]). Oracle contrast and rep1-rep3 pending.

## Done
- Protected hashes recorded: `results/run_logs/overnight/protected_hashes.txt` (6,344 files); checker `code/analysis/overnight/check_protected.py check` (run before every commit).
- `model_c_probabilities.py`: check skipped when `simple_c/<partition>` is missing (logged change, 2026-12-04).
- rep3 partition made (`data/splits_rep3/`, seed 16, rank 3, label counts only; log `results/run_logs/overnight/make_rep3.log`). Hashes still pass. NOT scored until Phase 7.

## Running (session-bound background jobs of THIS Claude session; resumable)
- **Why not WMI:** WMI-created processes live in the WMI provider host's job object, quota MemoryPerHost 512 MB /
  MemoryAllHosts 1 GB (`__ProviderHostQuotaConfiguration`). At ~03:55 all four WMI jobs (750 run, C check, finder,
  front end) were killed together with no error. This also explains D37's and D43's silent kills. Only small (<300 MB)
  single jobs go through WMI now; heavy work runs as background jobs of this session. If the session dies, rerun with
  the same commands (all steps skip finished outputs).
- Finder marks chain (plain rep1-rep3, wiener steps, wiener ×4) → `results/run_logs/overnight/finder_marks.log`.
- Front-end queue (expert, plain_primary, fixed, wiener_primary, plain_primary__trim, plain_primary__fdenoise) →
  `results/run_logs/overnight/frontend.log` (`bash /d/claude_runs/heart_overnight/run_frontend.sh 1 <sources>`).
- C check expert rep1 → rep2 → `results/run_logs/overnight/c_check_expert_{rep1,rep2}.log`; then the 750 Hz run
  (`results/run_logs/d43/m_cnn14_8k_adabn_750.log`, status `results/run_logs/overnight/run_750.out`).
- WMI (small): C-simple permutation null 1-5 (`run_perm_null.sh`) → `results/run_logs/overnight/perm_null.log`,
  cells in `results/experiments/overnight_grid/primary_null<s>/cells/`.
- Killed attempts kept: `results/experiments/20261204-025752_m_cnn14_8k_adabn_750_full_failed_killed_wmi_quota`,
  logs `*_attempt1_killed.log`, `m_cnn14_8k_adabn_750_attempt2_killed.log`.

## Declarations made
- D46 committed 491356e; **D46 amendment 1 (audit-0 bug fixes) d904ad1 = the frozen Round-1 code for Phase 7.**
- D49 (Phase 6) committed a82e25d.

## Commits (this run)
- 491356e Phases 0-2 · a82e25d D49 · d904ad1 D46 amendment 1 (audit 0) · 0ae2e95 runner fixes · 4bd15a3 null gate

## Phase status (2026-12-04 15:00, ~12 h elapsed incl. 2 standbys: 10:24-12:17 and 14:05-14:25)
- Grid now 110 cells (amendments 3 and 4 cut MIL + 26 L/M cells; marked `cut` in grid.yaml; load_cells skips them).
- Phase 0: 750 run PAUSED (memory) → rerun unchanged at the end: `HM... train_test_model_m --config
  code/configs/model_m/m_cnn14_8k_adabn_750.yaml --full-mode --user-authorized`; primary-unchanged rerun running
  (below-normal priority). rep1/rep2 checks DONE (2,917/2,917).
- Phase 1: perm null chain (null3 running; WMI).
- Phase 3: quick null gate PASSED. Null grid: 1 worker finishing (`grid_primary_null1.log`); then
  `analyze.py --partition primary --labels null1 --workers 3` (repeats partly cached).
- Round 1 real primary: 4 workers (`grid_primary_real.log`).
- Phase 7: rep1 runner stopped for memory; relaunch when primary real is mostly done:
  `grid_run.py --partition rep1|rep2|rep3 --labels real`. Front ends needed per rep: plain_X__none (full),
  wiener_X__none and plain_X__fdenoise (`frontend_extract.py <src> 1 --minimal`). Done: plain_rep1. Running:
  plain_rep2 (redo after OOM), plain_rep3; fdenoise primary running.
- Phase 6: queued after primary-unchanged (phase6.log).

## Next
- When real primary done → analyze real → Phase 4 audit (fresh subagent, code+logs only) → D47.
- Launch minimal front ends for reps (wiener_rep1-3, plain_rep1-3__fdenoise) when RAM allows.

## Open problems
- Free RAM ~1.0–1.3 GB (other projects' python jobs ~2.7 GB, chrome, claude). The W formula gives 0 at < 1.5 GB free; running 1–2 light workers anyway (each ~150–300 MB) and logging it.
