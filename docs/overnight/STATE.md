# Overnight run — STATE

Started: 2026-12-04 02:51 EST (session clock). Resume rule: read this file first.
Phase: 0 (setup) + Phase 2 prep. Round: —.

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

## Phase status (2026-12-04 12:50)
- Phase 0: DONE except the 750 Hz run and the primary-unchanged rerun (chained after the rep2 check, which finished
  12:39: rep1 and rep2 both 2,917/2,917 identical to saved C-simple).
- Phase 1: done; C-simple permutation null 1-5 (WMI chain; null1/2 done → `perm_null_summary.py`).
- Phase 3: quick null gate PASSED (0.268 [0.240, 0.296]). Null grid finishing (one runner, 3 workers,
  `grid_primary_null1.log`); full null analysis (dry run on partial cells) running → `analyze_null1_dryrun.log`;
  rerun `analyze.py --labels null1` once all null cells are done.
- Round 1 real: `grid_run.py --partition primary --labels real --workers 3` → `grid_primary_real.log`.
- Phase 7 started early (same frozen procedure): rep1 with 1 worker → `grid_rep1_real.log`. rep2/rep3 later.
- Phase 6: queued after the primary-unchanged rerun (`phase6.log`).
- Runners: one subprocess per cell, `.running` markers (pid) prevent duplicates between runners. To relaunch any
  grid: same command (resumes). Laptop went to Modern Standby 10:24-12:17 (jobs paused, resumed).

## Next
- When real Round 1 done: `analyze.py --partition primary --labels real --workers 4`, then Phase 4 audit (fresh
  subagent) → D47.

## Open problems
- Free RAM ~1.0–1.3 GB (other projects' python jobs ~2.7 GB, chrome, claude). The W formula gives 0 at < 1.5 GB free; running 1–2 light workers anyway (each ~150–300 MB) and logging it.
