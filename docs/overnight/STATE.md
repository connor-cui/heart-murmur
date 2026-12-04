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
- D46 written in docs/decisions.md (not yet committed; commit waits for the slow C-simple reproduction test
  `results/run_logs/overnight/test_csimple_reproduction.log`). grid.yaml: 139 cells, est 614 worker-min.

## Phase status
- Phase 0: hashes done; 750 run + C check rep1/rep2 running (session jobs); primary-unchanged rerun of
  model_c_probabilities expert primary still TODO (copy expert_primary aside first).
- Phase 1: diagnostic tables done (subagent; `results/tables/diagnostics/overnight/`), write-up
  `docs/diagnostics_overnight.md` done except the C-simple permutation null (running, null1-5).
- Phase 2: grid code + tests (24) done; rep3 made; D46 written. Commit next.
- Phase 3: next — null grid (labels null1) then Round 1 real, `grid_run.py --partition primary --labels {null1,real}`;
  then `analyze.py`. Front ends for primary must finish first (non-base cells wait automatically).

## Next
- Commit Phase 0-2 files after the reproduction test passes (check_protected first).
- Launch null1 grid (session job), then real grid; analyze null first.

## Open problems
- Free RAM ~1.0–1.3 GB (other projects' python jobs ~2.7 GB, chrome, claude). The W formula gives 0 at < 1.5 GB free; running 1–2 light workers anyway (each ~150–300 MB) and logging it.
