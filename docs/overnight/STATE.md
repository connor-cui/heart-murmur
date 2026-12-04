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
- D46 committed and pushed: commit 491356e (= the frozen Round-1 code hash for Phase 7). grid.yaml 139 cells.

## Commits (this run)
- 491356e Phases 0-2 (first commit of the run)

## Phase status
- Phase 0: hashes done; C check rep1 → rep2 running, then the primary-unchanged rerun (keeps the original
  expert_primary/predictions.csv; rerun saved as predictions_rerun_overnight.csv) and the 750 Hz run (session jobs).
- Phase 1: tables + `docs/diagnostics_overnight.md` done; C-simple permutation null 1-5 running (WMI, perm_null.log).
- Phase 2: done (commit 491356e).
- Phase 3: null grid running: `grid_run.py --partition primary --labels null1 --workers 3 --only H,M,L,C`
  → `results/run_logs/overnight/grid_primary_null1.log`; REF cells for null1: expert ref comes from the perm-null
  chain (null1), plain ref still to run (`--only REF` after null1 chain is past null1).
  Then `analyze.py --partition primary --labels null1`, check rule, then the real grid.

## Next
- When null grid done: run REF for null1, analyze null1, apply the D46 null rule. Then launch real Round 1.
- Prepare D49 (Phase 6) declarations + code; Phase 4 audit brief.

## Open problems
- Free RAM ~1.0–1.3 GB (other projects' python jobs ~2.7 GB, chrome, claude). The W formula gives 0 at < 1.5 GB free; running 1–2 light workers anyway (each ~150–300 MB) and logging it.
