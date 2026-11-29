# Next actions (resume here)

**Current mode: PREPARATION.** Every step below marked FULL needs ISEF Forms 1, 1A, the research plan and 1B to be signed first; see `docs/compliance_review.md`. Commands run from the project root in Git Bash. In PowerShell, set `$env:PYTHONPATH="src"` instead of the `PYTHONPATH=code/src` prefix.

## 0. Rebuild everything from scratch (allowed now)
```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/Scripts/python.exe -r requirements.txt
PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.support.data.download          # download + SHA256 verify + extract
PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.support.data.build_tables
PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.support.data.make_patients
PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.support.data.splits
PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.support.data.audit_report
.venv/Scripts/python.exe -m pytest -q code/tests                           # expect all passed
bash code/scripts/checks/smoke_all.sh                                              # <=20 patients, no metrics
```

## 0b. Before any FULL run: synthetic positive control (allowed now)
```bash
FRESH=1 bash code/scripts/checks/synthetic_e2e.sh
```
All arms must clearly beat chance on synthetic data (`results/run_logs/setup/synthetic_e2e_log.txt`).

## 1. Student actions before FULL MODE
- [ ] Sign the forms and record the dates in `docs/compliance_review.md`.
- [ ] Read `docs/method_plan.md` and `docs/evaluation_protocol.md`. Change anything you disagree with **before** running FULL experiments, and log the change in `docs/decisions.md`.

## 2. FULL MODE run order (estimated CPU time on this laptop)
The flags `--full-mode --i-confirm-isef-forms-signed` are abbreviated as `$FULL` below.
```bash
FULL="--full-mode --i-confirm-isef-forms-signed"
# a. Features (cached; reused by every run)
PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.methods.features.mfcc_features --max-patients 0 --workers 4        # ~10 min
PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.methods.features.ast_embeddings --max-patients 0              # ~1.6 h
# b. Baselines (~1-1.5 h each, all 5 tasks; RF n_jobs uses all cores)
PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b0_late_fusion.yaml $FULL
PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b0_class_weighted.yaml $FULL
PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b0_heard_at_spot.yaml $FULL
PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b1_ast_probe.yaml $FULL       # needs AST cache
PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b0_audio_only.yaml $FULL     # builds audio-only MFCC cache
# c. Unified model + ablations (minutes each once embeddings are cached)
for c in m_attention_mtl m_mean_pool m_single_task_grading m_no_loc_aux m_hier_B m_audio_only; do
  PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.train_test_model_m --config code/configs/$c.yaml $FULL; done
# c2. Encoder and automatic-alignment arms
for c in m_cnn14_8k m_auto_s1; do PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.train_test_model_m --config code/configs/$c.yaml $FULL; done
PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b0_auto_s1.yaml $FULL
PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.heartbeat_detector_check $FULL     # auto-S1 vs expert segmentation
# d. Location analysis (H2) on the M run
PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.location_check --run results/experiments/<M_RUN_ID> $FULL
```
Cache reuse: in FULL mode every runner requests the cache for **all 942 patients' primary-spot recordings** with the same audio config, then keeps its cohort's rows. Step (a) therefore builds exactly the caches the runners reuse. A changed config (e.g. `alignment: none`) builds its own, separate cache, which is intended.

## 3. After FULL runs
- [ ] Paired comparisons + confusion figures: `PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.compare_models --reference results/experiments/<B0_RUN> --runs results/experiments/<B0CW_RUN> results/experiments/<M_RUN> ... --out results/tables/main_comparison` (written and tested on synthetic runs; refuses prep-mode runs).
- [ ] Confusion figures, seed mean ± SD, meanprob-rule sensitivity and the grade-vs-spread table are all produced by `run_compare` (check `metrics_all.json` and `grade_spread_*.csv`).
- [ ] Error analysis: Soft-grade misses, Decrescendo, Mid timing, confident wrong predictions (use the `p_*` columns).
- [ ] Independent review 2 of the results and claims (fresh subagent, given code and outputs only).

## 4. Open technical items (allowed now)
- [x] `code/src/heart_murmur/support/data/download.py` written; `code/scripts/data/download_data.py` delegates to it (verified 10,434/10,434 files locally; a clean-machine check is still worth doing).
- [x] Review S4 checked: 0 empty mel filters at n_mels=40; no change.
- [ ] Optional second encoder: PANNs CNN14 at 8 kHz (CC-BY-4.0).
- [x] PAHNet full text checked: it does evaluate most-audible-site prediction (D13).

## ⚠ Manual clean-up needed (user)
An early synthetic test run (2026-11-17 09:39–12:26) wrote **synthetic files only** (1,640 files, 44 MB, no patient data) to a folder outside the project: `D:\d\Connor's_Drive\heart-murmur\data\interim\synthetic_ws`. Before this session, `D:\d` did not hold anything else. Claude Code's safety check blocks deleting a drive-root folder automatically. Delete it yourself, for example in PowerShell:
```powershell
Remove-Item -Recurse -Force "D:\d"
```
The cause is fixed: `HM_WORKSPACE` must now be a Windows path inside `data/interim/` (D19).
