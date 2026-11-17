# Next actions (resume here)

**Current mode: PREPARATION.** Every step below marked FULL needs ISEF Forms 1, 1A, the research plan and 1B to be signed first; see `docs/compliance_review.md`. Commands run from the project root in Git Bash. In PowerShell, set `$env:PYTHONPATH="src"` instead of the `PYTHONPATH=src` prefix.

## 0. Rebuild everything from scratch (allowed now)
```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/Scripts/python.exe -r requirements.txt
PYTHONPATH=src .venv/Scripts/python.exe -m hm.data.download          # download + SHA256 verify + extract
PYTHONPATH=src .venv/Scripts/python.exe -m hm.data.build_tables
PYTHONPATH=src .venv/Scripts/python.exe -m hm.data.make_patients
PYTHONPATH=src .venv/Scripts/python.exe -m hm.data.splits
PYTHONPATH=src .venv/Scripts/python.exe -m hm.data.audit_report
.venv/Scripts/python.exe -m pytest -q tests                           # expect all passed
bash scripts/smoke_all.sh                                              # <=20 patients, no metrics
```

## 1. Student actions before FULL MODE
- [ ] Sign the forms and record the dates in `docs/compliance_review.md`.
- [ ] Read `docs/method_plan.md` and `docs/evaluation_protocol.md`. Change anything you disagree with **before** running FULL experiments, and log the change in `docs/decisions.md`.

## 2. FULL MODE run order (estimated CPU time on this laptop)
The flags `--full-mode --i-confirm-isef-forms-signed` are abbreviated as `$FULL` below.
```bash
FULL="--full-mode --i-confirm-isef-forms-signed"
# a. Features (cached; reused by every run)
PYTHONPATH=src .venv/Scripts/python.exe -m hm.features.mfcc --max-patients 0 --workers 4        # ~10 min
PYTHONPATH=src .venv/Scripts/python.exe -m hm.features.embeddings --max-patients 0              # ~1.6 h
# b. Baselines (~1-1.5 h each, all 5 tasks; RF n_jobs uses all cores)
PYTHONPATH=src .venv/Scripts/python.exe -m hm.run_late_fusion --config configs/b0_late_fusion.yaml $FULL
PYTHONPATH=src .venv/Scripts/python.exe -m hm.run_late_fusion --config configs/b0_class_weighted.yaml $FULL
PYTHONPATH=src .venv/Scripts/python.exe -m hm.run_late_fusion --config configs/b0_heard_at_spot.yaml $FULL
# c. Unified model + ablations (minutes each once embeddings are cached)
for c in m_attention_mtl m_mean_pool m_single_task_grading m_no_loc_aux m_hier_B; do
  PYTHONPATH=src .venv/Scripts/python.exe -m hm.run_multispot --config configs/$c.yaml $FULL; done
# d. Location analysis (H2) on the M run
PYTHONPATH=src .venv/Scripts/python.exe -m hm.run_location_analysis --run experiments/<M_RUN_ID> $FULL
```
Caveat: the embedding extractor's cache key includes the recording list. `run_multispot` asks for all primary-spot recordings of the cohort's patients. If the cache built in step (a) used a different recording set, it builds a new cache; that is correct but slow. To reuse one cache, extract once for all 942 patients (step a does this).

## 3. After FULL runs
- [ ] Paired comparisons + confusion figures: `PYTHONPATH=src .venv/Scripts/python.exe -m hm.run_compare --reference experiments/<B0_RUN> --runs experiments/<B0CW_RUN> experiments/<M_RUN> ... --out results/tables/main_comparison` (written and tested on synthetic runs; refuses prep-mode runs).
- [ ] Confusion-matrix and per-class-recall figures, made from the saved predictions only.
- [ ] Error analysis: Soft-grade misses, Decrescendo, Mid timing, confident wrong predictions (use the `p_*` columns).
- [ ] Sensitivity: the meanprob fusion rule (`y_pred_meanprob_rule` column).
- [ ] Independent review 2 of the results and claims (fresh subagent, given code and outputs only).

## 4. Open technical items (allowed now)
- [ ] `src/hm/data/download.py` replaces `src/download_data.py` (done in this session; verify it on a clean machine).
- [x] Review S4 checked: 0 empty mel filters at n_mels=40; no change.
- [ ] Optional second encoder: PANNs CNN14 at 8 kHz (CC-BY-4.0).
- [ ] PHANet full text: check whether its "site prediction" overlaps the most-audible-location target (novelty).
