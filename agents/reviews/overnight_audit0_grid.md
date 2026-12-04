# Overnight grid — audit 0 (pre-run, fresh subagent, 2026-12-04 ~05:30)

A fresh subagent read the grid code (`code/analysis/overnight/grid/`), the tests, grid.yaml and D46. It did not see any grid result or my conclusions. It ran short checks of its own and changed no file. Below is a summary of its report, followed by what was done about each finding.

**No outer-test leakage and no wrong grouping were found.** The subagent checked:
- the scaler, ANOVA, PCA, PLS, audibility model, SMOTE, bagging, temperature, tau prior, gates and the shortlist re-score;
- outer folds, saved inner folds and the extra inner repeats, on all 4 partitions, including that every class appears in every inner training fold;
- the nested estimate, the reference cells and the deployable restriction;
- the null1 permutation.

| # | Finding | Status | Action |
|---|---|---|---|
| 1 | Li & Ji effective number inflated by exact duplicate rows (eigenvalues at integers ± noise) | CONFIRMED | Fixed: eigenvalues rounded to 1e-8 (`procedure.py`). Affects the winner's-curse table only. |
| 2 | BLAS thread env set inside workers after numpy loaded (no effect) | CONFIRMED | Fixed: env set at the top of `grid_run.py` and `analyze.py`. Launch shells already exported `OMP/MKL/OPENBLAS_NUM_THREADS=1`. |
| 3 | liblinear L1-LR penalised the intercept (intercepts exactly 0 at C = 0.01) | CONFIRMED | Fixed: `intercept_scaling=1e3`. L1-LR cells get new job ids (`runner.method_fixes`). |
| 4 | Audibility cross-fit split by row, not by child | CONFIRMED | Fixed: parts by `group_id`, also in `phase6.py`. Audibility cells get new job ids. |
| 5 | Finder for fold k trains on non-cohort visits of children who are in fold k (beat marks only; inherited from D42) | CONFIRMED | **Kept.** The C-simple-with-finder reference uses the same D42 segmentation, so changing it in the grid only would break the deployable contrast. Disclosed as a limitation. It affects beat marks, never murmur labels. |
| 6 | Bootstrap draws different children per task, so the main-score CI may be too narrow if task differences correlate | PLAUSIBLE | Kept as declared in D46 (one matrix per task). **Added a sensitivity version:** one child-level draw shared by all four tasks (stratified on murmur presence). Both are reported; the declared one decides. |
| 7 | Non-converged refits / all-points-failed folds still used; audibility non-convergence charged to point 0 only; reference's `__conv` not measured | CONFIRMED (read) | Fixed: any failure row excludes that task of that cell from the procedure. Audibility non-convergence is charged to every grid point. The reference cell's `__conv` is recorded as "not measured" (C-simple as published). |
| 8 | Tier-2 temperature fitted and scored on the same inner OOF rows | read | Fixed: inner scores use temperatures cross-fitted over the inner folds. Outer test uses the temperature fitted on all inner OOF rows. |
| 9 | Cache key does not follow code changes | read | Handled: changed methods get explicit fix tags in the job id. Unchanged cells keep their ids, so finished null cells stay valid. |
| 10 | Fusion before calibration (docstring said after); 2 constant catch22 features on 32-point envelopes; fully shrunk NSC gives uniform probabilities | CONFIRMED | Docstring corrected. Constant features are harmless after standardisation. Uniform NSC is tie-broken to Normal and counted in the tie log; kept as the method's own behaviour. |

The null grid (null1) was restarted after these fixes. L1-LR and audibility null cells computed before the fix are orphaned: they keep their old ids and are never read.
