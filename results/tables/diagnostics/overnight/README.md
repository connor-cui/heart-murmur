# Overnight diagnostics (2026-12-04)

Every saved model, on every fold partition where its out-of-fold predictions exist, described with the
same code. Nothing here is a new experiment: the tables are read from saved predictions. The only model
fits are the five coefficient-map refits (table 9). Code: `code/analysis/overnight/diag/`.

## How to rerun

From the project root (Git Bash):

```
export PYTHONPATH=code/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/Scripts/python.exe code/analysis/overnight/diag/diagnostics_full.py primary   # ~3-6 min
.venv/Scripts/python.exe code/analysis/overnight/diag/diagnostics_full.py rep1
.venv/Scripts/python.exe code/analysis/overnight/diag/diagnostics_full.py rep2
.venv/Scripts/python.exe code/analysis/overnight/diag/diagnostics_full.py common    # tables 10-11
```

`--no-coef` skips the coefficient-map refits on primary. Everything is deterministic (bootstraps use
`np.random.default_rng(0)`, 2,000 draws). A model whose predictions do not exist yet is listed under
`pending` in `<partition>/run_info.json` and is picked up automatically on a rerun (for example
`c_probabilities/expert_rep1` and `expert_rep2`, which were still being produced).

| Module | What it holds |
|---|---|
| `diagnostics_full.py` | entry point; writes every table |
| `registry.py` | which run folder is which model on which partition; loaders |
| `stats.py` | Wilson interval, stratified child bootstrap, paired child bootstrap, ECE, kappa (used once, by every table) |
| `metrics_tables.py` | tables 1, 2, 5, 6 and the main-endpoint table |
| `selection_overfit.py` | tables 3, 4 |
| `breakdowns.py` | tables 7, 8 |
| `coefmap.py` | table 9 |
| `common_tables.py` | tables 10, 11 |

## Conventions

- **Row unit:** one four-spot visit (`patient_id`) x task, Formulation A, with the fixed class lists
  grading [Normal, Soft, Loud]; timing [Normal, Early, Mid, Holo]; shape [Normal, Decrescendo, Diamond,
  Plateau]; pitch [Normal, Low, Medium, High]; quality [Normal, Blowing, Harsh]. Visits without a label
  for a task are not scored for it (2,917 rows per model with all five tasks).
- **UMS** = mean per-class recall over the fixed class list on pooled out-of-fold predictions. **Main
  endpoint** = mean UMS over timing, shape, pitch, quality. Grading is reported separately.
- **Stratified child bootstrap** (protocol §5): children (`group_id`) resampled within the true class of
  their first row, 2,000 draws, seed 0. `stats.stratified_child_weights` makes exactly the same random
  draws as `heart_murmur.support.evaluation.metrics.bootstrap_metric(..., groups=...)`.
- **Paired child bootstrap** (main endpoint and differences): children resampled once per draw and reused
  for every task and both models, the same draws as `metrics.paired_bootstrap_macro`; draws in which a
  class vanishes are dropped (`failed_draws`).
  Check: M − B0-cw on primary gives +0.134 [+0.092, +0.180], the official figure in
  `results/tables/main_comparison_prelim/`. The D42/D43 readouts (`d42_fixes_readout.py`,
  `d43_fixes_readout.py`) resampled `patient_id` instead of `group_id`, so their intervals differ from the
  ones here in the third decimal (e.g. trained finder − M: +0.057 [+0.008, +0.106] there,
  [+0.009, +0.103] here).
- **Wilson** 95% intervals for every proportion (per-class recall, precision, rates).
- Model names: see `run_info.json` (`models`: name, group, source folder/file, rows, whether
  probabilities exist, whether the run trained with balanced class weights).

## Models covered

Per partition the list is in `run_info.json`. In short:

- **primary**: C-simple (experts' marks; probabilities attached from `c_probabilities/expert_primary`
  after checking that its labels equal the saved labels on all rows), C-simple + Normal offset (expert,
  trained, old automatic finder), C-simple with the trained finder and with the old automatic finder,
  C (13 families), C-lda, M, B0-cw, B1, B0, every other run in `diagnostic_metrics.py`'s `RUNS`, four
  ablations it left out (M-mean, M-noloc, M-single grading [grading only], B0-heard), and the D43 runs
  that have a `metrics.json` (newest of each).
- **rep1 / rep2**: C-simple (experts' marks; probabilities pending until `c_probabilities/expert_<rep>`
  exists), C-simple trained finder (+ offset), C (13 families), M, B0-cw, B1, and the explanatory arms that
  were rerun there (M-cycle+AST, M-aud, M-cnn+AST, M-out).
- **Not covered:** M-hier-B (its predictions are a B-to-A mapping, a different formulation);
  `out_only` runs (outcome task only); smoke runs; `_failed_*` folders.

## Tables per partition (`<partition>/`)

### 1. `recall_precision.csv` — one row per model x task
`n`, `n_children`; `ums` with `ums_ci_lo/hi` (stratified child bootstrap); for each class:
`n_true_`, `n_pred_`, `recall_` with Wilson `_lo/_hi`, `precision_` with Wilson `_lo/_hi` (NaN if the
class is never predicted); `macro_f1`; `balanced_accuracy` (= UMS, shown to confirm); `accuracy`;
`weighted_recall` (always equals accuracy: support-weighted recall is correct/n); `mcc` (multiclass);
`kappa` (Cohen, unweighted); `kappa_quadratic` (grading only, ordinal Normal<Soft<Loud);
`adjacent_error_share`: grading = share of all errors that are one step off; pitch = share of errors
between two murmur pitches that are one step off (Low<Medium<High), with `adjacent_error_n` the number
of such errors and `pitch_errors_involving_normal` the rest. Nominal tasks get unweighted kappa only.

### `main_endpoint.csv` — one row per model
`main_endpoint` with paired-child-bootstrap 95% CI (`ci_lo/hi`), `ums_<task>` for all five tasks,
and `diff_vs_<reference>` with `_lo/_hi` for the references C-simple (expert marks), M and B0-cw
(paired, same children; restricted to shared rows when the sets differ, noted in `_note`).

### 2. `confusion_long.csv`, `per_fold_ums.csv`, `per_fold_spread.csv`
Confusion matrix in long form (`true`, `pred`, `n`). UMS of each outer test fold (`classes_missing` > 0
means a class had no test child in that fold; then UMS is over the classes present), and its mean, SD,
min, max over the 5 folds.

### 3. Overfitting
- `overfitting_gap.csv`: per model x task x outer fold, the chosen setup's `train_score` (C runs only:
  `inner_scores.csv` `inner_train_score`, mean over the 4 inner training sets), `inner_val_score`
  (C runs: `selected.csv`; C-simple: `choices.csv`; C-simple reruns: `inner_score` in predictions.csv;
  the "+ Normal offset" rows use `inner_score_offset`), `outer_test_score` (UMS of that fold's test children).
  C-simple saved no training score, so `train_score` is empty for it.
- `overfitting_summary.csv`: means over the folds, `train_minus_inner`, `inner_minus_outer`.
- `overfitting_by_family_fold.csv` / `overfitting_by_family.csv` (C runs): for each of the 13 families,
  its best config per fold (`selected.csv`, selection = family), train / inner / outer score (outer from
  `families/<family>/predictions.csv`), and how often that config was on a grid edge.
- `learning_curve_d36/` (primary only): copies of the D36 learning curve for C (13 families)
  (`results/tables/course_arms/learning_curve.csv`, `_summary.json`, and the figure). Not recomputed.

### 4. Selection stability
- `selection_choices.csv`: per model x task x fold: `family`, `config`, `inner_val_score`,
  `outer_test_score`, `grid_edge` (e.g. `C=min`: the chosen value is the smallest of its family's grid).
  C-simple grid as declared: L2 C {0.0003, 0.001, 0.003, 0.01, 0.03, 0.1}, L1 C {0.01, 0.03, 0.1, 0.3},
  PLS k {2, 4, 8, 16}, PCA+LDA (`lda[k=]`) k {16, 32, 64}. C (13 families): grid read from that run's
  `inner_scores.csv` (all numeric parameters checked).
- `selection_stability.csv`: per model x task: most common family and config and in how many of the
  5 folds (ties: higher mean inner score, then name), number of distinct families/configs, number of
  grid-edge choices, mean inner vs mean outer. For "+ Normal offset" rows the config includes the
  chosen offset `b`, so they show more distinct configs.

### 5. `probability_metrics.csv` + `reliability/<model>.png`
Only for models that saved probabilities for every row (C-simple versions with a probability rerun;
M-type runs: `predictions_wide.csv`, mean of 3 seeds; B0/B1: `p_<class>` in predictions.csv, which are
spot-averaged and are NOT what the fusion rule used for `y_pred`). Offset variants are skipped (same
probabilities as their base model). Rows `probabilities = raw` and, for class-weighted models,
`prior-corrected`: p'_c ∝ p_c x π_c renormalised, π_c = class share among the labelled four-spot visits
in that outer fold's training folds. Columns: `auroc_<c>`, `auprc_<c>` (with `auprc_chance_<c>` = class
share), macro averages, `brier` (sum over classes of squared error, mean over rows), `log_loss`,
`ece_top_label` (15 equal-width bins on the top probability vs whether the argmax is right),
`ece_<c>` and `ece_classwise_mean` (per-class probability vs indicator), `mean_prob_<c>` vs
`true_rate_<c>`, and decisions taken by argmax of these probabilities: `argmax_ums`, `argmax_accuracy`,
`argmax_false_alarm_rate` (true Normal called any murmur class), `argmax_soft_recall` (grading).
Reliability PNGs: top-label reliability per task (observed accuracy vs mean top probability per
non-empty bin); top row prior-corrected (when the model is class-weighted), bottom row raw.
Caveat for B0-cw / B1: their `p_<class>` are averages of per-spot classifiers trained on labels copied to
every spot, so the visit-level training share π_c is only an approximation of the prior those classifiers
were weighted against; their "prior-corrected" rows are therefore less meaningful than for C-simple and M.

### 6. Murmur-only views
- `murmur_views.csv`, per model x task: `murmur_class_ums` (UMS over the murmur classes on true-murmur
  children; a Normal prediction is a miss) with stratified bootstrap CI; presence view from that task's
  labels (`presence_sensitivity` with Wilson CI, `presence_specificity`, `false_alarm_rate` with Wilson
  CI, `presence_balanced_accuracy`); `murmur_errors_called_normal` vs `murmur_errors_wrong_type`;
  `detected_/correct_Soft|Loud_murmurs` (true grade from `y_grading_A`). One extra row per model,
  task = `any of 5 tasks vs y_presence`: a visit counts as "murmur" if any task predicts a murmur class,
  compared with Present/Absent (Unknown excluded).
- `presence_head.csv`: M-type runs' own presence head (Absent/Present/Unknown) recall and UMS.
- `location_accuracy.csv`: runs with `location_predictions.csv` (120 four-spot murmur children with a
  most-audible location): accuracy of `location_pred`, `attention_argmax`, `energy_pred`,
  `majority_pred` vs `y_loc`, Wilson CI. On rep1/rep2 no run saved this file.
- `grade_all_four_test.csv`: Amendment A / D25 rule 3 — within murmurs heard at all four spots, mean of
  Soft and Loud recall, stratified child bootstrap CI (2,000 draws; the original D25 file used 4,000, so
  bounds can differ in the third decimal); `tracks_loudness_rule3` = lower bound > 0.5.
- `grade_spread.csv`: `heart_murmur.support.evaluation.grade_spread.grade_spread_table` per model (recall
  per true grade within spread "<4" / "all 4", plus the annotation-based reference rule rows).

### 7. `error_breakdowns.csv` (+ `child_variables.csv`)
Per model x task x variable x level: `n`, `n_wrong`, `error_rate` with Wilson CI, and the same for
true-murmur rows (`n_murmur`, `murmur_wrong`, `murmur_error_rate`). Variables (`child_variables.csv`
gives each visit's value): `age_group`, `sex`, `campaign`, `height_tertile`, `weight_tertile`,
`recording_length_tertile` (total seconds over primary-spot recordings), `rms_tertile` (mean rms),
`clip_frac_tertile` (max clip fraction; mostly 0, so tertiles can collapse), `beats_expert_tertile`
(sum of `n_beats` in the expert-mark cycle cache meta), `beats_trained_tertile` (trained-finder cache
of this partition), `segmentation_agreement_tertile` (mean S1 F1 of the trained finder vs experts over
the visit's recordings), `murmur_spots` (number of primary spots in `Murmur locations`, 0 = none).
Tertile labels show the value range (pandas `qcut` widens the lowest edge by 0.1%, hence e.g.
`[-0.001, ...]` for clip fraction). Not derived: recording-level errors (all models predict per visit);
`segmentation_agreement_tertile` uses the per-recording file of the same partition (the trained finder is
retrained per partition).

### 8. Between models
- `pairwise_overlap.csv`: every pair of models over all (visit, task) rows both predicted
  (`tasks = all 5 tasks`), plus per-task rows for the core models (C-simple expert, C-simple trained,
  C, M, B0-cw, B1). `agreement` = same predicted label; `jaccard_wrong` = both wrong / either wrong.
- `oracle_ceiling.csv`: a (visit, task) counts as correct if any model in the set got it right (rows
  every model in the set predicted). Sets: all models that predict all 5 tasks; {C-simple, C, M, B0-cw};
  the core models. Per task `oracle_ums`, `oracle_accuracy`, per-class oracle recall, and the best single
  model's UMS on the same rows; a `main endpoint` row (mean oracle UMS over the 4 tasks).
- `suspected_label_errors.csv`: (visit, task) pairs that every core model on this partition got wrong,
  with the visit's labels (all five tasks, Murmur, Murmur locations, Most audible location, Age,
  Campaign, group_id), each core model's prediction, and how many of all models got it wrong.
  `suspected_label_errors_counts.csv`: their number per task x true class and as a share of the class.
  "Every model wrong" can mean a hard case as well as a wrong label.

### 9. `primary/coefficient_maps/` (primary only)
C-simple with experts' marks. Per task the config chosen in most outer folds (`choices.csv`; ties by mean
inner score) refitted once on all labelled four-spot children, with the preprocessing copied from
`code/analysis/model_c_probabilities.py`. Input-space weights: LR coefficients; PLS back-projected
(`x_rotations_ @ coef.T`); PCA+LDA back-projected (`components_.T @ coef.T`); importance = sum over
classes of |w| on the standardised features. `coef_weights_long.csv` (every one of the 3,340 inputs:
spot, stat, view, band, bin, phase, importance), `coef_shares.csv` (share of total importance per
spot / view / stat / band / phase; `scalar` = the 3 scalars per spot), `coef_<task>.png` (band x
phase bin per spot, summed over view and stat). A description of one fitted model, not a held-out result.

## Common tables (`common/`)

### 10. `label_stability.csv`, `label_stability_crosstab.csv`
Children with two visits (CC2014 and CC2015, same `group_id`; 70 children, 30 with both visits
four-spot). For each task label and `y_presence`: n children with both labels, percent agreement (Wilson
CI), Cohen's kappa with a bootstrap CI over children (2,000 draws, seed 0), the number that changed
murmur→Normal and Normal→murmur, and the full cross-tab (rows visit 1 = CC2014). Task labels exist for
58 of the 70 children (the rest have presence `Unknown`). Descriptive only: a year apart, real change
and label noise are mixed.

### 11. `synthetic_negative_control.csv`
Every saved run under `data/interim/synthetic_null*/results/experiments/` with per-task UMS, its stored
95% CI, chance 1/K and whether the CI contains chance. `readme_says` copies the first line of the
folder's `SYNTHETIC_DATA_README.txt`:
- `synthetic_null_s1` (seed 1, 2026-11-17) is generated with `null_signal=True`: the D22 replicate.
  B0 there was run on quality and timing only.
- `synthetic_null` currently says `null_signal=False` and holds runs from 2026-11-29; its scores are far
  above chance, so it is not a negative control in its present state. The original seed-0 null results
  of 2026-11-17 (and the label-permutation p-values 0.003 / 0.005 / 0.033, replicate 0.87 / 0.89 / 0.37 /
  0.036) are only recorded in `docs/decisions.md` D22 and `docs/progress_log.md` (2026-11-17 16:00-16:31).
