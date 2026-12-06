# Research session report: real-data results

Written 2026-11-18 from the saved outputs of the FULL run (2026-11-17 16:35 to 2026-11-18 06:49 EST). Every number here comes from a file named next to it. This is a technical record of what was run and measured. It is **not** the student's conclusions, abstract or poster, which must be the student's own words (`docs/compliance_review.md`, `docs/ai_log.md`). It is a research model, not a clinical diagnostic tool.

## Outcome first
- **Main model changed on 2026-11-23 (D34; §3, "Methodology change 4").**
  - Course-methods model C uses the project's own cycle features with scikit-learn pipelines and no pretrained network. It met the declared adoption rule in all three partitions and replaced M as the main model.
  - C − M on the primary endpoint: +0.045 [−0.003, +0.090], +0.042 [−0.012, +0.092], +0.040 [−0.011, +0.091]. So C is non-inferior to M; it is not shown to be better.
  - Weaker spots: quality (−0.000 / −0.056 / −0.045) and most-audible location (0.525 vs 0.592).
  - **C's gain comes from the cycle features, and those need expert segmentation** (D36, primary partition). The same pipelines on AST features (C-ast) score level with M (−0.035 [−0.086, +0.014]). With automatic segmentation (C-cycle-auto), C falls by 0.102 [−0.145, −0.059] and is worse than M (−0.057 [−0.103, −0.011]). Fully automatic use should therefore keep M, which barely depends on expert annotation. **Update (D42, 2026-12-02, post hoc):** the cause was the old rule-based heartbeat finder (S1 agreement 0.60). A finder trained on the experts' marks of *other* children (logistic regression per 20 ms + an ordered decoder; S1 agreement 0.89) makes C-simple fully automatic with no loss: 0.647 / 0.643 / 0.636 vs 0.644 / 0.633 / 0.637 with expert marks, and +0.057 [+0.008, +0.106], +0.054 [+0.011, +0.097], +0.038 [−0.022, +0.098] over M. New patients then need no annotation. This fix was designed after the D36 result was known, so it is explanatory (`docs/diagnostics_d42.md`).
  - **Presented version since 2026-11-28 (D39): C-simple**, the same model with only 4 of the 13 method families (L2 and L1 logistic regression, PLS-DA → logistic regression, PCA → LDA), each kept for a stated reason. It passed the declared rule against the 13-family C on all three partitions: C-simple − C = +0.009 [−0.015, +0.034], +0.003 [−0.012, +0.018], −0.002 [−0.027, +0.027], with 95–98% of predictions identical (`results/tables/simple_c/rule.json`). The family choice was made after the family results were known (disclosed in D39). Against M it is +0.054 [+0.004, +0.103], +0.044 [−0.011, +0.096], +0.039 [−0.016, +0.090]: still not shown to be better than M across partitions.
  - The bullets below describe M, the model the original comparisons were built around.
- **Primary endpoint (pre-declared):** macro UMS over timing, shape, pitch and quality, M − B0-cw, paired child-level bootstrap.
  - Result: **+0.134, 95% CI +0.092 to +0.180** (2,000 resamples, 0 failed; `results/tables/main_comparison_prelim/endpoints.json`).
  - Verdict by the protocol rule: *superior* (CI lower bound > 0).
  - After Holm correction, every per-task difference stays positive. Shape is the weakest: +0.089, CI +0.012 to +0.163, Holm p = 0.026.
- **The gain splits roughly in half.** Representation accounts for one half, the joint multi-spot model for the other.
  - B1 uses the same AST features as M, with per-spot probes and late fusion. It scores 0.526 on the primary endpoint, against 0.456 for B0-cw and 0.590 for M.
  - M − B1 = **+0.064, CI +0.012 to +0.114** (`results/tables/m_vs_b1_prelim/endpoints.json`).
  - Per task, after Holm, M beats B1 only on pitch (+0.135) and grading (+0.087).
  - All three primary verdicts (M − B0-cw, B1 − B0-cw, M − B1) held on two more fold partitions (§3, D28).
- **Attention is not what helps, except for grading.**
  - M-mean (mean pooling instead of attention) scores 0.596 on the primary endpoint, against 0.590 for M.
  - On grading, M-mean scores 0.730 against M's 0.800.
- **The pre-declared grading-vs-spread test (D25 rule 3) passes for M, B1 and M-mean, and fails for B0-cw.**
  - The test asks whether grading tracks loudness and not just how many spots carry the murmur. It uses only murmurs heard at all four spots: 25 Soft and 46 Loud.
  - M's Soft/Loud macro recall there is 0.767, CI 0.660 to 0.869, which is above the 0.5 that a spread-only rule gets in this stratum.
  - B0-cw scores 0.538, CI 0.475 to 0.617 (`results/tables/grade_stratum_test.json`).
- **Most-audible location (n = 120).** M's location head is right 59.2% of the time (CI 50.0 to 68.0%). The baselines:
  - attention argmax: 48.3%;
  - training-fold majority: 31.7%;
  - RMS energy: 38.3%.

  (`results/experiments/20261117-215827_m_attention_mtl_full/location_metrics.json`)
- **M barely depends on expert heartbeat annotation.** Point estimates on the primary endpoint:
  - M with expert S1 alignment 0.590, with the automatic S1 detector 0.589, with no alignment 0.576.
  - B0 falls from 0.456 to 0.421 and 0.404.
  - The paired CIs are in §6.
- **M-CNN14 (second encoder) is weak, 0.357, and the cause is understood** (D27).
  - More than half of CNN14's input mel bands are empty for 4 kHz band-passed heart sounds, far from what the encoder was trained on.
  - Its features carry little murmur information: an inner-fold presence probe reaches 0.61, against 0.81 for AST.
  - No code error was found.

## 1. Question and design
- **Question:** can one multi-spot, multi-task model over frozen audio embeddings characterise systolic murmurs (timing, shape, pitch, quality, grading, plus most-audible location) better than per-spot late-fusion classifiers? Both are compared on identical public-data children and folds.
- **Data:** CirCor DigiScope v1.0.3, four-spot cohort.
  - 598 patients (568 distinct children); 584 or 583 per task after excluding Unknown and unmodelled classes.
  - Class counts are in `docs/data_card.md`. The rarest class is Mid timing, n = 12.
- **Splits:** 5 outer folds grouped by child, with 4 inner folds made only from each outer-training set. The fold seed was chosen from label counts only.
  - Every choice (model type, n_mfcc, epochs) is made in inner folds.
  - Independent review 4 checked this (`agents/reviews/independent_review_4_real_results.md`).
- **Metric:** UMS, the mean per-class recall over a fixed class list, on pooled out-of-fold predictions.
  - CIs come from a child-level stratified bootstrap. They are conditional on these trained models and this partition; they do not measure retraining variance.
- **Pre-registration:** the protocol (`docs/evaluation_protocol.md`, with Amendment A in D25) was fixed before any outer-test result was viewed. δ = 3 is a provisional *non-inferiority* margin. **The student has not yet signed off the primary endpoint or δ.**
- **Authorisation:** the user authorised real-data runs for a class project on 2026-11-17 (`docs/compliance_review.md`). These runs predate any ISEF forms. If the project goes to ISEF, this must be disclosed, never backdated.

## 2. Arms (all FULL mode, code_hash `b75d398a94b8b265`, `code/src/` unchanged during the run)
| Arm | What it is | Run directory |
|---|---|---|
| B0 | Paper-style: S1-aligned 3 s segment, MFCC, RF/XGB per spot, max-severity late fusion | `results/experiments/20261117-185319_b0_late_fusion_full` |
| **B0-cw** (reference) | B0 with class weighting | `results/experiments/20261117-164557_b0_class_weighted_full` |
| B0-heard | B0 trained on recording labels from "Murmur locations" | `results/experiments/20261117-210442_b0_heard_at_spot_full` |
| B0-auto-S1 / B0-audio-only | B0 with the automatic S1 detector / no alignment | `…230346_b0_auto_s1_full`, `…052957_b0_audio_only_full` |
| B1 | AST features, per-spot logistic probes, late fusion | `results/experiments/20261117-230106_b1_ast_probe_full` |
| **M** | AST (frozen, ≤ 2 × 10.24 s per spot) → spot-tagged MLP → gated attention → multi-task heads + location head; 3-seed ensemble | `results/experiments/20261117-215827_m_attention_mtl_full` |
| M-mean | M with mean pooling | `…220657_m_mean_pool_full` |
| M-no-loc-aux | M without the location head | `…224942_m_no_loc_aux_full` |
| M single-task grading | grading head only | `…223602_m_single_task_grading_full` |
| M-hier-B | presence → conditional attributes, mapped back to Formulation A | `…221735_m_hier_B_full` |
| M-auto-S1 / M-audio-only | M with the automatic S1 detector / no alignment | `…011513_m_auto_s1_full`, `…033407_m_audio_only_full` |
| M-CNN14 | M with PANNs CNN14-8k instead of AST | `…011214_m_cnn14_8k_full` |
| **C-cycle** (D34, main model from 2026-11-23) | Cycle features (expert segmentation), 4 spots concatenated → nested choice among 60 scikit-learn pipelines per task; code_hash `9c64625c120bd960` | `results/experiments/20261123-003546_c_cycle_full` (rep1 `…123223_c_cycle_full_split-rep1`, rep2 `…153411_c_cycle_full_split-rep2`) |

## 3. Main results (UMS; each run's `metrics.json`)
| Arm | Grading | Pitch | Quality | Shape | Timing | **Primary (4 tasks)** |
|---|---|---|---|---|---|---|
| B0 | 0.632 | 0.504 | 0.547 | 0.406 | 0.395 | 0.463 |
| B0-cw | 0.635 | 0.478 | 0.515 | 0.445 | 0.387 | **0.456** |
| B0-heard | 0.635 | 0.486 | 0.502 | 0.422 | 0.408 | 0.454 |
| B1 | 0.712 | 0.547 | 0.588 | 0.507 | 0.462 | 0.526 |
| **M** | **0.800** | **0.682** | 0.621 | 0.534 | **0.524** | **0.590** |
| M-mean | 0.730 | 0.664 | 0.645 | 0.555 | 0.519 | 0.596 |
| M-no-loc-aux | 0.769 | 0.660 | 0.619 | 0.545 | 0.518 | 0.585 |
| M single-task grading | 0.755 | — | — | — | — | — |
| M-hier-B (→ A) | 0.720 | 0.636 | 0.623 | 0.495 | 0.511 | 0.566 |

Chance UMS is 1/k: grading 0.33, pitch 0.25, quality 0.33, shape 0.25, timing 0.25.

**Paired differences** (child-level bootstrap, 2,000 resamples):

| Comparison | Primary | Grading | Pitch | Quality | Shape | Timing |
|---|---|---|---|---|---|---|
| M − B0-cw | **+0.134** [+0.092, +0.180] | +0.164 [+0.118, +0.210] | +0.204 [+0.132, +0.270] | +0.107 [+0.057, +0.162] | +0.089 [+0.012, +0.163] | +0.137 [+0.057, +0.224] |
| M − B1 | **+0.064** [+0.012, +0.114] | +0.087 [+0.031, +0.142] | +0.135 [+0.062, +0.205] | +0.033 [−0.031, +0.098] | +0.027 [−0.061, +0.118] | +0.061 [−0.043, +0.158] |
| M-mean − B1 | +0.069 [+0.024, +0.113] | +0.018 [−0.042, +0.072] | +0.117 [+0.045, +0.188] | +0.057 [−0.005, +0.120] | +0.047 [−0.044, +0.137] | +0.057 [−0.037, +0.145] |

Sources: `results/tables/main_comparison_prelim/comparison.csv`, `results/tables/m_vs_b1_prelim/comparison.csv`.

**Per-class recall: where the gain comes from** (M vs B0-cw):
- Grading Soft: 0.08 → 0.55.
- Pitch Low: 0.00 → 0.42.
- Timing: Early 0.02 → 0.39, Mid 0.00 → 0.33.
- Normal recall rises from about 0.87 to about 0.92.
- B0's collapse onto one sub-class per task is a genuine weakness of copying the patient label to every spot and fusing by maximum severity, not a code error (review 4, finding 3). Training on heard-at-spot labels (B0-heard) does not fix it.

**Seed variability (M):** the three single seeds score 0.569, 0.580 and 0.579 on the primary endpoint, against 0.590 for the ensemble. Per-task SDs are 0.003 to 0.025 (`results/tables/main_comparison_prelim/metrics_all.json`, `m_attention_mtl__seed_ums`). Each single seed's point estimate is 0.043 to 0.054 above B1. Paired CIs were not computed per seed; this matters because the M − B1 lower bound is only +0.012.

### Repeated-partition check (D28, rule fixed before replicate results)
The same arms were rerun on two more partitions, chosen by the same label-count-only rule (seeds 6 and 45; adjusted Rand index vs the primary partition 0.001). Primary-endpoint paired differences [95% CI]:

| Comparison | Primary (seed 76) | rep1 (seed 6) | rep2 (seed 45) | Verdict |
|---|---|---|---|---|
| M − B0-cw | +0.134 [+0.092, +0.180] | +0.126 [+0.086, +0.167] | +0.126 [+0.079, +0.177] | **robust** |
| B1 − B0-cw | +0.070 [+0.029, +0.116] | +0.061 [+0.016, +0.106] | +0.072 [+0.023, +0.119] | **robust** |
| M − B1 | +0.064 [+0.012, +0.114] | +0.065 [+0.021, +0.106] | +0.055 [+0.015, +0.097] | **robust** |

Source: `results/tables/repeated_partitions/summary.json` (`code/analysis/repeated_partitions_summary.py`). "Robust" means the CI lower bound is above 0 in all three partitions. Every rerun used the same configs; the code differs only by the partition selector (code_hash `c1bff5dc8aa77583`). On rep2, B0-cw ran with joblib capped at 2 workers after an out-of-memory failure. This still covers only partition variability: M's three training seeds and one dataset remain.

### Methodology change 1: cardiac-cycle-synchronous front end (D29, declared before results)
Recommended by the methodology review (`agents/literature/reports/Murmur methodology overhaul options.md`). Per-beat, time-normalised S1/systole/S2/diastole bins of band energy (8 bands, 25–2,000 Hz, unfiltered 4 kHz input) are fed to the unchanged multi-spot back end.

| M-cycle+AST − M | Primary | rep1 | rep2 |
|---|---|---|---|
| Primary endpoint | +0.023 [−0.021, +0.067] | +0.047 [−0.004, +0.095] | +0.024 [−0.027, +0.070] |
| Shape | +0.053 [−0.008, +0.122] | +0.012 [−0.060, +0.088] | +0.074 [+0.001, +0.149] |
| Timing | +0.011 [−0.099, +0.120] | +0.079 [−0.044, +0.205] | +0.038 [−0.079, +0.157] |

**Verdict by the declared rule: not adopted.** All three point estimates are positive, but no lower bound clears 0. The effect is below the minimum detectable difference (≈ 0.04–0.06, D26). Explanatory arms on the primary partition:
- Cycle features alone (M-cycle, no AST) score 0.036 above M on the primary endpoint, with CI −0.014 to +0.081. Quality and shape improve, and pitch gets worse.
- With automatic segmentation, the arms match M (+0.005).

Sources: `results/tables/cycle_arms/`.

### Methodology change 2: per-spot audibility supervision (D30, declared before results)
A per-spot "murmur heard here" head is trained from *Murmur locations* (training targets only).

| M-aud − M | Primary | rep1 | rep2 |
|---|---|---|---|
| Primary endpoint | −0.005 [−0.029, +0.018] | +0.022 [−0.006, +0.051] | −0.007 [−0.024, +0.009] |

**Verdict: not adopted (no effect).** On the primary partition:
- The head learns audibility (AUROC 0.80) and reads out the most-audible spot about as well as the location head (0.567 vs 0.600).
- Decoding grade by CirCor's own definition is worse than the learned grading head: −0.042, CI −0.086 to −0.004.

Sources: `results/tables/audibility_arms/`; `results/experiments/20261118-233937_m_aud_full/audibility_readouts.json`.

### Methodology change 3: small 4 kHz CNN trained from scratch per fold (D31, declared before results)
A 1-D log-mel CNN (0.13 M parameters) is trained per outer fold on recording-level targets (audibility, plus attributes only where the murmur is heard). Its embeddings feed the unchanged back end.

| M-cnn+AST − M | Primary | rep1 | rep2 |
|---|---|---|---|
| Primary endpoint | −0.001 [−0.033, +0.031] | −0.008 [−0.034, +0.018] | −0.024 [−0.057, +0.007] |

**Verdict: not adopted (no gain).** On its own, the CNN reaches 0.564 primary macro: close to frozen AST (0.590), above B1 (0.526) and B0-cw (0.456), and weaker on grading (−0.077). Source: `results/tables/cnn_arms/`.

### Methodology change 4: course-methods model C (D34, declared before results)
The user asked for introductory machine-learning methods from their course wherever these do not make the results worse. C removes the pretrained AST transformer and the attention network:
- **Features:** the project's own cycle features (D29, 835 numbers per recording). The four spots are concatenated, giving 3,340 numbers per child. No pretrained weights are used.
- **Classifiers:** 60 scikit-learn pipelines from 13 course families: L2 and L1 logistic regression, PCA → LR, PLS-DA → LR, LDA, linear and RBF SVM, PCA → KNN, PCA → naive Bayes, decision tree, random forest, gradient boosting and a one-layer MLP. Each pipeline starts with a StandardScaler.
- **Selection:** per task and per outer fold by 4-fold inner CV (macro recall); the winner is refitted on the outer-training children. There is no seed ensemble.
- **Code:** about 570 lines without blank lines or comments (`features/cycle.py` 178, `models/course_methods.py` 179, `run_course.py` 212). Code hash `9c64625c120bd960` on all three partitions.

| C-cycle − reference | Primary (seed 76) | rep1 (seed 6) | rep2 (seed 45) |
|---|---|---|---|
| C − M, primary endpoint | +0.045 [−0.003, +0.090] | +0.042 [−0.012, +0.092] | +0.040 [−0.011, +0.091] |
| C − B0-cw, primary endpoint | +0.179 [+0.144, +0.213] | +0.167 [+0.126, +0.208] | +0.167 [+0.119, +0.214] |
| C − M, grading | +0.006 [−0.040, +0.051] | +0.015 [−0.041, +0.067] | −0.004 [−0.061, +0.054] |
| C − M, timing | +0.061 [−0.042, +0.174] | +0.106 [−0.015, +0.237] | +0.050 [−0.061, +0.161] |
| C − M, shape | +0.062 [−0.037, +0.160] | −0.000 [−0.086, +0.082] | +0.098 [+0.004, +0.196] |
| C − M, pitch | +0.057 [−0.016, +0.133] | +0.117 [+0.041, +0.194] | +0.059 [−0.026, +0.142] |
| C − M, quality | −0.000 [−0.056, +0.059] | −0.056 [−0.119, +0.006] | −0.045 [−0.100, +0.009] |
| C primary endpoint (M) | 0.635 (0.590) | 0.631 (0.589) | 0.638 |

**Verdict by the declared rule: adopted. C-cycle replaces M as the main model.** Rule checks, from `results/tables/course_arms/decision.json`:
- **(a) Non-inferior to M in all three partitions:** passes; the lowest lower bound is −0.012, against a margin of −0.03.
- **(b) Better than B0-cw in all three:** passes.
- **(c) No task clearly worse than M in two or more partitions:** passes, but quality is closest to failing. Its upper bounds are +0.059, +0.006 and +0.009. On rep1, C confuses Blowing and Harsh more than M does (Harsh recall 0.554 vs 0.677).

What the rule does and does not show:
- C is **non-inferior** to M. It is **not shown to be better**: the primary-endpoint lower bound is below 0 in all three partitions.
- Two single-task differences have a lower bound above 0: pitch on rep1 (Holm-adjusted p = 0.02 across the five tasks) and shape on rep2.

Descriptive results (primary partition; no test attached, D34):
- **Family point estimates** on the primary endpoint (`results/tables/course_arms/families.csv`, figure `results/figures/course_arms/families.png`):

  | Family | Primary endpoint | Family | Primary endpoint |
  |---|---|---|---|
  | LDA | 0.635 | MLP | 0.568 |
  | L1 LR | 0.614 | RBF SVM | 0.561 |
  | PCA → LR | 0.610 | random forest | 0.548 |
  | PLS-DA → LR | 0.601 | naive Bayes | 0.545 |
  | linear SVM | 0.599 | gradient boosting | 0.497 |
  | L2 LR | 0.597 | decision tree | 0.486 |
  |  |  | KNN | 0.470 |

  The six linear families all lie between 0.597 and 0.635.
- **Selection counts** over 15 outer folds (`selection.csv`):
  - pitch: PLS-DA 12 times;
  - grading: PCA → LR 7 times;
  - quality: LDA 7 times;
  - timing and shape: L1 LR 5–6 times.

  Trees, forests, boosting, naive Bayes, KNN and RBF SVM were never selected.
- **Training vs validation** (`results/figures/course_arms/hyperparameter_curves.png`): most families reach training macro recall near 1.0 while inner-validation recall stays at 0.5–0.6, so they overfit 3,340 features from about 350 children. The strongest penalties and the fewest PLS components validate best.
- **Fit cost** (`cost.csv`, mean seconds per inner fit, primary run): under 1 s for most families, 85 s for RBF SVM and 258 s for LDA. This laptop was paging at the time; with one worker the same fits took 0.6 s and 3.8 s (rep1 `inner_scores.csv`). Shrinkage LDA on all 3,340 features built a 3,340 × 3,340 covariance matrix, which is what ran out of memory when two workers ran at once (`docs/progress_log.md`).
- **Run time after D35:**
  - Shrinkage LDA is now solved without any 3,340 × 3,340 matrix (about 130× faster), and the bootstrap reuses its child lookup (8× faster).
  - A full partition now takes 49 min with 3 workers, against 10.4 h and 2.9 h before.
  - A rerun of the primary partition with the new code reproduced every selection, prediction and metric exactly (`results/experiments/20261123-210451_c_cycle_speedcheck_full`).

Location and grade spread for C are in §4 and §5. Sources: `results/tables/course_arms/` (`primary/`, `rep1/`, `rep2/`, `decision.json`).

#### Where C's gain comes from, and how much data it needs (D36, declared before results; primary partition, explanatory)
Paired child-bootstrap differences on the primary endpoint (2,000 resamples; `results/tables/course_arms/primary/explanatory_vs_c/` and `explanatory_vs_m/`):

| Arm (primary endpoint) | vs C-cycle | vs M |
|---|---|---|
| C-ast: same pipelines, frozen AST features (0.555) | −0.080 [−0.126, −0.035] | −0.035 [−0.086, +0.014] |
| C-cycle-auto: same pipelines, automatic segmentation (0.533) | −0.102 [−0.145, −0.059] | −0.057 [−0.103, −0.011] |

- **Features vs classifiers.** With the AST features held fixed, the course pipelines are not distinguishable from M's attention network on the primary endpoint. They are worse on grading (−0.086 [−0.143, −0.029]), where attention was already known to matter (§6). C's advantage over M therefore comes from the cycle features, not from the classifiers.
- **Expert segmentation.** Replacing the expert S1/S2 marks with the automatic detector costs C 0.102 on the primary endpoint, with shape (−0.154) and pitch (−0.140) hit hardest. M lost only 0.002 in the same swap (§6). C's advantage holds only when expert segmentation is available.
- **Learning curve** (`learning_curve_summary.json`, figure `results/figures/course_arms/learning_curve.png`; the selected pipeline per fold refitted on 25 / 50 / 75 / 100% of the training records, 3 draws each):

  | Training records per fold (mean) | 116 | 233 | 350 | 467 |
  |---|---|---|---|---|
  | Primary endpoint, outer test | 0.545 | 0.589 | 0.613 | 0.635 |
  | Primary endpoint, training | 0.912 | 0.881 | 0.868 | 0.855 |
  | Grading, outer test | 0.734 | 0.787 | 0.809 | 0.807 |

  The primary endpoint still rises from 75% to 100% (+0.022, against a draw spread of 0.010), and the train–test gap is still large (0.22). By the declared reading, C is variance-limited and more labelled children would be expected to help. Grading has levelled off.
- **Grid-edge check** (`grid_edge_summary.json`; inner folds only). L2 LR at C = 0.00001–0.0001 beat the grid-edge value 0.0003 by more than 0.01 on only 1 of 5 tasks (timing: 0.576 at 0.00003 vs 0.558). The D34 grid was adequate, and the optimum lies at about 0.0001–0.0003.

### Summary of the methodology review
Four broad changes were each declared before results and tested on three partitions against M:
- **Cycle-synchronous front end:** consistently positive (+0.023 / +0.047 / +0.024), not significant; best for shape.
- **Per-spot audibility supervision:** no effect.
- **From-scratch CNN:** no gain.
- **Course-methods model C** (cycle features, scikit-learn pipelines, no pretrained network): non-inferior to M in all three partitions (+0.045 / +0.042 / +0.040). **Adopted as the main model** under the D34 rule.

M is kept as the reference for the AST and attention results above. The remaining limit is statistical power with 598 patients (paired MDD ≈ 0.04–0.06), not the absence of tested alternatives.

### Clinical outcome (D32, declared before results)
CirCor's **Outcome** label (Normal/Abnormal, the expert's overall clinical judgement) asks the triage question directly. Four-spot cohort: 295 Abnormal and 303 Normal. Among them, 185 of 465 children *without* a murmur are Abnormal.

| Outcome UMS (balanced accuracy) | Primary | rep1 | rep2 |
|---|---|---|---|
| Murmur rule: "Abnormal if a murmur is predicted" | 0.641 | 0.642 | 0.642 |
| M-out: M + Outcome head | 0.613 | 0.623 | 0.628 |
| Out-only: Outcome head alone | 0.622 | 0.591 | 0.598 |

Paired tests:
- **M-out − Out-only:** −0.009 / +0.031 / +0.030. Not shown: the lower bound is not above 0 in all three partitions.
- **M-out − rule:** −0.028 / −0.020 / −0.014, so no model beats the rule. The Out-only model is worse than the rule on two partitions.
- **Murmur description:** unaffected (M-out − M: −0.004 / +0.006 / +0.005).
- **Abnormal children without a murmur:** only 13–25% are flagged by any model.

**Verdict:** with these representations, the sound predicts the clinical outcome no better than "was a murmur heard". Sources: `results/tables/outcome_arms/`.

### Fixing the failed neural networks (D43, declared before results; explanatory, post hoc)
Three neural-network versions of M had failed (D27, D31, D29). Each fix was declared before its result, with the rule "the paired-bootstrap lower bound against the broken version is above 0" on the primary partition. The presented model C-simple is not changed. Source: `results/tables/diagnostics/primary/d43_fixes.json` (2,000 child resamples, seed 0) and the diagnostic tables in the same folder.

| Fix | Broken version | Fixed version | Fixed − broken [95% CI] | Rule | Fixed − M [95% CI] |
|---|---|---|---|---|---|
| A: CNN14 with AdaBN, input 20–1,950 Hz | M-CNN14 0.357 | 0.500 | +0.143 [+0.096, +0.188] | **met** | −0.090 [−0.133, −0.045] |
| B: five small CNNs, embeddings side by side | M-cnn 0.564 | 0.617 | +0.052 [+0.019, +0.088] | **met** | +0.026 [−0.024, +0.077] |
| C: M-cycle with the D42 trained heartbeat finder | M-cycle-auto 0.595 | 0.630 | +0.035 [−0.006, +0.076] | not met | +0.040 [−0.004, +0.083] |

Other metrics, averaged over the five tasks (M for reference: MCC 0.542, false alarms 7.4%, soft murmurs found 60%):

| Version | MCC | False alarms | Soft murmurs found |
|---|---|---|---|
| M-CNN14 broken → fix A | 0.117 → 0.382 | 36.3% → 13.4% | 43% → 41% |
| M-cnn single → fix B | 0.437 → 0.544 | 11.3% → 8.2% | 47% → 69% |
| M-cycle-auto → fix C | 0.528 → 0.621 | 8.1% → 4.2% | 64% → 69% |

- Fix A's 750 Hz split (AdaBN alone) had not finished when this was written, so the gain cannot yet be split between AdaBN and the wider band.
- Fix A's run was relaunched twice after session ends (no error); the scored run is the declared config, unchanged (`docs/progress_log.md`, 2026-12-03).


### Pre-registered method grid (D46, declared before any grid result; confirmatory)
A grid of 110 configurations was declared before any grid result: feature families × classifiers × reductions, segmenters, aggregation, band layouts and spot handling, plus a Tier-2 layer of calibration, prior shift τ, presence gates, soft voting and per-spot fusion. Selection is by pooled inner out-of-fold UMS, with a top-20 shortlist re-scored on two extra inner repeats. The nested estimate of that whole selection procedure is compared with C-simple on all four partitions. Sources: `results/tables/overnight/d46_verdict.json` and `.csv` (rule applied by `code/analysis/overnight/d46_verdict.py`), plus the per-partition `contrast_*.json` and `winners_curse.json` files in `results/tables/overnight/<partition>_real/`. Each contrast uses a paired stratified child bootstrap (2,000 draws, seed 0).

| Partition | Nested search (deployable) | C-simple (D42 finder) | Deployable diff [95% CI] | Oracle-labelled diff [95% CI] |
|---|---|---|---|---|
| primary | 0.665 | 0.647 | +0.018 [−0.013, +0.050] | +0.024 [−0.013, +0.064] |
| rep1 | 0.691 | 0.643 | +0.048 [+0.019, +0.079] | +0.062 [+0.026, +0.097] |
| rep2 | 0.686 | 0.636 | +0.050 [+0.022, +0.080] | +0.055 [+0.018, +0.092] |
| rep3 | 0.660 | 0.673 | −0.013 [−0.046, +0.020] | +0.015 [−0.029, +0.056] |

**Verdict: Inconclusive for both contrasts.**
- **Not Better:** that call needs the 95% lower bound above 0 on all four partitions, and it is above 0 on only two (rep1 and rep2).
- **Not Equivalent:** that call needs every 90% CI inside ±0.03, and none is.

**Null check and winner's curse:**
- **Null run:** with grouped permuted labels, the nested estimate is 0.266 (deployable) and 0.275 (oracle). Chance is 0.271.
- **Null inflation:** the best fixed configuration on the null scores 0.319, so picking the best of 1,452 candidates after the fact adds +0.044 by luck alone.
- **Real labels:** the best fixed configuration beats the nested estimate by +0.025, −0.002, +0.004 and +0.034 across the four partitions. Effective number of independent configurations: about 254 (Li & Ji) and 898 (Nyholt) on primary.

**How to read this:**
- **The partitions disagree.** They reuse the same 568 children, so the spread of the contrast (−0.013 to +0.050) is refitting and fold-assignment variance. That variance is the size of one CI, and the per-partition bootstrap leaves it out.
- **Per task (deployable, search minus C-simple):** shape improved on all four partitions (+0.016, +0.105, +0.084, +0.062). Timing (+0.048, +0.026, +0.054, −0.030), pitch and quality moved both ways, and rep3 lost on quality (−0.067). The winners usually added MFCC-per-state or statistics features with an ANOVA filter, and often a hard presence gate (`selection_deployable.csv`).
- **Not done:** the audit-and-refine rounds (D47, D48) and the Phase 6 reruns (D49) were not run before this result, so they are now post hoc. The follow-up plan is D50.


### Round 2: murmur-only heads and physics descriptors (D50, declared before results; confirmatory)
Round 2 asked two narrow questions, holding detection fixed. Every cell uses C-simple's presence model and the same hard gate, so all of them call exactly the same children Normal. Scale: murmur-only mean macro recall. Rule: Better needs the 97.5% lower bound above 0 on all four partitions. Sources: `results/tables/overnight/round2/cells/round2_contrasts.json` / `.csv` and `joint_decoding.json` (code in `code/analysis/overnight/round2/`).

| Partition | C1: murmur-only heads − all-children heads [97.5% CI] | C2: + physics block − murmur-only heads [97.5% CI] |
|---|---|---|
| primary | −0.038 [−0.080, +0.007] | +0.037 [+0.008, +0.069] |
| rep1 | −0.021 [−0.068, +0.027] | +0.024 [−0.015, +0.065] |
| rep2 | −0.033 [−0.076, +0.016] | +0.009 [−0.032, +0.052] |
| rep3 | −0.016 [−0.069, +0.039] | +0.005 [−0.026, +0.034] |

**Verdict: both Inconclusive.** By the declared rule, the presented model stays C-simple.

- **C1:** training heads only on murmur children hurt on all four partitions, mainly timing (−0.142 on primary) and pitch. The Normal children seem to help the heads learn what the background sounds like.
- **C2:** the 155 physics descriptors helped on all four partitions, and shape improved on every one (+0.032 to +0.074). The lower bound cleared 0 only on primary.
- **Exploratory, joint timing × shape decoding on the all-children heads:** +0.027, +0.029, +0.044 and +0.049 (95% CI above 0 on rep2 and rep3).
- **Descriptive, the hard gate with τ1.5 on C-simple's own cell:** main score +0.035, +0.036, +0.044 and +0.000.
- **Exploratory R3, TabICL head on the murmur-only setup (PCA-64 + 31 loudest-spot physics features; `r3_tabicl.json` / `.csv`):** against R1 (same training children, C-simple's menu) +0.034, +0.047, +0.048 and +0.088 murmur-only, almost all from timing (+0.120 to +0.212). Against R0: −0.004, +0.026, +0.015 and +0.072. The 97.5% lower bound clears 0 only on rep3. R3's main score: 0.680, 0.698, 0.691 and 0.728.

These consistent directions are post hoc, so any follow-up (physics descriptors on the all-children heads, joint decoding, and a TabICL head on all children) must be declared before it runs.

**Descriptive analyses on saved predictions (D50; `results/tables/overnight/round2/descriptive/SUMMARY.md` lists every source):**
- **Murmur-only scale, D46 search − C-simple:** +0.009 [−0.031, +0.052], +0.044 [+0.006, +0.085], +0.060 [+0.023, +0.100] and −0.030 [−0.076, +0.014]. The same split as on the main score.
- **Errors on murmur children:** averaged over tasks and partitions, C-simple calls 0.176 of them Normal and gives 0.285 the wrong type.
- **Bayesian correlated t-test on the 20 D46 fold differences** (ρ 0.2, ROPE ±0.03): P(search worse) 0.013, P(practically equal) 0.623, P(search better) 0.365.
- **Presence calibration:** expected calibration error falls from 0.108–0.132 (raw) to 0.035–0.056 after undoing the class weights, and to 0.029–0.037 with temperature scaling.
- **Abstention:** keeping the 70% most confident children drops rare murmur classes first (shape Decrescendo 0.43 kept, quality Blowing 0.42), against 0.70–0.75 for Normal.
- **Conformal sets:** cross-conformal sets reach about 0.90 coverage at α = 0.1 but only 0.76–0.80 at α = 0.2. With the standard score, per-class coverage for murmur classes is low (shape Plateau 0.30). A prior-adjusted score raises it to 0.74–0.97, with larger sets.
- **Label ceiling:** 30 children have two records. Kappa between their two labels is 0.66 for timing, 0.56 for shape, 0.46 for pitch, 0.57 for quality and 0.71 for grading. The model's prediction on one record against the other record's label gives 0.46–0.83 (`label_ceiling_kappa.csv`).

## 4. Most-audible location (H2)
Cohort: n = 120 four-spot murmur patients with an annotated location (TV 50, PV 47, MV 14, AV 9).

| Predictor | Accuracy [95% CI] | UMS |
|---|---|---|
| M location head | **0.592** [0.500, 0.680] | 0.544 |
| Attention argmax | 0.483 [0.395, 0.570] | 0.432 |
| RMS energy (no training) | 0.383 [0.294, 0.468] | 0.389 |
| Training-fold majority | 0.317 [0.241, 0.395] | 0.194 |
| C: L2 logistic regression over the four spots (D34) | 0.525 [0.438, 0.613] | — |

C's location predictor scores 0.067 below M's location head, with overlapping CIs; no paired test was declared (`results/tables/course_arms/location.json`). Attention weights agree with the annotated spot less often than the supervised head does. They should not be presented as an explanation of the model.

## 5. Grading and murmur spread (pre-declared, D25 rule 3)
In this cohort, every Loud murmur was heard at all four spots, and a spread-only rule scores 0.886 grading UMS. Within the all-four stratum (25 Soft, 46 Loud):

| Arm | Soft recall | Loud recall | Macro [95% CI] | Passes (lower bound > 0.5) |
|---|---|---|---|---|
| C-cycle (D34) | 0.68 | 0.89 | 0.786 [0.680, 0.879] | yes |
| M | 0.60 | 0.93 | 0.767 [0.660, 0.869] | yes |
| B1 | 0.52 | 0.96 | 0.738 [0.630, 0.839] | yes |
| M-mean | 0.56 | 0.85 | 0.704 [0.590, 0.815] | yes |
| M-audio-only | 0.44 | 0.89 | 0.666 [0.559, 0.769] | yes |
| B0-cw | 0.12 | 0.96 | 0.538 [0.475, 0.617] | no |

**Correction (methodology review):** CirCor's own annotation rule defines grade I/VI as a murmur "not heard/present or not recorded in all auscultation locations" (PhysioNet v1.0.3 page; Oliveira et al. 2022). So the Soft-vs-spread link is partly built into the labels, not a finding. Only the Soft-vs-Loud contrast within the all-four stratum (this table) tests loudness.

Source: `results/tables/grade_stratum_test.json` (`code/analysis/grade_stratum_test.py`, 4,000 child resamples). M's overall grading UMS (0.800) is still below the spread-only reference rule (0.886).

## 6. Dependence on expert annotation and other ablations
Point estimates are in §3. Paired CIs against M (or against B0-cw for the B0 variants) are in `results/tables/ablations_vs_m/` and `results/tables/b0_variants_vs_b0cw/`. Per D25 rule 2, these are explanatory arms, so they get CIs only, with no p-values.

| Arm − its reference | Primary | Grading | Pitch | Quality | Shape | Timing |
|---|---|---|---|---|---|---|
| M-auto-S1 − M | −0.002 [−0.036, +0.031] | −0.026 [−0.061, +0.007] | −0.014 [−0.066, +0.042] | +0.027 [−0.014, +0.068] | −0.015 [−0.042, +0.007] | −0.004 [−0.099, +0.085] |
| M-audio-only − M | −0.015 [−0.047, +0.015] | **−0.048** [−0.092, −0.011] | −0.047 [−0.103, +0.005] | −0.008 [−0.041, +0.025] | −0.002 [−0.038, +0.040] | −0.002 [−0.080, +0.076] |
| M-mean − M | +0.005 [−0.031, +0.040] | **−0.069** [−0.115, −0.028] | −0.018 [−0.069, +0.035] | +0.024 [−0.008, +0.057] | +0.020 [−0.037, +0.077] | −0.004 [−0.088, +0.080] |
| M-no-loc-aux − M | −0.005 [−0.032, +0.022] | **−0.031** [−0.061, −0.003] | −0.022 [−0.060, +0.018] | −0.002 [−0.024, +0.019] | +0.011 [−0.028, +0.050] | −0.006 [−0.098, +0.086] |
| B0-auto-S1 − B0-cw | **−0.035** [−0.066, −0.004] | **−0.079** [−0.143, −0.025] | +0.000 [−0.051, +0.056] | −0.037 [−0.078, +0.002] | −0.076 [−0.164, +0.009] | −0.025 [−0.056, +0.004] |
| B0-audio-only − B0-cw | **−0.052** [−0.085, −0.020] | **−0.081** [−0.141, −0.030] | **−0.073** [−0.130, −0.013] | −0.038 [−0.084, +0.006] | **−0.101** [−0.190, −0.016] | +0.002 [−0.042, +0.057] |
| B0-heard − B0-cw | −0.002 [−0.028, +0.023] | −0.000 [−0.039, +0.035] | +0.008 [−0.041, +0.051] | −0.013 [−0.042, +0.015] | −0.024 [−0.082, +0.034] | +0.021 [−0.018, +0.077] |

Bold marks a CI that excludes 0. What the table shows:
- Removing expert S1 alignment leaves M's primary endpoint within ±0.05 (the CIs include 0). For B0, the primary endpoint drops by 0.035 to 0.052, and those CIs exclude 0.
- Attention, the location head and S1 alignment each matter for M's **grading** only.
- Heard-at-spot labels do not change B0.

The automatic S1 detector agrees with expert S1 marks at F1 0.592 pooled, median 0.699 per recording, over 3,159 recordings (`results/run_logs/full_run/segcheck.log`).

## 7. Second encoder (M-CNN14): diagnosis
UMS: grading 0.501, pitch 0.366, quality 0.423, shape 0.350, timing 0.289. Even Normal recall is only 0.57 to 0.71. Full diagnosis in `docs/decisions.md` D27:
- The CNN14 embeddings are 69% zeros, and 991 of 2,048 features never vary.
- An inner-fold presence probe reaches 0.61 balanced accuracy with CNN14 under every normalisation tried, against 0.81 with AST.
- 34 to 37 of the 64 mel bands receive below −80 dB, where the network's input normalisation expects about −35 dB.
- This is the band-pass (flagged before results in D24) plus CirCor's 4 kHz sampling.
- It is reported as a mismatch between this encoder and this input, not as a general verdict on CNN14. The declared M-unfiltered arm (D24) has not been run.
- *Update (D43, 2026-12-03, post hoc fix):* re-measuring CNN14's BatchNorm statistics on heart sounds from children outside the cohort (AdaBN), with the input widened to 20–1,950 Hz, raises M-CNN14 from 0.357 to 0.500 on the main score (+0.143 [+0.096, +0.188]); it stays below AST-based M (−0.090). See §3, D43.

## 8. Independent review of the real results
Review 4 (`agents/reviews/independent_review_4_real_results.md`), verdict *trust with caveats*:
- No leakage path was found in either pipeline.
- UMS recomputed from `predictions.csv` matches `metrics.json` for every task in every run checked.
- M and B0-cw use identical patients, labels and folds.

Caveats, all reflected above:
- (a) M differs from B0 in encoder, amount of audio (about 7×) and joint training at once. B1 separates the first two from the third.
- (b) M's shared trunk also trains on Unknown and task-ineligible patients, which B0 does not. They are excluded from evaluation only.
- (c) M is a 3-seed ensemble.
- (d) Manifests stamp the git commit at the end of a run (cosmetic; `code/src/` was unchanged).

## 9. Limitations
- One dataset, one annotator, one country. No other public dataset has murmur attribute labels, so there is no external validation.
- Pitch has no operational definition in the labels.
- CIs are conditional on these trained models. The verdicts held on three partitions (§3, D28), but each partition is still one cross-validation run.
- Rare classes are tiny (Mid timing 12, AV location 9). Single-task differences below about 8 to 10 points are not interpretable (D26).
- Grade is entangled with spread in this cohort (§5).
- Not yet done, although declared: calibration for presence and location, Wilson intervals, M-unfiltered, S1-phase pooling, more negative-control seeds, the TRIPOD+AI checklist.
- CPU only. M's AST extraction took 5.4 h.
- **C, the main model since D34, depends on expert heart-sound segmentation.** With the automatic detector it loses 0.102 on the primary endpoint and is worse than M (D36, §3). C's results therefore describe a setting where a clinician or annotator has marked S1 and S2. For fully automatic use, M is the better model. *Update (D42, post hoc): with a heartbeat finder trained on the experts' marks of other children, the fully automatic C-simple matches the expert-mark version on all three partitions and is ahead of M on all three (lower bound above 0 on two). The finder still needs annotated recordings to learn from, but not for new patients.*
- C − M changes features and classifiers at once. D36's C-ast arm shows that the gain comes from the features: the same pipelines on AST features are level with M.

## 10. Failures during the run (all logged in `docs/progress_log.md`)
- **B1 out of memory:** the machine has 5.8 GB of RAM, and B1 ran while the other lane was busy. It was re-run alone, after the remaining steps were reordered (`code/scripts/past_runs/full_run_resume_b.sh`).
- **First comparison attempt:** stopped by a session time limit, not an error, and re-run.
- **M-CNN14:** see §7.

## 11. Reproduction
```bash
bash code/scripts/past_runs/full_run.sh            # resumable; .done markers in results/run_logs/full_run/
bash code/scripts/past_runs/full_run_resume_b.sh   # the sequential resume used after the B1 out-of-memory failure
HM_DATASET=circor PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.compare_models --reference results/experiments/20261117-164557_b0_class_weighted_full --runs results/experiments/20261117-215827_m_attention_mtl_full --out results/tables/main_comparison_prelim
HM_DATASET=circor PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.location_check --run results/experiments/20261117-215827_m_attention_mtl_full --full-mode --user-authorized
HM_DATASET=circor PYTHONPATH=code/src .venv/Scripts/python.exe code/analysis/grade_stratum_test.py results/experiments/20261117-215827_m_attention_mtl_full
```
- Earlier preparation-phase report: git history (commit `2e5763f`).
- Literature and novelty: `agents/literature/`. Novelty rests on the combination of methods only (`docs/gaps_and_next_steps.md`).
- CinC 2027 readiness: `docs/cinc_readiness.md`.
