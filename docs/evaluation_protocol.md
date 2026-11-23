# Evaluation protocol (pre-declared)

**Version 2, 2026-11-17 15:43 EST.** Written before any scored experiment on real data. v1 (02:5x–12:35) is in git history. v2 adds a single primary endpoint, multiplicity control, arm roles, numeric synthetic-control criteria, and the grade-confound reference, following `agents/reviews/critique_round_1.md`.

> **Student decision needed:** the primary endpoint and margin in §1 are a **proposed default** written by the AI, with reasons. Confirm or change them *before* any FULL run, and record the choice in `docs/decisions.md`. After real results exist, changing them must be logged and reported both ways.

## 1. Hypotheses and endpoints

### Primary endpoint (proposed default)
- **Metric:** the macro-average UMS over the four non-grading attributes (timing, shape, pitch, quality), pooled out-of-fold, four-spot cohort, Formulation A.
- **Comparison:** M (`m_attention_mtl`) minus B0-cw (`b0_class_weighted`), using the paired child-level bootstrap (2,000 resamples).
- **Decision rule:**
  - *Superior* if the 95% CI lower bound > 0.
  - *Non-inferior* if the lower bound > −δ, with **δ = 3 UMS points** (provisional; revisit with the minimum-detectable-difference table, §5).
  - Otherwise *not shown*.
- **Why B0-cw, not B0:** B0-cw differs from M in representation and architecture but not in class weighting, so it is the fair comparator. B0, the paper's rule, is reported alongside as the reproduction.
- **Why grading is excluded:** in this cohort the grade is strongly tied to how many spots the murmur was heard at (§7). A grading gain cannot be read as a loudness gain, so grading is a secondary endpoint with its own analysis.

### Secondary confirmatory family (Holm-corrected, α = 0.05)
H1 per task: M − B0-cw UMS difference for each of the five attributes. That is five paired tests, and the p-values are Holm-adjusted.

### H2 — location (secondary)
- **Metric:** accuracy on the 120 four-spot murmur patients with an annotated location.
- **Comparison:** M's location head vs the training-fold majority, by paired bootstrap.
- **Explanatory, not tested for significance:** attention argmax and RMS energy.

### H3 — hierarchy (secondary)
- **Metric:** the same macro-UMS over four attributes as the primary endpoint.
- **Comparison:** `m_hier_B` (B→A mapping) minus M, by paired bootstrap.
- **Also reported:** conditional murmur-class UMS (see §3).

### Everything else is exploratory
Exploratory results are reported with CIs, but no claim of "better" is made from them.

## 2. Units and splits
- **Statistical unit: the child.** `group_id` joins Patient ID with Additional ID, because 140 public records are the same child seen in two campaigns.
- **Outer CV:** `data/splits/outer_folds.csv`, 5 folds, StratifiedGroupKFold on `group_id`. The seed (76) was chosen from label counts only, so every Formulation-A class appears in every four-spot test fold. These are not the paper's folds, which were never released.
- **Inner CV:** `data/splits/inner_folds.csv`, 4 grouped folds inside each outer training set. Choices made there:
  - n_mfcc and RF vs XGB (baselines);
  - the early-stopping epoch (neural models; inner fold 0, then a refit on all outer-training patients).
- **Fixed in advance:** learning rate 1e-3, 3 seeds (ensemble = mean probability), and the structured-report presence threshold 0.5.
- **Fitted on training patients only:** classifiers, class weights, input z-score statistics (D20), and the B1 scaler. The outer test fold is used once.

## 3. Metrics
- **UMS** = unweighted mean of per-class recall over the declared class list (`CLASSES_A`), on pooled out-of-fold predictions (`hm.eval.metrics.ums`; it errors if a class is empty).
- **Secondary:** macro-F1, accuracy, per-class recall, confusion matrix, and per-fold UMS (mean ± SD; view only).
- **Murmur-class UMS (characterization, not detection):** for every arm, UMS over the murmur classes only, computed on true-Present patients (Formulation A predictions; a "Normal" prediction counts as a miss). This separates "describes the murmur" from "notices a murmur".
- **Presence:** UMS over Absent/Present/Unknown.
- **Location:** see H2. Per-fold majority classes alternate TV/PV, so the majority baseline is not a fixed class.

## 4. Arms and their roles (14 configs)
| Role | Arm | Config | Question it answers | Added |
|---|---|---|---|---|
| **Confirmatory** | M | `m_attention_mtl` | proposed model | v1 |
| **Confirmatory** | B0-cw | `b0_class_weighted` | fair late-fusion comparator | review 1 |
| Reproduction | B0 | `b0_late_fusion` | the paper's method on public data | v1 |
| Explanatory | B1 | `b1_ast_probe` | representation vs joint multi-spot modelling (same embeddings, per-spot probes) | review 2 |
| Explanatory | M-mean | `m_mean_pool` | does attention pooling matter? | v1 |
| Explanatory | M-single | `m_single_task_grading` | does multitask help grading? | v1 |
| Explanatory | M-noloc | `m_no_loc_aux` | does location supervision help? | v1 |
| Secondary (H3) | M-B | `m_hier_B` | presence → attribute hierarchy | v1 |
| Explanatory | M-cnn14 | `m_cnn14_8k` | encoder choice | work block 2 |
| Robustness | B0-heard | `b0_heard_at_spot` | paper's label-copying assumption | review 2 |
| Robustness | B0-audio, M-audio | `*_audio_only` | no S1 alignment at all | 03:28 |
| Robustness | B0-auto, M-auto | `*_auto_s1` | automatic S1 (fully automatic system) | work block 2 |

Exploratory and robustness arms get CIs, and their differences from M are described, not tested. Only one factor changes per explanatory arm.

## 5. Uncertainty
- **95% CI:** stratified bootstrap over children (resampling within the true class of each child's first record), 2,000 resamples. This covers uncertainty in a fixed set of out-of-fold predictions, not in retraining.
- **Paired comparisons** use the same resampled children for both models.
- Seed spread (3 seeds) is reported as mean ± SD of pooled UMS.
- **Precision planning** (label counts only, `results/tables/precision_analysis_label_counts_only.csv`):
  - single-model CI half-widths;
  - the simulated **minimum detectable paired difference** per task and for the primary endpoint;
  - the CI half-width for location accuracy at n = 120.
- Classes with < 15 patients (Mid timing 12; AV location 9) are flagged as unstable.

## 6. Comparison and fusion rules
- Identical folds, identical eligible patients and identical metric code for every arm. Formulation A and B→A results are labelled and never mixed.
- **Late fusion, grading** (ordinal): the maximum over spot predictions (Normal < Soft < Loud), as in the paper.
- **Late fusion, nominal tasks:** Normal only if every spot predicts Normal; otherwise the murmur class with the highest mean probability among murmur-predicting spots. Sensitivity rule: argmax of the mean probability. Repeated recordings count as separate votes.
- Annotation-assisted arms (expert S1) are labelled as such.

## 7. Grade vs murmur spread (declared analysis)
Four-spot cohort, from `results/tables/data_audit_summary.json`. "Heard at all four" uses CirCor `Murmur locations` and is analysis only, never a model input.
- **Loud ⇒ heard at all four spots: 46 of 46.**
- **Heard at all four ⇒ Loud: only 46 of 71** (25 are II/VI).
- **I/VI ⇒ heard at fewer than four: 46 of 46.**
- **Reference rule** ("Normal if no murmur, else Loud iff heard at all four", which uses the true murmur status): grading UMS **0.886**. This is not a model, since it uses annotations. A grading result near or below it may reflect spread rather than loudness.

For every grading result, report:
- recall for Soft and Loud within "heard at < 4" and "heard at all 4" (`hm.eval.grade_spread`);
- the reference-rule figure.

## 8. Synthetic controls (gate before any FULL run; D16)
`bash code/scripts/synthetic_e2e.sh` (resumable) must pass both controls:
- **Positive control** (`synthetic_ws`, planted signal): for each arm, the macro-UMS over the four non-grading attributes must exceed 0.5. Chance is 0.25–0.5 per task, and the macro chance level is ≈ 0.31.
- **Negative control** (`synthetic_null`, same labels, no murmur sound): for B0 and M, each attribute's 95% CI must include its chance level 1/K. A CI entirely above chance indicates leakage.

Synthetic numbers are never reported as results. Real-data agreement of the automatic S1 detector (`hm.run_segmentation_check`, including the breakdown by murmur pitch) is reported alongside the auto arms.

## 9. Failure handling
- A class with no out-of-fold examples is reported as non-estimable.
- A negative primary result (M not superior and not non-inferior to B0-cw) is reported as such, with its paired CI and the error analysis.

## Amendment A (pre-results; D25)
Logged before any real test-fold result was viewed. It changes how results are *interpreted*, not the primary endpoint:
- the gated Holm family;
- no p-values for explanatory or robustness arms;
- the grading-as-loudness test within the "heard at all four" stratum (lower bound > 0.5);
- the negative-control rule (Holm plus replication);
- Wilson intervals for per-class recall;
- the conditional-CI wording;
- the 3×5 repeated-partition sensitivity check for M vs B0-cw;
- calibration for presence and location;
- TRIPOD+AI;
- two declared explanatory arms (unfiltered encoder input; S1-aligned phase pooling).

See `docs/decisions.md` D24–D25 and `agents/literature/reports/Murmur characterization gaps refresh.md`.
