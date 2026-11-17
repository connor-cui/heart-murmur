# Evaluation protocol (pre-declared)

Declared 2026-11-17, before any scored experiment. Changing a rule here after results exist must be logged in `docs/decisions.md` with the reason. Every result then gets reported both ways.

## Units and splits
- **Statistical unit: the child.** `group_id` joins Patient ID with Additional ID, because 140 public records are the same child seen in two campaigns. Recordings and segments are never independent units.
- **Outer CV:** `data/splits/outer_folds.csv`, 5 folds, StratifiedGroupKFold grouped on `group_id`.
  - The seed (76) was picked from 0–99 using label counts only, so that every Formulation-A class appears in every test fold of the four-spot cohort (`data/splits/fold_class_counts.csv`).
  - These are **not** the paper's folds, which were never released.
- **Inner CV:** `data/splits/inner_folds.csv`, 4 grouped folds inside each outer training set. All choices are made here: n_mfcc, RF vs XGB, and epochs/early stopping. The learning rate is fixed at 1e-3 (no search, decided before results). The structured-report presence confidence threshold is fixed at 0.5. The outer test fold is used once, for the final prediction.
- **Fitted on outer-training patients only:** scalers, PCA, class weights, encoder adapters, thresholds, temperature. Oversampling, if ever used, happens inside the training fold after splitting.

## Cohorts and eligible populations
- **Primary:** the four-spot cohort (598 patients). Per task, eligible patients have a non-null Formulation-A label (583–584). Denominators are reported per task and never forced to 735.
- **Secondary:** all 942 patients with spot masking. Reported separately.
- Ineligible patients (Unknown murmur, no systolic label, unmodelled class) are excluded from that task's metric, with counts reported. A model may still *see* them as inputs if they carry another valid label, e.g. presence = Unknown.

## Primary metric
- **UMS = unweighted mean of per-class recall over the declared class list** (`src/hm/data/labels.py: CLASSES_A`), computed on the **pooled out-of-fold predictions** of all eligible patients.
  - Code: `hm.eval.metrics.ums`, which raises an error if any declared class has no true examples.
  - This is not balanced accuracy over a different class set.
- **Secondary metrics:** macro-F1, accuracy, per-class recall, and the confusion matrix (pooled). Per-fold UMS mean ± SD is reported as a secondary view only.
- Presence task: UMS over Absent/Present/Unknown, plus Present-vs-Absent recall.
- Most-audible location: accuracy and per-location recall on Present four-spot patients whose annotated location is AV/PV/TV/MV (n = 120). Coverage is reported, and the comparison is against:
  - the majority location of the four-spot training folds, recomputed for each outer fold (it is not a fixed class: per-fold majorities alternate between TV and PV)
  - an RMS-energy baseline (the spot with the highest band-passed RMS)
  - the attention argmax

## Uncertainty
- **95% CI:** stratified bootstrap over children (group_id; resampling within each true class of the child's first record), 2,000 resamples (`hm.eval.metrics.bootstrap_metric`). This quantifies uncertainty of a fixed set of OOF predictions, not of retraining.
- **Model comparisons:** paired stratified bootstrap of the UMS difference on the same patients (`paired_bootstrap_diff`).
- Seed variability: 3 training seeds for neural models, reported as mean ± SD of pooled UMS. The headline uses a pre-declared ensemble (mean probability over seeds).
- Rare classes with fewer than 15 patients (Mid timing 12; AV location 9) are flagged as unstable. One patient changes their recall by more than 6 points.

## Arms (updated ~03:20 after review 1, before any scored run)
| Arm | Config | Role |
|---|---|---|
| B0 | `configs/b0_late_fusion.yaml` | Paper reproduction: unweighted RF/XGB, recording label = patient label, max-severity fusion |
| B0-cw | `configs/b0_class_weighted.yaml` | B0 with inverse-frequency class weights (same formula as M, computed over training *recordings* rather than patients; fairness control) |
| B1 | `configs/b1_ast_probe.yaml` | The same frozen AST embeddings as M, per-spot logistic probes, the same fusion as B0 (representation control) |
| B0-audio / M-audio | `configs/b0_audio_only.yaml`, `configs/m_audio_only.yaml` | `alignment: none`: no expert S1 segmentation (audio-only system) |
| B0-heard | `configs/b0_heard_at_spot.yaml` | B0 with Normal training targets at spots where the murmur was not heard (training-target variant) |
| M | `configs/m_attention_mtl.yaml` | Proposed: AST frozen + gated attention + multitask (+ location aux), Formulation A |
| M-mean | `configs/m_mean_pool.yaml` | Ablation 1: mean pooling |
| M-single | `configs/m_single_task_grading.yaml` | Ablation 2: grading head only (no presence, no location) |
| M-noloc | `configs/m_no_loc_aux.yaml` | Ablation 3: no location auxiliary loss |
| M-B | `configs/m_hier_B.yaml` | Formulation B (conditional), also mapped B→A |

- The headline claim (H1) needs M to beat **both** B0 and B0-cw on paired bootstrap.
- Neural training: inner fold 0 picks the early-stopping epoch, then the model is refit on all outer-training patients for that many epochs. Learning rate is fixed at 1e-3; no LR search. Ensemble = mean probability over seeds 0–2.
- Bootstrap resampling unit = child (`group_id`), stratified by the label of the child's first record.

## Matched comparison rules
- The baseline and every model use identical outer folds, identical eligible patients and the identical metric code.
- Only one factor changes per ablation.
- Formulation A and Formulation B results are never mixed in a table. Formulation B outputs mapped to the A label space are labelled "B→A".
- Annotation-assisted experiments (S1 positions from expert `.tsv`) are labelled as such.

## Late-fusion decision rules (declared)
- **Grading** (ordinal): the patient label is the maximum over spot predictions in the order Normal < Soft < Loud. This is the paper's rule.
- **Nominal tasks** (timing, shape, pitch, quality): the paper gives no order.
  - Primary rule: Normal only if every spot predicts Normal; otherwise the murmur class with the highest mean predicted probability across the spots that predicted a murmur.
  - Sensitivity analysis: plain highest mean probability across all spots.
- Repeated recordings at one spot are each predicted and treated as separate spot votes.

## Failure handling
- If a class has no OOF true examples in a cohort, the metric is reported as non-estimable, not dropped silently.
- A negative result (M < B0) is reported with its paired CI and the error analysis.

## Declared secondary analysis: grade vs murmur spread (added before any scored run, after review 2)
In the four-spot cohort, the grade is almost entirely determined by whether the murmur was heard at all four spots (see data card). For every grading result:
- report recall for Soft and Loud separately within "heard at < 4 spots" and "heard at all 4 spots" (from CirCor `Murmur locations`; analysis only, never a model input);
- report how well a trivial rule "Loud iff heard at all four spots" would do. This is an annotation-based reference, not a model, and the comparison makes clear how much of any grading result could come from spread alone.
