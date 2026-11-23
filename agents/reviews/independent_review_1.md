# Independent review 1: leakage, labels, metrics and fairness

Reviewer: independent agent. Date: 2026-11-17, preparation mode. No experiment was trained on real data and no metric was computed on it. Scratch checks ran on synthetic data, or were read-only pandas inspections of `data/processed` and `data/splits`.

**Concurrency note:** another agent edited `code/src/hm/models/late_fusion.py`, `code/src/hm/run_late_fusion.py`, `code/src/hm/features/embeddings.py`, `code/tests/test_leakage.py` and `code/configs/` during this review (timestamps 03:11–03:12). Those files were re-read after the change. Line numbers refer to the versions on disk at 03:14.

**Test result:** `.venv\Scripts\python.exe -m pytest -q code/tests` gives **28 passed** (27 before the concurrent edit added `test_heard_at_spot_only_relabels_training_targets_of_murmur_patients`). As shown below, the suite passes even though there is a real inner-CV bug and a crash in the baseline runner.

---

## A. Verified issues (reproduced or traced)

### A1. MAJOR: `select_config` ignores `outer_fold`, so the baseline's inner CV is wrong
- **Where:** `code/src/hm/models/late_fusion.py:155` (`inner = inner_folds[inner_folds["patient_id"].isin(outer_train_pids)]`), used at 159–161.
- **Problem:** `data/splits/inner_folds.csv` has one row per (outer_fold, patient), so every patient appears 4 times (verified: `{4: 942}` rows per patient). The filter keeps only rows whose patient is in the current outer-training set, but it keeps them for **all** outer folds. So `va_j` becomes the union of the patients assigned to inner fold j under any of the four other outer splits.
- **Reproduction (real split files, grading, outer fold 0, label counts only):**

  | inner fold | buggy \|va\| | buggy \|tr\| | correct \|va\| | correct \|tr\| |
  |---|---|---|---|---|
  | 0 | 340 | 127 | 117 | 350 |
  | 1 | 321 | 146 | 117 | 350 |
  | 2 | 331 | 136 | 117 | 350 |
  | 3 | 310 | 157 | 116 | 351 |

  The validation folds overlap: 1,302 validation slots for 467 patients, so each patient is scored about 2.8 times. Inner models train on about 27–34% of the outer-training set, not 75%.
  - A synthetic check with two outer folds in the inner table gave (n_train, n_val) = (8, 24) where (16, 16) was expected.
- **Effect:** no outer-test leakage. All patients are still outer-training patients, and grouping stays consistent because siblings move together in every split. But the n_mfcc and RF/XGB choice is made in a much smaller-data regime with overlapping validation sets. That systematically biases selection, probably toward lower n_mfcc and RF. B0 is the matched comparator, so a handicapped B0 inflates M − B0. The protocol's claim "All choices are made here [inner CV]" is not true as implemented.
- **Fix:** pass the outer fold k and filter `inner_folds[(inner_folds.outer_fold == k) & inner_folds.patient_id.isin(outer_train_pids)]`, or assert `inner.groupby("patient_id").size().max() == 1`. `run_multispot.py:261` already does this correctly.
- **Why the tests miss it:** `test_model_selection_ignores_outer_test_labels` (code/tests/test_leakage.py:145) builds an inner table with a single outer fold. Add a test whose inner table contains two outer folds and asserts disjoint validation sets that partition `outer_train_pids`.

### A2. MAJOR (blocking): `run_late_fusion.py` crashes on the first fold
- **Where:** `code/src/hm/run_late_fusion.py:98–99`.
  ```python
  say(f"task=... chosen={best} "
      (f"inner_scores={json.dumps(scores)} " if full else "") + f"sec=...")
  ```
- **Problem:** a missing `+` turns this into a call on a string, which raises `TypeError: 'str' object is not callable` at runtime.
  - Reproduced in isolation.
  - `compile` with `-W error` reports `SyntaxError: 'str' object is not callable; perhaps you missed a comma?`.
- **Effect:** no B0 result, smoke or full, can be produced. Results claimed from this script with the current code did not come from this code.
- **Fix:** add `+` before the parenthesis. Add a smoke test that imports `hm.run_late_fusion` and runs `main()` on 3–5 synthetic patients, or at least `python -W error::SyntaxWarning -c "import hm.run_late_fusion"`.

### A3. MAJOR (fairness): B0 is unweighted, M is class-weighted, and the metric is UMS
- **Where:** `late_fusion.py:30–38` (no `class_weight`); `run_multispot.py:152–157, 166` (inverse-frequency weights).
- **Problem:** UMS is mean recall. Inverse-frequency weighting directly optimises it, while an unweighted RF/XGB on 465 Normal vs 12–73 per murmur class is biased toward Normal. Any M > B0 gap mixes "representation + attention + multitask" with "class balancing".
- **Effect:** H1's comparison is not "one factor changes" (protocol §Matched comparison rules).
- **Fix:** declare it explicitly. Better, add B0 with `class_weight="balanced"` / `sample_weight` as a sensitivity row, and make B1 use the same weighting as M.

### A4. MAJOR: Formulation B → A mapping and the "hierarchy" are not implemented (H3 cannot be tested)
- **Where:** `run_multispot.py:296–298` is a bare `pass`. `code/configs/m_hier_B.yaml` only switches attribute targets to B. There is no conditioning of attributes on the presence head and no B→A prediction rule.
- **Effect:** the B run outputs Present-only subclass predictions that cannot be compared with B0 or with M-A. The method plan's H3 ("presence → attribute hierarchy improves rare classes") has no implementation.
- **Fix:** implement the mapping, for example: if presence argmax ≠ Present then Normal, else B argmax. Pre-declare the threshold or select it in inner CV. Write the result with a `formulation="B→A"` tag.

### A5. MAJOR (ablation validity): the "single-task" ablation is still multitask
- **Where:** `code/configs/m_single_task_grading.yaml` sets `tasks: [grading]` but also `presence_head: true` and `location_aux: true`.
- **Effect:** ablation 2 ("multitask vs single-task heads") compares 7 heads against 3 heads, not 1. It also differs from M in two auxiliary losses at once.
- **Fix:** set `presence_head: false` and `location_aux: false` for the single-task arm. Alternatively, report it as "grading + presence + location" and add a true single-head arm.

### A6. MAJOR (protocol deviation): M's inner-CV selection is not as declared
- **Where:** `run_multispot.py:261–263`.
- **Problem:** only inner fold `val_inner_fold` (0) is used, for early stopping only.
  - There is no learning-rate selection (protocol: "learning rate (at most 3 values)").
  - There is no presence threshold.
  - The final model is not refit on all outer-training patients: M trains on about 75% of them, while B0 trains on 100%.
- **Effect:** this is not leakage. It is an undocumented deviation and an asymmetry that disadvantages M. The direction is the opposite of A1, so the two partly cancel in an unknown way.
- **Fix:** either change the protocol text and log it in `docs/decisions.md`, or implement the declared selection.

### A7. MINOR to MAJOR (reporting): per-seed predictions are discarded
- **Where:** `run_multispot.py:267–271`. Only the seed-ensemble probabilities are kept.
- **Effect:** the protocol requires "3 training seeds … reported as mean ± SD of pooled UMS". That cannot be computed from the outputs.
- **Fix:** write per-seed predictions (`seed` column) as well as the ensemble.

### A8. MINOR (statistics): the bootstrap resamples patient records, not children
- **Where:** `metrics.py:87–99` (`_stratified_indices`); `report.py`.
- **Problem:** the protocol states "Statistical unit: the child". 598 four-spot records come from 568 children (30 children appear twice, always in the same fold, often with correlated labels). Both the pooled metric and the bootstrap treat the 598 records as independent.
- **Effect:** CIs are slightly too narrow and paired-difference CIs slightly anti-conservative. The effect is small (5% duplication), but it contradicts the declared unit.
- **Fix:** resample `group_id` clusters within the stratum of the first member, or report a cluster bootstrap as a sensitivity check. Alternatively, state in the protocol that the metric unit is the record.

### A9. MINOR: `report.compare` warns about population mismatch but still returns a diff
- **Where:** `report.py:43–51`.
- **Problem:** the warning is set and then `update` adds `diff/lo/hi` into the same dict, so downstream tables may print a diff computed on a subset. There is also no check that fold assignments match.
- **Fix:** raise unless `allow_subset=True`, and assert `a.loc[common, "fold"] == b.loc[common, "fold"]`.

### A10. MINOR: `paired_bootstrap_diff` p-value
- **Where:** `metrics.py:138`.
- **Problem:** `2*min(P(d≤0), P(d≥0))` from a non-null bootstrap distribution is only a rough approximation and should not be reported as a p-value.
- **Fix:** report the CI only, or label the number "bootstrap sign proportion".

### A11. MINOR: weak tests (they pass while they cannot detect the failure they name)
Each of these is in `code/tests/test_leakage.py`.

| Test | Line | Problem |
|---|---|---|
| `test_model_selection_ignores_outer_test_labels` | 145 | The changed labels (patients 32+) are never passed as training IDs, so it is a tautology. It cannot catch A1 because the inner table has one outer fold. |
| `test_unified_training_ignores_test_patient_labels` | 210 | Tests `train_one` given indices. The real risk is how `main()` builds `tr/va/te` (run_multispot.py:259–263), which is untested. It also calls `torch.use_deterministic_algorithms(True)` globally and never resets it, which leaks state into later tests. |
| `test_late_fusion_ignores_test_labels_and_test_features_of_others` | 130 | RF predictions are per-row, so corrupting other test rows cannot change them. It checks only that `fit_and_predict` does not train on test IDs, which the `assert` already guarantees. |
| `test_no_label_columns_in_feature_inputs` | 98 | Substring search over the source of two functions only. It does not follow callees (`preprocess`, `s1_onsets`, `pick_segment`) and would pass if a helper read a label. |
| (missing) | — | No test runs either `run_*.py` `main()` on synthetic data. That is how A2 went unnoticed. |

### A12. MINOR: the mean-pool ablation's `attention_argmax` is meaningless
- **Where:** `run_multispot.py:283`.
- **Problem:** with `pooling: mean`, attention is uniform over 4 spots, so `argmax` always returns index 0 (AV).
- **Fix:** do not report attention-argmax location for the mean-pool arm, or write NaN.

### A13. MINOR: `train_one` crash path
- **Where:** `run_multispot.py:200`.
- **Problem:** if the validation loss is NaN every epoch, `best_state` stays `None` and `load_state_dict(None)` raises. The returned `epoch+1` also includes the patience epochs, not the best epoch.
- **Fix:** guard it, and log `best_epoch`.

### A14. MINOR: new `heard_at_spot` variant uses spot-level annotation as training targets
- **Where:** `late_fusion.py:96–112`; `code/configs/b0_heard_at_spot.yaml`.
- **Status:** CirCor "Murmur locations" is used only for training targets and only for training patients (traced through `select_config` and `fit_and_predict`). It is not an input, so there is no test-time leakage.
- **Concern:** it is a second source of annotation beyond S1 segmentation. It must be labelled as a separate B0 variant and must not replace the paper-faithful B0 after results are seen.

---

## B. Checks that passed (traced or verified)

### Splits
- `group_id` is consistent between `patients.csv` and `outer_folds.csv`.
- Each group has exactly one outer fold: 70 groups of size 2, max size 2, and no Additional ID points outside the public set.
- No inner row contains an outer-test patient, and inner folds are grouped.
- The seed (76) was chosen by `imbalance()` over Formulation-A label counts only (`splits.py:389–416`). No model output is involved.
- All Formulation-A classes are present in every four-spot test fold.

### Labels
- No Absent patient has a systolic attribute.
- Unknown-murmur patients have every `y_*_A` null.
- The 1 Present patient without a systolic label is ineligible.
- Unmodelled values map to None: Late-systolic 1, Crescendo 1, Musical 1 in the four-spot cohort.
- Four-spot eligible counts are 584/583/583/584/583 for grading/timing/shape/pitch/quality, which matches the protocol.
- Class lists match the protocol: grading N/Soft/Loud; timing N/Early/Mid/Holo; shape N/Decr/Diamond/Plateau; pitch N/Low/Med/High; quality N/Blowing/Harsh.
- The location label exists for exactly 120 four-spot Present patients (TV 50, PV 47, MV 14, AV 9), which matches the docs.

### Masked loss and class weights
- `masked_ce` excludes −1 targets.
- `targets()` maps missing labels to −1, never to Normal.
- Class weights come from `T[t][tr_idx]` only.
- M's early-stopping validation set is drawn correctly from `inner_folds` with `outer_fold == k` (run_multispot.py:261).
- The outer test fold is predicted once per seed, after training.

### Normalisation
- `LayerNorm` is per-vector.
- The AST feature extractor uses fixed AudioSet statistics.
- MFCC uses peak normalisation per recording.
- No dataset-level scaler, PCA or threshold is fitted anywhere.

### Fusion
- Grading uses max over argmax spot predictions in Normal < Soft < Loud order.
- The nominal primary rule is "Normal iff all recordings Normal, else argmax of mean probability over murmur-voting recordings with Normal masked".
- Repeated recordings are separate votes.
- All three match `evaluation_protocol.md` §Late-fusion.

### Populations
- B0 and M use the same outer folds, the same four-spot cohort, the same eligible patients per task (`y_*_A` notna) and the same recording set.
- The smoke subset is the first 20 cohort patients by ID in both runners, so the choice does not depend on labels.

### Metric code
- UMS is the mean of per-class recall over the declared list, and it raises an error on an empty class.
- The confusion matrix uses the declared order.
- The bootstrap is stratified within the true class, and the paired bootstrap uses the same indices for both models.
- No off-by-one errors were found.

### Annotation inputs
- Model inputs use only `wav_relpath`, and `tsv_relpath` for S1 onsets.
  - MFCC uses k-means over S1-aligned windows.
  - AST uses a chunk starting at the first S1.
- Expert murmur labels, "Murmur locations" and "Most audible location" are never inputs.
  - Most-audible location is an auxiliary training target in M, from training patients only.
  - "Murmur locations" is used as a training target in the `heard_at_spot` variant only (A14).
- Spot-availability mask: in the four-spot cohort it is always all-True, so it carries no label information. In the 942 secondary cohort the mask is an input that correlates with grade I/VI (already declared caveat). It should be ablated there.

### Data quality and patient tensors
- All primary-spot recordings pass `signal_valid`.
- One recording has no S1 in its `.tsv`; it uses the centre-window fallback for MFCC and recording start for AST.
- `patient_tensors` averages repeated recordings. Eleven four-spot patients have a repeated spot (8 Absent, 3 Present). M averages them while B0 treats them as votes. This is declared.

---

## C. Suspicions and design concerns (not demonstrated)

1. **Recording label = patient label is applied to all spots (B0, paper rule).** It is consistent across B0 runs. M is trained only at the patient level, so the two models learn from different label noise. This is inherent to the paper's design, not a bug.
2. **A judge's view of M vs B0 attribution.** A3 (weighting) and A1/A6 (unequal selection and training data) mean a headline difference could come from any of four confounds. Fix A1 and A3 at minimum before the comparison.
3. **Presence and location evaluation is not wired in.** `run_multispot` writes `presence_pred` and `location_pred` only to the wide table. `evaluate_predictions` never sees them. B0 has no presence output. The protocol's presence UMS and location comparison (majority from training folds, RMS energy, attention argmax) depend on `code/src/hm/eval/location_baselines.py` and `structured_report.py`, which were added during the review and are outside this review's scope.
4. **"No grade without a murmur" consistency is not enforced in M.**
   - The method plan says M gives "internally consistent outputs: no grade without a murmur", but the presence and grading heads are independent softmaxes.
   - For example, `presence_pred = Absent` with `grading_pred = Loud` is possible.
   - Measure the inconsistency rate, or drop the claim.
5. **Embedding encoder revision.**
   - `embeddings.py:58–60` falls back to `sorted(snapshots)[-1]`, which is alphabetical order, not newest-first.
   - `revision="main"` is not pinned to a hash in `EmbConfig`.
   - Reproducibility depends on the local HF cache.
   - Fix: set `revision` to the exact commit hash.
6. **MFCC config.** `n_fft=128` at 4 kHz gives 65 bins for 40 mel filters, so some filters are empty (librosa warns). This is not leakage, but it is a declared deviation worth noting next to the paper comparison.
7. **The secondary cohort's fold balance is not optimised** (seed chosen on four-spot only). Some classes may be thin in some folds; per-fold UMS may be non-estimable. This is already handled by `MissingClassError`.
8. **The `y_pred_meanprob_rule` sensitivity column is never evaluated.** `evaluate_predictions` uses `y_pred` only.

---

## D. Priority order of fixes before any full-mode run
1. A2: make the B0 runner run at all.
2. A1: filter inner folds by `outer_fold`, and add a test with a multi-outer inner table.
3. A3: add a class-weighted B0 sensitivity arm, or declare the asymmetry.
4. A5: fix the single-task ablation config.
5. A6: decide on and document M's selection and refit.
6. A4: implement the B→A mapping, or remove H3.
7. A7, A8, A9: reporting fixes.
8. A11: add runner-level smoke tests.
