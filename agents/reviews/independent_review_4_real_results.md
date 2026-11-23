# Independent review 4: first real-data results (B0-cw, B0, M)

**Runs reviewed**
- B0-cw: `results/experiments/20261117-164557_b0_class_weighted_full`
- B0: `results/experiments/20261117-185319_b0_late_fusion_full`
- M: `results/experiments/20261117-215827_m_attention_mtl_full`

**Scope and method.** Read-only. No file under `code/src/`, `code/configs/`, `code/scripts/` or `results/experiments/` was edited, no process was started or stopped apart from my own scratch scripts, and git was only read. Recomputations were done with pandas from `predictions.csv` and `data/processed/patients.csv`. The scratch scripts are in the session scratchpad (`recheck*.py`).

All three runs record `code_hash b75d398a94b8b265` and `src_dirty: false` (manifest.json). The commits made while the runs were active (`c51a3df`, `2e5763f`) touch docs, analysis and experiment logs only, not `code/src/` (`git show --stat`). `code/configs/m_attention_mtl.yaml` was last changed in `7cd046f` (16:38), which is before the first FULL run started (16:45).

## Verdict: **trust, with caveats**

- I found no path by which outer-test patients influence training, model selection, early stopping, z-scoring, class weights or the refit in either pipeline.
- Neither model has direct access to "Murmur locations", the spot count, or any other label column. The `metrics.json` numbers reproduce exactly from `predictions.csv`. M and B0-cw are scored on the same patients, with the same labels, folds and class lists.
- B0's sub-class collapse is a property of the method, not a bug: the label→recording path is correct.
- The M advantage on the primary endpoint is large: macro-UMS 0.590 vs 0.456, paired child-bootstrap 95% CI for the difference about [+0.09, +0.18].
- **The caveat is about what the advantage means.** M differs from B0-cw in representation, in the amount of audio it sees (up to 2 × 10.24 s per spot vs one 3 s window), in training population, in auxiliary supervision and in seed ensembling. Until B1 (same AST embeddings, per-spot probes, late fusion) is in, "joint multi-spot modelling beats late fusion" is not supported. Only "this M pipeline beats this B0-cw pipeline" is.

## Findings

| # | Severity | Finding |
|---|---|---|
| 1 | — (pass) | No test-fold influence on training, selection, early stopping, normalisation, class weights or refit |
| 2 | — (pass) | No target leakage through inputs; spot count / "Murmur locations" not available to either model |
| 3 | — (pass) | B0 label → recording → patient path correct; sub-class collapse is a genuine weakness |
| 4 | — (pass) | Same patients, labels, folds and classes; metrics.json reproduced |
| 5 | **major** | M vs B0-cw confounds representation, audio length and joint modelling; B1 not yet run; audio-length difference not disclosed as a comparison confound |
| 6 | minor | M trains on patients that the docs say are "excluded" (13 Unknown + task-ineligible) and uses extra supervision (presence, most-audible location) |
| 7 | minor | M is a 3-seed ensemble, B0-cw is single-seed; the ensemble adds about 1–3 UMS points per task |
| 8 | minor | Grading: M is below the spread reference rule, but the stratum evidence is mixed; report it as pre-declared |
| 9 | minor | Bookkeeping: manifest `git_commit` is the commit at write time, not at run start |
| 10 | minor | Known, disclosed: both pipelines use expert S1 annotation; the earlier negative-control flag for M timing |

---

### 1. Test-fold isolation: no leak found (pass)

**Folds and grouping.** I checked this on the data:
- No `group_id` spans more than one outer fold (0 of 568 four-spot groups).
- No group spans two inner folds within an outer fold.
- `inner_folds.csv` contains **0** rows whose patient is in that outer fold's test set.

**B0 / B0-cw**
- Outer split: `run_late_fusion.py:101-102`.
- Inner model selection is restricted to outer-training patients: `late_fusion.py:322` (`inner_folds[...isin(outer_train_pids)]`), with the guard at `:321`. The inner train and validation sets are subsets of `outer_train_pids` (`:331-332`).
- The per-spot fit uses training patients only (`:293`), and an overlap assertion sits at `:287`.
- Class weights are computed from `ytr` only (`:217` → `balanced_sample_weight`, `:199-203`).
- There is no fitted normalisation. MFCC preprocessing is per recording (`audio.py:195-207`), and k-means segment selection uses only the recording's own windows (`audio.py:252-277`).

**M**
- `split_indices` (`run_multispot.py:83-93`) draws the validation patients from `tr_all` only. The inner table for fold k never contains fold-k test patients (verified above).
- Early stopping monitors loss on `va_idx` only (`:128-135`).
- z-score statistics come from inner-train for the early-stopping model (`:243`) and from `tr_all` for the refit (`:248`, implementation `:71-80`).
- Class weights come from `T[t][tr_idx]` (`:102`) and from `T[t][idx]` with `idx = tr_all` in the refit (`:146`).
- The test fold is only passed to `predict` (`:250`), with the statistics of the model that produced it.
- The encoder is frozen (`embeddings.py`), so no CirCor label touches it.
- The log shows `refit_n = 478/479` = 598 − n_test for every fold.

**Fix:** none needed.

### 2. Target leakage through inputs: none found (pass)

**Model inputs**
- B0: an MFCC matrix of one 3 s window per recording (`mfcc.py:64-78`, `late_fusion.py:191-196`).
- M: a (4, 768) AST tensor plus a spot mask (`run_multispot.py:36-47`).
- `grep` over `code/src/hm` shows that "Murmur locations" is read only in `run_late_fusion.py:93-94`, behind `recording_labels == "heard_at_spot"`, and in `eval/grade_spread.py` (analysis). The B0-cw and B0 configs have `recording_labels: patient`, so `heard_at = None`.
- No model code reads "Most audible location", Outcome, Age, Campaign, durations or tsv statistics as inputs. "Most audible location" is a training *target* of M's location head (`:58-59`).

**Spot count (grade ↔ spread confound)**
- Neither model sees how many spots the murmur was heard at. In the four-spot cohort, every one of the 598 patients has all four spots in the embedding cache (`patients x spots covered: {4: 598}`). M's mask is therefore all True and carries no information.
- The only countable signal is repeat recordings: 11 patients have more than 4 primary recordings (8 Absent, 3 Present). Repeats are averaged in M (`:45`) and count as extra votes in B0 (protocol §6). This is negligible.
- Either model can still infer spread *from the audio itself*: a murmur audible at all four spots is audible in all four recordings. That is legitimate signal, not leakage, but it is why grading is secondary (finding 8).

**Other metadata**
- Recording duration hardly differs by class: mean 22.3 s Normal, 21.5 s Soft, 21.9 s Loud. The share of recordings shorter than 10.24 s is 4–6% in every class.
- The expert `.tsv` files are used only for S1 onset times: the first onset for M (`embeddings.py:165-173`), and candidate window starts for B0 (`audio.py:210-223`).
- `tsv_labelled_frac` is a little higher for murmur recordings (0.65–0.66 vs 0.59), but neither pipeline uses it.

**Fix:** none needed. Keep `test_no_label_columns_in_feature_inputs` (code/tests/test_leakage.py:98).

### 3. B0 label path is correct; the poor sub-class recalls are genuine (pass, with an explanation for the write-up)

**Label path**
- `recording_labels` (`late_fusion.py:259-275`) copies the patient's Formulation-A label to each of that patient's recordings.
- I re-ran it on the four-spot MFCC cache meta for all five tasks. Every recording label equals its patient's `y_<task>_A`, and NaN appears only for ineligible patients (2,346–2,350 labelled recordings).
- Ineligible patients are dropped from training (`:293`, `isin(labels.index)`).
- One RF/XGB is fitted per spot (`:291-306`).
- Grading is fused by max severity (`:244-245`). The nominal tasks use "Normal only if every spot says Normal, else the highest mean murmur-class probability among murmur-voting spots" (`:248-255`). Both match protocol §6.
- `predictions.csv` y_true matches `patients.csv` for every row.

**Why the collapse is not a bug.** The B0-cw confusion matrices (`metrics.json`) show the failure is in *detecting* the minority sub-classes, not in a label swap:

| Task | True class | Patients | Predicted Normal | Other predictions | Recall |
|---|---|---|---|---|---|
| Pitch | Low | 55 | 45 | 4 Medium, 6 High | 0 |
| Pitch | High | 31 | 0 | | 0.94 |
| Timing | Early | 41 | 30 | 9 Holo | 0.02 |
| Timing | Mid | 12 | 2 | 10 Holo | 0 |
| Grading | Soft | 73 | 46 | 21 Loud | 0.08 |

The pattern is consistent across the three tasks:
- Loud, high-pitched holosystolic murmurs are audible at all four spots, so all four per-spot classifiers see consistent training targets.
- Soft, low or early murmurs are often audible at fewer spots, so label copying gives the per-spot model Soft/Low/Early targets on recordings that contain no murmur. REPORT §4 notes 49 of 120 murmurs were not heard everywhere.
- Max-severity fusion then pushes any single "Loud" vote to Loud (21 Soft → Loud).
- The `y_pred_meanprob_rule` sensitivity rule does not fix it (progress_log 18:52). The unweighted B0 shows the same shape: Low 0.04, Early 0.00, Mid 0.00.

The B0-heard arm (still running) is the direct test of the label-copying explanation.

**Fix:** none in code. In the write-up, describe the collapse as "detection of quiet / focal murmurs fails, and fusion favours the dominant loud class", and cite the confusion matrices. Report B0-heard when it finishes.

### 4. Same population and classes; metrics.json reproduces (pass)

**Recomputation.** I recomputed UMS = mean per-class recall over `CLASSES_A` from each `predictions.csv`, for all five tasks in all three runs. Every value matches `metrics.json` to four decimals:

| Task | B0-cw | B0 | M |
|---|---|---|---|
| Grading | 0.6351 | 0.6322 | 0.7996 |
| Timing | 0.3868 | 0.3953 | 0.5236 |
| Shape | 0.4451 | 0.4060 | 0.5343 |
| Pitch | 0.4781 | 0.5039 | 0.6816 |
| Quality | 0.5147 | 0.5467 | 0.6212 |

Murmur-class UMS also matches; for example M pitch is 0.6027 and B0-cw timing 0.2133.

**Population checks**
- Each run has 2,917 rows with no duplicated (patient, task).
- Per task, the patient sets of M and B0-cw are identical (584 / 583 / 583 / 584 / 583), y_true is identical, and folds match `outer_folds.csv`.
- Class counts equal the four-spot label audit (for example, timing 465/41/12/65).

**Primary endpoint (my recomputation)**
- Macro-UMS over timing, shape, pitch and quality: M **0.590**, B0-cw **0.456**, B0 0.463.
- Paired child bootstrap (1,000 resamples of the 568 children, unstratified, so a quick check rather than the protocol's stratified version): M − B0-cw = +0.134, 95% CI [+0.092, +0.179]; M − B0 = +0.127, [+0.082, +0.168].
- The lower bound is far above the MDD (0.04–0.06, D26), so the superiority verdict does not hinge on δ.

**Fix:** none. Still run the official `hm.eval.report.compare` (stratified, 2,000 resamples) for the reported figure.

### 5. MAJOR: the comparison confounds representation, audio quantity and joint modelling

**Evidence**
- B0 sees one 3 s S1-aligned window per recording (`audio.py:180`, `mfcc.py:69-74`; every cached segment is 3.0 s).
- M sees up to two contiguous 10.24 s chunks from the first S1 (`embeddings.py:132-133`, `:174-181`). In the four-spot cache, **1,713 of 2,406 recordings have 2 chunks** and 693 have 1. That is roughly 7× more audio per spot, through a pretrained transformer instead of 2–6 MFCCs fed to an RF.
- This is a design difference, not a bug. It is disclosed as a *method* fact (D12, `method_plan.md:59`, REPORT §5 line 50), but the stated reason is compute. Nowhere is it flagged as a confound of the M vs B0-cw comparison. REPORT §8 (Limitations) does not mention it.
- The arm that separates "better representation and more audio" from "joint attention over spots" is B1 (`b1_ast_probe`: same AST recording embeddings, per-spot probes, same late fusion). It has not been run in FULL mode yet (`results/run_logs/full_run/lane_*.txt`).
- M-mean (`20261117-220657_m_mean_pool_full`) gives timing 0.519, shape 0.555, pitch 0.664, quality 0.645, which is close to M. So attention pooling itself adds little. Most of the gap is therefore likely representation, audio quantity, or joint training, and B1 is needed to tell those apart.

**Fix**
- Run B1 before writing any conclusion about multi-spot modelling.
- In REPORT §5 and §8 and in the results section, state the audio budget explicitly: "M: ≤ 2 × 10.24 s per spot; B0: one 3 s window".
- Optionally add a B0 variant with several 3 s windows per recording, voting or averaged, or note it as future work.
- Word the primary result as "the M pipeline outperforms the B0-cw pipeline", not as "unified modelling outperforms late fusion".

### 6. Minor: M's training population and supervision differ from B0's, and the docs say otherwise

**Evidence**
- M trains on **all 598** four-spot outer-training patients (`run_multispot.py:203-208`; log `refit_n=478/479`).
- That includes the 13 Murmur = Unknown patients and the Present patients who are ineligible for some tasks. They contribute through the presence head (`:53`), through the tasks where they are eligible (masked loss, `multispot.py:67-75`) and through the location head (`:58-59`).
- B0 trains each task only on that task's eligible patients (`run_late_fusion.py:99`; log n_train 466–468).
- REPORT §4 (line 44) says Unknown and unmodelled patients "are excluded". That is true for evaluation, and true for B0 training, but not for M training.
- M also gets most-audible-location supervision, which B0 never sees. That label is training-only and leak-free, but it relates to murmur spread.

**Effect:** probably small (13 Unknown out of about 478 training patients), but it is an undisclosed fairness asymmetry.

**Fix:** state in REPORT/method_plan that M's shared trunk also trains on Unknown and task-ineligible patients through the presence and other heads, and that evaluation is on eligible patients only. Cite M-noloc as the check on location supervision when it finishes.

### 7. Minor: the seed ensemble favours M slightly

**Evidence**
- From `predictions_per_seed.csv`, M's single-seed UMS (seeds 0/1/2) are:
  - grading 0.784 / 0.752 / 0.780
  - timing 0.479 / 0.505 / 0.529
  - shape 0.539 / 0.544 / 0.543
  - pitch 0.658 / 0.657 / 0.644
  - quality 0.601 / 0.614 / 0.599
- The ensemble gives 0.800 / 0.524 / 0.534 / 0.682 / 0.621.
- B0-cw is one seed: RF/XGB with `seed: 0`. The 3-seed ensemble is pre-declared (protocol §2).
- Even the worst single seed has a macro of about 0.565, well above B0-cw's 0.456. The ensemble does not explain the gap.

**Fix:** report the seed mean ± SD next to the ensemble, as protocol §5 already requires.

### 8. Minor: interpretation of grading

**Evidence** (`results/tables/main_comparison_prelim/grade_spread_*.csv`)
- M grading UMS is 0.800, below the annotation reference rule at 0.886.
- In the "heard at all four" stratum, M gets Soft recall 0.60 (15/25) and Loud 0.935 (43/46). So M is *not* just labelling every all-four murmur as Loud, which a spread-counting model would do.
- B0-cw gets Soft 0.12 and Loud 0.96 in the same stratum: it behaves like a spread or "any loud vote" detector.
- n = 25 Soft gives a wide interval: Wilson 95% roughly 0.41–0.77.

**Fix:** apply the D25 rule 3 test (lower bound of the Soft/Loud macro-recall in the all-four stratum > 0.5) exactly as pre-declared, and keep grading secondary.

### 9. Minor: manifest bookkeeping

**Evidence**
- `manifest.json` records `git_commit 2e5763f` (17:12) for B0-cw, although the run started at 16:45 under `7cd046f` (progress_log 16:35).
- `git_commit()` and `code_hash()` are called when the manifest is written (`run_late_fusion.py:124`, `run_multispot.py:301`), at the end of the run. Here `code/src/` did not change in between (verified), so the results are unaffected.

**Fix:** capture the commit and code hash at start-up (later, after the current run).

### 10. Minor, already disclosed

- **Annotation-assisted S1 alignment.** Both pipelines use expert S1 annotation. This is declared, and audio-only and auto-S1 arms are planned.
- **Negative control.** The first null dataset flagged M timing (p = 0.005). It did not replicate on seed 1 (p = 0.37; D22). Given M's real timing result (0.524), the extra null seeds listed in `next_actions.md` would be worth running before any publication-grade claim. I found no code path that could leak, so this is a robustness note, not evidence of leakage.

## Summary for the write-up

- The numbers are computed correctly, on identical populations, without test-fold contamination.
- The M − B0-cw primary difference is large: about +13 UMS points, CI roughly [+9, +18].
- Report it as a pipeline comparison, and disclose the audio-budget, training-population and ensemble differences.
- Do not attribute the gain to joint multi-spot modelling until B1 is in.
