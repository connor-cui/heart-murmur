# Independent review 2: code after review 1, claims vs evidence, preparation-mode compliance

Reviewer: fresh adversarial agent. Date: 2026-11-17, 03:36–03:45 EST. Preparation mode was respected: no FULL-mode runner was started, no features were extracted, and no metric was computed on real predictions. Scratch scripts (read-only pandas checks, a SHA-256 re-check, and a synthetic `run_compare` test) are in the session scratchpad under `review2/`.

**Concurrency note.** Other processes were running smoke tests during this review. `b0_class_weighted`, `m_audio_only`, `b0_late_fusion` and `b0_heard_at_spot` prep-smoke folders appeared or grew between 03:30 and 03:43. The working tree also differs from the last commit (`git status`: 13 modified or deleted files, several untracked). Line numbers refer to the files on disk at 03:44.

**Test result.** `.venv\Scripts\python.exe -m pytest -q code/tests` (PYTHONPATH=code/src): **37 passed** in 108 s, exit 0.

**Bottom line.** I found no path by which an outer-test patient's label or features reach training, class weights, early stopping, refit or model selection. The review-1 leakage fixes (A1 inner-fold filter, refit indices, class weights) are correctly implemented. The remaining problems are of four kinds:
- FULL-mode pipeline gaps: H3 cannot be compared, the H2 majority baseline deviates from the protocol, and the feature caches are never reused.
- One compliance risk that needs a human decision.
- Several wrong or inconsistent numbers in the documents.
- Claims the code does not support: B1, and "all findings fixed".

---

## Ranked summary

| # | Severity | Issue | Verified? |
|---|---|---|---|
| 1 | major | `run_compare` crashes on the Formulation-B run, and nothing evaluates or compares `predictions_BtoA.csv`, so H3 has no FULL-mode path | verified (synthetic) |
| 2 | major | H2 majority baseline uses all-942 labels and predicts PV in 4/5 folds; the protocol declares "TV, from training folds" | verified |
| 3 | major | "Extract once, reused by every run" is false: cache keys include the recording list, so FULL step (a) is never reused | verified (code trace) |
| 4 | major | B1 (representation control) is promised in method_plan but has no code, config or protocol arm; the "separates representation vs joint training" claim is unsupported | verified |
| 5 | major (needs human decision) | Prep mode already trained models on 20 real patients and did descriptive data analysis; the project's own ISEF notes say forms come "before any model training or data analysis begins" | suspicion / interpretation |
| 6 | minor–major | Run manifests record a `git_commit` that does not match the code that ran (dirty tree, no dirty flag) | verified |
| 7 | minor–major | Grade I/VI is *fully*, not "partly", confounded with "murmur not heard at all four spots" in the four-spot cohort; this matters for B0-heard and for interpreting attention/location | verified |
| 8 | minor | REPORT: "10,433/10,433 files"; the correct figure is 10,434/10,434. `download.py` prints the same off-by-one | verified |
| 9 | minor | REPORT and D11: "50 of 120" murmur patients not heard at all spots; the correct figure is 49 | verified |
| 10 | minor | Test counts disagree across documents: 34, 35 and 37 | verified |
| 11 | minor | REPORT: "independent code review with all findings fixed" is overstated | verified |
| 12 | minor | method_plan is stale: M2D still "First", 3 s windows, PHANet/PAHNet naming | verified |
| 13 | minor | Centre-fallback count understated: 5 primary recordings (2 four-spot) use it, not 1 | verified |
| 14 | minor | REPORT: "half the upsampled band is empty"; in fact at least 75% is empty | verified |
| 15 | minor | Audio-only arms are not declared in `evaluation_protocol.md`; `b0_audio_only.yaml` says `annotation_assisted: true` | verified |
| 16 | minor | Smaller code issues: refit with best_epoch 0, B0-cw weights "same as M", no code for seed SD or meanprob sensitivity, guards, weak tests | verified |
| 17 | minor | Doc inconsistencies: compliance `--max-patients`, a stale README quote, decision timestamp order, "most papers on CirCor", stale `next_actions` item, progress-log smoke claim | verified |

No critical issue was found. Nothing reaches the test fold, and no FULL-mode crash was found on the main H1 path.

---

## PART A — Code correctness

### A.1 Review-1 fixes: are they implemented?

| Review-1 item | Status in code | Notes |
|---|---|---|
| A2 runner crash (`+`) | **Fixed.** `run_late_fusion.py:101-102` | Guarded by `test_runners_compile_without_syntax_warnings`. That test only compiles; there is still **no `main()` test on synthetic data** (see A.4). |
| A1 inner CV mixing outer folds | **Fixed.** `run_late_fusion.py:88` passes `inner[inner["outer_fold"] == k]`; `late_fusion.py:166-168` asserts one outer fold with unique patients | I recomputed four-spot inner fold sizes per outer fold: 118–121 each, partitioning the 478–479 outer-training patients. Correct. |
| A3 class weighting | **Mostly fixed.** `b0_class_weighted.yaml`; `late_fusion.py:47-51, 65` | Weights are computed **per spot on recording-level targets** (repeats counted, heard_at relabels included). M uses **patient-level** targets per task (`run_multispot.py:63-68, 90`). "Same inverse-frequency weights as M" (`evaluation_protocol.md:39`, `b0_class_weighted.yaml:12`) is approximately true, not exactly. Minor: reword it to "same formula, recording level". |
| A4 B→A mapping | **Implemented** (`run_multispot.py:257-270`) | It is **not wired into any evaluation or comparison**, and `run_compare` crashes on the B run. See issue 1. |
| A5 single-task ablation | **Fixed** (`m_single_task_grading.yaml`) | |
| A6 refit on all outer-training patients | **Implemented** (`run_multispot.py:127-151, 218-220`) | Indices are `tr_all = folds != k` (`split_indices`, line 78), so no test patient is involved. Minor edge case: if inner validation never improves, `train_one` returns the *initial* weights with `best_epoch=0`, but `refit_fixed_epochs` trains `max(1, 0) = 1` epoch (line 139). The two are inconsistent; log a warning or skip the refit when `best_epoch == 0`. |
| A7 per-seed predictions | **Implemented** (`predictions_per_seed.csv`) | It has no `y_true` column and no code computes the protocol's "mean ± SD of pooled UMS" over seeds (`evaluation_protocol.md:32`). Minor: add it to `run_compare`. |
| A8 child bootstrap | **Implemented** (`metrics.py:137-151`; `report.py:276-279`) | Strata use the label of each child's *first record*. In the four-spot cohort 5–10 children per task have records with different labels, so class sizes are not exactly fixed. Every class keeps ≥ 11 first-record strata (e.g. Mid 11 of 12), so `paired_bootstrap_diff`, which has no `MissingClassError` guard, cannot crash on the real data. Acceptable. |
| A9 `compare` raises on mismatch | **Fixed** (`report.py:43-50`) | |
| A10 p-value renamed | **Fixed** | |
| A11 weak tests | **Partly.** `split_indices` is tested on real folds, and the deterministic flag is restored | `test_model_selection_ignores_outer_test_labels` (`code/tests/test_leakage.py:145`) is unchanged and still tautological: patients 32+ are never training IDs. `test_baseline_runner_passes_only_current_outer_fold` (line 290) is a source-string match. No runner `main()` test exists. |
| A12 mean-pool attention argmax | **Fixed** (line 239) | |
| A13 NaN / best epoch | **Fixed** (lines 107-125) | See the edge case under A6. |
| S1 presence/location evaluation | **Partly.** `run_location_analysis.py` added | See issue 2. |
| S5 meanprob sensitivity rule | **Not implemented.** No code evaluates `y_pred_meanprob_rule` (`run_compare` uses `y_pred` only) | The response says "will be evaluated in FULL mode", but no code exists for it. Minor. |

### A.2 Leakage trace (new and changed code)
- **`select_config` joblib parallelism** (`late_fusion.py:169-194`):
  - Jobs are built only from `outer_train_pids ∩ labels`.
  - `va` is the inner fold j of the current outer fold.
  - Results are matched to configs by `zip(jobs, outs)` in order, which joblib preserves.
  - RF results do not depend on `n_jobs`; XGB `hist` is deterministic.
  - No leakage. `test_parallel_selection_equals_sequential` covers RF only. Minor gap.
- **heard_at_spot** (`late_fusion.py:104-120`): `y_rec` is computed for all patients, but only `tr` rows are fitted (line 138). The test patients' Murmur locations never reach a model. OK.
- **`refit_fixed_epochs`:** class weights come from `T[t][tr_all]`, and the test fold is excluded. OK.
- **`alignment="none"`** (`audio.py:128-138`; `embeddings.py:362-364`): no `.tsv` is opened (tested). The cache key changes because `AudioConfig.as_dict()` now includes `alignment` and `hop_s`. OK.
- **`location_baselines.majority_per_fold`:** uses only labels from other folds, so no leakage. It does use the wrong population; see issue 2.
- **`precision_analysis.py`:** label counts and simulated predictions only. Not a model output.
- **`structured_report.py`:** deterministic post-processing. Fine. Note that it maps presence = Unknown to "not assessed", while the B→A mapping (`run_multispot.py:266`) maps Unknown to Normal. Both behaviours are declared, but they should be described consistently.

### A.3 FULL-mode crash and robustness checks
| Scenario | Result |
|---|---|
| Recording with no S1 (`50782_MV_1`, four-spot) | MFCC: centre fallback. AST: start at 0, flagged. No crash. |
| First S1 less than 3 s before the end (`50800_MV` four-spot; `49966_MV`, `50772_PV`, `69155_MV` others) | MFCC: no full window, so centre fallback (**5 fallbacks in total, 2 in four-spot**, not 1 as documented; issue 13). AST: a single chunk of 2.5–2.8 s, mostly padding. No crash. |
| Recording shorter than a window | None in the data (minimum 5.15 s). Code pads (`mfcc.py:203`), and `fallback_segment` handles `len ≤ L`. |
| Repeated spots (11 four-spot patients, 28 extra recordings) | B0: separate votes. M: averaged. Declared. |
| Most-audible spot not recorded | 0 patients (all 179 Present have it recorded), so the `NEG`-masked location logits never meet a target on an unrecorded spot. |
| `run_compare` with the `m_hier_B` run | **Crash** (issue 1). |
| `run_compare` with `m_single_task_grading` | OK (task intersection). |
| `run_location_analysis` on a mean-pool or no-location run | OK (`attention_argmax` all None or `location_pred` absent → skipped). |
| `run_location_analysis --full-mode` pointed at a prep-smoke run | It would compute metrics on smoke predictions; there is no `mode` check (unlike `run_compare.load_run`). Minor. Add the same guard. |

**Issue 1 (major, verified): H3 has no working comparison path.**
- `run_compare.load_run` reads only `predictions.csv`. For `m_hier_B` that file holds Formulation-B labels.
  - `evaluate_predictions(..., CLASSES_A)` marks every task `non_estimable` (Normal has 0 support).
  - `confusion_figure` then calls `plt.subplots(1, 0)` (`run_compare.py:37`) and raises `ValueError: Number of columns must be a positive integer, not 0`. Reproduced on synthetic B-labelled runs.
  - Even with the figure skipped, `compare()` would raise "populations differ".
- `predictions_BtoA.csv` is never read by any script, so the H3 comparison "B→A vs flat M" cannot be produced.
- **Fix:**
  - In `load_run`, read `config.yaml["formulation"]`. For B runs, load `predictions_BtoA.csv` and tag the run `"<name>_BtoA"`.
  - Skip `confusion_figure` when `tasks` is empty.
  - Add a synthetic test with a B-formulation run.

**Issue 3 (major, verified by code trace): feature caches are never reused across steps.**
- `mfcc.cache_key` (`mfcc.py:99-101`) and `embeddings.cache_key` include the sorted recording list.
- `next_actions.md:26-27` step (a) extracts all primary recordings of all 942 patients (`select_recordings(0)`).
- But:
  - `run_late_fusion.py:64` asks for four-spot recordings only (`four_spot_only=True`, 2,406 recordings).
  - `run_multispot.py:195-200` asks for the cohort patients' recordings (four-spot: 2,406).
- Both keys differ from step (a), so each runner re-extracts. `next_actions.md:25` ("cached; reused by every run") and `:38` ("To reuse one cache, extract once for all 942 patients (step a does this)") are false.
- **Cost:** step (a)'s ~1.6 h AST pass (plus ~10 min MFCC) is wasted. The four-spot extraction (about 4,500 chunks × 1.0–1.2 s ≈ 1.3–1.5 h) then happens inside the first M run. Audio-only arms each need another pass.
- **Fix:** cache per recording (key = recording ID + config), or load the all-942 cache and subset rows by `recording_id`.

**Issue 6 (minor–major, verified): provenance.**
- `utils.git_commit` (`utils.py:56`) returns `HEAD` only.
- Every M smoke manifest records `e8896a2` (the Stage 0–2 commit), although the code that ran (refit, per-seed output, B→A) was first committed in `78acba8` at 03:25:56.
- The M smoke runs also used embedding cache `668cf777…`, whose `audio_config` has no `alignment` field. They were therefore produced by an older `AudioConfig` than the current one. The current S1-aligned M code has not been smoke-run end to end; only `m_audio_only` has, and that run was still in progress.
- **Fix:** record `git status --porcelain` and a diff hash, and refuse `--full-mode` on a dirty tree.

### A.4 Tests
- 37 passed.
- Remaining gaps:
  - No end-to-end `main()` test for `run_late_fusion`, `run_multispot` or `run_location_analysis` on synthetic data. This is the class of bug that caused review-1 A2 and issue 1 above.
  - `test_model_selection_ignores_outer_test_labels` is still tautological.
  - There is no test that `refit_fixed_epochs` never receives test indices beyond `split_indices`. That is low risk: the code path is direct.
  - `test_runners_compile_without_syntax_warnings` writes `.pyc` files into `code/src/` (harmless).

### A.5 Matched-comparison observations (not leakage; declare or fix)
- M uses a 3-seed ensemble; B0 uses one seed. M picks its epoch count from one inner fold by weighted loss; B0 selects (model, n_mfcc) by 4-fold inner mean recall. M also trains on Unknown and ineligible patients through the presence head (declared, `evaluation_protocol.md:16`). Together these mean M − B0 differences have several sources. The protocol mentions some but not the seed ensemble asymmetry.
- `b0_audio_only.yaml:10` says `annotation_assisted: true` although `alignment: none`. Nothing reads the key today, but anyone labelling results from configs would mislabel this arm.

---

## PART B — Claims vs evidence

Recomputed from `data/processed/*.csv`, `label_audit.json`, `build_tables_summary.json`, `data_audit_summary.json`, `data/splits/*`, cache manifests, and an independent SHA-256 re-check of all files.

### B.1 Wrong or inconsistent numbers
| # | Where | Claim | Evidence / correct value | Fix |
|---|---|---|---|---|
| 8 | `REPORT.md:27` | "10,433/10,433 files SHA256-verified" | The official SHA256SUMS has **10,434** lines and does not list itself. My re-check: **10,434/10,434 OK**, 0 bad. `data_card.md` (10,434) is correct. The 10,433 figure comes from a bug in `code/src/hm/data/download.py:59-60`, which prints `n-1-bad / n-1` on the assumption that the list contains itself. | Change REPORT to 10,434. In `download.py`, count only lines actually checked. |
| 8b | `progress_log.md` / `data_card.md:Integrity` | "`sha256_check.txt` empty = all OK" | The evidence file is 0 bytes, with no command, count or exit code. It cannot show that the check ran. (My re-check confirms the result anyway.) | Save the command, the count and `EXIT 0`. |
| 9 | `REPORT.md:47`, `decisions.md:46` (D11) | "50 of 120 … annotated at fewer than four spots" | From `Murmur locations`: 1 spot 12, 2 spots 21, 3 spots 16, so **49**. One patient has 5 (all four + Phc), 70 have 4. `data_card.md` lists the correct breakdown, so the documents contradict each other. | Change to 49. |
| 10 | `review_1_response.md:26` (34), `progress_log.md:36` (35), `REPORT.md:11` (37) | test counts | The current run gives 37. The numbers were written at different times, but none is dated. | Date the counts, or say "all N passed at <time>". |
| 13 | `data_card.md:30` | "1 recording has no annotated S1 (centre fallback)" | 1 has no S1, but **5 primary recordings get the MFCC centre fallback** (2 in four-spot: `50782_MV_1`, `50800_MV`). In 4 of them the first S1 is less than 3 s before the end. 4 recordings get an AST chunk shorter than 3 s. | Correct the count. |
| 13b | `data_card.md` "Shorter than 10.24 s (AST chunk): 127" | used to size AST chunking | AST chunks start at the first S1 (median onset 2.3 s, 90th percentile 12.5 s). **512** primary recordings (379 four-spot) have less than 10.24 s left after the first S1. | Add the relevant count. |
| 14 | `REPORT.md:70` | "half the upsampled band is empty" | Audio is band-limited to 20–750 Hz and sampled at 4 kHz. After upsampling to 16 kHz (Nyquist 8 kHz), everything above 2 kHz (75%) is empty, and above 750 Hz (about 90%) carries only filter residue. | Say "≥ 75%". |
| — | `decisions.md:50` (D12) | "1.1 s per chunk (12 threads)" | The 12-thread manifest shows **0.996 s/window**; the 8-thread runs show 1.046 and 1.181 s. The 1.6 h projection fits about 5,985 chunks for all 942 patients at 1.0 s. It does not count the four-spot re-extraction (issue 3). | Minor correction. |
| — | `compliance_review.md:33`, `decisions.md` D1 | quotes README "Get Forms 1, 1A and 1B approved before running experiments" | The current `README.md:49` reads "Get Forms 1, 1A, the research plan and 1B completed and signed …". | Update the quote. |
| — | `decisions.md` | "Newest last" | D2 (02:37) follows D1 (02:40); D12 (03:15) follows D11 (03:20); D13 (03:29) precedes D14 (03:28). D1 says 02:40, but `compliance_review.md:3` dates the determination 02:58. | Fix the order and reconcile the times. |

### B.2 Verified correct (spot-checked against files)
- 942 patients and 872 children (70 groups of 2).
- 3,163 recordings: MV 861, AV 800, PV 766, TV 732, Phc 4. All at 4 kHz.
- 0 invalid recordings and 0 txt/csv mismatches.
- 598 four-spot patients (568 children; 60 of the 598 records have their sibling record also in the cohort).
- Spot coverage 120/162/62. Murmur status 695/179/68 (all) and 465/120/13 (four-spot).
- Per-task four-spot counts in REPORT §4 and the data card table. Formulation B 118–119.
- Most-audible counts TV 50 / PV 47 / MV 14 / AV 9. All 120 are within `Murmur locations`.
- Grading all-public I 104 / II 28 / III 46; four-spot 46 / 27 / 46, so Soft 73.
- Ineligible counts: 13 Unknown, 1 without systolic label, 1 each of Late-systolic, Crescendo, Musical.
- Repeats: 43 recordings across 17 patients. Phc: 4 recordings in 3 patients. Clipping over 1%: 20.
- Durations 5.15 / 21.46 / 22.87 / 64.51 s. Campaign means 28.73 / 19.09 s. Ages and pregnancy as stated.
- Fold seed 76, and every class in every four-spot test fold (test passes).
- Precision table (`precision_analysis_label_counts_only.csv`): 0.63–2.08 points per rarest patient, CI half-widths 4.7–8.5. Quoted correctly in REPORT and method_plan.
- Model size: about 64k trainable parameters for in_dim 768 and d 64, so "50–100 k" is correct.

### B.3 Claims the code or data do not support
- **Issue 4 (major): B1 does not exist.**
  - `method_plan.md:55` describes "Baseline B1 — same frozen embeddings, per-spot logistic probes, same fusion", and it is ranked experiment 8 (`:96`).
  - `method_plan.md:28` claims "our test separates 'joint training is the problem' from 'the representation is the problem'".
  - No B1 code, config or protocol arm exists. `evaluation_protocol.md` §Arms has no B1.
  - Without B1, M vs B0 changes representation, model, multitask training, weighting and seed ensembling all at once.
  - **Fix:** implement B1 (frozen AST recording embeddings → per-spot logistic regression → same fusion, same weighting as M) and add it to the protocol arms. Otherwise remove the claim.
- **Issue 2 (major): the H2 majority baseline is not the declared one.**
  - `evaluation_protocol.md:25` says "the majority class (TV, from training folds only)".
  - `run_location_analysis.py:46` passes all 942 patients to `majority_per_fold` (`location_baselines.py:18`). In the all-942 set PV (62) outnumbers TV (56).
  - Recomputed: the code predicts **PV in folds 0–3 and TV in fold 4**.
  - Even restricted to four-spot training labels, the majority is TV/PV/PV/TV/TV per fold, so "TV" is not a fixed fact.
  - **Fix:** use the four-spot, `most_audible_recorded` training patients of each fold (the population the model trains on), and change the protocol text to "the per-fold training majority".
- **Issue 11 (minor): "an independent code review with all findings fixed"** (`REPORT.md:11`). Not true:
  - S1 is partly done.
  - S5 has no code.
  - A11 has no runner `main()` tests, and one tautological test remains.
  - A4's mapping exists but cannot be evaluated (issue 1).
  - **Fix:** say "all blocking findings fixed; open items listed in review_1_response".
- **Issue 7 (minor–major): the grade I/VI confound is understated.**
  - `data_card.md:84` says grade I/VI "partly encodes 'not heard at all locations'". `method_plan.md:43` says the confound is "less relevant in the four-spot cohort".
  - Recomputed for four-spot Present patients (grade × number of heard spots):
    - I/VI: 12 / 20 / 14 / 0 at 1 / 2 / 3 / 4 spots.
    - II/VI: 2 at 3 spots, 25 at 4.
    - III/VI: 45 at 4, 1 at 5.
  - So **all 46 I/VI patients were heard at ≤ 3 spots, and 46 of the 49 patients heard at ≤ 3 spots are I/VI.** In this cohort "heard at fewer spots" is close to a definition of grade I.
  - **Consequences:**
    - B0-heard's training targets carry grade information through spot-level Normal relabelling (training only, so not leakage).
    - Any analysis of attention or location against "where the murmur was heard" is confounded with loudness.
    - A spot-count or energy-spread feature could predict Soft well for a trivial reason.
  - **Fix:** state this exactly in the data card and the limitations, and interpret B0-heard and the location analysis with it in mind.
- **Issue 15 (minor): undeclared arms.** `b0_audio_only` and `m_audio_only` appear in D14 and in REPORT §10 (next experiment 3), but not in the `evaluation_protocol.md` Arms table or `method_plan.md`. `next_actions.md` §2 has no commands for them. Declare them before any FULL run.
- **Issue 12 (minor): stale method plan.**
  - `method_plan.md:71` says "First: frozen M2D", which contradicts D9 and REPORT (M2D rejected).
  - `:59` says "one embedding per 3 s window", which contradicts D12 and the code (10.24 s chunks, at most 2).
  - `:9` says "PHANet" and `:10` says "PAHNet". The notes explain that the PDF uses PAHNet. Use one name.
  - `:66` (approximately) says "uncertainty weighting" is an optional ablation, but it is not implemented.
- `compliance_review.md:42`: "only the `--max-patients` limits change". The runners actually switch on `--full-mode --i-confirm-isef-forms-signed`.
- `next_actions.md:51` still lists "PHANet full text: check …" as open, but D13 and the addendum resolved it.
- `progress_log.md:36`: "Smoke tests … for all configs". At that time (~03:25) no B0 config had a completed smoke run.
  - The only B0 run then, `20261117-032509_b0_late_fusion_prep-smoke`, was committed with an **empty** `log.txt` and later deleted from the working tree.
  - B0 smoke runs completed only after 03:36, during this review.
  - The statement was premature; it is now true for `b0_late_fusion`. Re-check the others when the concurrent runs finish.
- `student_guide.md:17`: "most papers on CirCor do not mention it". The notes support only that Nogueira et al. do not mention grouping and that the official Challenge splits keep each person together. The generalisation has no source. Soften it.

### B.4 Literature claims vs `agents/literature/research_notes/**`
These are consistent with the notes:
- Nogueira numbers: 735 from 1,568 (companion 2608.21499); UMS 85.56–93.81; grading recalls 99.84/90/90 → 93.28; joint CNNs 72.59–80.00; Table 1 counts 625 / 40 / 70; totals 734/731/735/735/734; selection apparently on the reported folds; v1 dated 26 Aug 2026.
- M2D 0.737 vs AST 0.604 W.acc (2504.18004).
- The M2D licence reading.
- ISEF quotes (forms page, exemption 2, 12-month window, AI-use table).
- CinC 2027 facts: Auckland 19–22 Sept, 300-word abstract with results, 2026 fees 870/1,020/450/435, presentation requirement.

One overstatement:
- REPORT and the addendum say PAHNet "reads the prediction from a weakly supervised **site-weight** branch".
- The notes (`phanet_and_citing_check.md` §1(b)) say the paper does **not** state how the most-audible prediction is derived (argmax of Ws, site logits, or their product). That it comes from the site branch is verified; that it comes from the "site weights" specifically is inference.
- Say "site branch".

---

## PART C — Preparation-mode compliance

- **No performance metrics found:**
  - `results/experiments/*/metrics.json` contain only the prep-smoke note.
  - Logs show `chosen=` configurations and `best_epoch`, but no inner-fold scores. `inner_scores` is logged only when `full` (`run_late_fusion.py:101-102`).
  - `results/tables/` holds only label-count tables and a simulation of a *hypothetical* classifier, clearly labelled.
  - The docs quote only the paper's numbers (as context), PAHNet/M2D/AST literature numbers, and the precision simulation.
  - No UMS, recall, F1 or accuracy of a trained model on real data appears in `results/experiments/`, `results/` or `docs/`.
- **Smoke prediction files:**
  - `predictions*.csv` (and `predictions_wide.csv` with `presence_true` next to `presence_pred`) exist by design.
  - No metric was computed from them.
  - Two scripts could compute one if misused: `run_compare --allow-smoke` ("tests only") and `run_location_analysis --full-mode` on a smoke run. Neither refuses real smoke runs. Add `mode` guards.
- **Issue 5 (major, needs the student, Adult Sponsor or SRC to decide; not a rule violation I can establish):**
  - `compliance_review.md` allows data audit, fold construction, a precision simulation and smoke tests on 20 real patients.
  - Those smoke tests trained RF, XGBoost and neural models on real CirCor recordings and labels, and produced real out-of-fold predictions.
  - The project's own ISEF note (`isef_cinc_requirements.md`, Q1 interpretation) says: "Before any model training or data analysis begins, the Adult Sponsor should sign Form 1 … and the student and parent should sign 1B". The forms page says forms are signed "before any research takes place".
  - An SRC could therefore count the descriptive data analysis and the smoke training as the start of experimentation. That would bear on the "Actual Start Date" on Form 1A and on whether the forms predate the research.
  - **Fix:** the student and Adult Sponsor should decide this explicitly and record the reasoning. Options:
    - (a) record the first data-contact date (2026-11-17) honestly on Form 1A;
    - (b) switch future smoke tests to synthetic data only;
    - (c) ask the affiliated fair's SRC before relying on the "preparation" distinction.

---

## Separation of verified issues and suspicions

**Verified (reproduced or recomputed):** issues 1, 2, 3 (code trace plus cache-key inspection), 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, and the Part C metric search.

**Suspicions or interpretations (not demonstrated):**
- Issue 5 (ISEF timing interpretation).
- Whether the M − B0 attribution is confounded by the seed ensemble and selection asymmetries (A.5). This is a design concern; the size of the effect is unknown.
- Whether short (< 3 s) AST chunks for 4 recordings, and S1-start truncation for 512 recordings, measurably hurt M. Not tested.
- XGB determinism across `n_jobs` values is assumed from library behaviour; the parallel-equality test covers RF only.
