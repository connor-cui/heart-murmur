# Decisions

Each entry: date-time, decision, reason, alternatives considered. Newest last.

### D1 — 2026-11-17 02:40 — Execution mode: PREPARATION MODE
- **Decision:** run in preparation mode. No scored experimental comparisons, no research performance metrics. Code may be smoke-tested on ≤20 patients only to verify that it runs.
- **Reason:** nothing in the project folder documents completed/signed ISEF Forms 1, 1A (+ research plan) and 1B, or local SRC review. The project's own README says "Get Forms 1, 1A and 1B approved before running experiments", and `docs/run_prompt.md` itself says to use prep-only if those forms are not yet signed. A setting written in a file cannot establish that signatures exist. Details and rule citations: `docs/compliance_review.md`.
- **How to switch to FULL MODE:** the student records in `docs/compliance_review.md` the dates Forms 1, 1A, research plan and 1B were completed/signed (and any SRC approval the affiliated fair requires), then reruns the commands in `docs/next_actions.md`.

### D2 — 2026-11-17 02:37 — Python 3.12 venv via uv, CPU-only PyTorch
- Default Python is 3.14; 3.12 chosen for the widest wheel support (torch, xgboost, librosa). No CUDA GPU exists, so the CPU wheel index was used.

### D3 — 2026-11-17 02:38 — Dataset stored as downloaded zip + untouched extraction
- `data/raw/circor-1.0.3.zip` and `data/raw/extracted/...` are never modified. Every file was verified against PhysioNet's official SHA256SUMS. `data/` is git-ignored.

### D4 — 2026-11-17 02:41 — Missing labels stay missing
- Patient tables keep CirCor's missing attribute values as empty. They are never converted to "normal". Task eligibility is computed explicitly per task (see `code/src/hm/data/labels.py`).

### D5 — 2026-11-17 ~02:55 — Cohort: public four-spot cohort (598), paper's 735 not reproducible
- arXiv 2608.21499 (checked directly) says the 735 came "From the total of 1,568 patients in the dataset", which includes non-public PhysioNet 2022 validation/test patients. Public v1.0.3 has 942 patients, and 598 of them have all four spots.
- The primary cohort is the 598. The paper's numbers are context only, never a matched comparison.

### D6 — 2026-11-17 ~02:56 — Group splits by child, not by record
- 140 public records carry an `Additional ID` naming another public record of the same child (2014 and 2015 campaigns). Folds group on `group_id` (union of the two IDs): 872 groups overall, 568 in the four-spot cohort.

### D7 — 2026-11-17 ~03:00 — Nominal-task fusion rule declared before any result
- The paper gives no severity order for timing, shape, pitch or quality. Primary rule: Normal only if all spots predict Normal; otherwise the murmur class with the highest mean probability among murmur-predicting spots. Sensitivity rule: argmax of the mean probability. Both are saved in predictions.csv.

### D8 — 2026-11-17 ~03:00 — Model selection moved into inner folds
- The paper appears to choose model and n_mfcc on the reported folds. We choose RF vs XGB and n_mfcc ∈ {2,3,4,6} by inner 4-fold CV inside each outer training set. This makes the reproduction more conservative than the paper.

### D9 — 2026-11-17 ~03:05 — Encoder: AST (BSD-3) first; M2D rejected
- M2D had the best published frozen CirCor result, but its LICENSE.pdf (text extracted locally) is an NTT "SOFTWARE LICENSE AGREEMENT FOR EVALUATION". It allows only internal non-commercial use "for testing, analyzing, and evaluating the methods or mechanisms as shown in the research paper", and it is accepted by use. The assistant will not accept a licence agreement for the student, and the terms likely do not cover a new research project.
- Chosen instead: AST `MIT/ast-finetuned-audioset-10-10-0.4593` (BSD-3, via `transformers`, not gated). Published frozen CirCor presence evidence: W.acc 0.604 vs M2D 0.737 (arXiv 2504.18004), so AST is the weaker but clean option.
- Planned comparator: PANNs CNN14 at 8 kHz (CC-BY-4.0).
- The student may revisit M2D after reading its licence with their Adult Sponsor.

### D10 — 2026-11-17 03:20 — Fixes from independent review 1 (all verified in code)
See `agents/reviews/review_1_response.md`. Protocol-relevant changes:
- **Two baseline arms:** B0 (the paper's rule, unweighted) and B0-cw (class-weighted, the same weighting as M). The unified model is compared with both, so a gain cannot come only from class weighting.
- **Unified model refit:** inner early stopping picks the epoch count, then the model is retrained on all outer-training patients.
- **Bootstrap unit is the child** (group_id).
- **Single-task ablation** has no presence or location heads.

### D11 — 2026-11-17 03:20 — Training-label variant "heard_at_spot"
- In the four-spot cohort, 49 of 120 murmur patients have the murmur annotated at fewer than four spots. B0-heard trains each spot model with Normal targets at spots where the murmur was not heard (CirCor `Murmur locations`).
- This is a training-target change only: inputs and the evaluation labels are unchanged. It is reported as a separate, labelled variant and is not the paper reproduction.

### D12 — 2026-11-17 03:15 — AST windows: 10.24 s chunks instead of 3 s windows
- AST pads every input to 10.24 s, so a 3 s window costs a full pass. Smoke timing was 1.0–1.2 s per chunk across three smoke caches (12 threads), which projects to about 1.6 h for the full dataset with ≤2 chunks per recording. Chunks start at the first annotated S1.

### D13 — 2026-11-17 03:29 — Novelty revision: most-audible location is not new
- A verification subagent found that PAHNet (MICCAI 2026) evaluates most-audible-site prediction on CirCor from a weakly supervised site-attention branch, for murmur presence only. The coordinator confirmed this from the PDF text ("most audible auscultation site prediction" is one of four tasks in its Table 2).
- H2 is reframed: a supervised location head vs the attention readout vs baselines, inside an attribute-characterization model. PAHNet is cited as prior work. "First to predict the most-audible location" must never be claimed.

### D14 — 2026-11-17 03:28 — Annotation-free variants added
- `alignment: none` (configs `b0_audio_only`, `m_audio_only`) uses no expert S1 segmentation. It lets the student report how much the annotation-assisted setup inflates results, and whether the system could run on new recordings.
Note: entries are numbered in the order they were written; their timestamps are not strictly increasing because some were written after the event. Times marked ~ in decisions.md before D10 were estimated within a few minutes of the logged clock checks.

### D15 — 2026-11-17 03:34 — Second encoder (PANNs CNN14-8k) deferred *(superseded by D17)*
- `pip install panns-inference` was tried and then uninstalled. On import it tries to fetch files with `wget` into the user's home folder (`~/panns_data`), outside the project. That is not allowed here, and `wget` is missing anyway. The import created an empty `~/panns_data` folder (03:32); it was removed with `rmdir` (empty-only). Nothing else was written outside the project.
- A clean route for later: vendor the MIT-licensed `Cnn14_8k` class from the PANNs repo into `code/src/hm/features/`, and download the CC-BY-4.0 checkpoint from Zenodo 3987831 into `data/external/models_cache/`. This is only worth doing after H1 has been run with AST.

## Work block 2 (resumed 2026-11-17 09:36 EST after the user's instruction "skip my decisions for now and work"; the user then chose "Prep work only")

### D16 — 09:40 — Synthetic workspace for smoke tests and a positive control
- Following review 2's compliance point, future smoke tests should not touch real patients. `hm.data.synthetic` writes a CirCor-format dataset with a planted, learnable signal. `HM_WORKSPACE` + `HM_DATASET_VERSION=synthetic-v1` point every pipeline step at it, and `utils.py` refuses to mix synthetic and real paths.
- On synthetic data the runners run the complete path, metrics included (mode `synthetic`). This exercises code paths the ≤ 20-patient smoke tests never reached: metrics, bootstrap, comparison, location analysis.
- **Synthetic metrics only show that the code runs and can learn an obvious planted signal. They are never research results and never appear in REPORT tables.**

### D17 — 09:50 — Second encoder: PANNs CNN14-8k, verified bit-exact
- Re-implemented the CNN14 architecture in `code/src/hm/features/panns_cnn14.py`. Weights come from Zenodo 10.5281/zenodo.3987831 (CC-BY-4.0; md5 matches the Zenodo record), loaded with `strict=True` and a minimal `weights_only` allowlist (numpy array types only).
- First version had a bug: an extra 1-D pooling step that belongs to the decision-level PANNs variant. It was caught by comparing against the authors' own `models.Cnn14`, installed temporarily and imported without its package `__init__`, so nothing was written outside the project. After the fix, the difference was exactly 0.0 on three inputs. A fixture from the reference implementation now guards this (`code/tests/test_panns_cnn14.py`), and the reference package was uninstalled again.
- Config `m_cnn14_8k.yaml` is ablation 4 (encoder choice).

### D18 — 09:45 — Automatic S1 detector (`alignment: auto`)
- `hm.features.segmentation`: band-pass envelope, autocorrelation heart period, peak picking, and S1/S2 parity from the expected systole length, with a spectral tie-break.
- On synthetic recordings (after the review-3 fix to local parity): F1 = 1.0 at 75–170 bpm without a murmur, ≥ 0.95 with medium-pitched murmurs, and robust to one missed heart sound. **Low-pitched murmurs degrade it** (moderate ≈ 0.6–0.8, loud ≈ 0.1–0.2); these are kept as `xfail` tests rather than tuned away, since tuning a detector to my own synthetic generator would be circular. *Corrected 12:35: the first version of this entry overstated coverage (review 3).*
- Its agreement with the expert segmentation on real CirCor is **not measured**, since that is data analysis and needs FULL mode: `python -m hm.run_segmentation_check`.
- Configs `b0_auto_s1.yaml` and `m_auto_s1.yaml` give a fully automatic system.

### D19 — 2026-11-17 12:35 — Review 3: synthetic data had escaped the project; guards and fixes
- My first synthetic runs wrote to `D:\d\Connor's_Drive\heart-murmur\data\interim\synthetic_ws`, outside the project. A Git-Bash `/d/...` path became `D:\d\...` in Windows Python. The runs were stopped and the root cause fixed. The removal of `D:\d` (synthetic files only) was blocked by Claude Code's drive-root safety check and is left to the user.
- Synthetic mode now validates the data, not just the env var; the generator refuses real-data folders; and the negative control was added. Details: `agents/reviews/review_3_response.md`.

## Work block 3 (resumed 2026-11-17 15:31 EST; user: "continue … and do a critiquing and refinement round")

### D20 — 15:40 — Unified model: per-feature input standardisation fitted on training patients
- **Trigger:** the synthetic positive control (before any real result). `m_cnn14_8k` was near chance on every attribute, while AST arms learned the planted signal.
- **Diagnosis (synthetic data only):**
  - The CNN14 embeddings carry signal: a standardised linear probe separates murmur from no murmur at recording level with 0.77 accuracy (AST 0.83).
  - They are sparse (70% zeros) with tiny variance.
  - Rescaling did not help, because the model's per-vector LayerNorm is scale-invariant.
  - Per-feature z-scoring with training-fold statistics raised CNN14 pitch UMS from 0.37 to 0.60 and shape from 0.29 to 0.44, and kept AST's pitch and shape (1.00, 0.97).
  - *Correction 15:44 (critique round 1):* "left AST unchanged" was wrong. In the full synthetic arm, AST's timing rose from 0.673 to 0.763 and quality from 0.860 to 0.950 (`results/run_logs/setup/synthetic_e2e/*.log`, before vs after). The change helps both encoders on synthetic data.
- **Decision:** `input_norm: zscore` is the default for all `m_*` configs. `zscore_inputs()` uses only the recorded spots of the patients the model is trained on: the inner-training set, then all outer-training patients for the refit. Missing spots stay 0. Leakage test: `test_input_zscore_uses_only_fit_patients`.
- **Not claimed:** CNN14 stays weaker than AST on the synthetic signal. One plausible reason is that its clip-level max+mean pooling over 10 s dilutes short systolic events. This is a hypothesis about the encoder, not a result; the real comparison is ablation 4 in FULL mode.

### D21 — 15:43 — Evaluation protocol v2 (critique round 1)
- Single **proposed** primary endpoint (student to confirm): the macro-UMS over the four non-grading attributes, M − B0-cw, paired child bootstrap, superiority / non-inferiority (δ = 3, provisional).
- Holm correction for the five per-task H1 tests. Every arm has a role, and only M vs B0-cw is confirmatory.
- Murmur-class UMS on true-Present patients added for every arm.
- Grade confound stated precisely: Loud ⇒ all four spots 46/46, all four ⇒ Loud 46/71, annotation reference rule 0.886.
- Numeric pass criteria for the synthetic positive and negative controls.
- Wording note: from here on, "I/my" in this log means the AI assistant, not the student.

### D22 — 2026-11-17 16:15 — FULL mode authorised by the user for the CS4320 class project
- User (chat): "we're not doing ISEF right now. Just do it for the class project … do all the data that you can find."
- Scored real-data experiments are now run. If the project later goes to ISEF, today (2026-11-17) is its experimentation start date; this was the user's informed choice after the ISEF timing risk was explained.
- The runner flag `--i-confirm-isef-forms-signed` is a historical name; here it records the user's authorisation above, not signed forms.
- Data: all public CirCor v1.0.3 (942 patients; the other 40% of CirCor is not public). Primary cohort: 598 four-spot patients. Secondary: all 942, with missing spots masked.

### D22 — 16:32 — Negative control: flagged effects did not replicate → no evidence of leakage
- First null dataset (seed 0): label-permutation p = 0.003 (B0 quality), 0.005 (M timing), 0.033 (B0 timing).
- The generator cannot carry label information in null mode (code path read). A patient-grouped check on the null features was inconclusive: 8 permutations cannot give p < 0.11. A recording-level check was invalid because it ignored patient grouping.
- **Independent replicate** (`synthetic_null_s1`, seed 1): B0 quality p = 0.87, B0 timing p = 0.89, M timing p = 0.37. Only M shape is marginal (p = 0.036), 1 of 7 tests, which is in line with chance.
- **Conclusion:** the seed-0 flags were not reproducible, so there is no evidence of a systematic leak. Caveat: two strong p-values in one run is unusual. The negative control should be run on more seeds before a publication-grade claim (`next_actions.md`).

### D23 — 16:20 — Dataset registry; user-authorised FULL mode (class project)
- `code/configs/datasets.yaml` + `HM_DATASET=<name>` replace the env-var pair (legacy still accepted). Each dataset has its own workspace and a unique version, which keys the caches. Real datasets other than the project root are refused until deliberately added. Tests: `code/tests/test_workspace_guards.py`.
- The user authorised real-data experiments for a class project (`compliance_review.md`, top). Runners accept `--user-authorized`, and the manifest records the authorisation and dataset name.

### D24 — 17:06 — Declared before any real model result: encoder-input filtering arm
- Research refresh (segmentation_and_encoders.md): the 20–750 Hz band-pass applied before the frozen encoders leaves about 70% of their input mel bands empty (CNN14-8k: 19 of 64 bands centred ≤ 750 Hz; AST ≈ 36 of 128). CNN14's filterbank is also zero below 62.5 Hz.
- The running FULL run keeps the declared setting (band-pass), so the primary endpoint is unchanged and pre-registered.
- **Added now, before any real M result exists:** an explanatory arm, M-unfiltered (encoder input high-passed at 20 Hz only), to run after the main run. Interpretation is fixed in advance: it is explanatory, the primary endpoint is not re-chosen from it, and it is reported whichever way it comes out.

### D25 — 17:12 — Protocol amendment A, declared before any real test-fold result was viewed
Source: `agents/literature/reports/Murmur characterization gaps refresh.md` (refinements 1–4 and others). At this time, the only real-data outputs seen were the inner-fold model-selection scores in the B0-cw training log; no outer-test prediction or metric had been opened.
1. **Primary endpoint unchanged** (macro-UMS over timing/shape/pitch/quality, M − B0-cw, paired child bootstrap). δ = 3 stays provisional. If the paired minimum detectable difference from `code/analysis/precision_mdd.py` exceeds 3, a "not shown" verdict is reported as **underpowered for δ = 3**, not as evidence of inferiority.
2. **Holm per-task family is gated on the primary:** it is tested only if the primary verdict is superior or non-inferior. Explanatory and robustness arms get CIs and no p-values.
3. **Grading as loudness:** within the "heard at all four spots" stratum (25 Soft vs 46 Loud), grading counts as tracking loudness only if the lower 95% bound of the Soft/Loud macro-recall exceeds 0.5. The 0.886 annotation reference is always reported alongside.
4. **Negative-control rule replaced:** Holm across the leakage-test family, plus replication on a second null draw. A single CI excluding chance is no longer a failure on its own.
5. **Reporting:**
   - Wilson intervals for per-class recall.
   - Bootstrap CIs are described as conditional on the trained models and this partition.
   - A 3×5 repeated-partition sensitivity check for M vs B0-cw only, run after the main run: two extra fold seeds chosen by the same label-count rule. "Robust" only if the verdict agrees in all three.
   - Calibration (Brier score + 5-bin reliability) for presence and location only.
   - A TRIPOD+AI checklist.
6. **Additional explanatory arms (declared now):** M-unfiltered (D24) and S1-aligned systole/diastole frame pooling for AST and CNN14. Neither can replace the primary comparison.

### D26 — 18:49 — Minimum detectable differences computed (before any real test-fold result was viewed)
- The first MDD run was wrong: its correlated-model construction diluted the intended difference to 0.4·δ, so every MDD came out null. Fixed and sanity-checked: achieved accuracy 0.59 and 0.70 against targets 0.6 and 0.7. Script: `code/analysis/precision_mdd.py`; output: `results/tables/precision_mdd_label_counts_only.json`.
- Assumptions: base recall 0.6, and the two models share 60% of their correct/incorrect outcomes. Power 0.8, paired child bootstrap.
  - **Primary macro endpoint:** MDD ≈ 0.04–0.06 (power 0.37 at 0.03, 0.70 at 0.04, 0.97 at 0.06).
  - **Single tasks:** grading and quality 0.08; timing, shape and pitch 0.10.
  - **Location accuracy (n = 120):** 95% CI half-width ≈ ±0.088.
- **Consequence (applying D25 rule 1):** δ = 3 is below the detectable range. A "not shown" primary verdict will be reported as *underpowered for δ = 3*, and per-task differences under about 8–10 points are not interpretable.
- **Student option:** revise δ to 5 before viewing results; it would be logged as a further pre-results amendment. This AI does not change δ unilaterally.

### D27 — 2026-11-18 ~10:00 — Why M-CNN14 is weak: encoder–input mismatch, not a pipeline bug (post-hoc diagnosis)
Triggered by M-CNN14's real-data result (primary macro 0.357; even Normal recall only 0.57–0.71, where every other arm is ≈ 0.9). Checks, all with scripts in the session scratchpad (diagnostic only, no outer-test data used except where stated):
1. **Embeddings** (`data/interim/emb/emb_28c96780d7e01e2a.npz`): no NaNs, recording order matches the AST cache, but 68.6% of values are exactly 0, 991 of 2,048 features never vary, median feature SD 2×10⁻⁵ (AST: 0 dead, median SD 0.19).
2. **z-score (D20) blow-up:** features dead in a training fold but active in a test recording reach |z| up to 5×10⁵ (eps 1e-6). This affects only 1–3% of test recordings per fold, so it is real but cannot explain the whole drop.
3. **Signal content (inner folds only):** a logistic presence probe on patient-mean features gives balanced accuracy **0.61 ± 0.03 for CNN14** under three preprocessings (z-score; dropping features active in < 10% of training patients; log1p + z-score), vs **0.81 ± 0.03 for AST**. So normalisation is not the cause: the CNN14 features carry little murmur information.
4. **Input mismatch:** for 12 random real recordings, 34–37 of CNN14's 64 mel bands average below −80 dB (the top bands ≈ −95 dB), while the checkpoint's `bn0` expects about −32 to −39 dB (SD ≈ 19) there. More than half of the encoder's input is far outside what it was trained on. This is the band-pass (D24, known before results) plus CirCor's 4 kHz sampling (nothing above 2 kHz can exist).
- **Conclusion:** no code error found (CNN14 is bit-exact against the reference implementation, D17). M-CNN14 is reported as "CNN14-8k is a poor frozen encoder for 4 kHz band-limited heart sounds *as used here*", not as a general verdict on CNN14. The synthetic positive control passed only because its planted signals are strong.
- **Not done (would be exploratory, declared now):** the D24 M-unfiltered arm (high-pass 20 Hz only) for both encoders, and optionally restricting CNN14 to its populated mel bands. Neither changes the primary endpoint.
- Also noted: AST sees an even larger empty band (≈ 75% of its 16 kHz range) and still works, so robustness to empty bands differs between encoders; this is an observation, not a tested claim.

### D28 — 2026-11-18 ~11:00 — Repeated-partition check (D25 rule 5), set up before any replicate result
- **Why now:** the primary result rests on one partition (seed 76). M − B1 has a lower bound of only +0.012, so a different split or seed could change it (gap G2).
- **Partitions:** the same label-count rule as the primary split (`hm.data.splits`), taking the next two candidate seeds in imbalance order. Rank 1 = seed 6 (imbalance 0.321), rank 2 = seed 45 (0.340); primary rank 0 = seed 76 (0.304). Regenerating rank 0 reproduces `data/splits/` byte for byte. Adjusted Rand index of each replicate vs the primary: 0.001.
- **Code:** `HM_SPLIT_TAG=rep1|rep2` makes every runner read `data/splits_<tag>/`. Run IDs get the suffix `_split-<tag>`, and manifests record `split_tag`. With the variable unset, behaviour is unchanged (tests pass; new guard test). The code hash therefore differs from `b75d398a…` only by this selection logic.
- **Arms:** B0-cw, B1 and M with unchanged configs. Embedding and MFCC caches are reused; they do not depend on folds.
- **Decision rule, fixed now:** each comparison (M − B0-cw primary, M − B1 primary) is computed per partition with the same paired child bootstrap.
  - "Robust" only if the verdict (superior: lower bound > 0) agrees in all three partitions.
  - Otherwise it is reported as partition-dependent, with all three CIs shown.
  - Per-task results are reported descriptively, not re-tested.

### D29 — 2026-11-18 ~22:40 — Methodology change 1: cardiac-cycle-synchronous front end (declared before any result)
Source: `agents/literature/reports/Murmur methodology overhaul options.md` (recommendation 1). The research found the multi-spot back end holds up, but mean-pooled frozen AST discards where the murmur sits in the cardiac cycle. Timing (0.524) and shape (0.534) are the weakest heads. McDonald et al. (CUED, 2022 Challenge murmur winner) and Nogueira (S1-aligned segments beat random ones) support cycle-aligned representations, but no published attribute ablation exists.
- **What is adopted:** per-heartbeat, time-normalised phase bins. Each heartbeat (S1 → systole → S2 → diastole) is cut into S1 3, systole 12, S2 3 and diastole 8 bins. For each bin, log band energy is taken in 8 bands from 25 to 2,000 Hz. The input is the unfiltered 4 kHz recording (high-pass 20 Hz only), not the 20–750 Hz band.
- **What is improved:**
  - Each bin is expressed twice: as absolute dB (recording peak-normalised), and relative to that beat's own S1/S2 energy, a murmur-to-heart-sound ratio that targets grading.
  - The features are summarised across beats by median and IQR. They feed the **existing** multi-spot fusion back end (spot tags, attention, masked multi-task heads), which the research says to keep, instead of a per-beat classifier.
- **Arms** (same configs as M otherwise):
  - **M-cycle:** cycle features only, expert segmentation.
  - **M-cycle+AST:** cycle features concatenated with the existing AST embedding, expert segmentation. This is the candidate replacement.
  - **M-cycle-auto** and **M-cycle+AST-auto:** the same with the automatic S1/S2 detector (`hm.features.segmentation`), with S1 = 100 ms and S2 = 80 ms from their onsets.
  - The expert arms are annotation-assisted exactly as M is: M already uses expert S1 for chunk alignment.
- **Decision rule, fixed now:**
  - The test is M-cycle+AST − M on the primary macro endpoint (timing, shape, pitch, quality), with the paired child bootstrap, on all three partitions (primary, rep1, rep2). It counts as **adopted** only if the lower bound is > 0 in all three partitions.
  - Per-task differences, and timing and shape specifically, are reported with CIs and no p-values.
  - M-cycle alone and the auto arms are explanatory.
  - Synthetic positive control first: every arm must run end to end on the synthetic workspace.
- **D29 result (2026-11-18 23:24), applying the rule exactly as declared: NOT adopted.**
  - Primary-endpoint difference, M-cycle+AST − M: **+0.023 [−0.021, +0.067]** primary, **+0.047 [−0.004, +0.095]** rep1, **+0.024 [−0.027, +0.070]** rep2. All three point estimates are positive, but no lower bound is above 0. The effect is below the paired MDD of ≈ 0.04–0.06 (D26), so this is reported as *not shown / underpowered*, not as no effect.
  - **Shape** gains in every partition: +0.053, +0.012, +0.074; the rep2 CI is +0.001 to +0.149.
  - **Quality** (+0.031, +0.026, +0.011) and **timing** (+0.011, +0.079, +0.038) are positive, with wide CIs.
  - **Pitch** is mixed: −0.003, +0.071, −0.028.
  - Explanatory, primary partition only:
    - **M-cycle** (cycle features alone, no AST, 835-d) scores +0.036 [−0.014, +0.081] against M. Quality is +0.062 [+0.016, +0.109] and shape +0.074 [+0.000, +0.148]; pitch is −0.049.
    - The automatic-segmentation arms are equal to M on the primary endpoint (+0.005) and lose pitch.
  - Sources: `results/tables/cycle_arms/{primary,rep1,rep2}/`.
  - **Status:** M stays the reference model. Cycle features are a documented, consistently positive but unconfirmed improvement, strongest for shape.

### D30 — 2026-11-18 ~23:40 — Methodology change 2: per-spot audibility supervision (declared before any result)
Source: methodology review, recommendation 3. CirCor defines grade I/VI by "not heard … in all auscultation locations" (D29 correction). Elola et al. (JBHI 2023) gained 6.7 UMS from site-level labels plus a patient rule, and PAHNet reads the site out of site-level branches. Recommendation 2 (a from-scratch CNN) was ranked higher-variance and several hours of CPU, so it is deferred until this result is in.
- **What is adopted:** a per-spot binary head on the spot vectors h_s ("murmur audible at this spot").
  - Training targets come from *Murmur locations*: Present → 1 if the spot is listed, else 0; Absent → 0 at all four; Unknown → masked.
  - The loss is masked BCE with pos_weight = negatives/positives in the training entries, and weight 0.5 (same as the location head).
  - The labels are used **only as training targets on training patients**, never as inputs; test patients' labels are never read by the model.
- **What is improved:**
  - (a) Grade is decoded by CirCor's own rule as a declared secondary readout. If the grading head says Normal → Normal; if fewer than 4 spots have p(audible) > 0.5 → Soft; otherwise the grading head's choice between Soft and Loud.
  - (b) The most-audible spot is read as the argmax of p(audible) (secondary, compared with the location head).
- **Arms:**
  - **M-aud** = M + audibility head (AST features; otherwise identical to M). This is the candidate.
  - **M-cycle-aud** = cycle+AST features + audibility head (explanatory, primary partition only).
- **Decision rule, fixed now:**
  - The test is M-aud − M on the primary macro endpoint with the paired child bootstrap. It counts as **adopted** only if the lower bound is > 0 in all three partitions.
  - Secondary readouts (rule-decoded grading vs the grading head; audibility-argmax location vs the location head) are reported with CIs on the primary partition, without p-values.
  - The Soft-vs-Loud stratum test (D25 rule 3) is reported for both grading readouts.
- **D30 result (2026-11-19 00:20), applying the declared rule: NOT adopted. No effect.**
  - Primary endpoint, M-aud − M: **−0.005 [−0.029, +0.018]** primary partition, **+0.022 [−0.006, +0.051]** rep1, **−0.007 [−0.024, +0.009]** rep2 (`results/tables/audibility_arms/`).
  - **Secondary readouts** (primary partition; `results/experiments/20261118-233937_m_aud_full/audibility_readouts.json`, `location_metrics.json`):
    - **Grading:** decoding grade by CirCor's own rule is **worse** than the grading head, −0.042 [−0.086, −0.004] (UMS 0.742 vs 0.784). Within the all-four stratum, Soft/Loud macro recall is 0.650 for the rule vs 0.707 for the head.
    - **Per-spot audibility** is predicted fairly well: AUROC 0.80, balanced accuracy 0.74 over 480 spot entries of murmur patients.
    - **Most-audible spot:** the audibility argmax reaches 0.567 [0.479, 0.653] accuracy, close to the location head (0.600) and far above majority (0.317) and energy (0.383).
  - **Explanatory:** M-cycle-aud − M = +0.021 [−0.025, +0.067]; the audibility head adds nothing on top of the cycle features (D29: +0.023).
  - **Reading:** the extra per-spot supervision is learnable but does not improve the patient-level attribute heads.
  - **Deferred:** recommendation 2 (a from-scratch 4 kHz CNN) remains untested. The review ranked it highest-variance, and Nogueira's CNNs lost to trees on attributes. Estimated several hours of CPU per partition.

### D31 — 2026-11-19 ~00:40 — Methodology change 3: small heart-sound CNN trained from scratch at 4 kHz (declared before any result)
Source: methodology review, recommendation 2. The 2022 Challenge murmur leaders were small log-mel CNNs trained from scratch (HearHeart 0.780, CAU_UMN 0.767), and Elola's 33k-parameter ResNets beat a 312k version. Risk: Nogueira's CNNs lost to trees on attributes.
- **Design (two stages, so the multi-spot back end that held up stays unchanged):**
  1. **Recording-level CNN, trained per outer fold:**
     - Input: log-mel spectrograms of the 4 kHz recording (high-pass 20 Hz; 64 mel bands, 25–2,000 Hz; 64 ms window, 16 ms hop). Training uses random 4 s crops with light SpecAugment (time and frequency masks only; no time-stretch or reversal, which would change timing and shape).
     - Training data: every primary-spot recording of the outer fold's training patients (all cohorts, up to ~754 patients; child-grouped).
     - Per-recording targets:
       - *murmur audible at this spot* (from *Murmur locations*; Absent → 0; Unknown → masked);
       - for audible recordings only, the patient's Formulation-B attribute classes (timing, shape, pitch, quality, grading). This fixes the "copy the patient label to every spot" problem.
     - Losses: class-weighted, with weights from training recordings only. Early stopping is on inner fold 0 of the same outer-training set, and that model is used (no refit, to bound CPU time).
     - Embedding: the penultimate layer averaged over 4 s windows with a 2 s hop, for every recording.
  2. **Back end:** M's configuration with features "cnn" (CNN embedding only) or "cnn+ast". The embeddings for outer fold k come from the CNN trained without fold k's children.
- **Arms:**
  - **M-cnn+AST:** the candidate, run on all three partitions.
  - **M-cnn:** explanatory, primary partition.
- **Decision rule, fixed now:** M-cnn+AST − M on the primary macro endpoint, paired child bootstrap. It counts as **adopted** only if the lower bound is > 0 in all three partitions. M-cnn alone is explanatory (CIs only). Synthetic positive control first.
- **Budget, fixed now:** one CNN seed per fold; at most 30 epochs (patience 5). If one fold's training exceeds 45 min on this CPU, the architecture is shrunk before any real result is seen, and that change is logged.
- **D31 amendment (2026-11-19 ~00:50, before any CNN result; only CPU timings were looked at, no losses or metrics):**
  - The declared 2-D time-frequency CNN measured 1.3 s per batch of 32 (about 1.7 min per epoch), compute-bound, with 4 threads fastest. That would exceed the 45-min-per-fold budget.
  - Halving its channels gained only 10%.
  - **Changed to a 1-D CNN over time with the 64 mel bands as input channels:**
    - channels 64/64/96/128, kernels 5/5/5/3, max-pool 2 between blocks;
    - 0.13 M parameters;
    - 0.32 s per batch, 0.4 min per epoch, about 1 min to embed all recordings.
  - The original budget (30 epochs, patience 5, 2 s embedding hop) is kept. Nothing else changes.
- **D31 result (2026-11-19 01:55), applying the declared rule: NOT adopted. No gain.**
  - Primary endpoint, M-cnn+AST − M: **−0.001 [−0.033, +0.031]** primary, **−0.008 [−0.034, +0.018]** rep1, **−0.024 [−0.057, +0.007]** rep2 (`results/tables/cnn_arms/`).
  - Pitch moved both ways (+0.023, +0.048, −0.039). Grading is slightly lower in all three (−0.028, −0.010, −0.031).
  - **Explanatory, primary partition:** M-cnn (CNN embeddings only, 64-d, 0.13 M-parameter CNN trained from scratch per fold) − M = −0.026 [−0.080, +0.021]. Its primary macro of 0.564 is close to frozen AST (0.590) and above B1 (0.526) and B0-cw (0.456). Grading is lower: −0.077 [−0.129, −0.026].
  - CNN training stopped early: best epoch 3–19, about 1–6 min per fold (cache manifests in `data/interim/cnn/`).
  - **Reading:** a from-scratch CNN learns a representation about as good as frozen AST from about 750 children, but adding it to AST does not help the attribute heads.

### D32 — 2026-11-22 — Clinical-outcome task from CirCor's own Outcome label (declared before any result)
Why: the murmur model describes the sound, but the clinical question is whether the heart is abnormal. CirCor's **Outcome** field (Normal/Abnormal, the expert's overall clinical judgement) is already in the public data, so no new dataset or licence is needed. Four-spot cohort label counts (looked at before this decision; no model output): Abnormal 295 / Normal 303. Among them, 185 of 465 no-murmur patients are Abnormal and 103 of 120 murmur patients are Abnormal. So murmur status alone cannot be a complete triage.
- **Arms:**
  - **M-out** = M + an Outcome head (2 classes) trained jointly with all murmur tasks. Otherwise identical to M (AST features, attention, location head).
  - **Out-only** = the same back end with **only** the Outcome head (no presence, attribute or location heads).
  - **Murmur rule** (no training): Abnormal if M's presence head predicts Present or Unknown, else Normal. This is the "a murmur was heard" triage.
- **Metric:**
  - Outcome UMS (= balanced accuracy over Normal/Abnormal) on all 598 four-spot patients, with Abnormal sensitivity and specificity reported.
  - Patient-level, child-grouped, same folds, paired child bootstrap.
- **Questions and rules, fixed now:**
  1. **Does learning murmur characteristics help predict an abnormal heart?** M-out − Out-only on Outcome UMS. "Helps" only if the lower bound is > 0 in all three partitions.
  2. **Does the model beat murmur-only triage?** M-out − murmur rule on Outcome UMS, with the same rule.
  3. **Side check:** M-out − M on the primary murmur endpoint, CIs only. Is the murmur description harmed?
- Explanatory, not a test: the outcome recall within the no-murmur patients (can sound alone flag abnormal hearts without a murmur?).
- The synthetic data has no Outcome variation (all Normal), so the synthetic run only checks that the code runs end to end. It is not a positive control for this task.
- **D32 result (2026-11-22 21:25), applying the declared rules:**
  - Sources: `results/tables/outcome_arms/{primary,rep1,rep2}/`. The primary-partition m_out run first failed on a transient Windows DLL lock (`c10.dll` in use) and was rerun unchanged; attempt-1 logs are kept as `results/run_logs/outcome_arms/*_attempt1.log`.
  - **Q1, does learning murmur characteristics help predict Outcome? Not shown.** M-out − Out-only on Outcome UMS: −0.009 [−0.041, +0.021], +0.031 [+0.000, +0.064], +0.030 [−0.003, +0.064]. The last two point estimates are positive, but the lower bound is not above 0 in all three partitions.
  - **Q2, does the model beat "murmur heard → abnormal"? No.**
    - M-out − rule: −0.028 [−0.057, +0.001], −0.020 [−0.050, +0.009], −0.014 [−0.046, +0.017].
    - Out-only − rule: −0.019, −0.051, −0.044; the last two CIs exclude 0, so the outcome-only model is *worse* than the rule.
    - Outcome UMS: rule 0.641–0.642; M-out 0.613–0.628; Out-only 0.591–0.622.
  - **Q3, is the murmur description harmed? No.** M-out − M on the murmur primary endpoint: −0.004, +0.006, +0.005, all CIs including 0.
  - **Explanatory:** among the 185 abnormal-outcome children without a murmur, M-out flags 13.5–21.1% and Out-only 19.5–24.9%. These children are largely undetectable from these sound representations.
  - **Reading:** with these methods, CirCor's Outcome is predicted no better than by murmur presence alone (balanced accuracy ≈ 0.64). This is consistent with the 2022 Challenge, where the outcome task was much harder than murmur detection.

### D33 — 2026-11-22 — Project layout reorganised (no change to methods or results)
- **Why:** the user asked for code to be kept apart from data and from AI-agent work, so everything is easier to find. The layout follows Wilson et al. 2017 ("Good enough practices in scientific computing": separate `data/`, `src/`, `results/`, `doc/`), Noble 2009 and Cookiecutter Data Science v2, plus a separate `agents/` folder.
- **Moves:**

  | Old | New |
  |---|---|
  | `src/`, `configs/`, `scripts/`, `analysis/`, `tests/`, `notebooks/` | `code/…` |
  | `experiments/<run>` | `results/experiments/<run>` |
  | `experiments/_full`, `_reps`, `_cycle`, `_aud`, `_cnn`, `_out`, `_setup` | `results/run_logs/full_run`, `repeated_partitions`, `cycle_arms`, `audibility_arms`, `cnn_arms`, `outcome_arms`, `setup` |
  | `docs/literature/`, `docs/review/` | `agents/literature/`, `agents/reviews/` |
  | `models_cache/` | `data/external/models_cache/` |
  | synthetic workspaces `…/experiments` | `…/results/experiments` |

- **Code changes, paths only:**
  - `utils.py`: `ROOT` is now `parents[3]` and a `CODE` path is added. The registry, experiments folder and model cache paths are updated. `code_hash` still hashes paths relative to `code/` ("src/hm/…"), so it reflects only content changes.
  - `run_compare` result-folder guard, `check_data.py`, the analysis scripts and the tests updated.
  - Every script now changes to the project root from `code/scripts/`.
  - 417 path references rewritten in docs, scripts, configs and docstrings.
- **Not changed:** files inside `results/experiments/` and `results/run_logs/` are historical records and keep the old paths.
- **Checks:**
  - Tests: 79 passed, 1 xfailed, 1 xpassed.
  - A synthetic M run reproduces the earlier synthetic scores exactly: 0.814 / 1.000 / 0.950 / 0.972 / 0.763.
  - A real M vs B0-cw comparison reproduces the primary difference of +0.134.

### D34 — 2026-11-23 ~00:10 — Course-methods model C: introductory ML methods in place of the pretrained transformer (declared before any C result)
- **Why:** the user asked for the project to rely on introductory machine-learning methods from their course (CS4320) wherever these do not make the results worse, and to be more original. M's back end already uses course methods: z-scoring, an MLP with ReLU, dropout, L2 weight decay, class-weighted cross-entropy and early stopping. The parts that are not course methods are the frozen AST transformer and gated attention. C removes both.
- **Model C:**
  - **Features:** the project's own cycle-synchronous features (D29). Per beat, band energy (8 bands, 25–2,000 Hz) is binned over time-normalised S1, systole, S2 and diastole; each recording is summarised by the median, the IQR and 3 scalars, giving 835 numbers. No pretrained network is involved, and nothing is fitted at this stage.
  - **Multi-spot fusion:** the four spots' vectors are concatenated in AV/PV/TV/MV order, giving 3,340 numbers per child ("early fusion"). This lets a linear model weight a feature differently at each spot.
  - **Pipelines:** each starts with a StandardScaler fitted on the training children of that fit. Any PCA, PLS or LDA projection is also fitted inside the pipeline.
  - **Families and grid** (60 pipelines, `hm.models.course_methods.menu()`):

    | Family | Grid |
    |---|---|
    | L2 logistic regression | C ∈ {0.0003, 0.001, 0.003, 0.01, 0.03, 0.1} |
    | L1 logistic regression | C ∈ {0.01, 0.03, 0.1, 0.3} |
    | PCA → L2 logistic regression | k ∈ {8, 16, 32, 64} × C ∈ {0.01, 0.1, 1} |
    | PLS-DA projection → logistic regression | k ∈ {2, 4, 8, 16} |
    | LDA, equal priors | shrinkage LDA on all features, or PCA k ∈ {16, 32, 64} → LDA |
    | Linear SVM, hinge loss | C ∈ {0.0001, 0.001, 0.01, 0.1} |
    | RBF SVM | C ∈ {0.3, 1, 3, 10}, gamma "scale" |
    | PCA → KNN, distance-weighted | k ∈ {16, 32} × neighbours ∈ {5, 15, 31} |
    | PCA → Gaussian naive Bayes, equal priors | k ∈ {8, 16, 32} |
    | Decision tree | depth ∈ {3, 5, 8} |
    | Random forest, 500 trees | max_features ∈ {sqrt, 0.05} × min leaf ∈ {1, 5} |
    | Gradient boosting (histogram trees, 100 rounds, 15 leaves) | learning rate ∈ {0.05, 0.1} |
    | MLP: one hidden layer of 64 ReLU units, Adam, 200 epochs | L2 alpha ∈ {0.01, 0.1, 1, 10} |

  - **Class imbalance:** families that accept weights use inverse-frequency weights from their own training labels. LDA and naive Bayes use equal class priors (Bayes' rule with a flat prior). KNN uses neither.
  - **Selection (nested, as for B0):** separately for each task and each outer fold, every pipeline is scored by 4-fold inner CV on that fold's training children (inner folds from `inner_folds.csv`). The score is pooled inner out-of-fold macro recall, which is UMS. The best pipeline is refitted on all outer-training children and predicts the outer test fold once; on ties, the earlier menu entry wins.
    - The best pipeline *within each family* is also refitted, so every family gets an honestly nested result from the same run (explanatory).
    - Training-set macro recall is saved next to validation recall, giving the training-vs-validation view.
  - **Most-audible location:** L2 logistic regression over the four spots, C chosen in inner CV by accuracy, trained on outer-training children with a recorded location.
  - Tasks are single-task: one pipeline per attribute, with no shared representation. There is no seed ensemble.
- **Arms:**
  - **C-cycle** (candidate) on all three partitions.
  - Explanatory, primary partition only: **C-ast** (the same pipelines on frozen AST embeddings, which isolates the classifier and fusion from the representation) and **C-cycle-auto** (automatic segmentation, no expert annotation).
- **Adoption rule, fixed now:** C-cycle replaces M as the project's main model only if all three hold:
  - **(a)** C − M on the primary endpoint has a lower 95% bound > −0.03 (δ = 3, the protocol's non-inferiority margin) in all three partitions;
  - **(b)** C − B0-cw has a lower bound > 0 in all three partitions;
  - **(c)** no single task (grading, timing, shape, pitch or quality) has C − M upper bound < 0 in two or more partitions (unadjusted CIs, which is the stricter choice for adoption).

  Otherwise M stays the main model and C is reported as the course-methods comparison, with the gap stated. Location (n = 120) and the D25 grade-stratum test are reported for C but are not part of the rule.
- **Not a test:** the family table, hyperparameter curves, selection counts and fit times are descriptive and carry no adoption consequence.
- **Code:** `code/src/hm/models/course_methods.py`, `code/src/hm/run_course.py`, configs `c_cycle`, `c_ast` and `c_cycle_auto`, `code/scripts/course_arms.sh`, `code/analysis/course_readouts.py`, and the test `code/tests/test_course_methods.py`. The test covers every pipeline, scaler fitting on training rows only, a planted-signal positive control, and a check that scrambling outer-test labels leaves outer-test predictions unchanged.
- **D34 amendment (2026-11-23 ~00:25, before any C result; only CPU timings were looked at, no scores of any kind):**
  - One fit of each pipeline on a real-size inner training set (349 children × 3,340 features) took:
    - about 1 s for most pipelines;
    - about 300 s for gradient boosting on the raw features;
    - about 37 s for L1 logistic regression;
    - 10 to 21 s for each random forest.
  - At that rate, one run needs about 125 inner folds × 880 s, more than a day on this laptop. Three changes, fixed now:
    1. Gradient boosting runs on 64 PCA components (`PCA(64) → HistGradientBoosting`); about 3 s per fit.
    2. L1 logistic regression uses saga with `tol = 1e-2` and `max_iter = 1000`; about 1–2 s per fit.
    3. Random forests use 300 trees instead of 500.
  - The grids and every other setting are unchanged. The timing scripts used random data of the same shape for the amended settings.
- **D34 scope note (2026-11-23 12:30, before any replicate result):** C-ast and C-cycle-auto were dropped on the user's instruction to do only what is necessary. They were explanatory, with no adoption consequence, and each takes about 10 h on this laptop. The paired per-family CIs were also dropped; the family point estimates remain. The adoption rule (a)–(c) is unchanged.
- **D34 result (2026-11-23 18:21, rule applied as declared; `results/tables/course_arms/decision.json`):**
  - **(a) passes.** C − M on the primary endpoint: +0.045 [−0.003, +0.090], +0.042 [−0.012, +0.092], +0.040 [−0.011, +0.091].
  - **(b) passes.** C − B0-cw: +0.179 [+0.144, +0.213], +0.167 [+0.126, +0.208], +0.167 [+0.119, +0.214].
  - **(c) passes.** No task has an upper bound below 0 in any partition. Quality is nearest: upper bounds +0.059, +0.006 and +0.009.
  - **Decision: C-cycle is adopted as the project's main model.** M stays in the report as the reference for the AST, attention and earlier arms.
  - C is non-inferior to M, not shown to be better.
  - The rule did not cover location (C 0.525 vs M 0.592) or the dependence on expert segmentation, which went untested once C-cycle-auto was dropped. Both are reported (REPORT §3, §4, §9).

### D35 — 2026-11-23 ~21:55 — Faster C runs, same results (engineering only, no method change)
- **Why:** the user said a 3-hour run is far too long. On this laptop one C partition took 10.4 h with 4 workers (paging) and 2.9 h with 1 worker.
- **Changes:**
  1. Shrinkage LDA is now `hm.models.course_methods.ShrinkageLDA`. It is the same model as scikit-learn's `LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")`, with the same per-class standardisation and Ledoit-Wolf shrinkage. The pooled covariance is "diagonal + low rank", so it is solved with the Woodbury identity from a matrix of about 360 × 360 instead of 3,340 × 3,340. About 130× faster (0.1 s vs 12.4 s per fit), and it no longer runs out of memory.
  2. The child-level bootstrap (`hm.eval.metrics`) builds its child → rows lookup once instead of on every resample. The random draws are unchanged. Evaluating one run takes 9.5 s instead of 76 s.
  3. `course_arms.sh` defaults to 3 workers.
- **Checks:**
  - On 4 real inner folds, the new LDA agreed with scikit-learn on 1,864 of 1,864 predictions (coefficients equal to about 2 × 10⁻⁶ relative).
  - New test: `test_shrinkage_lda_matches_sklearn_lsqr`.
  - Re-evaluating the saved primary predictions reproduces `metrics.json` byte for byte.
  - A full rerun of the primary partition with the new code (`results/experiments/20261123-210451_c_cycle_speedcheck_full`, 49 min, 3 workers) reproduced every inner score, every selection, the predictions of the selected model and of all 13 families, and every metric exactly.
  - Tests: 146 passed, 1 xfailed, 1 xpassed.
- **Not changed:** menus, grids, folds, seeds and every saved result. The code hash changes to `49d780d39f39c40f` for new runs. Earlier runs keep `9c64625c120bd960`, and the rerun above shows the two give the same output.

### D36 — 2026-11-25 — Completing C's course-methods evidence: two restored controls, a learning curve and a grid-edge check (declared before any of these results)
- **Why:** C is the main model (D34), and three method gaps remain in its own documents:
  - C − M changes features and classifiers at once, and the control that would separate them (C-ast) was dropped (`docs/course_methods.md`, last section).
  - C depends on expert heart-sound segmentation, and the arm that tests this (C-cycle-auto) was dropped (REPORT §9).
  - L2 logistic regression validated best at the strongest penalty in its grid (C = 0.0003), the edge of the grid, so its optimum may lie outside the grid.
  - The project's stated main limit is sample size (REPORT §9, D29–D31). No measurement shows how C's score changes with the number of training children, although the learning curve is a core course diagnostic for bias vs variance.
  
  The D34 scope note dropped the two arms because each took about 10 h. Since D35 one C run takes about 50 min, so they are now cheap.
- **What runs (primary partition only; explanatory; no adoption consequence; C stays the main model whatever happens):**
  1. **C-ast** and **C-cycle-auto**, exactly as declared in D34 (configs `c_ast.yaml`, `c_cycle_auto.yaml`, same menu, folds and seed). Each is compared, with paired child-bootstrap CIs (2,000 resamples), against **C-cycle** (reference) and against **M**.
     - C-ast − C-cycle = the effect of the features with the classifiers held fixed. C-ast − M = the effect of the classifiers and fusion with the features held fixed (both use frozen AST).
     - C-cycle-auto − C-cycle = the cost of replacing expert segmentation with the automatic S1 detector.
     - Reading: a difference is called a gain or loss only if its 95% CI excludes 0; otherwise "not distinguishable".
  2. **Learning curve** (`code/analysis/course_learning_curve.py`). For each task and outer fold, the pipeline C selected for that fold (`selected.csv`, "overall") is refitted on a random 25%, 50% and 75% of that fold's training children (3 draws each, stratified by label so rare classes stay present; draws seeded 0–2) and on 100%. Each fit predicts the untouched outer test fold, and pooled outer-test UMS and training UMS are recorded per fraction.
     - Selection is not redone at smaller sizes: this is the learning curve of the chosen pipeline, which slightly favours the 100% point.
     - Reading: if primary-endpoint UMS still rises from 75% to 100% by more than the spread of the 3 draws, more data is expected to help (variance-limited); if it is flat while training UMS stays far above test UMS, the limit is the features or labels rather than the sample size.
  3. **Grid-edge check** (same script; inner folds only, the outer test folds are never used). L2 logistic regression is scored by the same inner CV at C ∈ {0.00001, 0.00003, 0.0001} next to the declared edge value 0.0003.
     - Reading: if an extended value beats 0.0003 by more than 0.01 pooled inner macro recall on 3 or more of the 5 tasks, the D34 grid is recorded as too narrow for lr_l2, as a limitation. C's menu is not changed after the fact.
- **Code:** `code/scripts/course_arms.sh` (the explanatory step now compares against C-cycle as well as M), `code/analysis/course_learning_curve.py`, test `test_learning_curve_subsample` in `code/tests/test_course_methods.py`. Nothing in `code/src/hm/` changes, so the code hash for C runs stays `49d780d39f39c40f`.
- **D36 result (2026-11-25 15:25, read as declared; primary partition; no adoption consequence):**
  - **C-ast:** −0.080 [−0.126, −0.035] vs C-cycle (a loss); −0.035 [−0.086, +0.014] vs M (not distinguishable). With the features held fixed, the course pipelines match the attention network except on grading (−0.086 [−0.143, −0.029]). C's gain over M comes from the cycle features.
  - **C-cycle-auto:** −0.102 [−0.145, −0.059] vs C-cycle (a loss); −0.057 [−0.103, −0.011] vs M (a loss). C's advantage requires expert segmentation; for fully automatic use M is better. C stays the main model as declared, with this limitation stated (REPORT, Outcome first, §3 and §9).
  - **Learning curve:** primary endpoint 0.545 / 0.589 / 0.613 / 0.635 at 25 / 50 / 75 / 100%. The rise from 75% to 100% (+0.022) exceeds the draw spread (0.010), so the declared reading applies: still rising, more data expected to help (variance-limited). Grading levels off at about 0.81.
  - **Grid edge:** an extended C beats 0.0003 by more than 0.01 on 1 of 5 tasks (timing), so the D34 grid was adequate for lr_l2.
  - **Run note:** the laptop slept from about 01:00 to 10:47 during C-ast, so its stage 1 shows 673 min. Only wall-clock time was affected: the code hash, inputs and seeds are unchanged.

### D37 — 2026-11-25 — The student's own CS4320 code inside model C, and murmur presence the P3 way (declared before any result)
- **Why:** the user asked for their own course methods to be used wherever this does not lower quality. Their class code (`ML_Class_26-27/P3.py`) standardises by hand (ZMUV), trains logistic regression with a hand-written sigmoid and gradient descent with L1 (sign) or L2 (2·l2·w) penalty gradients, puts PCA or LDA in front, compares models by ROC AUC and puts false negatives first; `model.py` folds the standardisation into raw-feature weights. Model C (D34) used scikit-learn for all of this.
- **Implementation (`code/src/hm/models/own_methods.py`, adapted from P3):**
  - `ZMUV` and `h` (sigmoid for 2 classes, its multi-class form softmax for more) as in P3.
  - `OwnLogisticRegression`: class-weighted mean log-loss plus P3's penalty, minimised by P3's gradient-descent loop. Changes needed at 3,340 features: step 1/L with Nesterov momentum and a stopping rule instead of a fixed 0.01 × 10,000 iterations; for L2, descent on the full-rank PCA scores of the training rows (exactly the same model, ~7× cheaper); for L1, a proximal (soft-threshold) step instead of the sign subgradient, which P3's own report noted never gives exact zeros. The penalty is set from scikit-learn's C, so the D34 grids carry over.
  - Checks before results (`code/tests/test_own_methods.py`, synthetic data only): L2 predictions match scikit-learn on ≥ 99% of new points and probabilities to 0.002 (2 and 3 classes, narrow and 400-feature data); ZMUV equals StandardScaler; the L1 objective is never worse than a 50,000-iteration saga run. In fact it is lower: at C = 0.3 saga stalls (objective 36.0 after 300,000 iterations vs 31.92 for the student's method, stable across tolerances). So C's current L1 family (saga, tol 1e-2, D34 amendment) is not fully converged, and the student's code fixes that. The leakage test passes with the student's code. Tests: 191 passed, 1 xfailed, 1 xpassed.
- **Arm C-own** (`code/configs/c_own.yaml`, `implementation: own`): C-cycle with ZMUV in every pipeline and the student's logistic regression in the lr_l2, lr_l1, pca_lr and pls_lr families (26 of 60 pipelines). Everything else is identical: features, menu, grids, folds, seed, selection rule, location model. The default `implementation: sklearn` path is unchanged.
- **Rule, fixed now.** C-own replaces the scikit-learn implementation as the project's main model C only if, on each partition, both hold against C-cycle (paired child bootstrap, 2,000 resamples, unadjusted 95% CIs):
  - **(a)** primary endpoint C-own − C-cycle lower bound > −0.03 (the protocol's δ);
  - **(b)** no task (grading, timing, shape, pitch, quality) has an upper bound < 0.
  
  The primary partition runs first. Only if it passes are rep1 and rep2 run, and adoption needs all three. Otherwise C-cycle stays and C-own is reported as the course-code version with the gap. Prediction agreement and the share of identical selections are reported (`code/analysis/own_rule.py`), not tested. C-own − M is reported for the primary partition.
- **Presence readout, P3's method** (`code/analysis/own_presence_readout.py`; primary partition; explanatory, no adoption consequence):
  - Murmur present vs absent (Unknown left out). ZMUV → the student's sigmoid logistic regression (L2) on C's cycle features. C ∈ {0.0001, 0.0003, 0.001, 0.003, 0.01} chosen per outer fold by pooled inner-fold ROC AUC (ties → stronger penalty).
  - False negatives first, as in P3: the threshold is the highest one whose pooled inner out-of-fold recall is ≥ 0.90, fixed on the training side. Results at P3's default probability 0.5 are reported too.
  - Outer test: ROC curve, AUC with a child-level stratified bootstrap CI, recall, specificity, false negatives and false positives. Paired AUC comparison with M's murmur score (1 − P(Normal) from M's grading head): "better" or "worse" only if the CI of the difference excludes 0. C-cycle's grading operating point (grading ≠ Normal) is shown for reference.
  - P3's `model.py` step: refit on all labelled records with the most-chosen C, fold ZMUV into raw-feature weights (checked to reproduce the scores), and draw the standardised weights as a spot × band × cardiac-phase map. The share of absolute weight in the systole bins is reported against systole's share of bins (12/26); descriptive only.
- **Not used, and why:** the PyTorch MLP with dropout from `MLP_Lab.py`. C's MLP family was never selected (0.568, D34), so a second MLP cannot improve C, and M already uses dropout.
- **Code:** `own_methods.py`, the `impl` switch in `course_methods.py` and `run_course.py`, `code/scripts/own_arms.sh`, `code/analysis/own_rule.py`, `code/analysis/own_presence_readout.py`, tests in `code/tests/test_own_methods.py`. The code hash changes because `course_methods.py` changed; the scikit-learn path is unchanged (all earlier tests pass).

### D38 — 2026-11-27 — Simplification check: one method (PCA → LDA) for every task (declared before the replicate results are read)
- **Why:** the student asked whether C can use fewer methods without losing quality, and asked that the current C be kept and the simpler version be tested separately. C chooses among 13 families (60 pipelines) for every task and outer fold, which is hard to explain and defend.
- **What is already known, and why the candidate is LDA:** on the primary partition (read in D34), the LDA family alone scored 0.635 on the primary endpoint, the same as C (0.635). In all 25 task × fold choices of that family, its inner CV picked PCA (k = 16, 32 or 64) followed by ordinary LDA; shrinkage LDA on all features was never picked. LDA was therefore chosen *after* seeing primary-partition test results, so the primary comparison favours it. The rep1 and rep2 LDA-family results have not been read and are the fairer check. They use the same children with different folds, so they test sensitivity to the split, not new children.
- **Candidate C-lda:** the LDA-family result already saved inside each C-cycle run (`families/lda` in the primary, rep1 and rep2 runs). It is honestly nested: within each outer fold, inner CV chooses among the 4 LDA configurations only. No model is refitted.
- **Rule, fixed now.** C-lda is reported as the simplified version of C only if, on each of the three partitions, against C-cycle (paired child bootstrap, 2,000 resamples, unadjusted 95% CIs):
  - **(a)** primary endpoint C-lda − C-cycle lower bound > −0.03 (the protocol's δ);
  - **(b)** no task (grading, timing, shape, pitch, quality) has an upper bound < 0.

  C-cycle stays the main model either way; this decides only whether the simpler version may be presented as equivalent. If it fails, C-lda is reported as explanatory, with the gap.
- **Code:** `code/analysis/simplified_lda.py` (reads saved predictions; uses `hm.run_compare`), outputs in `results/tables/simplified_lda/`. Nothing in `code/src/hm/` changes.
- **Correction to D37:** "C's MLP family was never selected" is wrong. `selection.csv` shows MLP chosen in 2 of 90 task × fold choices (timing on the primary partition, quality on rep1). This does not change D37's reasoning or rule.
- **D38 result (2026-11-27, read as declared; `results/tables/simplified_lda/rule.json`):** C-lda − C-cycle on the primary endpoint is −0.000 [−0.034, +0.034] (primary), −0.000 [−0.035, +0.036] (rep1) and +0.009 [−0.029, +0.045] (rep2). No task has an upper bound below 0 in any partition. Rule (a) fails on the primary and rep1 partitions by 0.004 and 0.005, so **C-lda is not presented as equivalent**; it is reported as explanatory, and C-cycle stays the only presented model.
  - Reading: the one-method version scores the same on average (the two agree on about 90% of predictions), but with about 570 children the 95% interval of a difference is about ±0.035 wide, slightly wider than δ = 0.03, so equivalence cannot be shown. This is a sample-size limit of the test rather than evidence that C-lda is worse.

### D37 withdrawn — 2026-11-28
- The student chose to keep model C (scikit-learn) and drop D37. Four launches of the C-own run (2026-11-25 to 2026-11-27) all stopped during stage 1 with no results: laptop sleep and hibernation, then twice the whole process tree stopped with no error message (the last at 2026-11-28 00:19, while the laptop was awake). No D37 result exists, so nothing is reported for C-own. Folders are kept as `results/experiments/*_c_own_full_failed_*`, logs as `results/run_logs/own_arms/*_attempt1..4*`. The code (`own_methods.py`, the `impl` switch) stays, unused by any presented result.

### D39 — 2026-11-28 — A smaller C with only methods that each have a clear reason to be there (declared before its results are computed)
- **Why:** the student is worried that choosing among 13 families (60 pipelines) looks like luck, and wants every method in the model to make sense for this data. Nested CV already keeps the choice out of the test children, so C's 0.635 is an honest score for "the procedure that picks among 60". The worry here is about explaining and defending the menu, not about leakage.
- **Candidate C-simple:** the same as C (features, folds, grids, seed, inner CV, tie rule), with the menu cut to 4 families, 18 pipelines. Each family answers one property of this data (each child is 3,340 numbers, only about 400 children, neighbouring bins repeat each other, rare classes):
  - `lr_l2`, logistic regression with an L2 penalty: the plain baseline. Every bin gets a weight; the penalty keeps weights small because there are far more features than children.
  - `lr_l1`, logistic regression with an L1 penalty: a murmur may show up in only a few bins (timing is about which systole bins are loud), so most weights are set to 0.
  - `pls_lr`, PLS-DA then logistic regression: neighbouring bins repeat each other, so compress them into a few directions chosen to line up with the labels.
  - `lda` (PCA then LDA): compress with PCA, then treat each class as a cloud around its own centre and pick the nearest centre, allowing for the spread.
- **Dropped, and why:** PCA → logistic regression (the same compression as PCA → LDA with a different last step); linear SVM (the same kind of straight-line boundary as L2 logistic regression); RBF SVM, KNN, tree, random forest, gradient boosting and MLP (flexible models need more children: the D36 learning curve shows a high-variance model at full size); naive Bayes (assumes features are independent, which neighbouring bins are not).
- **Not blind:** per-family scores (D34) and selection counts on all three partitions (D38) are already known, and the four kept families include the ones C picks most. The reasons above come from the shape of the data, but the choice cannot be called independent of the results. D38 also showed PCA → LDA alone is within about 0.005 of passing, so C-simple, which contains it, is likely to pass.
- **Built from saved results, no refitting:** in each task × outer fold, C-simple picks the kept family whose best configuration has the highest pooled inner-CV score (ties to the earlier menu entry, as in C), and uses that family's saved test predictions (`families/<family>/predictions.csv`, which C refits for every family). Check before reading results: running the same code with all 13 families must reproduce C's `predictions.csv` exactly.
- **Rule, fixed now.** Against C-cycle on each of the three partitions (paired child bootstrap, 2,000 resamples, unadjusted 95% CIs):
  - **(a)** primary-endpoint C-simple − C-cycle lower bound > −0.03;
  - **(b)** no task (grading, timing, shape, pitch, quality) has an upper bound < 0.
  
  If it passes on all three, C-simple becomes the presented main model (same quality, a menu that can be explained), and the 13-family C is kept and reported as the reference it was chosen against. Otherwise C stays the main model and C-simple is reported as explanatory, with the gap.
- **Code:** `code/analysis/simple_c.py`; outputs in `results/experiments/simple_c/<partition>/` and `results/tables/simple_c/`. Nothing in `code/src/hm/` changes.
- **D39 result (2026-11-28, read as declared; `results/tables/simple_c/rule.json`):** the rebuild check passed on all three partitions (all 13 families reproduce C's `predictions.csv` exactly). C-simple − C-cycle on the primary endpoint: +0.009 [−0.015, +0.034] (primary), +0.003 [−0.012, +0.018] (rep1), −0.002 [−0.027, +0.027] (rep2). No task has an upper bound below 0 in any partition. **C-simple passes on all three and becomes the presented main model**; the 13-family C-cycle is kept as the reference.
  - Main score (primary / rep1 / rep2): C-simple 0.644 / 0.633 / 0.637, C-cycle 0.635 / 0.631 / 0.638. Predictions agree 94.6% / 98.0% / 95.1%. Pitch is identical in every partition (C already chose a kept family every time).
  - Against M (same bootstrap): +0.054 [+0.004, +0.103], +0.044 [−0.011, +0.096], +0.039 [−0.016, +0.090]. The primary lower bound is above 0, but the replicates' are not, and the family choice was not blind, so C-simple is reported as non-inferior to M, not better.
  - Families chosen (primary, of 5 outer folds): grading PLS-DA 3, L1 1, L2 1; timing L1 3, LDA 2; shape L1 4, LDA 1; pitch PLS-DA 5; quality LDA 3, L1 2. L2 logistic regression is rarely picked (3 of 75 task × fold choices over the three partitions), but it is kept as the plain baseline the other three are measured against.

### D40 — 2026-11-28 — Code folder reorganised for readability (engineering only, no method or result change)
- **Why:** the student could not tell from the file names which file was which, and asked for clearer names, only the methods that were tried, and non-method code in its own folder.
- **What changed:** the package `hm` is now `heart_murmur`, split into `methods/` (features and models), `run/` (train-and-test programs and comparisons) and `support/` (data, labels, folds, scoring, paths). Files were renamed to say what they are, settings files were grouped into `configs/model_c/`, `configs/model_m/` and `configs/baselines/`, and scripts into `scripts/checks/`, `data/`, `helpers/` and `past_runs/`. The full old → new table is in `code/README.md`. Older entries in this file keep the old names, as they were written.
- **Moved to `code/archive/` (kept, not deleted), because they never produced a result:** the D37 student's-own-code files (`own_methods.py`, its test, readout, rule, run script and `c_own.yaml`), and the two settings files for an all-patients cohort that was never run. `impl="own"` in model C now stops with an error that points to the archive.
- **Checks:** all tests pass on the new layout, and the synthetic end-to-end run (planted murmur must beat chance, no murmur must not) was rerun from scratch. Settings files kept their names, because each name is also its results folder's name. `code_hash` changes because the file paths changed; the code that runs does not.

### D41 — 2026-11-29 — Model C-simple as one plain file (engineering only, same results)
- **Why:** the student asked for the presented model in one file, written like the CS4320 class code (P3), with every main method labelled as the student's ("Connor's") or added by Claude ("Claude").
- **What:** `code/model_c_simple/model_c_simple.py` loads the recordings, expert heartbeat marks, labels and folds; makes the heartbeat-cycle features; runs nested cross-validation over the 4 D39 families; checks itself against the saved results; and runs the D39 comparison with the full C. Class weights are written out by hand (`balanced_weights`), equal to `class_weight="balanced"`. Logistic regression stays scikit-learn's, not the student's P3 gradient descent, so the saved results are unchanged. Shrinkage LDA on all 3,340 features is left out of the menu because inner CV never chose it, so the choices are unchanged.
- **Checks (primary partition, 2026-11-29):** features rebuilt from the audio are identical to the saved cache; 2,917 of 2,917 predictions are identical to the saved C-simple; C-simple − C = +0.009 [−0.015, +0.034], the same as D39. Each simplification (hand-written weights, default PCA solver, `tp / (tp + fn)` recall) was also checked bit-for-bit on its own.

### D42 — 2026-12-02 — Diagnosing the methods that failed, and two fixes (declared before any fix result)
- **Why:** the student asked for many metrics on every method that failed (ROC, AUC, precision, recall, accuracy, weighted recall and more), research into which metrics show what is going wrong, then the fixes those metrics point to.
- **Not blind, and post hoc:** every failed arm's test-fold results are already known, and the fixes below were chosen after reading them. Whatever they show is explanatory and optimistic; it is not a pre-declared test like D29–D39.
- **Diagnostics (no new model):** `code/analysis/diagnostic_metrics.py` reads every saved run on the primary partition and reports, per method and task: accuracy, per-class precision / recall / F1, macro and weighted averages (weighted recall equals accuracy, so it is shown only to make that point), balanced accuracy (= macro recall), MCC, Cohen's kappa (quadratic-weighted for grading), confusion matrices, predicted vs true class counts, murmur errors split into "missed the murmur" vs "found it, wrong type", detection of soft vs loud murmurs, false alarms, per-fold spread, and the train / inner-validation / outer-test gap for C-type runs. ROC AUC, PR AUC (average precision), Brier score and log loss are computed where probabilities were saved (B0, B1). Research notes: `agents/literature/research_notes/Diagnostic metrics for murmur classifiers/`.
- **What the label metrics already show (read before this entry):** (1) every automatic-heartbeat arm is worse, and the old rule-based finder matches the experts' S1 only 60% of the time (`results/tables/segmentation_agreement.json`); C-auto's false-alarm rate is 0.25 vs 0.10 for C-simple. (2) Soft murmurs are the main loss everywhere: C-simple finds 73% of soft murmurs and 100% of loud ones. (3) The paper's B0 ranks children well (ROC AUC ≈ 0.80) but calls most murmurs Normal (63–74% of its murmur errors), a decision-rule failure. (4) C-lda has the best accuracy, MCC and kappa but misses more murmurs, so it lost on macro recall through its decision rule, not its features.
- **Fix 1, a trained heartbeat finder (for the automatic version):** `code/analysis/trained_heartbeat_finder.py`. Logistic regression on 20 ms loudness steps in 5 bands, learned from the experts' marks, then a Viterbi decoder that forces S1 → systole → S2 → diastole with realistic lengths (Springer-style). Cross-fitted: a child is always segmented by a finder trained without that child's marks (finder k is trained on the other 4 folds plus the CirCor children outside the cohort). No murmur labels are used. Prototype on held-out children, before any murmur result: S1 agreement F1 0.87 vs 0.60 for the old finder. Then C-simple's 17 setups are run on these features (`model_c_probabilities.py trained`).
  - **Reading rule:** compared with C-simple on the old automatic features (same code, `auto`) and with C-simple on expert marks. The finder is called a fix if the main score gains over the old automatic version with the paired-bootstrap lower bound above 0 on the primary partition; it is then run on rep1 and rep2 and reported as the project's fully automatic version, with its gap to the expert-mark version stated. The presented model stays C-simple with expert marks.
- **Fix 2, a tuned decision rule ("Normal offset"):** `code/analysis/model_c_probabilities.py`. After inner CV picks the setup, the same inner folds pick one number b in [−3, +3] (steps of 0.25; ties to the b nearest 0) that is added to the log-probability of Normal before taking the most likely class. b = 0 is the current rule. Applied to C-simple (expert), and to both automatic versions.
  - **Reading rule:** it changes the presented C-simple only if the main-score gain has a paired-bootstrap lower bound above 0 on all three partitions (it adds a parameter, so it must be better, not just as good). Otherwise it is reported and not adopted.
- **Also checked:** with the expert features, `model_c_probabilities.py` must give labels identical to the saved C-simple at b = 0, and it saves class probabilities so ROC AUC, PR AUC, Brier score and log loss exist for C.
- **Not attempted here, with reasons:** the extra-supervision arms (D30 audibility, D32 outcome) score the same as M on every metric, with no failure pattern to fix; the literature agrees that CirCor's outcome label barely follows the murmur label. M-CNN14 already has a diagnosed cause (D27, input level mismatch); M is no longer the main model, so it is left as a named follow-up.
- **D42 result, primary partition (2026-12-02, read as declared; `results/tables/diagnostics/primary/d42_fixes.json`; plain-language write-up: `docs/diagnostics_d42.md`):**
  - **Check passed:** `model_c_probabilities.py expert` gives labels identical to the saved C-simple (2,917 of 2,917), so the saved probabilities belong to the same model.
  - **Fix 1, trained heartbeat finder: passes on the primary partition.** S1 agreement with the experts, F1 0.894 (cross-fitted over all cohort recordings; old finder 0.597). Main score 0.647 vs 0.536 with the old finder: **+0.111 [+0.067, +0.157]**. Against the experts' marks: +0.003 [−0.029, +0.038]. Against M: **+0.057 [+0.008, +0.106]** (old finder vs M: −0.054 [−0.100, −0.010]). As declared, it is now run on rep1 and rep2.
  - **Fix 2, Normal offset: not adopted.** −0.001 [−0.012, +0.009] (experts' marks), −0.006 [−0.017, +0.005] (old finder), +0.003 [−0.004, +0.012] (trained finder). The lower bound is not above 0 on the primary partition, so the all-three-partitions rule cannot be met; the replicate runs were not needed.
  - **Explanatory:** C-simple's mean ROC AUC is 0.87 (experts' marks), 0.78 (old finder), 0.89 (trained finder). Class-weighted probabilities are deliberately miscalibrated (mean P(Normal) 0.57–0.70 vs a true rate of 0.80), so they are not to be shown as real chances without recalibration.
- **D42 result, rep1 and rep2 (2026-12-02; `results/tables/diagnostics/{rep1,rep2}/d42_fixes.json`):** the trained finder (retrained per partition, S1 F1 0.894 on each) gives a fully automatic C-simple of 0.643 (rep1) and 0.636 (rep2), against 0.633 and 0.637 with the experts' marks: +0.010 [−0.024, +0.044] and −0.001 [−0.042, +0.043]. Against M: +0.054 [+0.011, +0.097] and +0.038 [−0.022, +0.098]. **As declared, it is reported as the project's fully automatic version**; the presented model stays C-simple with expert marks. The D36 limitation is updated in REPORT §1 and §9, marked post hoc.

### D43 — 2026-12-02 — Fixing the neural networks that failed (declared before any of these results)
- **Why:** the student asked for the neural networks and other non-working methods to be fixed, keeping `code/model_c_simple/model_c_simple.py` untouched (it is not changed by anything below).
- **Not blind, and post hoc:** each arm's earlier results and the D42 diagnostics are known. Everything here is explanatory; nothing changes the presented model.
- **Fix A, M-CNN14 (broken, D27):** macro 0.386, MCC 0.12, false alarms 36%. Cause (D27): CNN14's BatchNorm statistics were learned on AudioSet, while our encoder input is band-passed to 750 Hz and recorded at 4 kHz, so most mel bands sit near −100 dB against the −35 dB the network expects, and 68.6% of embedding values are exactly 0.
  - **Fix:** AdaBN (Li et al. 2016): every BatchNorm layer's mean and variance are re-measured on heart sounds from the 344 CirCor children outside the four-spot cohort (never in a test fold; no labels; no weights change), with bn0's variance floored at 1 dB² so the empty bands above 2 kHz are not blown up. The encoder input is widened from 20–750 Hz to 20–1,950 Hz (`encoder_band_hi`), the D24 "unfiltered" idea. Config `m_cnn14_8k_adabn.yaml`; code `adapt_batchnorm` in `pretrained_cnn14.py`, encoder `panns_cnn14_8k_adabn`.
  - **Explanatory split:** `m_cnn14_8k_adabn_750.yaml`, AdaBN with the original 20–750 Hz input, to separate the two changes.
  - **Reading rule:** called fixed if M-CNN14-AdaBN − M-CNN14 on the primary endpoint has a paired-bootstrap lower bound above 0 (primary partition). It is also compared with M (AST), descriptively.
- **Fix B, M-cnn (D31):** a 0.13 M-parameter CNN trained from scratch per fold; its early stopping (patience 5, on about 120 inner-validation children) stopped as early as epoch 3, and it finds 47% of soft murmurs against M's 60%. One network from one random start is noisy; Elola et al. (2023) gained most on soft murmurs from ensembling.
  - **Fix:** five CNNs from different random starts, their 64-d embeddings side by side (320-d), patience 10, at most 60 epochs (`m_cnn_ensemble.yaml`; options `cnn_seeds`, `cnn_patience`, `cnn_max_epochs`, defaults equal to D31).
  - **Reading rule:** called fixed if M-cnn-ensemble − M-cnn has a lower bound above 0 (primary partition); compared with M descriptively.
- **Fix C, M with automatic heartbeats (D29 M-cycle-auto):** the old rule-based finder (S1 agreement 0.60). **Fix:** the D42 trained finder's cross-fitted cycle features (`m_cycle_trained.yaml`, `cycle_segmentation: trained`). **Reading rule:** lower bound above 0 against M-cycle-auto (primary partition); compared with M-cycle (expert marks) descriptively.
- **Left alone, with reasons:** B0 and its variants re-implement the published paper; changing their decision rule would no longer be the paper's method (D42 shows their failure is the decision rule: AUC ≈ 0.80, most murmurs called Normal). M-aud and M-out show no failure pattern (D42). M-auto-S1 already matches M (0.589 vs 0.590), so automatic alignment does not hurt the AST model.

- **D43 result, fix C (2026-12-03; `results/tables/diagnostics/primary/d43_fixes.json`, run `20261202-221135_m_cycle_trained_full`):** M-cycle with the trained finder scores 0.630 on the main score, against 0.595 with the old automatic finder and 0.626 with the experts' marks. Trained − old finder: +0.035 [−0.006, +0.076]. **The lower bound is not above 0, so by the declared rule fix C is not called fixed.** Explanatory: trained − experts' marks +0.004 [−0.029, +0.036]; trained − M +0.040 [−0.004, +0.083]. On the other metrics it is the best M version so far (MCC 0.621 vs 0.528 with the old finder, false alarms 4.2% vs 8.1%, soft murmurs found 69% vs 64%).
- **D43 result, fix A (2026-12-03; same `d43_fixes.json`, run `20261203-113454_m_cnn14_8k_adabn_full`):** M-CNN14 with AdaBN and the 20–1,950 Hz input scores 0.500 on the main score, against 0.357 for the broken M-CNN14 (D27). AdaBN − broken: +0.143 [+0.096, +0.188]. **The lower bound is above 0, so by the declared rule fix A is called fixed.** Descriptive: AdaBN − M (AST) −0.090 [−0.133, −0.045], so it is still clearly below M. Other metrics, over the five tasks: MCC 0.382 (broken 0.117, M 0.542); false alarms 13.4% (broken 36.3%, M 7.4%); soft murmurs found 41% (broken 43%, M 60%). The explanatory 750 Hz split (`m_cnn14_8k_adabn_750`) was still running when this was written, so it cannot yet say whether AdaBN or the wider band did the work. Two earlier launches (`…220919…_failed_killed`, `…024111…_failed_killed`) were stopped when their Claude sessions ended, with no error; the scored run is the same config, relaunched unchanged as a process outside any session.
- **D43 result, fix B (2026-12-03; run `20261203-003949_m_cnn_ensemble_full`):** the 5-CNN ensemble scores 0.617, against 0.564 for the single CNN (D31). Ensemble − single CNN: +0.052 [+0.019, +0.088]. **The lower bound is above 0, so by the declared rule fix B is called fixed.** Descriptive: ensemble − M (AST) +0.026 [−0.024, +0.077], so it is not shown to be better than M. Other metrics: MCC 0.544 (single CNN 0.437, M 0.542); false alarms 8.2% (single 11.3%, M 7.4%); soft murmurs found 69% (single 47%, M 60%), the gain on soft murmurs that the declaration expected from Elola et al. (2023).
- **D43 summary:** A fixed (still below M), B fixed (level with M), C not called fixed (lower bound −0.006). Nothing here changes the presented model C-simple, as declared.

### D44 — 2026-12-03 — C-simple-plus: two ideas from the published papers (declared before any of these results)
- **Why:** the student asked what the published CirCor papers have that this project lacks, to add what is worth adding, use their data, and weigh their limitations. Research: `agents/literature/reports/CirCor papers gaps methods datasets.md` (3 Dec 2026). `code/model_c_simple/model_c_simple.py` is not changed.
- **Not blind, post hoc:** C-simple's results are known. Explanatory; the presented model stays C-simple.
- **What is added** (`code/analysis/c_simple_plus.py`), everything else identical to C-simple (experts' marks, same 17 setups, same nested CV and folds):
  1. **More training children** (report rank 2; Elola and Nogueira trained on larger cohorts; D36 learning curve still rising): the 344 children without all four spots (about 289 labelled per task, 59 with a murmur) join the training folds only. They keep the folds the project already gave them (grouped by child, so two visits of one child are never split). Missing spots take the training children's average. Inner validation and test children stay the four-spot records. Caveat known in advance: all 59 extra murmurs are graded Soft (CirCor's grade definition, "not heard at all spots"), so grading may lean towards Soft; grading is not in the main score and is reported separately.
  2. **Where in systole the murmur sits** (report rank 4, after McDonald et al. 2024 / CUED's early, mid and holosystolic murmur hypotheses): per spot and pitch band, from the typical beat relative to S1/S2, the energy share in each third of systole, the energy centre and the flatness (40 numbers per spot).
- **Test:** C-simple-plus (1 + 2) − C-simple on the main score, paired child bootstrap, all three partitions. **Called an improvement if the lower bound is above 0 on the primary partition and the difference is above 0 on rep1 and rep2.** Explanatory: each idea alone on the primary partition.
- **Not done, with reasons:** quality-weighted beats (the features already take the median beat, which ignores odd beats); a C + M probability ensemble (M's probabilities exist on the primary partition only); CUED's own segmenter (academic-only licence, old torch); M2D (licence, D9); fine-tuning and self-supervised pretraining (need a GPU); re-implementing Nogueira (already done as B0: 0.497 over five tasks against their reported 85.6–93.8% on 735 partly non-public patients). Other datasets (PhysioNet 2016 for testing the heartbeat finder, BMD-HS, HLS-CMDS) need the student's OK to download and are not part of this test.
- **D44 result (2026-12-03, read as declared; `results/tables/diagnostics/d44_c_simple_plus.json`, `code/analysis/d44_readout.py`):** **not called an improvement.** C-simple-plus − C-simple: primary +0.004 [−0.032, +0.042] (0.649 vs 0.644); rep1 +0.019 [−0.015, +0.053]; rep2 +0.006 [−0.029, +0.043]. The difference is above 0 on all three partitions, but the primary lower bound is below 0, so the rule is not met. Explanatory, primary: extra children alone −0.014 [−0.049, +0.023]; where-in-systole features alone +0.007 [−0.021, +0.036]. Per task (plus vs C-simple, primary / rep1 / rep2): timing 0.674 vs 0.588 / 0.693 vs 0.624 / 0.612 vs 0.589 (up on all three); pitch 0.704 vs 0.739 / 0.714 vs 0.738 / 0.681 vs 0.712 (down on all three); shape and quality mixed; grading 0.813 vs 0.812 / 0.796 vs 0.774 / 0.832 vs 0.823 (the all-Soft extra murmurs did not pull grading down). Read as: the extra children and the timing features help murmur timing and cost pitch, so the average barely moves. Post hoc and not tested: a timing-only use of the extra children is a possible follow-up, but choosing it now would be picking the winner after seeing the results. The presented model stays C-simple.

### D45 — 2026-12-03 — Checks on outside datasets (declared before any of these results)
- **Why:** the student asked to use the other papers' data too. No public dataset besides CirCor has murmur timing, shape, pitch or quality labels, so nothing here can be a second test set for the main score. These are checks of parts of the method on other people's recordings. Downloads approved by the student on 2026-12-03 (PhysioNet 2016 `training.zip` 190 MB + `annotations.zip` 10.5 MB, ODC-By; HLS-CMDS 35.9 MB, CC BY 4.0; BMD-HS GitHub repo, CC BY-NC-ND 4.0). Stored in `data/external/datasets/` (git-ignored, never committed or shared). Code: `code/analysis/d45_outside_data.py`. Nothing here changes the presented model, and `code/model_c_simple/model_c_simple.py` is not touched.
- **Check 1, the trained heartbeat finder on PhysioNet 2016 (training set: recordings from 6 sources, mostly adults, 2 kHz, beat states hand-corrected by the challenge organisers):** the D42 finder (same code, same settings) is trained once on CirCor recordings with the experts' marks, resampled to 2 kHz, and run on every PhysioNet 2016 training recording that has hand-corrected marks. It never sees PhysioNet marks. Scored as in D42: S1 onsets matched one-to-one within ±60 ms inside the marked stretch (noisy stretches the organisers marked are skipped), plus the same for S2. Reported pooled, per source (a–f), and for normal vs abnormal recordings; the old rule-based finder is scored the same way for reference. **Reading rule:** the finder is said to hold up outside CirCor if pooled S1 F1 is at least 0.79 (within 0.10 of its 0.894 on CirCor) and above the old finder's.
- **Check 2 and 3 use a recording-level version of the method,** because the outside datasets do not have CirCor's four spots per child. Features: C-simple's 835 heartbeat features, from beats found by the trained finder (CirCor: the cross-fitted primary-partition cache; outside data: a finder trained on all CirCor at 4 kHz). Labels per CirCor recording: Normal if the child has no murmur; the child's timing, shape, pitch and quality if the murmur is heard at that spot; otherwise left out. Model: standardize, then logistic regression with balanced class weights and C = 0.1 fixed in advance (no tuning). Its recording-level macro recall on CirCor is reported with 5-fold grouped cross-validation (primary folds), so the outside numbers can be read against it. Then it is fitted on all these CirCor recordings and applied to the outside recordings. Outside audio is resampled to 4 kHz.
- **Check 2, HLS-CMDS (manikin, 50 heart-sound recordings):** descriptive only (too few, and synthetic sounds). Per recording: beats found, predicted murmur vs no murmur, predicted timing. Expected: normal sounds called Normal; systolic murmurs called murmur, with early, mid and late murmurs ordered the same way by the model's systolic timing features. No pass/fail.
- **Check 3, BMD-HS (adults with valve disease, 8 recordings per patient, 4 kHz):** patient-level average of the recording probabilities. Textbook expectations, written down now: (a) P(murmur) higher in aortic stenosis (AS) only and mitral regurgitation (MR) only than in Normal; (b) AS vs MR: P(Diamond), P(Harsh) higher in AS; P(Holo), P(Plateau), P(Blowing) higher in MR. P(murmur) is the average over the four task models of 1 − P(Normal); a shape, timing or quality probability is taken among the murmur classes only (P(class) / (1 − P(Normal))), so a louder murmur does not count as a shape difference. Each is reported as a patient-level AUC with a 95% bootstrap interval (2,000 draws, seed 0); an expectation is called "seen" if the lower bound is above 0.5. Patients with more than one disease, MVP or diastolic-only disease (AR, MS) are reported descriptively and not in (b).
- **Limits, stated in advance:** adults (CirCor is children), other hospitals and possibly other stethoscopes; disease labels, not murmur labels; BMD-HS positions are named (supine and sitting, at the aortic, pulmonary, tricuspid and mitral areas), so the textbook spot (aortic for AS, mitral for MR) is also reported on its own, descriptively; HLS-CMDS is a manikin. A failure here could be the domain shift and not the method. A success is face validity, not accuracy.
- **D45 result (2026-12-03, read as declared; `results/tables/diagnostics/d45/`, logs in `results/run_logs/d45/`):**
  - **Check 1, heartbeat finder on PhysioNet 2016: rule met.** 3,153 recordings. Pooled S1 F1 0.906 (S2 0.832) against 0.683 (S2 0.637) for the old rule-based finder, and above the 0.79 bar. By source, S1: a 0.865, b 0.817, c 0.913, d 0.869, e 0.940, f 0.682 (f is the weakest for both finders: 0.682 vs 0.539). Normal recordings 0.927, abnormal 0.829. The finder was trained only on CirCor children and never saw a PhysioNet mark, so the D42 fix carries over to mostly adult recordings from six other sources.
  - **Recording-level model on CirCor (5-fold grouped CV, primary folds), for reading Checks 2 and 3:** macro recall timing 0.581, shape 0.540, pitch 0.621, quality 0.624 (2,254 to 2,258 recordings, 1,869 of them Normal). Lower than C-simple's child-level scores, as expected without the four spots together.
  - **Check 2, HLS-CMDS manikin (50 recordings, descriptive):** recordings called murmur (P(murmur) > 0.5): early systolic 6 of 6, late systolic 4 of 5, mid systolic 1 of 7, normal 2 of 9, late diastolic 1 of 6, S4 2 of 2, S3 0 of 5, atrial fibrillation 0 of 4, AV block 0 of 3, tachycardia 0 of 3. All 6 early systolic murmurs were given timing Holo, not Early. Systolic energy centre (0 = S1, 1 = S2, mean over the 8 bands): early 0.529, mid 0.550, late 0.615, so the three murmur types are in the expected order, but the gaps are small, normal sounds sit at 0.617, and there are only 5 to 7 recordings per type. Read as: loud early murmurs are found, mid systolic murmurs on this manikin mostly are not, and the timing labels do not carry over (Holo for everything found).
  - **Check 3, BMD-HS (109 adults, 872 recordings): 6 of 7 textbook expectations seen.** P(murmur) mean: AS only 0.939, MR only 0.729, AR only 0.396, MS only 0.088, Normal 0.033. AS only > Normal AUC 1.00 [1.00, 1.00]; MR only > Normal 1.00 [1.00, 1.00]; Diamond AS > MR 0.920 [0.773, 1.0]; Harsh AS > MR 0.841 [0.625, 1.0]; Plateau MR > AS 0.784 [0.545, 0.955]; Blowing MR > AS 0.841 [0.625, 1.0]; Holo MR > AS 0.659 [0.386, 0.909], **not seen**. Textbook spot only (descriptive): AS at the aortic area 1.00 [1.00, 1.00], MR at the mitral area 0.978 [0.913, 1.0]. The diastolic-only diseases score low (MS 0.088), as they should for a model trained only on systolic murmurs.
  - **Caveat on Check 3:** the ranking is right but the absolute probabilities are not. Among murmur classes almost every patient is called Harsh (0.97 to 1.00 in every group) and mostly Plateau (0.73 to 0.94), so the AUCs come from small shifts inside one dominant label. On adults the attribute probabilities would need recalibrating before they could be read as labels. Groups are small (8 AS, 11 MR, 21 Normal), so the intervals are wide.
  - **Overall:** the trained heartbeat finder holds up on other people's recordings; the murmur-vs-no-murmur part ranks diseased adults far above normal ones; the attribute parts rank AS and MR in mostly the textbook direction but are badly calibrated outside CirCor; the timing classes do not carry over to the manikin. None of this changes the presented model.

### D46 — 2026-12-04 — Overnight pre-registered method grid and its two confirmatory contrasts (declared before any grid result)
- **Why:** the student asked for an overnight, pre-registered search of the method space, set out in the research report `agents/literature/reports/Murmur method grid overnight search.md`. Its notes are in `agents/literature/research_notes/Murmur method grid overnight search/`. The goal is to measure two things: how much a search of this size fools itself, and which design choices move each attribute. A higher score is not the goal. The Phase 1 diagnosis (`docs/diagnostics_overnight.md`) set the order of what is tested. `code/model_c_simple/model_c_simple.py` is not touched. Protected inputs are hash-checked before every commit (`code/analysis/overnight/check_protected.py`).
- **Not blind:** C-simple's results and the Phase 1 tables are known. No outer-test score of any grid cell existed when this entry was committed. Pilot timings used one inner fold and recorded times only (`results/tables/overnight/pilot_timing.csv`).
- **The grid:** `code/configs/grid/grid.yaml`, written by `code/analysis/overnight/grid/grid_spec.py`. It has 139 Tier-1 cells: 2 reference, 100 H, 27 M, 4 L and 6 controls. Code is in `code/analysis/overnight/grid/`: front ends, models, runner, Tier 2 and the procedure, plus the tests.
  - **Reference cells:** C-simple itself, run with the D42 finder and with expert marks. Each cell keeps C-simple's 17-setup menu and its menu-order tie rule. `csimple_ref.py` copies `model_c_probabilities.py` verbatim, and a test checks that the reference cell's labels and probabilities equal that script's on the primary partition.
  - **B1 (H, fully crossed):** added family {none, per-state MFCC, per-state statistics} × classifier {L2-LR, L1-LR, PLS-DA→LR, PCA→LDA, shrinkage LDA (OAS or fixed), nearest shrunken centroids} × reduction {none, ANOVA top-k, per-spot PCA}, with the D42 finder. This crosses family × classifier and reduction × classifier.
  - **B2 (H):** segmenter {expert marks (oracle), D42 finder on Wiener-denoised sound} × family, with four classifiers. Fixed 0.8 s windows are included as the control. This crosses segmenter × family.
  - **B3 (H):** beat aggregation {median+IQR, 10/50/90 percentiles} × spot aggregation {concatenation, symmetric mean+max}. The procedure chooses per task, which crosses aggregation × task.
  - **B4 (M):** balanced bagging × {L2-LR, PCA→LDA}. SMOTE is included only with L2-LR after ANOVA selection (L). This crosses resampler × classifier.
  - **M and L levels, one at a time from the base:**
    - phase bins 12 and 4, and MIL beat pooling, each crossed with the finder, the oracle and fixed windows;
    - band layouts: Potes 9 bands, and a hybrid of 9 bands plus 400–800 and 800–2,000 Hz;
    - 1 s trim with spike removal, and feature-input denoising (control);
    - catch22 on systolic and diastolic envelopes;
    - 20% trimmed-mean pooling;
    - audibility-weighted spots, concatenation plus mean, and per-spot models for decision-level fusion;
    - ridge;
    - LightGBM, scattering and envelope PCA (L).
  - **Tier 2, computed from saved probabilities:**
    - a temperature per cell × task × outer fold, fitted on inner out-of-fold probabilities before any vote or τ;
    - total τ ∈ {1, 0.5, 0, 1.5}, where class weights, equal LDA priors and τ are one factor: score = log p + (1 − τ) log π;
    - soft and hard presence gates, using each cell's own presence model, which is fitted on all children;
    - a soft vote of the four C-simple families on the same front end;
    - per-spot fusion by mean or geometric mean.
- **Excluded or cut, with reasons (also in grid.yaml):**
  - **X levels:** SMOTE with LDA, shrinkage LDA, NSC or QDA; augmentation that corrupts labels; frozen AST, CNN14 and BEATs encoders.
  - **Practical exclusions:**
    - MiniRocket: installing aeon would downgrade numpy 2.5.5→2.3.5, pandas and scipy in the venv.
    - pyPCG Springer: needs Microsoft C++ Build Tools.
    - TabPFN: `TABPFN_TOKEN` is not set.
    - CardioPHON: L, not budgeted.
  - **Cut for budget:**
    - stability selection;
    - elastic net without reduction;
    - joint stacking;
    - ordinal grading;
    - beat bootstrap and the bagged winner (code kept and tested);
    - L1-LR in B2 and B3, so the four-family vote exists only for B1 front ends;
    - PLS k = 16.
- **Changes from C-simple's methods in the new cells (the reference cells are unchanged):**
  1. L1-LR is one-vs-rest liblinear (fully converged, about 10× faster). C-simple uses multinomial saga with tol 1e-2, which D37 found not converged.
  2. L2-LR is solved on the full-rank PCA scores, which gives the same model and is tested.
  3. Shrinkage LDA uses Woodbury algebra, so the 3,340² covariance is never formed; tested against the dense solution.
  4. Grids are widened at the edges inner CV chose in Phase 1: L2 C = 0.0001, PLS k = 1, LDA k = 8.
  5. In every new cell, any grid point with a non-converged fit is excluded by rule, and the exclusion is logged.
- **The search procedure (the "algorithm" whose estimate is the headline).** Per task and outer fold:
  1. Every candidate (cell × Tier-2 level) is scored by pooled inner out-of-fold UMS over the fixed class list.
  2. The top 20 are re-scored on 2 extra inner repeats. These are new grouped, stratified 4-fold splits of the same outer-training children, and every member cell is refitted on them.
  3. The final score is the mean over the 3 inner runs.
  4. Ties go to fewest features, then the simplest family, then the simplest Tier-2 level. Inside a cell, ties go to the most regularised grid point. Tie counts are logged.

  Outer-test labels never reach selection; a unit test checks this.
- **Confirmatory contrasts.** Each contrast is the nested estimate of this Round-1 procedure, exactly as committed with this entry (git commit = code hash), minus C-simple. Paired stratified child bootstrap, 2,000 draws, seed 0, one resample matrix per task (protocol §5). The bootstrap holds predictions fixed, so it does not include training or search variance.
  1. **Deployable:** the procedure restricted to non-oracle segmenters, minus C-simple with the D42 finder.
  2. **Oracle-labelled:** the full procedure, including expert-mark levels, minus C-simple with expert marks.

  Each contrast is run on primary, rep1, rep2 and rep3.

  | Call | Rule |
  |---|---|
  | **Better** | the 95% lower bound is above 0 on all four partitions |
  | **Equivalent** | the 90% CI lies within ±0.03 (δ) on all four |
  | **Inconclusive** | otherwise |

  **These two contrasts do not join the Holm family of `docs/evaluation_protocol.md`.** That family is M − B0-cw per task. These are a separate, pre-declared pair, each judged by its own all-four-partitions rule, with no p-values and no further adjustment. The deployable contrast is the primary one.
- **Descriptive only:**
  - **Per-cell results, with no p-values:** the specification curve, the best fixed configuration, fANOVA main effects and interactions per attribute, and the per-attribute map of factors.
  - **Expert-mark levels:** labelled as oracles in every table.
  - **Winner's curse:** best fixed configuration minus nested estimate, on real labels and on the null. The effective number of independent configurations is computed with Li & Ji (2005) and Nyholt (2004) from the correlation of per-child correctness across configurations.
- **Null check first (Phase 3):** the whole procedure runs on a grouped label permutation (null1: whole children permuted, and children seen twice permuted among themselves) before any real-label outer score is read.
  - **Pass:** the nested null main score's 95% CI includes chance. Chance is 0.271, the mean of 1/K over timing, shape, pitch and quality.
  - **Winner's curse under the null:** the best fixed configuration's null score sits above the nested estimate, and that gap is measured.
  - **If it fails:** fix the code. After three attempts or 4 hours, Phases 3–5 are marked blocked.
- **Partitions:** rep3 was made with the D28 rule: `HM_SPLIT_TAG=rep3 ... splits --rank 3`, giving seed 16 with label counts only. It is in `data/splits_rep3/`, committed with this entry, and stays unscored until Phase 7. The D42 finder is cross-fitted per partition. `finder_marks.py` reruns it and saves beat marks; on primary its vectors were byte-identical to the D42 cache for 2,406 of 2,406 recordings. Primary caches are never reused on other partitions.
- **Budget (machine shared; one worker measured):**
  - The grid's estimated total is 614 worker-minutes.
  - The cap is Σt ≤ 0.5 × 30 h × W / 6, which is 600 at the planned W = 4; the estimate is 2% over, within the precision of the pilot estimates.
  - W is rechecked at every launch: `grid_run.py` holds new cells while free RAM is below 0.35 GB.
  - If Round 1 runs well over its estimate, unstarted cells are cut from the end of the priority order (L, then M) before any result is read, and the cut is logged.
- **Packages added to `.venv`** (2026-12-04; numpy 2.5.5, scipy 1.18.1, pandas 3.1.1 and scikit-learn 1.9.1 unchanged): lightgbm 4.7.0 (MIT), imbalanced-learn 0.14.2 (MIT), sklearn-compat 0.1.6 (BSD-3), pycatch22 1.0.2 (**GPL-3**, disclosed), kymatio 0.3.0 (BSD-3).
- **Infrastructure finding, logged:** processes started through WMI (`Win32_Process.Create`) run inside the WMI provider host's job object. Its quota is MemoryPerHost 512 MB and MemoryAllHosts 1 GB (`__ProviderHostQuotaConfiguration`). Four overnight jobs started that way were killed together, with no error, once their combined memory passed the quota (2026-12-04 about 03:55). This is the likely cause of the unexplained kills in D37 and D43. Heavy jobs now run as background jobs of the Claude session; the quota (a system setting) was not changed.

- **D46 amendment 1 (2026-12-04 ~05:40, before any real-label grid result; bug fixes from a fresh pre-run audit, `agents/reviews/overnight_audit0_grid.md`):** no outer-test leakage or grouping error was found. The fixes:
  - the L1-LR intercept is no longer penalised;
  - the audibility cross-fit is grouped by child;
  - any failure row (crash, all grid points non-converged, or a non-converged refit) excludes that task of that cell from the procedure;
  - inner-score temperatures are cross-fitted over the inner folds;
  - BLAS threads are limited before numpy loads;
  - Li & Ji eigenvalues are rounded.
  
  Only L1-LR and audibility cells get new job ids. **Bootstrap sensitivity added (reported beside the declared version, which still decides):** one child-level resample shared by all four tasks, stratified on murmur presence. **Known limitation kept:** the D42 finder for fold k is trained partly on the non-cohort visits of some fold-k children (28 children, beat marks only). The C-simple-with-finder reference has the same segmentation. The null grid was restarted on the fixed code.

- **D46 note 2 (2026-12-04 12:45): quick null gate passed; real Round 1 started.** On the 113 of 139 null1 cells finished so far, the nested estimate with a single inner run (no shortlist re-score) is 0.268 [0.240, 0.296]. Chance is 0.271 (`results/tables/overnight/primary_null1/quick_null_check.json`). The 26 cells still missing are waiting on slow front-end extraction; they use the same cell code. The full null analysis keeps running and gives the declared numbers: shortlist re-score, deployable and oracle procedures, winner's curse. The real-label grid was launched after this gate.
  - **Engineering fixes since amendment 1, all logged in `results/run_logs/overnight/bugfixes.log`; none changes any cell's numbers:**
    - one subprocess per cell, because the Python 3.12 process pool hung;
    - running-cell markers;
    - retry-safe manifest writes;
    - lazy front-end loading;
    - repeat refits grouped by cell;
    - a calibration cache;
    - a kymatio/scipy import shim.
  - **Laptop standby:** the laptop was in Modern Standby from 10:24 to 12:17. Jobs paused and resumed.

- **D46 amendment 3 (2026-12-04 ~13:50, before any real-label grid result was read): MIL cells cut.** The three MIL beat-pooling cells (segmenter × MIL) cost far more than estimated. With the D42 finder there are about 36 beats per recording, so the beat-instance matrix is about 600 children × 4 spots × 36 beats. The null versions ran for hours of wall time (more than 35 CPU-minutes each, unfinished), against an estimate of 13 minutes. Under the budget rule declared in D46, they were cut from both the null and the real grids. They are marked `cut` in `grid.yaml` (not deleted), and `grid_run.load_cells` skips them. No real-label MIL cell had started. The interaction "every beat-dependent representation × three segmenters" is still covered by the phase-bin cells. MIL goes to `docs/next_actions.md`.

- **D46 amendment 4 (2026-12-04 ~15:00, before any real-label grid result was read): the declared budget rule applied.**
  - **Why:** on the shared laptop the processor queue was about 110 threads (other projects' jobs), cells ran more than 5× over their estimates, and free RAM stayed under 0.7 GB.
  - **What was cut:** 26 unstarted cells: all L cells, then M cells from the end of the priority order, removed from every partition and label mode. They are listed and marked `cut` in `grid.yaml`.
  - **Kept:** the two balanced-bagging cells, because resampler × classifier is a required crossed interaction.
  - **Remaining grid:** 110 cells: 2 reference, 100 H, 2 M (bagging), 6 controls.
  - **Lost from the grid** (go to `docs/next_actions.md`): phase bins 12 and 4, trim and spike clean-up, catch22, trimmed-mean pooling, audibility and concat+mean spots, ridge, LightGBM, scattering, envelope PCA, SMOTE. D30's audibility idea is still tested in Phase 6 (D49 item 1).
  - **The 750 Hz CNN14 run (Phase 0)** was paused to free memory, since it alone held 1.6 GB. Its partial folder is `results/experiments/20261204-124007_m_cnn14_8k_adabn_750_full_failed_paused_memory`. It will be rerun unchanged once the grid is done.
  - **Memory failure:** the plain rep2 front end ran out of memory after 6 hours and is being redone.

- **D46 result (2026-12-06; all four partitions finished, rule applied by `code/analysis/overnight/d46_verdict.py` -> `results/tables/overnight/d46_verdict.json` / `.csv`): both contrasts are Inconclusive.**

  | Partition | Deployable diff [95% CI] | Oracle-labelled diff [95% CI] |
  |---|---|---|
  | primary | +0.018 [-0.013, +0.050] | +0.024 [-0.013, +0.064] |
  | rep1 | +0.048 [+0.019, +0.079] | +0.062 [+0.026, +0.097] |
  | rep2 | +0.050 [+0.022, +0.080] | +0.055 [+0.018, +0.092] |
  | rep3 | -0.013 [-0.046, +0.020] | +0.015 [-0.029, +0.056] |

  - **Better** fails: the 95% lower bound is above 0 on 2 of 4 partitions for each contrast. **Equivalent** fails: no 90% CI lies inside +/-0.03.
  - Nested deployable search: 0.665 / 0.691 / 0.686 / 0.660; C-simple with the D42 finder: 0.647 / 0.643 / 0.636 / 0.673 (primary / rep1 / rep2 / rep3).
  - Winner's curse (best fixed configuration minus nested oracle estimate): real +0.025 / -0.002 / +0.004 / +0.034; null (primary_null1) +0.044, with null nested estimates 0.266 (deployable) and 0.275 (oracle) against chance 0.271.
  - The four partitions reuse the same 568 children, so the spread between them (contrast range -0.013 to +0.050) is refitting and fold-assignment variance that the per-partition bootstrap does not include.
  - **Not done, logged:** Phases 4-5 (D47, D48 audit-and-refine rounds) and Phase 6 (D49) were not run before this result; they are now post hoc. The follow-up plan is D50.

### D49 — 2026-12-04 — Past methods worth another try (Phase 6; declared before any of these results)
- **Why:** these are the rerun list of the overnight research report (`agents/literature/reports/Murmur method grid overnight search.md`, "Four failed arms deserve a rerun"). They are declared now, while Round 1 of the D46 grid is running. All of them are explanatory and post hoc, because the earlier results are known. None changes the presented model, and `model_c_simple.py` is not touched. D47 and D48 are kept for the two audit-and-refine rounds of the grid.
- **1. D30 audibility, redone inside C-simple's pipeline** (`code/analysis/overnight/phase6.py aud primary`).
  - C-simple is unchanged except for its features: the 4 concatenated spots plus one audibility-weighted spot summary.
  - The weights come from a "murmur heard at this spot" logistic regression fitted on the training children of each fit only. Training children's own weights are cross-fitted.
  - **Reported:** the difference from C-simple (expert marks) on the main score, primary partition, with a paired stratified child-bootstrap CI (2,000 draws, seed 0, predictions held fixed), plus each task.
  - **Called a gain** only if the lower bound is above 0. It is still exploratory, because it is post hoc.
- **2. D31 / D43 fix B, small-CNN ensemble with pretraining on unlabelled audio:** run only if time remains after Phase 7. This is the first item to cut; if cut, it goes to `docs/next_actions.md`.
- **3. D29 / D43 fix C on rep1 and rep2.**
  - M-cycle with the D42 trained finder (`m_cycle_trained.yaml`) and the old-finder reference (`m_cycle_auto.yaml`) are both run with `HM_SPLIT_TAG=rep1` and `rep2`. Both configs are unchanged.
  - The D43 rule is applied per partition: lower bound of trained − old finder above 0. D43's primary lower bound was −0.006.
  - **Branch-collapse check** (arXiv 2611.22556), descriptive, from saved predictions on primary: does the fused M-cycle+AST behave like one of its standalone branches (M-cycle, M)? Per-task UMS and prediction agreement with each branch are reported. Branch deletion and the untrained-control probe need saved network weights, which these runs did not keep, so they are not done; this is stated.
- **4. D44's partial-spot children, timing only, with missing-spot indicators** (`phase6.py timing_extra`).
  - The extra children join the timing training folds only.
  - Missing spots are filled with the training mean, and 4 missing-spot indicators are added. The other tasks keep C-simple's predictions.
  - The primary run is **exploratory** (chosen after seeing D44: timing up, pitch down).
  - **Its test is rep3**, scored only in Phase 7, after the D46 contrasts: timing UMS and the main score vs C-simple (expert marks) on rep3. Called a gain if the main-score lower bound is above 0 on rep3.
- **Not rerun, with reasons:** D32 (outcome sits at a published ceiling), D36 (already fixed by D42), D37 (an infrastructure failure, now explained by the WMI quota in D46), D38 (a sample-size limit), frozen encoders. Phase 1 gave no new reason to rerun any of them.

### D50 — 2026-12-06 — Round 2: murmur-only heads and a physics descriptor block (declared before any Round 2 result)
- **Why:** the D46 search was Inconclusive. The audit (`agents/literature/reports/Research grade audit and future work.md`) and the method review (`agents/literature/reports/Murmur method combinations and new methods.md`) found that most remaining errors are wrong-type, not missed murmurs, and that every attribute head (and the D46 presence gates) is trained on all children, about 80% Normal. Round 2 tests two specific mechanisms. It is small on purpose, to limit winner's-curse optimism (measured at +0.044 on the D46 null).
- **Reference model:** Round 2 uses the grid's frozen C-simple copy (`code/analysis/overnight/grid/csimple_ref.py`, committed). It never imports `code/model_c_simple/model_c_simple.py`, which stays untouched.
- **Data and folds:** the same cohort, partitions (primary, rep1, rep2, rep3), outer and inner folds as D46. Features come from the D42 trained finder (`plain_<partition>__none`); the label-free physics block is computed once from saved per-recording arrays.
- **Cells (every one is reported; none is chosen by outer score):**
  - **R0 (reference):** C-simple's saved cell (`csimple`, plain finder). Attribute probabilities get prior shift τ = 1.5 (score = log p − 0.5 log π, π = class frequencies of the outer-training children). Then a hard gate: Normal if the same cell's presence probability P(murmur) < 0.5, else the best murmur class. Raw, uncalibrated probabilities. No refit.
  - **R1 (new):** the same presence model and gate. The timing, shape, pitch and quality heads are C-simple's 17-setup menu with the same standardisation, class weights and selection rule (pooled inner macro recall, ties to the earlier setup), fitted only on outer-training children whose true label is a murmur class. Selection uses inner macro recall over the murmur classes. Prior shift τ = 1.5 uses the murmur-class frequencies.
  - **R2 (new):** R1 with the physics block added to the head features (concatenated with C-simple's 3,340, standardised together, same menu). The presence model and gate are unchanged.
  - **Physics block (label-free, fixed thresholds, 31 per spot × 4 spots + a copy for the loudest spot = 155):**
    - From `env_sys` and `env_dia` (log-energy envelopes, 32 points per beat, median over beats) in the 25-150, 150-400 and 400-800 Hz bands. Excess e(t) = systolic envelope minus that band's diastolic floor (median of diastolic points 8-23), on systolic points 2-29.
    - Nine descriptors per band: mean excess, max excess, peak position, fraction of points with e > 6 dB, onset (first point > 6 dB), offset (last point > 6 dB), early-third minus late-third mean, and linear and quadratic coefficients of a fit of e on normalised time.
    - From the C-simple absolute-dB median matrix (8 bands × 26 phase bins): systolic excess per band (mean of systole bins minus mean of diastole bins). Its excess-weighted spectral centroid, the high-frequency limit (centre of the highest band with excess ≥ 6 dB), the spectral flatness of the excess over bands 1-6, and the excess-weighted bandwidth.
    - The loudest spot is the one with the largest mean 150-400 Hz excess.
  - **R3 (exploratory, conditional):** R1's hurdle with a TabICL head (defaults, seed 0) on at most 100 features (PCA-64 fitted inside each fold, plus the loudest-spot physics copy). Run only if TabICL installs without changing numpy, scipy, pandas or scikit-learn. Otherwise logged as not run.
  - **T (exploratory, no refit):** joint timing × shape decoding on R0 and R1 probabilities with a smoothed co-occurrence prior estimated from outer-training children. The weight λ ∈ {0, 0.5, 1} is chosen on pooled inner out-of-fold scores.
- **Confirmatory family (two contrasts):** C1 = R1 − R0 and C2 = R2 − R1. Primary scale: **murmur-only mean macro recall**, meaning per task the mean recall over the murmur classes among children whose true label is a murmur class, averaged over timing, shape, pitch and quality. Because R0, R1 and R2 share one presence model and gate, Normal recall is identical, so the main score (co-reported) moves in the same direction. D46's paired stratified child bootstrap is used (2,000 draws, seed 0, one resample matrix per task, restricted to murmur children for the murmur-only scale).
- **Decision rule per contrast (Bonferroni split over the two):**
  - **Better:** the lower bound of the two-sided 97.5% interval is above 0 on all four partitions.
  - **Equivalent:** the 90% interval lies inside ±0.04 on all four.
  - **Harm flag:** any single task's murmur-only change has its 97.5% upper bound below 0 on at least two partitions.
  - **Inconclusive:** otherwise.
  - Descriptive beside it: a Bayesian correlated t-test on the 20 fold differences (ρ = 0.2, ROPE ±0.04).
- **If one model must be named afterwards (fixed in advance):** R2 if C2 is Better; else R1 if C1 is Better; else C-simple.
- **Stated prior:** with plausible effects of 0 to +0.06 murmur-only, against a minimum detectable difference of roughly 0.055-0.08, both contrasts will most likely be Inconclusive.
- **Descriptive analyses on saved out-of-fold predictions (D46 grid and Round 2):**
  - a murmur-only / detection split;
  - per-class Wilson intervals;
  - prior-corrected and temperature-scaled calibration;
  - conformal prediction sets and risk-coverage curves;
  - a label-ceiling comparison on children recorded twice;
  - a Bayesian correlated t-test on the D46 contrast.

  All are descriptive and never used to choose a model.
- **Not done in this round:** location-masked per-spot targets, bilinear models, QUANT, stacking, the cut D46 cells, and frozen audio encoders (Round 3 only if Round 2 shows a consistent direction on at least 3 partitions).
- **D50 result (2026-12-06; `results/tables/overnight/round2/cells/round2_contrasts.json` / `.csv`, code `code/analysis/overnight/round2/cells.py`): both confirmatory contrasts are Inconclusive. Named model by the pre-declared rule: C-simple (unchanged).**

  | Partition | C1 = R1 − R0, murmur-only [97.5% CI] | C2 = R2 − R1, murmur-only [97.5% CI] |
  |---|---|---|
  | primary | −0.038 [−0.080, +0.007] | +0.037 [+0.008, +0.069] |
  | rep1 | −0.021 [−0.068, +0.027] | +0.024 [−0.015, +0.065] |
  | rep2 | −0.033 [−0.076, +0.016] | +0.009 [−0.032, +0.052] |
  | rep3 | −0.016 [−0.069, +0.039] | +0.005 [−0.026, +0.034] |

  - **C1 (murmur-only heads):** below R0 on all four partitions, mostly through timing (−0.142 on primary) and pitch, with small shape gains. No harm flag fired. Bayesian correlated t-test on the 20 fold differences: P(left of ROPE) 0.30, P(in ROPE) 0.69, P(right) 0.01.
  - **C2 (physics block added to the murmur-only heads):** above R1 on all four partitions, with shape up on all four (+0.032 to +0.074). The 97.5% lower bound clears 0 only on primary, so not Better. Bayesian: P(in ROPE) 0.90, P(right) 0.10.
  - **R2 − R0 (exploratory):** −0.001, +0.003, −0.024, −0.012, so the physics gain only made up for the loss from murmur-only training.
  - **R0 − C-simple (descriptive; hard gate + τ1.5 on C-simple's own cell):** murmur-only +0.035, +0.031, +0.052, −0.014; main score +0.035, +0.036, +0.044, +0.000.
  - **T, joint timing × shape decoding (exploratory, `joint_decoding.json`):** on R0, murmur-only (timing + shape) +0.027, +0.029, +0.044, +0.049, with 95% CI above 0 on rep2 and rep3. On R1: −0.019, +0.016, +0.052, +0.014.
  - **Runtime:** about 3.5 min per cell per partition. No menu setup was excluded.
  - **R3 (TabICL, exploratory; run 2026-12-06 after the student approved the download; `r3_tabicl.json` / `.csv`, code `round2/r3_tabicl.py`):** tabicl 2.2.1 installed with numpy, scipy, pandas and scikit-learn unchanged, so the condition held. Murmur-only: R3 − R1 +0.034, +0.047, +0.048, +0.088 (97.5% lower bound above 0 on rep3 only); R3 − R0 −0.004, +0.026, +0.015, +0.072 (above 0 on rep3 only); R3 − R2 −0.003, +0.023, +0.038, +0.084. Almost all of the gain is timing (R3 − R1 timing +0.120 to +0.212); shape and quality move both ways. Bayesian correlated t-test, R3 − R1: P(left) 0.004, P(ROPE) 0.30, P(right) 0.69; R3 − R0: 0.02 / 0.61 / 0.37. R3's main score: 0.680, 0.698, 0.691, 0.728. Exploratory, so it names no model.
  - **Round 3 condition met** (a consistent direction on at least 3 partitions) for two post-hoc ideas, to be declared before running: the physics block added to the all-children heads (R0 + physics), and joint decoding on top of it.

### D51 — 2026-12-10 — Round 3: a fixed chain of three steps on C-simple (declared before any Round 3 result and before rep4 exists)
- **Why:** this is the "next method" in the student's report (`agents/literature/prompts/Model C simple Round 3 plan.md`). C-simple ranks murmur types well but names the rare ones badly (recall 0.25 for Mid-systolic timing, 0.35 for Plateau shape, 0.30 for Blowing quality). So the first step changes only how the answer is picked from C-simple's probabilities. D50 showed that keeping the Normal children in training matters, so every refit here trains on all children.
- **Honesty about what was already seen:** every ingredient of Step A (prior shift τ 1.5, hard presence gate, joint timing × shape decoding) was chosen after seeing D46 and D50 results on primary, rep1, rep2 and rep3. Verdicts on those four partitions are therefore **post hoc**. One new partition, **rep4**, is made after this entry is committed. It uses the same rule as rep1-rep3 (label counts only, next seed in imbalance order, `--rank 4`, `HM_SPLIT_TAG=rep4`) and is the only partition none of these ingredients has seen. It shares all 568 children with the others, so it tests robustness to the fold split, not new patients.
- **Reference:** C-simple's saved grid cell with the D42 trained finder (`csimple`, plain finder), via the frozen copy `code/analysis/overnight/grid/csimple_ref.py`. `code/model_c_simple/model_c_simple.py` is never imported, edited or committed. On rep4, the same cell is fitted by `csimple_ref.run_ref("plain", "rep4")` after the finder marks and the front end are built for rep4 (D42 finder, cross-fitted per outer fold).
- **The chain (each step tested against the step before it):**
  - **Step A, decision step only (no refit).** C-simple's own probabilities. Gate: Normal if the cell's presence probability P(murmur) < 0.5, else a murmur class. Among murmur classes, score = log p − 0.5 log π (τ 1.5, π = class frequencies of the outer-training children). Timing and shape are then picked as a pair: maximise log p(t) + log p(s) + λ · PMI(t, s), with PMI from outer-training murmur children (add-one smoothed) and λ ∈ {0, 0.5, 1} chosen per outer fold on pooled inner out-of-fold murmur-only recall (ties to the smaller λ). Pitch and quality use the shift and gate only. This is D50's R0 plus D50's cell T.
  - **Step B, physics block in the all-children heads.** C-simple's 17-setup menu refitted on all outer-training children (Normal included) with C-simple's 3,340 features plus D50's 155 physics descriptors, standardised together, same class weights and selection rule (pooled inner macro recall, ties to the earlier setup). Same gate (C-simple's presence model) and the same decision step as A, with λ chosen on B's own inner out-of-fold probabilities.
  - **Step C, TabICL timing head.** Step B with only the timing head replaced by TabICL 2.2.1 (defaults, random_state 0, CPU), trained on all outer-training children (Normal included). Features: PCA-64 of the standardised 3,340 (scaler and PCA fitted on the outer-training children) plus the loudest spot's 31 physics descriptors. Inner out-of-fold TabICL probabilities are fitted the same way inside each inner split, and λ is rechosen from them. Same gate and decision step.
- **Contrasts and scale:**
  - **A − C-simple** on the main score (mean macro recall over timing, shape, pitch and quality, Normal included), because A changes which children are called Normal.
  - **B − A** and **C − B** on the murmur-only score (D50's scale), because they share A's gate and call exactly the same children Normal. The main score is co-reported.
  - Paired, stratified child-level bootstrap, 2,000 resamples, seed 0, predictions held fixed (it does not capture training or search variance).
- **Decision rule per contrast:**
  - **Better:** the two-sided 95% lower bound is above 0 on all five partitions (primary, rep1, rep2, rep3, rep4).
  - **Equivalent:** the 90% interval lies inside ±0.03 (main score, A) or ±0.04 (murmur-only, B and C) on all five.
  - **Harm flag:** any single task's change has its 95% upper bound below 0 on at least two partitions.
  - **Inconclusive:** otherwise.
  - **Fixed sequence:** B is tested confirmatorily only if A is Better, and C only if B is Better. That keeps the family-wise error at 5% without splitting α. Every step is still run and reported, labelled exploratory when its gate was not passed.
  - Descriptive beside it: rep4 alone for each step, and the Bayesian correlated t-test on the 25 fold differences (ρ = 0.2, ROPE ±0.03 for A, ±0.04 for B and C).
- **Named model afterwards (fixed now):** the last step in the chain whose verdict is Better; otherwise C-simple, unchanged.
- **Stated prior:** D50 found R0 − C-simple main score +0.035, +0.036, +0.044 and +0.000 on primary-rep3, so A will most likely be Inconclusive because of rep3, unless joint decoding lifts it there. B and C would then be exploratory only.
- **Code and outputs:** `code/analysis/overnight/round3/chain.py`; per-partition arrays in `results/experiments/round3/<partition>/`; tables in `results/tables/overnight/round3/`; progress and resume steps in `docs/overnight/ROUND3_STATE.md`.
- **D51 result (2026-12-10 19:43; `results/tables/overnight/round3/chain_contrasts.json` / `.csv`, log `results/run_logs/round3/score_all.log`): all three contrasts are Inconclusive. Named model by the pre-declared rule: C-simple (unchanged).**
  - **A − C-simple** (main score, confirmatory): +0.045 [+0.022, +0.070] primary, +0.047 [+0.024, +0.073] rep1, +0.060 [+0.032, +0.089] rep2, +0.019 [−0.004, +0.042] rep3, +0.039 [+0.011, +0.068] rep4. The 95% lower bound is above 0 on 4 of 5 partitions; rep3 misses, as the stated prior expected. Not Equivalent, no harm flag. Bayesian correlated t-test on the 25 fold differences: P(A better beyond ROPE) 0.68, P(inside ROPE) 0.32, P(worse) 0.00.
  - On rep4, the only partition none of A's ingredients had seen, A − C-simple is +0.039 [+0.011, +0.068], with shape +0.105 and quality −0.016.
  - **B − A** (murmur-only score, exploratory because A was not Better): −0.010 to +0.007 across the five partitions, every interval spans 0. Bayesian: P(inside ROPE ±0.04) 0.92.
  - **C − B** (murmur-only score, exploratory): +0.012 to +0.027, every 95% interval spans 0 (rep2 lower bound −0.0001). The gain is all timing (+0.053 to +0.097 per partition); pitch and quality are unchanged by design. Bayesian: P(inside ROPE) 0.87, P(better) 0.13.
  - **Reading:** the decision step (A) helps on most splits but not reliably enough to pass the all-five rule; the physics block (B) adds nothing; the TabICL timing head (C) gives a consistent but small timing gain. The report's final model stays C-simple.

### D52 — 2026-12-10 — Round 4: a shared murmur gate with an inner-tuned prior shift, and top-3 averaging (declared before any D52 result)
- **Why:** the evaluation deep dive (`docs/evaluation_deep_dive.md`) found that each task head makes its own murmur call and its false alarms pile into one class (70 of 465 Normal children called Low pitch, 36 Early, 25 Decrescendo), while the dedicated presence head has specificity 0.94 at sensitivity 0.84. It also found that the chosen setup changes between folds (3 to 4 different setups out of 5 for timing, shape and quality). The research notes (`agents/literature/research_notes/Rare murmur class fixes/`) say the balanced-accuracy rule is argmax p(y|x)/π(y) once, that a single tuned τ is the safe form of threshold tuning at 10 to 40 examples per class, and that averaging the top setups is the best-supported way to cut selection variance.
- **Honesty about what was already seen:** the hard presence gate and τ = 1.5 were part of D51 Step A, whose results on primary, rep1, rep2, rep3 (trained finder) and rep4 are known. What is new here is choosing τ inside the inner folds instead of fixing it, using expert marks, and top-3 averaging. Expert marks on rep4 have never been fitted; the C-simple rep4 expert cell is fitted now with the unchanged reference code (`code/analysis/round4/run_rep4_expert.py`).
- **Reference:** C-simple with expert marks (the report's final model), from the saved reference cells via `code/analysis/overnight/grid/csimple_ref.py`. `code/model_c_simple/model_c_simple.py` is never imported, edited or committed.
- **Arms (code `code/analysis/round4/d52.py`):**
  - **A, shared gate + inner-tuned τ (no refit):** Normal if the presence head's P(murmur) < 0.5, for every task. Otherwise argmax over murmur classes of log p_c − τ log π_c, π = murmur-class frequencies among the outer-training children. τ ∈ {0, 0.5, 1, 1.5} is chosen per outer fold and task by macro recall on the inner out-of-fold probabilities (the same gate applied to the inner out-of-fold presence probabilities); ties go to the smaller τ.
  - **B, top-3 average:** for each outer fold and task, the three setups with the best pooled inner macro recall (ties to the earlier setup; the first is always C-simple's own choice), each refitted on all outer-training children; test probabilities averaged with equal weight; argmax; no gate.
  - **C, exploratory only:** B's probabilities with A's shared gate and τ = 0.
- **Contrasts:** A − C-simple and B − C-simple on the main score (mean macro recall over timing, shape, pitch and quality, Normal included). Paired child-level bootstrap, 2,000 resamples, seed 0, predictions fixed (`code/analysis/round4/d52_readout.py`).
- **Decision rule per contrast (two contrasts, so each uses a 97.5% interval):**
  - **Better:** the 97.5% lower bound is above 0 on all five partitions (primary, rep1, rep2, rep3, rep4).
  - **Equivalent:** the 90% interval lies inside ±0.03 on all five.
  - **Harm flag:** any single task's 95% upper bound below 0 on at least two partitions.
  - **Inconclusive:** otherwise.
- **Named model afterwards (fixed now):** C-simple stays the named model unless a contrast is Better. If both are Better, the one with the larger mean gain over the five partitions is named. C is never named.
- **Stated prior:** D51 Step A (gate + τ 1.5 + joint decoding) missed Better only on rep3. A will most likely land near that: positive on most partitions, Inconclusive overall. B's expected gain is 0 to +0.02, below what one partition can detect, so B will most likely be Inconclusive or Equivalent.
- **Exploratory, reported beside it:** per-partition chosen τ; per-class recall and precision for A and B; the male-vs-female gap in murmur description flagged in the deep dive (bootstrap interval only, no claim).
- **D52 result (2026-12-11, read as declared; `results/tables/round4/d52_contrasts.csv` and `.json`, `code/analysis/round4/d52_readout.py`):** **A Inconclusive, B Inconclusive; C-simple stays the named model.** Main score, arm − C-simple [97.5% interval]: **A** (shared gate + inner-tuned tau) primary +0.015 [−0.018, +0.046], rep1 +0.010 [−0.013, +0.034], rep2 +0.055 [+0.024, +0.082], rep3 +0.024 [−0.002, +0.049], rep4 +0.041 [+0.014, +0.071]. **B** (top-3 average) primary +0.011 [−0.019, +0.046], rep1 +0.019 [−0.013, +0.052], rep2 +0.024 [−0.009, +0.054], rep3 +0.011 [−0.019, +0.041], rep4 +0.041 [+0.010, +0.074]. Both are above 0 on all five partitions, but the lower bound clears 0 on only two (A) and one (B) of five, so neither meets the declared rule. Exploratory C (B's probabilities + the gate, tau 0) is the highest on every partition: +0.031, +0.018, +0.064, +0.031, +0.063 (0.651 to 0.701). Reading: the decision layer helps a little and consistently, about +0.01 to +0.05, but five partitions of 598 children cannot confirm a gain that size.

### D53 — 2026-12-10 — Round 4: murmur envelope descriptors for the timing and shape heads (declared before any D53 result)
- **Why:** the evaluation deep dive shows wrong-type swaps (Holo → Early, Plateau → Decrescendo or Diamond, Mid spread across its neighbours) cost more than missed murmurs, and rare-class AUPRC is only 0.21 to 0.35, so no decision rule can fix the ranking. The research report (`agents/literature/reports/Rare murmur class fixes.md`, stage 3) recommends per-beat onset and offset gaps measured against the beat's own diastolic floor and active-span envelope shape, routed to timing and shape only, because earlier blocks (D44, D50 physics) that went to every task hurt pitch.
- **What is new against D50's physics block:** every descriptor is measured per beat against that beat's own diastolic background (floor + 3 dB), in two loudness envelopes (25-2,000 Hz and 25-400 Hz), then summarized by median and IQR over beats, per spot plus a copy of the loudest spot: 240 numbers (`code/analysis/round4/envelope_features.py`, output `results/experiments/round4/envelope_features.npz`; extracted from expert marks; labels never read).
- **Arm E (`code/analysis/round4/d53.py`):** C-simple's 17-setup menu and nested selection, unchanged, on X = C-simple's 3,340 numbers + the 240 descriptors, for timing and shape only. Missing values (none were found) would be filled with the training median. Pitch, quality and grading keep C-simple's own predictions.
- **Contrast:** E − C-simple on the main score; paired child-level bootstrap, 2,000 resamples, seed 0; expert marks on primary, rep1, rep2, rep3 and rep4.
- **Decision rule (one contrast, 95% intervals):** Better if the 95% lower bound is above 0 on all five partitions; Equivalent if the 90% interval lies inside ±0.03 on all five; harm flag if timing's or shape's 95% upper bound is below 0 on at least two partitions; otherwise Inconclusive.
- **Named model:** unchanged unless E is Better (then C-simple + envelope block for timing and shape). Interactions with D52's arms are exploratory only.
- **Stated prior:** the D50 physics block changed nothing (B − A −0.010 to +0.007). The new block differs mainly in measuring against each beat's own background; the expected gain is 0 to +0.02 on the main score, so Inconclusive or Equivalent is the likely verdict.

### D54 — 2026-12-11 — Round 4: train on all 942 public children with spot-pooled features (declared before any D54 result)
- **Why:** the student asked why the rest of CirCor is not used. The 344 public children without all four spots add 59 murmur children, including +5 Mid-systolic, +39 Plateau, +25 Blowing and +18 Early (40 to 55% more of the rare classes). D44 added them by filling missing spots with the training mean, which blurs the four-slot layout; alone they gave −0.014 on primary. Here the layout itself no longer depends on which spots exist.
- **Features (`code/analysis/round4/pooled_features.py`, `results/experiments/round4/pooled_features.npz`):** C-simple's 835 numbers per recording, re-implemented and checked against the grid cache (largest difference 4e-6), averaged per spot, then the mean and the maximum over the spots each child has, plus the spot count: 1,671 numbers. Expert heartbeat marks; labels never read.
- **Arms (`code/analysis/round4/d54.py`), C-simple's 17-setup menu and nested selection unchanged:**
  - **S0:** training = the four-spot outer-training children only, pooled features. Isolates the feature change.
  - **S:** training = S0 + the 344 other children whose outer fold is not the test fold (the project's grouped folds, so both visits of one child stay together). They are never in an inner validation fold; one who shares a group with an inner-validation child is left out of that inner fit.
  - Test children are the four-spot children of each outer test fold, exactly as C-simple.
- **Contrasts (`code/analysis/round4/d53_d54_readout.py`):** **S − C-simple** on the main score is the one confirmatory contrast. S − S0 (the extra children) and S0 − C-simple (pooling) are explanatory. Paired child-level bootstrap, 2,000 resamples, seed 0; expert marks on primary, rep1, rep2, rep3, rep4.
- **Decision rule (95% intervals):** Better if the lower bound is above 0 on all five partitions; Equivalent if the 90% interval lies inside ±0.03 on all five; harm flag if any task's 95% upper bound is below 0 on at least two partitions; otherwise Inconclusive.
- **Named model:** unchanged unless S is Better.
- **Stated prior:** pooling drops the per-spot layout and the "heard at how many spots" signal, which helps grading and pitch, so S0 will likely lose a little (−0.01 to −0.03). The extra children should help timing, shape and quality more than they did in D44; S − C-simple is most likely Inconclusive.

### D55 — 2026-12-11 — Round 4: small neural networks on reduced inputs (declared before any D55 result)
- **Why:** the student wants to try neural networks (CNN, later transformers), and to reduce the features first so a network with few weights can learn from 598 children. Earlier networks ran on raw spectrograms or pretrained embeddings and lost to C-simple: a from-scratch CNN 0.564 (D31), a 5-CNN ensemble 0.617 (D43), C's one-hidden-layer MLP chosen in 2 of 90 choices (D34, D38). None started from C-simple's compact band-by-phase features.
- **Input:** C-simple's features, expert marks, 4 spots x 835. Per spot these are a 4-channel 8-band x 26-slice grid (median and IQR of absolute and heart-sound-relative band energy) plus 3 extras.
- **Arms (`code/analysis/round4/d55.py`):**
  - **N1, reduce then a small network:** PCA (16, 32 or 64 components) or the top 64 or 256 features by ANOVA F-score, both fitted on training children only; then one hidden layer of 32 units, dropout 0.3; weight decay 0.001 or 0.01 (10 setups).
  - **N2, a small 1-D CNN over the 26 time slices:** the 32 band rows are the input channels; two convolutions of 8 channels, kernel 3, each followed by max-pooling; the same weights for all four spots; spot outputs side by side, plus the extras, into a linear layer; weight decay 0.001 or 0.01 (2 setups). A 2-D version and 16 channels took 60 to 240 s per fit and were dropped before any result.
  - **Both:** z-scored inputs, class-weighted cross-entropy, Adam (learning rate 0.003), full batch, fixed epochs (N1 300, N2 200; no early stopping, since there are too few children to spare), probabilities averaged over 5 random starts. The setup is chosen per outer fold by pooled inner macro recall, ties to the earlier setup, the same as C-simple. Timing, shape, pitch and quality.
- **Contrasts (`code/analysis/round4/d55_readout.py`):** **N1 − C-simple** and **N2 − C-simple** on the main score are confirmatory. N2 − N1 is explanatory. Paired child-level bootstrap, 2,000 resamples, seed 0, on all five partitions.
- **Decision rule (95% intervals):** Better if the lower bound is above 0 on all five partitions; Equivalent if the 90% interval lies inside ±0.03 on all five; harm flag if any task's 95% upper bound is below 0 on at least two partitions; otherwise Inconclusive. The named model is unchanged unless an arm is Better.
- **Stated prior:** N1 lands near C-simple (−0.03 to +0.01), since PCA → LDA is already C-simple's best family. N2 is likely a little lower. The most likely verdict is Inconclusive for both. Either way it shows whether a network on reduced features closes the gap to the linear models, which is what more data would have to build on.

### D56 — 2026-12-11 — Round 4: the D55 networks with a head start from outside recordings (declared before any D55 or D56 result)
- **Why:** the student asked to work the newly downloaded outside datasets into the models. None has CirCor's timing, shape, pitch or quality labels, so they can only help indirectly: by pretraining a network's first layers, or by learning the feature reduction from more recordings. D55's networks are the natural test bed, since they learn from scratch on 598 children.
- **Outside data (`docs/external_datasets.md`; features by `code/analysis/round4/outside_features.py`):** every usable recording of PhysioNet 2016, ZCHSound, PASCAL, Yaseen and BMD-HS (7,053; HLS-CMDS left out as a manikin). Same steps as D45: resampled to 4 kHz, beats found by the trained finder fitted on 1,200 CirCor recordings with the experts' marks (heartbeat marks only, no murmur labels), then C-simple's 835 numbers per recording. Recordings with no beat found are dropped. Each dataset is z-scored on its own. Pretraining labels: abnormal or murmur vs normal per dataset (PASCAL artifact, extra-sound and unlabelled recordings have none).
- **Arms (`code/analysis/round4/d56.py`):**
  - **P2:** N2's 1-D CNN, with its two convolution layers pretrained on the outside recordings (one binary head per dataset, class-weighted within each dataset, 150 full-batch epochs, Adam 0.003, weight decay 0.001, one pretrained encoder per random start). Fine-tuning on each CirCor task is exactly N2: same menu, epochs, learning rate and selection. Only the starting weights differ.
  - **P1:** N1's small network on a PCA learned from the outside recordings: one PCA over the 835 per-recording numbers, fitted once without labels, k components per spot, the four spots side by side. Menu k ∈ {8, 16} x weight decay {0.001, 0.01}; the rest is N1.
  - The pretraining and the PCA use no CirCor child and no CirCor label, so they are fitted once and shared by every fold.
- **Contrasts (`code/analysis/round4/d56_readout.py`):** **P1 − C-simple** and **P2 − C-simple** on the main score are confirmatory. **P1 − N1** and **P2 − N2** are explanatory and answer the student's question directly: did the outside data help the network? Paired child-level bootstrap, 2,000 resamples, seed 0, five partitions.
- **Decision rule:** the same as D55 (Better if the 95% lower bound is above 0 on all five partitions; Equivalent if the 90% interval is inside ±0.03 on all five; harm flag as before; otherwise Inconclusive). The named model is unchanged unless an arm is Better.
- **Stated prior:** the outside labels are normal vs abnormal, mostly from adults and other stethoscopes, so pretraining mainly teaches "murmur or not", which the presence head already does well. P2 − N2 is expected to be small and positive (0 to +0.02), largest for shape and quality; P1 − N1 about 0. P1 and P2 against C-simple are most likely Inconclusive.

### D57 — 2026-12-11 — Round 4: networks as a member of the linear menu, a residual network, TabICL for every child, and the P1 control (declared before any D57 result)
- **Why:** the student asked for deep research on the best way to combine feature reduction with networks while using the new data, including missing labels and cleaning (`agents/literature/reports/Feature reduction networks and missing labels.md`). Its main points: at about 500 children a tuned logistic regression is hard to beat, so a network should be blended with the linear models or start from the linear answer; a tabular foundation model run at defaults is the main alternative learner; outside heart-sound data has no published case of helping CirCor's timing, shape, pitch or quality; noisy labels should be flagged, not deleted.
- **Not blind:** the primary-partition results of N1 (0.606; quality 0.648 against C-simple's 0.621) and P1 (0.557), and part of N2 and P2, were seen before this was written, and B1 was chosen partly because N1 did well on quality there. The confirmatory rule needs all five partitions, four of which were unseen.
- **Arms (`code/analysis/round4/d57.py`; readout `code/analysis/round4/d57_readout.py`):**
  - **B1 (confirmatory):** the equal average of C-simple's and N1's outer-test probabilities, then the most likely class. Nothing is fitted.
  - **R (confirmatory):** a residual network. The top 128 or 256 F-score features (fitted on training children); a frozen class-weighted L2 logistic regression (C = 0.01) on them; plus a 32-unit network whose output starts at zero and is added to the regression's scores. 10 random starts; weight decay 0.03 or 0.1 (N1 chose its top weight decay in 17 of 20 slots); Adam 0.003, 300 epochs; menu choice by inner macro recall as in C-simple.
  - **T (confirmatory):** TabICL 2.2.1 (defaults, random_state 0, CPU; already on disk since D50 R3) on every child, Normal included, with the top 100 F-score features fitted on the training children. It is trained without class weights, so its probabilities are divided by the training class shares and renormalised (logit adjustment, tau = 1).
  - **Explanatory:** B2 (C-simple + N1 + N2), B3 (C-simple + T); **P1c**, D56's P1 with the per-spot PCA fitted on the training children instead of the outside recordings, so that **P1 − P1c** is the effect of the outside data alone and **P1c − N1** the effect of the per-spot design; a table of children C-simple gets right, N1 gets right, both or neither, per task and class (`results/tables/round4/d57_agreement.csv`).
  - R and P1c save their inner out-of-fold probabilities, so later blends can fit a weight without touching test folds.
- **Decision rule:** the same as D55, applied to B1, R and T separately (Better if the 95% lower bound is above 0 on all five partitions; Equivalent if the 90% interval lies inside ±0.03 on all five; harm flag; otherwise Inconclusive). The named model is unchanged unless an arm is Better.
- **Missing labels and cleaning in this round:** missing labels stay missing (each task trains only on children with that label, as since D4); the 344 partial-spot children are tested by D54; outside data enters only through D56 and this P1 control. Label cleaning (cleanlab flag-and-review) and a recording-quality check are listed as the next explanatory steps, not run here.
- **Stated prior:** B1 +0.00 to +0.02, R about C-simple (−0.01 to +0.01), T −0.02 to +0.03 with gains in timing; most likely all three Inconclusive. P1 − P1c negative (the outside data hurt the PCA), P1c − N1 near 0.

### D58 — 2026-12-11 — Round 4: more children, all labels at once, outside recordings that look like CirCor, and cleaner labels (declared before any D58 result)
- **Why:** the student asked to keep testing and refining the methods with more data. The research report (`agents/literature/reports/Feature reduction networks and missing labels.md`) ranks CirCor's own 344 partial-spot children and its other labels above outside data, and recommends flagging suspect labels instead of deleting them in rare classes. A new audit (`code/analysis/round4/outside_audit2.py`, `results/tables/round4/outside_domain_audit.csv`) found that a linear model tells every outside dataset from CirCor on raw features (AUROC 0.97 to 1.00). Most outside recordings are nearly empty above 400 to 900 Hz, where CirCor still has sound, so outside data enters only on its own head, after per-dataset z-scoring, and only for the half of recordings most like CirCor. After per-dataset z-scoring, gradient-boosted trees still tell every dataset from CirCor (AUROC 0.998 to 1.00), and the median out-of-fold chance of looking like CirCor is 0.002 or less in every dataset, so even the kept half is far from CirCor. MRo is a check on whether that distance makes outside data useless, not a bet that it helps.
- **Not blind:** a 117-child random check of MR on the primary data (not a partition fold) was seen while timing the code: timing 0.585, shape 0.753, pitch 0.68, quality 0.647. D57's T arm had started on primary; none of its results were read.
- **Arms (`code/analysis/round4/d58.py`; readout `code/analysis/round4/d58_readout.py`):**
  - **MR (confirmatory):** multi-task residual network on all 942 children (D54's pooled features, top 256 by presence F-score). Six tasks: timing, shape, pitch, quality, grading, presence. Each has a frozen class-weighted L2 logistic regression (C = 0.01) base plus a zero-start head on one shared 64-unit layer. A missing label adds no loss. 10 random starts; weight decay 0.03 or 0.1 picked per outer fold by mean inner macro recall on the four main tasks; inner folds and blocking as D54; test children are the 598 four-spot children.
  - **CL (confirmatory):** C-simple after confident-learning cleaning (Northcutt et al. 2021). In each outer training set, 5-fold out-of-fold class-weighted L2 LR (C = 0.01) flags children whose most likely confident class is not their label. They leave training only if their class has at least 40 training children, and stay in inner validation with their given label. Flags use the whole outer training set, so they carry a little information from inner-validation labels into the inner choice (not into the test fold). Flagged children are saved for the student to review by ear.
  - **B4 (confirmatory):** equal average of C-simple's and MR's probabilities.
  - **Explanatory:** MRo − MR (MR plus outside recordings with a 0/1 label and CirCor-likeness at or above the median, on a separate normal/abnormal head with weight 0.2, entered as one-spot children after per-dataset z-scoring); MR − R (D57; more children and multi-task); flags per class (`d58_flags.csv`); C-simple per-class recall by recording-quality third, using the share of each recording left unmarked by the annotators (`d58_quality.csv`).
- **Decision rule:** as D55 and D57, applied to MR, CL and B4 separately. The named model is unchanged unless an arm is Better.
- **Stated prior:** MR −0.02 to +0.02; CL −0.01 to +0.01 (the flags fall mostly in Normal and the largest attribute class); B4 0 to +0.02; MRo − MR −0.01 to 0; all three confirmatory arms most likely Inconclusive.

### D59 — 2026-12-12 — Round 4: the Jordan regurgitation dataset next to CirCor (declared before any D59 result; descriptive)
- **Why:** the student asked for more data. The Jordan regurgitation dataset (Fraiwan, Ibnian and Haider, Mendeley Data, DOI 10.17632/jfbdvjw6sf.1, 52 MB) was downloaded on 2026-12-12 into the git-ignored `data/external/datasets/jordan_regurg/`. It has 100 patients at the four CirCor spots (400 recordings), recorded with a Littmann 3200 at 4 kHz, the stethoscope and rate CirCor used. Findings per recording: normal 230, mitral regurgitation 68, tricuspid regurgitation 84, aortic regurgitation 17, metal valve 1 (left out). Every other outside dataset was separable from CirCor (D58), so the question is whether the same stethoscope closes that gap.
- **Checks (`code/analysis/round4/jordan_audit.py`):** domain AUROC raw and after per-source z-scoring, per-spot raw AUROC, band loudness, CirCor-likeness, all as in `outside_audit2.py`; transfer: D45's recording-level models trained on CirCor alone score each Jordan recording; AUROC of p_murmur for regurgitation vs normal recordings with a patient bootstrap 95% interval; share of MR and TR recordings predicted Holo, Plateau and Blowing, next to normal recordings. No setting is tuned on Jordan.
- **Use:** descriptive only; it does not change the named model. If z-scored domain AUROC is below 0.9, Jordan becomes a candidate outside-data arm in a later declared experiment.
- **Stated prior:** raw domain AUROC above 0.9 (adults, another hospital), z-scored lower than the other datasets but above 0.9; regurgitation vs normal AUROC 0.6 to 0.8; MR and TR predicted Holo more often than normal recordings.
- **Result (2026-12-12, `results/tables/round4/jordan_domain_audit.csv`, `jordan_transfer.csv`):** the same stethoscope does not close the gap. Domain AUROC 0.998 raw and 0.999 after z-scoring (per spot 0.99 to 1.00); median CirCor-likeness 0.0. Jordan recordings are about as loud as CirCor below 150 Hz but 10 to 33 dB quieter in every band above it (900 to 1400 Hz: −90.3 vs −59.5 dB), likely a different filter mode or gain on the stethoscope. CirCor-trained models do not find regurgitation: AUROC for regurgitation vs normal recordings 0.405 (95% interval 0.343 to 0.467; MR 0.468, TR 0.329, AR 0.531), and almost no MR or TR recording is called Holo (1.5% and 0%). Every stated prior except "raw AUROC above 0.9" was wrong. Jordan is not a candidate outside-data arm; it is a case where the model's features fail on a new site, which belongs in the limitations section.

### D60 — 2026-12-12 — Research-grade gaps: label ceiling, detection vs description, intervals with refit variance (declared before any D60 result; descriptive)
- **Why:** the research-grade audit (`agents/literature/reports/Research grade audit and future work.md`, ranks 1 and 5 and the first uncertainty point) lists three cheap gaps that reuse saved predictions. None of them changes a verdict or the named model.
- **Code:** `code/analysis/round4/d60.py`; tables in `results/tables/round4/d60_*.csv`. C-simple = the expert-marks reference cell (`cref.ref_cell("expert")`), outer-test predictions on all five partitions.
- **1. Label ceiling (`d60_label_ceiling.csv`):** children with two visits in the 598-child cohort (two patient_ids sharing a group_id; CC2014 and CC2015, about a year apart). For grading, timing, shape, pitch, quality: Cohen's κ between the two visits' labels (label vs label), and between C-simple's prediction and the label at the same visit (model vs label, both visits pooled), on the same children. Bootstrap over children (2,000, seed 0) for the difference model κ − label κ. Also model-vs-label κ on the whole cohort. Read: if model κ is near label κ, the remaining error is mostly the labels' own instability (visits a year apart also mix in real change, so label κ is a rough ceiling, not an inter-rater κ).
- **2. Detection vs description (`d60_detect_describe.csv`):** per task and partition: murmur sensitivity (a true murmur child predicted as any murmur class), false-alarm rate (true Normal predicted as a murmur class), and description score = macro recall over the murmur classes among true-murmur children the model called a murmur (chance 1/number of murmur classes). For quality also plain accuracy among detected murmurs, the number closest to Wu's oracle-filtered two-class quality. 95% child-group bootstrap intervals on primary; range over five partitions.
- **3. Intervals with refit variance (`d60_pooled_contrasts.csv`):** for C-simple's main score and every confirmatory contrast already read (D46 deployable and oracle, D50 C1 and C2 on their murmur-only scale, D51 A, B, C on their declared scales, D52 A and B on the main score): mean over partitions, and a total interval mean ± 1.96 × sqrt(mean within-partition SE² + between-partition variance), with within SE = interval width / (2 × z) from each stored interval. Partitions share the same children, so this is a rough widening, not a meta-analysis.
- **Stated prior:** model κ below label κ on every task but within about 0.1 on pitch and grading; description scores above chance on pitch, shape and timing but near chance on quality; quality accuracy given detection near 0.55 to 0.65, below Wu's 73.2; pooled intervals about 1.3 to 2 times wider than single-partition ones, and no pooled contrast with a lower bound above 0 except possibly D51 A.
- **D60 result (2026-12-12; `results/tables/round4/d60_*.csv`, log `results/run_logs/round4/d60.log`):**
  - **Label ceiling:** only 29 children (28 for quality) have two visits, both with four spots, inside the cohort, so every interval is wide (about ±0.22). On them, C-simple agrees with the label about as well as the label agrees with itself a year later: κ model vs label minus κ label vs label = −0.048 grading, −0.001 timing, +0.022 shape, +0.079 pitch, +0.025 quality (label κ 0.46 to 0.71). On the whole cohort model κ is 0.51 to 0.62. The data cannot show any gap between the model and this rough label ceiling. Prior (model below label on every task) was wrong.
  - **Detection vs description (primary, 95% intervals):** murmur sensitivity 0.76 to 0.86, false alarms 5% to 15%. Among murmurs the model detected, description macro recall: grading 0.900 [0.835, 0.955] (chance 0.5), pitch 0.799 [0.726, 0.873], shape 0.596 [0.493, 0.692], timing 0.574 [0.475, 0.689] (chance 0.33), quality 0.592 [0.487, 0.693] (chance 0.5). Quality accuracy among detected murmurs 0.622 [0.522, 0.718], below Wu's oracle-filtered 73.2. The low murmur-only quality score (0.459) comes mostly from murmurs called Normal (28 of 118), not from describing them at chance.
  - **Pooled over partitions:** C-simple main score 0.637 [0.592, 0.682] (five partitions, range 0.625 to 0.645). The between-partition spread widens contrast intervals by 1.1 to 2.1 times. Only D51 A − C-simple keeps a lower bound above 0: +0.042 [+0.003, +0.081]. D46 deployable +0.026 [−0.040, +0.091]; D52 A +0.029 [−0.015, +0.073]; D52 B +0.021 [−0.016, +0.059]. This is a post-hoc look at nine contrasts and does not change any declared verdict; it marks D51 A (gate + τ + joint decoding) as the best-supported candidate for a fresh, single declared confirmation.

### D61 — 2026-12-13 — One fresh confirmation of D51 Step A on a new partition (declared before rep5 has any model output)
- **Why:** D60 pooled every confirmatory contrast over partitions, and only D51 Step A − C-simple kept a lower bound above 0 (+0.042 [+0.003, +0.081]). That look was post hoc over nine contrasts, so it needs one fresh, single, declared test. Under the D51 rule, Step A missed Better only because of rep3 (+0.019 [−0.004, +0.042]).
- **New partition rep5:** made on 2026-12-13 02:32 with the same code and rule as rep1 to rep4 (`heart_murmur.support.data.splits --rank 5`; label counts only, no model output): seed 62, imbalance 0.355, in `data/splits_rep5/`. No model has been fitted or scored on it. Pipeline `results/run_logs/round4/rep5_pipeline.sh`: D42 finder marks cross-fitted on rep5 folds, features, then C-simple's 17-setup nested fit with the trained finder ("plain"), all unchanged code.
- **Arm (`code/analysis/round4/d61.py`):** D51 Step A exactly as declared in D51 and implemented in `code/analysis/overnight/round3/chain.py` (presence gate at 0.5, τ 1.5 among murmur classes, joint timing × shape decoding with λ ∈ {0, 0.5, 1} chosen on inner out-of-fold predictions). No setting changes.
- **One confirmatory contrast:** Step A − C-simple (trained finder) on the main score, rep5 only, stratified child bootstrap (2,000, seed 0). **Confirmed (Better)** if the 95% lower bound is above 0; otherwise **Not confirmed**. Equivalence is not tested (D38: a ±0.03 margin is almost never reachable at this size).
- **Descriptive:** per-task differences on rep5; the same contrast on all six partitions pooled as in D60 (`d61_pooled.csv`).
- **If confirmed:** Step A becomes the named model's decision step ("C-simple + A"), reported with the honest history (chosen after seeing primary to rep3; passed on rep4 and rep5, which were made after it was fixed; failed on rep3).
- **Stated prior:** difference +0.02 to +0.05; about a 60% chance that the lower bound clears 0, since four of five earlier partitions did.
- **D61 result (2026-12-15; `results/tables/round4/d61_contrast.json`, `d61_pooled.csv`, log `results/run_logs/round4/d61.log`): confirmed (Better).** On rep5, Step A − C-simple = **+0.033, 95% interval [+0.014, +0.055]** (90% [+0.016, +0.052]). Per task: timing +0.008, shape +0.052, pitch +0.032, quality +0.042. Pooled over six partitions +0.040 [+0.003, +0.077]. By the rule declared before rep5 had any model output, the named model becomes **C-simple + Step A** (presence gate at 0.5, τ 1.5 among murmur classes, joint timing × shape decoding). Honest history to report with it: the ingredients were chosen after seeing primary to rep3; it cleared 0 on rep4 and rep5, both made after it was fixed, and missed on rep3 (+0.019 [−0.004, +0.042]). All partitions reuse the same 568 children, so this confirms stability to the split, not performance on new children.

### D53 to D58 — results (recorded 2026-12-15; readouts finished 2026-12-13)
Main score difference from C-simple (expert marks), range over the five partitions, and how many 95% lower bounds are above 0. Tables: `results/tables/round4/d53_d54_contrasts.csv`, `d55_contrasts.csv`, `d56_contrasts.csv`, `d57_contrasts.csv`, `d58_contrasts.csv`.

| Arm | Difference, min to max (mean) | Lower bound above 0 | Verdict |
|---|---|---|---|
| D53 E, envelope descriptors for timing and shape | +0.009 to +0.031 (+0.017) | 2 of 5 | Inconclusive |
| D54 S, all 942 children, pooled features | +0.004 to +0.054 (+0.031) | 2 of 5 | Inconclusive |
| D55 N1, small MLP | −0.039 to −0.020 (−0.030) | 0 of 5 | Inconclusive, harm flag |
| D55 N2, 1-D CNN | −0.059 to −0.013 (−0.041) | 0 of 5 | Inconclusive, harm flag |
| D56 P1, outside-data PCA then MLP | −0.087 to −0.052 (−0.075) | 0 of 5 | Inconclusive, harm flag |
| D56 P2, CNN pretrained on outside data | −0.067 to −0.017 (−0.040) | 0 of 5 | Inconclusive, harm flag |
| D57 B1, C-simple + N1 | −0.003 to +0.024 (+0.009) | 0 of 5 | Inconclusive |
| D57 R, residual network | +0.022 to +0.031 (+0.026) | 0 of 5 | Inconclusive |
| D57 T, TabICL on every child | +0.018 to +0.039 (+0.029) | 0 of 5 | Inconclusive |
| D58 MR, multi-task residual network on 942 children | +0.041 to +0.072 (+0.054) | 3 of 5 | Inconclusive |
| D58 CL, C-simple after label cleaning | −0.011 to +0.033 (+0.016) | 1 of 5 | Inconclusive |
| **D58 B4, average of C-simple and MR** | **+0.042 to +0.070 (+0.054)** | **5 of 5** | **Better** |

- **B4 is the first arm to pass the five-partition rule.** It beat the stated prior (0 to +0.02), so the prior was wrong. By D58's rule B4 becomes the named model on expert marks. D61 separately confirmed Step A on finder marks; the two have not been compared or combined.
- **Cautions:** three confirmatory arms in D58 each used 95% intervals with no correction across arms; about a dozen arms were tried in Round 4 in total; a 117-child check of MR on primary was seen before the run; every partition reuses the same 568 children. B4 needs one fresh confirmation, as D51 A got.
- **What did not work:** networks on their own, and anything learned from outside recordings (P2 − N2 averages +0.001; MRo − MR averages −0.001; P1 − P1c averages −0.016).

### D62 — 2026-12-15 — One fresh confirmation of B4 on partition rep6 (declared before any rep6 split, model or score exists)
- **Exploratory look first (`code/analysis/round4/d62_explore.py`, `results/tables/round4/d62_explore.csv`; expert marks, the five partitions already seen):** adding D51's Step A to B4 does nothing (B4A − B4 mean −0.001, −0.015 to +0.017, no lower bound above 0). Step A alone on expert marks gains less than on finder marks (mean +0.030, 2 of 5 lower bounds above 0). λ came from C-simple's inner folds, because MR saved no inner-fold probabilities. So B4 goes forward alone.
- **Contrast (the only confirmatory one):** B4 − C-simple, main score, expert marks, partition rep6 (rank 6 by label counts only, same splitter as rep3 to rep5). B4 is D58's: equal average of C-simple's and MR's probabilities, highest probability wins. Nothing in either model changes.
- **Interval:** paired stratified child bootstrap, 2,000 resamples, seed 0, 95%.
- **Rule:** Confirmed if the 95% lower bound is above 0; otherwise Not confirmed, and D58's five-partition result is reported beside it either way.
- **Stated prior:** +0.03 to +0.06; about an 85% chance of confirming.
- **Limit:** rep6 reshuffles the same 568 children, so this tests stability to the split, not performance on new children.
- **Code:** `code/analysis/round4/d62.py`, run by `results/run_logs/round4/rep6_pipeline.sh`.

### D63 — 2026-12-15 — B4 without expert heartbeat marks at test time (declared before any D63 result; D62 still running)
- **Why:** B4 has only been tested with expert marks, which a new patient would not have. The final model has to run on sound alone.
- **Arm B4f:** equal average of C-simple on trained-finder marks (D42 "plain", saved) and MRf. MRf is D58's MR with one change: the 598 four-spot children's pooled features come from the cross-fitted finder marks. The 344 partial-spot children are only ever trained on, so they keep expert marks. That mixes two sources of marks in training and could cost some accuracy.
- **Contrast (one, confirmatory):** B4f − C-simple (finder marks), main score, on all six finished partitions: primary and rep1 to rep5. rep5 has not been scored by any B4 variant.
- **Rule:** Better if the 95% lower bound is above 0 on all six; Equivalent if the 90% interval is inside ±0.03 on all six; otherwise Inconclusive. Paired stratified child bootstrap, 2,000 resamples, seed 0.
- **Explanatory:** B4f − Step A (the D61 model, finder marks), to choose between the two confirmed improvements; MRf − C-simple.
- **What follows:** if Better, B4f is the model for the paper, unless Step A beats it in the explanatory contrast. If not, Step A stays the named model on finder marks and B4 is reported as needing expert marks.
- **Stated prior:** +0.02 to +0.05 on average; about a 45% chance that all six lower bounds clear 0, and about a 55% chance of Inconclusive.
- **Code:** `code/analysis/round4/d63.py`, run by `results/run_logs/round4/d63_chain.sh`.
- **Result (2026-12-21 07:03, `results/tables/round4/d63_contrasts.csv`, `d63_verdict.json`): Inconclusive.** B4f − C-simple (both on finder marks): +0.040 [+0.019, +0.062] primary, +0.046 [+0.020, +0.074] rep1, +0.051 [+0.029, +0.073] rep2, +0.026 [+0.006, +0.045] rep3, +0.042 [+0.015, +0.066] rep4, +0.028 [−0.0005, +0.057] rep5. Five of six lower bounds are above 0; rep5 misses by 0.0005. Explanatory: B4f − A averages −0.002 (−0.009 to +0.008, no lower bound above 0), so the two finder-mark models are level; MRf − C-simple averages +0.054 with 5 of 6 lower bounds above 0. The run was restarted twice after sleep and reboots; each restart redid any unfinished partition, with the code and seeds unchanged.
- **What follows (as declared):** Step A stays the named model on finder marks, and B4 is reported as needing expert marks. The stated prior (about 45% Better) was close; the miss is a near-miss, but the rule is applied as written.

### D64 — 2026-12-15 — Exploratory screen: TabICL as a third member of B4 (not confirmatory; saved predictions, five seen partitions)
- **Result (`code/analysis/round4/d64_explore.py`, `results/tables/round4/d64_explore.csv`):** the equal average of C-simple, MR and TabICL minus B4 is +0.004 on average (−0.004 to +0.009), with no lower bound above 0. MR + TabICL minus B4 is +0.011 (−0.009 to +0.019), also with none.
- **Decision:** no fresh confirmation run. B4 keeps its two members.
- **Next experiments, ranked by the research notes (`agents/literature/research_notes/Murmur data and model next steps/data_and_models.md`):** resample heartbeats and drop spots while training MR; a spot-and-beat presence model for missed murmurs; extra MR targets (audible spots, loudest spot, ordered pitch). The notes give each at most a 20% chance of confirming. No new public dataset with timing, shape, pitch or quality labels was found.
- **D62 result (2026-12-15; `results/tables/round4/d62_contrast.json`, log `results/run_logs/round4/rep6_pipeline.log`): Confirmed.** On rep6, B4 − C-simple = **+0.063, 95% interval [+0.036, +0.092]** (B4 0.696, C-simple 0.634; corrected 2026-12-21 from 0.697, a rounding slip: the value is 0.6965). Per task: timing +0.067 [−0.004, +0.138], shape +0.102 [+0.035, +0.176], pitch +0.036 [−0.008, +0.079], quality +0.046 [+0.002, +0.091]. All five outer folds favored B4 (+0.021 to +0.130). B4 is the named model on expert marks, with its lower bound above 0 on six of six partitions. The limit stated above still holds: the same 568 children.

### D65 — 2026-12-21 — Screening view and baseline contrasts for B4 (descriptive; saved predictions only, no refit)
- **Why:** the DPH 2027 extended abstract needs numbers a public-health reader looks for (murmur detection) and B4 against the published recipe on every partition where that recipe ran. Nothing here changes a verdict.
- **Definitions:** P(murmur) = 1 − mean over timing, shape, pitch and quality of P(Normal). AUROC against the presence label (118 murmur, 465 no-murmur children); sensitivity and specificity at P(murmur) ≥ 0.5. Expert marks; partitions primary, rep1 to rep4 and rep6 (rep5 has no expert-mark B4). This is not the D60 definition (which counted a murmur called Normal by each task head separately), so its "missed" share differs.
- **Results (`code/analysis/round4/d65_screening.py`; `results/tables/round4/d65_detection.csv`, `d65_baseline.csv`, `d65_per_class.csv`):** B4 AUROC mean 0.963 (0.957 to 0.967), C-simple 0.949 (0.936 to 0.959). On rep6, B4 0.967 [0.949, 0.983], sensitivity 0.932, specificity 0.873. B4 − B0-cw on the main score: +0.230 [+0.194, +0.265] primary, +0.225 [+0.189, +0.263] rep1, +0.213 [+0.174, +0.254] rep2.
- **Addition (2026-12-21, same day, no refit):** `d65_missed.csv` adds, per task head, the share of murmur records whose predicted class is Normal, and its mean over the four tasks. Six-partition mean: B4 0.150, C-simple 0.171, MR 0.110, B0-cw 0.412 (three partitions). This replaces the unsaved "about 16%" figure in the CinC drafts. All D65 tables are now saved at full precision, because 4-decimal values left two roundings ambiguous.
