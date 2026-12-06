# Model C-simple: exact pipeline, design choices, variants and diagnostics

All sources are local files in the project root `D:/Connor's_Drive/heart-murmur/` (paths below are relative to it). Every number names the file it came from. "Main score" = mean macro recall (UMS, balanced accuracy) over timing, shape, pitch and quality; grading is reported separately. Chance main score = 0.271. CIs are paired child-level bootstrap (2,000 draws, seed 0) unless stated.

Out of scope here (pointers only): the D1-D50 chronology of non-C-simple models (B0, B1, M, CNN arms), the per-cell details of the D46 grid, and Round 2 (D50). They appear below only where they touch C-simple.

---

## Q1. What is the exact C-simple pipeline, step by step (code/model_c_simple/model_c_simple.py)?

### Takeaway
C-simple = hand-built heartbeat-cycle features (8 frequency bands x 26 phase-normalised bins x 2 dB views, summarised by median + IQR across beats, plus 3 scalars = 835 per recording, 4 spots concatenated = 3,340 per child), fed to a 17-setup menu of strongly regularised linear classifiers (L2 LR, L1 LR, PLS-DA + LR, PCA + LDA), chosen per task and outer fold by 5 x 4 nested cross-validation grouped by child, scored by pooled inner macro recall with ties to the earlier menu entry. It is entirely scikit-learn/scipy, deterministic, and its primary-partition output reproduces the saved C-simple predictions 2,917 of 2,917.

### Cited Findings

**0. Settings and partitions**
- The script `os.chdir`s to the project root and has one switch, `partition = "primary"`; the alternatives are `"rep1"` and `"rep2"`, which read folds from `data/splits_<partition>/` instead of `data/splits/` — [model_c_simple.py](code/model_c_simple/model_c_simple.py)
- The three partitions are the same children split differently (different seeds), i.e. a test of split sensitivity, not new data — [report.md §3.1](final_project/report.md)

**1. Data loading and cohort**
- `data/processed/patients.csv` is filtered to `has_all_four_spots == True`, sorted by `patient_id`; `data/processed/recordings.csv` is filtered to `is_primary_spot` and to those patients — [model_c_simple.py](code/model_c_simple/model_c_simple.py)
- Cohort: 598 patient records with all four spots (AV, PV, TV, MV), belonging to 568 distinct children; 30 children appear twice (2014 and 2015 campaigns), linked via CirCor's `Additional ID` — [report.md §2](final_project/report.md)
- Dataset: CirCor DigiScope v1.0.3 (PhysioNet 2022 Challenge training set), 942 patient records, 3,163 recordings, all 4 kHz, 5-65 s long (median 21.5 s), each with an expert segmentation `.tsv` marking S1, systole, S2, diastole — [report.md §2](final_project/report.md)
- Folds: `outer_folds.csv` (patient_id -> fold 0-4) and `inner_folds.csv` (outer_fold, inner_fold, patient_id) — [model_c_simple.py](code/model_c_simple/model_c_simple.py)
- Outer split: `StratifiedGroupKFold`, 5 folds grouped on child ID; the fold seed was chosen using label counts only so every class appears in every test fold; inner split: 4 grouped folds inside each outer training set; a child's four recordings and both visits always land in the same fold — [report.md §3.1](final_project/report.md)

**2. Labels**
- Five tasks with fixed class lists, class 0 always "Normal": grading [Normal, Soft, Loud]; timing [Normal, Early, Mid, Holo]; shape [Normal, Decrescendo, Diamond, Plateau]; pitch [Normal, Low, Medium, High]; quality [Normal, Blowing, Harsh]. Labels are read from columns `y_<task>_A` ("Formulation A"); any value not in the class list becomes -1 ("no label") and is excluded from training and scoring for that task — [model_c_simple.py](code/model_c_simple/model_c_simple.py)
- Excluded values: Unknown, and classes with one example (Crescendo, Late-systolic, Musical); per-task n = 583 or 584. Counts: Normal 465 in every task; grading Soft 73 / Loud 46; timing Early 41 / Mid 12 / Holo 65; shape Decrescendo 24 / Diamond 22 / Plateau 72; pitch Low 55 / Medium 33 / High 31; quality Blowing 53 / Harsh 65. A missing label is never turned into Normal — [report.md §2](final_project/report.md)
- 2,917 scored (visit, task) rows per model over the five tasks — [diagnostics README](results/tables/diagnostics/overnight/README.md)
- "Normal" means no systolic murmur; all 46 Loud murmurs are heard at all four spots, which is why grading is kept out of the main score — [report.md §1](final_project/report.md)
- No demographics (age, sex, height, weight) and not CirCor's `Outcome` field are model inputs — [report.md §2](final_project/report.md)

**3. Cleaning and band energies (`band_loudness`)**
- 4th-order Butterworth high-pass at 20 Hz, applied zero-phase with `sosfiltfilt` (no band-pass/low-pass; energy up to 2 kHz kept) — [model_c_simple.py](code/model_c_simple/model_c_simple.py)
- Peak normalisation: divide by max |x| (if > 0) — [model_c_simple.py](code/model_c_simple/model_c_simple.py)
- STFT via `scipy.signal.stft(x, fs, nperseg=160, noverlap=140, boundary=None, padded=False)`: 40 ms window, 5 ms hop at 4 kHz (25 Hz frequency resolution); power = |Z|^2 — [model_c_simple.py](code/model_c_simple/model_c_simple.py); [heartbeat_cycle_features.py](code/src/heart_murmur/methods/features/heartbeat_cycle_features.py)
- 8 bands, half-open [low, high) Hz: [25,80), [80,150), [150,250), [250,400), [400,600), [600,900), [900,1400), [1400,2000). Power summed over STFT bins inside each band, then `10*log10(E + 1e-10)` dB — [model_c_simple.py](code/model_c_simple/model_c_simple.py)

**4. Heartbeat cutting from expert segmentation (`heartbeats`)**
- Rows of the `.tsv` (start, end, label) with label in {1,2,3,4} (1 S1, 2 systole, 3 S2, 4 diastole) are kept (label 0 = unmarked is dropped). A beat is any 4 consecutive rows with labels exactly [1,2,3,4] whose boundaries are contiguous: `np.allclose(start[i+1:i+4], end[i:i+3], atol=0.03)` (gaps up to 30 ms tolerated). The scan slides one row at a time, so each marked S1 can start at most one beat — [model_c_simple.py](code/model_c_simple/model_c_simple.py)

**5. Beat checker (`plausible`) and edge rule**
- Keep a beat only if 0.05 s <= systole duration <= 0.6 s and 0.05 s <= diastole duration <= 1.6 s; additionally the beat must lie inside the STFT frame times (S1 start >= t[0] and diastole end <= t[-1]) to enter the feature grid — [model_c_simple.py](code/model_c_simple/model_c_simple.py)

**6. Phase binning (`slice_phase`), 3/12/3/8 = 26 bins**
- Each phase interval [start, end] is cut into n equal sub-intervals with `np.linspace(start, end, n+1)`; n = 3 (S1), 12 (systole), 3 (S2), 8 (diastole). Each bin value = mean of the band-dB frames whose centre time t lies in [edge_i, edge_{i+1}); if no frame falls in the bin, the frame nearest the bin midpoint is used. Bins stretch with heart rate ("bin 6 of systole = middle of systole") — [model_c_simple.py](code/model_c_simple/model_c_simple.py)
- Note: averaging is done on dB values (mean of log energies), not on linear power — [model_c_simple.py](code/model_c_simple/model_c_simple.py)

**7. Two views per beat**
- Absolute view: the 8 x 26 dB grid (relative to the recording peak, because of peak normalisation). Relative view: absolute minus, per band, the mean of that beat's 6 S1+S2 bins (3 S1 + 3 S2) — a murmur-to-heart-sound ratio in dB. Each beat yields a (2, 8, 26) array — [model_c_simple.py](code/model_c_simple/model_c_simple.py)

**8. Recording summary: median + IQR + 3 scalars = 835**
- Across the valid beats, `np.percentile(grids, [25, 50, 75], axis=0)`; feature vector = median (2x8x26 = 416, flattened in [view, band, bin] C-order) then IQR = q75 - q25 (416), then 3 scalars: `log1p(number of beats used in the grid)`, median beat length (diastole end - S1 start, s), median systole fraction (systole duration / beat length). 416 + 416 + 3 = 835. A recording with no valid beat gives 835 zeros — [model_c_simple.py](code/model_c_simple/model_c_simple.py)
- Quirk: the two duration scalars are computed over all *plausible* beats, including plausible beats that were excluded from the grid for running off the frame edges; `log1p(n)` counts grid beats only — [model_c_simple.py](code/model_c_simple/model_c_simple.py)
- Stored as float32 — [model_c_simple.py](code/model_c_simple/model_c_simple.py)

**9. Child row: 4 x 835 = 3,340**
- Spots concatenated in fixed order AV, PV, TV, MV; if a spot has more than one primary recording for the patient, their 835-vectors are averaged; a missing spot would stay all zeros (does not occur in the four-spot cohort) — [model_c_simple.py](code/model_c_simple/model_c_simple.py)
- Rationale: early fusion lets a linear model weight the same feature differently at each spot — [report.md §3.3](final_project/report.md); [decisions.md D34](docs/decisions.md)

**10. Standardisation (`standardize`)**
- Z-scoring (ZMUV) fitted on the training rows of each fit only: mean and std in float64, std < 1e-12 set to 1; centred values cast to float32 then divided by std and cast to float32 again. Applied inside every inner and outer fit — [model_c_simple.py](code/model_c_simple/model_c_simple.py)

**11. Class imbalance**
- `balanced_weights(y)`: sample weight = n / (K * n_c) (identical to sklearn `class_weight="balanced"`), used for L2 LR, L1 LR and the LR on PLS scores. PCA + LDA instead uses equal priors `priors = 1/K` (no sample weights) — [model_c_simple.py](code/model_c_simple/model_c_simple.py); [decisions.md D41](docs/decisions.md)
- If a training set contains only one class, that class is predicted for everyone — [model_c_simple.py](code/model_c_simple/model_c_simple.py)

**12. The 17-setup menu (in this exact order; order matters for tie-breaks)**
- L2 LR, C in {0.0003, 0.001, 0.003, 0.01, 0.03, 0.1}: `LogisticRegression(C=C, max_iter=3000)` (lbfgs, multinomial, default tol) — [model_c_simple.py](code/model_c_simple/model_c_simple.py)
- L1 LR, C in {0.01, 0.03, 0.1, 0.3}: `LogisticRegression(C=C, l1_ratio=1.0, solver="saga", max_iter=1000, tol=1e-2, random_state=0)` (multinomial saga; the loose tol and max_iter were a speed amendment) — [model_c_simple.py](code/model_c_simple/model_c_simple.py); [decisions.md D34 amendment](docs/decisions.md)
- PLS-DA + LR, k in {2, 4, 8, 16}: one-hot Y over the classes present, `PLSRegression(n_components=k, scale=False)` fitted on standardised X, X projected to k PLS scores, then `LogisticRegression(C=1.0, max_iter=3000)` with balanced sample weights — [model_c_simple.py](code/model_c_simple/model_c_simple.py)
- PCA + LDA, k in {16, 32, 64}: `PCA(n_components=k, random_state=0)` (default/randomised solver; seed fixed for determinism), then `LinearDiscriminantAnalysis(priors=equal)` (default svd solver); LDA predicts directly — [model_c_simple.py](code/model_c_simple/model_c_simple.py)
- Rationale per family: L2 = plain baseline with small weights (p >> n); L1 = a murmur may show in a few bins, so sparse weights; PLS-DA = neighbouring bins are redundant, compress into label-aligned directions; PCA + LDA = compress then model each class as a Gaussian cloud around its centre — [report.md §3.3](final_project/report.md); [decisions.md D39](docs/decisions.md)
- Shrinkage LDA on all 3,340 features (in the 13-family parent) was omitted because inner CV never chose it — [decisions.md D41](docs/decisions.md)

**13. Nested CV (5 outer x 4 inner, grouped by child)**
- For each task and outer fold k: outer training = children not in fold k with a label for the task; outer test = all children in fold k (only labelled ones are scored/saved). For each inner fold j (from `inner_folds.csv` for outer fold k): inner train = outer-train children not in j; inner validation = outer-train children in j. All 17 setups are fitted on each inner train and predict their inner validation — [model_c_simple.py](code/model_c_simple/model_c_simple.py)
- Selection score: macro recall on the 4 inner validation folds pooled (predictions concatenated), not the mean of per-fold scores. Macro recall = mean over classes present in y_true of tp/(tp+fn) — [model_c_simple.py](code/model_c_simple/model_c_simple.py)
- Tie-break: strict `>` comparison while scanning the menu in order, so the earliest setup wins ties (L2 before L1 before PLS before LDA; within a family the more regularised setting first for LR) — [model_c_simple.py](code/model_c_simple/model_c_simple.py); [report.md §3.3](final_project/report.md)
- The winner is refitted on all outer-training children and predicts the outer test fold once — [model_c_simple.py](code/model_c_simple/model_c_simple.py)
- Leakage checks in the project: a unit test confirms no child is in two folds and missing labels stay missing; scrambling outer-test labels leaves outer predictions unchanged; a synthetic "no murmur sound" control sits at chance — [report.md §3.1](final_project/report.md)

**14. Outputs**
- `results/experiments/simple_c/<partition>/predictions_one_file.csv` with columns patient_id, task, fold, y_true, y_pred, method, setting (2,917 data rows on primary); prints per-task macro recall, the main score (mean of pitch, quality, shape, timing) and the methods chosen per task — [model_c_simple.py](code/model_c_simple/model_c_simple.py); [predictions_one_file.csv](results/experiments/simple_c/primary/predictions_one_file.csv)
- The original D39 build also saved `choices.csv` (task, outer_fold, family, config, inner_val_score), `predictions.csv`, `config.yaml` per partition — [results/experiments/simple_c/](results/experiments/simple_c/primary/choices.csv)

**15. Primary-partition choices (choices.csv)**
- grading: pls_lr k=4, lr_l2 C=0.0003, pls_lr k=2, pls_lr k=2, lr_l1 C=0.1 (folds 0-4); pitch: pls_lr k=4, then k=2 x4; quality: lr_l1 C=0.3, lda k=32, lr_l1 C=0.3, lda k=16, lda k=32; shape: lda k=32, lr_l1 C=0.3, 0.1, 0.1, 0.3; timing: lr_l1 C=0.03, 0.03, lda k=32, lda k=64, lr_l1 C=0.3. Inner scores range 0.585 (timing f0) to 0.831 (grading f0) — [choices.csv](results/experiments/simple_c/primary/choices.csv)
- L2 LR was chosen in only 3 of 75 task x fold choices across the three partitions — [decisions.md D39](docs/decisions.md)

**16. Headline results**
- Primary: main 0.644 [0.606, 0.683]; grading 0.812, timing 0.588, shape 0.630, pitch 0.739, quality 0.621 — [numbers.json](final_project/figures/numbers.json); [report.md §4.1](final_project/report.md)
- Partitions: 0.644 (primary), 0.633 (rep1), 0.637 (rep2) — [numbers.json](final_project/figures/numbers.json); [decisions.md D39](docs/decisions.md)
- C-simple - B0-cw (published-method baseline with class weights) +0.188 [+0.147, +0.229]; C-simple - M (AST + attention network) +0.054 [+0.004, +0.103] primary, +0.044 [-0.011, +0.096] rep1, +0.039 [-0.016, +0.090] rep2 — reported as "at least as good as M, not shown better" — [numbers.json](final_project/figures/numbers.json); [decisions.md D39](docs/decisions.md)

### Inferences
- Reimplementation-critical details that are easy to miss: dB averaging inside bins; atol 0.03 s contiguity check; beats running off STFT frame range dropped from the grid but still counted in duration scalars; float32 casting inside standardisation; pooled (not averaged) inner macro recall; strict-greater tie-break in fixed menu order; LDA uses equal priors with no sample weights; LR on PLS scores is fixed at C = 1.
- Bit-for-bit reproduction also depends on sklearn's lbfgs/saga numerics and randomised PCA with random_state=0; another implementation should expect near-identical but not necessarily identical choices.

### Gaps
- The exact scikit-learn / scipy versions are not stated in the files read (not checked in the lock file).
- The fold seeds themselves live in `code/src/heart_murmur/support/data/splits.py`, which was not read; reimplementation should reuse `data/splits*/` CSVs.

---

## Q2. What differs in the frozen copy (csimple_ref.py), the feature module (heartbeat_cycle_features.py) and the probabilities version (model_c_probabilities.py)?

### Takeaway
All three implement the same features and menu; differences are in plumbing: the module adds caching, an `auto` (old rule-based) segmentation mode and an fs check; `model_c_probabilities.py` keeps class probabilities and adds the "Normal offset" decision rule; `csimple_ref.py` is a verbatim copy of the probabilities version wired into the D46 grid (supports other segmenters, permuted labels, repeated inner splits, saves inner OOF probabilities, tie counts and training scores). Labels were verified identical to the plain file (2,917 / 2,917).

### Cited Findings
**heartbeat_cycle_features.py (module, D29 "cycle-v1")**
- Same constants as the plain file: fs 4000, 20 Hz high-pass, n_fft 160, hop 20, the same 8 bands, bins {S1 3, systole 12, S2 3, diastole 8}, systole 0.05-0.6 s, diastole 0.05-1.6 s; dim = 2 x 8 x 26 x 2 + 3 = 835 — [heartbeat_cycle_features.py](code/src/heart_murmur/methods/features/heartbeat_cycle_features.py)
- Differences: (1) raises an error if fs != 4000; (2) loads audio with `audio_cleaning.load_wav`; (3) has `segmentation="auto"` using `heartbeat_detector.detect_s1_s2` (old rule-based detector): S1 = onset to onset+0.10 s, systole to next S2 onset, S2 = 0.08 s, diastole to next S1 onset, keeping only S1-S1 intervals with exactly one S2 between; (4) caches results by a SHA-256 key of dataset version, config, code version and recording ids in `data/interim/cycle/cycle_<key>.npz` with a manifest — [heartbeat_cycle_features.py](code/src/heart_murmur/methods/features/heartbeat_cycle_features.py)
- `features_for_signal(x, fs, beats, cfg)` is the shared entry point reused by the trained heartbeat finder — [heartbeat_cycle_features.py](code/src/heart_murmur/methods/features/heartbeat_cycle_features.py); [trained_heartbeat_finder.py](code/analysis/trained_heartbeat_finder.py)
- The plain-file features rebuilt from audio were identical to the saved cache — [decisions.md D41](docs/decisions.md)

**model_c_probabilities.py**
- Reruns the same 17 setups and nested CV from cached features (`expert` = cache `cycle_fefd1bf6d6e44cff`, `auto` = `cycle_f56ebc979d56a6f8`, `trained` = `cycle_trained_<partition>`) and saves per-class probabilities to `results/experiments/c_probabilities/<features>_<partition>/predictions.csv` — [model_c_probabilities.py](code/analysis/model_c_probabilities.py)
- Adds Fix 2 "Normal offset": after inner CV picks the setup, the same inner folds pick b in [-3, +3] (step 0.25, ties to b nearest 0) added to log P(Normal) before argmax; b = 0 is the original rule — [decisions.md D42](docs/decisions.md); [model_c_probabilities.py](code/analysis/model_c_probabilities.py)
- With expert features its labels equal the saved C-simple on 2,917 of 2,917 rows — [decisions.md D42](docs/decisions.md)

**csimple_ref.py (frozen D46 reference cell)**
- Functions copied verbatim from `model_c_probabilities.py`; same 17 setups, standardisation, class weights, pooled-inner-macro-recall selection with ties to the earlier setup; a unit test checks its outer predictions equal the probabilities script's — [csimple_ref.py](code/analysis/overnight/grid/csimple_ref.py); [decisions.md D46](docs/decisions.md)
- Differences from the plain file: predicts by argmax of `predict_proba` (equivalent to `predict` for LR/LDA except exact ties); takes `seg` (expert, `plain` = D42 trained finder, `wiener` = denoised finder) via the grid's `features.child_tensor`; takes `label_mode` (real or permuted null); `inner_repeat` selects alternative inner splits (used by the shortlist re-score); saves inner OOF probabilities of all setups' winner, per-setup inner scores, number of ties, chosen index and training macro recall of the refitted winner; macro recall written as sum(correct)/sum(true) per class (same quantity) — [csimple_ref.py](code/analysis/overnight/grid/csimple_ref.py)
- Its metadata records "convergence: not measured (C-simple as published; D37: its saga L1 is not fully converged)" — [csimple_ref.py](code/analysis/overnight/grid/csimple_ref.py)
- Cell spec: seg, clean none, layout b8_26, agg mediqr, family none, spot concat, reduce none, clf csimple, imb cw, aug none, ens none — [csimple_ref.py](code/analysis/overnight/grid/csimple_ref.py)
- D46's new cells (not the reference) switched L1-LR to one-vs-rest liblinear (fully converged, ~10x faster) — [decisions.md D46](docs/decisions.md)
- Round 2 (D50) uses this frozen copy and never imports `model_c_simple.py` — [decisions.md D50](docs/decisions.md)

### Inferences
- For a reimplementation, the canonical spec is the plain file; csimple_ref.py is the version to emulate if probabilities, tau shifts or presence gates are needed.

### Gaps
- `features.child_tensor` in the grid was only grepped (it also averages repeated spot recordings); its exact handling of non-expert segmenters was not read line by line.

---

## Q3. How does the trained heartbeat finder work (code/analysis/trained_heartbeat_finder.py)?

### Takeaway
A Springer-style segmenter: per-20 ms logistic regression over 35 envelope features (5 bands x 7 context offsets) predicts S1/systole/S2/diastole, then an explicit-duration Viterbi enforces the cyclic order and duration limits. It is cross-fitted by outer fold, reaches S1 F1 0.894 against experts (old rule-based finder 0.597), and 0.906 on PhysioNet 2016 without seeing its marks. C-simple on its beats scores 0.647 (primary), matching expert marks.

### Cited Findings
- Step features: signal peak-normalised; 5 bands [25,50], [50,100], [100,200], [200,400], [400,800] Hz via 4th-order Butterworth band-pass (zero-phase); Hilbert envelope, low-passed at 20 Hz (2nd order); averaged per 20 ms step (50 steps/s); log; standardised per recording by (x - median)/std; context offsets [-6, -3, -1, 0, +1, +3, +6] steps concatenated -> 35 features per step — [trained_heartbeat_finder.py](code/analysis/trained_heartbeat_finder.py)
- Classifier: `LogisticRegression(C=1.0, max_iter=2000)` on expert-marked steps only (label 0 = unmarked excluded), every 2nd step, from up to 1,200 sampled recordings per fold (seed = fold index) — [trained_heartbeat_finder.py](code/analysis/trained_heartbeat_finder.py)
- Decoder: Viterbi over duration-expanded sub-states; each state must last MIN_STEPS and at most MAX_STEPS 20 ms steps: S1 2-10 (40-200 ms), systole 3-30 (60-600 ms), S2 2-8 (40-160 ms), diastole 3-80 (60-1,600 ms); transitions only S1->systole->S2->diastole->S1, no transition probabilities beyond the hard constraints; emission = log of clipped class probabilities — [trained_heartbeat_finder.py](code/analysis/trained_heartbeat_finder.py)
- The path is converted to a `.tsv`-like table and passed through the same `beats_from_tsv` and `features_for_signal` (CycleConfig defaults) as the expert version — [trained_heartbeat_finder.py](code/analysis/trained_heartbeat_finder.py)
- Cross-fitting: finder for outer fold k is trained on all recordings not in fold k (other 4 folds plus CirCor children outside the four-spot cohort), and segments only fold-k recordings; no murmur labels are used — [trained_heartbeat_finder.py](code/analysis/trained_heartbeat_finder.py)
- Known limitation: the fold-k finder is trained partly on non-cohort visits of 28 fold-k children (beat marks only) — [decisions.md D46 amendment](docs/decisions.md)
- Agreement: S1 onsets matched one-to-one within ±0.06 s (`onset_agreement`, tol 0.06) inside the expert-marked stretch — [heartbeat_detector.py](code/src/heart_murmur/methods/features/heartbeat_detector.py); [decisions.md D45](docs/decisions.md)
- S1 F1 0.894 cross-fitted over all cohort recordings (old rule-based finder 0.597); prototype on held-out children 0.87 vs 0.60; retrained per partition, 0.894 on rep1 and rep2 — [decisions.md D42](docs/decisions.md)
- PhysioNet 2016 (3,153 recordings, mostly adults, 6 sources, 2 kHz; finder trained once on CirCor resampled to 2 kHz, never saw PhysioNet marks): pooled S1 F1 0.906, S2 0.832 vs old finder 0.683 / 0.637; per source S1 a 0.865, b 0.817, c 0.913, d 0.869, e 0.940, f 0.682; normal 0.927 vs abnormal 0.829; pre-set bar 0.79 met — [decisions.md D45](docs/decisions.md)
- C-simple with the trained finder: primary 0.647 [0.606, 0.688] (grading 0.782, timing 0.625, shape 0.578, pitch 0.712, quality 0.676); vs old finder +0.111 [+0.067, +0.157]; vs expert marks +0.003 [-0.029, +0.038] (report: [-0.030, +0.038]); vs M +0.057 [+0.008, +0.106]. Rep1 0.643 (vs expert +0.010 [-0.024, +0.044]), rep2 0.636 (-0.001 [-0.042, +0.043]); rep3 0.673 — [decisions.md D42](docs/decisions.md); [numbers.json](final_project/figures/numbers.json); [d46_verdict.json](results/tables/overnight/d46_verdict.json)
- The overnight diagnostics recompute trained finder - M as [+0.009, +0.103] because D42 readouts resampled patient_id instead of group_id — [diagnostics README](results/tables/diagnostics/overnight/README.md)

### Inferences
- The finder makes C-simple fully automatic with no measurable loss; the expert-mark advantage of hand-built features is a segmentation-quality dependency, not intrinsic.

### Gaps
- The finder file's docstring says the old finder gives "about 0.57"; the measured C-simple old-finder score is 0.536 (main_endpoint.csv) and C-auto (13-family) 0.533 — the docstring number appears stale.

---

## Q4. Every C-simple variant and trial, with results

### Takeaway
C-simple came from cutting model C (13 families, 60 pipelines) to 4 families (D39); it equalled C. Every later attempt to improve it — Normal offset, C-simple-plus, segmenter swaps, the 110-config D46 search, Round 2 heads — either matched it or was inconclusive; the only clear change was the trained finder, which made it automatic without loss. Permutation nulls sit at chance.

### Cited Findings
**Ancestor: model C (D34), 13 families / 60 pipelines**
- Menu: L2 LR (6), L1 LR (4), PCA->L2 LR (k {8,16,32,64} x C {0.01,0.1,1}), PLS-DA->LR (4), LDA equal priors (shrinkage LDA on all features, or PCA {16,32,64}->LDA), linear SVM (C {1e-4..0.1}), RBF SVM (C {0.3,1,3,10}), PCA->KNN (k {16,32} x neighbours {5,15,31}), PCA->Gaussian NB (k {8,16,32}), decision tree (depth {3,5,8}), random forest (300 trees after amendment; max_features {sqrt, 0.05} x min leaf {1,5}), gradient boosting on PCA 64 (lr {0.05,0.1}), MLP (64 ReLU, Adam, alpha {0.01..10}). Same features, nested selection and tie rule — [decisions.md D34](docs/decisions.md)
- C results: main 0.635 / 0.631 / 0.638 (primary/rep1/rep2); C - M +0.045 [-0.003, +0.090] primary; C - B0-cw +0.179 [+0.144, +0.213]; adopted as main model at the time — [decisions.md D34, D39](docs/decisions.md)
- MLP was chosen in 2 of 90 task x fold choices (D37's "never selected" corrected) — [decisions.md D38](docs/decisions.md)
- C overfitting: mean train UMS 0.83-0.93 vs inner 0.62-0.84 (train - inner 0.084-0.285) — [overfitting_summary.csv](results/tables/diagnostics/overnight/primary/overfitting_summary.csv)

**C-ast and C-cycle-auto (D36, 13-family, primary)**
- C-ast (same pipelines on frozen AST embeddings) 0.555: -0.080 [-0.126, -0.035] vs C-cycle, so the gain over M comes from the cycle features; C-cycle-auto (old rule-based segmentation) -0.102 [-0.145, -0.059] vs C-cycle — [decisions.md D36](docs/decisions.md); [main_endpoint.csv](results/tables/diagnostics/overnight/primary/main_endpoint.csv)
- Grid-edge check: extending L2 C to {1e-5, 3e-5, 1e-4} beat 0.0003 by > 0.01 on only 1 of 5 tasks (timing), so grid judged adequate — [decisions.md D36](docs/decisions.md)

**Learning curve (D36; run on model C, the 13-family parent, not C-simple)**
- Test main score 0.545 / 0.589 / 0.613 / 0.635 at 25/50/75/100% of training children (116/233/350/467 per fold), 3 stratified draws; train UMS 0.912 / 0.881 / 0.868 / 0.855; draw SD 0.0155 / 0.0061 / 0.0054; +0.022 from 75% to 100% exceeds draw spread (0.010) -> variance-limited; grading levels off about 0.81. Selection not redone at smaller sizes — [numbers.json](final_project/figures/numbers.json); [decisions.md D36](docs/decisions.md); [model_c_learning_curve.py](code/analysis/model_c_learning_curve.py)

**C-own (D37), the student's own gradient-descent LR — withdrawn, no result**
- Plan: ZMUV plus hand-written softmax LR with Nesterov momentum, PCA-score trick for L2, proximal soft-threshold for L1, in 26 of 60 pipelines; rule non-inferiority vs C-cycle (lower bound > -0.03, no task upper bound < 0) — [decisions.md D37](docs/decisions.md)
- Synthetic tests found sklearn saga L1 (tol 1e-2) is not converged: at C = 0.3 saga objective 36.0 after 300,000 iterations vs 31.92 for the hand-written proximal method — [decisions.md D37](docs/decisions.md)
- Four launches stopped during stage 1 (sleep/hibernation, then process-tree stops); no D37 result exists; withdrawn 2026-11-28; code archived — [decisions.md D37 withdrawn, D40](docs/decisions.md)

**C-lda (D38): PCA -> LDA only**
- Built from saved `families/lda` predictions: C-lda - C-cycle -0.000 [-0.034, +0.034] primary, -0.000 [-0.035, +0.036] rep1, +0.009 [-0.029, +0.045] rep2; rule (lower bound > -0.03) failed on primary and rep1 by 0.004/0.005, so not presented as equivalent; ~90% prediction agreement — [decisions.md D38](docs/decisions.md); [model_c_lda_only.py](code/analysis/model_c_lda_only.py)
- C-lda primary: 0.635 (grading 0.791, timing 0.633, shape 0.575, pitch 0.717, quality 0.614); best accuracy/MCC/kappa but misses more murmurs — [main_endpoint.csv](results/tables/diagnostics/overnight/primary/main_endpoint.csv); [decisions.md D42](docs/decisions.md)

**C-simple itself (D39) and the one-file version (D41)**
- D39 built C-simple from saved C results without refitting (`model_c_simple_4_methods.py`, KEEP = lr_l2, lr_l1, pls_lr, lda): per task x fold, the best kept family by inner score, ties to earlier menu entry, using that family's saved test predictions; rebuild check with all 13 families reproduced C exactly on all three partitions — [model_c_simple_4_methods.py](code/analysis/model_c_simple_4_methods.py); [rule.json](results/tables/simple_c/rule.json)
- D39 counted "18 pipelines" (including shrinkage LDA); D41 dropped shrinkage LDA (never chosen) -> 17 setups — [decisions.md D39, D41](docs/decisions.md)
- C-simple - C-cycle: +0.009 [-0.015, +0.034] primary, +0.003 [-0.012, +0.018] rep1, -0.002 [-0.027, +0.027] rep2; passes; prediction agreement 94.6% / 98.0% / 95.1%; pitch identical in every partition; primary per-task diffs grading +0.006, timing +0.003, shape +0.034, pitch 0, quality 0 — [rule.json](results/tables/simple_c/rule.json); [decisions.md D39](docs/decisions.md)
- Family choices (primary, of 5 folds): grading PLS 3 / L1 1 / L2 1; timing L1 3 / LDA 2; shape L1 4 / LDA 1; pitch PLS 5; quality LDA 3 / L1 2 — [rule.json](results/tables/simple_c/rule.json)
- Caveat: the 4-family choice was not blind (per-family scores and selection counts were known) — [decisions.md D39](docs/decisions.md)
- D41 one-file rewrite: 2,917 / 2,917 predictions identical to saved C-simple; each simplification (hand-written weights, default PCA solver, tp/(tp+fn) recall) checked bit-for-bit — [decisions.md D41](docs/decisions.md)

**Probabilities version and Normal offset (D42 Fix 2)**
- Normal offset not adopted: -0.001 [-0.012, +0.009] (expert), -0.006 [-0.017, +0.005] (old finder), +0.003 [-0.004, +0.012] (trained finder); rule required lower bound > 0 on all three partitions — [decisions.md D42](docs/decisions.md)
- Expert + offset main 0.643; trained + offset 0.651; old finder + offset 0.530 — [main_endpoint.csv](results/tables/diagnostics/overnight/primary/main_endpoint.csv)

**Segmenter swaps**
- Expert 0.644; old rule-based finder 0.536 [0.493, 0.579] (-0.108 [-0.152, -0.063] vs expert); trained finder 0.647 — [main_endpoint.csv](results/tables/diagnostics/overnight/primary/main_endpoint.csv); [report.md §4.3](final_project/report.md)
- M (AST) barely depends on segmentation (-0.002 with the old finder) — [report.md §4.3](final_project/report.md)
- Mean ROC AUC 0.87 (expert), 0.78 (old finder), 0.89 (trained finder); old finder's false-alarm rate 0.25 vs 0.10 (C-auto vs C-simple) — [decisions.md D42](docs/decisions.md)

**C-simple-plus (D44, c_simple_plus.py)**
- Adds (1) 344 partial-spot children to training folds only (~289 labelled per task, 59 with a murmur, all graded Soft), missing spots filled with training mean; (2) "where in systole" features: per spot and band, systolic energy share in each third, energy centre and flatness (40 per spot); same 17 setups and folds — [c_simple_plus.py](code/analysis/c_simple_plus.py); [decisions.md D44](docs/decisions.md)
- Plus - C-simple: +0.004 [-0.032, +0.042] primary (0.649 vs 0.644), +0.019 [-0.015, +0.053] rep1, +0.006 [-0.029, +0.043] rep2 -> not an improvement; extra children alone -0.014 [-0.049, +0.023]; systole features alone +0.007 [-0.021, +0.036]; timing up on all three (0.674 vs 0.588 primary), pitch down on all three (0.704 vs 0.739 primary) — [decisions.md D44](docs/decisions.md); [d44_c_simple_plus.json](results/tables/diagnostics/d44_c_simple_plus.json)

**Recording-level variant on outside data (D45)**
- 835 features per recording from the trained finder, standardise + LR (balanced, C = 0.1 fixed): CirCor recording-level macro recall timing 0.581, shape 0.540, pitch 0.621, quality 0.624; BMD-HS adults: 6 of 7 textbook expectations seen (e.g. AS-only vs Normal P(murmur) AUC 1.00; Holo MR > AS 0.659 not seen); attribute probabilities badly calibrated (almost all called Harsh); HLS-CMDS manikin: all 6 early systolic murmurs called Holo — [decisions.md D45](docs/decisions.md)

**Partitions (incl. rep3)**
- Expert: 0.644 / 0.633 / 0.637 / 0.645 (primary/rep1/rep2/rep3); trained finder 0.647 / 0.643 / 0.636 / 0.673 — [d46_verdict.json](results/tables/overnight/d46_verdict.json); [numbers.json](final_project/figures/numbers.json)

**Permutation null**
- C-simple on real features with permuted labels: 0.2677 and 0.2813 (2 permutations; chance 0.2708); all 10 task rows have CI including chance — [perm_null_csimple.json](results/tables/overnight/perm_null_csimple.json)
- Whole D46 search on null labels: nested 0.266 (deployable) / 0.275 (oracle); best fixed configuration 0.319 (a C-simple-type cell `|None|tau1.5|hard`), a +0.044 winner's-curse gap; 1,452 candidates, effective number 243 (Li-Ji) / 949 (Nyholt) — [numbers.json](final_project/figures/numbers.json)

**D46 search vs C-simple (pointer; grid details covered elsewhere)**
- Deployable contrast (search - C-simple trained finder): +0.018 [-0.013, +0.050] primary, +0.048 [+0.019, +0.079] rep1, +0.050 [+0.022, +0.080] rep2, -0.013 [-0.046, +0.020] rep3 -> Inconclusive. Oracle contrast (vs C-simple expert): +0.024 [-0.013, +0.064], +0.062 [+0.026, +0.097], +0.055 [+0.018, +0.092], +0.015 [-0.029, +0.056] -> Inconclusive — [d46_verdict.json](results/tables/overnight/d46_verdict.json)
- Grid post-processing factors applied to every cell including C-simple's: per-member temperature (41 values 0.1-10, class-balanced log loss); total tau in {1, 0.5, 0, 1.5} with score_c = log p_c + (1 - tau) log pi_c (pi = outer-training class frequencies; tau = 1 is the cell as fitted, 1.5 over-corrects toward rare classes); gates none / soft / hard (hard: Normal if the cell's presence model P(murmur) < 0.5, else best murmur class) — [procedure.py](code/analysis/overnight/grid/procedure.py)
- On primary, C-simple's own 17-setup menu with a tau shift and/or hard gate won 5 of 25 task x fold choices (3 pitch, 2 quality), e.g. pitch folds 2-3 `plain` finder tau1.5 hard, quality fold 4 tau1.5 hard — [report.md §4.6](final_project/report.md); [selection_oracle.csv](results/tables/overnight/primary_real/selection_oracle.csv)

**Round 2 (D50) touch-point: hard gate + tau 1.5 on C-simple (R0)**
- R0 = C-simple's saved plain-finder cell, tau 1.5 prior shift (score = log p - 0.5 log pi), then hard gate at P(murmur) < 0.5; R0 - C-simple main score +0.035, +0.036, +0.044, +0.000 (primary/rep1/rep2/rep3), murmur-only +0.035, +0.031, +0.052, -0.014 (descriptive) — [decisions.md D50](docs/decisions.md)
- Murmur-only training of the type heads hurt (C1 = R1 - R0: -0.038, -0.021, -0.033, -0.016); named model remains C-simple — [decisions.md D50](docs/decisions.md); [report.md §6](final_project/report.md)

**D49 (Phase 6) items on C-simple — not run**
- Audibility-weighted spot summary inside C-simple and timing-only partial-spot children were declared but not run before the D46 result; logged as post hoc — [decisions.md D46 result, D49](docs/decisions.md)

### Inferences
- The tau 1.5 + hard-gate decision layer is the most consistent small lift seen on C-simple's own probabilities (+0.035 to +0.044 on three of four partitions, 0 on rep3), but it is descriptive and post hoc, and the same factor is the null's best fixed configuration, so it carries winner's-curse risk.
- Most tried changes trade timing against pitch, leaving the average flat.

### Gaps
- No C-simple-specific learning curve exists (only model C's).
- Only 2 permutations were run for C-simple's own null.
- D49 items have no results.

---

## Q5. Diagnostics on C-simple (expert marks, primary unless noted)

### Takeaway
C-simple ranks well (murmur-vs-none AUC 0.927) and detects ~85% of murmurs; most errors are wrong murmur type rather than missed murmurs, concentrated in soft murmurs and in Plateau, Blowing, Mid-systolic and Low-pitch classes. Raw probabilities are biased toward murmur classes (mean P(Normal) 0.57-0.70 vs true 0.80) because of class weights; prior correction fixes calibration but lowers macro recall. Label stability between visits is moderate (kappa 0.55-0.64).

### Cited Findings
**ROC / AUC**
- Murmur vs none (1 - P(Normal), grading head) AUC 0.927 (trained finder 0.929; M 0.902; B0 0.795) — [report.md §4.2](final_project/report.md); [roc_auc.csv](final_project/figures/roc_auc.csv)
- Macro one-vs-rest AUC: grading 0.921, timing 0.843, shape 0.863, pitch 0.918, quality 0.818 (trained finder 0.913 / 0.862 / 0.879 / 0.925 / 0.872); M leads on timing (0.869) and quality (0.858); pitch High AUC 0.994, Low 0.820 — [roc_auc.csv](final_project/figures/roc_auc.csv); [report.md §4.2](final_project/report.md)

**Per-class recall and precision (recall_precision.csv)**
- Recall: grading Normal 0.886 / Soft 0.616 / Loud 0.935; timing Normal 0.897 / Early 0.634 / Mid 0.25 / Holo 0.569; shape Normal 0.901 / Decrescendo 0.50 / Diamond 0.773 / Plateau 0.347; pitch Normal 0.847 / Low 0.60 / Medium 0.636 / High 0.871; quality Normal 0.946 / Blowing 0.302 / Harsh 0.615 — [recall_precision.csv](results/tables/diagnostics/overnight/primary/recall_precision.csv)
- Precision is low for rare classes: Early 0.329, Mid 0.231, Decrescendo 0.207, Diamond 0.415, Low 0.303, Blowing 0.314, Soft 0.446 — [recall_precision.csv](results/tables/diagnostics/overnight/primary/recall_precision.csv)
- Accuracy 0.811-0.856; MCC 0.52-0.63; per-task UMS CIs e.g. timing [0.515, 0.672], shape [0.564, 0.695] — [recall_precision.csv](results/tables/diagnostics/overnight/primary/recall_precision.csv)

**Confusion patterns (confusion_long.csv)**
- Timing: 36 Normal called Early; Holo -> Early 14; Mid -> Holo 6 (Mid correct 3/12) — [confusion_long.csv](results/tables/diagnostics/overnight/primary/confusion_long.csv)
- Shape: Plateau correct 25/72, -> Decrescendo 18, Diamond 17, Normal 12; 25 Normal called Decrescendo — [confusion_long.csv](results/tables/diagnostics/overnight/primary/confusion_long.csv)
- Quality: Blowing correct 16/53, -> Harsh 19, Normal 18 — [confusion_long.csv](results/tables/diagnostics/overnight/primary/confusion_long.csv)
- Pitch: 70 Normal children called Low (main false-alarm source, false-alarm rate 0.153); Low -> Normal 17 — [confusion_long.csv](results/tables/diagnostics/overnight/primary/confusion_long.csv)
- Grading: 53 Normal called Soft; Soft -> Normal 21; no Loud missed — [confusion_long.csv](results/tables/diagnostics/overnight/primary/confusion_long.csv)

**Missed vs wrong-type; soft vs loud (numbers.json murmur_views)**
- Called Normal vs wrong type: grading 21/10, timing 18/34, shape 16/48, pitch 18/20, quality 28/34; presence sensitivity 0.824 / 0.847 / 0.864 / 0.849 / 0.763; false-alarm rate 0.114 / 0.103 / 0.099 / 0.153 / 0.054; "any of 5 tasks predicts murmur" sensitivity 0.958 at false-alarm 0.252 — [numbers.json](final_project/figures/numbers.json)
- Soft murmurs detected 0.712 (grading), 0.75 (timing), 0.781 (shape), 0.753 (pitch), 0.616 (quality); fully correct Soft vs Loud: timing 0.50 vs 0.652, shape 0.342 vs 0.644, pitch 0.603 vs 0.804, quality 0.288 vs 0.778 — [numbers.json](final_project/figures/numbers.json)
- Within murmurs heard at all four spots, Soft/Loud macro recall 0.807 [0.708, 0.906] (n Soft 25, Loud 46), above the 0.5 a spread-only rule would get — [grade_all_four_test.csv](results/tables/diagnostics/overnight/primary/grade_all_four_test.csv)

**Hard / possibly mislabelled cases**
- Every core model wrong (B0-cw, B1, M, C, C-simple x2): Mid 5/12 (0.417), Blowing 19/53 (0.358), Decrescendo 7/24, Plateau 17/72, Medium 7/33, Holo 12/65 — [suspected_label_errors_counts.csv](results/tables/diagnostics/overnight/primary/suspected_label_errors_counts.csv)
- Oracle ceiling ("any core model right") main endpoint 0.852 vs C-simple 0.644 — [oracle_ceiling.csv](results/tables/diagnostics/overnight/primary/oracle_ceiling.csv)

**Label-stability kappa (two-visit children, ~1 year apart)**
- All two-visit children (n 56-70): kappa presence 0.61, timing 0.64, shape 0.61, quality 0.60, pitch 0.55, grading 0.59; both visits four-spot (n 28-30): presence 0.81, grading 0.71, timing 0.66, shape 0.55, quality 0.57, pitch 0.46 — [label_stability.csv](results/tables/diagnostics/overnight/common/label_stability.csv)

**Subgroups**
- No subgroup stands out once Wilson intervals are considered (age group, sex, height, weight, campaign, recording length, usable beats, segmentation quality); boys vs girls pitch error 0.218 [0.175, 0.268] vs 0.153 [0.116, 0.200] — [error_breakdowns.csv](results/tables/diagnostics/overnight/primary/error_breakdowns.csv); [report.md §5.1](final_project/report.md)

**Calibration**
- Raw mean P(Normal) vs true rate: grading 0.640 vs 0.796, timing 0.567 vs 0.798, shape 0.581, pitch 0.632, quality 0.698; top-label ECE 0.034-0.169 (timing worst). Prior-corrected (p'_c proportional to p_c x pi_c): mean P(Normal) 0.80-0.84, ECE 0.033-0.068, Brier drops (e.g. timing 0.343 -> 0.205), AUC rises slightly, but argmax UMS falls (timing 0.588 -> 0.450) and false alarms near 0 — [probability_metrics.csv](results/tables/diagnostics/overnight/primary/probability_metrics.csv)
- Report summary: mean P(Normal) 0.64 vs true 0.80 (this is the grading head) — [report.md §5.2](final_project/report.md); D42 states 0.57-0.70 across tasks — [decisions.md D42](docs/decisions.md)

**Feature importance (most-chosen setup per task refitted on all children)**
- Systole (12/26 = 46% of bins) carries 67.9% of |weight| for timing, 51.1% shape, 56.1% pitch, 50.8% quality (grading 53.7%) — [numbers.json](final_project/figures/numbers.json); [coef_shares.csv](results/tables/diagnostics/overnight/primary/coefficient_maps/coef_shares.csv)
- Relative-dB view share: timing 0.756, shape 0.678, quality 0.566, grading 0.560, pitch 0.549; median vs IQR: timing 0.813/0.187, shape 0.575/0.422; spot shares fairly even (timing MV lowest 0.161) — [coef_shares.csv](results/tables/diagnostics/overnight/primary/coefficient_maps/coef_shares.csv)

**Selection stability and optimism**
- Inner minus outer per task: grading 0.004, pitch 0.001, quality 0.052, shape -0.008, timing 0.029; per-fold outer UMS SD 0.022 (grading) to 0.086 (shape) — [selection_stability.csv](results/tables/diagnostics/overnight/primary/selection_stability.csv); [per_fold_spread.csv](results/tables/diagnostics/overnight/primary/per_fold_spread.csv)
- Minimum detectable paired difference on the main score about 0.04-0.06 — [report.md §5.2](final_project/report.md)

### Inferences
- The decision rule, not ranking, limits macro recall on rare types: AUCs are high while Mid/Plateau/Blowing recall is low, and Low-pitch false alarms dominate pitch errors.
- Label noise (kappa ~0.6) plus small rare classes likely caps achievable scores well below the oracle ceiling.

### Gaps
- Probability diagnostics for expert C-simple on rep1/rep2 were pending in the diagnostics run, so calibration figures are primary-only.
