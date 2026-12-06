You are a methods researcher advising a small, careful machine-learning study on children's heart-murmur recordings.

<context>
The study describes systolic heart murmurs in children from stethoscope recordings taken at four chest spots, using the public CirCor DigiScope v1.0.3 dataset (the PhysioNet 2022 Challenge training data). For each child it predicts five murmur attributes as classification tasks: timing, shape, pitch, quality and grading. The final model is called C-simple: hand-built heartbeat-cycle features fed to a small menu of strongly regularised linear classifiers, chosen by nested cross-validation. The full history of C-simple and of every other method the study has tried, with results, is in <project_history>, and C-simple's complete code is in <c_simple_code>.

Your answer will be used to choose and pre-register the next round of experiments ("Round 3"): a few method changes declared in advance, each tested as a paired contrast against a reference on four fold partitions of the same 568 children, with the decision rule fixed before any result. Proposals therefore have to be implementable and testable under these conditions:
- CPU only, no GPU. Python 3.12 with numpy 2.5, scipy 1.18, pandas 3.1, scikit-learn 1.9, torch 2.15 (CPU), xgboost 3.4, librosa 1.0 and tabicl 2.2.1 are installed. New packages are possible, but each adds setup cost.
- Audio is sampled at 4 kHz. Both expert heartbeat-segmentation marks and a trained heartbeat finder (S1 F1 0.894 against the experts) are available.
- Each outer training fold holds about 470 children. The rarest class (Mid-systolic timing) has 12 children in total.
- With cached features, a Round 2 cell took about 3.5 minutes per partition.
- The minimum detectable difference is about 0.04 to 0.06 on the main score (about 0.055 to 0.08 on the murmur-only score). Results swing by up to about 0.06 between partitions of the same children. On shuffled labels, picking the best fixed configuration after the fact looked +0.044 better by luck alone.
</context>

<project_history>
# Fifty decisions have not beaten C-simple

Model C-simple is a fully specified, entirely linear pipeline. It turns each heart-sound recording into 835 hand-built heartbeat-cycle features: 8 frequency bands x 26 phase-normalised bins x 2 dB views, summarised by median and IQR across beats, plus 3 scalars. It concatenates a child's four auscultation spots into 3,340 features and lets nested cross-validation pick, per task and outer fold, one of 17 strongly regularised linear setups (L2 logistic regression, L1 logistic regression, PLS-DA + LR, PCA + LDA). On the public CirCor four-spot cohort (598 records, 568 children) it scores **0.644 [0.606, 0.683]** on the main score (mean macro recall over timing, shape, pitch and quality; chance 0.271). With a trained Springer-style heartbeat finder in place of expert segmentation marks it scores **0.647**, so it runs fully automatically at no cost. Against it the project has run published-method baselines (0.456), a frozen-AST attention network (0.590), a 13-family parent model (0.635), CNNs, segmenter swaps, decision-rule fixes, extra data, a 110-cell pre-registered grid searched as one nested algorithm (0.660-0.691, **Inconclusive**), and a four-cell Round 2 (also **Inconclusive**). Apart from the trained segmenter, which made the model automatic without improving it, every confirmatory contrast since C-simple was introduced has ended "not adopted" or "Inconclusive". The effects measured (about -0.04 to +0.09) sit at or below the minimum detectable difference (about 0.04-0.06 on the main score), and swings between partitions (about 0.06) are as large as a full confidence interval. Three post-hoc signals repeat across partitions without being confirmed. The first is a decision layer on C-simple's own probabilities: prior shift tau 1.5 plus a hard presence gate, +0.035/+0.036/+0.044/+0.000. The second is joint timing x shape decoding. The third is a TabICL head, whose main score of 0.680-0.728 is the highest of any cell. A long list of declared ideas was cut before any result and has never been run. These include MIL beat pooling, 12- and 4-bin phase grids, catch22, scattering, ridge, LightGBM, SMOTE, audibility-weighted spots, ordinal grading, stacking and the Phase 6 reruns. So have the combinations of the Round 2 positives. This report is written to stand alone. Repository paths, relative to the project root, are kept as citations only.

**How to read status labels in this report.** Every method carries exactly one of these labels:

| Label | Meaning |
|---|---|
| **ADOPTED** | Ran with real labels and passed its pre-declared rule; became or stayed the named model at the time |
| **RUN, NOT ADOPTED** | Ran with real labels; failed its rule, or was exploratory/descriptive and was never eligible to name a model |
| **RUN, NEVER CHOSEN** | A D46 grid cell that ran on all four partitions but was never picked by inner CV for any task or fold |
| **CUT, NEVER RUN** | Declared, then cut (budget, cost) before any real-label result. **No result of any kind exists.** Do not treat as tested |
| **EXCLUDED, NEVER RUN** | Ruled out at declaration (licence, install conflict, design reasoning). No result |
| **WITHDRAWN / FAILED** | Launched but produced no usable result |
| **NEVER DECLARED** | Recommended in the literature reports but never put into any project plan. No result |

## The evaluation design behind every number

**Data and cohort.** The source is CirCor DigiScope v1.0.3, the PhysioNet 2022 Challenge training set: 942 patient records, 3,163 recordings, all sampled at 4 kHz, 5-65 s long (median 21.5 s). Each recording has an expert segmentation `.tsv` marking S1, systole, S2 and diastole ([report.md §2](final_project/report.md)). The cohort is the **598 records with all four primary spots (AV, PV, TV, MV), belonging to 568 distinct children**. Thirty children appear twice (2014 and 2015 campaigns) and are linked through CirCor's `Additional ID` into one group ([report.md §2](final_project/report.md); [decisions.md D5, D6](docs/decisions.md)). A further 344 children have only some spots; they enter training only in specific experiments (D44). Demographics, and CirCor's `Outcome` field, are never model inputs ([report.md §2](final_project/report.md)).

**Tasks and classes ("Formulation A").** There are five nominal tasks; class 0 is always Normal, meaning no systolic murmur. Values outside the class lists are set to "no label" and excluded per task: Unknown, and the one-example classes Crescendo, Late-systolic and Musical. A missing label is never turned into Normal ([model_c_simple.py](code/model_c_simple/model_c_simple.py); [decisions.md D4](docs/decisions.md)). Per-task n is 583 or 584, and the scoring yields 2,917 (record, task) rows ([report.md §2](final_project/report.md)).

| Task | Classes and counts (n per class) |
|---|---|
| grading | Normal 465, Soft 73, Loud 46 |
| timing | Normal 465, Early 41, Mid 12, Holo 65 |
| shape | Normal 465, Decrescendo 24, Diamond 22, Plateau 72 |
| pitch | Normal 465, Low 55, Medium 33, High 31 |
| quality | Normal 465, Blowing 53, Harsh 65 |

**Grading is kept out of the main score.** All 46 Loud murmurs are heard at all four spots, so grade is largely a spread-across-spots proxy: a spread-only rule already scores 0.886 grading recall ([report.md §1](final_project/report.md); [decisions.md D21](docs/decisions.md)).

**Main score.** For each of timing, shape, pitch and quality, take the unweighted mean recall over that task's fixed class list (macro recall, UMS, balanced accuracy). The main score is the mean of those four task scores, computed on pooled out-of-fold predictions. **Chance = 0.271**, the mean of 1/K over the four tasks ([decisions.md D21, D46](docs/decisions.md)).

**Murmur-only score (MO).** MO became the primary scale in Round 2. Per task, it is the mean recall over the murmur classes among children whose true label is a murmur class, with a Normal prediction counting as a miss. MO is then averaged over the same four tasks. If Normal recall is unchanged, a main-score change is about 0.73 x the MO change ([decisions.md D50](docs/decisions.md); [Murmur method combinations and new methods.md](agents/literature/reports/Murmur%20method%20combinations%20and%20new%20methods.md)).

**Nested cross-validation.** The outer loop is 5 folds, built with `StratifiedGroupKFold` grouped on child ID; the fold seed was chosen from label counts only, so that every class appears in every test fold. The inner loop is 4 grouped folds inside each outer training set. A child's four recordings and both visits always land in the same fold. All selection uses inner folds only, and outer-test labels never reach selection; a unit test checks this ([report.md §3.1](final_project/report.md); [decisions.md D46](docs/decisions.md)).

**Partitions.** There are four fold assignments of the **same children**: primary (seed 76), rep1 (seed 6), rep2 (seed 45) and rep3 (seed 16). Rep3 was added and kept unscored until the D46 grid ([decisions.md D28, D46](docs/decisions.md)). They test sensitivity to the split, not new data. Their spread is refitting and fold-assignment variance that the per-partition bootstrap leaves out ([decisions.md D46 result](docs/decisions.md)).

**Uncertainty.** Comparisons use a paired, class-stratified child bootstrap with 2,000 draws and seed 0. Children (group_id) are resampled within the true class of each child's first record, and each task gets its own resample matrix. The per-task differences are averaged over the four main tasks on every draw, and percentile intervals are taken from those averages. The bootstrap holds predictions fixed, so it carries no training or search variance ([procedure.py](code/analysis/overnight/grid/procedure.py); [summary.json](results/tables/overnight/primary_real/summary.json)).

**Minimum detectable differences.** These were set before results (base recall 0.6, 60% shared outcomes, power 0.8). A paired main-score difference needs **about 0.04-0.06** to be detected (power 0.37 at 0.03, 0.70 at 0.04, 0.97 at 0.06). Single tasks need 0.08 (grading, quality) or 0.10 (timing, shape, pitch) ([decisions.md D26](docs/decisions.md)). On the MO scale the conversion gives about 0.055-0.08 ([decisions.md D50](docs/decisions.md)). One Mid child flipping to correct moves the main score by 0.005 ([Murmur method combinations and new methods.md](agents/literature/reports/Murmur%20method%20combinations%20and%20new%20methods.md)). With about 570 children, the 95% CI of a paired difference is about ±0.035, so equivalence at δ = 0.03 can never be shown ([decisions.md D38](docs/decisions.md)).

**Decision rules used over time:**

| Rule | Where used |
|---|---|
| Lower bound > 0 on all three partitions | D29-D32, D42 |
| Non-inferiority: C − M lower bound > −0.03, plus C − B0-cw > 0, plus no task upper bound < 0 on ≥ 2 partitions | D34; the lower-bound part also in D38 and D39 |
| Better = 95% lower bound > 0 on all four partitions; Equivalent = 90% CI inside ±0.03 on all four; else Inconclusive | D46 |
| Bonferroni over two contrasts: Better = 97.5% lower bound > 0 on all four; Equivalent = 90% CI inside ±0.04; plus a harm flag | D50 |

Sources: [decisions.md](docs/decisions.md).

## C-simple specified to reimplementation precision

The canonical implementation is one deterministic scikit-learn/scipy file. On the primary partition it reproduces the saved C-simple predictions **2,917 of 2,917** ([model_c_simple.py](code/model_c_simple/model_c_simple.py); [decisions.md D41](docs/decisions.md)). Every reimplementation-critical detail is in the table below.

| Step | Exact specification |
|---|---|
| 1. Cohort and folds | Patients with all four spots, sorted by patient_id; primary-spot recordings only. Folds come from `outer_folds.csv` (patient → fold 0-4) and `inner_folds.csv` (outer fold, inner fold, patient) |
| 2. Cleaning | 4th-order Butterworth high-pass at 20 Hz, zero-phase (`sosfiltfilt`); no low-pass, so energy up to 2 kHz is kept. Peak-normalise by max\|x\| |
| 3. Spectrogram | `scipy.signal.stft(x, fs=4000, nperseg=160, noverlap=140, boundary=None, padded=False)`: 40 ms window, 5 ms hop, 25 Hz bins; power = \|Z\|² |
| 4. Bands | 8 half-open bands [25,80), [80,150), [150,250), [250,400), [400,600), [600,900), [900,1400), [1400,2000) Hz. Power is summed per band, then 10·log10(E + 1e-10) dB |
| 5. Beats | Take `.tsv` rows with label in {1 S1, 2 systole, 3 S2, 4 diastole}. A beat is 4 consecutive rows labelled exactly [1,2,3,4] with contiguous boundaries (`np.allclose(start[i+1:i+4], end[i:i+3], atol=0.03)`). The scan slides one row at a time |
| 6. Beat checker | Keep the beat if 0.05 ≤ systole ≤ 0.6 s and 0.05 ≤ diastole ≤ 1.6 s. To enter the grid the beat must also lie inside the STFT frame times |
| 7. Phase bins | S1 3, systole 12, S2 3, diastole 8 = 26 bins. Each phase is split by `linspace` into equal sub-intervals. A bin value is the **mean of dB values** of frames whose centre lies in [edge_i, edge_i+1); if no frame falls in the bin, the frame nearest the midpoint is used. Bins stretch with heart rate |
| 8. Two views | Absolute view = the 8 x 26 dB grid (relative to the recording peak). Relative view = absolute minus, per band, the mean of that beat's 6 S1+S2 bins (a murmur-to-heart-sound ratio) |
| 9. Recording summary | Over valid beats: median (2x8x26 = 416, C-order [view, band, bin]), then IQR (416), then 3 scalars: log1p(beats in grid), median beat length (s), median systole fraction. Total **835**, stored as float32. Zero beats → 835 zeros. Quirk: the duration scalars use all plausible beats, including those dropped at frame edges |
| 10. Child row | Spots concatenated in order AV, PV, TV, MV = **3,340**. Several primary recordings at one spot are averaged |
| 11. Standardise | Z-score fitted on each fit's training rows only (float64 mean and std; std < 1e-12 → 1; float32 casts) |
| 12. Imbalance | LR models use sample weight n/(K·n_c), the same as `class_weight="balanced"`. PCA+LDA uses equal priors and no weights. A single-class training set predicts that class |
| 13. Menu (17 setups, this order) | **L2 LR** C ∈ {0.0003, 0.001, 0.003, 0.01, 0.03, 0.1} (lbfgs, max_iter 3000). **L1 LR** C ∈ {0.01, 0.03, 0.1, 0.3} (multinomial saga, tol 1e-2, max_iter 1000, random_state 0). **PLS-DA + LR** k ∈ {2, 4, 8, 16} (`PLSRegression(scale=False)` on one-hot Y, then LR C = 1, balanced). **PCA + LDA** k ∈ {16, 32, 64} (PCA random_state 0, LDA equal priors, svd solver) |
| 14. Selection | Per task x outer fold, fit all 17 setups on each of the 4 inner-train sets. Score by macro recall on the **pooled** (concatenated) inner-validation predictions. Strict ">" scan in menu order, so ties go to the earlier, more regularised setup. The winner is refit on all outer-training children and predicts the outer fold once |
| 15. Output | `predictions_one_file.csv`: patient_id, task, fold, y_true, y_pred, method, setting |

Sources: [model_c_simple.py](code/model_c_simple/model_c_simple.py); [heartbeat_cycle_features.py](code/src/heart_murmur/methods/features/heartbeat_cycle_features.py); [report.md §3.3](final_project/report.md); [decisions.md D34, D39, D41](docs/decisions.md).

**The design reasons are explicit.** Early fusion by concatenation lets a linear model weight the same feature differently at each spot. Each family encodes a hypothesis:

| Family | Hypothesis |
|---|---|
| L2 | Plain baseline with small weights, for p >> n |
| L1 | A murmur may show in only a few bins |
| PLS-DA | Neighbouring bins are redundant and should be compressed along label-aligned directions |
| PCA + LDA | Each class is a Gaussian cloud |

Source: [report.md §3.3](final_project/report.md).

Shrinkage LDA on all 3,340 features was dropped from the 18-pipeline D39 menu because inner CV never chose it, which gives 17 setups ([decisions.md D41](docs/decisions.md)). The published C-simple's saga L1 is known **not to be fully converged**. On synthetic tests at C = 0.3, saga reached objective 36.0 after 300,000 iterations, against 31.92 for a hand-written proximal method ([decisions.md D37](docs/decisions.md)).

**What inner CV actually picks.** On primary, the per-fold choices were:

| Task | Folds 0-4 |
|---|---|
| grading | PLS k4, L2 C0.0003, PLS k2, PLS k2, L1 C0.1 |
| pitch | PLS k4, then PLS k2 four times |
| quality | L1 C0.3, LDA k32, L1 C0.3, LDA k16, LDA k32 |
| shape | LDA k32, L1 C0.3, L1 C0.1, L1 C0.1, L1 C0.3 |
| timing | L1 C0.03, L1 C0.03, LDA k32, LDA k64, L1 C0.3 |

Source: [choices.csv](results/experiments/simple_c/primary/choices.csv).

L2 LR was chosen in only 3 of 75 task x fold choices across three partitions ([decisions.md D39](docs/decisions.md)). C-simple picked more than one distinct setup across the 5 folds in 20 of 20 partition x task cells ([csimple_chosen_setups.csv](results/tables/overnight/round2/descriptive/csimple_chosen_setups.csv)). Fourteen of 25 primary choices sat at a grid edge ([diagnostics_overnight.md](docs/diagnostics_overnight.md)). Inner minus outer optimism per task was grading 0.004, pitch 0.001, quality 0.052, shape −0.008 and timing 0.029 ([selection_stability.csv](results/tables/diagnostics/overnight/primary/selection_stability.csv)).

**Headline per-task scores (macro recall):**

| Version | Partition | grading | timing | shape | pitch | quality | **main** |
|---|---|---|---|---|---|---|---|
| C-simple, expert marks | primary | 0.812 | 0.588 | 0.630 | 0.739 | 0.621 | **0.644** [0.606, 0.683] |
| C-simple, trained finder | primary | 0.782 | 0.625 | 0.578 | 0.712 | 0.676 | **0.647** [0.606, 0.688] |
| C-simple, expert marks | primary / rep1 / rep2 / rep3 | | | | | | 0.644 / 0.633 / 0.637 / 0.645 |
| C-simple, trained finder | primary / rep1 / rep2 / rep3 | | | | | | 0.647 / 0.643 / 0.636 / 0.673 |
| MO scale, trained finder | primary / rep1 / rep2 / rep3 | | | | | | MO 0.550 / 0.545 / 0.526 / 0.585 |

Sources: [numbers.json](final_project/figures/numbers.json); [primary_real/summary.json](results/tables/overnight/primary_real/summary.json); [d46_verdict.json](results/tables/overnight/d46_verdict.json); [round2_contrasts.json](results/tables/overnight/round2/cells/round2_contrasts.json).

**Three sibling implementations differ only in plumbing.** The feature module adds caching, an fs = 4000 check and an `auto` mode using the old rule-based detector ([heartbeat_cycle_features.py](code/src/heart_murmur/methods/features/heartbeat_cycle_features.py)). The probabilities version keeps per-class probabilities and adds the "Normal offset" rule; its labels equal the plain file 2,917/2,917 ([model_c_probabilities.py](code/analysis/model_c_probabilities.py); [decisions.md D42](docs/decisions.md)). The frozen grid copy is a verbatim copy of the probabilities version. It predicts by argmax of `predict_proba`, accepts other segmenters and permuted labels, and saves inner out-of-fold probabilities, used later for prior shifts, gates and joint decoding ([csimple_ref.py](code/analysis/overnight/grid/csimple_ref.py)). Round 2 uses this frozen copy ([decisions.md D50](docs/decisions.md)).

**The trained heartbeat finder (D42) is a Springer-style segmenter.** It replaces the expert marks:

| Part | Specification |
|---|---|
| Step features | Signal peak-normalised. Five Butterworth bands, [25,50], [50,100], [100,200], [200,400] and [400,800] Hz. Hilbert envelope, low-passed at 20 Hz, averaged per 20 ms step, logged, robust-standardised per recording. Context offsets [−6, −3, −1, 0, +1, +3, +6] steps → 35 features per step |
| Classifier | `LogisticRegression(C=1)` on expert-marked steps (every 2nd step, up to 1,200 recordings per fold) |
| Decoder | Explicit-duration Viterbi forcing S1 → systole → S2 → diastole. Durations: S1 40-200 ms, systole 60-600 ms, S2 40-160 ms, diastole 60-1,600 ms |
| Cross-fitting | The finder for fold k is trained on recordings outside fold k and uses no murmur labels |
| Known limitation | It saw non-cohort visits of 28 fold-k children |
| Agreement with experts | S1 F1 within ±60 ms: **0.894** on every partition (old rule-based finder 0.597) |
| External test | PhysioNet 2016, unseen marks: S1 F1 0.906, S2 0.832 |

Sources: [trained_heartbeat_finder.py](code/analysis/trained_heartbeat_finder.py); [decisions.md D42, D45, D46 amendment 1](docs/decisions.md).

## Every model, baseline and variant, with results and status

The project's history runs in four stages:

| Decisions | Stage |
|---|---|
| D22-D28 | First real-data comparison: a frozen-AST attention network (M) against a re-implemented published per-spot baseline (B0) |
| D29-D32 | Four pre-declared changes to M |
| D34 | Course-methods model C on cycle features |
| D39-D41 | Its simplification to C-simple |

After that come post-hoc fixes (D42-D45), the D46 grid and Round 2 (D50). The two big jumps in the whole record are representation changes, not classifier changes. AST features beat MFCC (B1 − B0-cw +0.070). Cycle features beat AST features when the classifiers are held fixed (C-ast − C −0.080) ([REPORT.md §3](REPORT.md); [decisions.md D36](docs/decisions.md)).

### Baselines and the neural comparison model

| Arm | What it is | Main score (primary) | Key contrast | Status |
|---|---|---|---|---|
| B0 | Published-method re-implementation: S1-aligned 3 s segments, MFCC (n_mfcc ∈ {2,3,4,6}), RF or XGB per spot chosen in inner CV, patient label copied to spots, max-severity late fusion | 0.463 | — | RUN, reference only |
| **B0-cw** | B0 with balanced class weights; the declared reference baseline | 0.456 | C-simple − B0-cw **+0.188 [+0.147, +0.229]** | RUN, reference |
| B0-heard | Spot targets Normal where the murmur is not heard | 0.454 | − B0-cw −0.002 [−0.028, +0.023] | RUN, NOT ADOPTED |
| B0-auto-S1 / B0-audio-only | Rule-based S1 / no alignment | 0.421 / 0.404 | −0.035 / −0.052 vs B0-cw (both CIs below 0) | RUN, NOT ADOPTED |
| B1 | Frozen AST features, per-spot logistic probes, late fusion | 0.526 | M − B1 +0.064 [+0.012, +0.114] | RUN, reference |
| **M** | Frozen AST (≤ 2 x 10.24 s chunks per spot from the first S1, 20-750 Hz input) → spot-tagged MLP → gated attention → multi-task heads (presence, 5 attributes) + location head; 3-seed ensemble | **0.590** (0.589 rep1) | M − B0-cw +0.134 [+0.092, +0.180] (robust on 3 partitions) | ADOPTED at D28; superseded at D34 |
| M-mean / M-no-loc-aux / M-hier-B | Mean pooling / no location head / presence-gated hierarchy | 0.596 / 0.585 / 0.566 | M-mean grading −0.069 [−0.115, −0.028] | RUN, NOT ADOPTED |
| M-auto-S1 / M-audio-only | Rule-based S1 / no alignment | 0.589 / 0.576 | −0.002 / −0.015 vs M | RUN, NOT ADOPTED |
| M-CNN14 | PANNs CNN14-8k encoder (bit-exact re-implementation) | 0.357 | Encoder-input mismatch: 68.6% embedding zeros | RUN, NOT ADOPTED |
| M-CNN14 + AdaBN (D43 fix A) | BatchNorm stats re-estimated on 344 non-cohort children; 20-1,950 Hz input | 0.500 | +0.143 vs broken; −0.090 [−0.133, −0.045] vs M | RUN, NOT ADOPTED |
| D29 M-cycle / M-cycle+AST | Cycle features (835-d) alone / added to AST on M's back end | M-cycle ≈ 0.626 | M-cycle+AST − M +0.023 / +0.047 / +0.024, all CIs span 0 | RUN, NOT ADOPTED |
| D30 M-aud | Per-spot audibility supervision head | — | −0.005 / +0.022 / −0.007; rule-decoded grade 0.742 vs head 0.784 | RUN, NOT ADOPTED |
| D31 M-cnn | 1-D CNN from scratch at 4 kHz (0.13 M params), alone and + AST | alone 0.564 | M-cnn+AST − M −0.001 / −0.008 / −0.024 | RUN, NOT ADOPTED |
| D43 fix B | 5-seed ensemble of the CNN | 0.617 | +0.052 vs single; +0.026 [−0.024, +0.077] vs M | RUN, NOT ADOPTED |
| D43 fix C | M-cycle with the trained finder | 0.630 | − old finder +0.035 [−0.006, +0.076]; − M +0.040 | RUN, NOT ADOPTED |
| D32 Outcome arms | Clinical Outcome task (M-out, Out-only) | Outcome UMS 0.613-0.628 | Does not beat the "murmur heard ⇒ abnormal" rule (0.641) | RUN, NOT ADOPTED |
| Location (n = 120) | Most-audible spot | M head 0.592; C L2-LR over spots 0.525 | RMS 0.383; majority 0.317 | RUN, descriptive |
| M-unfiltered (D24/D25) | AST and CNN14 with a 20 Hz high-pass only | — | — | **CUT, NEVER RUN** (needs AST re-extraction) |
| S1-phase frame pooling of AST/CNN14 (D25) | Systole/diastole pooling of embeddings | — | — | **CUT, NEVER RUN** |
| 750 Hz AdaBN split (D43) | Separates AdaBN from band width | — | — | **WITHDRAWN / FAILED** (never completed) |

Sources: [REPORT.md §3, §6, §7, §9](REPORT.md); [decisions.md D24-D32, D43](docs/decisions.md); [m_attention_mtl.yaml](code/configs/model_m/m_attention_mtl.yaml).

### Model C, C-simple and every C-simple variant

| Arm | What it is | Main score | Key contrast | Status |
|---|---|---|---|---|
| **C (C-cycle)** | Same features; nested choice among **60 pipelines from 13 families** (see the table below) | 0.635 / 0.631 / 0.638 | C − M +0.045 [−0.003, +0.090]; C − B0-cw +0.179 [+0.144, +0.213] | **ADOPTED** at D34 (non-inferior to M) |
| C-ast | C's pipelines on frozen AST embeddings | 0.555 | − C −0.080 [−0.126, −0.035] | RUN, NOT ADOPTED (explanatory) |
| C-cycle-auto | C with old rule-based segmentation | 0.533 | − C −0.102 [−0.145, −0.059] | RUN, NOT ADOPTED |
| L2 grid-edge check | L2 C extended to 1e-5 to 1e-4 | — | Beat 0.0003 by > 0.01 on 1 of 5 tasks | RUN; grid judged adequate |
| Learning curve | **Run on C, not on C-simple** | 0.545 / 0.589 / 0.613 / 0.635 at 25/50/75/100% | +0.022 from 75 to 100% vs draw spread 0.010: still rising | RUN, descriptive |
| C-own (D37) | Hand-written ZMUV + softmax-LR solver inside C | — | — | **WITHDRAWN / FAILED**, no result |
| C-lda (D38) | PCA → LDA only | 0.635 | − C −0.000 [−0.034, +0.034], −0.000, +0.009; misses the −0.03 rule by 0.004/0.005 | RUN, NOT ADOPTED |
| **C-simple (D39/D41)** | 4 families, 17 setups (above) | **0.644 / 0.633 / 0.637** (rep3 0.645) | − C +0.009 [−0.015, +0.034], +0.003, −0.002; − M +0.054 [+0.004, +0.103], +0.044 [−0.011, +0.096], +0.039 [−0.016, +0.090] | **ADOPTED**, the named model since D39 |
| C-simple + trained finder (D42 fix 1) | Fully automatic | 0.647 / 0.643 / 0.636 / 0.673 | − expert +0.003 [−0.029, +0.038]; − old finder +0.111 [+0.067, +0.157] | **ADOPTED** as the automatic version; the deployable reference in D46/D50 |
| C-simple + old rule finder | Same with the D18 detector | 0.536 [0.493, 0.579] | − expert −0.108 [−0.152, −0.063] | RUN, NOT ADOPTED |
| Normal offset (D42 fix 2) | Inner-CV-chosen offset b ∈ [−3, +3] (step 0.25) added to log P(Normal) | 0.643 (expert), 0.651 (trained) | −0.001 [−0.012, +0.009] expert; +0.003 [−0.004, +0.012] trained | RUN, NOT ADOPTED |
| C-simple-plus (D44) | 344 partial-spot children in training (missing spots mean-filled) + 40 "where in systole" features per spot (systolic energy share per third, energy centre, flatness, per band) | 0.649 | +0.004 [−0.032, +0.042] / +0.019 / +0.006; children alone −0.014; features alone +0.007. Timing up on all three (0.674 vs 0.588), pitch down on all three (0.704 vs 0.739) | RUN, NOT ADOPTED |
| Recording-level model (D45) | 835 features per recording, standardise + LR (C = 0.1), used for outside-data checks | CirCor recording-level timing 0.581, shape 0.540, pitch 0.621, quality 0.624 | BMD-HS adults: 6 of 7 textbook directions seen, but almost all called Harsh. HLS-CMDS manikin: all early-systolic murmurs called Holo | RUN, descriptive |
| tau 1.5 + hard gate on C-simple (R0) | Decision layer only, no refit (Round 2 section) | 0.683 / 0.679 / 0.680 / 0.673 | − C-simple +0.035 / +0.036 / +0.044 / +0.000 | RUN, NOT ADOPTED (descriptive) |
| Audibility-weighted spots inside C-simple (D49 item 1) | — | — | — | **CUT, NEVER RUN** |
| Timing-only partial-spot children + missing-spot indicators (D49 item 4) | — | — | — | **CUT, NEVER RUN** |

Sources: [decisions.md D34-D45, D49](docs/decisions.md); [rule.json](results/tables/simple_c/rule.json); [main_endpoint.csv](results/tables/diagnostics/overnight/primary/main_endpoint.csv); [d44_c_simple_plus.json](results/tables/diagnostics/d44_c_simple_plus.json); [numbers.json](final_project/figures/numbers.json).

**C's 13-family menu shows the classifier ceiling with these features.** Every family below was run inside model C on the C-simple features, with the same nested selection.

| Family | Grid | Primary main score as a lone family | Times chosen by inner CV |
|---|---|---|---|
| L2 LR | 6 C values | 0.597 | rarely |
| L1 LR | 4 C values | 0.614 | timing and shape 5-6 of 15 |
| PCA → L2 LR | k {8,16,32,64} x C {0.01, 0.1, 1} | 0.610 | grading 7 of 15 |
| PLS-DA → LR | 4 k values | 0.601 | pitch 12 of 15 |
| LDA (shrinkage, or PCA {16,32,64} → LDA) | — | 0.635 | quality 7 of 15 |
| Linear SVM | C 1e-4 to 0.1 | 0.599 | — |
| RBF SVM | C {0.3, 1, 3, 10} | 0.561 | never |
| PCA → KNN | k {16,32} x neighbours {5,15,31} | 0.470 | never |
| PCA → Gaussian NB | k {8,16,32} | 0.545 | never |
| Decision tree | depth {3,5,8} | 0.486 | never |
| Random forest | 300 trees | 0.548 | never |
| Gradient boosting on PCA-64 | lr {0.05, 0.1} | 0.497 | never |
| MLP | 64 ReLU units | 0.568 | 2 of 90 |

Most families reach training macro recall near 1.0 against 0.5-0.6 on inner validation ([REPORT.md §3](REPORT.md); [decisions.md D34, D38](docs/decisions.md)). **Trees, forests, boosting, KNN, naive Bayes and RBF SVM are therefore tested and rejected on these features.** They should not be re-proposed in the same form.

### Segmentation front ends

| Front end | S1 F1 vs experts | Effect on cycle-feature models | Effect on AST models | Status |
|---|---|---|---|---|
| Expert `.tsv` marks | reference | C-simple 0.644 | M 0.590 | ADOPTED (oracle) |
| No alignment | — | — | M-audio-only −0.015; B0-audio-only −0.052 | RUN, NOT ADOPTED |
| Rule-based detector (D18: band-pass envelope, autocorrelation period, peak picking) | 0.592-0.597 | C −0.102; C-simple −0.108 | M −0.002 | RUN, NOT ADOPTED |
| **Trained finder (D42)** | **0.894** | C-simple 0.647 (+0.003 vs expert) | D43 fix C 0.630 | **ADOPTED** (deployable) |
| Trained finder on Wiener-denoised audio (D46) | 0.893 | Grid cells 0.622-0.666 | — | RUN, NEVER CHOSEN |
| Fixed 0.8 s windows, no beat alignment (D46 negative control) | — | Grid cells 0.484-0.520 | — | RUN, NEVER CHOSEN (control worked) |
| Wiener-denoised feature input (D46 control) | — | 0.648-0.665 | — | RUN, NEVER CHOSEN |
| 1 s trim + Schmidt spike removal (D46) | — | — | — | **CUT, NEVER RUN** |
| pyPCG Springer HSMM; CUED segmenter | — | — | — | **EXCLUDED, NEVER RUN** (build tools; academic licence) |

Sources: [decisions.md D18, D42, D45, D46](docs/decisions.md); [REPORT.md §6](REPORT.md); [finder agreement CSVs](results/tables/diagnostics/overnight/finder/); [candidates_outer.csv](results/tables/overnight/primary_real/candidates_outer.csv).

**Hand-made cycle features are highly sensitive to segmentation quality. Pretrained-AST features are nearly insensitive.** The trained finder removes the dependence on expert marks entirely.

## The D46 grid searched 1,452 candidates and stayed inconclusive

**Design.** D46 pre-registered a method grid and treated "the search as the algorithm". A nested estimate of the whole search, not its best cell, is the headline ([decisions.md D46](docs/decisions.md); [Murmur method grid overnight search.md](agents/literature/reports/Murmur%20method%20grid%20overnight%20search.md)).

Each cell is defined by 11 axes: segmenter, clean-up, band x phase layout, beat aggregation, added feature family, spot fusion, reduction, classifier, imbalance handling, augmentation and ensembling. The last two are "none" in every cell. 139 cells were declared, and **110 ran**: 2 reference C-simple cells (trained finder and expert), 100 high-priority, 2 bagging and 6 controls. Every axis that was fully crossed lies inside one of these blocks:

| Block | Design | Cells |
|---|---|---|
| B1 | Family {none, MFCC, stats} x classifier {L2-LR, L1-LR, PLS-DA→LR, PCA→LDA, shrinkage LDA, nearest shrunken centroids} x reduction {none, ANOVA top-k, per-spot PCA}, on the trained finder | 54 |
| B2 | Segmenter {expert, Wiener-finder} x family x {L2, PLS, PCA-LDA, shrinkage LDA}, plus 4 fixed-window controls | 24 + 4 |
| B3 | Beat aggregation {median+IQR, 10/50/90 percentiles} x spot fusion {concat, symmetric mean+max} x 4 classifiers | 12 |
| One at a time | Band layouts (Potes 9 bands 25-400 Hz; hybrid 11 bands) x 4; per-spot decision fusion x 2; balanced bagging x 2; feature-denoise control x 2 | 14 |

Sources: [grid.yaml](code/configs/grid/grid.yaml); [decisions.md D46 amendment 4](docs/decisions.md).

The added families are defined as follows. MFCC = 13 MFCCs per cardiac state (52 features). Stats = state durations, ratios, skewness and kurtosis (21 features). Classifier grids run most regularised first:

| Classifier or reduction | Grid |
|---|---|
| L2 LR | C 1e-4 to 0.1 |
| L1 LR | C {0.01, 0.03, 0.1, 0.3}, one-vs-rest liblinear (fully converged, unlike C-simple's saga) |
| PLS | k {1, 2, 4, 8} |
| PCA-LDA | k {8, 16, 32, 64} |
| Shrinkage LDA | {OAS, 0.9, 0.6, 0.3} |
| Nearest shrunken centroids | threshold {8, 4, 2, 1, 0} |
| ANOVA top-k | {50, 200, 800} |
| Per-spot PCA | {5, 10, 20} |

Sources: [frontend_extract.py](code/analysis/overnight/grid/frontend_extract.py); [models.py](code/analysis/overnight/grid/models.py).

**Tier 2 post-processing multiplies the cells into candidates.** It is computed from saved probabilities without refitting, and is applied to every cell, including C-simple's:

| Element | Specification |
|---|---|
| Calibration | One temperature per (cell, task, outer fold), always applied: 41 values from 0.1 to 10, fitted by class-balanced log loss on inner out-of-fold probabilities |
| Prior shift | **tau ∈ {1, 0.5, 0, 1.5}**, with score_c = log p_c + (1 − tau) log π_c (π = outer-training class frequencies). tau = 1 is the cell as fitted; tau = 1.5 over-corrects toward rare classes |
| Presence gate ∈ {none, soft, hard} | Soft replaces P(Normal) by P(no murmur). Hard predicts Normal if the cell's presence model gives P(murmur) < 0.5, else the best murmur class |
| Vote | Four-family soft vote (L2, L1, PLS, PCA-LDA), only on the 9 B1 front ends |
| Fusion | Mean or geometric mean, per-spot cells only |

That gives (108 single cells + 9 votes + 2 per-spot cells x 2 fusions) = 121 bases x 4 tau x 3 gates = **1,452 candidates**. The deployable procedure saw the 1,296 that use no expert marks ([procedure.py](code/analysis/overnight/grid/procedure.py); [candidates_outer.csv](results/tables/overnight/primary_real/candidates_outer.csv)).

**Selection procedure, per task and outer fold.** All candidates are scored by pooled inner out-of-fold macro recall. The top 20 are re-scored on 2 extra inner repeats with refits, and the best mean over 3 runs wins. Ties go to fewest features, then the simplest family, then the simplest Tier-2 level. Two procedures were run: "deployable" (no expert marks, compared with C-simple on the trained finder; this is the primary contrast) and "oracle" (all candidates, compared with C-simple on expert marks) ([procedure.py](code/analysis/overnight/grid/procedure.py); [decisions.md D46](docs/decisions.md)).

**Verdict: both contrasts Inconclusive.**

| Procedure | Partition | Nested search | C-simple ref | Diff [95% CI] |
|---|---|---|---|---|
| deployable | primary | 0.665 | 0.647 | +0.018 [−0.013, +0.050] |
| deployable | rep1 | 0.691 | 0.643 | +0.048 [+0.019, +0.079] |
| deployable | rep2 | 0.686 | 0.636 | +0.050 [+0.022, +0.080] |
| deployable | rep3 | 0.660 | 0.673 | −0.013 [−0.046, +0.020] |
| oracle | primary | 0.668 | 0.644 | +0.024 [−0.013, +0.064] |
| oracle | rep1 | 0.696 | 0.633 | +0.062 [+0.026, +0.097] |
| oracle | rep2 | 0.692 | 0.637 | +0.055 [+0.018, +0.092] |
| oracle | rep3 | 0.660 | 0.645 | +0.015 [−0.029, +0.056] |

Source: [d46_verdict.csv](results/tables/overnight/d46_verdict.csv).

The rule for "Better" failed because the lower bound was above 0 on only 2 of 4 partitions; "Equivalent" failed because no 90% CI fit inside ±0.03 ([decisions.md D46 result](docs/decisions.md)).

Per-task deployable deltas (point estimates only; no per-task CIs are stored):

| Task | primary | rep1 | rep2 | rep3 |
|---|---|---|---|---|
| timing | +0.048 | +0.026 | +0.054 | −0.030 |
| shape | +0.016 | +0.105 | +0.084 | +0.062 |
| pitch | +0.019 | +0.055 | +0.013 | −0.018 |
| quality | −0.011 | +0.006 | +0.049 | −0.067 |

**Shape improved on all four partitions** ([contrast_deployable.json](results/tables/overnight/primary_real/contrast_deployable.json)). Grading, outside the main score, rose from 0.782-0.824 to 0.820-0.849 ([summary.json](results/tables/overnight/primary_real/summary.json)). A Bayesian correlated t-test on the 20 fold differences gives a mean of +0.022, P(ROPE ±0.03) 0.623 and P(better) 0.365 ([bayes_correlated_ttest.json](results/tables/overnight/round2/descriptive/bayes_correlated_ttest.json)).

**What the search chose.** Over 200 real-label selections (4 partitions x 2 procedures x 5 tasks x 5 folds), only **27 of 110 cells were ever picked**: 18 standalone and 9 only as vote members. **83 ran and were never chosen.** The pattern by task:

| Task | What was chosen |
|---|---|
| Timing | Four-family vote on MFCC+ANOVA (6 of 20 deployable choices); ANOVA in 19 of 20 |
| Shape | MFCC+ANOVA+L2-LR (6 of 20) or votes; Tier 2 used the hard gate in 36 of 40 |
| Pitch and quality | Mostly C-simple's own cell (pitch 12/20, quality 11/20) plus a tau/gate tweak. Quality used the hard gate in 40 of 40; pitch's most common level was tau 1.5 + hard (19 of 40) |
| Overall | The trained-finder segmenter won every timing and shape selection, and the 8 x 26 layout won all 200 selections |

Source: [selection_deployable.csv and selection_oracle.csv](results/tables/overnight/primary_real/), recomputed in the grid notes.

Inner CV also picked 18, 17, 15 and 18 distinct winners in the 25 task x fold slots per partition, which shows how unstable the selection is ([Research grade audit and future work.md](agents/literature/reports/Research%20grade%20audit%20and%20future%20work.md)).

**Cell-level status (all ran on all four partitions plus the null):**

| Cell group | Status | Fixed-configuration main score (tau 1, no gate, mean of 4 partitions; post hoc, optimistic) |
|---|---|---|
| B1 trained-finder + {none, MFCC, stats} + ANOVA + {L2, PLS, PCA-LDA}; stats+ANOVA+L1; PLS on per-spot PCA; votes on {none, MFCC, stats}+ANOVA and stats+{none, per-spot PCA} | RUN, CHOSEN | Best: stats+ANOVA+PLS 0.681, none+ANOVA+PLS 0.681, MFCC+ANOVA+PLS 0.679, votes 0.676-0.678 |
| C-simple reference (trained finder) | RUN, CHOSEN (49 wins, most of any cell) | 0.650 (best Tier-2 variant 0.690) |
| C-simple reference (expert) | RUN, CHOSEN (7 oracle wins) | 0.640 |
| B3 percentile+symmetric+{L2, PLS}; median-IQR+symmetric+PLS | RUN, CHOSEN | pct+sym+PLS 0.677 |
| B1 none/none and MFCC/none cells (all classifiers); none/per-spot-PCA and MFCC/per-spot-PCA cells other than PLS; every shrinkage-LDA and nearest-shrunken-centroid cell (stats/none cells won only as vote members) | RUN, NEVER CHOSEN | NSC 0.609-0.657 |
| B2 expert x family x 4 classifiers (12) | RUN, NEVER CHOSEN | 0.589-0.640 |
| B2 Wiener-finder x family x 4 classifiers (12) | RUN, NEVER CHOSEN | 0.622-0.666 |
| B3 percentile+concat (4); median-IQR+symmetric {L2, PCA-LDA, sLDA}; pct+symmetric {PCA-LDA, sLDA} | RUN, NEVER CHOSEN | pct+sym+sLDA was the best fixed configuration on rep1 and rep3 (0.694) yet never selected |
| Potes 9-band and hybrid 11-band layouts (8) | RUN, NEVER CHOSEN | 0.615-0.657 |
| Per-spot decision fusion (patient label copied to spots), mean/geo | RUN, NEVER CHOSEN | 0.631-0.648 |
| Balanced bagging x {L2+per-spot PCA, PCA-LDA+ANOVA} | RUN, NEVER CHOSEN | 0.620, 0.641 |
| Fixed windows; feature denoise (controls) | RUN, NEVER CHOSEN | 0.484-0.520; 0.648-0.665 |

Sources: [candidates_outer.csv](results/tables/overnight/primary_real/candidates_outer.csv); [winners_curse.json](results/tables/overnight/primary_real/winners_curse.json).

**Cut and excluded items have no result of any kind:**

| Item | Status | Reason |
|---|---|---|
| MIL beat pooling x {trained finder, expert, fixed} (3 cells) | **CUT, NEVER RUN** (amendment 3) | Null versions took > 35 CPU-min each, unfinished, against a 13-min estimate |
| Phase bins 12 (2/5/2/3) and 4 (1/1/1/1) x {finder, expert, fixed} x {L2, sLDA} (12 cells) | **CUT, NEVER RUN** (amendment 4) | Budget. This removed the only beat-representation x segmenter crossing |
| Trim + spike clean-up; catch22 per state; 20% trimmed-mean pooling; audibility-weighted spots; concat+mean spots; ridge x 2; LightGBM + per-spot PCA; wavelet scattering; envelope FPCA; SMOTE after ANOVA (14 cells) | **CUT, NEVER RUN** (amendment 4) | Budget |
| Elastic-net LR; stability-selected L1; joint stacking on all-task OOF probabilities; ordinal grading (Frank-Hall); beat-bootstrap augmentation; bagged winner; bagged shrinkage LDA; L1-LR in B2/B3 (so votes exist only on B1 fronts); PLS k = 16 | **CUT, NEVER RUN** (at declaration) | Cost |
| SMOTE with LDA/sLDA/NSC/QDA; label-corrupting augmentation (pitch shift, time stretch, reversal, gain) | **EXCLUDED, NEVER RUN** | Design reasoning |
| Frozen AST, CNN14, BEATs inside the grid | **EXCLUDED, NEVER RUN** | "Already run" (C-ast, CNN14); BEATs never run anywhere |
| MiniRocket/MultiRocket; pyPCG; TabPFN v2; CardioPHON | **EXCLUDED, NEVER RUN** | numpy downgrade; build tools; licence token; budget |
| D47, D48 (two audit-and-refine rounds); D49 (Phase 6 reruns) | **CUT, NEVER RUN** | "now post hoc" |

Sources: [decisions.md D46 amendments 3-4, D46 result](docs/decisions.md); [grid.yaml](code/configs/grid/grid.yaml).

**The crossing was partial.** Band layout, clean-up, per-spot fusion and bagging were tested only one at a time from the base front end. So MFCC was never combined with the 9- or 11-band layouts or with percentile or symmetric pooling, and the four-family vote was never tried on Wiener, expert, percentile or symmetric front ends (inference from [grid.yaml](code/configs/grid/grid.yaml)).

## Round 2 targeted wrong-type errors and found three repeatable signals

**Why it was run.** An audit had found that most remaining errors are a wrong murmur type rather than a missed murmur. Every attribute head, and the D46 gates, had been trained on all children, about 80% of them Normal. Round 2 was kept small to limit winner's-curse optimism. All cells use the trained finder, the frozen C-simple copy and the D46 folds, and **MO is the primary scale** ([decisions.md D50](docs/decisions.md)).

| Cell | Definition | Role |
|---|---|---|
| **R0** | C-simple's saved D46 cell. tau 1.5 prior shift (score = log p − 0.5 log π), then a hard gate: Normal if the same cell's raw P(murmur) < 0.5, else the best murmur class. No refit | Reference |
| **R1** | Same gate. Timing, shape, pitch and quality heads use C-simple's 17-setup menu, fitted **only on murmur-class training children** (about 95 per fold). Selection by pooled inner murmur-class macro recall on one inner split; ties to the earlier setup; tau 1.5 on murmur-class frequencies | Confirmatory C1 = R1 − R0 |
| **R2** | R1 + a **155-column physics block** concatenated to the 3,340 features (spec below) | Confirmatory C2 = R2 − R1 |
| **R3** | R1's hurdle with a **TabICLClassifier** head (tabicl 2.2.1, defaults, random_state 0, CPU). 95 inputs: PCA-64 of the standardised 3,340 features (scaler and PCA fitted label-free on all outer-training children) + 31 loudest-spot physics descriptors. No inner menu | Exploratory |
| **T** | Joint timing x shape decoding for gate-positive children: choose the pair maximising log p(t) + log p(s) + λ·PMI(t,s). PMI is add-one smoothed from outer-training children; λ ∈ {0, 0.5, 1} chosen per fold on inner OOF MO. Applied to R0 and R1 | Exploratory |

Sources: [cells.py](code/analysis/overnight/round2/cells.py); [r3_tabicl.py](code/analysis/overnight/round2/r3_tabicl.py); [joint_decoding.py](code/analysis/overnight/round2/joint_decoding.py).

**The physics block** is 31 label-free descriptors per spot x 4 spots, plus a copy of the loudest spot (largest mean 150-400 Hz excess). It is built from median-over-beats log-energy envelopes (32 points per beat) in three bands: 25-150, 150-400 and 400-800 Hz. Per band, the excess curve is the systolic envelope minus the median of diastolic points 8-23, taken on systolic points 2-29. From it come 9 values per band, 27 in all:

| # | Per-band descriptor |
|---|---|
| 1 | Mean excess |
| 2 | Max excess |
| 3 | Peak position |
| 4 | Fraction of points above 6 dB |
| 5 | Onset (first point above 6 dB) |
| 6 | Offset (last point above 6 dB) |
| 7 | Early-third minus late-third |
| 8 | Linear coefficient of a quadratic fit |
| 9 | Quadratic coefficient of that fit |

Four spectral values come from the 8 x 26 median matrix: excess-weighted centroid, high-frequency limit (highest band with excess ≥ 6 dB), spectral flatness and bandwidth. All thresholds are fixed and nothing is fitted ([cells.py](code/analysis/overnight/round2/cells.py)).

**Absolute scores (MO / main):**

| Cell | primary | rep1 | rep2 | rep3 |
|---|---|---|---|---|
| C-simple (argmax, no gate) | 0.550 / 0.647 | 0.545 / 0.643 | 0.526 / 0.636 | 0.585 / 0.673 |
| R0 | 0.584 / 0.683 | 0.576 / 0.679 | 0.578 / 0.680 | 0.572 / 0.673 |
| R1 | 0.546 / 0.654 | 0.555 / 0.663 | 0.545 / 0.654 | 0.555 / 0.663 |
| R2 | 0.583 / 0.682 | 0.579 / 0.681 | 0.555 / 0.662 | 0.560 / 0.666 |
| **R3 (TabICL)** | 0.580 / 0.680 | 0.602 / 0.698 | 0.593 / 0.691 | **0.644 / 0.728** |
| D46 nested deployable search | 0.559 / 0.665 | 0.589 / 0.691 | 0.587 / 0.686 | 0.555 / 0.660 |

Sources: [round2_contrasts.json](results/tables/overnight/round2/cells/round2_contrasts.json); [r3_tabicl.csv](results/tables/overnight/round2/cells/r3_tabicl.csv); [SUMMARY.md](results/tables/overnight/round2/descriptive/SUMMARY.md).

**Contrasts on the MO scale:**

| Contrast | primary | rep1 | rep2 | rep3 | Status |
|---|---|---|---|---|---|
| C1 = R1 − R0 [97.5% CI] | −0.038 [−0.080, +0.007] | −0.021 [−0.068, +0.027] | −0.033 [−0.076, +0.016] | −0.016 [−0.069, +0.039] | Confirmatory, **Inconclusive** (negative on 4/4). Murmur-only heads RUN, NOT ADOPTED |
| C2 = R2 − R1 [97.5% CI] | +0.037 [+0.008, +0.069] | +0.024 [−0.015, +0.065] | +0.009 [−0.032, +0.052] | +0.005 [−0.026, +0.034] | Confirmatory, **Inconclusive** (positive on 4/4, lower bound > 0 on 1). Physics block RUN, NOT ADOPTED |
| R2 − R0 | −0.001 | +0.003 | −0.024 | −0.012 | Exploratory |
| R0 − C-simple (main score [95% CI]) | +0.035 [+0.013, +0.059] | +0.036 [+0.014, +0.061] | +0.044 [+0.017, +0.071] | +0.000 [−0.021, +0.022] | Descriptive. Decision layer RUN, NOT ADOPTED |
| R0 − C-simple (MO) | +0.035 | +0.031 | +0.052 | −0.014 | Descriptive |
| R3 − R1 [97.5% CI] | +0.034 [−0.026, +0.085] | +0.046 [−0.004, +0.102] | +0.048 [−0.001, +0.096] | +0.088 [+0.031, +0.146] | Exploratory. TabICL RUN, NOT ADOPTED |
| R3 − R0 | −0.004 | +0.026 | +0.015 | +0.072 [+0.015, +0.130] | Exploratory |
| R3 − R2 | −0.003 | +0.023 | +0.038 | +0.084 [+0.029, +0.139] | Exploratory |
| T on R0 (MO, timing + shape) | +0.027 [−0.002, +0.059] | +0.029 [−0.019, +0.077] | +0.044 [+0.006, +0.087] | +0.049 [+0.012, +0.091] | Exploratory. Joint decoding RUN, NOT ADOPTED |
| T on R1 | −0.019 [−0.041, −0.002] | +0.016 | +0.052 | +0.014 | Exploratory |

Sources: [round2_contrasts.csv](results/tables/overnight/round2/cells/round2_contrasts.csv); [r3_tabicl.json](results/tables/overnight/round2/cells/r3_tabicl.json); [joint_decoding.csv](results/tables/overnight/round2/cells/joint_decoding.csv).

**Bayesian correlated t-tests** (20 fold differences, ROPE ±0.04):

| Contrast | Mean | P(ROPE) | P(better) |
|---|---|---|---|
| C1 | −0.027 | 0.690 | 0.008 |
| C2 | +0.018 | 0.902 | 0.097 |
| R3 − R1 | +0.056 | 0.30 | 0.69 |

Source: [round2_contrasts.json](results/tables/overnight/round2/cells/round2_contrasts.json). **The named model stays C-simple** by the D50 rule.

**Per-task mechanics matter for what to try next.**

| Effect | primary | rep1 | rep2 | rep3 | Reading |
|---|---|---|---|---|---|
| C1 timing | −0.142 | −0.069 | −0.063 | −0.001 | Murmur-only training hurt timing |
| C1 pitch | −0.062 | −0.095 | −0.119 | −0.044 | Murmur-only training hurt pitch |
| C2 shape | +0.032 | +0.066 | +0.074 | +0.038 | Physics helped shape |
| R2 − R0 shape | +0.082 | +0.108 | +0.094 | +0.077 | Shape gain holds against the all-children reference... |
| R2 − R0 pitch | −0.044 | −0.057 | −0.066 | −0.079 | ...but pitch falls |
| R3 − R1 timing | +0.185 | +0.120 | +0.132 | +0.212 | R3's gain is almost entirely a timing recovery |
| R3 vs R2 shape | −0.094 | −0.043 | −0.043 | +0.019 | R3 is below R2 on shape |

Source: [round2_contrasts.json](results/tables/overnight/round2/cells/round2_contrasts.json); [r3_tabicl.csv](results/tables/overnight/round2/cells/r3_tabicl.csv).

The report's reading is that Normal children help the heads learn what background sound looks like ([REPORT.md "Round 2"](REPORT.md)). T's gain on R0 is mostly shape: shape MO rose from 0.491 to 0.543 on primary and from 0.481 to 0.553 on rep2. Mid recall moved by at most one child ([joint_decoding.json](results/tables/overnight/round2/cells/joint_decoding.json)). Round 2 also differed from what the literature recommended:

| Element | Recommended | Implemented |
|---|---|---|
| R1 menu | Two members {ANOVA-k → L2-LR, shrinkage LDA on PCA}, three inner repeats | C-simple's 17 setups, one inner run |
| R2 descriptors | Median + IQR over beats, plus a rolloff and a fine-resolution spectrum | Median envelopes only |
| T | Joint frequency, timing x shape and pitch x grade | PMI, timing x shape only |

Source: [Murmur method combinations and new methods.md](agents/literature/reports/Murmur%20method%20combinations%20and%20new%20methods.md); [cells.py](code/analysis/overnight/round2/cells.py).

## Diagnostics show a decision-rule problem on small, noisy classes

**C-simple ranks murmurs well but decides badly on rare types.** The murmur-vs-none AUC is **0.927** (trained finder 0.929, M 0.902, B0 0.795). Macro one-vs-rest AUC by task:

| Task | AUC, expert marks | AUC, trained finder |
|---|---|---|
| grading | 0.921 | 0.913 |
| timing | 0.843 | 0.862 |
| shape | 0.863 | 0.879 |
| pitch | 0.918 | 0.925 |
| quality | 0.818 | 0.872 |

Source: [roc_auc.csv](final_project/figures/roc_auc.csv).

Per-class recall on primary, expert marks:

| Task | Recall by class |
|---|---|
| timing | Early 0.634, **Mid 0.25**, Holo 0.569 |
| shape | Decrescendo 0.50, Diamond 0.773, **Plateau 0.347** |
| pitch | Low 0.60, Medium 0.636, High 0.871 |
| quality | **Blowing 0.302**, Harsh 0.615 |
| grading | Soft 0.616, Loud 0.935 |

Source: [recall_precision.csv](results/tables/diagnostics/overnight/primary/recall_precision.csv).

The main confusions:

| Task | Main confusions |
|---|---|
| Shape | Plateau → Decrescendo 18, → Diamond 17 (correct 25 of 72) |
| Quality | Blowing → Harsh 19, → Normal 18 |
| Timing | Holo → Early 14 |
| Pitch | Normal → Low 70: the main false-alarm source |

Source: [confusion_long.csv](results/tables/diagnostics/overnight/primary/confusion_long.csv).

Across tasks and partitions, 0.176 of murmur records are called Normal and **0.285 get the wrong murmur type** (search: 0.164 and 0.298) ([SUMMARY.md](results/tables/overnight/round2/descriptive/SUMMARY.md)). Every core model is wrong on 5 of 12 Mid, 19 of 53 Blowing and 17 of 72 Plateau children ([suspected_label_errors_counts.csv](results/tables/diagnostics/overnight/primary/suspected_label_errors_counts.csv)). Wilson intervals on primary are wide, for example Mid 0.333 [0.138, 0.609] and Plateau 0.347 [0.248, 0.462] ([per_class_recall_wilson.csv](results/tables/overnight/round2/descriptive/per_class_recall_wilson.csv)).

**Calibration, conformal prediction and abstention** were measured on C-simple only. The search saved hard predictions only.

| Analysis | Finding |
|---|---|
| Raw probabilities | Class weights bias them toward murmur: mean P(Normal) 0.57-0.70 against a true 0.80 |
| Prior correction (p_c x π_c) | Fixes calibration (presence ECE about 0.12-0.13 → 0.035-0.056; with temperature 0.029-0.037) but **lowers macro recall** (timing 0.588 → 0.450) |
| Standard conformal sets | Under-cover rare classes, e.g. Plateau 0.302 at α = 0.2 |
| Prior-adjusted conformal score | Repairs coverage (Plateau 0.774, Blowing 0.887) at set sizes of 1.67-2.31 |
| Selective classification at 70% coverage | Lifts shape macro recall 0.568 → 0.652, but sheds rare classes first (Decrescendo kept 0.427 vs Normal 0.70-0.75) |

Sources: [probability_metrics.csv](results/tables/diagnostics/overnight/primary/probability_metrics.csv); [calibration_presence.csv, conformal_per_class.csv, selective_at_coverage.csv](results/tables/overnight/round2/descriptive/).

**Labels themselves are noisy.** On the 30 children with two records in the cohort (29 labelled pairs), label-vs-label κ is:

| Task | κ [95% CI] |
|---|---|
| grading | 0.709 |
| timing | 0.663 |
| shape | 0.556 |
| pitch | 0.457 [0.250, 0.663] |
| quality | 0.570 |
| presence | 0.861 |

For pitch and shape, C-simple's prediction agrees with the other visit's label about as well as the labels agree with each other: 0.49-0.58. That is suggestive of a near-ceiling, given n = 29 ([label_ceiling_kappa.csv](results/tables/overnight/round2/descriptive/label_ceiling_kappa.csv)). An oracle "any core model right" reaches a main score of 0.852 ([oracle_ceiling.csv](results/tables/diagnostics/overnight/primary/oracle_ceiling.csv)). No subgroup (age, sex, campaign, length, segmentation quality) stands out once Wilson intervals are applied ([error_breakdowns.csv](results/tables/diagnostics/overnight/primary/error_breakdowns.csv)).

**Where the weights sit.** Systole bins (46% of bins) carry most of the weight, and the relative-dB view dominates for timing and shape:

| Task | Systole share of \|weight\| | Relative-dB view share |
|---|---|---|
| timing | 67.9% | 0.756 |
| shape | 51.1% | 0.678 |
| pitch | 56.1% | 0.549 |
| quality | 50.8% | 0.566 |

Spot shares are fairly even ([coef_shares.csv](results/tables/diagnostics/overnight/primary/coefficient_maps/coef_shares.csv)).

**Label structure is strong and still unused at decision time, apart from T.** Among about 120 murmur children:

| Pattern | Count or statistic |
|---|---|
| Mid-systolic is Diamond | 12 of 12 |
| Early-systolic is Diamond | 0 of 41 |
| High pitch is grade III | 30 of 31 |
| Blowing is Low pitch | 35 of 53 |
| Diamond is Harsh | 19 of 22 |
| Cramér's V, timing x shape / pitch x grade | 0.49 / 0.61 |
| Cramér's V, quality vs any other attribute | 0.23-0.30 |
| Four-attribute combinations | 28, of which 12 are singletons |

Source: [Murmur method combinations and new methods.md](agents/literature/reports/Murmur%20method%20combinations%20and%20new%20methods.md), computed from `data/processed/patients.csv`.

Grade is almost a spread variable: grade I is never heard at all four spots, II is at all four in 25 of 27, and III always is. Within the all-four stratum, C-simple separates Soft from Loud at 0.807 [0.708, 0.906] ([grade_all_four_test.csv](results/tables/diagnostics/overnight/primary/grade_all_four_test.csv)).

## Nulls and controls behave; the open items are protocol gaps

The negative controls behaved as intended:

| Control | Result |
|---|---|
| C-simple, real features, permuted labels | 0.2677 and 0.2813 against chance 0.2708; all 10 task rows include chance ([perm_null_csimple.json](results/tables/overnight/perm_null_csimple.json)) |
| Whole D46 search, one grouped label permutation | Nested estimates 0.266 (deployable) and 0.275 (oracle). The best fixed null configuration (trained finder + ANOVA + PLS, tau 1.5, hard gate) scored 0.319, a **+0.044 winner's curse** from picking after the fact ([primary_null1/winners_curse.json](results/tables/overnight/primary_null1/winners_curse.json)) |
| Real-label winner's-curse gaps | +0.025, −0.002, +0.004, +0.034 |
| Effective number of independent configurations (Li & Ji) | 254 / 255 / 262 / 261 real, **243** on the null; Nyholt about 898 real ([winners_curse.json](results/tables/overnight/primary_real/winners_curse.json)) |
| Quick null gate before the real run | 113 null cells, 0.268 [0.240, 0.296] ([decisions.md D46 note 2](docs/decisions.md)) |
| Scrambling outer-test labels | Leaves predictions unchanged |
| Synthetic "no murmur sound" control | At chance ([report.md §3.1](final_project/report.md)) |
| Fixed-window segmenter control | Fell to 0.48-0.52, as expected |

Sources as cited in the table.

The **corrections and conflicts the researchers flagged** must travel with these numbers:

| # | Issue | Correct reading |
|---|---|---|
| 1 | Five-task vs four-task scale | `summary_mean_over_tasks.csv` averages over five tasks including grading, so its values run higher: C-simple 0.678 vs 0.644 main; M-CNN14 0.386 vs 0.357; the B0 re-implementation 0.497. The main score is always four-task ([diagnostics summary](results/tables/diagnostics/primary/summary_mean_over_tasks.csv)) |
| 2 | Effective number of configurations | **243 is the null-label Li-Ji figure; 254 is real-label primary** |
| 3 | C-simple permutation null | Summarised from **only 2 permutations**. Logs show permutations 3 and 4 finished and 5 started, but the summary was never refreshed. Grid null folders 2-4 exist; only null 1 is summarised ([perm_null.log](results/run_logs/overnight/perm_null.log)) |
| 4 | Learning curve | Run on **model C (13 families), not C-simple**. Selection was not redone at smaller sizes |
| 5 | C-simple-plus | 0.649, **+0.004 [−0.032, +0.042]: not an improvement**, despite timing +0.086 |
| 6 | Missing decisions | **D47 and D48 have no entries; D49 was declared but never run**. Two entries are numbered D22; D49 sits after the D46 result in the log; D46 has no "amendment 2" (there is a "note 2") |
| 7 | Menu size | D39 counted 18 pipelines (with shrinkage LDA); D41's canonical menu is 17 |
| 8 | MLP in model C | "Never selected" (D37) was corrected to 2 of 90 (D38) |
| 9 | Trained finder − M CI | D42's [+0.008, +0.106] resampled patient_id; recomputed by child group it is [+0.009, +0.103]. Trained finder − expert is quoted as [−0.029, +0.038] and also [−0.030, +0.038] |
| 10 | Old-finder score | The finder docstring says about 0.57; the measured C-simple old-finder score is 0.536 |
| 11 | Mean P(Normal) | 0.64 is the grading head; the cross-task range is 0.57-0.70 |
| 12 | Two-visit κ | Two sets are quoted: 56-70 children with all two-visit records (presence 0.61) vs 30 children with both visits in the cohort (presence 0.861). The literature's 140-child set was not used |
| 13 | Oracle ceiling | 0.852 uses six core models; 0.797 uses four (C-simple, C, M, B0-cw) |
| 14 | Murmur-child count | About 120 murmur children in the label crosstabs; 119 in the presence labels |
| 15 | Selection blinding | The four-family choice for C-simple was **not blind**: family scores were known |
| 16 | Elastic net | grid.yaml says "kept after ANOVA", but no elastic-net cell exists |
| 17 | Beat representation x segmenter | Amendment 3 claimed the phase-bin cells covered this crossing; amendment 4 then cut them all |
| 18 | Specification curve | The D46 spec curve and per-attribute fANOVA effects were declared but no output was found |
| 19 | D46 per-task deltas | Point estimates only |

Sources: [decisions.md](docs/decisions.md), and the files named in the research notes.

## What remains untested or only partly tested

Expected effects below are the literature reports' own estimates, on the main score unless marked MO. All sit at or below the main-score MDD of 0.04-0.06 (MO 0.055-0.08). Realised Round 2 effects ranged from −0.038 to +0.088 MO ([Murmur method combinations and new methods.md](agents/literature/reports/Murmur%20method%20combinations%20and%20new%20methods.md); [CirCor papers gaps methods datasets.md](agents/literature/reports/CirCor%20papers%20gaps%20methods%20datasets.md)). Items marked **CUT** were declared and cut; **PARTLY** means some form ran; **NEVER DECLARED** means only recommended.

**Combinations of the Round 2 positives (none run).** These are the most direct follow-ups, and none has an expected effect stated in the notes ([decisions.md D50 result](docs/decisions.md); [REPORT.md](REPORT.md)):

| Combination | Notes |
|---|---|
| R0 (all-children heads) + physics block | Named Round 3 candidate |
| Joint decoding on R2, R3 or R0+physics | Named Round 3 candidate |
| TabICL head on all children | Named in REPORT as a follow-up |
| TabICL + joint decoding | — |
| Per-task head choice | E.g. physics/R2 for shape, TabICL/R3 for timing, C-simple for pitch |
| R0's gate + tau on D46 winners combined with physics or TabICL | — |
| C-simple + M probability ensemble | M probabilities exist on primary only; expected +0.01 to +0.02 |

**Features and representations:**

| Item | Status | Expected effect |
|---|---|---|
| Phase bins 12 and 4 | CUT | ≈ 0 |
| catch22 per state | CUT (package installed) | ≈ 0 |
| Wavelet scattering | CUT (package installed) | Low priority |
| Envelope FPCA | CUT | — |
| 20% trimmed-mean pooling | CUT | — |
| Trim + spike clean-up | CUT | — |
| QUANT interval quantiles on median-beat envelopes (numpy) | NEVER DECLARED | 0 to +0.02 |
| MiniRocket/MultiRocket/Hydra | EXCLUDED (numpy conflict) | — |
| Two-resolution systolic spectrum (Welch 64-100 ms, 10-15 Hz bins, 50-400 Hz, systole − diastole) | NEVER DECLARED | Pitch 0 to +0.03; main ≤ +0.01 |
| Diastolic-floor-relative view as its own view | PARTLY (inside physics only) | ≤ +0.01 |
| Physics block with IQR over beats, rolloff, about 30 per spot | PARTLY | Main 0 to +0.02; MO 0 to +0.04 |
| Standalone descriptor-only model | NEVER DECLARED | — |
| Bilinear band x phase LR (about 154 parameters per class) | NEVER DECLARED | ±0.02 |
| B-spline coefficient LR | NEVER DECLARED | ≤ +0.01 |
| Sparse group lasso | NEVER DECLARED | ≤ +0.01 |
| Quality-aware or representative beats | NEVER DECLARED | 0 to +0.02 |
| Spatial-profile (inter-spot ratio) features | NEVER DECLARED | ≤ +0.01 |
| CUED-style HSMM timing masks | PARTLY (D44 energy shares +0.007) | +0.01 to +0.03 |
| MFCC/stats families crossed with 9/11-band layouts or percentile/symmetric pooling | Never crossed | — |
| CQT/gammatone/ERB, wavelet packets, deltas | NEVER DECLARED (judged redundant) | ≈ 0 |

**Learners and heads:**

| Item | Status | Expected effect |
|---|---|---|
| Ridge | CUT | — |
| LightGBM | CUT | — |
| Elastic net | CUT | — |
| Stability-selected L1 | CUT | — |
| SMOTE | CUT | — |
| Bagged / random-subspace L2-LR with in-bag ANOVA | CUT | 0 to +0.01; lowers partition spread |
| Shrinkage LDA as a murmur-only head; the recommended two-member hurdle with 3 inner repeats | PARTLY (sLDA never chosen in D46) | ≤ +0.01; hurdle MO 0 to +0.06 |
| TabPFN v2 | EXCLUDED (licence token) | Same as TabICL |
| TabICL on all children | PARTLY (murmur-only only) | −0.03 to +0.02 |
| Joint stacking / StaPLR multi-view stacking on all-task OOF probabilities | CUT | 0 to +0.02 |
| Multi-output PLS across tasks; classifier chains | NEVER DECLARED | ≤ +0.01 |
| SSL / mean-teacher CNN; pretrained CNN ensemble (D49) | CUT | — |
| Fair published comparators (SepConv-ResNet ensemble; feature attention without oracle filtering; multi-task heads) | NEVER DECLARED | ≤ +0.01 stacked |

**Label structure and decoding:**

| Item | Status | Expected effect |
|---|---|---|
| Pitch x grade joint decoding (High is grade III in 30 of 31) | NEVER DECLARED | — |
| Joint decoding with a joint-frequency prior instead of PMI | NEVER DECLARED | Timing +0.01 to +0.03; main ≤ +0.01-0.02 |
| Ordinal (Frank-Hall) grading; grade = P(all four spots) x P(III \| all four) | CUT | Outside main score |
| Constrained timing x shape powerset | NEVER DECLARED | ≤ +0.01 |
| Gate thresholds other than P(murmur) = 0.5; tau values outside {0, 0.5, 1, 1.5} | Not in any plan (inference) | — |
| Mid merge/drop sensitivity | NEVER DECLARED | — |
| cleanlab label-issue flags (report only) | NEVER DECLARED | — |

**Spot fusion:**

| Item | Status | Expected effect |
|---|---|---|
| Location-masked per-spot targets (spot label absent where the murmur is not heard) with argmax-presence or stacking readout | NEVER DECLARED; the copied-label per-spot arm ran and was never chosen | 0 to +0.03 |
| Audibility / presence-weighted / top-k spot pooling | CUT (D46 and D49) | ≤ +0.01 |
| Concat+mean spots | CUT | — |
| Attention-MIL over spots or beats | CUT (> 35 CPU-min per cell) | Judged "drop" |

**Pretrained encoders:**

| Item | Status | Expected effect |
|---|---|---|
| BEATs | EXCLUDED | ≈ 0 or negative |
| CLAP audio tower, phase-pooled | NEVER DECLARED | ≤ 0 to +0.01 |
| OPERA-CT, Audio-MAE, HeAR, YAMNet/VGGish, wav2vec2, EnCodec/DAC | NEVER DECLARED | ≈ 0 |
| M2D | EXCLUDED (licence) | — |
| CardioPHON | EXCLUDED (budget) | — |
| S1-phase-pooled AST/CNN14 embeddings | CUT | — |
| M-unfiltered | CUT | — |
| 750 Hz AdaBN split | FAILED | — |
| M-cycle with trained finder on rep1/rep2 + branch-collapse check | CUT (D49) | — |
| Fine-tuning or SSL pretraining | Infeasible on CPU | — |

**Data:**

| Item | Status | Expected effect |
|---|---|---|
| All 942 children (all tasks) | PARTLY (D44 training-only: −0.014) | +0.01 to +0.03 |
| Partial-spot children for timing only, with missing-spot indicators | CUT (D49) | — |
| Beat-bootstrap augmentation | CUT | — |
| PhysioNet 2016 training-b loudness ranking | NEVER DECLARED | — |
| CirCor hidden-set locked test; ZCHSound; PASCAL | NEVER DECLARED (access or licence) | — |
| C-simple learning curve | Never run (model C only) | — |
| Blinded relabelling of children every model gets wrong | NEVER DECLARED (needs a clinician) | — |

**Rigour and protocol:**

| Item | Status |
|---|---|
| Repeated nested CV (10 x 5) with Nadeau-Bengio or Bates intervals | NEVER DECLARED |
| C-simple permutation nulls 3-5, and 20-100 permutations | PARTLY |
| Grid nulls 2-4 summarised; nulls on rep1-rep3 | PARTLY |
| Protocol audit S1 (ignore Additional ID), S2 (recording-level split), S3 (segment-level split), S5 (oracle location filter), S6 (accuracy or murmur-only cohorts) | NEVER DECLARED |
| Leave-one-campaign-out (2014 vs 2015; mean durations 28.7 vs 19.1 s) and leave-one-age-group-out | NEVER DECLARED |
| Rerun excluding the 28 children whose beat marks leaked into finder training | NEVER DECLARED |
| Specification curve and fANOVA attribution | PARTLY (code exists, no output) |
| MO-scale MDD recomputed from actual bootstrap variance | NEVER DECLARED |
| Attribute and location calibration; Dirichlet calibration | NEVER DECLARED |
| APS/RAPS/clustered conformal | NEVER DECLARED |
| Descriptive toolkit applied to R0-R3 | NEVER DECLARED |
| Label-ceiling simulation and Dawid-Skene | NEVER DECLARED |
| TRIPOD+AI, REFORMS and PROBAST+AI reporting | NEVER DECLARED |

## Conclusion

The record turns on one asymmetry. The classifier and fusion side has been explored almost to exhaustion: 13 families, a 1,452-candidate nested search, hurdles, gates and votes. Each change moves the main score by 0.00-0.05, inside the noise. The changes that moved the score a lot all changed **what the model sees**: AST over MFCC, cycle features over AST, and a trained segmenter over a rule-based one. The decision layer comes second. Prior shift plus gate, joint decoding and a small-sample head each repeat a gain of about +0.03-0.05 on three of four partitions without confirmation. Since about 0.29 of murmur records get the wrong type, against 0.18 missed, and AUCs (0.82-0.93) far exceed recalls on Mid, Plateau and Blowing, the bottleneck looks like rare-type decision boundaries learned from 12-72 children with labels only about as reliable as κ 0.46-0.66. Rare-type recall is the bottleneck, not detection.

For anyone proposing the next round, two constraints follow. First, a single new method is unlikely to clear the 0.04-0.06 MDD on all four partitions. A credible proposal needs either a larger, mechanism-backed effect aimed at Mid, Plateau, Blowing and Low-pitch false alarms, or a pre-declared bundle of the Round 2 positives tested as one contrast. Second, every extra candidate buys optimism, measured at +0.044 on the null over about 250 effective configurations, so the next search should be small, declared in advance and nested. The cut D46 cells are uncontaminated by any result, but rerunning them as a broad search would pay that winner's-curse cost again. The cheapest untested ideas need no refit, because they run on saved inner out-of-fold probabilities: pitch x grade decoding, joint-frequency priors, and gate and threshold variants. They should be tried first, with per-class recall always reported.
</project_history>

<c_simple_code>
# code/model_c_simple/model_c_simple.py, the complete C-simple model in one file (the author's working copy; only the author's name and folder path are replaced here)
#%%
# Import libraries
import os
import numpy as np
import pandas as pd
import soundfile as sf                               # reads the .wav sound files
from scipy.signal import butter, sosfiltfilt, stft  # the 20 Hz filter and the time-frequency transform
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression

# Work from the project folder, so the data paths below are found wherever this file is run from
os.chdir("<project folder>")

# The children were split into 5 folds in three different ways: "primary", "rep1" and "rep2"
partition = "primary"


#%%
# 1. Load the files

# One row per patient record, with the labels for every task. Keep children recorded at all four spots.
patients = pd.read_csv("data/processed/patients.csv")
patients = patients[patients["has_all_four_spots"]]
patients = patients.sort_values("patient_id").reset_index(drop=True)
patient_ids = patients["patient_id"].to_numpy()

# One row per recording: which patient, which chest spot, where the sound file and the marks file are
recordings = pd.read_csv("data/processed/recordings.csv")
recordings = recordings[recordings["is_primary_spot"] & recordings["patient_id"].isin(patient_ids)]
recordings = recordings.reset_index(drop=True)

# Which outer fold (0-4) each patient is in, and the inner folds inside each outer fold
if partition == "primary":
    folder = "data/splits"
else:
    folder = "data/splits_" + partition
outer_folds = pd.read_csv(folder + "/outer_folds.csv").set_index("patient_id")
fold_ind = outer_folds.loc[patient_ids, "fold"].to_numpy()
inner_folds = pd.read_csv(folder + "/inner_folds.csv")

print("Patients:", len(patient_ids), " Recordings:", len(recordings))


#%%
# 2. Make the features
# (Claude) Every method in this section. It is signal processing, not machine learning: the class files
# start from a table of numbers (iris, mpg, breast cancer, MNIST), but here we start from sound. scipy does
# the filtering and the time-frequency transform, because scikit-learn has no tools for audio.

# 8 pitch bands (Hz), and how many time slices each part of the heartbeat is cut into (26 in total)
bands = [[25, 80], [80, 150], [150, 250], [250, 400], [400, 600], [600, 900], [900, 1400], [1400, 2000]]
phases = ["S1", "systole", "S2", "diastole"]
bins = {"S1": 3, "systole": 12, "S2": 3, "diastole": 8}

def band_loudness(x, fs):
    # (Claude) Frequency cleaner and loudness per pitch band.
    # Frequency cleaning: remove rumble below 20 Hz (body movement, stethoscope handling).
    # sosfiltfilt runs the filter forward and backward, so sounds are not shifted in time.
    x = sosfiltfilt(butter(4, 20.0, btype="high", fs=fs, output="sos"), x)

    # Scale so the loudest point is 1 (removes differences in how hard the stethoscope was pressed)
    peak = np.max(np.abs(x))
    if peak > 0:
        x = x / peak

    # Cut the sound into 40 ms windows every 5 ms, and find how much of each frequency is in each window
    f, t, Z = stft(x, fs=fs, nperseg=160, noverlap=140, boundary=None, padded=False)
    power = np.abs(Z) ** 2

    # Add up the power inside each pitch band, then convert to decibels (how loudness is heard)
    E = np.zeros((len(bands), len(t)))
    for b in range(len(bands)):
        low = bands[b][0]
        high = bands[b][1]
        E[b] = power[(f >= low) & (f < high)].sum(axis=0)
    return t, 10 * np.log10(E + 1e-10)


def heartbeats(marks):
    # (Claude) Heartbeat finder. It does not listen for heartbeats: the dataset comes with a file per
    # recording where cardiologists marked where each S1, systole, S2 and diastole starts and ends.
    # This just groups those marks into whole heartbeats.
    # The experts' file marks each stretch of sound as S1, systole, S2 or diastole (1-4).
    # A full heartbeat is four marks in a row, in that order, with no gap between them.
    marks = marks[marks["label"].isin([1, 2, 3, 4])]
    start = marks["start"].to_numpy()
    end = marks["end"].to_numpy()
    label = marks["label"].to_numpy()

    beats = []
    for i in range(len(label) - 3):
        if list(label[i:i + 4]) != [1, 2, 3, 4]:
            continue
        if not np.allclose(start[i + 1:i + 4], end[i:i + 3], atol=0.03):
            continue  # a gap inside the beat
        beats.append({
            "S1":       (float(start[i]),     float(end[i])),
            "systole":  (float(start[i + 1]), float(end[i + 1])),
            "S2":       (float(start[i + 2]), float(end[i + 2])),
            "diastole": (float(start[i + 3]), float(end[i + 3])),
        })
    return beats


def plausible(beat):
    # (Claude) Beat checker.
    # Drop beats with impossible timings (likely a marking mistake)
    systole = beat["systole"][1] - beat["systole"][0]
    diastole = beat["diastole"][1] - beat["diastole"][0]
    return 0.05 <= systole <= 0.6 and 0.05 <= diastole <= 1.6


def slice_phase(t, E, start, end, n):
    # (Claude) Heartbeat slicer.
    # Split one part of the beat into n equal slices and average the loudness in each.
    # Slices stretch with the beat, so slice 6 of systole means "the middle of systole" at any heart rate.
    edges = np.linspace(start, end, n + 1)
    out = np.zeros((E.shape[0], n))
    for i in range(n):
        inside = (t >= edges[i]) & (t < edges[i + 1])
        if inside.any():
            out[:, i] = E[:, inside].mean(axis=1)
        else:  # slice shorter than one window: use the nearest window
            middle = 0.5 * (edges[i] + edges[i + 1])
            out[:, i] = E[:, np.argmin(np.abs(t - middle))]
    return out


def recording_features(x, fs, beats):
    # (Claude) Turns one recording into its 835 numbers: typical beat (median), how much beats vary (IQR),
    # and 3 extra numbers.
    t, E = band_loudness(x, fs)

    grids = []
    for beat in beats:
        if not plausible(beat) or beat["S1"][0] < t[0] or beat["diastole"][1] > t[-1]:
            continue
        # One beat becomes an 8 bands x 26 slices grid of loudness
        parts = []
        for p in phases:
            parts.append(slice_phase(t, E, beat[p][0], beat[p][1], bins[p]))
        absolute = np.concatenate(parts, axis=1)
        # Average loudness of the two heart sounds (S1 "lub" and S2 "dub") in each band
        heart_sounds = np.concatenate([parts[0], parts[2]], axis=1).mean(axis=1, keepdims=True)
        # Two views: absolute loudness, and loudness compared with this beat's heart sounds
        grids.append(np.stack([absolute, absolute - heart_sounds]))

    if len(grids) == 0:
        return np.zeros(835, dtype="float32")
    grids = np.array(grids)

    # Summarise all beats: the median is the typical beat, the IQR (75th - 25th percentile) is how much
    # the beats vary
    q25, median, q75 = np.percentile(grids, [25, 50, 75], axis=0)

    # Three extra numbers: how many beats, typical beat length, and what share of the beat is systole
    lengths = []
    systole_shares = []
    for b in beats:
        if plausible(b):
            length = b["diastole"][1] - b["S1"][0]
            lengths.append(length)
            systole_shares.append((b["systole"][1] - b["systole"][0]) / max(1e-6, length))
    extra = [np.log1p(len(grids)), float(np.median(lengths)), float(np.median(systole_shares))]

    return np.concatenate([median.ravel(), (q75 - q25).ravel(), extra]).astype("float32")


features = np.zeros((len(recordings), 835), dtype="float32")
for r in range(len(recordings)):
    x, fs = sf.read(recordings.loc[r, "wav_relpath"], dtype="float32")
    marks = pd.read_csv(recordings.loc[r, "tsv_relpath"], sep="\t", header=None, names=["start", "end", "label"])
    features[r] = recording_features(x, fs, heartbeats(marks))
    if r % 500 == 0:
        print("  features made for", r, "of", len(recordings), "recordings")


#%%
# One row per child: the four chest spots side by side (4 x 835 = 3,340 numbers)
# (Claude) Joining the four spots into one row.

spots = ["AV", "PV", "TV", "MV"]
X = np.zeros((len(patient_ids), 4, 835), dtype="float32")

for i in range(len(patient_ids)):
    for s in range(4):
        # this patient's recordings at this spot (if a spot was recorded twice, average them)
        same_patient = recordings["patient_id"] == patient_ids[i]
        same_spot = recordings["location"] == spots[s]
        rows = np.where(same_patient & same_spot)[0]
        if len(rows) > 0:
            X[i, s] = features[rows].mean(axis=0)

X = X.reshape(len(patient_ids), -1)
print("Numbers per child:", X.shape[1])


#%%
# The labels. Each task's classes, in order; class 0 is always "Normal" (no murmur)

tasks = ["grading", "timing", "shape", "pitch", "quality"]
classes = {
    "grading": ["Normal", "Soft", "Loud"],
    "timing": ["Normal", "Early", "Mid", "Holo"],
    "shape": ["Normal", "Decrescendo", "Diamond", "Plateau"],
    "pitch": ["Normal", "Low", "Medium", "High"],
    "quality": ["Normal", "Blowing", "Harsh"],
}

# Turn each label into a number (0, 1, 2, ...). -1 means "no label" (left out for that task)
labels = {}
for task in tasks:
    y = np.zeros(len(patient_ids), dtype=int) - 1
    names = patients["y_" + task + "_A"].to_numpy()
    for i in range(len(names)):
        if names[i] in classes[task]:
            y[i] = classes[task].index(names[i])
    labels[task] = y


#%%
# 3. The methods and settings to choose from
# Name, setting (C for logistic regression, number of components for PLS-DA and PCA)
# Same order as model C's menu: when two score exactly the same, the earlier one wins.

setups = [
    ["L2 LR", 0.0003], ["L2 LR", 0.001], ["L2 LR", 0.003], ["L2 LR", 0.01], ["L2 LR", 0.03], ["L2 LR", 0.1],
    ["L1 LR", 0.01], ["L1 LR", 0.03], ["L1 LR", 0.1], ["L1 LR", 0.3],
    ["PLS-DA + LR", 2], ["PLS-DA + LR", 4], ["PLS-DA + LR", 8], ["PLS-DA + LR", 16],
    ["PCA + LDA", 16], ["PCA + LDA", 32], ["PCA + LDA", 64],
]


def standardize(x_train, x_test):
    # (author's) ZMUV, the same steps as my P3: (x - mean) / std, using the training children only
    mean = np.mean(x_train, axis=0, dtype="float64")
    std = np.std(x_train, axis=0, dtype="float64")
    std[std < 1e-12] = 1  # a feature that never changes is left as it is

    x_train = x_train - mean
    x_test = x_test - mean
    # the features are stored as float32 (smaller numbers), so round back to float32 after each step
    x_train = (x_train.astype("float32") / std).astype("float32")
    x_test = (x_test.astype("float32") / std).astype("float32")
    return x_train, x_test


def balanced_weights(y):
    # (Claude) Class weights: each child's mistakes count 1 / (how common its class is).
    # "Normal" has 465 children and some murmur types about 13, so without this the model could ignore the
    # rare types. With it, every class adds up to the same total weight.
    weights = np.zeros(len(y))
    n_classes = len(np.unique(y))
    for c in np.unique(y):
        weights[y == c] = len(y) / (n_classes * np.sum(y == c))
    return weights


def logistic_regression(C, l1):
    # (author's) Logistic regression with an L1 or L2 penalty, from my P3 (h() and gradient_descent()).
    # Running it with scikit-learn's plain LogisticRegression instead of my gradient descent: my version only
    # separates 2 classes, and these tasks have 3 or 4.
    # Smaller C = stronger penalty on big weights. L1 sets most weights to exactly 0.
    if l1:
        # L1 needs a different solver ("saga"); tol and max_iter make it stop in a reasonable time
        return LogisticRegression(C=C, l1_ratio=1.0, solver="saga", max_iter=1000, tol=1e-2, random_state=0)
    return LogisticRegression(C=C, max_iter=3000)


def train_and_predict(name, setting, x_train, y_train, x_test):
    # A training set with only one class can only predict that class
    present = np.unique(y_train)
    if len(present) == 1:
        return np.zeros(len(x_test), dtype=int) + present[0]

    x_train, x_test = standardize(x_train, x_test)

    if name == "L2 LR":
        model = logistic_regression(setting, l1=False)

    if name == "L1 LR":
        model = logistic_regression(setting, l1=True)

    if name == "PLS-DA + LR":
        # (author's, lightly) PLS-DA: PLSRegression is imported in my LDA + Gradient Descent lab, but none of
        # my files actually use it. scikit-learn's version, in its simplest form.
        # One-hot labels (Harsh becomes [0, 0, 1]), then the directions that line up best with them
        Y = np.zeros((len(y_train), len(present)))
        for c in range(len(present)):
            Y[:, c] = y_train == present[c]
        pls = PLSRegression(n_components=setting, scale=False)
        pls.fit(x_train, Y)
        x_train = pls.transform(x_train)
        x_test = pls.transform(x_test)
        model = logistic_regression(1.0, l1=False)

    if name == "PCA + LDA":
        # (author's) PCA and LDA, both scikit-learn, as in my P3 ("PCA 10 + LDA").
        # In P3, LDA squashed the data and logistic regression decided; here LDA decides itself.
        # random_state=0: with this much data PCA uses a fast method that starts from random numbers, so
        # fixing the seed makes every run give the same answer.
        pca = PCA(n_components=setting, random_state=0)
        x_train = pca.fit_transform(x_train)
        x_test = pca.transform(x_test)
        # Equal class chances: by default LDA assumes each class is as likely as it was in training
        # (80% "Normal"), so it leans toward "Normal". Equal chances is LDA's version of the class weights above.
        equal = np.zeros(len(present)) + 1 / len(present)
        model = LinearDiscriminantAnalysis(priors=equal)
        model.fit(x_train, y_train)
        return model.predict(x_test)

    model.fit(x_train, y_train, sample_weight=balanced_weights(y_train))
    return model.predict(x_test)


def macro_recall(y_true, y_pred):
    # (author's) Average recall (macro recall): recall = tp / (tp + fn) for each class, as in my P3, then the
    # average over the classes, so a model that always says "Normal" scores badly.
    recalls = []
    for c in np.unique(y_true):
        tp = np.sum((y_pred == c) & (y_true == c))
        fn = np.sum((y_pred != c) & (y_true == c))
        recalls.append(tp / (tp + fn))
    return np.mean(recalls)


#%%
# Nested cross validation
# (author's) k-fold cross validation, from my P1 and P3 (train = fold_ind != i, test = fold_ind == i).
# The inner folds (nested cross validation): P3 picked the best model on the same folds it reported, and my
# P3 report says that "can make the winning score optimistic" and that "nested cross-validation is needed".
# This is that: the outer test fold is never used to choose.

results = []

for task in tasks:
    y = labels[task]
    print()
    print("Task:", task)

    for k in range(5):
        # Outer training children: everyone not in fold k who has a label for this task
        train = (fold_ind != k) & (y >= 0)
        test = fold_ind == k

        # Inner folds: try every setup on the training children only
        inner = inner_folds[inner_folds["outer_fold"] == k]
        y_true_inner = []
        y_pred_inner = []
        for i in range(len(setups)):
            y_true_inner.append([])
            y_pred_inner.append([])

        for j in sorted(inner["inner_fold"].unique()):
            val_ids = inner[inner["inner_fold"] == j]["patient_id"]
            in_val = np.isin(patient_ids, val_ids)
            inner_train = train & ~in_val
            inner_val = train & in_val

            for i in range(len(setups)):
                name = setups[i][0]
                setting = setups[i][1]
                pred = train_and_predict(name, setting, X[inner_train], y[inner_train], X[inner_val])
                y_true_inner[i].append(y[inner_val])
                y_pred_inner[i].append(pred)

        # Score each setup on all 4 inner folds together, and keep the best
        best_score = -1
        for i in range(len(setups)):
            score = macro_recall(np.concatenate(y_true_inner[i]), np.concatenate(y_pred_inner[i]))
            if score > best_score:
                best_score = score
                best = i

        # Retrain the best setup on all training children, then predict the test fold once
        name = setups[best][0]
        setting = setups[best][1]
        pred = train_and_predict(name, setting, X[train], y[train], X[test])
        print("  fold", k, "chose", name, setting, " inner score", round(best_score, 3))

        test_rows = np.where(test)[0]
        for r in range(len(test_rows)):
            row = test_rows[r]
            if y[row] >= 0:  # only children who have a label for this task
                results.append([patient_ids[row], task, k, classes[task][y[row]], classes[task][pred[r]],
                                name, setting])

results = pd.DataFrame(results, columns=["patient_id", "task", "fold", "y_true", "y_pred", "method", "setting"])
results.to_csv("results/experiments/simple_c/" + partition + "/predictions_one_file.csv", index=False)


#%%
# 4. Results
# Main score: the average macro recall over timing, shape, pitch and quality (grading is reported separately)

main_tasks = ["pitch", "quality", "shape", "timing"]
scores = []
print()
for task in tasks:
    r = results[results["task"] == task]
    y_true = np.array([classes[task].index(v) for v in r["y_true"]])
    y_pred = np.array([classes[task].index(v) for v in r["y_pred"]])
    score = macro_recall(y_true, y_pred)
    print(task, "macro recall:", round(score, 3))
    if task in main_tasks:
        scores.append(score)
print()
print("Main score (average macro recall of the 4 tasks):", round(np.mean(scores), 3))

# Which method nested cross validation picked, per task (5 outer folds each)
print()
print("Methods chosen:")
for task in tasks:
    picks = results[results["task"] == task].groupby("fold")["method"].first()
    print(" ", task, picks.value_counts().to_dict())
</c_simple_code>

<task>
Using the history and the code above, work out which combinations of methods the study has already run, and which new methods (from the history's untested inventory, from the literature, or your own), the study should try and implement next to improve how well C-simple describes murmurs. Then design a Round 3 of at most three confirmatory contrasts from your strongest proposals.
</task>

<guidelines>
- Treat the status labels in the history as binding. Anything marked RUN (adopted, not adopted, or never chosen) has already been tested. Propose it again only if you change it in a way you name, and explain why that change could alter the result. Items marked CUT, EXCLUDED or NEVER DECLARED have no results and are fair candidates.
- Aim at where the errors are. Most errors name the wrong murmur type rather than missing the murmur. Soft (grade I to II) murmurs, Plateau shape, Blowing quality and Mid-systolic timing carry most of the loss. Labels agree only moderately between a child's two visits (kappa about 0.46 to 0.71), which caps any score. For each proposal, say which of these it targets and by what mechanism.
- Prefer changes whose plausible effect is near or above the minimum detectable difference. The repeated but unconfirmed post-hoc signals (prior shift with a hard presence gate, joint timing × shape decoding, the physics descriptors, the TabICL head) can be combined and tested as one pre-declared contrast. For each proposal, give the expected size with a reason: a mechanism, an earlier result in the history, or a published result. Say plainly when you are guessing.
- Keep the evaluation honest. Every choice inside a proposal must be made on inner folds only. Count how many configurations each proposal adds, because more candidates mean more winner's-curse optimism.
- Build on the existing code. Name the function or step of the C-simple code that changes, and sketch the change in a few lines of Python where that makes it clearer.
- Where the history is unclear or its sources disagree, say so instead of guessing. If you can search the web, use it only for methods or results published after the history was written (December 2026), or to check a specific paper's numbers, and cite what you find.
</guidelines>

<output_format>
Write in plain language for an advanced high-school researcher who has to understand and defend every method. Use these four sections:
1. Ranked proposals, 8 to 12 entries. For each one give:
   - its name and its status in the history (new, cut and never run, or a combination of tested parts);
   - what it changes in the pipeline;
   - which error it targets and why it should help;
   - its expected effect on the main and murmur-only scores, with your reasoning;
   - its cost (CPU time, new packages, configurations added);
   - its main risk.
2. Ideas you considered and rejected: one line each, with the reason. Include anything the history shows has already failed.
3. The Round 3 design: at most three confirmatory contrasts. For each, give the reference, the cells, the score scale and a decision rule consistent with the study's earlier rules. Then say what would be reported only as exploratory, and the order to implement everything in.
4. Open questions the history does not answer that would change your ranking.
Keep the whole answer under about 3,000 words, and use tables where they help.
</output_format>

Given the full history and code above, which method combinations and new methods should this study try and implement next to improve C-simple, and what should its pre-registered Round 3 be?
