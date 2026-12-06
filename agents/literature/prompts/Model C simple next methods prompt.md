You are a methods researcher advising a small, careful machine-learning study on children's heart-murmur recordings. This request is only about the study's final model, C-simple.

<context>
The study describes systolic heart murmurs in children from stethoscope recordings taken at four chest spots, using the public CirCor DigiScope v1.0.3 dataset (the PhysioNet 2022 Challenge training data). For each child it predicts five murmur attributes as classification tasks: timing, shape, pitch, quality and grading. The final model, C-simple, feeds hand-built heartbeat-cycle features to a small menu of strongly regularised linear classifiers, chosen by nested cross-validation. <project_history> records every method and trial run on or around C-simple, with results. <c_simple_code> holds C-simple's complete code.

Your answer will be used to choose and pre-register the next round of C-simple experiments ("Round 3"). That means a few changes to C-simple, declared in advance. Each one is tested as a paired contrast against a C-simple reference on four fold partitions of the same 568 children, with the decision rule fixed before any result. Proposals therefore have to be implementable and testable under these conditions:
- CPU only, no GPU. Python 3.12 is installed with numpy 2.5, scipy 1.18, pandas 3.1, scikit-learn 1.9, torch 2.15 (CPU), xgboost 3.4, librosa 1.0 and tabicl 2.2.1. New packages are possible, but each adds setup cost.
- Audio is sampled at 4 kHz. Two sources of heartbeat segmentation exist: the experts' marks, and a trained heartbeat finder (S1 F1 0.894 against the experts).
- Each outer training fold holds about 470 children. The rarest class, Mid-systolic timing, has 12 children in total.
- With features cached, one Round 2 cell took about 3.5 minutes per partition.
- The smallest difference the study can reliably detect is about 0.04 to 0.06 on the main score (about 0.055 to 0.08 on the murmur-only score). Results swing by up to about 0.06 between partitions of the same children. On shuffled labels, picking the best fixed configuration after the fact looked 0.044 better by luck alone.
</context>

<project_history>
# Model C-simple: what it is and everything tried on it

## 1. Summary
C-simple turns each recording into 835 heartbeat-cycle features: 8 frequency bands × 26 phase-normalised bins × 2 dB views, summarised by the median and IQR across beats, plus 3 scalars. It concatenates a child's four chest spots into 3,340 features. Nested cross-validation then picks, per task and outer fold, one of 17 regularised linear setups: L2 logistic regression, L1 logistic regression, PLS-DA → LR, or PCA → LDA.

Main score on the four-spot cohort (598 records, 568 children):
- 0.644 [0.606, 0.683] with the experts' segmentation marks;
- 0.647 with the trained heartbeat finder, so the model runs fully automatically.

For context only: C-simple beat a re-implementation of the published method by +0.188 [+0.147, +0.229], and matched or beat a pretrained-audio neural network. Those other models are out of scope here.

Since C-simple was introduced, every confirmatory test of a change has ended "not adopted" or "Inconclusive". The trained finder is the one exception: it made the model automatic without making it better. Three post-hoc signals repeat across partitions but are unconfirmed:
- a decision layer of prior shift τ 1.5 plus a hard presence gate: +0.035, +0.036, +0.044 and +0.000;
- joint timing × shape decoding;
- a TabICL head, whose main score of 0.680–0.728 is the highest of any cell.

Status labels used below:
| Label | Meaning |
|---|---|
| ADOPTED | Passed its pre-declared rule |
| RUN, NOT ADOPTED | Ran on real labels and failed its rule, or was exploratory/descriptive |
| RUN, NEVER CHOSEN | A D46 grid cell that ran on all four partitions but was never picked by inner CV |
| CUT, NEVER RUN | Declared, then cut before any result. No result exists; do not treat as tested |
| EXCLUDED, NEVER RUN | Ruled out at declaration. No result |
| WITHDRAWN / FAILED | Launched, no usable result |
| NEVER DECLARED | Recommended in the study's literature reviews only. No result |

## 2. Data, tasks and evaluation
**Data.** The cohort is the 598 CirCor records with all four primary spots (AV, PV, TV, MV), from 568 children. Thirty children were recorded twice and are grouped as one child. Audio is 4 kHz, 5–65 s per recording, and each recording has an expert segmentation file marking S1, systole, S2 and diastole. Demographics and CirCor's Outcome field are never inputs. "Unknown" labels and one-example classes (Crescendo, Late-systolic, Musical) are excluded per task, and a missing label is never treated as Normal. Per-task n is 583 or 584.

| Task | Classes (n) |
|---|---|
| grading | Normal 465, Soft 73, Loud 46 |
| timing | Normal 465, Early 41, Mid 12, Holo 65 |
| shape | Normal 465, Decrescendo 24, Diamond 22, Plateau 72 |
| pitch | Normal 465, Low 55, Medium 33, High 31 |
| quality | Normal 465, Blowing 53, Harsh 65 |

**Scores.**
- **Main score:** macro recall (balanced accuracy) per task, averaged over timing, shape, pitch and quality, on pooled out-of-fold predictions. Chance is 0.271.
- **Grading is reported separately.** All 46 Loud murmurs are heard at all four spots, so a spread-only rule already scores 0.886 on grading recall.
- **Murmur-only score (MO):** per task, the mean recall over the murmur classes among children whose true label is a murmur, with a "Normal" prediction counting as a miss; then averaged over the same four tasks. When Normal recall is unchanged, a main-score change is about 0.73 × the MO change.

**Validation.**
- **Nested CV:** 5 outer folds × 4 inner folds (StratifiedGroupKFold), grouped by child, so a child's four recordings and both visits always stay together. All selection uses inner folds only.
- **Partitions:** primary, rep1, rep2 and rep3 are four fold assignments of the same children. They show sensitivity to the split, not new data.
- **Uncertainty:** a paired, class-stratified child bootstrap with 2,000 draws and seed 0. It holds predictions fixed, so its intervals leave out training and search variance.

**Smallest detectable difference** (paired, power 0.8):
- main score: about 0.04–0.06 (power 0.37 at 0.03, 0.70 at 0.04, 0.97 at 0.06);
- a single task: 0.08–0.10;
- MO: 0.055–0.08.

One Mid child flipping to correct moves the main score by 0.005. A paired difference has a 95% CI of about ±0.035, so equivalence within ±0.03 can never be shown.

**Decision rules.**
- **D46:** Better if the 95% lower bound is above 0 on all four partitions; Equivalent if the 90% CI lies inside ±0.03 on all four; otherwise Inconclusive.
- **D50** (two contrasts, Bonferroni-split): Better if the 97.5% lower bound is above 0 on all four; Equivalent if the 90% CI lies inside ±0.04. A harm flag fires if any task's 97.5% upper bound is below 0 on at least two partitions.

## 3. C-simple specification (the code below is canonical)
| Step | Specification |
|---|---|
| Cleaning | 4th-order Butterworth high-pass at 20 Hz, zero-phase; no low-pass. Peak-normalise |
| Spectrogram | STFT, fs 4000, nperseg 160, noverlap 140 (40 ms window, 5 ms hop); power = \|Z\|² |
| Bands | [25,80), [80,150), [150,250), [250,400), [400,600), [600,900), [900,1400), [1400,2000) Hz. Power summed per band, then 10·log10(E + 1e-10) |
| Beats | Four consecutive expert segments labelled exactly S1, systole, S2, diastole, with contiguous boundaries (atol 0.03 s). Kept if 0.05 ≤ systole ≤ 0.6 s and 0.05 ≤ diastole ≤ 1.6 s, and the beat lies inside the STFT frames |
| Phase bins | S1 3, systole 12, S2 3, diastole 8 = 26 bins. Each bin is the mean of the dB frames inside it (nearest frame if none), so bins stretch with heart rate |
| Two views | Absolute dB (relative to the recording peak). Relative dB = absolute minus, per band, the mean of that beat's 6 S1+S2 bins |
| Recording | Median over beats (2×8×26 = 416), IQR (416), and 3 scalars: log1p(beat count), median beat length, median systole fraction. Total 835 |
| Child | Spots in order AV, PV, TV, MV = 3,340. Repeat recordings at one spot are averaged |
| Standardise | Z-score fitted on training rows only |
| Imbalance | Balanced sample weights for LR; equal priors for LDA |
| Menu (17, in this order) | L2 LR, C ∈ {0.0003, 0.001, 0.003, 0.01, 0.03, 0.1}. L1 LR (saga), C ∈ {0.01, 0.03, 0.1, 0.3}. PLS-DA (k ∈ {2, 4, 8, 16}) → LR with C = 1. PCA (k ∈ {16, 32, 64}) → LDA with equal priors |
| Selection | Per task and outer fold, score all 17 setups by macro recall on the pooled inner-validation predictions. Ties go to the earlier setup. Refit the winner on all outer-training children and predict the outer fold once |

**Known quirks.**
- The saga L1 is not fully converged.
- The duration scalars use all plausible beats, including beats dropped at frame edges.

**What inner CV picks.** Choices vary from fold to fold in every task (20 of 20 partition × task cells). L2 was picked in only 3 of 75 choices, and 14 of the 25 primary choices sat at a grid edge. Primary choices, folds 0–4:
| Task | Choices |
|---|---|
| timing | L1 C0.03, L1 C0.03, LDA k32, LDA k64, L1 C0.3 |
| shape | LDA k32, L1 C0.3, L1 C0.1, L1 C0.1, L1 C0.3 |
| pitch | PLS k4, then PLS k2 four times |
| quality | L1 C0.3, LDA k32, L1 C0.3, LDA k16, LDA k32 |
| grading | PLS k4, L2 C0.0003, PLS k2, PLS k2, L1 C0.1 |

**Scores.**
| Version | grading | timing | shape | pitch | quality | main |
|---|---|---|---|---|---|---|
| Expert marks, primary | 0.812 | 0.588 | 0.630 | 0.739 | 0.621 | 0.644 |
| Trained finder, primary | 0.782 | 0.625 | 0.578 | 0.712 | 0.676 | 0.647 |

On primary / rep1 / rep2 / rep3:
- expert marks: 0.644 / 0.633 / 0.637 / 0.645;
- trained finder: 0.647 / 0.643 / 0.636 / 0.673 (MO 0.550 / 0.545 / 0.526 / 0.585).

**Trained heartbeat finder (Springer-style).**
- Every 20 ms step gets 35 features: log Hilbert envelopes in 5 bands (25–800 Hz) with 7 context offsets.
- Logistic regression (C = 1) labels each step, then an explicit-duration Viterbi decoder enforces S1 → systole → S2 → diastole with duration limits: S1 40–200 ms, systole 60–600 ms, S2 40–160 ms, diastole 60–1,600 ms.
- It is cross-fitted: a child's beats always come from a finder trained without that child.
- S1 F1 is 0.894 (the old rule-based finder: 0.597). On PhysioNet 2016 it reaches 0.906 without seeing those marks.

## 4. Everything already tried on C-simple's features
| Trial | Result | Status |
|---|---|---|
| Model C: the same features, nested choice among 60 pipelines from 13 families | 0.635 / 0.631 / 0.638 | ADOPTED, then simplified to C-simple |
| C-simple, 4 families and 17 setups | 0.644 / 0.633 / 0.637. Against C: +0.009 [−0.015, +0.034] | ADOPTED |
| PCA → LDA only | 0.635. Missed the non-inferiority bound by 0.004–0.005 | RUN, NOT ADOPTED |
| Hand-written solver version (C-own) | No result | WITHDRAWN / FAILED |
| L2 C grid extended to 1e-5 to 1e-4 | Better by more than 0.01 on only 1 of 5 tasks | RUN, grid judged adequate |
| Pretrained AST embeddings in place of the cycle features (C-ast) | −0.080 [−0.126, −0.035] | RUN, NOT ADOPTED |
| Old rule-based segmenter | 0.536, −0.108 [−0.152, −0.063] | RUN, NOT ADOPTED |
| Trained segmenter | 0.647, +0.003 [−0.029, +0.038] against expert marks | ADOPTED (deployable version) |
| "Normal offset": inner-CV-chosen b ∈ [−3, +3] added to log P(Normal) | −0.001 (expert), +0.003 (trained) | RUN, NOT ADOPTED |
| C-simple-plus: 344 partial-spot children in training (missing spots mean-filled), plus 40 "where in systole" features per spot (systolic energy share per third, energy centre, flatness, per band) | 0.649, +0.004 [−0.032, +0.042]. Children alone −0.014, features alone +0.007. Timing rose on all partitions (0.674 vs 0.588) and pitch fell (0.704 vs 0.739) | RUN, NOT ADOPTED |
| Learning curve (run on model C, not C-simple) | 0.545 / 0.589 / 0.613 / 0.635 at 25 / 50 / 75 / 100% of the data, still rising. Train–test gap 0.22 | RUN, descriptive |
| Recording-level version, used for outside-data checks | Adults with valve disease: 6 of 7 textbook directions seen, almost all called Harsh. Manikin: every early-systolic murmur called Holo | RUN, descriptive |
| τ 1.5 + hard gate on C-simple's probabilities (R0, Section 6) | +0.035 / +0.036 / +0.044 / +0.000 on the main score | RUN, NOT ADOPTED (descriptive) |
| Audibility-weighted spots; partial-spot children for timing only, with missing-spot indicators | — | CUT, NEVER RUN |

Model C's 13 families on these features, each as a single family on primary, and how often inner CV chose it:
| Family | Main score | Chosen |
|---|---|---|
| L2 LR | 0.597 | rarely |
| L1 LR | 0.614 | timing and shape 5–6 of 15 |
| PCA → L2 LR | 0.610 | grading 7 of 15 |
| PLS-DA → LR | 0.601 | pitch 12 of 15 |
| LDA (shrinkage, or PCA → LDA) | 0.635 | quality 7 of 15 |
| Linear SVM | 0.599 | — |
| RBF SVM | 0.561 | never |
| PCA → KNN | 0.470 | never |
| PCA → Gaussian NB | 0.545 | never |
| Decision tree | 0.486 | never |
| Random forest (300 trees) | 0.548 | never |
| Gradient boosting on PCA-64 | 0.497 | never |
| MLP (64 units) | 0.568 | 2 of 90 |

Most families reach training macro recall near 1.0 against 0.5–0.6 on validation. Trees, forests, boosting, KNN, naive Bayes and RBF SVM are tested and rejected on these features.

**Segmentation front ends.**
- Expert marks: 0.644.
- Trained finder: 0.647.
- Trained finder on Wiener-denoised audio: 0.622–0.666 (RUN, NEVER CHOSEN).
- Fixed 0.8 s windows, as a negative control: 0.484–0.520.
- Wiener-denoised feature input: 0.648–0.665 (RUN, NEVER CHOSEN).
- 1 s trim + spike removal: CUT, NEVER RUN.
- pyPCG and CUED segmenters: EXCLUDED.

The cycle features are very sensitive to segmentation quality.

## 5. The D46 pre-registered grid around C-simple
The grid treated the search itself as the algorithm: the headline is a nested estimate of the whole search. Of 139 declared cells, 110 ran, on all four partitions plus a shuffled-label null. They spanned 11 axes (segmenter, clean-up, band × phase layout, beat aggregation, added features, spot fusion, reduction, classifier, imbalance, augmentation, ensembling) in these blocks:
- **B1** (54 cells): trained finder × added family {none, MFCC (13 per cardiac state = 52), stats (state durations, ratios, skewness, kurtosis = 21)} × classifier {L2, L1 (liblinear, converged), PLS k {1,2,4,8}, PCA → LDA k {8,16,32,64}, shrinkage LDA, nearest shrunken centroids} × reduction {none, ANOVA top-k {50, 200, 800}, per-spot PCA {5, 10, 20}}.
- **B2** (24 + 4 cells): segmenter {expert, Wiener-finder} × family × 4 classifiers, plus fixed-window controls.
- **B3** (12 cells): beat aggregation {median+IQR, 10/50/90 percentiles} × spot fusion {concat, symmetric mean+max} × 4 classifiers.
- **One-factor cells:** a 9-band (25–400 Hz) and an 11-band layout; per-spot decision fusion; balanced bagging; a feature-denoise control.
- **2 reference cells:** C-simple with each segmenter.

**Tier 2 (no refit) applied to every cell.**
- A temperature (41 values from 0.1 to 10) fitted on inner OOF probabilities.
- A prior shift τ ∈ {1, 0.5, 0, 1.5}, with score = log p + (1 − τ) log π.
- A presence gate: none, soft, or hard (Normal if P(murmur) < 0.5, else the best murmur class).
- A four-family soft vote on the 9 B1 front ends, and mean/geometric fusion for the per-spot cells.

That gives 121 bases × 4 τ × 3 gates = 1,452 candidates; the deployable procedure (no expert marks) saw 1,296 of them.

**Selection.** Candidates are ranked by inner OOF macro recall. The top 20 are re-scored on 2 extra inner repeats, and the best mean of the 3 runs predicts that fold once.

**Verdict: Inconclusive** for both procedures.
| Partition | Deployable search vs C-simple (trained finder) | Oracle search vs C-simple (expert) |
|---|---|---|
| primary | 0.665 vs 0.647: +0.018 [−0.013, +0.050] | +0.024 [−0.013, +0.064] |
| rep1 | 0.691 vs 0.643: +0.048 [+0.019, +0.079] | +0.062 [+0.026, +0.097] |
| rep2 | 0.686 vs 0.636: +0.050 [+0.022, +0.080] | +0.055 [+0.018, +0.092] |
| rep3 | 0.660 vs 0.673: −0.013 [−0.046, +0.020] | +0.015 [−0.029, +0.056] |

Per-task deployable deltas, point estimates only:
| Task | primary | rep1 | rep2 | rep3 |
|---|---|---|---|---|
| timing | +0.048 | +0.026 | +0.054 | −0.030 |
| shape | +0.016 | +0.105 | +0.084 | +0.062 |
| pitch | +0.019 | +0.055 | +0.013 | −0.018 |
| quality | −0.011 | +0.006 | +0.049 | −0.067 |

A Bayesian correlated t-test on the 20 fold differences gives P(practically equal, ±0.03) 0.62 and P(search better) 0.37.

**What got chosen.** Only 27 of the 110 cells were ever picked (18 alone, 9 only as vote members); 83 ran and were never chosen.
- **Timing:** mostly the four-family vote on MFCC + ANOVA, with ANOVA in 19 of 20 picks.
- **Shape:** MFCC + ANOVA + L2 or votes, with the hard gate in 36 of 40.
- **Pitch and quality:** mostly C-simple's own cell plus a τ/gate change. Quality used the hard gate in 40 of 40; pitch's most common choice was τ 1.5 + hard (19 of 40).
- **Front end:** the 8 × 26 layout won all 200 selections, and the trained finder won every timing and shape selection.

**Run, never chosen** (fixed-configuration scores):
- every shrinkage-LDA and nearest-shrunken-centroid cell (NSC 0.609–0.657);
- all expert-segmenter B2 cells (0.589–0.640) and Wiener-finder cells (0.622–0.666);
- the 9- and 11-band layouts (0.615–0.657);
- per-spot decision fusion (0.631–0.648);
- balanced bagging (0.620, 0.641);
- percentile + concat pooling.

Percentile + symmetric + shrinkage LDA was the best fixed configuration on rep1 and rep3 (0.694) but was never selected. The best chosen fixed cells were stats or none + ANOVA + PLS (0.681) and the votes (0.676–0.678).

**CUT, NEVER RUN:**
- MIL beat pooling (too slow);
- 12- and 4-bin phase grids (this removed the only beat-representation × segmenter crossing);
- trim + spike clean-up, catch22 per state, 20% trimmed-mean pooling;
- audibility-weighted spots, concat + mean spots;
- ridge, LightGBM + per-spot PCA, wavelet scattering, envelope FPCA, SMOTE after ANOVA;
- elastic net, stability-selected L1, stacking on all-task OOF probabilities, ordinal grading, beat-bootstrap augmentation, bagged winner, L1 in B2/B3, PLS k = 16.

**EXCLUDED:**
- SMOTE with LDA-type rules, and label-changing audio augmentation;
- MiniRocket (a numpy conflict), TabPFN v2 (a licence token), pyPCG and CardioPHON;
- frozen audio encoders inside the grid.

**Partial crossing.** Band layout, clean-up, per-spot fusion and bagging were each tested only alone. So MFCC was never combined with the 9/11-band layouts or with percentile/symmetric pooling, and votes were never tried on other front ends.

## 6. Round 2 (D50): targeting wrong-type errors
All cells use the trained finder and C-simple's presence gate, so Normal recall is identical across them. The primary scale is MO.
| Cell | Definition |
|---|---|
| R0 | C-simple's own cell: τ 1.5 prior shift, then a hard gate (Normal if P(murmur) < 0.5, else the best murmur class). No refit |
| R1 | Same gate. The type heads use C-simple's 17-setup menu, trained only on children who have a murmur (about 95 per fold) |
| R2 | R1 plus a 155-column physics block |
| R3 | R1's hurdle with a TabICL head (defaults, seed 0) on 95 inputs: PCA-64 of the 3,340 features, fitted label-free inside the fold, plus the loudest spot's 31 physics descriptors (exploratory) |
| T | For gate-positive children, choose the (timing, shape) pair that maximises log p(t) + log p(s) + λ·PMI(t, s). PMI is add-one smoothed on training children; λ ∈ {0, 0.5, 1} is chosen on inner OOF (exploratory) |

**The physics block** has 31 descriptors per spot × 4 spots, plus a copy of the loudest spot.
- **Source:** median-over-beats log-energy envelopes (32 points per beat) in the 25–150, 150–400 and 400–800 Hz bands. Excess e(t) = the systolic envelope minus the diastolic floor.
- **Nine values per band:** mean excess, max excess, peak position, fraction of systole more than 6 dB above the floor, onset, offset, early-third minus late-third, and the linear and quadratic fit terms.
- **Four spectral values:** excess-weighted centroid, high-frequency limit (the highest band at least 6 dB above diastole), flatness and bandwidth.
- Thresholds are fixed and nothing is fitted.

**Absolute scores (MO / main):**
| Cell | primary | rep1 | rep2 | rep3 |
|---|---|---|---|---|
| C-simple | 0.550 / 0.647 | 0.545 / 0.643 | 0.526 / 0.636 | 0.585 / 0.673 |
| R0 | 0.584 / 0.683 | 0.576 / 0.679 | 0.578 / 0.680 | 0.572 / 0.673 |
| R1 | 0.546 / 0.654 | 0.555 / 0.663 | 0.545 / 0.654 | 0.555 / 0.663 |
| R2 | 0.583 / 0.682 | 0.579 / 0.681 | 0.555 / 0.662 | 0.560 / 0.666 |
| R3 | 0.580 / 0.680 | 0.602 / 0.698 | 0.593 / 0.691 | 0.644 / 0.728 |

**Contrasts on the MO scale:**
| Contrast | primary | rep1 | rep2 | rep3 | Result |
|---|---|---|---|---|---|
| C1 = R1 − R0 [97.5% CI] | −0.038 [−0.080, +0.007] | −0.021 [−0.068, +0.027] | −0.033 [−0.076, +0.016] | −0.016 [−0.069, +0.039] | Inconclusive; murmur-only heads NOT ADOPTED |
| C2 = R2 − R1 [97.5% CI] | +0.037 [+0.008, +0.069] | +0.024 [−0.015, +0.065] | +0.009 [−0.032, +0.052] | +0.005 [−0.026, +0.034] | Inconclusive; physics block NOT ADOPTED |
| R2 − R0 | −0.001 | +0.003 | −0.024 | −0.012 | exploratory |
| R3 − R1 | +0.034 | +0.046 | +0.048 | +0.088 [+0.031, +0.146] | exploratory |
| R3 − R0 | −0.004 | +0.026 | +0.015 | +0.072 [+0.015, +0.130] | exploratory |
| T on R0 (timing + shape) | +0.027 | +0.029 | +0.044 [+0.006, +0.087] | +0.049 [+0.012, +0.091] | exploratory |
| T on R1 | −0.019 | +0.016 | +0.052 | +0.014 | exploratory |

Bayesian correlated t-tests (ROPE ±0.04): C1 P(ROPE) 0.69, P(better) 0.01; C2 0.90 / 0.10; R3 − R1 0.30 / 0.69.

**Per-task mechanics:**
- **Murmur-only training** hurt timing (−0.142 / −0.069 / −0.063 / −0.001) and pitch (−0.044 to −0.119).
- **Physics** raised shape (C2: +0.032 to +0.074; R2 − R0: +0.077 to +0.108), but R2 − R0 pitch fell (−0.044 to −0.079).
- **R3's gain over R1** is almost all timing (+0.120 to +0.212), and R3 is below R2 on shape on three partitions.
- **T's gain on R0** is mostly shape (primary 0.491 → 0.543).

**Where Round 2 departed from its literature recommendations:**
- R1 used the 17-setup menu with one inner run, instead of a two-member menu (ANOVA → L2, shrinkage LDA) with 3 repeats.
- R2 used median envelopes only, with no IQR over beats, no rolloff and no fine-resolution spectrum.
- T used PMI on timing × shape only, instead of joint frequency and pitch × grade.

## 7. Diagnostics of C-simple
**Ranking.** C-simple ranks well but decides badly on rare types. Murmur-vs-none AUC is 0.927. Macro AUC per task, expert marks / trained finder:
- grading 0.921 / 0.913;
- timing 0.843 / 0.862;
- shape 0.863 / 0.879;
- pitch 0.918 / 0.925;
- quality 0.818 / 0.872.

**Per-class recall** (primary, expert marks):
- timing: Early 0.634, Mid 0.25, Holo 0.569;
- shape: Decrescendo 0.50, Diamond 0.773, Plateau 0.347;
- pitch: Low 0.60, Medium 0.636, High 0.871;
- quality: Blowing 0.302, Harsh 0.615;
- grading: Soft 0.616, Loud 0.935.

**Main confusions:**
- Plateau → Decrescendo 18 and → Diamond 17 (25 of 72 correct);
- Blowing → Harsh 19 and → Normal 18;
- Holo → Early 14;
- Normal → Low pitch 70, the main false-alarm source.

**Error types.** Of murmur records, 0.176 are called Normal and 0.285 get the wrong type. Every core model is wrong on 5 of 12 Mid, 19 of 53 Blowing and 17 of 72 Plateau children. Soft murmurs are detected 71–78% of the time, but their shape is fully correct only 34% of the time, against 64% for loud ones. Wilson intervals are wide: Mid 0.333 [0.138, 0.609], Plateau 0.347 [0.248, 0.462].

**Probabilities.**
- **Raw:** class weights push P(Normal) to 0.57–0.70, against a true rate of 0.80.
- **Prior correction:** fixes calibration (presence ECE 0.12 → 0.035–0.056; 0.029–0.037 with temperature) but lowers macro recall (timing 0.588 → 0.450).
- **Standard conformal sets:** under-cover rare classes (Plateau 0.30 at α = 0.2).
- **Prior-adjusted conformal score:** repairs coverage (Plateau 0.77, Blowing 0.89) with sets of 1.7–2.3 classes.
- **Selective classification at 70% coverage:** raises shape macro recall 0.568 → 0.652, but sheds the rare classes first.

**Label noise.** On the 30 children whose two visits are both in the cohort, κ between the two labels is:
- timing 0.663, shape 0.556, pitch 0.457, quality 0.570;
- grading 0.709, presence 0.861.

For pitch and shape, C-simple agrees with the other visit's label about as well (0.49–0.58), which suggests it is close to the label ceiling. No subgroup (age, sex, campaign, length, segmentation quality) stands out.

**Weights.** Systole is 46% of the bins but carries 68% of the |weight| for timing, 51% for shape, 56% for pitch and 51% for quality. The relative-dB view carries 0.76 of the weight for timing and 0.68 for shape. The spots share the weight fairly evenly.

**Label structure** (unused at decision time apart from T):
- Mid is Diamond in 12 of 12; Early is Diamond in 0 of 41;
- High pitch is grade III in 30 of 31; Blowing is Low pitch in 35 of 53; Diamond is Harsh in 19 of 22;
- Cramér's V: timing × shape 0.49, pitch × grade 0.61, quality with any other attribute 0.23–0.30.

Grade is almost a spread variable: within murmurs heard at all four spots, C-simple separates Soft from Loud at 0.807.

## 8. Nulls, controls and caveats
**Negative controls.**
- C-simple on permuted labels: 0.268 and 0.281 against chance 0.271. Only 2 permutations are summarised; permutations 3–5 were never summarised.
- The whole D46 search on one shuffled-label run: nested estimates 0.266 and 0.275. The best fixed configuration (trained finder + ANOVA + PLS, τ 1.5, hard gate) scored 0.319, a +0.044 winner's curse.
- Real-label winner's-curse gaps: +0.025, −0.002, +0.004, +0.034.
- Effective independent configurations (Li & Ji): 254–262 on real labels, 243 on the null.
- Scrambling the outer-test labels leaves predictions unchanged, and a synthetic no-murmur control sits at chance.

**Caveats.**
- The learning curve was run on model C, not C-simple.
- C-simple's four-family menu was not chosen blind: the family scores were already known.
- There is no C-simple learning curve, and probability diagnostics exist on primary only.
- The D46 specification curve and fANOVA outputs were declared but never produced.
- A 28-child leak of beat marks (not murmur labels) into finder training is noted.

## 9. Untested or only partly tested ideas for C-simple
Expected effects are the literature reviews' own estimates, on the main score unless marked MO. All sit at or below the detection limit.

**Combinations of the Round 2 signals (none run):**
- R0 (all-children heads) + physics block;
- joint decoding on R2, R3 or R0 + physics;
- TabICL on all children (partly run: murmur-only only; expected −0.03 to +0.02);
- TabICL + joint decoding;
- a per-task head choice (physics for shape, TabICL for timing, C-simple for pitch);
- the gate + τ combined with physics or TabICL.

**Features:**
- 12- and 4-bin phase grids, catch22, scattering, envelope FPCA, trimmed-mean pooling, trim/spike clean-up: CUT, expected ≈ 0;
- QUANT interval quantiles on median-beat envelopes: 0 to +0.02;
- a two-resolution systolic spectrum (Welch 64–100 ms, 50–400 Hz, systole minus diastole): pitch 0 to +0.03;
- the physics block with IQR over beats and rolloff: MO 0 to +0.04;
- a bilinear band × phase LR: ±0.02;
- B-spline coefficient LR, sparse group lasso, inter-spot ratio features: ≤ +0.01;
- quality-aware or representative-beat pooling: 0 to +0.02;
- HSMM timing masks: +0.01 to +0.03 (partly tested as D44's energy shares, +0.007);
- MFCC/stats crossed with the 9/11-band layouts or percentile/symmetric pooling: never crossed.

**Learners:**
- ridge, LightGBM, elastic net, stability-selected L1, SMOTE: CUT;
- bagged or random-subspace L2 with in-bag ANOVA: 0 to +0.01, would lower partition spread;
- a two-member murmur-only hurdle with 3 inner repeats: MO 0 to +0.06;
- stacking on all-task OOF probabilities: 0 to +0.02;
- multi-output PLS across tasks, classifier chains: ≤ +0.01;
- TabPFN v2: excluded.

**Label structure and decoding** (most need no refit):
- pitch × grade joint decoding;
- a joint-frequency prior instead of PMI: timing +0.01 to +0.03;
- ordinal grading, a constrained timing × shape powerset;
- gate thresholds other than 0.5, and τ values outside {0, 0.5, 1, 1.5};
- Mid merge/drop sensitivity;
- label-issue flags (cleanlab, report only).

**Spot fusion:**
- location-masked per-spot targets (the spot label is absent where the murmur is not heard): 0 to +0.03;
- audibility- or presence-weighted, top-k, or concat + mean spots: ≤ +0.01;
- attention-MIL: judged "drop".

**Pretrained audio embeddings as extra C-simple inputs:**
- never tried as additions (as a replacement, AST cost −0.080);
- BEATs, CLAP, OPERA, HeAR, YAMNet and wav2vec2: expected ≈ 0;
- fine-tuning: infeasible on CPU.

**Data:**
- all 942 children for all tasks: partly run (D44, training only: −0.014); expected +0.01 to +0.03;
- partial-spot children for timing only, with missing-spot indicators: CUT;
- beat-bootstrap augmentation: CUT;
- a C-simple learning curve: never run.

**Rigour:**
- repeated nested CV (10 × 5) with corrected intervals;
- C-simple permutation nulls 3–100;
- leave-one-campaign-out (2014 vs 2015) and leave-one-age-group-out;
- a rerun excluding the 28 leaked children;
- the descriptive toolkit applied to R0–R3;
- an MO detection limit from actual bootstrap variance;
- APS/RAPS conformal sets;
- TRIPOD+AI and REFORMS reporting.

## 10. The study's own reading
The classifier and fusion side has been explored almost to exhaustion, and each change there moved the score by 0.00–0.05, inside the noise. The large moves all changed what the model sees: cycle features over pretrained embeddings, and a trained segmenter over a rule-based one. Next comes the decision layer: prior shift plus gate, joint decoding and a small-sample head each repeat a gain of about +0.03 to +0.05 on three of four partitions, without confirmation.

About 0.29 of murmur records get the wrong type, against 0.18 missed, and the AUCs (0.82–0.93) far exceed the recalls on Mid, Plateau and Blowing. So the bottleneck is rare-type decision boundaries learned from 12–72 children, with labels only about as reliable as κ 0.46–0.66. A credible next step is either a larger, mechanism-backed effect on Mid, Plateau, Blowing and Low-pitch false alarms, or a pre-declared bundle of the Round 2 signals tested as one contrast. The cheapest untested ideas need no refit, because they run on saved inner OOF probabilities.
</project_history>

<c_simple_code>
# code/model_c_simple/model_c_simple.py: the complete C-simple model in one file (the author's working copy; only the author's name and folder path are replaced)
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
Using the history and the code above, work out which combinations of methods already tried on C-simple, and which new methods (from the untested list in Section 9, from the literature, or your own), the study should try and implement next to improve how well C-simple describes murmurs. Then design a Round 3 of at most three confirmatory contrasts from your strongest proposals.
</task>

<guidelines>
- Scope is Model C-simple only. Every proposal must be a change to C-simple: its features, its segmentation, its classifier menu, its decision layer, its training data, or its evaluation. The study's other models (the published-method baseline, the pretrained-audio neural network, CNNs) are out of scope. Mention them only where a result already recorded here limits a C-simple change.
- Treat the status labels as binding. Anything marked RUN (adopted, not adopted or never chosen) has already been tested. Propose it again only if you change it in a way you name, and explain why that change could alter the result. Items marked CUT, EXCLUDED or NEVER DECLARED have no results and are fair candidates.
- Aim at where the errors are. Most errors name the wrong murmur type rather than missing the murmur. Soft murmurs, Plateau shape, Blowing quality, Mid-systolic timing and Low-pitch false alarms carry most of the loss. Labels agree only moderately between visits, which caps any score. For each proposal, say which of these it targets and by what mechanism.
- Prefer changes whose plausible effect is near or above the detection limit. The repeated but unconfirmed signals (prior shift with a hard gate, joint timing × shape decoding, the physics descriptors, the TabICL head) can be bundled and tested as one pre-declared contrast. For each proposal, give the expected size with a reason (a mechanism, an earlier result here, or a published result), and say plainly when you are guessing.
- Keep the evaluation honest. Every choice inside a proposal must be made on inner folds only. Count how many configurations each proposal adds, because more candidates mean more winner's-curse optimism.
- Build on the code. Name the function or step of the C-simple code that changes, and sketch the change in a few lines of Python where that makes it clearer.
- Where the history is unclear or contradicts itself, say so instead of guessing. If you can search the web, use it only for methods or results published after December 2026, or to check a specific paper's numbers, and cite what you find.
</guidelines>

<output_format>
Write in plain language for an advanced high-school researcher who has to understand and defend every method. Use these four sections:
1. Ranked proposals, 8 to 12 entries. For each one give:
   - its name and its status in the history (new, cut and never run, or a combination of tested parts);
   - what it changes in C-simple;
   - which error it targets and why it should help;
   - its expected effect on the main and murmur-only scores, with your reasoning;
   - its cost (CPU time, new packages, configurations added);
   - its main risk.
2. Ideas you considered and rejected: one line each, with the reason. Include anything the history shows has already failed.
3. The Round 3 design: at most three confirmatory contrasts. For each, give the C-simple reference, the cells, the score scale and a decision rule consistent with the study's rules. Then say what would be reported only as exploratory, and the order to implement everything in.
4. Open questions the history does not answer that would change your ranking.
Keep the whole answer under about 3,000 words, and use tables where they help.
</output_format>

Given the history and code above, which method combinations and new methods should this study try next to improve Model C-simple, and what should its pre-registered Round 3 of C-simple experiments be?
