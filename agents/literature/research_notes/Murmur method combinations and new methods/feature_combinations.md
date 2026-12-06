# Feature representations and feature-combination methods for heartbeat-cycle murmur characterization (untested ideas)

Scope note. These notes cover only ideas the project has **not** tested. Before writing them I checked the D46 grid declaration (`docs/decisions.md`, D46 section), `code/analysis/overnight/grid/frontend_extract.py`, `code/model_c_simple/model_c_simple.py` and the three earlier reports. The following were already tested or explicitly cut, so they are not proposed again as they stood:
- **Tested, never chosen:** band layouts P9 and H11, phase bins 12 and 4, catch22 on envelopes, scattering, Wiener and fixed-window segmenters, trim/spike removal, 10/50/90 percentiles, 20% trimmed mean, audibility-weighted spots, per-spot decision fusion, LightGBM, balanced bagging, CNN14.
- **Designed but cut:**
  - envelope FPCA (L cell);
  - MIL pooling;
  - stability-selected L1;
  - joint (cross-task) stacking;
  - elastic net without reduction;
  - ordinal grading;
  - MiniRocket, cut because installing aeon would downgrade numpy 2.5.5.

**Facts about the current front end that constrain what can help.** These come from `model_c_simple.py` lines 52-78:
- The STFT uses 160 samples at 4 kHz, which is a 40 ms window, a 5 ms hop and **25 Hz frequency resolution**. So the 25-80 Hz band holds about 3 FFT bins and the 80-150 Hz band about 2.
- The 26 phase bins are 3/12/3/8 over S1, systole, S2 and diastole. They are equal slices that stretch with each phase.
- The "relative" view is each band minus that beat's mean S1/S2 level. There is **no feature measured relative to the diastolic noise floor**.
- There is no within-band spectral-shape descriptor (centroid, flatness, rolloff) and no explicit onset, offset or peak-position descriptor.
- Installed in `.venv` (checked 2026-12-06): sklearn 1.9.1, scipy 1.18.1, numpy 2.5.5, librosa 1.0.1, kymatio 0.3.0. **skglm, scikit-fda, group-lasso and PyWavelets are not installed.**

**Label structure computed for this note.** These are descriptive crosstabs over all 120 four-spot murmur children, from `data/processed/patients.csv`. They are used only to reason about which descriptors matter, never as model input:

| | Early | Holo | Mid | Late |
|---|---|---|---|---|
| Decrescendo | 18 | 6 | 0 | 0 |
| Diamond | 0 | 9 | 12 | 1 |
| Plateau | 23 | 49 | 0 | 0 |
| Pitch Low | 34 | 20 | 0 | 1 |
| Pitch Medium | 6 | 20 | 7 | 0 |
| Pitch High | 1 | 25 | 5 | 0 |
| Quality Blowing | 25 | 27 | 1 | 0 |
| Quality Harsh | 16 | 37 | 11 | 1 |

Quality by shape: Blowing is 15 Decrescendo, 3 Diamond and 35 Plateau. Harsh is 9 Decrescendo, 19 Diamond and 36 Plateau. Quality by pitch: Blowing is 5 High, 35 Low and 13 Medium. Harsh is 26 High, 20 Low and 19 Medium. Musical occurs in only 1 child, so a "musical vs harsh" harmonicity feature has no class to serve here.

---

## 1. Physics-aligned murmur descriptors (envelope shape, onset/offset, spectral shape, harmonicity, bandwidth)

### Takeaway
The only quantitative pediatric evidence found for hand-measured murmur descriptors comes from a 2007 phono-spectrographic study (Noponen et al.). In it, **murmur duration as a percentage of systole** and the **high-frequency limit** each separated innocent from pathological murmurs, with AUCs of 0.86 and 0.92. Textbook timing and shape definitions are stated directly in terms of onset, offset and peak position, so they map one-to-one onto computable envelope descriptors. No paper found reports the discriminative power of such descriptors for CirCor's shape, pitch or quality labels. Their value for those labels is a plausible hypothesis, not a shown result.

### Cited Findings
- **Noponen et al. 2007 (BMC Pediatrics), study design.** 807 children were recorded and their diagnoses confirmed by echocardiography. The analysis subset was 50 vibratory innocent, 25 ejection innocent and 50 mild pathological murmurs (grade ≤3/6).
  - Spectrogram: STFT with a 512-sample Hanning window (46 ms) and 1024 FFT points (10.7 Hz resolution), in dB relative to the maximum with a −60 dB floor.
  - Measurement: murmur duration was expressed as a % of the interval from the end of S1 to the start of S2, read manually and averaged over 3 beats.
  - Source: [PMC1906774](https://pmc.ncbi.nlm.nih.gov/articles/PMC1906774/)
- **Noponen et al. 2007, duration.** Murmur duration was 53 ± 12% of systole for vibratory, 44 ± 17% for ejection and 78 ± 21% for pathological (p < 0.001). [PMC1906774](https://pmc.ncbi.nlm.nih.gov/articles/PMC1906774/)
- **Noponen et al. 2007, frequency limits.** The high-frequency limit was 161 ± 22 Hz (vibratory), 142 ± 51 Hz (ejection) and 299 ± 133 Hz (pathological). The low-frequency limit was 72 ± 15, 60 ± 9 and 52 ± 19 Hz (p < 0.001 for both). [PMC1906774](https://pmc.ncbi.nlm.nih.gov/articles/PMC1906774/)
- **Noponen et al. 2007, screening rules.**
  - Duration ≥ 65%: sensitivity 76%, specificity 84%.
  - High-frequency limit ≥ 190 Hz: 88% / 88%.
  - "Duration ≥ 80% OR high-frequency ≥ 200 Hz": about 90% / 91%, AUC 0.95, against single-criterion AUCs of 0.86 (duration) and 0.92 (frequency).
  - The paper is inconsistent: its abstract says ">200 Hz" while its results use 190 Hz for the single-criterion rule.
  - Source: [PMC1906774](https://pmc.ncbi.nlm.nih.gov/articles/PMC1906774/)
- **Noponen et al. 2007, harmonic structure.** Innocent murmurs had "a more harmonic structure", but this was **assessed visually; no harmonicity index was computed**. The vibratory murmur's peak frequency was about 150 Hz, and its frequency *descended during systole*. The paper also states that "The faster the flow velocity, the higher the sound frequencies." [PMC1906774](https://pmc.ncbi.nlm.nih.gov/articles/PMC1906774/)
- **Clinical definitions of timing.** Holosystolic runs from S1 to S2 with roughly constant intensity (a plateau). Early systolic starts at S1 and ends in mid or late systole. Mid systolic starts after a murmur-free interval and ends before S2. [UW Advanced Physical Diagnosis](https://depts.washington.edu/physdx/heart/tech4_systolic.html); [Eko systolic murmur summary](https://ekohealth.com/learning/summary-on-systolic-murmurs-v1)
- **Clinical definitions of peak position.** Early-, mid- and late-peaking murmurs have their maximal intensity near the start, middle or end of systole. In aortic stenosis the peak moves later as severity increases. [Healio heart murmurs review](https://www.healio.com/cardiology/learn-the-heart/cardiology-review/topic-reviews/heart-murmurs)
- **Automatic Still's murmur classifier (1,473 pediatric recordings).** It used per-cycle 40-500 Hz spectrograms and a CNN, and reached sensitivity 90.0%, specificity 98.3% and AUC 0.943 on an independent echo-confirmed test set of 120 patients. It notes that Still's murmur lies at about 90-170 Hz and pathological murmurs at about 80-500 Hz. It used **no explicit harmonic or envelope features** and reports no feature importance. [PMC9533723](https://pmc.ncbi.nlm.nih.gov/articles/PMC9533723)
- **Nogueira et al. 2026 features.** The only CirCor paper that reports all attributes with a Normal class used **only MFCCs** (2, 3, 4 or 6 coefficients, 25 ms window, 10 ms hop) on one representative 3 s segment. The best coefficient count differed by task: timing 6, shape 3, pitch 3, quality 4 in late fusion. The paper has no envelope or spectral-shape descriptors and no feature-importance analysis. [arXiv 2611.03654](https://arxiv.org/html/2611.03654v1)
- **Fakhry 2026, shape.** Systolic murmur shape classification with a multiresolution complex Gabor dictionary plus a vision transformer reported 95.96% accuracy. The earlier audit found its folds were at segment level, and its honest macro-F1 was 81.87. [arXiv 2604.16563](https://arxiv.org/html/2604.16563v1); audit context in `reports/Research grade audit and future work.md`
- **Entropy and wavelet features in heart sounds:**
  - Wavelet packet entropy with BayesNet reached 96.94% accuracy on murmur classes. The dataset was small and the evaluation was not patient-grouped as far as the abstract shows, so the number is likely inflated. [PMC3512213](https://pmc.ncbi.nlm.nih.gov/articles/PMC3512213/)
  - Spectral entropy per band has been used as SVM input. [PMC3512213](https://pmc.ncbi.nlm.nih.gov/articles/PMC3512213/)
  - Wavelet entropy reached 76% accuracy for normal vs abnormal, with specificity 54%. [search result summary, DOAJ Sci Rep 2025](https://doaj.org/article/0e27d1359eea4c1391d07d8fa0bcec57)
  - None of these addresses timing, shape, pitch or quality subtypes.

### Inferences
- **Why descriptors could add something the 8×26 grid lacks.** A linear model on the 12 systolic bins can already form linear contrasts such as "late minus early", which is an envelope slope. It **cannot** form the nonlinear quantities that the clinical definitions use: argmax position, the first and last threshold crossings, duration above the noise floor, and ratios of linear power such as the spectral centroid. With only about 95 murmur children per outer training fold, a block of 20-40 named descriptors is far more sample-efficient than letting 3,340 features approximate them.
- **Task mapping (the physics and label rationale):**
  - **Timing.** Onset τ_on, offset τ_off and duration fraction (τ_off − τ_on) encode the definitions directly. "Mid" is the murmur-free start plus murmur-free end, which is exactly the 12/12 Mid = Diamond cell. Noponen's duration criterion is the closest published evidence.
  - **Shape.** Peak position τ_pk, linear slope, quadratic curvature (negative for diamond), plateau flatness (envelope coefficient of variation inside [τ_on, τ_off]) and an early-third/late-third energy ratio. Decrescendo is mostly Early timing (18 of 24), and Diamond is mostly Mid or Holo, so onset/offset descriptors also help shape.
  - **Pitch.** The systolic spectral centroid, the 85% rolloff and a Noponen-style "high-frequency limit" (the highest frequency within X dB of the systolic spectral peak), each computed on systolic power **minus** diastolic power. Pitch labels correlate with timing (Low is 34 of 41 Early; High is 25 of 31 Holo), so duration descriptors may help pitch too.
  - **Quality** (only Blowing vs Harsh are usable). Physically, "harsh" means broadband, irregular, high-velocity ejection flow, and "blowing" means smoother regurgitant flow. Candidate descriptors are spectral flatness and spectral entropy over 50-800 Hz, bandwidth (spectral spread), and beat-to-beat envelope correlation. **But the CirCor labels suggest the annotator's "Blowing" is mostly Low-pitch (35 of 53) and Early or Plateau, while Harsh is mostly High-pitch and holds 19 of 22 Diamond.** So quality may be better predicted from pitch, timing and shape descriptors than from any "timbre" measure. This is an inference from the crosstab, not a published result.
- **Harmonicity** (harmonic-to-noise ratio, autocorrelation pitch strength) is the physics-correct marker for *musical* murmurs, but CirCor has 1 musical child. It is not worth implementing for quality unless "harmonic vs not" turns out to separate Blowing from Harsh, which is unknown.
- **Expected size of effect.** Small. C-simple's 12 systolic bins already contain coarse envelope information, and earlier variants of the front end (bin counts, layouts, catch22 on envelopes) were never chosen. The strongest case for descriptors is the murmur-only view (quality 0.459, timing 0.484) and interpretability. That matches the audit's rank 4 ("physics-aligned descriptor model").

### Gaps
- No published paper computes onset, offset, peak position, slope or curvature descriptors and reports their discriminative power for **CirCor shape, timing, pitch or quality**. Searches turned up only definitions and the 2007 innocent-vs-pathological study.
- No paper found quantifies "harsh vs blowing" acoustically with a computed index such as flatness, entropy or HNR.
- Noponen's descriptors were read manually by experts; automatic extraction accuracy on noisy CirCor recordings is unknown.

---

## 2. Better time-frequency bases for the 26-phase-bin features

### Takeaway
I found **no head-to-head comparison** of gammatone/ERB, constant-Q, wavelet-packet and plain STFT band energies for murmur *attributes*. The closest evidence is detection-level: learnable gammatone filterbanks gave about +1% MACC over spectrograms on PhysioNet 2016. Since the project already tested two alternative band layouts (P9, H11), plus scattering (wavelet-based) and MFCC, none of which beat 8 bands × 26 bins, another band-layout swap is low value. The one structurally new option is a **two-resolution front end**: a longer window used only inside systole, for spectral-shape and pitch descriptors. It addresses a real limitation, the 25 Hz resolution in the bands below 150 Hz.

### Cited Findings
- **SpectNet** (learnable gammatone filters, mel-initialized, feeding a 2-D CNN) reported a **1.02% MACC improvement** over classical spectrogram features for heart sound classification. [arXiv 2211.09352](https://www.arxiv.org/pdf/2211.09352)
- **Humayun et al.** included Gammatone auditory filterbanks as learnable tConv front-end variants for PhysioNet 2016 abnormality detection, aimed at domain invariance. [arXiv 1910.00498](https://ar5iv.labs.arxiv.org/html/1910.00498)
- **Tunable-Q wavelet transform** features with an SVM reported 98.8% sensitivity on 163 recordings (detection, small set). [search summary of PMC10347018](https://pmc.ncbi.nlm.nih.gov/articles/PMC10347018)
- **Wavelet packet entropy:** 96.94% accuracy with BayesNet on a small murmur-class dataset (see Q1). [PMC3512213](https://pmc.ncbi.nlm.nih.gov/articles/PMC3512213/)
- **Scattering:** plain scattering features scored 0.481 on CirCor detection, and a Scattering Transformer reached UAR 0.697 ([arXiv 2509.18424](https://arxiv.org/), as summarised in `reports/Murmur method grid overnight search.md`). The project's own scattering cell was never chosen (D46 grid).
- **Frequency resolution in Noponen.** The 2007 study used 10.7 Hz frequency resolution with a 46 ms window, and found discriminative frequency limits in the 50-300 Hz range: the vibratory high limit was 161 ± 22 Hz against 299 ± 133 Hz for pathological. [PMC1906774](https://pmc.ncbi.nlm.nih.gov/articles/PMC1906774/)
- **Nogueira's interpretation.** The best MFCC dimensionality varies by task, which the authors take to mean that attributes need different time-frequency resolutions. This is an interpretation, not a tested claim. [arXiv 2611.03654](https://arxiv.org/html/2611.03654v1)

### Inferences
- **Constant-Q / gammatone / ERB band energies** are another *band layout*, and two layouts were already tested and not chosen. Expected gain is near zero. Skip, or run only as an explanatory control. If wanted, `librosa.cqt` (installed, v1.0.1) with fmin = 25 Hz and about 12 bins per octave over 25-800 Hz gives about 60 bins at constant Q. Pool them into ERB-spaced bands, then slice with the same `slice_phase`. Cost is seconds per recording.
- **Two-resolution front end (recommended over a basis swap).** Keep the 40 ms/5 ms grid for timing, which needs fine time. Add a systole-only spectrum per beat: zero-pad the systolic segment, or take Welch with a 64-100 ms window across the whole systole (about 150-300 ms in children), giving 10-15 Hz resolution. From it compute the pitch descriptors: centroid, rolloff, high-frequency limit, and log power in 25 Hz-wide bins over 50-400 Hz. This targets pitch, the low-frequency "Low" class, and the Noponen 190-200 Hz boundary, which falls inside C-simple's 150-250 Hz band.
- **Wavelet packet energies.** Scattering is closely related and already lost, so this is low priority. PyWavelets is also not installed.
- **Delta features across phase** (first differences of the 26-bin curve) and **per-child normalisation** (spot minus the child's 4-spot mean) are **linear transforms of existing features**. For L2-LR and PLS on the full vector they only change the penalty geometry. They could matter only through the ANOVA filter or L1, which rank features one at a time. Expect a tiny effect at most. A smoothness penalty (Q3, P-spline LR) is the principled version of "deltas".
- **Excess over the diastolic floor (new information, cheap).** Subtract each band's quietest-diastole level (for example the 20th percentile over the 8 diastolic bins of the median beat). This turns absolute dB into "murmur above background". The existing relative view uses the S1/S2 level, which varies with S1 intensity and chest wall. This matters for onset/offset thresholds (Q1) and for faint, grade I, murmurs.

### Gaps
- No murmur-attribute paper compares STFT, CQT, gammatone and wavelet-packet bases on the same data.
- The SpectNet gain (+1.02% MACC) is for detection with a CNN, not attributes with linear models.

---

## 3. Feature-combination methods for small n (stacking, MKL, group lasso, stability selection, FDA, tensor/bilinear)

### Takeaway
Three structured methods fit this problem's shape (about 470 training children, 3,340 features that are really 4 spots × 2 views × 2 statistics × an 8 × 26 band-phase matrix, and several feature families) and have published support in other p ≫ n domains:
- **low-rank bilinear (matrix-variate) logistic regression**;
- **multi-view stacking with a non-negative meta-learner** (StaPLR);
- **smooth-coefficient (P-spline / functional) signal regression**.

**Group lasso** is implementable (skglm `LogisticGroup`), but skglm is not installed. **Stability selection** and **joint stacking** were designed in D46 but cut for budget. There is no published heart-sound evidence for any of these combination methods. All transfer arguments here are inferences.

### Cited Findings
- **Matrix-variate (bilinear) logistic regression**, Hung & Wang (Biostatistics 2013; 14(1):189-202):
  - It keeps each matrix covariate's row and column structure and estimates a rank-1 coefficient matrix (row effect α, column effect β).
  - The motivating example has 1 + 64 × 256 = 16,385 vectorized parameters against n = 122 (EEG), and the authors report high classification accuracy.
  - Source: [arXiv 1105.2150](https://arxiv.org/pdf/1105.2150)
- **Low-rank matrix regression:** "the true signal is of a low rank structure, or can be well approximated by a low rank structure" (nuclear-norm regularized matrix regression, [arXiv 1204.3331](https://arxiv.org/pdf/1204.3331)). A 2025 Kronecker-structured matrix logistic estimator reported AUC 0.923 and 0.915 on EEG alcoholism data, beating an unstructured low-rank baseline ([arXiv 2512.19273](https://arxiv.org/pdf/2512.19273)).
- **Multidimensional penalized signal regression**, Marx & Eilers (Technometrics 2005; 47:13-22). It regresses a GLM response on a 2-D signal using tensor-product P-splines with separate (anisotropic) difference penalties on rows and columns, and is implemented as `ps2DSignal` in the R package JOPS. [JOPS ps2DSignal docs](https://search.r-project.org/CRAN/refmans/JOPS/html/ps2DSignal.html)
- **Multidimensional single-index signal regression** (Marx, Eilers, Li 2011) puts difference penalties on rows and columns of tensor-product coefficients and improved external prediction over standard penalized signal regression in its application. [EUR repository](https://pure.eur.nl/en/publications/multidimensional-single-index-signal-regression/)
- **StaPLR** (multi-view stacking: penalized LR per view, non-negative lasso LR meta-learner):
  - Compared with the group lasso, it "is often more conservative and has a consistently lower false positive rate" for view selection, and non-negativity constraints "play an important role in preventing unimportant views from entering the model". [arXiv 1811.02316](https://arxiv.org/abs/1811.02316)
  - The follow-up paper reports that StaPLR produced sparser models "with an often comparable classification accuracy" to the group lasso, with computational advantages. [arXiv 2010.16271](https://arxiv.org/html/2010.16271v3)
- **Choice of meta-learner** (van Loon et al., ADAC 2024). Of seven view-selecting meta-learners, non-negative ridge, non-negative forward selection, stability selection and the interpolating predictor "show little advantages in order to be preferred over the other three". [arXiv 2010.16271](https://arxiv.org/html/2010.16271v3)
- **Group logistic regression in Python.** skglm composes `LogisticGroup(grp_ptr, grp_indices)` with a `WeightedGroupL2` penalty and the `GroupProxNewton` solver, because scikit-learn has no group logistic estimator. [skglm example](https://contrib.scikit-learn.org/skglm/auto_examples/plot_group_logistic_regression.html); [LogisticGroup API](https://contrib.scikit-learn.org/skglm/generated/skglm.datafits.LogisticGroup.html); method from Meier, van de Geer & Bühlmann ([logistic group lasso](https://stat.ethz.ch/Manuscripts/buhlmann/logistic-grouplasso.pdf)).
- **Sparse group lasso** gives sparsity both within and between groups ([feature selection survey, arXiv 1601.07996](https://arxiv.org/pdf/1601.07996)). A sparse-group filter-bank model over EEG frequency bands used an ℓ1 penalty to drop uninformative bands ([arXiv 2108.12295](https://arxiv.org/pdf/2108.12295)). A group lasso over audio feature groups has been used for feature-group selection ([LMU tech report](https://www.slds.stat.uni-muenchen.de/bibrefs/pdfs/selecting_groups_of_audio_features_by_statistical_tests_and_the_group_lasso.pdf)).
- **Project status** (D46 in `docs/decisions.md`):
  - Cut for budget: stability selection, joint stacking, elastic net without reduction.
  - Envelope PCA: an L cell, also cut.
  - A Tier-2 soft vote of the four C-simple families existed. That is unweighted voting, not stacking.

### Inferences (implementation recipes; leakage rules apply to all)

**Bilinear (band × phase) logistic regression ("BLR"). Best physics fit.**
- **Model.** For each spot s, view v and statistic q there is an 8 × 26 matrix X. The logit is a_kᵀ X b_k for class k, with a in R⁸ a *spectral signature* and b in R²⁶ a *phase envelope*. A murmur is roughly "a spectral signature that turns on with a temporal envelope", which is exactly a rank-1 band × phase pattern. The learned b for shape is the discriminative envelope, and a for pitch is the discriminative spectrum. That makes it directly interpretable for a class report.
- **Sharing.** Share b across spots and views (one envelope per class) and let a vary per (spot, view, stat). Parameters per class are then about 16 × 8 + 26 = 154, against 3,340.
- **Fit.** Alternate:
  1. fix b, form Z_a = [X b] (128 features) and fit `LogisticRegression(C)`;
  2. fix a, form Z_b = Σ aᵀX (26 features) and refit;
  3. repeat 10-30 times with b initialized to the class-mean systolic profile.
- **Multiclass and rank.** Use one-vs-rest. Rank 2 is optional (two envelopes).
- **Tuning.** Two C values, chosen in inner CV.
- **Cost.** About 100 small LR fits per model, which is seconds. Even fully nested (5 outer × 4 inner × 6-point grid × 5 tasks) it is minutes to under an hour.
- **Risk.** It is non-convex. Use a fixed initialization (fixed seed or the mean-profile start) for reproducibility. PLS-DA already finds low-rank supervised directions, but without the separability constraint, so BLR is the "more constrained PLS".

**Smooth-coefficient signal regression ("functional LR").**
- **Basis.** Within each phase segment separately (the boundaries are physical discontinuities), project the 26-bin curve of each band onto a small B-spline basis:
  - systole: 12 bins → 5 cubic B-splines;
  - diastole: 8 → 4;
  - S1 and S2: 3 → 2 each;
  - total 13 instead of 26 per band.
- **Code.** `scipy.interpolate.BSpline.design_matrix` builds the basis. Feature transform Z = X @ B. This is unsupervised and fixed, so it is cacheable. Then fit L2-LR or PLS.
- **Penalized version.** Add a second-difference penalty on the coefficients by augmenting: fit ridge on the reparameterized basis (Marx-Eilers), or approximate by trying 2-3 basis sizes as a hyperparameter.
- **Effect.** It halves the dimension and enforces "neighbouring bins have similar weights", the property the project itself names as a reason for PLS and PCA.
- **Cost.** Negligible.
- **Relation to envelope FPCA (cut).** FPCA is unsupervised, like spot-PCA, which lost to ANOVA. The supervised smooth version is the more promising variant.

**Multi-view stacking (StaPLR-style) across families.**
- **Views.** {phase-band 835 × 4, MFCC-per-state 52 × 4, stats 21 × 4, new descriptors (Q1), two-resolution pitch block (Q2)}.
- **Fit.** Inside each *outer-training* set:
  1. for each view, get out-of-fold class probabilities from a fixed-hyperparameter L2-LR (C chosen by its own internal CV) using `StratifiedGroupKFold(groups=child)`;
  2. fit the meta-learner on the stacked log-probabilities. The meta-learner is either a non-negative-weighted LR (implemented with `scipy.optimize.minimize`, L-BFGS-B bounds ≥ 0, about 30 lines) or plain `scipy.optimize.nnls` per class on probabilities (Breiman-style stacked regression);
  3. refit the base models on the full outer-training set.
- **Inner-CV scoring.** Treat the whole stack as one estimator inside the existing inner CV, which makes it doubly nested. Cost is about 4 inner × 4 stack folds × V views × L2 fits, roughly 10-30 minutes per partition. sklearn's `StackingClassifier(cv=...)` accepts a splitter. Whether it routes `groups` in 1.9 is unverified, so use manual `cross_val_predict` if records outnumber children.
- **Cross-task stacking** (the cut "joint stacking"). Add other tasks' out-of-fold probabilities as meta-features. The label crosstab gives a concrete reason: Mid timing and Diamond shape coincide in 12 of 12, and Low pitch is mostly Early timing. Cost and nesting are the same as above.

**Group lasso / sparse group lasso.**
- **Groups.** Either 16 groups of 208 (spot × view × stat) or finer: (spot, view, stat, band, phase segment), for example 4 × 2 × 2 × 8 × 4 = 512 groups of 3-12 features.
- **Library.** skglm requires numba. Installing it may hit the same numpy-downgrade problem that blocked aeon (unverified). The fallback is a numpy FISTA with block soft-thresholding, about 50 lines; binary logistic loss, one-vs-rest.
- **Cost.** Each path of 10 λ values on 470 × 3,340 should take seconds (estimate).
- **Expected value.** Modest. It is a structured, supervised replacement for the ANOVA filter, which won 99 of 137 members. The sparse-group version with band × phase groups would show which band-phase cells each attribute uses.

**Multiple-kernel learning ("MKL-lite").** No sklearn MKL exists. The equivalent for linear kernels is block scaling: multiply each family block by w_f before L2-LR, which equals a per-family ridge penalty λ/w_f². Choose w on a coarse simplex grid (for example 3 families × {0.5, 1, 2}) in inner CV. This is cheap, but it adds selection degrees of freedom and so winner's-curse risk. Stacking with a non-negative meta-learner achieves similar family weighting with fewer free choices.

**Stability selection** (cut for budget). About 100 half-subsamples × L1-LR (liblinear, about 0.5 s each on 470 × 3,340, an estimate) × 4 classes is about 3-4 minutes per fit point, so hours per task-partition when fully nested. Its main value is stable, interpretable feature lists, not accuracy. Low priority.

**Leakage rules for every recipe.**
1. Purely per-recording, label-free transforms (descriptors, B-spline projection, diastolic-floor subtraction, two-resolution spectra) can be computed once and cached.
2. Thresholds inside descriptors (onset dB threshold, X dB for the high-frequency limit) must be fixed in advance or treated as inner-CV hyperparameters. They must never be tuned on outer folds.
3. Anything fitted (ANOVA, group-lasso paths, stacking out-of-fold predictions, bilinear factors, block weights) is fitted only inside the outer-training set, with child grouping (`Additional ID`) in every inner split.
4. Cross-task stacking must use out-of-fold probabilities of the other tasks produced inside the same outer-training set.

### Gaps
- No heart-sound or murmur paper uses bilinear/matrix-variate LR, P-spline signal regression, StaPLR, group lasso or MKL. All transfer is assumed.
- StaPLR's exact accuracy numbers against the group lasso were not retrieved (abstract only).
- Whether skglm installs alongside numpy 2.5.5 without a downgrade was not tested.
- Cooperative learning (Ding, Tibshirani et al., PNAS 2022) and IPF-lasso (penalty factors per data block) are related multi-view methods, but I did not verify them in this session.

---

## 4. Representative-beat / segment selection and beat-quality weighting

### Takeaway
The evidence that segment selection matters comes from Nogueira's companion paper: clustering-based representative-segment selection beat random selection (p = 0.003). But that compared one chosen segment against one *random* segment, not against a median over all beats, which is what C-simple already uses. Cycle-quality selection exists in the heart-sound quality literature, but I found **no study showing that quality-weighted beat aggregation improves murmur classification**. One source warns that cleaning steps can suppress murmurs. Since every aggregation variant tested (percentiles, trimmed mean) lost to median+IQR, beat weighting is a low-expected-value idea. Beat-to-beat *consistency* is better used as a feature.

### Cited Findings
- **Nogueira's selection method.** One representative S1-aligned 3 s segment per recording, chosen by K-means (k set by silhouette), keeping the segment nearest the largest cluster's centroid. The cited companion work reports a significant gain over random selection (p = 0.003). This paper has no filtered-vs-unfiltered ablation of its own. [arXiv 2611.03654](https://arxiv.org/html/2611.03654v1); companion [arXiv 2608.21499](https://arxiv.org/html/2608.21499) (via `reports/Murmur methodology overhaul options.md`)
- **Nogueira's balancing experiment.** Adding unfiltered minority segments for balancing lowered grading UMS from 93.81 (best unbalanced XGBoost) to 77.89 (balanced SVM). The authors attribute this partly to noisy, non-representative segments, but it is **not** a clean filtering ablation. [arXiv 2611.03654](https://arxiv.org/html/2611.03654v1)
- **Heart-sound quality assessment** (10 features). "Degree of periodicity" alone gave 73.1% binary SVM accuracy, and the top 5 features gave 92%. The paper cites Abdollahpur et al.'s cycle-quality method for selecting cycles "with little noise or spikes". [PMC7929673](https://pmc.ncbi.nlm.nih.gov/articles/PMC7929673)
- **Caution on cleaning.** Denoising before classification decreased performance "because a murmur was also treated as noise and suppressed". [search summary, KU Leuven thesis](https://lirias.kuleuven.be/retrieve/657793)
- **Project results.** The 10/50/90 percentile and 20% trimmed-mean aggregations, Wiener denoising and 1 s trim with spike removal were all tested in D46 and never chosen. MIL pooling was cut. (`docs/decisions.md` D46; task brief.)

### Inferences
- **Beat-consistency weighting (cheap, if tried).** For each beat compute r_i, the Pearson correlation of its (8 × 26) grid with the recording's median grid. Then either drop beats with r_i below the 20th percentile of r within the recording, or use a weighted median with weights max(r_i, 0). The recipe is label-free and per-recording, so it can be cached. Cost is seconds. Expected gain is ≤ 0.01, because the median is already robust to a minority of bad beats.
- **Better use: consistency as a feature.** Add the median r_i, the median systolic-envelope correlation across beats, and the beat count after filtering. Real murmurs repeat every beat, while noise and handling artifacts do not. This may help **detection of faint murmurs** and the "murmur vs Normal" side of every task. Possibly quality too (harshness as irregularity), though that is speculative.
- **Loudest-spot descriptors.** Attributes describe the murmur at its most-audible spot (data card), but the murmur is heard at fewer than 4 spots in 50 of 120 murmur children. So compute the Q1 descriptors at the spot with the largest systolic excess over the diastolic floor, chosen per child and label-free. Add them alongside the 4-spot concatenation. This differs from the tested "audibility-weighted spots", which re-weighted the phase-band vectors, not targeted descriptors.
- **MIL.** Already designed and cut. Re-running it is a budget decision, not a new idea.

### Gaps
- No direct evidence that cycle-quality weighting improves murmur-attribute classification.
- The p = 0.003 companion result was not re-read in full this session. Its comparison baseline (random segment) differs from the project's median-over-beats.

---

## 5. Most promising combinations given that ANOVA + MFCC/stats + phase-band already won

### Takeaway
The best next bets keep the winning core (phase-band + MFCC + stats, ANOVA, L2/PLS-type LR, class weights) and add **new information**, or **structure that matches murmur physics**, rather than another band layout or aggregation:
1. a small physics-aligned descriptor block computed above the diastolic floor, including a higher-resolution systolic spectrum;
2. bilinear band × phase LR, and smooth-coefficient LR, as structured alternatives to ANOVA + LR;
3. family stacking with a non-negative meta-learner, plus cross-task out-of-fold probabilities.

Everything here is speculation about effect size. Given the paired minimum detectable difference of about 0.04-0.06 on the main score, most of these will likely be judged by murmur-only views and interpretability rather than by a decisive score change.

### Cited Findings
- **Current winners.** Across 80 task-fold choices: 8 × 26, median+IQR, class weights, ANOVA in 99 of 137 members, MFCC/stats often chosen, and the classifiers L2-LR 35, PLS-DA→LR 33, C-simple menu 25, PCA-LDA 24, L1-LR 20. Search minus C-simple = +0.018, +0.048, +0.050 and −0.013. (Task brief; `reports/Research grade audit and future work.md`.)
- **Murmur-only scores** of C-simple: quality 0.459, timing 0.484, shape 0.540, pitch 0.702. Wrong-type errors outnumber missed murmurs (timing 34 vs 18, shape 48 vs 16). [Research grade audit](../../reports/Research%20grade%20audit%20and%20future%20work.md)
- **Detectable difference.** The paired minimum detectable difference is about 0.04-0.06 for the main score and 0.08-0.10 for a single task. [Research grade audit](../../reports/Research%20grade%20audit%20and%20future%20work.md)
- **Duration and high-frequency limit** were the strongest simple pediatric descriptors, with AUC 0.86 and 0.92 for innocent vs pathological. [PMC1906774](https://pmc.ncbi.nlm.nih.gov/articles/PMC1906774/)
- **Low-rank matrix LR** handled 16,385-dimensional matrix covariates with n = 122. [arXiv 1105.2150](https://arxiv.org/pdf/1105.2150)
- **StaPLR** gives sparser view selection at comparable accuracy to the group lasso. [arXiv 2010.16271](https://arxiv.org/html/2010.16271v3)

### Inferences: ranked list (my ranking; costs are estimates, not measurements)

| Rank | Idea | Target task(s) and physical reason | Recipe (sketch) | CPU cost | Slot into nested CV | Evidence level |
|---|---|---|---|---|---|---|
| 1 | **Murmur descriptor block (MDS)**, about 30 per spot, plus loudest-spot copy | Timing (onset/offset/duration), shape (peak position, slope, curvature, early/late ratio), pitch (centroid, rolloff, HF limit), quality (flatness, entropy, spread) | Per beat: systolic band energies from the existing 5 ms grid minus diastolic-floor dB; smooth 20 ms; τ in [0.1, 0.9] of systole; threshold crossings at a fixed +6 dB (predeclared; optionally {3, 6, 10} as an inner-CV hyperparameter); np.polyfit deg 1 and 2 on the dB envelope; spectral descriptors from the systolic mean power spectrum; median + IQR over beats; 4 spots + argmax-excess spot | Seconds to a few minutes for 2,392 recordings | Cache (label-free); add as a 4th family; ANOVA/L2/PLS unchanged | Definitions: clinical texts; power: one pediatric study (innocent vs pathological), none on CirCor attributes |
| 2 | **Two-resolution systolic spectrum** (64-100 ms Welch inside systole, 10-15 Hz bins, 50-400 Hz, systole minus diastole) | Pitch (Low is below 200 Hz; current bands below 150 Hz have only 2-3 FFT bins); quality | `scipy.signal.welch` on the concatenated systolic samples per recording, or per beat then median; log power in 25 Hz bins plus centroid and HF limit | Seconds | Cache; separate family or merged into MDS | Indirect (Noponen resolution and frequency limits) |
| 3 | **Bilinear band × phase LR** (shared phase envelope b per class, spectral weights a per spot, view and stat) | Shape and timing (b is the envelope), pitch (a is the spectrum); far fewer parameters | Alternating L2-LR, OvR, rank 1 (optionally 2), deterministic initialization | Seconds per fit; under 1 h fully nested | New classifier family over the 8 × 26 blocks; inner CV picks C_a, C_b | Other domains only (EEG matrix LR) |
| 4 | **Family stacking (StaPLR-style)** with non-negative meta-weights, plus **cross-task out-of-fold probabilities** | All tasks; uses Mid = Diamond (12/12), Low pitch with Early (34/41), Harsh with Diamond (19/22) | Base L2-LR per family → out-of-fold log-probabilities (StratifiedGroupKFold inside outer-train) → non-negative LR meta (L-BFGS-B bounds) | 10-30 min per partition | Whole stack is one estimator in inner CV (doubly nested); cross-task OOF computed in the same outer-train | Multi-view omics; cut in D46 for budget |
| 5 | **Smooth-coefficient (B-spline / P-spline) LR** per phase segment | Shape and timing (enforces smooth envelope weights); fewer parameters for rare classes | Z = X @ B with `BSpline.design_matrix`, 13 basis functions per band instead of 26; L2-LR or PLS; basis size as a hyperparameter | Negligible | Cacheable transform plus existing classifiers | Chemometrics (Marx & Eilers) |
| 6 | **Diastolic-floor-relative view** (a third "view" beside abs and S1/S2-relative) | Grade I and faint murmurs; robustness to S1 loudness | Subtract per-band low-percentile diastolic dB of the median beat | Seconds | Cache; also feeds MDS | Physical reasoning only |
| 7 | **Sparse group lasso** over (spot, view, stat, band, phase-segment) groups | Interpretability of which band-phase cells each attribute uses; replaces ANOVA | skglm `LogisticGroup` + `WeightedGroupL2` (install risk) or numpy FISTA; OvR | Seconds per path; about 1 h nested | Replaces the reduction + classifier step | Generic group-lasso theory; StaPLR found group lasso less conservative |
| 8 | **Beat-consistency features / weighted median** | Murmur vs Normal (faint murmurs); maybe quality | r_i to the median grid; weighted median; consistency summary features | Seconds | Cache | Quality-assessment literature only; aggregation variants already lost |
| 9 | **Stability selection** (cut) | Stable feature lists for the write-up | 100 half-subsamples × L1-LR; keep features with π ≥ 0.6-0.8 | Hours nested | Reduction step | Generic |
| — | **Deprioritized:** CQT/gammatone/ERB band layouts, wavelet-packet energies, plain delta features, per-child mean normalization, harmonicity/HNR | Another layout (two tested and lost); linear transforms of existing features; only 1 Musical child | — | — | — | Weak or no attribute evidence |

**Suggested single experiment, minimal forking.** Predeclare one new cell family:
- front end: C-simple 8 × 26 + MFCC + stats + MDS + the two-resolution pitch block;
- reduction and classifiers: the existing ANOVA → {L2-LR, PLS-DA} menu, plus BLR as one extra classifier;
- evaluation: the same nested procedure, with the murmur-only view as co-primary.

Report MDS-only (about 30-60 named features) against C-simple as the explanatory "physics model" (audit rank 4). Stacking and cross-task out-of-fold probabilities would be a second, separately declared cell, to avoid adding many forks at once. Every addition increases the winner's-curse optimism, which was already measured at +0.04-0.07.

**Why these and not more layouts.**
- The grid's consistent choice of 8 × 26 and median + IQR suggests the band-phase *representation* is saturated for linear models.
- The remaining errors are mostly wrong-type rather than missed. Wrong type is exactly what onset, offset, peak and spectral-limit descriptors encode.
- Structured models (bilinear, smooth) attack the variance problem, about 95 murmur children per fold, which more features alone cannot.

### Gaps
- No empirical estimate exists of how much MDS or BLR would move murmur-only scores. Rare classes (Mid 12, Diamond 22, Decrescendo 24) make any per-class gain unmeasurable at ±0.28 half-width.
- The crosstab dependencies (Mid = Diamond, Low with Early) come from one annotator's labels. Exploiting them may teach the model annotator habits rather than acoustics, which echoes the audit's label-ceiling concern.
- CPU costs are estimates. The first run should time one nested fit of BLR and the stack before committing to a schedule.
