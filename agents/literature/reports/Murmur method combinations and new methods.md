# Aim Round 2 at murmur type, not presence

The next round should be small, and every cell in it should go after the project's measured weakness, which is **naming the type of a murmur the model has already found**. Building more search breadth is the wrong target. Three new cells meet that test. The first is a **hurdle whose characterization heads are trained only on murmur children**. This is genuinely new: the existing hard and soft gates reuse murmur-class probabilities from models trained on all children, Normals included ([procedure.py:98-112, 214-235](../../../code/analysis/overnight/grid/procedure.py)). The second adds a **compact block of physics-aligned murmur descriptors**: onset, offset, peak position, slope, spectral centroid and high-frequency limit, plus a finer-resolution systolic spectrum. The third uses **TabICLv2 as the murmur-only head** on a block of at most 100 features, which is the low-n, low-p regime where that model ranks best. Next to these sits one post-hoc layer that needs no refitting: **joint timing x shape decoding with a smoothed co-occurrence prior**, which runs on the per-cell inner out-of-fold probabilities the grid already saved. No candidate in this report has a published result for CirCor timing, shape, pitch or quality, and most plausible gains sit below the paired minimum detectable difference (MDD) of 0.04-0.06 on the main score. So Round 2 should declare only two confirmatory contrasts, use the murmur-only view as the primary scale, and accept in advance that "Inconclusive" is the likely verdict. The more certain research-grade value lies in analyses that need only saved predictions: conformal sets, selective classification, the label-ceiling comparison, recalibration, a specification curve over 1,452 saved candidates, and a Bayesian correlated t-test on the 20 outer folds that already exist. Those should run first, and Round 2's outputs should then go through the same machinery.

## Wrong-type errors, not missed murmurs, set the target

The current state constrains everything that follows. C-simple, the 17-setup linear baseline, scores a main score (mean macro recall over timing, shape, pitch and quality, called UMS) of **0.647 [0.606, 0.688]** with the trained heartbeat finder ([main_endpoint.csv](../../../results/tables/diagnostics/overnight/primary/main_endpoint.csv)). The pre-declared D46 contrast of the 110-cell search against it came out at **+0.018, +0.048, +0.050 and −0.013** on the four partitions. That is Inconclusive under the D46 rule ([contrast_deployable.json, primary](../../../results/tables/overnight/primary_real/contrast_deployable.json); [rep3](../../../results/tables/overnight/rep3_real/contrast_deployable.json); [decisions.md D46](../../../docs/decisions.md)).

The grid's choices show which parts of the method space are saturated. Across 80 deployable task-fold choices on the four partitions, inner CV picked the following ([selection_deployable.csv, primary](../../../results/tables/overnight/primary_real/selection_deployable.csv) and its rep1-rep3 siblings):

- **The 8-band x 26-phase-bin layout every time**, together with median+IQR beat pooling, class weights, the plain segmenter, and no augmentation or denoising.
- ANOVA reduction in 99 of 137 members.
- Feature families MFCC 50 times, none 46 and stats 41.
- Classifiers L2-LR 35, PLS-LR 33, the C-simple menu 25, PCA-LDA 24 and L1-LR 20.
- Tier-2 settings most often prior shift τ1.5 with a hard gate (22) and τ1.0 with a hard gate (19).

The front end has stopped moving within what was actually run. The P9 and H11 band layouts, percentile pooling, feature-input denoising, Wiener and fixed-window segmenters, symmetric spot features, per-spot decision fusion, shrinkage LDA, nearest shrunken centroids and balanced bagging were all run in the D46 grid and **never chosen**, and CNN14 lost in earlier experiments. Wavelet scattering, catch22, envelope FPCA, 12- and 4-bin phase grids, trimmed-mean pooling, audibility-weighted spots, ridge, LightGBM, SMOTE and MIL were declared but **cut for budget before any result was read** (D46 amendments 3 and 4, `code/configs/grid/grid.yaml` `cut` entries), so they are untested, not failed ([decisions.md D46](../../../docs/decisions.md)). *Coordinator correction, 2026-12-06: an earlier draft of this report called scattering and catch22 tested; the grid file shows they were cut.*

The errors point somewhere specific. Given a true murmur, the murmur-only macro recall is **timing 0.484, shape 0.540, pitch 0.702 and quality 0.459**, over 118-119 children ([murmur_views.csv](../../../results/tables/diagnostics/overnight/primary/murmur_views.csv)). Wrong-type errors outnumber missed murmurs: 34 vs 18 for timing and 48 vs 16 for shape ([diagnostics_overnight.md](../../../docs/diagnostics_overnight.md)). Per-class recall is 0.25 for Mid, 0.35 for Plateau and 0.30 for Blowing (same source). The rare classes are tiny: **Mid has 12 children, Diamond 22 and Decrescendo 24**, so an outer training fold holds about 9-10 Mid children ([data_card.md](../../../docs/data_card.md)). The detector is not the bottleneck. The subtype boundary is.

One piece of arithmetic changes how Round 2 should be scored. Per-class recall has the same denominator, the true members of that class, in both the main score and the murmur-only view. So if a method leaves Normal recall unchanged, its main-score change is exactly **(K−1)/K times its murmur-only change** for each task. That factor is 0.75 for the four-class tasks and 0.67 for quality, or about **0.73** on average (my arithmetic from the class counts). A hurdle that holds the detector fixed is therefore tested equally well on either scale. The murmur-only scale names the target honestly, and an MDD of 0.04-0.06 on the main score corresponds to at most about **0.055-0.08 on the murmur-only mean**. The true figure is probably a little lower, because Normal children whose predictions cannot change add no variance to the paired difference. The arithmetic also shows the granularity problem. One Mid child flipping to correct moves Mid recall by 0.083, timing UMS by 0.021 and the main score by **0.005**. Rescuing three Mid children, a large clinical change, adds only about +0.016 to the main score.

Two errors in the brief need correcting before the evidence is weighed. First, Nogueira's 93.81 vs 77.89 grading UMS compares the best **unbalanced XGBoost** with the best **class-balanced SVM** in late fusion. It is a balancing-plus-classifier difference, not a segment-filtering effect. The segment-selection evidence is a separate companion paper on a binary task ([arXiv 2611.03654](https://arxiv.org/html/2611.03654v1); [arXiv 2608.21499](https://arxiv.org/html/2608.21499)). Second, the winner's curse is already measured. The mean inner-CV score of the chosen winners exceeds the outer score by **+0.041 to +0.070** on real labels, and the null-label grid shows a +0.044 gap between its nested estimate (0.266) and the best fixed configuration (0.319) ([primary_null1 winners_curse.json](../../../results/tables/overnight/primary_null1/winners_curse.json)). Any new round that selects among many cells on these same 568 children inherits that optimism.

## Features: add what the 8x26 grid cannot express

A linear model on 12 systolic bins can already form linear contrasts such as "late minus early" energy. It **cannot** form the nonlinear quantities the clinical definitions are written in: the position of the envelope peak, the first and last threshold crossings, the duration above the noise floor, or ratios of linear power such as a spectral centroid. Holosystolic, early, mid and late timing are defined by onset and offset relative to S1 and S2, and peak position defines early-, mid- and late-peaking murmurs ([UW Advanced Physical Diagnosis](https://depts.washington.edu/physdx/heart/tech4_systolic.html); [Healio review](https://www.healio.com/cardiology/learn-the-heart/cardiology-review/topic-reviews/heart-murmurs)).

The only quantitative pediatric evidence for such descriptors is a 2007 echo-confirmed study of 125 children by Noponen et al. Murmur duration as a share of systole separated innocent from pathological murmurs with **AUC 0.86**, and the high-frequency limit did so with **AUC 0.92**. The limit was 161 ± 22 Hz for vibratory innocent murmurs against 299 ± 133 Hz for pathological ones, and a cutoff of ≥190 Hz gave 88% sensitivity and 88% specificity ([PMC1906774](https://pmc.ncbi.nlm.nih.gov/articles/PMC1906774/)). That task is innocent vs pathological, not CirCor's attributes, and the descriptors were read by hand. So this is mechanism evidence, not a measured effect.

The resolution argument is concrete. C-simple's STFT uses a 40 ms window at 4 kHz, giving **25 Hz bins**, so the 25-80 Hz band holds about three bins and the 80-150 Hz band about two. Noponen worked at 10.7 Hz, and his 190-200 Hz boundary falls inside C-simple's single 150-250 Hz band ([model_c_simple.py](../../../code/model_c_simple/model_c_simple.py); [PMC1906774](https://pmc.ncbi.nlm.nih.gov/articles/PMC1906774/)). A second, systole-only spectrum (Welch with a 64-100 ms window across systole, 10-15 Hz bins over 50-400 Hz, systole minus diastole) targets pitch directly. It keeps the fine 5 ms time grid for timing.

The label crosstab also hints that quality may be read better through pitch and timing than through timbre. Blowing is 35 of 53 Low pitch, while Harsh covers 19 of 22 Diamond murmurs ([feature notes](../research_notes/Murmur%20method%20combinations%20and%20new%20methods/feature_combinations.md), computed from [patients.csv](../../../data/processed/patients.csv)). Harmonicity is the physics-correct marker for musical murmurs, but CirCor has one Musical child, so it has no class to serve.

Three structured models fit the shape of the data: about 470 training children against 3,340 features that are really 4 spots x 2 views x 2 statistics x an 8 x 26 band-phase matrix.

**Bilinear band x phase logistic regression (BLR)** gives each class a spectral signature *a* (8 values) times a phase envelope *b* (26 values). That is exactly "a spectrum that switches on with an envelope", and it cuts the parameters per class from 3,340 to about 154 when *b* is shared across spots and views. Matrix-variate logistic regression handled 16,385-dimensional covariates at n = 122 in EEG ([Hung & Wang, arXiv 1105.2150](https://arxiv.org/pdf/1105.2150)). Its learned envelope *b* would be a readable figure for the write-up.

**Smooth-coefficient (B-spline / P-spline) LR** projects each band's curve onto 13 basis functions per band, fitted separately within each phase segment ([Marx & Eilers, JOPS ps2DSignal](https://search.r-project.org/CRAN/refmans/JOPS/html/ps2DSignal.html)). This is a fixed linear transform. For L2-LR on the full vector it mainly changes the penalty geometry, so expect little.

**StaPLR-style multi-view stacking**, with a non-negative meta-learner, selects views with "a consistently lower false positive rate" than the group lasso ([van Loon et al., arXiv 1811.02316](https://arxiv.org/abs/1811.02316)) and gives sparser models with "often comparable" accuracy ([arXiv 2010.16271](https://arxiv.org/html/2010.16271v3)). An unweighted soft vote of the four C-simple families already failed in the grid, though, which caps the expectation.

| Candidate | Status | Evidence | Targets and why | CPU | Leakage rule | Expected effect vs MDD |
|---|---|---|---|---|---|---|
| **Murmur descriptor block (MDS)**: about 30 per spot (onset, offset, duration fraction, peak position, slope, curvature, early/late ratio, centroid, rolloff, HF limit, flatness, spread), median+IQR over beats, plus a copy at the spot with the largest systolic excess | **New** | Pediatric innocent-vs-pathological AUC 0.86/0.92; clinical definitions | Timing, shape (onset/offset/peak); pitch (HF limit) | Minutes for 2,392 recordings | Label-free, so cacheable; thresholds (+6 dB) fixed in advance, never tuned on outer folds | Main score 0 to +0.02; murmur-only 0 to +0.04. Below MDD; the value is interpretability |
| **Two-resolution systolic spectrum** (10-15 Hz bins, 50-400 Hz, systole minus diastole) | **New** | Indirect (Noponen resolution and limits) | Pitch, especially Low vs Medium below 200 Hz | Seconds | Cacheable | Pitch task 0 to +0.03; main score ≤ +0.01 |
| **Diastolic-floor-relative view** (band dB minus the quiet-diastole percentile) | **New** | Physical reasoning only | Faint (grade I) murmurs; robustness to S1 loudness | Seconds | Cacheable | ≤ +0.01; worth it as an input to MDS thresholds |
| **Bilinear band x phase LR** | **New** | Other domains (EEG matrix LR) | Shape and timing via envelope *b*; pitch via spectrum *a* | Seconds per fit; under 1 h nested | Fit inside outer-train; fixed initialization from the class-mean profile | ±0.02; the value is a constrained, explainable PLS |
| **Smooth B-spline coefficient LR** | **New** | Chemometrics | Smooth envelope weights | Negligible | Fixed basis, cacheable | ≤ +0.01 |
| **StaPLR family stacking + cross-task OOF** | **Declared, cut** (joint stacking, D46) | Multi-view omics | All; uses Mid = Diamond and similar links | 10-30 min per partition | Whole stack is one estimator in inner CV; cross-task OOF from the same outer-train | 0 to +0.02 |
| Sparse group lasso over band x phase groups | New (skglm not installed) | Generic theory | Shows which cells each attribute uses | About 1 h nested | Replaces ANOVA inside the fold | ≤ +0.01; backlog |
| Block-weighted "MKL-lite", stability selection | New / cut | Generic | Family weighting; stable lists | Minutes / hours | Inner CV | ≈0; adds selection freedom. Drop |
| CQT/gammatone/ERB layouts, wavelet packets, deltas, per-child normalisation, harmonicity | New but redundant | Detection-only (+1.02% MACC for learnable gammatone) | Another layout or a linear transform | Seconds | Cacheable | ≈0. Drop ([SpectNet](https://www.arxiv.org/pdf/2211.09352)) |
| Beat-consistency weighting or K-means representative beat | Variant of tested pooling | Binary-task segment selection 0.965 vs 0.928 against *random* choice, not median | Faint-murmur detection | Seconds | Label-free | ≤ +0.01; consistency as a *feature* only |

The descriptor block belongs inside the hurdle cell, not in a separate all-children cell. Thirty named descriptors per spot are far more sample-efficient than 3,340 bins when the training set is about 95 murmur children. That is exactly where the murmur-only head will operate.

## Learners: small heads for small classes

**The hurdle is the most direct attack on the measured weakness, and it is new.** In the grid's gate, the hard gate assigns Normal when the presence model's P(murmur) is below 0.5 and otherwise takes the argmax of a murmur-class distribution. That distribution comes from the attribute model's own scores after class weights and the τ shift, and that model was trained on all children, including about 465 Normals ([procedure.py:98-112](../../../code/analysis/overnight/grid/procedure.py)). The gate's presence members are scored on the task's outer-training rows, and the attribute members are unchanged ([procedure.py:214-235](../../../code/analysis/overnight/grid/procedure.py)).

With Normals dominating the training rows, PLS-DA's first components and LDA's pooled covariance point along the Normal-vs-murmur direction. That direction is optimal for detection and leaves little capacity for the subtype boundary. This is an inference, but it fits the observation that inner CV often chose PLS k = 1 and penalties at the grid edge ([Research grade audit](Research%20grade%20audit%20and%20future%20work.md)). A murmur-only head fits the subtype boundary directly, P(c) = P(murmur) x P(c | murmur), and leaves detection untouched.

The cross-domain evidence on two-stage designs is mixed and explains the risk. Dominant-first hierarchies hurt hate-speech classification (Normal recall 74.3% → 67.3%) ([HierSentNet](https://arxiv.org/pdf/2411.05819)) and Arabic medical QA (0.332 vs 0.366 flat), where stage one was only 69.8% accurate ([ACL 2026](https://aclanthology.org/2026.abjadnlp-1.20.pdf)). Splitting off the dominant class helped pathology-report grading (macro-F1 0.692 vs 0.581) ([arXiv 2009.00542](https://arxiv.org/pdf/2009.00542)). The project's neural presence-gated M-hier-B lost (0.566 vs 0.590). In that model, though, gating and the multi-task architecture changed together.

Holding the detector fixed removes the cascade risk that sank the other cases: the hurdle's Normal decisions are identical to the current hard gate. The real risk is variance from about 9-10 Mid children per training fold. The mitigation is a fixed two-member menu, most-regularised tie-breaks, and scoring by conditional macro recall over three inner repeats.

**Shrinkage LDA** (Ledoit-Wolf, `solver='lsqr', shrinkage='auto'`) is the natural second member of that menu. It is close to tuning-free, takes seconds, and is a regularised cousin of PCA-LDA, which won 24 choices ([learner notes](../research_notes/Murmur%20method%20combinations%20and%20new%20methods/learners_tabular_fm.md)).

**Tabular foundation models fit the murmur-only head better than the all-children task.** TabICLv2 was pretrained on 2-100 columns, and its README warns that performance "can degrade beyond about 100 features" ([TabICL GitHub](https://github.com/soda-inria/tabicl)). In TabBioMed, which covers 94 biomedical datasets, TabICLv2 had the best mean rank (8.01) and ranked first in the low-n, low-p regime. But **the top ten models were statistically tied**, and classical baselines grew more competitive as the feature-to-sample ratio rose (Spearman ρ = +0.435). PCA before the model helped TabICLv2 on 27 of 36 wide datasets ([TabBioMed, arXiv 2611.23779](https://arxiv.org/html/2611.23779)). PFNs are "biased towards the majority class", thresholding is the best fix, and loss reweighting is unavailable to in-context models ([arXiv 2605.21742](https://arxiv.org/html/2605.21742v1)). The project's prior shift is already that kind of thresholding.

Put together, about 95 murmur children and at most 100 physics features is TabICLv2's home regime. 470 children with 3,340 features is not. TabPFN v2 is the fallback. Its weights carry the Prior Labs licence (Apache 2.0 plus attribution) and it runs on CPU up to 1,000 samples. The 2.5+ weights need a browser licence login, which should be the student's call ([TabPFN README](https://cdn.jsdelivr.net/gh/PriorLabs/TabPFN@main/README.md)). Default settings with no tuning make this the lowest-selection-cost way to test a new learner, which matters given the measured winner's curse. No published CPU timing exists at this size, so a one-fold smoke test must come first.

**Bagged or random-subspace L2-LR**, where each member refits its own ANOVA filter in-bag, attacks a different problem: selection instability. Inner CV picked 18, 17, 15 and 18 distinct winners in 25 task x fold slots ([Research grade audit](Research%20grade%20audit%20and%20future%20work.md)). This differs from the tested *balanced* bagging, which undersampled. No benchmark supports it at n ≈ 500 and p ≈ 3,000, so it goes to the backlog.

| Candidate | Status | Evidence | Targets and why | CPU | Leakage rule | Expected effect vs MDD |
|---|---|---|---|---|---|---|
| **Murmur-only hurdle heads** x existing presence model | **New** (gates reuse all-children heads) | Mixed cross-domain; murmur-only cohorts in Wu and Teshager are oracle-filtered | All four tasks, murmur-only view; removes Normal from the subtype boundary | Minutes | Heads fitted on outer-train murmur children only; inner CV by conditional macro recall; detector unchanged | Murmur-only 0 to +0.06, so main score 0 to +0.04 (x0.73). At or below MDD; can be negative for Mid |
| **Shrinkage LDA** (as hurdle menu member) | **New** | Reasoning; PCA-LDA already wins | Small-n covariance | Seconds | Inside fold | ≤ +0.01 alone |
| **TabICLv2 head** on ≤100 features (PCA-64 or physics block) + prior shift | **New** | TabBioMed low-n rank 1; top ten tied | Murmur-only subtypes | Est. 1-3 h total | PCA and scaler fitted inside fold; defaults only | −0.03 to +0.02; the value is low-selection diversity |
| TabPFN v2 on ANOVA-top-500 | New | TabBioMed high-p leader is RealTabPFN-2.5, not v2 | Same | Est. 1-5 h | Same; feature subsampling internal | Same; fallback only |
| Bagged / random-subspace L2-LR | New | None at this size | Selection variance | Minutes-1 h | Each member's ANOVA in-bag | 0 to +0.01; reduces partition spread |
| Multi-output PLS across tasks, classifier chains | New | Read 2011 (binary relevance strong at small n) | Shared subspace / label links | Minutes | OOF links only | ≤ +0.01 |
| cleanlab label-issue flags | New | Confident learning; "not a silver bullet" | Label noise | One OOF pass | Flag only; never touch test labels | Report only ([arXiv 1911.00068](https://arxiv.org/pdf/1911.00068)) |
| RBF-SVM, TabM/RealMLP, CatBoost, horseshoe MCMC, TabPFN 2.5/3.x | New | Weak at high p/n, or licence/compute friction | — | Minutes to hours per fit | — | ≈0. Drop |

## Frozen embeddings mostly fail the cost-benefit test

Frozen general-audio encoders have a poor record on CirCor presence, and none has any attribute result. With frozen encoders and a trained head, M2D reached UAR 0.693, AST 0.631, BYOL-A 0.566 and **BEATs 0.493** ([Niizumi et al. 2025, arXiv 2504.18004](https://arxiv.org/html/2504.18004)). M2D is excluded on licence grounds ([decisions.md D9](../../../docs/decisions.md)). Linear probes of OPERA-CT and Audio-MAE reached macro AUROC of only **0.673 and 0.671**. The authors conclude that "LP alone is insufficient for heart sound analysis", and they report CLAP as best in preliminary runs without giving numbers ([Biermann et al., CinC 2025](https://cinc.org/archives/2025/pdf/CinC2025-253.pdf)).

Every 16 kHz model receives upsampled 4 kHz audio, which leaves the top three-quarters of its mel range empty. That is an untested but plausible cause of the poor frozen results. The project's own frozen arms agree: C-ast scored 0.555, and full AST extraction took **5.4 h of CPU** ([decisions.md](../../../docs/decisions.md); [REPORT.md](../../../REPORT.md)).

Phase pooling has one presence-level datum, and it cuts both ways. Cycle-normalised input raised frozen BEATs + k-NN from 0.657 to 0.701 AUROC but lowered a from-scratch CNN from 0.795 to 0.754 ([arXiv 2507.07058](https://arxiv.org/html/2507.07058v1)).

The time-series transforms are cheaper and better matched to the representation. QUANT (quantiles over dyadic intervals) matches the best interval methods on 142 UCR datasets in **under 15 minutes on a single core** ([arXiv 2308.00928](https://arxiv.org/abs/2308.00928)). MiniRocket runs the 109 UCR datasets in under 10 minutes ([arXiv 2012.08791](https://arxiv.org/abs/2012.08791)). Run on median-beat 8-band envelope curves resampled to 64 + 96 samples, QUANT's interval quantiles encode "where in systole" and "rising or falling" almost directly. There are catches, though:

- No leakage-free PCG result exists. The only CirCor MiniRocket paper put augmented copies in both train and test ([Diagnostics 2025](https://mdpi.com/2075-4418/15/19/2471)).
- MiniRocket was already cut because installing aeon would downgrade numpy 2.5.5 ([decisions.md D46](../../../docs/decisions.md)).
- QUANT overlaps heavily with the descriptor block in what it targets.

QUANT's algorithm is short enough to reimplement in numpy. That avoids both the aeon dependency and the GPL-3 reference code, since only aeon and sktime are BSD-3 ([aeon](https://github.com/aeon-toolkit/aeon); [minirocket repo](https://github.com/angus924/minirocket)). It is a reasonable Round 3 alternative to the descriptors, not an addition alongside them.

Elola's grading network shows a small CNN can be CPU-scale. It has about 33,000 parameters with separable convolutions and scored UMS 86.3% in CV and 80.4% on the hidden test ([arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2)). The project's own small CNNs scored 0.56-0.62 against C-simple's 0.647, though, and an embedding from one must be retrained per (outer, inner) fold to avoid leakage. It is useful only as a stacking member or as the pre-declared literature comparator the earlier audit recommended. Mean-teacher SSL has presence-level evidence only (murmur score 0.82) ([Sensors 2024](https://www.mdpi.com/1424-8220/24/20/6646)). The CardioSSL finding that self-supervision did not help at full supervision argues against it.

| Candidate | Status | Evidence | Targets | CPU | Leakage rule | Expected effect vs MDD |
|---|---|---|---|---|---|---|
| **QUANT on median-beat envelope curves** (numpy reimplementation) | **New** | UCR state of the art; no PCG result | Timing, shape | Minutes (estimate) | Deterministic, cacheable; per-block scaling and penalty inside fold | 0 to +0.02; overlaps MDS. Round 3 |
| MiniRocket / MultiRocket / Hydra | **Designed, cut** (numpy conflict) | UCR; CirCor paper leaky | Timing, shape | Minutes; ≥3 seeds | Biases fitted in fold or on a non-cohort pool | Same as QUANT plus seed variance. Drop unless install is solved |
| Wavelet scattering (incl. phase-pooled) | **Declared, cut for budget (D46 am. 4); untested** | CirCor presence UAR 0.697 with attention+SVM (own split) | — | — | — | Round 3 candidate, low priority ([arXiv 2509.18424](https://arxiv.org/html/2509.18424v2)) |
| CLAP audio tower, phase-pooled | New | Preliminary "best", no numbers | Presence-level | A few hours (est.) | PCA per phase inside fold | ≤0 to +0.01. One control at most, Round 3 |
| OPERA-CT, phase-pooled | New | LP AUROC 0.673 (presence) | Presence-level | A few hours (est.) | Same | ≈0. Drop |
| BEATs | New in this project | Frozen UAR 0.493 on CirCor | — | Hours | — | ≈0 or negative. Drop |
| HeAR, YAMNet/VGGish, EnCodec/DAC, wav2vec2 frozen | New | None on heart, or coarse windows | — | Hours+ | — | Drop |
| Small SepConv CNN (beat-aligned), distillation, mean teacher | New variants | Elola grade only; project CNNs 0.56-0.62 | Stacking diversity | Hours nested | Embedding retrained per (outer, inner) fold | Standalone below C-simple; ≤ +0.01 stacked. Comparator only |

## Label structure is the cheapest unexploited signal

Public CirCor's attributes are tightly coupled, and nothing in the project uses that coupling at decision time. Among the 120 murmur-present four-spot children (all counts from [patients.csv](../../../data/processed/patients.csv), via the [fusion notes](../research_notes/Murmur%20method%20combinations%20and%20new%20methods/fusion_label_structure.md)):

- **Mid-systolic is Diamond in 12 of 12 children.**
- Early-systolic is never Diamond (0 of 41).
- **High pitch is grade III in 30 of 31.**
- Cramér's V is 0.49 for timing x shape and 0.61 for pitch x grade.
- Quality is the most independent attribute, with V of 0.23-0.30 against every other.
- The full four-attribute powerset has 28 combinations, and 12 of them are singletons, so label powerset is not viable.

Nogueira names "hierarchical relationships among murmur attributes" as future work ([arXiv 2611.03654](https://arxiv.org/html/2611.03654v1)). The multi-label literature adds a caution: apparent dependence gains are often "introduced by an inadequate base classifier or greedy inference" ([Dembczyński et al., arXiv 1503.09022](https://arxiv.org/pdf/1503.09022v3.pdf)), and binary relevance "can be very accurate on small datasets" ([Read et al. 2011](https://www.doi.org/10.1007/S10994-011-5256-5)).

**Pairwise joint decoding** scores each (timing, shape) pair as log p_t + log p_s + λ log π̂(t, s). Here π̂ is the Laplace-smoothed joint frequency in the outer-training children, and λ ∈ {0, 0.5, 1}, where λ = 0 is the current model. Each task's marginal is read off the decoded pair. The mechanism aims at the weakest class: Diamond (22) is larger and more confidently predicted than Mid (12), so a Diamond-confident shape head can pull Mid timing up.

This costs seconds and needs no refit. The grid's per-cell files store, for every task including presence, **inner out-of-fold probabilities for each outer fold (5 x 598 x K) and outer test probabilities (598 x K)**. λ can therefore be chosen on genuine inner OOF and applied to outer test rows ([cells/*.npz](../../../results/experiments/overnight_grid/primary_real/cells/); array layout checked this session). The risks are real, though:

- The (Mid, Diamond) cell rests on about 10 children per fold.
- The prior can pull Holo|Diamond children (9 exist) toward the common Holo|Plateau pair.
- The link may be annotator habit rather than physiology.

So per-class recall must be reported, and hard rules must never be forced.

**Location-masked per-spot targets** are the strongest new fusion idea. The project's per-spot arm copied the patient label to all four spots ([runner.py:145-172](../../../code/analysis/overnight/grid/runner.py)), which injects label noise exactly where the murmur was not heard. Elola instead set recording labels absent where the annotator could not hear the murmur, and used a patient rule. Patient-level UMS was 86.3 vs 77.8 at recording level, but that compares a rule with recording-level scoring, not masked with copied labels ([arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2)).

The spatial profile also carries timing information: Mid murmurs are loudest at the base (PV 6, AV 4) and Early ones at PV and TV. The counter-evidence is the project's own D30. There, per-spot audibility was learnable (AUROC 0.80) but did not help attribute heads, and **rule-decoded grade was worse than a direct head (0.742 vs 0.784)** ([decisions.md D30](../../../docs/decisions.md)).

**Grade as spread x loudness** is almost forced by the label definition. Grade I is never heard at all four spots, II is at four spots in 25 of 27 children, and III always is. So grade can be decomposed into P(heard at all four) and P(III | all four), the latter a binary 46-vs-25 problem ([PhysioNet CirCor](https://physionet.org/content/circor-heart-sound/1.0.3/)). Grade is outside the main score, and C-simple already scores 0.807 in the all-four stratum. This is explanatory work ("does any model hear loudness beyond spread?"), not a score chase.

| Candidate | Status | Evidence | Targets | CPU | Leakage rule | Expected effect vs MDD |
|---|---|---|---|---|---|---|
| **Joint decoding with co-occurrence prior** (timing x shape; pitch x grade) | **New** | Label structure measured; no effect size published | Mid, Diamond, High | Seconds; uses saved inner OOF | π̂ from outer-train labels; λ chosen on inner OOF only | Timing task +0.01 to +0.03; main score ≤ +0.01-0.02. Below MDD; per-class Mid gain may be visible |
| **Location-masked per-spot targets** + argmax-presence or StaPLR readout | **New** (copied-label arm tested and lost) | Elola recipe; D30 counter-evidence | Timing, shape, grade | Minutes (4x rows, ¼ width) | Spot rows grouped by child; readout chosen in inner CV | 0 to +0.03. Round 3 first item |
| **Grade spread x loudness** (+ Frank-Hall ordinal) | **Declared, cut** (ordinal grading, D46) | Label definition; D30 neural rule lost | Grade | Minutes | Audibility model cross-fitted | Outside main score; explanatory |
| Presence-weighted / top-k spot pooling | **Declared, never run** (D49 item 1) | D30 audibility argmax 0.567 vs 0.317 majority | Quality, pitch | Minutes | Cross-fitted audibility LR | ≤ +0.01 |
| Constrained (timing, shape) powerset; classifier chains | New | Read 2011; Dembczyński scepticism | Timing, shape | Minutes | OOF links | ≤ +0.01; error propagation |
| Spatial-profile (inter-spot ratio) features | New | Speculative | Timing/shape, grade | Minutes | Label-free | ≤ +0.01 |
| Attention-MIL over spots or beats | **Cut** (>35 CPU-min per cell) | Mean pooling as good at moderate n ([arXiv 2604.26807](https://arxiv.org/html/2604.26807)) | — | Hours | — | Drop |

## Saved predictions already support most research-grade analyses

Most of the work that moves the project toward research grade needs no new model. The per-cell .npz files hold inner and outer probabilities for all five tasks and presence. [candidates_outer.csv](../../../results/tables/overnight/primary_real/candidates_outer.csv) holds outer scores for **1,452 candidates** on the primary partition, and [nested_deployable.csv](../../../results/tables/overnight/primary_real/nested_deployable.csv) holds per-child predictions with fold labels on every partition. Null-label grid folders exist for primary_null1 to primary_null4, only one of them summarised so far ([overnight_grid](../../../results/experiments/overnight_grid/)).

**Conformal sets** follow from these arrays in hours, and their main result can be written down in advance. The split-conformal threshold is the ⌈(n+1)(1−α)⌉/n quantile of calibration scores ([Angelopoulos & Bates, arXiv 2107.07511](https://arxiv.org/html/2107.07511v6)). Two consequences follow for class-conditional coverage:

- With 12 Mid children at α = 0.05, the classwise threshold is infinite, so **Mid enters every prediction set**.
- At α = 0.10 the threshold is the single largest Mid score. A class needs at least 19 members for a finite threshold at α = 0.05.

That degeneracy is itself a reportable quantification of "not enough data". Classwise conformal "should generally be avoided" in long-tailed settings, and a prevalence-adjusted score −p̂(y|x)/p̂(y) targets macro-coverage instead ([Ding, Fermanian & Salmon, arXiv 2507.06867](https://arxiv.org/html/2507.06867v3)). Clustered conformal pools similar classes ([arXiv 2306.09335](https://arxiv.org/abs/2306.09335)). The child is the exchangeable unit, so each repeat-visit child must count as a single row ([Dunn, Wasserman & Ramdas, arXiv 1809.07441](https://arxiv.org/abs/1809.07441v4)). Calibrating from OOF scores is the cross-conformal setting, with a weaker worst-case guarantee of 1−2α ([Barber et al., arXiv 1905.02928](https://arxiv.org/abs/1905.02928)). State that.

**Selective classification** needs AUGRC alongside AURC, because AURC aggregates poorly across thresholds and the two changed method rankings on 5 of 6 datasets ([Traub et al., arXiv 2407.01032](https://arxiv.org/abs/2407.01032)). It also needs per-class retained fractions, because abstention "can even decrease accuracies on some groups" and magnifies existing disparities ([Jones et al., arXiv 2010.14134](https://arxiv.org/abs/2010.14134v3)). With 80% Normal, confidence ranking will shed rare murmur types first. Selective macro recall at fixed coverages of 90/80/70%, with retained n per class, is the honest table.

**The label ceiling** uses the 140 two-campaign children. The like-for-like comparison is **κ(model on visit A, label on visit B)** against the existing κ(label A, label B) of 0.55-0.64. Add the model's own test-retest κ(model A, model B). Label-label agreement is not an upper bound for two reasons:

- A model predicting the latent truth is compared with one noisy label, not two. By the psychometric analogy, reliability 0.6 caps correlation near √0.6 ≈ 0.77.
- A year between campaigns mixes real clinical change with annotator noise.

Latent-class (Dawid-Skene) estimation is not identifiable with one annotator and two visits, so present it at most as a sensitivity analysis ([uncertainty notes](../research_notes/Murmur%20method%20combinations%20and%20new%20methods/uncertainty_ceiling_protocol.md)).

**Recalibration** resolves an apparent paradox. Class weights shift the effective prior: grading's mean P(Normal) is 0.64 against a true rate of 0.80, and ECE falls from 0.156 raw to 0.032 after prior correction ([probability_metrics.csv](../../../results/tables/diagnostics/overnight/primary/probability_metrics.csv)). The rule that maximises macro recall is argmax p(y|x)/p(y) ([Menon et al., arXiv 2007.07314](https://arxiv.org/abs/2007.07314)), so prior-corrected probabilities should be reported as risks but not used for argmax decisions. That is why correction cut timing UMS from 0.588 to 0.450. Temperature scaling never changes argmax, so it cannot change UMS-based selection. Dirichlet calibration has K² + K parameters ([Kull et al.](https://proceedings.neurips.cc/paper/2019/hash/8ca01ea920679a0fe3728441494041b9-Abstract.html)), which is too many for 12-child classes except as a sensitivity check.

**The rigorous-comparison methods** turn the grid into evidence rather than a leaderboard:

- **Specification curve.** Plot all 1,452 candidates' outer scores with an indicator panel of factor levels, and compare its median and the share beating C-simple against the null-label grids ([Simonsohn et al., Nature Human Behaviour 2020](https://www.doi.org/10.1038/s41562-020-0912-z)).
- **Variance attribution.** A mixed model or fANOVA over factors shows which design choices matter, as a descriptive result.
- **Bayesian correlated t-test.** This can run *now* on the 20 existing outer-fold paired differences (4 partitions x 5 folds) of the D46 contrast, with correlation ρ = n_test/n_total ≈ 0.2 and ROPE ±0.03, through `baycomp` ([Benavoli et al., JMLR 2017](https://jmlr.org/papers/v18/16-305.html)). It answers "how likely is a practically relevant gain?", which the frequentist rule leaves at Inconclusive. Treating the four tasks as separate "datasets" in the hierarchical version is invalid, because they share children.
- **Repeated nested CV.** Running C-simple 10x5 with a Nadeau-Bengio-corrected or Bates interval is the one item here that needs compute (1-2 CPU days). Naive CV intervals miscover because folds are correlated ([Bates, Hastie & Tibshirani, arXiv 2104.00673](https://arxiv.org/abs/2104.00673)).

**The protocol audit** re-scores C-simple under published shortcuts, in the style of Saeb et al. Their review found 28 of 62 repeated-measures diagnosis papers using record-wise splits ([PMC5441397](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5441397/); [PMC6789029](https://pmc.ncbi.nlm.nih.gov/articles/PMC6789029)). Kapoor and Narayanan's fix-one-leak-at-a-time presentation is the template ([PMC10499856](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856)). The arms are:

- S1: ignore *Additional ID*.
- S2: recording-level split.
- S3: segment-level split.
- S4: fold-tuned selection.
- S5: oracle murmur-location filtering.
- S6: accuracy, or murmur-only cohorts, instead of macro recall with Normal.

S4 is already measured (+0.04-0.07 real, +0.044 null). The others are cheap C-simple reruns on cached features. Null-label versions of S2-S4 separate pure leakage from signal.

| Analysis | Status | Input | Effort | What it adds |
|---|---|---|---|---|
| Murmur-only co-primary; detection vs characterization-given-detection; quality accuracy given a detected murmur (Wu's terms) | Partly done (murmur_views.csv) | Saved predictions | Hours | Names the weakness; comparability with Wu |
| Per-class Wilson intervals; Mid merge/drop sensitivity | New | Saved predictions | Hours | Honest rare-class uncertainty (n = 12 → ±0.28) |
| Recalibration (prior correction + cross-fitted temperature; Dirichlet as sensitivity) | New | Saved OOF | Hours | Risks vs decisions separated |
| Cross-conformal sets (LAC, APS, RAPS, PAS; marginal, clustered, Interp-Q) | New | Saved OOF | Hours | Which children are characterizable; quantified data limit |
| Selective classification (AURC + AUGRC, selective macro recall, per-class retention) | New | Saved OOF | Hours | Abstention trade-off by class |
| Label ceiling (four κ comparisons + simulation) | New (label κ exists) | Saved predictions, 140 children | Hours | Headroom vs annotator consistency |
| Bayesian correlated t-test on the D46 contrast | New | 20 saved fold differences | Hours | Posterior mass in ROPE |
| Specification curve + mixed model / fANOVA | New | candidates_outer.csv, null grids | Half a day | Which choices matter; joint inference vs nulls |
| cleanlab flags (report only) | New | Saved OOF | Hours | Suspect labels, especially in rare classes |
| Protocol audit S4 | Measured | Existing | Writing only | Winner's-curse inflation |
| Protocol audit S1-S3, S5-S6 | New | C-simple reruns | 1-2 days CPU | Inflation per shortcut |
| Repeated nested CV (10x5) | New | C-simple reruns | 1-2 CPU days | Refitting variance |

## A four-cell Round 2 with two confirmatory contrasts

Round 2 should be pre-declared in a decisions entry and committed before any run. It should use the same four partitions, outer folds and seeds as D46. **No Round 2 cell is chosen by its outer score.** Every cell is reported, so no winner's-curse selection happens across cells. What remains is multiplicity, which the confirmatory family handles. One prerequisite comes first: `code/model_c_simple/model_c_simple.py` shows uncommitted edits in git status, so the reference model must be locked (committed with a decision entry, or reverted) before Round 2 depends on it.

**(a) The cells.** The reference must hold detection fixed. If the D46 C-simple reference ran without a gate, the fair comparator is C-simple with the identical hard gate and τ1.5. That configuration is the grid's most-chosen Tier-2 setting, and it can be computed from the saved cells without refitting.

| Cell | Definition | New or tested | Role |
|---|---|---|---|
| **R0** | C-simple features and menu; hard gate (P(murmur) ≥ 0.5) with τ1.5; heads trained on all children | Tested components (computable from saved cells) | Reference |
| **R1** | Same presence model and gate; timing/shape/pitch/quality heads trained **on murmur children only**; fixed menu {ANOVA-k → L2-LR, shrinkage LDA on PCA}; inner CV by conditional macro recall over three repeats; class weights; most-regularised tie-break | **New** | Confirmatory C1 |
| **R2** | R1 with the physics block added to the murmur-only heads only (presence model and gate unchanged): MDS (about 30 per spot + loudest-spot copy, +6 dB thresholds fixed), two-resolution systolic spectrum, diastolic-floor view | **New** | Confirmatory C2 |
| **R3** | R1's hurdle, with the head replaced by **TabICLv2** (defaults, fixed seed) on ≤100 features (loudest-spot MDS + pitch summary, or PCA-64 fitted in fold) | **New** | Exploratory |
| **T** | Joint timing x shape and pitch x grade decoding on R0 and R1 probabilities; λ ∈ {0, 0.5, 1} chosen on inner OOF | **New** (post hoc, no refit) | Exploratory |

The confirmatory family has exactly two contrasts. **C1 = R1 − R0** asks whether a murmur-only head beats the all-children head with detection held fixed. **C2 = R2 − R1** asks whether physics descriptors add to the murmur-only head. The primary scale for both is **murmur-only mean macro recall over the four tasks**. Because R0, R1 and R2 share one presence model and gate, Normal recall is identical across them, so for both contrasts this is an equivalent test to the main score, which moves by about 0.73 times as much. The main score is still co-reported.

The decision rule extends D46 with a Bonferroni split over the two contrasts:

- **Better**: the lower bound of the two-sided 97.5% child-bootstrap interval is above zero on all four partitions.
- **Equivalent**: the 90% interval lies inside ±0.04 murmur-only, about ±0.03 main score, on all four.
- **Harm**: the upper bound for any single task's murmur-only change is below zero on at least two partitions.
- **Inconclusive**: anything else.

Each contrast also gets the Bayesian correlated t-test on its 20 fold differences, with ROPE ±0.04, as a declared descriptive summary rather than the decision. One prediction should be written down before running, because it is the honest prior: with plausible effects of 0 to +0.06 murmur-only against an MDD of roughly 0.055-0.08, **both contrasts will most likely be Inconclusive**. The interpretable outputs are then direction across partitions, per-class Wilson intervals (especially Mid, Diamond, Plateau and Blowing), and the posterior mass above the ROPE.

If a single deployable model must come out of Round 2, the choice should follow a fixed sequence declared in advance. Take R2 if C2 is Better. Otherwise take R1 if C1 is Better. Otherwise keep C-simple. Selection by that rule adds no optimism beyond the tests themselves. Everything else is exploratory, labelled as such, and never used to pick a model: R3, T, per-task and per-class deltas, the R2 − R0 comparison, and any factorial reading.

**(b) Analyses that need only saved out-of-fold predictions.** Run these first, on the existing grid, and then rerun them on Round 2's outputs:

- the murmur-only and detection split;
- Wilson intervals;
- recalibration;
- cross-conformal sets;
- selective classification;
- the label ceiling;
- cleanlab flags;
- the Bayesian correlated t-test on the D46 contrast;
- the specification curve with variance attribution;
- the S4 arm of the protocol audit.

Joint decoding (T) also belongs here, because the inner OOF arrays make it a nested analysis without refitting. Together these are roughly three to four days of coding and no meaningful compute.

**(c) Order of work, dependencies, effort and what to drop.**

| Step | Work | Depends on | Effort (estimate) |
|---|---|---|---|
| 0 | Lock `model_c_simple.py`; confirm npz layout for all partitions; write and commit the Round 2 declaration (cells, contrasts, rule, prediction) | — | Half a day |
| 1 | Saved-OOF analyses from (b) on the existing grid, including the Bayesian t-test on the D46 contrast and T on R0 | Step 0 | 3-4 days coding, minutes CPU |
| 2 | Compute R0 from saved cells; write the hurdle combiner; run R1 on four partitions | Step 0 | 1 day coding, about 1-2 h CPU |
| 3 | Implement and unit-test the physics block (MDS, two-resolution spectrum, diastolic floor); cache it; run R2 | Step 2 | 2 days coding, minutes to extract, about 1-2 h CPU |
| 4 | TabICLv2 install check against numpy 2.5.5 and torch CPU; one-fold timing smoke test; run R3 (TabPFN v2 only if TabICL fails) | Steps 2-3 | Half a day plus 1-3 h CPU |
| 5 | Run T on R1; apply the (b) toolkit to R0-R3; score C1/C2 under the rule | Steps 1-4 | 1 day |
| 6 | Compute-heavy rigour: repeated nested CV 10x5 of C-simple and of the Round 2 pick; 20-100 C-simple permutation nulls; protocol audit S1-S3, S5-S6; leave-one-campaign-out and age-group-out | Step 0 (independent of Round 2) | 2-4 overnight CPU runs |
| 7 | Round 3, only if Round 2 shows a consistent direction on ≥3 partitions: location-masked per-spot targets; BLR as an explainable head; QUANT in place of MDS; StaPLR stacking with cross-task OOF; bagged L2-LR; grade spread x loudness (explanatory) | Step 5 | 1-2 days each |

Drop the following outright:

- **Run in the grid and never chosen:** P9/H11 band layouts, percentile pooling, feature-input denoising, Wiener and fixed-window segmenters, symmetric and per-spot fusion, nearest shrunken centroids, balanced bagging. (Shrinkage LDA was run and never chosen as a full-cohort classifier; it stays in R1 only as a murmur-only head.)
- **Cut for budget, still untested (Round 3 candidates):** scattering, catch22, envelope FPCA, 12/4-bin phase grids, trimmed-mean pooling, audibility-weighted spots, ridge, LightGBM, SMOTE, MIL.
- **Redundant transforms:** wavelet packets, delta and per-child normalisation (linear transforms of existing features) and harmonicity (one Musical child).
- **Weak or blocked encoders:** frozen BEATs, OPERA-CT, HeAR, YAMNet/VGGish, codec latents and wav2vec2; M2D and Audio-MAE (licence); MiniRocket while the numpy conflict stands.
- **Out of scope for compute or labels:** any transformer fine-tuning or continued pretraining, mean-teacher SSL, attention-MIL, horseshoe MCMC and the full label powerset.
- **Extra selection freedom for no expected gain:** confusion-cost tuning and block-weight MKL.
- **Licence-login models:** TabPFN 2.5/3.x, unless the student accepts that licence.

A CLAP control and the Elola-style SepConv comparator stay optional, as declared comparators rather than candidates.

## Conclusion

The literature sweep changes the question from "which method might beat C-simple?" to "which method attacks wrong-type errors, and can we measure it?" None of the more than 30 candidates reviewed has attribute-level evidence on CirCor. Their plausible effects mostly sit below what 568 children can detect, and the one class where gains would be clinically meaningful, Mid-systolic, moves the main score by 0.005 per child. Under those conditions, more breadth buys optimism, not knowledge. A two-contrast round that holds detection fixed, scores on the murmur-only scale, and states its likely Inconclusive outcome in advance is the design a reviewer can trust. The hurdle is the cleanest test of a specific mechanism the code review exposed: Normal-dominated heads deciding subtypes.

The analyses on saved predictions are where the project can say something no published CirCor paper can. It can show how large the prediction sets must be for 12-child classes, how close the model sits to the annotator's own test-retest agreement, and how many points each common protocol shortcut adds. They cost hours, not days, and the grid has already produced their inputs. They also suit the course rule that the student must understand every method: prior correction, conformal quantiles, a co-occurrence prior and a two-stage hurdle can each be derived on one page. That clarity is part of what makes the work research grade.
