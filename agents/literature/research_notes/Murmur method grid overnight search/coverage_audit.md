# Coverage audit of the overnight murmur-grid research notes: missing method families, factor interactions, verification of flagged claims, and run pitfalls

Written 2026-12-04 as an independent second audit of the four notes in this folder (`front_end_segmentation_augmentation.md`, `classifiers_imbalance_multitask.md`, `search_design_selection_bias_isef.md`, `recent_work_data_reruns.md`) against `REPORT.md`. It lists only additions, corrections and verifications. Marks used:
- **[fetched]**: primary page or full text opened this session (some through a summarising fetch tool, so the wording is paraphrased).
- **[abstract]**: only the abstract or landing page was read.
- **[search summary]**: claim from a search-engine summary; full text not read.
- **[inference]**: my own reasoning, not taken from a source.
- **[unverified]**: no source opened this session.

---

## Q1. Which plausible CPU-feasible method families are absent from the notes?

### Takeaway
Ten of the twelve candidate families are absent from all four notes. Only two have direct heart-sound evidence. Multiple-instance learning (MIL) has a peer-reviewed CirCor result (W.acc 0.714 on the hidden test). MiniRocket has one CirCor paper, and that paper is leaky. The strongest cheap additions for a linear, variance-limited pipeline are: MIL-style pooling of per-beat linear scores, MiniRocket or MultiRocket on per-beat envelopes plus a ridge classifier, catch22 per state, a nearest-class-mean classifier in PLS or LDA space, and distilling M's out-of-fold probabilities into a linear model. Conformal or selective prediction does not fit the primary metric (UMS needs a label for every child), so it belongs only as a secondary, descriptive analysis.

### Cited Findings
**Coverage check against the four notes** (my reading of the notes):

| Candidate family | Covered in notes? |
|---|---|
| MIL over beats or spots | No. Q3 of the front-end note lists decision-level spot fusion (mean, max, "any present", LR stacker), but not MIL. |
| Per-spot models with learned fusion weights | Partly: "learned stacker (LR on the 4 spot probabilities)" (front-end Q3) and group lasso (classifiers Q1). Instance-level learned weights are absent. |
| Prototype or metric learning | Partly: nearest shrunken centroids in raw space (classifiers Q1). Nearest class mean in a *learned* space (PLS, LDA, NCA) is absent. |
| ROCKET / MiniRocket / MultiRocket | Only as a leakage warning (Valaee & Shirani, front-end Q5). Never proposed as a factor level. |
| HIVE-COTE / catch22 / tsfresh | Absent. |
| Functional data analysis of the systolic envelope | Absent. |
| DTW templates | Absent. |
| Conformal or selective prediction | Absent. |
| Label smoothing or soft labels from multi-spot audibility | Absent. Audibility appears only as an auxiliary head (D30) or a spot weight (recent-work note §3). |
| Co-training across spots | Absent. |
| Knowledge distillation from M into a linear model | Absent. The classifiers note mentions only a C-simple + M probability ensemble (Q4). |

**Evidence per family:**
- **MIL on CirCor (PLOS Digital Health 2024, TU Darmstadt KIS\*MED).** Each PCG is a bag of segments, trained with one weak label per recording. Stage 1 predicts murmur presence per recording and localises murmurs in time. Stage 2 combines spots with handcrafted and demographic features. Hidden-test W.acc 0.714, outcome cost 13,612. The authors call it the first MIL use for PCG. A related CinC 2022 entry found that a model can find the relevant segments "without the need for prior segmentation". — [PMC10950224](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10950224/); [CinC 2022 paper 138](https://www.physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-138.pdf) [search summary]
- **MiniRocket on PCG.** The only PCG/CirCor MiniRocket paper found is Valaee & Shirani (Diagnostics 2025): Mel spectrogram, then a pretrained ViT, then MiniRocket, with three-way output. The front-end note already flags it as leaky (augmented copies in the test set). No clean MiniRocket PCG benchmark was found. — [PMC12523318](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12523318/) [search summary]
- **MiniRocket facts.** Accuracy is "essentially the same" as ROCKET, up to 75× faster, and it trains and tests on all 109 UCR datasets in under 10 minutes. It is nearly deterministic by default. — [arXiv 2012.08791](https://arxiv.org/abs/2012.08791) [abstract]
- **aeon MiniRocket transformer.** Default `n_kernels` = 10,000, rounded down to a multiple of 84. `max_dilations_per_kernel` = 32. Multivariate input is supported; **unequal-length input is not**, so beats must be resampled to a fixed length first (for example, time-normalised systole). — [aeon MiniRocket docs](https://www.aeon-toolkit.org/en/stable/api_reference/auto_generated/aeon.transformations.collection.convolution_based.MiniRocket.html) [fetched]. The often-quoted output of 9,996 features was not shown on the page [unverified].
- **State of the art in time-series classification.** Hydra+MultiROCKET and HIVE-COTE v2 are significantly better than other approaches on UCR and 30 new datasets. — [Bake off redux, arXiv 2304.13029](https://arxiv.org/abs/2304.13029) [abstract]. HIVE-COTE v2 is an ensemble of several heavy components; its CPU cost at 598 children × 4 spots × 5 tasks × nested CV was not found [gap].
- **aeon classifier families available.** Convolution: Rocket, MiniRocket, MultiRocket, Hydra, MultiRocketHydra, Arsenal. Feature-based: Catch22Classifier, TSFreshClassifier, FreshPRINCE, Signature, Summary. Interval: DrCIF, QUANT, RSTSF. Distance-based: KNeighborsTimeSeriesClassifier, ElasticEnsemble, ProximityForest. Hybrid: HIVECOTEV2. Shapelet: RDST and others. Also an `OrdinalTDE` ordinal classifier and `RotationForestClassifier` (in `aeon.classification.sklearn`, a tabular "vector classifier"). That last point **resolves the classifiers note's gap**: rotation forest is in aeon. — [aeon classification API](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) [fetched]
- **catch22.** 22 features chosen from a 4,791-feature hctsa pool over 93 UCR/UEA problems. Mean class-balanced accuracy 71.7% vs 77.2% for the full pool, at about 1,000× less compute. The features ignore location and spread unless mean and SD are added ("catch24"). **Licence: GPL-3.0 or later**, which matters if project code is shared under a permissive licence. — [Lubba et al., arXiv 1901.10200](https://arxiv.org/abs/1901.10200v2); [catch22 GitHub](https://github.com/chlubba/catch22) [search summary]
- **Conformal prediction with rare classes.** Class-conditional (Mondrian) conformal gives per-class coverage, but splitting leaves very few calibration points per class, which makes per-class quantiles unstable. Clustered conformal pools classes with similar score distributions to fix this. Marginal conformal tends to over-cover the majority class and under-cover the minority class. — [Ding, Angelopoulos et al., arXiv 2306.09335](https://arxiv.org/pdf/2306.09335); [RC3P, arXiv 2406.06818](https://arxiv.org/pdf/2406.06818) [search summary]
- **No source was opened this session** for FDA (scikit-fda), DTW-template classifiers on PCG, label smoothing, co-training or distillation in PCG. These are listed below as inferences only.

### Inferences
Candidate factor levels, with my estimated priority for this project (all [inference]; CPU estimates are rough, for about 3,100 recordings):

| Family | Concrete level | Why it might help here | Risk / cost |
|---|---|---|---|
| **MIL, linear** | Instance = beat (or 4 spots × beats). Fit L2-LR on per-beat features with the bag label, then pool instance scores by mean, max, top-k mean or log-sum-exp (a soft max, temperature r ∈ {1, 5}), then calibrate. Alternatively mi-SVM-style iterative relabelling. | Grading and quality may be decided by the loudest beats, and location by the loudest spot. The current median + IQR pooling discards that. The CirCor MIL paper shows the framing works for presence. | Cheap: per-beat features already exist, so this is about 30–60× more rows for an LR. Bag-label noise is large for murmur-absent beats in murmur children; top-k pooling tempers it. |
| **Learned spot weights (instance attention, linear)** | Per-spot logits from a shared linear model plus softmax spot weights from a second linear "audibility" model trained on *Murmur locations* (training folds only). | This is the linear analogue of M's gated attention, which helped grading (M 0.800 vs M-mean 0.730). | Moderate. Needs a small custom fit (two-stage, cross-fitted) or a tiny PyTorch model. |
| **MiniRocket / MultiRocket on envelopes** | Per spot: resample each systole (or full beat) envelope in 2–4 bands to a fixed length (for example 128), apply MiniRocket, average over beats, then RidgeClassifierCV or L2-LR. | A random-kernel transform plus a linear model fits the "variance-limited, linear wins" pattern. It captures shape (crescendo/decrescendo) without hand-chosen bins. | Feature count about 10k per spot × 4 spots ≫ n, so it needs strong ridge (the standard MiniRocket recipe). Transform cost is probably minutes [unverified]. No clean PCG evidence. |
| **catch22 per state** | 22 (or 24) features × 4 states × bands → beat median | Cheap, interpretable dynamic features (autocorrelation, successive differences) that are missing from band energy | GPL-3 licence. About 7% below the full hctsa pool on UCR. |
| **tsfresh / FreshPRINCE** | tsfresh "efficient" settings per state, then rotation forest or L2-LR | Broad automatic feature set | Hundreds of features per series, which adds to p ≫ n. Slow (probably hours) [unverified]. Low priority. |
| **HIVE-COTE 2** | — | Top accuracy on UCR | Ensemble of heavy components inside nested CV × 5 tasks: probably infeasible overnight on this laptop [inference]. Skip. |
| **Nearest class mean in a learned space** | PLS-k or LDA projection fitted on the training fold, then nearest class mean (Euclidean or cosine). Optionally `NeighborhoodComponentsAnalysis` (scikit-learn) → nearest centroid. | Prototype classifiers have very few parameters, good for classes of 9–40. LDA with equal priors is already close to this, so expect near-duplicates of PCA→LDA. | Cheap. NCA on 3,340 features is slow; run it after PCA-50. |
| **FDA of the systolic envelope** | Smooth each beat's systolic envelope with B-splines (10–20 bases), take FPCA scores (k ≈ 5–10) per spot and band, then LR | A compact, shape-aware representation of crescendo, decrescendo, plateau and diamond (CirCor's shape classes) | Cheap. scikit-fda licence and maintenance unverified. |
| **DTW templates** | Per class, a DBA-averaged template of the systolic envelope. Feature = DTW distance to each class template (k classes × spots), then LR. Alternatively 1-NN DTW. | Directly targets shape | 1-NN DTW is a weak baseline in the TSC literature. Template distance features are cheap. With a fixed time normalisation, DTW mostly re-aligns S1/S2 jitter. |
| **Distillation M → linear** | Train C-simple (or ridge) on M's out-of-fold soft probabilities as targets (soft-label CE, or regression on logits) mixed with hard labels at weight α ∈ {0.3, 0.5, 0.7} | Soft targets carry class-similarity information and lower variance, which is the project's bottleneck. M is strongest exactly where C is weakest (grading, location). | M's probabilities must be out-of-fold *with respect to the outer split*, meaning M was retrained inside each outer training fold. Otherwise this leaks. Saved per-fold M outputs would need to come from the same folds. |
| **Soft labels from multi-spot audibility** | For attributes, weight each child's loss or targets by the number of spots where the murmur is heard (more spots means a more confident label). Or use label smoothing ε ∈ {0.05, 0.1} toward the "Normal"/neighbouring class. | CirCor annotates attributes at the most-audible spot only. Murmurs heard at one spot are plausibly noisier. | Most scikit-learn linear models take `sample_weight`, not soft targets. Soft targets need a custom LR or a duplicated-rows trick. |
| **Co-training across spots** | Two views (for example AV+PV vs TV+MV) label unlabelled CirCor children for each other | Uses unlabelled CirCor non-cohort audio | Views are not conditionally independent (same heart), and attribute labels for unlabelled children are unknown. Low priority. |
| **Conformal / selective prediction** | Report risk-coverage curves (macro recall vs fraction of children answered, abstaining on low max-probability) and class-conditional conformal set sizes, as secondary descriptive outputs | Clinically relevant ("refer if unsure"). Matches CirCor's Unknown concept. | Not a grid factor for UMS, because abstention changes the metric. Class-conditional coverage at α = 0.1 needs about 9+ calibration children per class, so Mid timing (n = 12 in total) is at the edge. Use clustered or pooled calibration. |
| **Cheap kernel approximations** | `Nystroem` or `RBFSampler` (random Fourier features) → L2-LR | Tests whether mild non-linearity helps without RBF-SVM cost | RBF SVM lost (0.561), so expect a loss too. One level at most. |
| **Joint label-powerset over attributes** | For murmur children, predict a combined (timing, shape) or (pitch, quality) class, then marginalise | Attribute pairs are strongly linked clinically | Combined classes become very sparse at n ≈ 170 murmur children. Low priority. |

### Gaps
- No clean (patient-grouped, no test-set augmentation) MiniRocket, MultiRocket, catch22, FDA or DTW result on CirCor or PhysioNet 2016 was found.
- No PCG paper on distillation into linear models, co-training across auscultation sites, or label smoothing from multi-site audibility was found.
- CPU runtimes for MiniRocket and catch22 on about 3,100 × 4-band beat-envelope sets were not measured. None of kymatio, aeon, sktime or tabpfn is installed in the default `python` (3.15.2) on this machine, and that interpreter also lacks scikit-learn, so no timing could be run (see Q4).

---

## Q2. Which factor interactions are likely to matter and should be crossed rather than tested one at a time?

### Takeaway
The project's own results already show two strong interactions: feature family × classifier, and segmentation × feature family. The literature adds a third, resampler × classifier: SMOTE changes almost nothing for diagonal LDA, harms diagonal QDA, and helps k-NN only after variable selection. These pairs should be crossed in full. Other likely interactions are imbalance correction × probability calibration (double counting of priors), aggregation × task (location needs spot identity, grading needs extremes), and dimension reduction × classifier (NSC and L1 already select features).

### Cited Findings
- **Feature × classifier (project).** The same 60 pipelines score 0.635 on cycle features but 0.555 on AST features (C-ast). M's attention network on AST scores 0.590. So the classifier ranking reverses with the feature set. — `REPORT.md` §3, D36 (local)
- **Segmentation × feature family (project).** Automatic segmentation cost C 0.102 (shape −0.154, pitch −0.140) but cost M only 0.002. After D42's trained finder, C-simple lost nothing. — `REPORT.md` §3 and D42 (local)
- **Resampler × classifier (Blagus & Lusa 2013)**, two-class, high-dimensional, classifiers CART, k-NN, DLDA, DQDA, RF, SVM, PAM, L1-PLR and L2-PLR:
  - SMOTE "does not change the expected value" of the minority class, so DLDA is largely unaffected.
  - DQDA is harmed because SMOTE underestimates class-specific variances; the authors say SMOTE "should therefore not be used" with such classifiers.
  - Without variable selection, k-NN is pushed toward the minority class. On one gene dataset, 5-NN overall accuracy fell from 0.874 to 0.249 because synthetic points become the nearest neighbours of test points.
  - For PAM (= nearest shrunken centroids), SMOTE reduced bias only with prior variable selection, because SMOTE disables PAM's built-in imbalance correction.
  - For penalised LR and SVM, undersampling and cut-off adjustment beat SMOTE.
  - Selection before or after SMOTE made no significant difference in simulations. t-test p-values on SMOTE-augmented data are underestimated.

  — [Blagus & Lusa, BMC Bioinformatics 14:106, full text via Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC3648438/fullTextXML) [fetched]
- **Variance sources interact with comparisons.** Data sampling, parameter initialisation and hyperparameter choice all "impact markedly" benchmark results. Randomising more sources of variation brings an estimator closer to the ideal at 51× lower compute cost. — [Bouthillier et al., arXiv 2103.03098](https://arxiv.org/abs/2103.03098) [abstract]

### Inferences
Pairs to cross in full, rather than vary one at a time (all [inference] unless noted):

| Interaction | Why it should be crossed | Minimal crossed design |
|---|---|---|
| **Feature family × classifier family** | Shown in the project (C-ast vs C-cycle). New feature sets (MiniRocket, catch22, FPCA) have very different dimensionality, so the best penalty or family will differ. | Every new feature set × {L2-LR, PLS-DA→LR, shrinkage LDA, ridge}. Never test a new feature set with the current winner only. |
| **Segmenter × feature family** | Shown in the project. Shape and pitch features depend on boundaries; MIL and MiniRocket-on-beats depend on beat boundaries even more. | {expert, D42 finder, one untrained segmenter} × {phase-binned, MIL, MiniRocket}. Report the expert level as an oracle. |
| **Resampler × classifier** | Blagus & Lusa: SMOTE does nothing for LDA-type rules, harms QDA-type rules, and is unpredictable for k-NN and NSC. | Drop SMOTE × {LDA, DLDA, GaussianNB, regularised QDA, NSC} cells as wasted or harmful. This **corrects** the classifiers note's "SMOTE after PCA" suggestion: the favourable setting in Blagus & Lusa was k-NN after *variable selection*, not after PCA, and SMOTE leaves class means (and therefore LDA) essentially unchanged. |
| **Class weighting × logit adjustment × LDA priors** | All three shift the same per-class offset. Balanced weights ≈ τ = 1, and LDA with equal priors ≈ τ = 1 (the classifiers note says this). | Cross them, but parameterise as a single "total τ" to avoid double-counting cells that differ only nominally. |
| **Aggregation × task** | Location needs spot identity (concatenation). Grading may need extremes (max, top-k, percentiles). Shape and timing need beat-typical values (median). | Per-task aggregation as a factor; let the inner loop choose per task. |
| **Dimension reduction × classifier** | NSC, L1-LR and PLS already reduce dimension internally. Stacking an ANOVA-k filter in front changes them very differently than it changes L2-LR or LDA. | Filter k ∈ {none, 200, 800} × {L2-LR, LDA, NSC}. Skip filter × PLS. |
| **Scaling × classifier** | NSC and PLS depend on per-feature scale. Trees do not. A RobustScaler vs StandardScaler choice matters only for the former. | Cross the scaler with the scale-sensitive families only. |
| **Spot pooling × location task** | Symmetric pooling (min/max/mean across spots) removes the information needed for most-audible location. | Cross; never use symmetric pooling for the location head. |
| **Seed × configuration** (for random transforms: MiniRocket, bagging, random features) | A random transform's score varies by seed. Comparing configurations on one seed confounds the configuration with seed luck. | Use common random numbers (the same seeds across configurations) and at least 3 seeds for random transforms; average within a fold before selection. |

- **Design implication:** fractional designs of resolution III or IV confound exactly these two-factor interactions. Keep the pairs above in the full-factorial block. Screen only the remaining "nuisance" factors fractionally.

### Gaps
- No PCG paper quantifies any of these interactions, other than the project's own D36/D42 evidence. Blagus & Lusa is microarray, two-class.

---

## Q3. Verification of the most decision-relevant "unverified" claims in the notes

### Takeaway
- **Varma & Simon:** now verified with numbers. With 40 samples and 6,000 null features, choosing the tuning parameter by CV on the same data under-estimated a true 50% error by 12.2 points (shrunken centroids) and 8.3 points (SVM). Nested CV gave 54.2%, slightly pessimistic.
- **TabPFN:** v2 limits (500 features, 10 classes, Apache-2.0-plus-attribution weights), the browser login or token, and the 1,000-sample CPU cap for older versions are all verified. **New, decision-relevant: the package's default checkpoint is now v3.5 (non-commercial), so v2 must be pinned explicitly.**
- **Kymatio:** BSD-3 is verified. No published CPU timing exists.
- **MiniRocket:** there is no clean PCG evidence.
- **Blagus & Lusa:** confirmed, with detail that narrows how SMOTE should appear in the grid (Q2).

### Cited Findings
**Varma & Simon (2006), BMC Bioinformatics 7:91** — [full text via Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1397873/fullTextXML) [fetched; numbers read through a summarising tool, worth one manual check before quoting on a poster]
- Null design: at least 1,000 simulated datasets, each with 40 samples (20 per class) and 6,000 features, none differentially expressed. True error was estimated on 20,000 independent test samples, so the true error is 50%.

| Classifier, tuned by CV on the same data | Mean CV estimate | Mean bias | Datasets with estimate < 30% | Datasets with bias > 20 pts |
|---|---|---|---|---|
| Shrunken centroids (10-fold CV) | 37.8% | −12.2 pts | 18.5% | 22.2% |
| SVM (LOOCV) | 41.7% | −8.3 pts | 22.2% (abstract says 38%; unreconciled in the paper) | 25.3% |

- Nested CV, shrunken centroids, null data: 54.2% vs a true 50.0%, slightly pessimistic.
- Nested CV, SVM, non-null data: 35.3% vs a true 32.0%.
- **Correction or caveat for the search-design note:** that note gives "no numbers". These are the numbers. Note also that the abstract and Table 1 disagree (38% vs 22.2%).

**TabPFN** — [PriorLabs/TabPFN README](https://github.com/PriorLabs/TabPFN) [fetched]; [Prior Labs models page](https://docs.priorlabs.ai/models) [fetched]
- CPU: "On CPU, only moderate datasets are feasible." TabPFN-3/3.5 allow up to 5,000 samples on CPU and older versions up to 1,000. The cap can be overridden with `TABPFN_ALLOW_CPU_LARGE_DATASET`, with a warning that it may be slow. n ≈ 470 training children per outer fold is under the 1,000 cap.
- Limits: v2 allows 10,000 rows, **500 features** and 10 classes. v2.5 and v2.6 allow 2,000 features. v3 allows 2,000 features and 160 classes. v3.5 allows 20,000 features (6,000 recommended). Row and feature limits trade off against each other.
- Licences: v2 weights use the Prior Labs License (Apache 2.0 plus an attribution requirement). v2.5, v2.6, v3 and v3.5 weights are non-commercial. Code is Apache-2.0 throughout.
- Login: on first use, a browser opens to log in and accept the licence, which unlocks the weight download. Headless runs use `TABPFN_TOKEN`, and `TABPFN_NO_BROWSER` disables the browser. **The user must do the login and licence acceptance personally.**
- **New:** the default checkpoint is **v3.5**. Select v2 with `TabPFNClassifier.create_default_for_version(ModelVersion.V2)` (the README shows the regressor form) or `TABPFN_MODEL_VERSION=v2`. A weights file named without a version identifier is read as TabPFN-2. Without pinning, an overnight run would silently use non-commercial v3.5 weights and a different feature limit, so results would not match the note's "v2 on PCA ≤ 500" plan.
- No CPU runtime figures for any version are published on either page. TabPFN CPU time at n ≈ 470, k ≤ 500 remains **unverified**.

**Kymatio** — [Andreux et al., JMLR 21 (2020), PDF](https://jmlr.csail.mit.edu/papers/volume21/19-047/19-047.pdf) [fetched]
- Licence: "free and open-source software with a 3-clause BSD license". This verifies the front-end note's BSD-3 entry.
- The paper restricts itself to second-order scattering and downsamples intermediate results. The NumPy and scikit-learn frontends are CPU-only and slower. The paper gives speed only as GPU vs CPU and versus MATLAB (about 10× in 1D, per the README summary) and no CPU timing table. — [kymatio GitHub](https://github.com/kymatio/kymatio) [search summary]
- The front-end note's estimate ("tens of minutes to 1–2 h for J = 8, Q = 8 on 17 h of 4 kHz audio") therefore stays **unverified**. Kymatio is not installed locally, so it could not be timed.

**MiniRocket on PCG**
- The only CirCor MiniRocket study (Valaee & Shirani 2025) uses MiniRocket after a pretrained ViT on Mel spectrograms and has test-set augmentation leakage. — [PMC12523318](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12523318/) [search summary]; leakage detail in the front-end note.
- Conclusion: no valid PCG evidence for or against MiniRocket. General TSC evidence is strong (UCR; [arXiv 2012.08791](https://arxiv.org/abs/2012.08791), [arXiv 2304.13029](https://arxiv.org/abs/2304.13029)).

**Blagus & Lusa (2013)** — [full text via Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC3648438/fullTextXML) [fetched; first 100k of 132k characters read]
- The classifiers note's summary is correct in direction: SMOTE is generally less effective than undersampling in high dimensions and introduces correlation between samples. The detail that matters for the grid is in Q2: DLDA is unaffected, DQDA is harmed, PAM is helped only after selection, and k-NN is biased toward the minority without selection.
- The study is **two-class only**. The project's tasks are 3–5-class [inference: transfer is plausible but unverified].

**Rotation forest in aeon (classifiers note gap)**: confirmed as `RotationForestClassifier` in `aeon.classification.sklearn`. — [aeon API](https://www.aeon-toolkit.org/en/stable/api_reference/classification.html) [fetched]

### Inferences
- **Varma & Simon calibrates the search-design note's Rule S3.** With only 2 tuned families and 40 samples, the bias was 8–12 points. The project has about 120 test children per outer fold and K up to thousands of configurations, so the non-nested "best configuration" score could plausibly exceed the nested estimate by several points. This supports making the nested-vs-non-nested gap a headline figure, and is consistent with S3's estimate of about 0.045 at K = 100.
- **TabPFN slot:** pin v2, cap at PCA ≤ 500 (or ≤ 200 for speed), and budget it as "heavy, unknown". Measure one inner fit before scheduling the rest. Any TabPFN result produced with v2.5 or later weights is non-commercial. That is fine for ISEF, but it should be disclosed.

### Gaps
- No primary source gives TabPFN, kymatio or MiniRocket CPU timings for this data size.
- The Varma & Simon abstract-vs-table discrepancy (38% vs 22.2%) is in the source itself and was not resolved.

---

## Q4. Pitfalls in running thousands of nested-CV configurations on 598 children that the notes miss

### Takeaway
The search-design note covers selection bias, nesting, pre-registration and job IDs well. It misses several mechanical pitfalls:
- **Silent tie-breaking by grid order:** scikit-learn picks the *first* tied candidate, and coarse macro-recall values on small inner folds make ties common.
- **Leakage through cached data-dependent steps:** segmenter, scaler, PCA, and any distillation targets.
- **Grouping errors:** the 568 distinct children vs 598 patients, and the partial-spot additions.
- **Silent convergence failures and the NaN-ranking rules.**
- **Seed policy:** common random numbers vs independent seeds.
- **Selection from a single inner-CV run:** Krstajic et al. list this explicitly as a pitfall.
- **Second-order snooping across grid rounds.**
- **Environment mismatch:** the default `python` here lacks scikit-learn.

### Cited Findings
- **Tie-breaking in scikit-learn's search.** `best_index_ = results["rank_test_score"].argmin()`. Ranks use `rankdata(-means, method="min")`, so tied candidates share a rank and `argmin` returns the **earliest candidate in `cv_results_` order**. Candidates whose mean is NaN (failed fits) are set below the worst score and rank last. If *every* candidate fails, all get rank 1 and the first is chosen silently. — [scikit-learn `_search.py` source](https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/sklearn/model_selection/_search.py) [fetched]
- **Krstajic et al. (2014)** list as pitfalls: selecting variables outside CV, choosing a model from a **single** CV run, and reporting a single nested-CV error. They recommend repeated grid-search CV for selection and repeated nested CV for assessment (50 repeats in their QSAR examples). — [J Cheminform 6:10, PMC3994246](https://pmc.ncbi.nlm.nih.gov/articles/PMC3994246) [search summary]
- **Leakage is widespread.** Leakage errors were found in 17 fields and 329 papers, with a taxonomy of 8 types. In civil-war prediction, the claimed superiority of complex ML over logistic regression vanished once leakage was fixed. — [Kapoor & Narayanan, arXiv 2207.07048](https://arxiv.org/abs/2207.07048) [abstract]
- **Variance sources** (data sampling, initialisation, hyperparameter choice) "impact markedly" benchmark results. — [Bouthillier et al., arXiv 2103.03098](https://arxiv.org/abs/2103.03098) [abstract]
- **Project facts.** 598 patients = 568 distinct children, with grouping by child (`REPORT.md` §1). D42's trained finder learns from "the experts' marks of *other* children" (`REPORT.md`). The recent-work note says 140 children were recorded in both campaigns (linked by *Additional ID*). D44 added 344 partial-spot children to training folds. — local files
- **Environment.** The default `python` on PATH here is 3.15.2 with no scikit-learn, kymatio, aeon or tabpfn installed (checked this session). The classifiers note assumes Python 3.12. — local check [fetched]

### Inferences
Additional pitfalls and rules for the overnight agent (all [inference] unless tied to a source above):

1. **P1. Grid-order tie bias.**
   - Why ties are common: an inner validation fold has about 117 children and some classes have 2–8 children in it, so per-class recall moves in steps of 0.12–0.5, and macro recall takes few distinct values. Many configurations (especially near-duplicate penalties) tie exactly.
   - Effect: `argmin` then silently prefers whatever comes first in the grid. For example, if C values are listed ascending, the strongest penalty wins. That is a hidden selection rule, and it differs between configurations whose grids are listed in a different order.
   - Fix: pre-register an explicit tie-break (for example, "most regularised, then fewest features, then simplest family"). Use `refit=callable` to implement it, or sort the grids so that the first candidate is the preferred one. Log the number of exact ties per selection.
2. **P2. Leakage through cached data-dependent steps.**
   - Safe to cache once for all folds: purely per-recording, unsupervised transforms (band energies, MFCC, MiniRocket with fixed kernels, catch22, scattering).
   - Must be refitted inside every (outer, inner) training fold, or cache-keyed by fold ID: anything fitted on data. That includes StandardScaler, PCA/PLS, filters, the per-class DBA templates for DTW, the audibility weight model, FPCA bases if estimated from data, and distillation targets.
   - MiniRocket's bias quantiles are fitted from the training data in the reference implementation [unverified for aeon]. If so, fitting it on all children is a mild transductive leak. Fit it per outer training fold, or show that the leak is negligible.
   - `joblib.Memory` caching of pipeline steps is safe only if the key includes the training-row identity. Keying by configuration alone silently reuses one fold's fitted scaler in another.
3. **P3. Segmenter provenance.** If D42's per-20 ms LR finder was trained leave-one-child-out on the *whole* cohort, cached segmentations of an outer-test child were produced by a model trained on that fold's other test children's expert marks. The marks are not attribute labels, so the leak is mild. But it is not the deployment setting, and it touches the "automatic" claim. Check whether the finder is cross-fitted by outer fold. If not, add an outer-fold-cross-fitted level, or state the limitation.
4. **P4. Grouping.** Every split, including any repeated inner CV, bootstrap and MIL bag construction, must group by distinct child (568 children), not by patient row (598). The partial-spot children added in D44 and the both-campaign children must carry the same group ID. Add a unit test asserting zero child overlap between every train and test index set the grid generates.
5. **P5. Silent failures and convergence.** `saga` (elastic net) and L1-LR on 3,340 features can stop at `max_iter` with only a `ConvergenceWarning`, not a NaN. The configuration then competes with an unconverged fit. Record the convergence status per fit, and treat non-converged fits as failures by rule. Also log when the "all candidates NaN → first candidate chosen" branch fires.
6. **P6. Seed policy.** Choose deliberately between:
   - (a) **common random numbers:** the same seed for every configuration in a fold. Paired comparisons are cleaner, but every configuration shares the same random luck.
   - (b) **independent seeds** derived from the job hash. Correlation is lower, but seed noise is added to every difference.

   The search-design note's A3 ("derive per-job seeds from the job ID") implicitly picks (b), and with random transforms that inflates the winner's curse. Recommendation: (a) for the inner selection; vary seeds only as an explicit replicate factor.
7. **P7. Single inner-CV run as the selection criterion.** Krstajic et al. list it as a pitfall. With thousands of configurations, use repeated inner CV (for example 2–3 × 4-fold, different groupings) for the final candidates at least. This complements the search-design note's Rule S5.
8. **P8. Inner folds reused across configurations.** Using identical inner folds for all configurations is right for paired selection. But the winner is then partly fitted to those particular inner splits, which is a form of Cawley–Talbot selection overfitting. Repeated inner CV (P7) is the remedy. Never reuse *outer* test children in any inner fold.
9. **P9. Second-order snooping across refinement rounds.** Any round-2 grid designed after seeing round-1 *outer* scores makes the round-2 nested estimate optimistic: the outer folds have become a validation set for the grid designer. The search-design note's A7 forbids an automatic second grid. Add the reporting rule that a round-2 result needs fresh folds (for example a new rep3 partition chosen by the label-count rule) or must be labelled exploratory. D44 already treated a similar case this way.
10. **P10. Selection metric must match the reported metric.** Select on inner *pooled* out-of-fold macro recall over the same fixed class list used outward (UMS), not on scikit-learn's default per-fold mean `balanced_accuracy`. These differ when a class is absent from a fold, and with Mid timing (n = 12 in total), some inner folds will have 1–2 Mid children.
11. **P11. Class absent from an inner training fold.** With n = 12, a 4-fold inner split of an outer-training set can leave about 2 Mid children for validation and about 7 for training. Make the inner split stratified within groups (`StratifiedGroupKFold`) and assert that every class appears in every inner training fold. Otherwise some fits silently drop a class.
12. **P12. Effective-K and correlation reporting.** Report the effective number of configurations (for example, from the eigenvalues of per-child correctness across configurations; the search-design note's suggestion). Varma & Simon's numbers (Q3) give a sense of scale for the resulting optimism.
13. **P13. Environment.** Pin the interpreter: run from the project's virtual environment, not bare `python` (3.15.2 here, without scikit-learn). Record `pip freeze` and the BLAS thread count in every result row. Set `OMP_NUM_THREADS=1` per worker, or joblib × BLAS oversubscription will distort per-fit timings and may repeat the out-of-memory event seen with LDA.
14. **P14. Licence drift.** TabPFN's default is v3.5 (non-commercial), and catch22 is GPL-3. Record which weights and libraries each configuration used.

### Gaps
- The full Krstajic text (exact variability numbers) and the Kapoor & Narayanan 8-type taxonomy were not read; only abstracts and summaries were.
- Whether D42's segmenter was trained leave-one-child-out on the whole cohort or cross-fitted by outer fold could not be confirmed from `REPORT.md`. Check `docs/diagnostics_d42.md`.
- Whether aeon's MiniRocket fits its bias quantiles from training data was not confirmed from the docs page.
