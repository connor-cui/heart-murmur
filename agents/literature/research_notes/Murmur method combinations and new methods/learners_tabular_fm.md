# Learners and training strategies not yet tested (tabular foundation models, small-n baselines, multi-task, label noise)

Scope note: about 18 tool calls, so this covers the high-value questions in depth (foundation models, licences, high-p behaviour, imbalance, hurdle designs, cleanlab) and the rest more thinly. Anything without a source link is my own inference or general ML knowledge and is labelled that way. CPU runtimes are **my estimates, not measured or sourced**, for about 470 training children x 3,340 features x 5 classes on a 16 GB laptop CPU.

Project facts used (from the brief, not re-verified): main score is mean macro recall over 4 tasks (chance 0.271); about 80% "no murmur"; rare classes have 12-24 children; label test-retest kappa 0.55-0.64; grid winners are ANOVA filter + linear models, class weights, hard presence gate, prior shift tau 1.5; LightGBM, balanced bagging, soft voting, temperature calibration and neural M-hier-B did not help; inner-CV optimism 0.04-0.07.

## 1. Tabular foundation models: availability, licence, CPU use, feature limits, benchmark evidence for small n / high p / imbalance

### Takeaway
TabPFN v2 (permissive Prior Labs licence, about Apache 2.0 + attribution) and TabICLv2 (permissive, auto-download from Hugging Face, no token mentioned) are the two models that run locally on CPU without an inference API, and n = 470 is under TabPFN's 1,000-sample CPU guard. Neither is built for 3,340 raw features: TabPFN subsamples features per ensemble member, and TabICL warns that performance degrades past about 100 features. Both are known to lean toward the majority class, so they should get a dimension-reduction front end (inside the CV fold) plus the project's existing prior-shift / threshold step.

### Cited Findings
**TabPFN (Prior Labs)**
- The current default is TabPFN-3.5 (also 3.5-Fast and 3). v2, v2.5 and v2.6 can still be picked with `TABPFN_MODEL_VERSION` or `create_default_for_version(ModelVersion.V2)`. Install with `pip install tabpfn` (Python 3.10-3.14). For CPU-only use, install CPU-only PyTorch first. — [TabPFN README](https://cdn.jsdelivr.net/gh/PriorLabs/TabPFN@main/README.md)
- Licences: code is Apache 2.0. **TabPFN-2 weights use the "Prior Labs License" (Apache 2.0 with an added attribution requirement).** The 2.5, 2.6, 3, 3.5 and 3.5-Fast weights are under non-commercial licences. — [TabPFN README](https://cdn.jsdelivr.net/gh/PriorLabs/TabPFN@main/README.md)
- Getting 2.5+ weights needs no Hugging Face token. On first use a browser opens a PriorLabs login to accept the licence, and the token is then cached. Headless use needs `TABPFN_TOKEN` after accepting the licence at ux.priorlabs.ai. The README says nothing about a login for v2 weights. Weights work offline once downloaded (`scripts/download_all_models.py`, or manual download plus `model_path`). — [TabPFN README](https://cdn.jsdelivr.net/gh/PriorLabs/TabPFN@main/README.md)
- CPU guard: older versions (v2, 2.5) allow up to 1,000 samples on CPU, and v3/3.5 allow up to 5,000. `TABPFN_ALLOW_CPU_LARGE_DATASET=true` overrides it. — [TabPFN README](https://cdn.jsdelivr.net/gh/PriorLabs/TabPFN@main/README.md)
- TabPFN-2.5 model card: not tested beyond 50,000 samples or 2,000 features, and performance may drop beyond that. The licence is cited as v1.1 on the HF card and v1.0 in the tech report (a minor inconsistency). — [HF TabPFN-2.5 card](https://huggingface.co/Prior-Labs/tabpfn_2_5); [TabPFN-2.5 report](https://arxiv.org/abs/2511.08667v2)
- TabPFN-3 report: each estimator takes at most 200 features by default. Wider data is handled with round-robin feature subsets so that every feature appears in at least one estimator, and more estimators cover more of the feature space. Its "many features" slice has 6 classification datasets with 102-322 samples and 1,117-22,215 features (mostly gene expression). There TabPFN-3 at 32 estimators has the best normalised ROC-AUC, Real-TabPFN-2.5 and v2 are competitive, and tree baselines struggle. No logistic-regression numbers are given for that slice. The model supports up to 160 classes. The licence (TABPFN-3.0 v1.0) allows research and internal benchmarking and bans commercial use. All runtime figures are on GPU. — [TabPFN-3 technical report](https://arxiv.org/html/2605.13986v2)
- TabPFN-3 report does not discuss class imbalance, apart from decision-threshold tuning and temperature scaling. — [TabPFN-3 technical report](https://arxiv.org/html/2605.13986v2)

**TabICL / TabICLv2 (Inria SODA)**
- TabICLv2 (arXiv Feb 2026, ICML 2026, PMLR 306). Authors report that untuned TabICLv2 beats tuned, ensembled, real-data fine-tuned RealTabPFN-2.5 on TabArena and TALENT. Inference, pretraining and data-generation code are released. Runtime scales as O(n^2 + n m^2). These are the authors' own claims. — [TabICLv2 arXiv](https://arxiv.org/html/2602.11139); [PMLR](https://proceedings.mlr.press/v306/qu26a.html)
- README: "open source (including pre-training), with a permissive license" (licence name not stated on the page). Checkpoints `tabicl-classifier-v2-20260212.ckpt` download from HF on first use, and no token is mentioned. sklearn-compatible `TabICLClassifier`. `n_estimators` defaults to 8. CPU is the automatic fallback, and `n_jobs` sets the torch thread count. **Pretraining covered 2-100 columns, "performance can degrade beyond about 100 features"; benchmarks cover up to 2,000 features.** — [TabICL GitHub](https://github.com/soda-inria/tabicl)

**Other in-context models**
- LimiX: code is Apache-2.0 and weights are under a separate model licence. LimiX-2M is described as lightweight and runs on a single GPU or CPU. The newer LimiX-2 (Sept 2026) is under a "StableAI LimiX Non-Commercial License". Licence wording differs between official and mirror cards. — [LimiX-2M](https://huggingface.co/stableai-org/LimiX-2M); [LimiX-2](https://huggingface.co/stableai-org/LimiX-2); [LimiX paper](https://arxiv.org/abs/2509.03505v2)
- Mitra (AutoGluon): classifier and regressor weights were released on HF (`autogluon/mitra-classifier`). I did not find the weights licence or CPU notes. — [Mitra paper (arXiv 2510.21204)](https://www.arxiv.org/abs/2510.21204?context=cs)
- TabDPT, TabPFN-Wide, HyperFast and iLTM appear in TabBioMed (below). TabPFN-Wide continues pretraining of TabPFNv2 to handle more than 30,000 features. — [TabPFN-Wide](https://arxiv.org/pdf/2510.06162)

**Benchmarks relevant to small n / high p**
- **TabBioMed (Nov 2026, 94 biomedical datasets, 23 models):** TabDPT has the best mean normalised score (0.865) and TabICLv2 the best mean rank (8.01). TabM is third (rank 8.17, score 0.861). **The top ten models are not significantly different** (Wilcoxon-Holm). In the high-dimensional, low-sample regime (Q2), RealTabPFNv2.5 leads, followed by TabPFNv2.5 and TabPFN-Wide. In the low-n, low-p regime, TabICLv2 is first. **Classical baselines get more competitive as feature-to-sample ratio rises** (Spearman rho = +0.435, p = 0.002), and the foundation-vs-baseline gap narrows (rho = -0.404). "LinearModel" overall is weak (score 0.538, rank 15.2). — [TabBioMed](https://arxiv.org/html/2611.23779)
- **TabBioMed, PCA before the foundation model (datasets with >2,000 features):** TabICLv2 improved with PCA on 27 of 36 datasets. TabPFNv2.5 improved on only 8 of 30 and RealTabPFNv2.5 on 9 of 31, which the authors attribute to TabPFN's built-in feature subsampling and SVD features. GPU runs only, no CPU notes. Foundation models' inference is orders of magnitude slower than LightGBM. — [TabBioMed](https://arxiv.org/html/2611.23779)
- Independent RNA-seq study: the TabPFN (v2) feature cap (~500) and sample cap were hard limits. Variance-based selection was used to fit under the cap, and self-supervision and dimensionality reduction did not remove the constraint. — [bioRxiv 2025.08.15.670537](https://www.biorxiv.org/content/10.1101/2025.08.15.670537v1.full.pdf)
- TabArena (NeurIPS 2025 D&B) v0.1 explicitly **excluded datasets with fewer than 500 training samples** (so it says little about n = 470). Authors report foundation models excel on smaller datasets. One leaderboard version has RealMLP (tuned+ensembled) at Elo 1569, TabM at 1552 and linear models at roughly 850-920. Elo scales differ across versions. — [TabArena arXiv 2506.16791](https://arxiv.org/html/2506.16791v4)

**Imbalance**
- TabPFN v2 is biased toward majority classes, with weaker minority F1 and balanced accuracy. — [Realistic evaluation of TabPFN v2](https://arxiv.org/pdf/2505.16226)
- ICML 2026 paper: PFNs are "simply biased towards the majority class", and thresholding gives the best fix (large minority gain, small majority loss). Loss reweighting is not available for in-context models. — [Correcting Class Imbalance in PFNs](https://arxiv.org/html/2605.21742v1); [ICML page](https://icml.cc/virtual/2026/71569)

### Inferences
- **Licence fit:** a non-commercial high-school project fits even the non-commercial 2.5+/3.x licences. But the brief forbids token-dependent services, and 2.5+ needs a one-time PriorLabs browser login to download weights (inference itself is local). TabPFN v2 and TabICLv2 avoid that. Rank them first, and treat 2.5/3.x as optional if the user accepts the licence himself (consistent with the earlier report's "user does the licence login" advice).
- **Feature handling:** 3,340 features is above every model's comfort zone (TabICL ~100, TabPFN v2 ~500 per estimator, TabPFN-3 200 per estimator). Recommended front ends, all fitted inside each training fold: (a) the existing ANOVA filter to k in {100, 200, 500}; (b) PCA or PLS to 32-128 components (TabBioMed says PCA helps TabICL a lot, TabPFN less); (c) for TabPFN, raw features with feature subsampling and more estimators. Avoid (c) for TabICL.
- **Imbalance:** the project's prior-shift step (score = log p + (1-tau) log prior) is a form of the thresholding the ICML 2026 paper recommends. Apply it unchanged to the foundation-model probabilities, tuning tau in inner CV or reusing tau = 1.5 to avoid more selection. Class weights cannot be passed in.
- **Nested CV fit:** these models have no training loop and need little tuning. Use defaults plus one or two front-end choices, so most of the inner loop goes away and the 0.04-0.07 selection optimism shrinks. That is a real advantage on this dataset. Fit per outer fold on the training children only, and fit each of the 4 attribute tasks (and grade) as a separate classifier, or one label-powerset classifier (see section 3).
- **CPU runtime (my estimate, unverified):** TabPFN v2 with 470 train, ~100 test, 200-500 features and 4-8 estimators on a laptop CPU is probably tens of seconds to a few minutes per fit. Five tasks x 5 outer folds x 4 partitions = 100 fits, so roughly 1-5 hours. TabICLv2 is claimed faster than TabPFN-2.5 and should land in the same range or below. Benchmark one fit first.
- **Expected gain:** the high-p/n evidence (classical models catch up as p/n rises; top ten statistically tied) suggests foundation models may *match* rather than clearly beat the regularised linear winners here. Run them as a pre-registered single configuration, not as another grid.

### Gaps
- No benchmark found with n < 500, p in the thousands **and** a rare class of 12-24 samples together. TabArena excludes n < 500.
- Exact licence names for TabICL weights and Mitra weights were not shown on the pages fetched. TabDPT licence and CPU support were not found.
- No published CPU timings for TabPFN v2 or TabICLv2 at this size.
- Whether TabPFN v2 weights still download without a PriorLabs login in the 2026 package was not stated explicitly.
- CARTE was not researched. It targets tables with string entries via knowledge graphs, so it is probably irrelevant to a purely numeric table (my inference).

## 2. Strong small-n baselines (RealMLP, TabM, CatBoost, ExtraTrees, kernels, shrinkage LDA/RDA, horseshoe LR)

### Takeaway
On mid-size benchmarks RealMLP and TabM are the strongest non-foundation learners, and TabM is statistically tied with the best foundation models on biomedical data. But both need hyperparameter tuning to reach those numbers, and linear models gain ground as p/n rises. For this project the cheapest likely wins are the linear-family variants not yet in the grid (shrinkage/regularised discriminant analysis, RBF-SVM on reduced features, bagged or random-subspace linear ensembles), not deep tabular nets.

### Cited Findings
- TabBioMed: TabM third by mean rank (8.17), score 0.861, statistically tied with the top 10. RealMLP, CatBoost, xRFM, SVM and KNN were also benchmarked. Classical baselines become more competitive at high p/n. — [TabBioMed](https://arxiv.org/html/2611.23779)
- TabArena: RealMLP and TabM (tuned + ensembled) at the top of one leaderboard version (1569 / 1552 Elo), and linear models far below (~850-920), on datasets with at least 500 training samples. — [TabArena](https://arxiv.org/html/2506.16791v4)
- TabBioMed: including hyperparameter-optimisation cost shifts the training-cost Pareto frontier toward default configurations. — [TabBioMed](https://arxiv.org/html/2611.23779)

### Inferences (not sourced in this session)
- **Shrinkage LDA** (`LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')`, Ledoit-Wolf) on ANOVA-filtered or PCA features is a near-zero-cost, almost tuning-free complement to PCA-LDA in the grid. **RDA** (a blend of QDA and LDA) is risky with 12-24 per class. CPU time is seconds.
- **RBF-SVM / Nystroem + LR** on standardised top-k features: tune C and gamma on a small grid. Seconds per fit. Calibrated probabilities are needed for the prior shift (Platt in inner folds), which adds selection risk.
- **TabM / RealMLP** (pytabkit, Apache-2.0 to my knowledge, unverified): CPU-feasible at n = 470 with reduced inputs, minutes per fit with defaults. Given that neural M-hier-B did not help, expected value is low. Run defaults only, not tuned.
- **CatBoost** (Apache-2.0): LightGBM did not help. CatBoost's ordered boosting is often better on small n, but on 3,340 dense continuous features trees face the high-p problem TabPFN-3 and TabBioMed describe. Low priority. **ExtraTrees** is cheap (seconds) and can be added as a diversity member for stacking, not as a winner candidate.
- **Bayesian LR with horseshoe prior:** MCMC (PyMC/NumPyro) on 3,340 x 5 classes x 470 is heavy on CPU (hours per fit) and impractical inside nested CV. A cheaper relative is ARD / sparse Bayesian LR, or simply the L1/elastic-net LR already present.
- **Nearest shrunken centroids** is already in the code, so it is not new.

### Gaps
- No small-n (<500), high-p benchmark for RealMLP/TabM vs shrinkage LDA was found in this session.
- pytabkit / TabM licence and CPU timings not verified this session.

## 3. Multi-task / structured outputs, and two-stage hurdle designs

### Takeaway
Evidence on "detect first, then characterise" designs is mixed across domains. They help when stage one cleanly isolates the dominant class and hurt when stage-one errors cascade. The project already has a hard presence gate (a hurdle) among the winners, and the neural hierarchical variant lost (0.566 vs 0.590). So the untested opportunity is a characterisation head trained **only on murmur children**, plus label-structure methods (label powerset over the 4 attributes, classifier chains, multi-output PLS), not a different gate.

### Cited Findings
- Dominant-first hierarchy (hate speech, HierSentNet): consistently worse than flat. Normal-class recall fell from 74.3% to 67.3% because stage-one leakage forced posts into the wrong subclass. — [HierSentNet](https://arxiv.org/pdf/2411.05819)
- Arabic medical QA: two-stage scored 0.332 F1 vs 0.366 flat. Stage one was only 69.8% accurate, and its errors were unrecoverable. — [ACL abjadnlp 2026](https://aclanthology.org/2026.abjadnlp-1.20.pdf)
- Pathology-report ICD-O grading: splitting off the dominant class gave hierarchical CNN macro-F1 0.692 vs 0.581 flat. — [arXiv 2009.00542](https://arxiv.org/pdf/2009.00542)
- Azure ML single-dataset study: macro recall 82.3% hierarchical vs 61.8% flat multiclass (treat cautiously). — [arXiv 1603.08070](https://arxiv.org/pdf/1603.08070)
- Project's own earlier report lists joint stacking on all-task OOF probabilities and soft presence gates as cheap-to-moderate options, and PathToMyHeart as a hierarchical precedent. — [Murmur method grid overnight search (local report)](../../reports/Murmur%20method%20grid%20overnight%20search.md)

### Inferences
- **Conditional heads ("given murmur"):** train the timing/shape/pitch/quality classifiers on the ~20% murmur children only (about 95-110 training children per outer fold), without the "no murmur" class. Then combine as P(class) = P(murmur) x P(class | murmur), and P(no murmur) = 1 - P(murmur). This differs from the current hard gate if the current characterisers are trained on all children. Check the code. Gains come from removing the 80% majority from the subtype decision boundary. The risk is fewer samples per fit. Cheap (seconds) and fits nested CV unchanged.
- **Label powerset with smoothing:** the 4 attributes are strongly dependent (all "no murmur" together). A powerset over observed murmur combinations is too sparse with 12-24-child rare classes. A smoothed version (powerset for the frequent combos plus backoff to independent heads) is possible but has high variance. Low priority.
- **Classifier chains** (`sklearn.multioutput.ClassifierChain`), with the order e.g. presence -> timing -> shape -> quality -> pitch: cheap. Use an ensemble of random orders to avoid choosing the order (choosing it adds selection). Predicted, not true, labels should feed later links at test time, and OOF predictions during training.
- **Multi-output PLS / reduced-rank multinomial regression:** PLS-DA -> LR is already a winner. Fitting one PLS on the stacked one-hot targets of all 4 tasks shares a low-rank subspace across tasks. Cheap (seconds) and a natural "multi-task" test that matches the strongest existing family.
- **Joint stacking:** a meta-LR on all tasks' OOF probabilities (20 inputs), fitted on inner-fold OOF predictions only. See section 5.

### Gaps
- No murmur- or medical-tabular study found that directly compares a hurdle with a flat model on macro recall at an 80% normal rate. The evidence above is from other domains.
- Classifier chains, reduced-rank multinomial and multi-output PLS were not searched for small-n evidence this session.

## 4. Ordinal/structured labels, cost-sensitive losses, and label-noise-robust training

### Takeaway
With test-retest kappa of only 0.55-0.64, label noise likely caps the score. Confident learning (cleanlab) is the cheapest diagnostic and has reported gains of up to 8% per class in small-data regimes. But with 12-24 children in a rare class, it should be used to **flag and report** suspect labels, or as a sensitivity analysis, not to silently delete training rows. Ordinal methods matter mainly for grade, and for pitch if it is treated as ordered.

### Cited Findings
- Confident learning needs out-of-sample predicted probabilities (cross-validated), is "provably consistent" under stated conditions, and finds label errors. — [Confident Learning, Northcutt et al.](https://arxiv.org/pdf/1911.00068)
- A confident-learning-based mislabel detector reports per-class gains of up to 8% after mislabel removal "in smaller data regimes". — [arXiv 2312.02200](https://arxiv.org/pdf/2312.02200)
- An ImageNet cleanup study says confident learning success depends on how representative the training set is and how good the model is, and that hyperparameters need empirical tuning ("not a silver bullet"). — [arXiv 2103.16324](https://arxiv.org/pdf/2103.16324)
- Ordinal: CORN beats CORAL in general benchmarks, with mostly fewer far-misses. No PCG study exists, and grade is largely a "spread" label. — [arXiv 2111.08851 via project report](https://arxiv.org/abs/2111.08851); [Murmur methodology overhaul options (local)](../../reports/Murmur%20methodology%20overhaul%20options.md)
- The project's research-grade audit already proposes a label-ceiling comparison (model-vs-label agreement on the 140 repeat children against kappa 0.55-0.64) and ordinal grading within the all-four-spot stratum. — [Research grade audit (local)](../../reports/Research%20grade%20audit%20and%20future%20work.md)

### Inferences
- **cleanlab in nested CV:** run `find_label_issues` on inner-fold OOF probabilities from the current winner. Options: (a) report flagged children only, the safest choice; (b) down-weight flagged training rows by 0.5 inside the training fold only and never touch test labels. Never drop rows from test folds. Rare classes are exactly where false flags concentrate, so cap removals per class. Cheap: one extra OOF pass.
- **Repeat-visit children** give a direct noise estimate. Children whose two visits disagree could get soft labels (the average of the two annotations), which is more principled than cleanlab here.
- **Label smoothing / bootstrapped loss** applies to neural or custom-loss models. sklearn LR has no label smoothing. You can emulate it by duplicating rows with soft weights (each row appears once per class with weight (1-eps) or eps/(K-1)), which LR accepts via `sample_weight`. Cheap. Co-teaching is too heavy and designed for deep nets.
- **Ordinal for pitch** (low<medium<high) and grade: simplest CPU option is the Frank-Hall cumulative binary decomposition (K-1 binary LRs) or `mord` LogisticAT. These are seconds per fit. A cost matrix for decision-making (penalising high<->low more than adjacent errors) can be applied at prediction time on top of probabilities, but the main score is macro recall, which does not reward near misses. So ordinal gains might not show up in the primary metric.
- **Cost-sensitive decisions:** class weights plus prior shift are already in place. A full confusion-cost matrix adds tuning freedom and selection optimism for little expected gain under macro recall.

### Gaps
- No study found of cleanlab with fewer than 25 samples in a class.
- No evidence found on ordinal pitch modelling in heart sounds.

## 5. Safe ensembling and stacking under nested CV; variance reduction for linear models

### Takeaway
Soft voting of 4 families already failed. The more promising variance-reduction route on n = 470 is bagging or random-subspace ensembles of the **same** winning linear pipeline (each member refits its own ANOVA filter), plus pre-registered stacking fitted strictly on inner OOF predictions. Because foundation models need almost no tuning, adding one as a stacking member is the lowest-selection-cost way to test whether they add signal.

### Cited Findings
- Project history: soft voting of 4 families, balanced bagging and temperature calibration did not help. Search vs C-simple was +0.018, +0.048, +0.050, -0.013 across partitions, and inner-CV optimism was 0.04-0.07 (from the brief; see [Murmur method grid overnight search (local)](../../reports/Murmur%20method%20grid%20overnight%20search.md)).
- TabBioMed: the top ten models are statistically tied, and HPO cost favours defaults. — [TabBioMed](https://arxiv.org/html/2611.23779)
- TabPFN-3 uses feature-subset ensembles internally as its way to cover high-p inputs, effectively a random-subspace ensemble. — [TabPFN-3 report](https://arxiv.org/html/2605.13986v2)

### Inferences
- **Bagged L2-LR / random-subspace LDA:** e.g. 50-200 bootstrap or subspace members (subspace = random 10-30% of features, or of the 8 bands x 4 spots blocks), each with its own ANOVA filter fitted in-bag, with probabilities averaged. Bagging mainly reduces variance from feature selection on small n, which is plausibly where the 4-partition inconsistency comes from. CPU: seconds per member, minutes per outer fold. Fits nested CV as one fixed configuration with no inner selection.
- **Stacking protocol:** in each outer training set, get inner-CV OOF probabilities for each base model, fit a low-capacity meta-learner (L2-LR on log-probabilities, or non-negative weights summing to 1) on those, and refit the base models on the full outer training set. Pre-register the base set (e.g. C-simple winner, shrinkage-LDA, TabPFN v2 or TabICLv2) to avoid a new selection layer. Expected gain is small. Value lies in diversity from the foundation model.
- **Ranked list of untested methods (my synthesis, by expected value per CPU hour and selection risk):**
  1. TabICLv2 (permissive, no token) on ANOVA-top-k or PCA-64 front end + existing prior shift; default settings. ~1-3 h CPU total (estimate).
  2. TabPFN v2 (Prior Labs licence) on ANOVA-top-500 or raw features with subsampling + prior shift. ~1-5 h CPU (estimate).
  3. Bagged / random-subspace version of the current winning linear pipeline. Minutes to an hour.
  4. "Given murmur" conditional heads (characterisers trained on murmur children only) times P(murmur). Minutes.
  5. Shrinkage LDA (Ledoit-Wolf) and multi-output PLS across the 4 tasks. Minutes.
  6. Pre-registered stacking of (1)/(2) with the C-simple winner on inner OOF. About 2x the cost of the base models.
  7. cleanlab label-issue flags / soft labels from repeat visits, as a sensitivity analysis. Minutes.
  8. Ordinal (Frank-Hall/CORN-style) for grade and pitch. Minutes, but may not move macro recall.
  9. TabPFN-2.5/3.x (needs user licence login), RBF-SVM on reduced features, TabM/RealMLP defaults, CatBoost. Lower expected value or higher friction.
  10. Not recommended: horseshoe MCMC LR, co-teaching, full label powerset (too sparse), confusion-cost-matrix tuning (selection cost).

### Gaps
- No published evidence found on bagged/random-subspace linear models vs single linear models for n ~ 500, p ~ 3,000 multiclass with rare classes. The ranking above is reasoning, not benchmark-backed.
- Whether the current hard gate's characterisers are trained on all children or murmur-only was not checked in code (outside scope, and no file edits allowed).
