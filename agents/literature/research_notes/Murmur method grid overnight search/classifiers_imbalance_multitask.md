# Classifiers, imbalance handling and multi-task structure for small, imbalanced, high-dimensional murmur-attribute classification (CirCor, model side)

Scope note. This builds on, and does not repeat, `reports/Murmur methodology overhaul options.md`, `reports/Diagnostic metrics for murmur classifiers.md`, `research_notes/Multi spot murmur characterization/novelty_and_challenge2022.md` (top-team ranks 1, 2, 4) and `research_notes/Diagnostic metrics.../ranking_and_calibration.md` (resampling vs. calibration, van den Goorbergh). Project facts are from `D:/Connor's_Drive/heart-murmur/REPORT.md`: C-simple = StandardScaler then a nested choice among L2-LR, L1-LR, PLS-DA→LR and PCA→LDA. On 3,340 features from about 350–470 training children, most families reach training macro recall near 1.0 while inner validation sits at 0.5–0.6. The strongest penalties and fewest PLS components win. Trees, boosting, RBF SVM, KNN, NB and MLP lost (0.47–0.57 vs 0.60–0.635 for the linear families). The learning curve still rises at 100% of the data, so the model is variance-limited.

Tags used below:
- **[fetched]**: page opened this session.
- **[docs, not opened]**: standard library documentation URL cited from prior knowledge, not re-opened this session.
- **[unverified]**: no supporting source was opened, or the claim is my own inference.

CPU cost marks are rough estimates for this laptop (n ≈ 470 training children, p = 3,340, one core, per inner fit).
- **cheap**: < 2 s.
- **moderate**: 2–30 s.
- **heavy**: > 30 s.

"sk" means it runs under scikit-learn's API in Python 3.12.

---

## Q1. Linear, kernel and regularised options worth adding (elastic net, ridge classifier, shrinkage LDA, RDA/regularised QDA, nearest shrunken centroids, sparse PLS-DA, kernel PLS, linear SVM, GP, group lasso)

### Takeaway
The current winners (heavily penalised LR, few-component PLS, shrinkage LDA) are what the p >> n literature predicts. The most promising unexplored levels are close relatives of those winners: diagonal or shrunken-centroid classifiers, elastic net, ridge classifier, a finer shrinkage path for LDA (Ledoit-Wolf vs. OAS vs. a fixed grid), and group-structured penalties over spots and bands. RBF-kernel methods (GP classification, kernel PLS) fall in the same class as RBF SVM, which already lost, and should rank low.

### Cited Findings
- In p >> n microarray-style problems, simple diagonal and shrunken methods are competitive with complex ones. Nearest shrunken centroids is the canonical example (Tibshirani et al. 2002, as cited secondhand). Dudoit, Fridlyand & Speed (JASA 2002) compared NN, LDA/DLDA, trees, bagging and boosting on three tumour gene-expression sets. — [Dudoit et al. tech report 576](https://stat.berkeley.edu/sites/default/files/tech-reports/576.pdf) (search snippet only; the "simple methods competitive" reading comes from a citing paper, so I did not verify the ranking myself) [unverified detail]
- Nearest shrunken centroids is among the methods whose tuned CV error is optimistically biased unless nested. This is already covered in `overfitting_and_variance.md` (Varma & Simon; Tibshirani & Tibshirani). Any shrink_threshold grid must sit inside the inner loop, as the project already does.
- `sklearn.neighbors.NearestCentroid(shrink_threshold=...)` implements nearest shrunken centroids for multiclass. Recent versions add a `priors` argument, so equal priors can be set, which suits macro recall. — [docs, not opened](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.NearestCentroid.html) [unverified: the version in which `priors`/`predict_proba` arrived]
- `LinearDiscriminantAnalysis(solver="lsqr"|"eigen", shrinkage="auto"|float, covariance_estimator=OAS(), priors=...)` covers Ledoit-Wolf, OAS and a manual shrinkage grid. `QuadraticDiscriminantAnalysis(reg_param=...)` regularises each class covariance toward the identity. That is a per-class covariance; with classes of 9–40 children in 3,340 dimensions it is dominated by reg_param, close to a diagonal QDA. — [LDA docs, not opened](https://scikit-learn.org/stable/modules/generated/sklearn.discriminant_analysis.LinearDiscriminantAnalysis.html); [QDA docs, not opened](https://scikit-learn.org/stable/modules/generated/sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis.html)
- Elastic net LR: `LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=...)`. RidgeClassifier / RidgeClassifierCV take `class_weight`, and RidgeClassifierCV uses an efficient leave-one-out path. LinearSVC takes `class_weight` but has no `predict_proba`. — [LogisticRegression docs, not opened](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html); [RidgeClassifierCV docs, not opened](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.RidgeClassifierCV.html)
- Gaussian process classification in scikit-learn uses a Laplace approximation, handles multiclass one-vs-rest, and scales cubically in n. — [GPC docs, not opened](https://scikit-learn.org/stable/modules/gaussian_process.html) [unverified]
- Group lasso for logistic regression over predefined feature groups (here: 4 spots × bands/phases) exists in the third-party `group-lasso` package (`LogisticGroupLasso`, sklearn-style). — [group-lasso docs, not opened](https://group-lasso.readthedocs.io/) [unverified: maintenance status and Python 3.12 wheels]
- Sparse PLS-DA (sPLS-DA) is mainstream in R `mixOmics`. No scikit-learn implementation exists. — [unverified; no source opened]
- Kernel PLS likewise has no scikit-learn estimator. It can be approximated with `KernelPCA` or `Nystroem` → PLS. — [unverified]

### Inferences
Candidate factor levels, ranked by expected value for this problem:

| Level | sk? | CPU | Why / risk |
|---|---|---|---|
| Nearest shrunken centroids (NearestCentroid, shrink_threshold grid 0–3 on standardized data, equal priors) | yes | cheap | Classic p>>n winner; diagonal covariance avoids the 3,340² matrix; built-in feature selection. Gives no calibrated probabilities (or crude ones), so it is a poor input for soft voting. |
| Diagonal LDA / Gaussian NB with variance smoothing on standardized features | yes (GaussianNB var_smoothing; set priors equal) | cheap | GaussianNB after PCA already lost; on raw 3,340 features with equal priors it behaves like DLDA. Low priority. |
| Shrinkage LDA with OAS and a fixed shrinkage grid {0.3, 0.5, 0.7, 0.9, 0.99} alongside Ledoit-Wolf "auto" | yes | moderate (cheap with the project's D35 solver) | LDA was the best single family (0.635). The shrinkage target has not been tuned yet. |
| Elastic net LR (l1_ratio ∈ {0.1, 0.5, 0.9}, C on log grid around 1e-4–1e-2) | yes (saga) | moderate (saga converges slowly on 3,340 standardized features; set max_iter high) | Mixes the L1 and L2 winners. With correlated band features, elastic net groups correlated features where pure L1 picks one arbitrarily. |
| RidgeClassifier(CV) with class_weight="balanced" | yes | cheap | Squared-loss twin of L2-LR; close to LDA with ridge-shrunk covariance; fast LOO alpha path. Likely near-duplicate of L2-LR (adds little diversity). |
| Linear SVM (class_weight balanced, C grid) | yes | cheap | Already in the 13-family C at 0.599, not selected. Drop unless used as an ensemble member. |
| Regularised QDA (reg_param 0.5–0.99) | yes | moderate | Per-class covariances from 9–40 children are hopeless unless almost fully regularised. Expect ≤ LDA. Low priority. |
| Group-lasso LR (groups = spot, or spot×phase, or band) | third-party | moderate–heavy | Directly encodes the spot/band structure and gives interpretable "which spot matters" output. Package maintenance is unverified. Fallback: fit per-spot L2-LR models and stack them, which is effectively group-wise. |
| Sparse PLS-DA | no (R only) | — | Skip, or emulate with an L1-LR filter → PLS-DA. |
| Kernel PLS / GP classifier / RBF anything | partial | heavy | RBF SVM lost (0.561) and the train/val gap says variance, not bias, is the problem. Skip. |

- The common thread: the problem is variance-limited, so the levels most likely to help add **more** bias (shrinkage, diagonal covariance, grouped penalties) rather than more flexibility.

### Gaps
- No head-to-head of NSC vs. shrinkage LDA vs. L1-LR on audio or PCG features was found.
- The exact Dudoit/Tibshirani rankings were not re-verified (full text not opened).

---

## Q2. Trees and boosting tuned for small data, rotation forests, and tabular foundation models (TabPFN v2/2.5/3, TabICL): feasibility and evidence on n < 1000

### Takeaway
On generic small tabular benchmarks, CatBoost and TabPFN are the strongest families. Those benchmarks have few features, though. Here p = 3,340 > n, and the project's own trees and boosting were the worst families. TabPFN is the one new non-linear level worth one grid slot, and only after reducing to ≤ 500 features (v2) or ≤ 2,000 (v2.5). It needs a licence click-through and token that the user must handle; I cannot do that for them. Its CPU runtime and RAM on this laptop are unverified.

### Cited Findings
- McElfresh et al. (NeurIPS 2023 D&B, arXiv 2305.02997): 19 algorithms on 176 datasets. CatBoost and TabPFN were the two best performers. TabPFN won on average even when restricted to 3,000 training rows. For many datasets, light GBDT tuning mattered more than the choice between neural nets and GBDTs. — [arXiv 2305.02997](https://arxiv.org/abs/2305.02997) (search summary). The claim that TabPFN was best on datasets with ≤1,250 rows comes from a secondary alphaXiv summary [unverified].
- TabPFN v2 (Nature 2025) was designed for ≤ ~10,000 samples and ≤ 500 features. TabPFN-2.5 recommends ≤ 50,000 rows and ≤ 2,000 features. Default TabPFN-2.5 has a 100% win rate vs. default XGBoost on small and medium classification (≤10k rows, ≤500 features). — [TabPFN-2.5 report, arXiv 2511.08667](https://arxiv.org/html/2511.08667v2) [fetched]
- TabPFN-2.5 weights are under a non-commercial licence (research and evaluation allowed). CPU is "only suitable for small datasets". The faster distilled MLP and tree versions are proprietary. — [arXiv 2511.08667](https://arxiv.org/html/2511.08667v2) [fetched]
- Weights by version:
  - TabPFN-2 weights: Prior Labs License (Apache 2.0 plus attribution).
  - TabPFN-2.5, 2.6, 3, 3.5: non-commercial.

  Code is Apache-2.0. First use opens a PriorLabs browser login to accept the licence and caches a token (`TABPFN_TOKEN` for headless use). Python 3.10–3.14. On CPU, older versions are feasible up to about 1,000 samples and TabPFN-3.x up to 5,000. The interface is `TabPFNClassifier.fit/predict`, in scikit-learn style. — [PriorLabs/TabPFN GitHub](https://github.com/PriorLabs/TabPFN) [fetched]
- High-dimensional evidence:
  - The TabPFN-3 technical report has a many-features slice: 6 classification sets, 102–322 samples, 1,117–22,215 features, where it "scales well". The same report caps each TabPFN-3 estimator at 200 input features by default. — [TabPFN-3 report, arXiv 2605.13986](https://arxiv.org/pdf/2605.13986) (search snippet)
  - A bioRxiv preprint argues the 500-feature cap limits use on RNA-seq. — [bioRxiv 2025.08.15.670537](https://www.biorxiv.org/content/10.1101/2025.08.15.670537.full.pdf) (snippet)
  - On a 57-sample, 22,283-feature microarray set, TabPFN almost matched logistic regression, and the authors note linear models tend to suffice there. — [arXiv 2502.08978](https://arxiv.org/pdf/2502.08978) (snippet)
- TabPFN-Wide (continued pre-training for wide data) claims robustness on high-dimensional small-sample data. — [arXiv 2510.06162](https://arxiv.org/html/2510.06162v1) (snippet) [unverified]
- TabICL (ICML 2025) handles up to 500K samples and 500 features with about 20 GB GPU memory. It is on par with TabPFNv2 on the 200 TALENT classification datasets and up to 10× faster. Code and weights: github.com/soda-inria/tabicl. — [arXiv 2502.05564](https://arxiv.org/abs/2502.05564) (search summary). Licence not confirmed [gap].
- In PhysioNet 2022, the tree and boosting models used by top teams (RF, CatBoost, XGBoost, gradient boosting) were second-stage models on demographics and aggregated features, not on high-dimensional spectral features (see Q7). PathToMyHeart found that adding XGBoost with demographic and signal features **lowered** weighted accuracy from 0.780 to 0.749 on held-out data, though accuracy rose. — [arXiv 2305.16691](https://arxiv.org/pdf/2305.16691) (search summary)
- Project evidence (REPORT.md §3, D34): gradient boosting scored 0.497, random forest 0.548 and decision tree 0.486, against 0.597–0.635 for the linear families.

### Inferences
| Level | sk? | CPU | Notes |
|---|---|---|---|
| LightGBM, strongly regularised: num_leaves 4–8, min_child_samples 10–20, feature_fraction 0.05–0.2, lambda_l2 1–100, learning_rate 0.03, 200–500 rounds, `class_weight="balanced"`; also `extra_trees=True` | yes (LGBMClassifier) | moderate | The project's sklearn GradientBoosting was likely under-regularised for p = 3,340. Expected gain is small; one cheap check. Optional `linear_tree=True` [unverified usefulness]. |
| CatBoost (depth 4, l2_leaf_reg 10, `auto_class_weights="Balanced"`, rsm 0.1) | yes (sk API) | moderate–heavy | Best generic small-data GBDT per McElfresh. Ordered boosting reduces overfit. |
| ExtraTreesClassifier (max_features "sqrt" or 0.01, min_samples_leaf 3–5, class_weight="balanced_subsample") | yes | moderate | Random forest already lost. Extra trees has lower variance, but expect ≤ RF + 0.02. Mainly useful as a diverse ensemble member. |
| BalancedRandomForest (imblearn) | yes | moderate | Under-samples per tree; known to raise minority recall. See Q3. |
| Rotation forest | `aeon` has a RotationForestClassifier [unverified] | heavy | PCA-rotated subspaces suit correlated band features, but no evidence here. Low priority. |
| TabPFN v2 on PCA-k (k ∈ {50, 100, 200, 500}) or on an L1-selected subset, n_estimators small | sklearn-style | heavy on CPU (unverified; likely tens of seconds to minutes per fit; RAM on 5.8 GB unverified) | Only non-linear level with strong small-n evidence. Pin the v2 checkpoint for the permissive licence. Needs a user-side licence acceptance and token. The ≤10-class limit is fine (≤5 classes per task). Its in-context "fit" is cheap, but every inner fold runs inference. |
| TabICL | sklearn-style [unverified] | heavy on CPU | ≤500 features. Licence unverified. Second choice after TabPFN. |

- Budget: each heavy level times 5 tasks × 5 outer × 4 inner folds × grid size multiplies quickly. Fix tree hyperparameters to one or two "small-data" configs rather than searching them.

### Gaps
- No CPU timing or RAM figures for TabPFN v2 at n ≈ 470, k ≤ 500 were found.
- No benchmark specifically at n ≈ 500, p ≈ 3,000 compares TabPFN against shrinkage LDA or L1-LR.
- TabICL licence not confirmed.
- Rotation forest availability in `aeon` not verified.

---

## Q3. Imbalance handling: class weights, balanced bagging, SMOTE family, focal/LDAM, threshold or prior (logit) adjustment, cost-sensitive learning for macro recall

### Takeaway
UMS (macro recall) is exactly 1 − balanced error. For balanced error, the Bayes-optimal rule is argmax_y [s_y(x) − ln P(y)]. Two families are therefore Fisher-consistent for the project's own metric: post-hoc **logit adjustment** of an unweighted model, and **balanced class weights** (the "balanced loss"). Other families are not guaranteed to be. Logit adjustment with a tuned τ is the cheapest new factor; it makes the 1/π weighting tunable rather than fixed. SMOTE-type oversampling is a weak bet in high dimensions.

### Cited Findings
- Logit adjustment (Menon et al., ICLR 2021). The Bayes-optimal scorer for balanced error is argmax_y P(x|y) = argmax_y s_y(x) − ln P(y) (their Eq. 8). Post-hoc version: argmax_y f_y(x) − τ·log π_y (Eq. 9). Loss version: softmax CE on f_y(x) + τ·log π_y. Both are Fisher-consistent for balanced error; with τ = 1 and weights 1/π, "the classic result that the balanced loss is consistent" is recovered. Weight normalisation is *not* consistent. Results: CIFAR-10/100-LT, ImageNet-LT, iNaturalist (for example, a 6% relative reduction on iNaturalist). — [arXiv 2007.07314](https://arxiv.org/abs/2007.07314) [fetched; PDF text extracted]
- SMOTE in high dimensions (Blagus & Lusa, BMC Bioinformatics 2013):
  - For most classifiers, SMOTE does not reduce the bias toward the majority class and is worse than random undersampling.
  - It leaves class means unchanged, shrinks variance and correlates the synthetic samples.
  - It helps k-NN only after variable selection.

  — [PMC3648438](https://pmc.ncbi.nlm.nih.gov/articles/PMC3648438) (abstract via search)
- The companion paper (Blagus & Lusa 2010) argues imbalance problems are worse in high dimensions. — [PMC3098087](https://pmc.ncbi.nlm.nih.gov/articles/PMC3098087) (search snippet)
- Resampling (RUS/ROS/SMOTE) of LR did not improve AUROC and miscalibrated probabilities. Shifting the threshold achieved similar sensitivity and specificity. — van den Goorbergh et al., already in `ranking_and_calibration.md` ([arXiv 2202.09101](https://arxiv.org/abs/2202.09101))
- `TunedThresholdClassifierCV` (scikit-learn ≥ 1.5) tunes one decision threshold by CV and defaults to `scoring="balanced_accuracy"`, but it is **binary-only**. Multiclass prior or threshold tuning must be hand-written. — [sklearn docs](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html) [fetched]
- imbalanced-learn provides RandomOverSampler, SMOTE, BorderlineSMOTE, SVMSMOTE, ADASYN, RandomUnderSampler, BalancedBaggingClassifier, BalancedRandomForestClassifier, EasyEnsembleClassifier and RUSBoostClassifier. Samplers must sit inside `imblearn.pipeline.Pipeline` so they only touch training folds. — [imbalanced-learn API, not opened](https://imbalanced-learn.org/stable/references/index.html)
- Domain evidence: Nogueira (2026) reports naive minority oversampling hurt patient-level CirCor results. — [arXiv 2611.03654](https://arxiv.org/html/2611.03654) (from prior notes)
- In PhysioNet 2022, CAU_UMN tuned cost-sensitive class weights by random search. HearHeart used 5/3/1 weighted CE. — [Han et al. 2024, EAAI 137:109156](https://www.sciencedirect.com/science/article/pii/S0952197624013149) [fetched PDF]; HearHeart in prior notes.
- Focal loss and LDAM are neural-network losses. The prior report judged them untunable at n = 12–33 (`learning_paradigms_small_data.md`).

### Inferences
| Level | sk? | CPU | Notes |
|---|---|---|---|
| **Post-hoc logit adjustment**: an unweighted (or weighted) probabilistic model, then argmax log p̂(y\|x) − τ·log π̂_y, τ ∈ {0, 0.5, 1, 1.5, 2}, chosen on inner OOF predictions | wrapper (≈20 lines) | free (no refit; reuses OOF probabilities) | Directly targets UMS. When stacked on `class_weight="balanced"`, use τ ∈ {−0.5 … +1}, because balanced weights already apply roughly τ = 1. PCA→LDA with equal priors is already τ = 1. |
| **Per-class additive bias vector** b (one per class, coordinate ascent on inner OOF log-probabilities to maximise macro recall) | wrapper | free | Generalises the multiclass threshold. With classes of 9–40 children it overfits easily. Regularise by restricting b to τ·log π plus a single "Normal" offset. |
| class_weight ∈ {None, "balanced", sqrt-balanced (w ∝ π^−0.5)} | yes | free | Tempered weights are the loss-side equivalent of τ = 0.5. |
| BalancedBaggingClassifier(L2-LR or LDA base, 25–50 bags, under-sampling) | yes (imblearn) | moderate (×bags) | Under-sampling plus bagging also lowers variance, which is the project's actual bottleneck. Blagus & Lusa found RUS better than SMOTE in high dimensions. |
| EasyEnsemble / BalancedRandomForest / RUSBoost | yes (imblearn) | moderate | Only with tree bases, which already lost. Low priority. |
| RandomOverSampler | yes | cheap | For LR it is close to class weighting, with extra duplication noise. Little expected change. |
| SMOTE / BorderlineSMOTE / ADASYN / SVMSMOTE (k_neighbors ≤ min class − 1, so ≤ 8 for the 9-child classes) | yes | cheap–moderate | Evidence against in high dimensions. If tried at all, apply after PCA or PLS (low-dimensional), which is the only setting Blagus & Lusa found favourable. |
| Focal / LDAM | no (neural only) | — | Skip for linear models. |

- Logit adjustment needs probability-producing members: LR, LDA, PLS-DA→LR and TabPFN qualify. NSC, LinearSVC and RidgeClassifier need a softmax over decision values (an uncalibrated proxy).

### Gaps
- No PCG or audio comparison of logit adjustment vs. class weights at n < 1000 was found.
- Blagus & Lusa results were read from the abstract only.

---

## Q4. Multi-task structure: hierarchical/gated presence → attributes, ordinal grading, classifier chains, shared vs. per-task feature selection, label constraints, stacking and ensembles, calibration

### Takeaway
The project already tested a hierarchical presence-gated head for the neural model (M-hier-B 0.566 vs. M 0.590). Gating is therefore not an obvious win, but it was never tried for the linear C-simple. The cheap structural levels are:
- a shared presence gate that enforces the "all Normal or none" constraint;
- an ordinal treatment of grading (Normal < Soft < Loud);
- chain-style stacking that feeds out-of-fold attribute probabilities into the other tasks;
- soft-vote or seed-bagged ensembles across the four C-simple families.

### Cited Findings
- REPORT.md §3: M-hier-B (presence → conditional attributes) scored 0.566 vs. 0.590 for flat M, with grading 0.720 vs. 0.800.
- The PhysioNet 2022 Challenge's own voting ensembles of team outputs reached 0.790 (gradient boosting) and 0.789 (RF), vs. 0.780 for the best single entry. — [Reyna et al. 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324) (from prior notes)
- PathToMyHeart split the ternary task into two binary classifiers and found this improved weighted accuracy, a hierarchical decomposition. — [arXiv 2305.16691](https://arxiv.org/pdf/2305.16691) (search summary)
- sklearn `ClassifierChain` is for multilabel *binary* targets only. A multiclass-per-task chain must be built by hand, with `cross_val_predict` OOF probabilities appended as features. `StackingClassifier`, `VotingClassifier` and `CalibratedClassifierCV` (sigmoid, isotonic) are available. — [multiclass/multioutput docs, not opened](https://scikit-learn.org/stable/modules/multiclass.html); [calibration docs, not opened](https://scikit-learn.org/stable/modules/calibration.html) [unverified: whether temperature scaling is now in CalibratedClassifierCV]
- Ordinal LR (all-threshold and immediate-threshold) is in the `mord` package with an sklearn-style API. — [mord, not opened](https://pythonhosted.org/mord/) [unverified: maintenance and Python 3.12 compatibility]
- The Frank & Hall decomposition (K−1 binary "y > k" classifiers) can be built from any sklearn classifier. — [unverified; source not opened]
- Calibration and ranking metrics were covered in the prior "Diagnostic metrics" report. Only note here that soft voting and logit adjustment both assume roughly calibrated, comparable probabilities across members.

### Inferences
| Level | sk? | CPU | Notes |
|---|---|---|---|
| **Shared presence gate**: one binary L2-LR or LDA "murmur vs. none" on all features; if it says none, every task outputs Normal; otherwise each task predicts among its non-Normal classes (or uses p(Normal) from the gate) | wrapper | cheap | Enforces consistency. Its one presence model trains on all ~598 children, against attribute models on the ~170 murmur children, so it lowers variance for the Normal class. Risk: presence errors propagate to every task. Tune the gate threshold (or its τ) on inner OOF predictions for mean UMS. |
| Soft constraint instead of a hard gate: replace each task's p(Normal) with the gate's p(none), renormalise | wrapper | cheap | Smoother than a hard gate. |
| **Ordinal grading**: (a) Frank & Hall K−1 binary LRs; (b) mord LogisticAT; (c) regress the grade index with Ridge and cut at thresholds tuned for macro recall | (a)(c) yes, (b) third-party | cheap | Grading has 3 ordered classes. Ordinal coupling shares strength between the Soft and Loud boundaries. Plateaued grading (learning curve flat) may gain little. |
| **Chain/stacked multi-task**: level-1 = C-simple per task producing OOF probabilities (5 tasks × k classes ≈ 20 numbers); level-2 = small L2-LR per task on [level-1 probabilities of *all* tasks] (optionally plus PCA-10 of features) | manual nested | moderate (needs nested OOF inside the inner loop, or cross-fitting) | Exploits correlations between attributes (e.g. pitch–quality, timing–shape). Must use OOF probabilities from training folds only. Order effects of a true chain are avoided by stacking all tasks jointly. |
| **Soft-vote ensemble of the four C-simple families** (average calibrated probabilities, then logit adjustment) | yes (VotingClassifier soft) | cheap (sum of members) | Instead of choosing one family per fold, which adds selection variance, average them. 95–98% of predictions are already identical between C and C-simple, so expect gains of about 0.01. |
| **Seed/bootstrap bagging** of the winning pipeline (BaggingClassifier with 25–50 bootstrap or subsample draws; for L1-LR this resembles stability selection) | yes | moderate | Targets the variance limit directly. Bagging LDA/LR changes little unless features are subsampled too (max_features 0.3–0.5). |
| Shared vs. per-task feature selection: one L1 or filter selection fitted on presence (all children) and reused by every task, vs. per-task selection | wrapper | cheap | Shared selection uses 3–4× more children. Per-task selection is what C-simple does now (implicitly through L1 or PLS per task). |
| Calibration (sigmoid via CalibratedClassifierCV, inner CV) before voting or logit adjustment | yes | moderate (×cv) | Needed only for ensembles that mix families. Isotonic is too data-hungry at 9–40 per class. |

- On grading, the project's attention model M beat the linear models on AST features. A cross-family ensemble (C-simple + M probabilities) is a cheap level if M's OOF probabilities are saved per fold. It needs the same folds.

### Gaps
- No published CirCor attribute work using chains, gates or ordinal grading with linear models was found in this session. Prior notes cover the published attribute papers.

---

## Q5. Feature selection and dimension reduction (univariate filters, mRMR, stability selection, PCA, ICA, NMF, PLS, per-spot vs. pooled)

### Takeaway
PCA and PLS with few components and L1 already do most of the work. New levels worth one slot each:
- a univariate ANOVA-F or mutual-information top-k filter, cheap and a strong p >> n baseline;
- per-spot reduction (PCA or PLS within each spot, then concatenate), which respects the 4 × 835 structure;
- stability selection via bagged L1-LR.

mRMR is cheap with the third-party `mrmr_selection` package. ICA and NMF have no specific rationale here.

### Cited Findings
- Blagus & Lusa: SMOTE helps k-NN in high dimensions only after variable selection, an indirect argument for selection before distance-based or synthetic methods. — [PMC3648438](https://pmc.ncbi.nlm.nih.gov/articles/PMC3648438)
- Feature selection must happen inside each training fold, a point already established in `overfitting_and_variance.md`.
- scikit-learn offers `SelectKBest(f_classif|mutual_info_classif)`, `SelectFromModel(L1-LR)`, `PCA`, `FastICA`, `NMF` (non-negative input only, so it needs MinMax scaling, not StandardScaler), `PLSRegression` and `ColumnTransformer` for per-block transforms. The randomized-lasso stability selection estimator was removed from scikit-learn years ago, so stability selection must be hand-built (bootstrap × L1-LR × selection frequency ≥ π_thr). — [feature selection docs, not opened](https://scikit-learn.org/stable/modules/feature_selection.html) [unverified: removal version]
- Stability selection: Meinshausen & Bühlmann (JRSS-B 2010). — [unverified; not opened]
- mRMR: the `mrmr_selection` PyPI package. — [unverified; not opened]

### Inferences
| Level | sk? | CPU | Notes |
|---|---|---|---|
| SelectKBest(f_classif), k ∈ {50, 200, 800} → LR or LDA | yes | cheap | ANOVA-F is fast and stable. Combine with shrinkage LDA, where low k also removes the covariance cost. |
| SelectKBest(mutual_info_classif) | yes | moderate (kNN MI estimate on 3,340 features) | Noisy with 9–40 per class. Lower priority than F. |
| Per-spot PCA or PLS (ColumnTransformer: 4 blocks × PCA-k, k ∈ {5, 10, 20}) → LR | yes | cheap | Keeps each spot's information; resembles the group structure in Q1. |
| Per-phase or per-band pooling (average across spots, so 835 features) vs. concatenation (3,340) | wrapper | cheap | Fewer features means less variance. Loses spot-specific information, which matters for location and grade spread. |
| Stability selection (50 bootstraps × L1-LR on 50% subsamples, keep features selected ≥ 60%, then refit L2-LR) | manual | moderate | Directly reduces the selection variance seen in the L1 family. |
| mRMR top-k | third-party | moderate | Handles the redundancy between bands that F-test ignores. Evidence here is thin. |
| FastICA / NMF | yes | moderate | No rationale for these features. Skip unless the grid has spare capacity. |
| PLS components {1, 2, 3, 5} (already used; extend to 1) | yes | cheap | "Fewest components validate best" suggests checking 1 and 2. |

### Gaps
- No PCG-specific comparison of filters vs. embedded selection at this n/p was found.

---

## Q6. Hyperparameter search efficiency within nested CV (random search, Optuna TPE, successive halving)

### Takeaway
With classes of 9–40 children, the inner-CV score is noisy (a small grid already overfits selection, per the prior report). A bigger or smarter search mostly buys more selection optimism, not accuracy. Keep small fixed grids. Use successive halving only for expensive non-linear levels, where it can use `n_estimators` as the resource rather than samples. Spend the saved compute on repeated inner CV (for example 2 × 4-fold) for the linear families.

### Cited Findings
- `HalvingGridSearchCV` and `HalvingRandomSearchCV` are experimental: enable them with `from sklearn.experimental import enable_halving_search_cv`.
  - Mechanics: the resource defaults to n_samples but can be a parameter such as `n_estimators`; `factor` 3 usually works well; `min_resources` and `aggressive_elimination` control the schedule.
  - With small budgets, early rounds see very few samples. Multimetric scoring is unsupported.
  - Random search lets the budget be set independently of grid size and is not slowed by irrelevant parameters; "a small subset of parameters often drives most of the performance".

  — [scikit-learn grid search guide](https://scikit-learn.org/stable/modules/grid_search.html) [fetched]
- CAU_UMN (5th, PhysioNet 2022) used random search over features, augmentation, class weights and inference type. — [Han et al. 2024](https://www.sciencedirect.com/science/article/pii/S0952197624013149) [fetched]
- Optuna TPE has an sklearn-compatible `OptunaSearchCV` in the `optuna-integration` package. — [unverified; not opened]
- Selection-induced optimism grows with menu size (Vabalas, Cawley & Talbot). This was covered in `overfitting_and_variance.md`, which recommends small menus and simple regularised families.

### Inferences
- Halving on samples is a poor fit: with about 470 training children, the first rung would train on roughly 50–150 children, below the 9–40-per-class floor. Use `resource="n_estimators"` for LightGBM, CatBoost and bagging, or skip halving.
- Optuna TPE has no clear benefit over a 6–10-point log grid for one- or two-parameter linear models. It is only worth considering for LightGBM or CatBoost (5+ parameters). Even there, 1–2 fixed small-data configs are cheaper and less optimistic.
- Overnight budget sketch (assumption, unverified): 5 tasks × 3 partitions × 5 outer × 4 inner = 300 inner fits per configuration. A cheap level (≤2 s) costs about 10 min per configuration, so about 50 such configurations fit in 8 h on one worker. A heavy level such as TabPFN at about 60 s costs about 5 h for one configuration. Run heavy levels on the primary partition only.

### Gaps
- No published comparison of TPE vs. random vs. grid search inside nested CV at n < 500 was found.

---

## Q7. What the top-10 PhysioNet/CinC 2022 murmur teams used (models, ensembles, thresholds, aggregation) and their scores

### Takeaway
Every top-10 murmur entry was a deep network on spectrogram, envelope, wavelet or raw PCG input, scored on ternary presence (5/3/1 weighted accuracy). Tree and boosting models (RF, CatBoost, XGBoost, gradient boosting) appear only as second-stage models over demographics and aggregated outputs, and in PathToMyHeart's case that stage hurt the challenge metric. Patient-level aggregation was "max / any recording positive" for murmur. None predicted attributes, so the scores are not comparable with UMS (see prior notes). Training-to-test drops were large for some teams, which suggests overfitting at this data size.

### Cited Findings
- Official hidden-test murmur weighted accuracy (test / validation / training):

  | Rank | Team | Test | Validation | Training |
  |---|---|---|---|---|
  | 1 | HearHeart | 0.780 | 0.747 | 0.804 |
  | 2 | CUED_Acoustics | 0.776 | 0.758 | 0.817 |
  | 2 | HearTech+ | 0.776 | 0.768 | 0.836 |
  | 4 | PathToMyHeart | 0.771 | 0.768 | n/a |
  | 5 | CAU_UMN | 0.767 | 0.734 | 0.828 |
  | 6 | Care4MyHeart | 0.757 | 0.761 | 1.000 |
  | 6 | SmartBeatIT | 0.757 | 0.751 | 0.794 |
  | 8 | CeZIS | 0.756 | 0.796 | 0.904 |
  | 9 | ISIBrno-AIMT | 0.755 | 0.709 | 0.827 |
  | 9 | Murmur Mia! | 0.755 | 0.737 | 0.938 |
  | 11 | PhysioDreamfly | 0.752 | — | — |
  | 12 | Heart2Beat | 0.751 | — | — |

  — [official_murmur_scores.tsv](https://moody-challenge.physionet.org/2022/results/official_murmur_scores.tsv) [fetched]
- Method summary of the top 10 (rank murmur/outcome; input; network; murmur score / outcome cost), from Table 8 of Han et al. 2024:

  | Team | Rank | Input | Network | Score / cost |
  |---|---|---|---|---|
  | HearHeart | 1/10 | Mel-spectrogram | CNN, RandomForest | 0.78 / 12,110 |
  | CUED_Acoustics | 2/1 | Mel | RNN, HSMM, CatBoost | 0.77 / 11,144 |
  | HearTech+ | 2/9 | Mel | hierarchical multi-scale CNN | 0.776 / 12,069 |
  | PathToMyHeart | 4/17 | Mel | Bayesian ResNet, XGBoost | 0.771 / 12,637 |
  | CAU_UMN | 5/5 | Mel + peak-interval (PI) | LCNN | 0.767 / 11,933 |
  | SmartBeatIT | 6/25 | 4 envelopes | Bi-LSTM | 0.757 / 13,815 |
  | Care4MyHeart | 6/29 | wavelet | Transformer | 0.757 / 14,410 |
  | CeZIS | 8/4 | raw PCG | ResNet50-1D | 0.756 / 11,916 |
  | ISIBrno-AIMT | 9/12 | STFT | CNN-GRU | 0.755 / 12,313 |
  | Murmur Mia! | 9/28 | MFCC | CNN, gradient boosting, logistic regression | 0.755 / 14,228 |

  Also listed: Melbourne_Kangas (CNN-BiLSTM-attention + RUSBoost + RobustBoost, murmur 29th / outcome 3rd). — [Han et al., EAAI 137 (2024) 109156](https://www.sciencedirect.com/science/article/pii/S0952197624013149) [fetched PDF]
- CAU_UMN aggregation: murmur label = **maximum** of per-recording outputs; outcome = **mean**. The paper notes cost-sensitive class weights are pivotal; random search covered features, augmentation (Mixup, Cutout), class weights and inference type. Post-challenge extended model: weighted accuracy 0.816 on their test split. — [Han et al. 2024](https://www.sciencedirect.com/science/article/pii/S0952197624013149) [fetched]
- PathToMyHeart (Walker et al.): overlapping log-mel segments feed two binary Bayesian ResNet classifiers (present vs. not, unknown vs. not), aggregated to a patient label. A second model adds XGBoost with demographic and signal features; it raised accuracy (0.762 → 0.820) but lowered weighted accuracy (0.780 → 0.749). Hidden test 0.771 (the CinC program page says 0.768). Code: GitHub Benjamin-Walker/heart-murmur-detection. — [arXiv 2305.16691](https://arxiv.org/pdf/2305.16691) (search summary); [CinC #355](https://cinc.org/2022/Program/accepted/355.html)
- Covered in prior notes, not repeated: HearHeart (lightweight CNN, 5/3/1 weighted CE, 5-fold voting ensemble) and CUED (RNN + dual HSMM; present if any recording is positive, unknown if confidence < 0.65).

### Inferences
- What transfers to C-simple:
  1. Weight classes, or adjust priors, toward the metric. Every team that reported it used cost-sensitive weights.
  2. Ensemble the CV-fold models (HearHeart voted its 5-fold models; the organisers' team-vote ensemble added +0.010).
  3. Decompose hard multiclass decisions into binary or hierarchical steps (PathToMyHeart).
  4. Expect the tree stage over aggregated features to add little or hurt.
- Care4MyHeart (training 1.000 → test 0.757), Murmur Mia! (0.938 → 0.755) and CeZIS (0.904 → 0.756) show the same overfitting pattern C-simple's learning curve shows. With n of this size, lower-capacity entries with smaller gaps (HearHeart 0.804 → 0.780) ranked highest. This is suggestive only, since validation and test sets differ.

### Gaps
- Exact patient-aggregation rules and threshold tuning for HearTech+, Care4MyHeart, SmartBeatIT, CeZIS, ISIBrno-AIMT and Murmur Mia! were not extracted (papers not opened).
- What role RF (HearHeart) and CatBoost (CUED) played, murmur or outcome stage, is not confirmed from primary text; I believe CatBoost was CUED's outcome model [unverified].

### Consolidated factor-level catalogue (synthesis across Q1–Q7, for the grid designer)
Axis A, classifier family:
- Keep: L2-LR, L1-LR, PLS-DA→LR, PCA→LDA.
- Add, cheap: NSC, elastic-net LR, OAS/fixed-grid shrinkage LDA, RidgeClassifier.
- Add, moderate: group-lasso LR (if the package works on 3.12), regularised LightGBM or CatBoost (one config each), ExtraTrees.
- Add, heavy, primary partition only: TabPFN-v2 on PCA ≤ 500 (needs the user's licence token).

Axis B, imbalance:
- class_weight ∈ {None, balanced, sqrt-balanced}.
- × post-hoc logit adjustment τ ∈ {0, 0.5, 1, 1.5} (free).
- Plus BalancedBagging(LR/LDA).
- SMOTE-after-PCA as a single low-priority level.

Axis C, reduction:
- {none, ANOVA-F top-k ∈ {50, 200, 800}, per-spot PCA-k, stability-selected L1, spot-pooled 835}.

Axis D, multi-task structure:
- {independent (current), shared presence gate (hard or soft), ordinal grading, joint stacking on all-task OOF probabilities}.

Axis E, ensembling:
- {nested single-family choice (current), soft vote of the 4 families, bagged winner (25 draws, feature subsampling)}.

Axis F, search:
- Small fixed log grids; repeated inner CV for cheap levels; `n_estimators`-resource halving only for boosting.

Expected-value ordering (my inference, unverified): logit-adjustment τ, then soft-vote or bagging, presence gate, ANOVA-k + shrinkage LDA, NSC, elastic net, stacking, ordinal grading, TabPFN, boosting, SMOTE.

All levels except TabPFN, TabICL, group-lasso, mord and mrmr run in plain scikit-learn / imbalanced-learn / LightGBM / CatBoost on Python 3.12, CPU-only. Memory stays far below 5.8 GB as long as no full 3,340 × 3,340 covariance is built per worker (QDA would build one per class, so cap its workers at 1 or reduce features first).
