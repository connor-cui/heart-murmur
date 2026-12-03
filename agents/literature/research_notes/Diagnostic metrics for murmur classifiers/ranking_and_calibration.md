# Threshold-free ranking metrics and probability calibration as diagnostics for an underperforming multiclass classifier

Context these notes are written for: pediatric murmur characterization, about 570 children, 5-fold outer nested CV grouped by child; 2-3 class tasks, heavily imbalanced (e.g. Normal 465 / Soft 73 / Loud 46; attribute tasks with a large "no murmur" class and subclasses of about 10-40 cases). Models are LR (L1/L2, `class_weight='balanced'`), PLS-DA→LR, PCA→LDA with equal priors, RF and MLP. The headline score is macro recall (balanced accuracy).

Source-status legend. **[fetched]** means the page or PDF was read in this session. **[std]** means a standard, widely reproduced result from the named primary source that I did not re-read in this session. The DOI is given so the writer can check it. Derivations and recommendations of my own are kept under "Inferences".

---

## Q0 (central). How to tell "the model cannot separate the classes" from "it separates them but the decision rule, threshold or calibration is wrong"

### Takeaway
Compute out-of-fold class probabilities and look at per-class one-vs-rest AUC, pairwise one-vs-one AUC and per-class average precision (against its prevalence baseline), next to per-class recall under the current argmax rule. If a class has low AUC or AP near its prevalence, the features or the model are the problem, and no threshold, prior or calibration change will rescue it. If AUC is high but recall is low, the decision rule is wrong: shift per-class offsets or thresholds, tuned in inner CV. Calibration (intercept and slope) shows whether the probabilities themselves can be trusted. Class weighting deliberately breaks calibration while barely changing AUC.

### Cited Findings
- AUC is threshold-free. It equals the probability that a randomly chosen positive is scored above a randomly chosen negative, and ROC curves do not change when the class distribution changes. [std] — [Fawcett 2006, Pattern Recognition Letters 27:861-874](https://doi.org/10.1016/j.patrec.2005.10.010)
- Imbalance correction (random under-sampling, over-sampling, SMOTE) of logistic regression "did not lead to better AUROC" but caused "strong and systematic overestimation of the probability for the minority class". Sensitivity and specificity became more balanced, but "similar results were obtained by shifting the probability threshold instead". [fetched] — [van den Goorbergh et al. 2022, JAMIA 29(9):1525-1534 (arXiv 2202.09101)](https://arxiv.org/abs/2202.09101)
- In their ovarian-cancer case study, with 518/2695 training events (prevalence 0.192) and a test set with 140 events:
  - **AUC** was 0.79-0.80 for every model.
  - **Unadjusted LR at threshold 0.5**: sensitivity 31%, specificity 96%.
  - **Unadjusted LR at threshold 0.192**: sensitivity 71%, specificity 76%.
  - **RUS / ROS / SMOTE at threshold 0.5**: sensitivity 69-71%, specificity 74-78%.
  - **Calibration intercept**: 0.06 unadjusted against about -1.32 to -1.50 after correction. Slope 0.99 unadjusted against 0.85 after RUS.

  This is a clean real-data example of "AUC unchanged, recall fixed purely by moving the decision rule". [fetched] — [van den Goorbergh et al. 2022 (arXiv PDF, Table 1)](https://arxiv.org/pdf/2202.09101)
- A model with good AUC can still be clinically harmful if it is miscalibrated: "overestimation of risk leads to overtreatment". Poor calibration can make a model less useful than a competitor with a lower AUC. [fetched] — [Van Calster et al. 2019, BMC Medicine 17:230](https://doi.org/10.1186/s12916-019-1466-7) (full text via [Europe PMC PMC6912996](https://europepmc.org/article/PMC/PMC6912996))
- sklearn's default decision cut-offs (0.5 for `predict_proba`, 0 for `decision_function`) "are most certainly not ideal for most use cases". sklearn provides `TunedThresholdClassifierCV` to tune the cut-off by internal CV. [fetched] — [scikit-learn user guide: Tuning the decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html)

### Inferences
- **Diagnostic table**, all computed on pooled or averaged out-of-fold probabilities (see Q3 for pooling caveats):

  | Pattern for class k | Reading | Fix it points to |
  |---|---|---|
  | OvR AUC_k low (about ≤0.7), AP_k close to prevalence π_k | Model can't rank class k above the rest | Features or representation, model capacity, more data, label noise. Thresholds won't help. |
  | OvR AUC_k high (≥0.85), recall_k low, recall of the majority class high | Correct ranking, but the cut-off sits too far toward the majority | Prior or offset shift, per-class thresholds tuned in inner CV, class weights |
  | OvR AUC_k high, but one pairwise OvO AUC (k vs j) low | k is separable from most classes but confused with a specific neighbour (e.g. Soft vs Loud) | Features targeting that contrast; an ordinal model; merge or re-define classes |
  | AUC high, recall fine, calibration intercept ≠ 0 or slope ≠ 1 | Probabilities untrustworthy, decisions OK | Recalibrate only if the probabilities are reported or used; macro recall is unaffected |
  | AUC high on inner CV, low on outer fold | Overfitting or optimism | More regularization, simpler model |
- **Argmax across classes is not what OvR AUC measures.** OvR AUC_k depends only on the ranking within column k. Argmax compares columns against each other. A model can have high AUC for every column and still misassign at argmax because the column scales are mutually off. The fix is a per-class additive offset on log-probabilities (K-1 free parameters). Because that family is small, it may not reach the operating point that every OvR ROC curve individually suggests.
- **Why balanced weighting and equal priors connect directly to macro recall** (derivation; it follows from Bayes' rule). With calibrated posteriors p(k|x) and class priors π_k, the decision that maximizes expected macro recall (balanced accuracy) is argmax_k p(k|x)/π_k. This equals argmax_k p(x|k), i.e. "equal-prior" classification.
  - PCA→LDA with equal priors already implements this rule, provided the Gaussian model is reasonable.
  - LR with `class_weight='balanced'` approximately fits posteriors under effective priors of 1/K, so its argmax approximates the same rule.
  - For binary problems the rule reduces to "threshold the calibrated p at the training prevalence". This is exactly the 0.192 threshold van den Goorbergh et al. used, and it gave balanced sensitivity and specificity.
- **Practical check that separates the two failure types.** Take the out-of-fold probabilities from the unweighted model and apply argmax_k p(k|x)/π̂_k, with π̂ from the training folds. If macro recall jumps to roughly what the weighted model gets, then the unweighted model's low recall was a decision-rule problem, not a discrimination problem. If neither rule reaches the target and the AUCs are mediocre, the bottleneck is discrimination.
- **Upper bound on what any re-thresholding could achieve.** Tune offsets directly on the out-of-fold scores. The result is optimistic and must not be reported as performance, but it is a useful ceiling. If even this ceiling is poor, stop tuning thresholds.

### Gaps
- I found no single primary source that formalizes the "AUC vs recall" diagnostic table for multiclass problems. It is a synthesis of the sources above.
- I did not retrieve a source that states and proves the result that argmax p(k|x)/π_k is Bayes-optimal for balanced accuracy. It is a standard cost-sensitive result (cost of misclassifying class k ∝ 1/π_k), but it is uncited here.

---

## Q1. Multiclass ROC AUC: OvR vs OvO (Hand & Till 2001), macro vs weighted averaging, sklearn options

### Takeaway
OvR macro AUC gives one AUC per class against the pooled rest, then an unweighted mean. OvO (Hand & Till's M) averages pairwise AUCs. sklearn says OvO-macro is insensitive to class imbalance, while OvR is sensitive even with macro averaging, because the "rest" group's composition depends on the class mix. Weighted averaging weights each class by its support, so it is dominated by the majority class. For diagnosis, report per-class OvR AUC and the full pairwise OvO matrix, not only one averaged number.

### Cited Findings
- `roc_auc_score(multi_class=...)` options [fetched] — [scikit-learn roc_auc_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html):
  - `'raise'` is the default and errors on multiclass input.
  - `'ovr'` computes "the AUC of each class against the rest". It is "sensitive to class imbalance even when average == 'macro', because class imbalance affects the composition of each of the 'rest' groupings".
  - `'ovo'` computes "the average AUC of all possible pairwise combinations of classes" and is "insensitive to class imbalance when average == 'macro'".
- Averaging and input rules for multiclass AUC [fetched] — [same page](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html):
  - Multiclass AUC supports only `average='macro'` and `'weighted'`.
  - `average=None` (per-class scores) and `'micro'` are implemented only for `'ovr'`.
  - `'weighted'` weights by support (the number of true instances per label).
  - `y_score` must have shape (n_samples, n_classes), and the probabilities "must sum to 1 across the possible classes".
  - Partial AUC (`max_fpr`) is not supported for multiclass.
- sklearn cites the sources behind each option [fetched] — [same page](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html):
  - Provost & Domingos (2000) and Fawcett (2006) for OvR.
  - Hand & Till (2001) for OvO.
- Hand & Till's M measure [std] — [Hand & Till 2001, Machine Learning 45:171-186](https://doi.org/10.1023/A:1010920819831):
  - For each unordered pair (i, j), Â(i, j) = [A(i|j) + A(j|i)]/2.
  - A(i|j) is the AUC for separating class i from class j using the estimated p(i|x), computed only on instances of classes i and j.
  - M = 2/(c(c−1)) Σ_{i<j} Â(i, j).
  - Because each pairwise term uses only the two classes involved, M does not depend on class priors.
- Fawcett also describes a prevalence-weighted OvR multiclass AUC (each class's AUC weighted by its prevalence). That variant is sensitive to class distribution. [std] — [Fawcett 2006](https://doi.org/10.1016/j.patrec.2005.10.010)

### Inferences
- For Normal 465 / Soft 73 / Loud 46, weighted OvR AUC is about 81% Normal-vs-rest. It hides the minority classes, so don't use it as a diagnostic.
- Use `roc_auc_score(y, P, multi_class='ovr', average=None)` for per-class values.
- Write a short loop over class pairs, restricted to rows of those two classes, to get the OvO matrix. sklearn's `'ovo'` returns only the average.
- For a 3-class ordinal-like task (Normal < Soft < Loud), the Soft-vs-Loud pairwise AUC is the key number. A high Normal-vs-murmur AUC can mask near-chance Soft-vs-Loud separation.
- AUC on one probability column is invariant to monotone transforms of that column. Calibration or offset fixes therefore leave per-class OvR AUC unchanged. If a "fix" changes AUC, it changed the model (e.g. weighting changed the fitted coefficients), not just the decision rule.

### Gaps
- I did not re-read the Hand & Till PDF this session, so the formula above is from the well-known definition, not a fresh quote.
- I did not find a source that quantifies how much OvR-macro differs from OvO-macro at the imbalance ratios here.

---

## Q2. ROC vs PR under heavy imbalance: Saito & Rehmsmeier 2015, Davis & Goadrich 2006, and the McDermott et al. 2024 counterpoint

### Takeaway
ROC and AUC use rates (TPR, FPR) and are unaffected by prevalence. That is a strength for comparing ranking quality, but it can look reassuring when a rare class would produce many false positives per true positive. PR curves and average precision expose this. Their chance baseline equals prevalence, so AP must always be read against π_k. McDermott et al. (NeurIPS 2024) push back: AUPRC is not generally "better under imbalance", and the choice should depend on the use case. AUPRC emphasizes high-score, high-precision regions and can favour higher-prevalence subgroups. Report both, with baselines.

### Cited Findings
- Saito & Rehmsmeier, main claims [fetched] — [Saito & Rehmsmeier 2015, PLOS ONE 10(3):e0118432](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432):
  - The "visual interpretability of ROC plots in the context of imbalanced datasets can be deceptive", due to an "intuitive but wrong interpretation of specificity".
  - ROC, concentrated ROC (CROC) and cost curves are unchanged between balanced and imbalanced data, whereas PR curves change.
- Their worked example [fetched] — [same](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432):
  - The same ROC point (500 TP) corresponds to 160 FP with 1000 negatives but 1600 FP with 10,000 negatives.
  - Precision falls from 75% to 25% while the ROC curve stays the same.
- PR baseline [fetched] — [same](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432):
  - The PR baseline is y = P/(P+N), e.g. 0.5 balanced and 0.09 at 1:10.
  - A random classifier's AUC(PRC) equals P/(P+N).
- In their MiRFinder re-analysis on a test set with 111 positives and 13,444 negatives, ROC ranked one tool best, while PRC showed all tools except one had precision near random. [fetched] — [same](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432)
- Interpolation [fetched] — [same](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432):
  - PR curves need non-linear interpolation between points.
  - Joining them linearly causes errors, especially with large gaps between points.
- Davis & Goadrich 2006 [std] — [Davis & Goadrich 2006, ICML, "The relationship between Precision-Recall and ROC curves"](https://doi.org/10.1145/1143844.1143874):
  - A curve dominates in ROC space if and only if it dominates in PR space.
  - Linear interpolation in PR space is incorrect and overestimates the area.
  - An algorithm that optimizes ROC AUC is not guaranteed to optimize PR AUC.
- `average_precision_score` [fetched] — [scikit-learn average_precision_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html):
  - It computes AP = Σ_n (R_n − R_{n−1}) P_n.
  - It "is not interpolated and is different from computing the area under the precision-recall curve with the trapezoidal rule, which uses linear interpolation and can be too optimistic".
  - Multiclass supports `average` = macro, weighted, micro or None.
- McDermott et al.'s Theorem 1 [fetched] — [McDermott et al., "A Closer Look at AUROC and AUPRC under Class Imbalance", NeurIPS 2024, arXiv 2401.06091](https://arxiv.org/abs/2401.06091):
  - For a fixed dataset, "AUROC weighs all false positives equally", whereas AUPRC weighs false positives by the inverse of the model's firing rate (the probability of scoring above the threshold).
  - In plain terms, AUPRC prioritizes fixing mistakes among the highest-scored samples.
- McDermott et al.'s recommendations [fetched] — [same, v4 HTML](https://arxiv.org/html/2401.06091v4):
  - Use AUROC for context-independent model comparison, for settings with elevated false-negative cost (their example is cancer screening, where "the most important mistakes to correct occur at lower score thresholds"), and for fair comparison across subpopulations.
  - Use AUPRC for high false-positive-cost, single-group prioritization or information-retrieval settings.
  - "AUPRC provably favors higher prevalence subpopulations" under severe prevalence imbalance.
  - They argue the key differentiator "is not class imbalance at all" but the use case. Their review of over 1.5 million arXiv papers found the "AUPRC is better under imbalance" claim often lacked empirical backing or was misattributed.

### Inferences
- For a murmur screening-type use (a missed murmur is costly), McDermott's argument favours AUROC as the primary ranking diagnostic.
- AP per class, against its prevalence baseline, is still the most direct way to see whether a rare subclass (10-40 cases) is retrieved with usable precision.
- The baselines differ a lot for Normal 465 / Soft 73 / Loud 46:
  - AP baseline for Loud (OvR) ≈ 46/584 ≈ 0.08.
  - Soft ≈ 0.125.
  - Normal ≈ 0.80.
- So "AP = 0.30 for Loud" is about 4× chance, while "AP = 0.85 for Normal" is barely above chance. Always report AP alongside π_k, or as a lift (AP/π_k).
- Because macro recall is the headline score, both curves matter mainly as diagnostics.
  - The ROC curve shows which recall is reachable at which FPR for each class.
  - The PR curve shows the precision cost of pushing a rare class's recall up. Raising Loud recall via thresholds may flood it with Normal false positives. Macro recall does not penalize that, but a clinician would care.
- Use `PrecisionRecallDisplay` or step-wise AP, not trapezoidal AUC-PR (`auc(recall, precision)`), to avoid the optimistic linear-interpolation bias.

### Gaps
- I did not re-read Davis & Goadrich in full this session.
- I found no study that evaluates AUROC vs AUPRC specifically at n ≈ 10-50 positives. At that size, both PR and ROC curves are very step-like and noisy.

---

## Q3. Pooling out-of-fold scores across CV folds vs averaging per-fold AUC (Forman & Scholz 2010)

### Takeaway
Forman & Scholz name two incompatible ways to compute CV AUC. AUC_merge pools all out-of-fold scores into one ROC curve. AUC_avg averages per-fold AUCs. They recommend AUC_avg for ranking metrics, because pooling silently requires the fold models to be calibrated with one another. With very few positives per fold, though, per-fold AUC is high-variance or even undefined. So in this dataset, pooling is often the practical choice, and its calibration assumption should be checked or stated.

### Cited Findings
- Forman & Scholz on AUC_merge [fetched] — [Forman & Scholz 2010, "Apples-to-Apples in Cross-Validation Studies: Pitfalls in Classifier Performance Measurement", SIGKDD Explorations 12(1):49-57](https://www.dcc.fc.up.pt/~ines/aulas/1516/DM1/Papers/v12-1-p49-forman-sigkdd.pdf) (DOI [10.1145/1882471.1882479](https://doi.org/10.1145/1882471.1882479)):
  - AUC_merge sorts the scores from all folds into a single ROC curve. AUC_avg = (1/k) Σ AUC_i.
  - "The problem with AUC_merge is that by sorting different folds together, it assumes that the classifier should produce well-calibrated probability estimates."
  - It "will downgrade classifiers that rank well if they have poor calibration across folds".
- Their worked example [fetched] — [same](https://www.dcc.fc.up.pt/~ines/aulas/1516/DM1/Papers/v12-1-p49-forman-sigkdd.pdf):
  - Setup: 4-fold stratified CV of a linear SVM (with Platt scaling) on a task with 38 positives (2.5%).
  - Per-fold AUCs were 96%, 91%, 94% and 87%, so AUC_avg = 92%.
  - The fold models "were not calibrated with each other", so merging gave "only 80% AUC_merge".
- Their recommendations [fetched] — [same](https://www.dcc.fc.up.pt/~ines/aulas/1516/DM1/Papers/v12-1-p49-forman-sigkdd.pdf):
  - The same issue applies to ranking metrics such as Precision@20 and mean average precision: they "need to be computed separately for each fold and then averaged".
  - If the intent is to penalize poor calibration, merging is acceptable.
  - Their conclusion: "we urge the research community to consistently use F_tp,fp and AUC_avg".
- Their caveats on F-measure and empty folds [fetched] — [same](https://www.dcc.fc.up.pt/~ines/aulas/1516/DM1/Papers/v12-1-p49-forman-sigkdd.pdf):
  - For F-measure the opposite holds: pooling TP/FP/FN counts across folds (F_tp,fp) is "by far the most unbiased" method. Averaging per-fold F (F_avg) is biased downward under imbalance, especially when a fold predicts zero positives.
  - If a fold contains no positives, its AUC is undefined. Some libraries "may fail altogether, others may silently substitute a zero or skip such folds". Stratification prevents this for single-label data.
- Pooling vs averaging trade-off [fetched, search abstracts only] — [Airola et al., tournament leave-pair-out CV, arXiv 1801.09386](https://arxiv.org/abs/1801.09386); [Parker et al. 2007, BMC Bioinformatics 8:326](https://doi.org/10.1186/1471-2105-8-326):
  - Pooling predictions from different CV rounds biases the ROC/AUC estimate.
  - Averaging gives high variance with small datasets.
  - Parker et al. report that pooling test samples across folds can lead to large biases.

### Inferences
- With 5 outer folds and 46 Loud cases, there are about 9 Loud children per test fold. With a 10-case attribute subclass there are about 2. Per-fold AUC with 2 positives takes only a handful of distinct values and is extremely noisy.
- Grouped CV (by child) can't guarantee every class appears in every fold unless `StratifiedGroupKFold` is used.
- Practical recommendation:
  - Report the pooled out-of-fold AUC as the primary number.
  - Also report the per-fold AUCs, their mean and range, as a calibration-consistency check.
  - If pooled is much lower than the per-fold mean (as in Forman's 92% vs 80%), the fold models' score scales differ.
- Which of the project's models are most exposed to fold-to-fold scale differences:
  - Raw `decision_function` scores, PLS-DA scores, RF vote fractions and MLP outputs are more exposed than unweighted LR probabilities.
  - Nested CV picks a different C or L1 strength per outer fold. Stronger regularization shrinks probabilities toward the base rate, which changes the score scale between folds even for LR.
- Macro recall from argmax is a count-based metric like accuracy, so pooling TP counts across folds is fine and preferred, following Forman's F_tp,fp logic.

### Gaps
- I did not fetch Airola et al. or Parker et al. in full. Their claims are from search snippets.
- I found no guidance specific to grouped (cluster) CV.

---

## Q4. Calibration diagnostics: reliability diagrams, Brier score and its decomposition, log loss, ECE and its flaws, calibration slope and intercept

### Takeaway
Calibration asks whether "p = 0.3" means 30% of such cases are positive. Van Calster et al. define a hierarchy: mean, weak (intercept and slope), moderate (curve) and strong. They recommend intercept and slope for small samples, because flexible calibration curves need about 200 events and 200 non-events. A minority class with 46 or fewer cases is far below that. Brier and log loss are proper scores that mix calibration with discrimination, so a lower Brier score does not imply better calibration. ECE is popular but biased and binning-dependent, and with n = 570 it is mostly noise.

### Cited Findings
- Van Calster et al.'s four levels of calibration [fetched] — [Van Calster et al. 2019, BMC Medicine 17:230](https://europepmc.org/article/PMC/PMC6912996):
  - **Mean (calibration-in-the-large):** "the average predicted risk is compared with the overall event rate".
  - **Weak:** calibration intercept (target 0) and slope (target 1).
  - **Moderate:** "estimated risks correspond to observed proportions", shown with a flexible calibration curve.
  - **Strong:** calibration for every covariate pattern, which they call "a utopic goal".
- Reading the intercept and slope [fetched] — [same](https://europepmc.org/article/PMC/PMC6912996); [van den Goorbergh 2022 Table 1](https://arxiv.org/pdf/2202.09101):
  - "A slope < 1 suggests that estimated risks are too extreme", which is typical of overfitting. A slope > 1 means risks are too modest.
  - A negative intercept means overestimation; a positive intercept means underestimation.
- How the intercept and slope are computed [fetched] — [van den Goorbergh 2022 Table 1](https://arxiv.org/pdf/2202.09101):
  - Slope: regress the outcome on the linear predictor (the logit of the predicted risk) with logistic regression, and read off the coefficient.
  - Intercept: fit the same model with the linear predictor as an offset (coefficient fixed at 1), and read off the intercept.
- Van Calster et al. on sample size and testing [fetched] — [Van Calster 2019](https://europepmc.org/article/PMC/PMC6912996):
  - For calibration curves, "a minimum of 200 patients with and 200 patients without the event has been suggested".
  - In small datasets, assessing only weak calibration is defensible.
  - They "recommend against using the Hosmer–Lemeshow test": it relies on artificial grouping, its P value is uninformative about the type and size of miscalibration, and it has low power.
- Van Calster et al. on causes and fixes [fetched] — [Van Calster 2019](https://europepmc.org/article/PMC/PMC6912996):
  - Causes of miscalibration: overfitting ("Statistical overfitting is common"), differences in population or prevalence, measurement error and temporal drift.
  - Fix: "Updating of regression-based algorithms may start with changing the intercept to correct calibration-in-the-large."
- How sklearn draws reliability diagrams [fetched] — [scikit-learn user guide: Probability calibration](https://scikit-learn.org/stable/modules/calibration.html):
  - Predictions are binned; the x-axis shows the mean predicted probability per bin and the y-axis the fraction of positives.
  - A histogram of predictions per bin accompanies the curve.
- sklearn on Brier score and log loss [fetched] — [same](https://scikit-learn.org/stable/modules/calibration.html):
  - "Strictly proper scoring rules … like brier_score_loss and log_loss assess calibration (reliability) and discriminative power (resolution) … as well as the randomness of the data (uncertainty) at the same time", per Murphy's Brier decomposition.
  - "A lower Brier loss, for instance, does not necessarily mean a better calibrated model."
  - The Brier decomposition is BS = reliability − resolution + uncertainty. [std] — Murphy 1973, J. Applied Meteorology 12:595-600, [doi:10.1175/1520-0450(1973)012<0595:ANVPOT>2.0.CO;2](https://doi.org/10.1175/1520-0450(1973)012%3C0595:ANVPOT%3E2.0.CO;2)
- Misreading Brier under imbalance [fetched] — [van den Goorbergh 2022](https://arxiv.org/pdf/2202.09101):
  - An earlier study claimed random under-sampling improved minority-class probability estimates because the class-specific Brier score was lower.
  - Van den Goorbergh et al. show this only meant the minority probabilities were closer to 1, i.e. too extreme, not well calibrated.
- How calibrated sklearn's model families tend to be [fetched] — [scikit-learn calibration guide](https://scikit-learn.org/stable/modules/calibration.html); [std] [Niculescu-Mizil & Caruana 2005, ICML](https://doi.org/10.1145/1102351.1102430):
  - **LogisticRegression** tends to be well calibrated by itself because of its canonical logit link (the "balance property"). sklearn qualifies this: unpenalized, well-specified model.
  - **Random forests** "can have difficulty making predictions near 0 and 1". Their probabilities bunch around about 0.2 and 0.9, giving a sigmoid-shaped reliability curve.
  - **Max-margin methods** show even more sigmoid distortion.
  - **Naive Bayes** pushes probabilities toward 0 and 1.
- Recalibration options in sklearn [fetched] — [scikit-learn calibration guide](https://scikit-learn.org/stable/modules/calibration.html):
  - Sigmoid (Platt) calibration is most effective for small samples. It "can be a problem for highly imbalanced classification problems, where outputs do not have equal variance".
  - Isotonic calibration needs more than about 1000 samples to avoid overfitting, and it introduces ties that can change AUC.
  - Multiclass `CalibratedClassifierCV` calibrates one-vs-rest and then renormalizes.
  - `method="temperature"` supports multiclass natively via a single softmax temperature and does not change accuracy.
- Guo et al. 2017 on neural-network calibration [fetched, abstract only] — [Guo et al. 2017, "On Calibration of Modern Neural Networks", ICML, arXiv 1706.04599](https://arxiv.org/abs/1706.04599):
  - Modern neural networks are "poorly calibrated".
  - Depth, width, weight decay and batch normalization influence calibration.
  - Temperature scaling, a one-parameter variant of Platt scaling, is surprisingly effective.
  - The ECE definition is [std] from the same paper: ECE = Σ_m (|B_m|/n)·|acc(B_m) − conf(B_m)|, over M equal-width bins of top-label confidence.
- ECE flaws [fetched, abstract and secondary summaries] — [Nixon et al. 2019, "Measuring Calibration in Deep Learning", arXiv 1904.01685](https://arxiv.org/abs/1904.01685):
  - ECE is a biased estimator of true miscalibration.
  - It only checks the top-label (maximum) probability, not the full probability vector.
  - Equal-width bins leave most bins nearly empty.
  - Nixon et al. propose adaptive (equal-mass) bins and a thresholded, all-class variant (TACE). A later survey notes TACE is still not a reliable criterion for comparing models.

### Inferences
- With Loud = 46 and Soft = 73, moderate-calibration curves per class are far below the 200/200 guideline. Use per-class OvR calibration intercept and slope, ideally with bootstrap CIs, plus a coarse reliability plot using about 5 quantile bins. Treat the plot as qualitative.
- Skip ECE, or report it only with quantile bins and a clear caveat. With 570 samples and 10-15 bins, bin-level estimates are dominated by noise.
- Use multiclass log loss on out-of-fold probabilities as one overall proper score for comparing models' probability quality, and per-class Brier with caution. Neither isolates calibration.
- What to expect from the project's models:
  - **LR with `class_weight='balanced'`:** a strongly negative calibration intercept (overestimation) for Soft and Loud, and a positive intercept for Normal. This is by design (Q5) and is not a bug if only argmax/macro recall is used.
  - **RF:** a sigmoid-shaped reliability curve.
  - **MLP:** possibly over-confident.
  - **LDA with equal priors:** equal-prior posteriors, which are miscalibrated toward the minority in the same way as balanced LR.

### Gaps
- I did not re-read the Guo et al. full text or Murphy 1973. The ECE formula and Brier decomposition are standard statements.
- I found no source giving sample-size guidance for multinomial (multiclass) calibration slope and intercept. Multinomial calibration frameworks exist (e.g. Van Hoorde et al.), but I did not retrieve them.
- I could not confirm from fetched docs which sklearn version accepts multiclass input to `brier_score_loss`.

---

## Q5. How class weighting or resampling deliberately miscalibrates probabilities (van den Goorbergh et al. 2022)

### Takeaway
Re-weighting or resampling the minority class shifts the fitted intercept (or the class offsets) toward the minority class. Ranking (AUC) stays essentially unchanged, while the minority probabilities become systematically too high. The improvement in recall comes entirely from this shift, so the same recall can be obtained from an unweighted, well-calibrated model by moving the threshold. That route keeps the probabilities interpretable.

### Cited Findings
- All three resampling corrections (RUS, ROS, SMOTE) produced "strong overestimation of the probability to belong to the minority class", "but not … better discrimination". [fetched] — [van den Goorbergh et al. 2022](https://arxiv.org/abs/2202.09101)
- Their simulation results [fetched] — [van den Goorbergh 2022](https://arxiv.org/pdf/2202.09101):
  - Median calibration intercepts after correction were −4.5 or lower at a 1% event fraction, −2.1 or lower at 10%, and −0.7 or lower at 30%. Unadjusted models were between −0.05 and 0.03.
  - SMOTE and ROS gave slopes below 1 (too-extreme probabilities). RUS made overfitting worse.
  - At a 1% event fraction with threshold 0.5, unadjusted models had median sensitivity 0% and specificity 100%. Imbalance correction or threshold shifting both gave balanced results.
- Logistic recalibration of the corrected models on the original (imbalanced) development data restored median intercepts to between −0.07 and 0.03. The authors note that "class imbalance correction followed by recalibration is only worth the effort if imbalance correction leads to better discrimination". [fetched] — [van den Goorbergh 2022](https://arxiv.org/pdf/2202.09101)
- Miscalibrated (overestimated) risks reduced net benefit, which became negative at thresholds ≥0.3 in the case study. This is how overtreatment shows up in a decision analysis. [fetched] — [van den Goorbergh 2022](https://arxiv.org/pdf/2202.09101)
- "Outcome imbalance is not a problem in itself, and imbalance correction may even worsen model performance." [fetched] — [van den Goorbergh 2022](https://arxiv.org/abs/2202.09101)
- Their study covers resampling with standard and ridge LR. The authors "anticipate that risk miscalibration will remain present regardless of type of model or imbalance correction technique, unless the models are recalibrated". [fetched] — [van den Goorbergh 2022](https://arxiv.org/pdf/2202.09101)

### Inferences
- **What `class_weight='balanced'` does** (derivation, not from a fetched source):
  - sklearn sets w_k = n/(K·n_k). The weighted log-likelihood is then equivalent to fitting on a sample in which every class has equal total weight.
  - For a well-specified multinomial LR, the fitted posteriors therefore correspond to priors π'_k = 1/K. In log-odds form, log p_w(k|x) − log p_w(j|x) ≈ log p(k|x) − log p(j|x) − log(π_k/π_j).
- **Correcting back to calibrated probabilities:** p(k|x) ∝ p_w(k|x)·π_k, then renormalize. This is the known-prior version of the Saerens et al. (2002) adjustment (Q6).
- **Decision rule implied:** argmax of p_w ≈ argmax of p(k|x)/π_k. That is the rule that targets balanced accuracy (macro recall). It is why balanced weights help macro recall, and why unweighted argmax favours Normal.
- With L1/L2 penalties and small minority counts, weighting is not exactly an intercept shift. It also changes the coefficients, because minority samples get more influence on the penalized fit. So weighted and unweighted LR can differ slightly in AUC, in either direction. The van den Goorbergh simulations found no AUC gain from correction, and losses with RUS.
- **For this project:**
  - If the deliverable is macro recall, balanced weights and equal-prior LDA are legitimate decision-rule choices.
  - If any probability is reported (e.g. "probability of loud murmur"), either recalibrate (prior-correct, or Platt/temperature-scale on inner-CV predictions) or use an unweighted model with a tuned decision rule.
  - Do not judge calibration of a weighted model against observed prevalence without saying the miscalibration is intended.

### Gaps
- van den Goorbergh et al. studied resampling (RUS, ROS, SMOTE), not `class_weight` itself. The extension to class weights is my derivation; it is also covered in the later Carriero et al. 2024 follow-up (arXiv 2404.19494), which I did not read.
- I did not find a source that quantifies the weighting effect for RF or MLP specifically.

---

## Q6. Threshold and decision-rule diagnostics: weighted vs unweighted argmax, prior-shift correction, per-class thresholds tuned by inner CV without leakage

### Takeaway
For multiclass problems, "threshold moving" means adding per-class offsets to the log-probabilities, or equivalently dividing the probabilities by per-class weights, before argmax. The offsets are fit in inner CV on training data only. sklearn's `TunedThresholdClassifierCV` handles only the binary case. It is still a useful template for binary attribute tasks and shows the anti-leakage rule: never tune the threshold on the data used to train the classifier or to report performance. Prior correction (Saerens et al. 2002) is the principled no-tuning baseline.

### Cited Findings
- `TunedThresholdClassifierCV` [fetched] — [scikit-learn TunedThresholdClassifierCV API](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html):
  - It is a "Classifier that post-tunes the decision threshold using cross-validation", and "the tuning is done by optimizing a binary metric".
  - Defaults: `scoring='balanced_accuracy'` and `cv=None`, meaning 5-fold stratified K-fold. `refit=True` refits on the whole training set after the threshold is chosen, and `thresholds=100` sets the number of candidate thresholds.
  - It was added in v1.5. The docs do not document any multiclass support.
- The same docs on leakage and fixed thresholds [fetched] — [scikit-learn user guide: Tuning the decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html):
  - "You should never use the same data for training the classifier and tuning the decision threshold due to the risk of overfitting."
  - `cv="prefit"` is meant "only when the provided classifier was already trained, and you just want to find the best decision threshold using a new validation set".
  - `FixedThresholdClassifier` sets a fixed threshold manually. Wrapping the estimator in `FrozenEstimator` prevents refitting.
- Choosing a threshold by cost [fetched] — [van den Goorbergh 2022](https://arxiv.org/pdf/2202.09101):
  - A probability threshold implies misclassification costs. Threshold t means accepting up to (1−t)/t false positives per true positive, e.g. 9 at t = 0.1.
  - "The problem then shifts from class imbalance to probability calibration": a threshold only means what it should if the probabilities are calibrated.
  - The authors cite Wynants et al. 2019, "Three myths about risk thresholds for prediction models", BMC Medicine 17:192.
- Saerens et al.'s prior adjustment [fetched, abstract-level] — [Saerens, Latinne & Decaestecker 2002, Neural Computation 14(1):21-41](https://doi.org/10.1162/089976602753284446) (PDF: [ULB repository](https://dipot.ulb.ac.be/dspace/bitstream/2013/68391/1/Decaestecker_NeuralComp02.pdf)):
  - A classifier's posterior estimates reflect its training priors.
  - When the priors are known, posteriors are re-weighted by the ratio of new to old priors and renormalized.
  - When the priors are unknown, an EM procedure estimates them and adjusts the outputs together, and the paper reports accuracy gains when priors differ.

### Inferences
- **Weighted vs unweighted argmax, concretely:**
  - Unweighted LR argmax ≈ argmax p(k|x). This favours Normal (π ≈ 0.80) and maximizes accuracy, not macro recall.
  - Weighted LR, equal-prior LDA, or "unweighted LR + divide each column by π̂_k" all approximate argmax p(k|x)/π_k. That moves recall from Normal to Soft and Loud.
  - Comparing per-class recall under these three variants on the same out-of-fold probabilities shows directly how much of the recall gap is decision rule and how much is model.
- **Leak-free multiclass threshold tuning inside nested, grouped CV:**
  1. In each outer fold, use only the outer-training children.
  2. Get inner out-of-fold probabilities with a grouped inner splitter (`StratifiedGroupKFold` by child), using the same hyperparameter search already done there.
  3. Fit K−1 log-offsets b_k by maximizing inner-CV macro recall (grid or coordinate search). Start from the prior-correction solution b_k = −log π̂_k, so that tuning measures how far the data want to move from the Bayes balanced rule.
  4. Refit the model on all outer-training data and apply the fixed offsets to the outer-test probabilities.
  5. Report only outer-test macro recall.
- For the binary attribute tasks, `TunedThresholdClassifierCV(estimator, scoring='balanced_accuracy', cv=<grouped splits>)` placed inside the outer loop does exactly this. Pass the grouped inner splits explicitly. The default inner CV is stratified but not grouped, which would leak the same child across inner splits.
- **Overfitting risk:** with about 9 Loud children per outer-training inner fold, tuned offsets will be noisy. The prior-correction offset (no free parameters) or a single shared "shrink toward the prior" parameter may generalize better than K−1 free offsets. Compare them in outer CV.
- **Red flag:** if the tuned offsets differ wildly across outer folds, the threshold is fitting noise, and the out-of-fold ROC points are unstable.

### Gaps
- No fetched source documents a built-in sklearn tool for multiclass threshold or offset tuning. The procedure above is my construction.
- I did not verify how `TunedThresholdClassifierCV` routes `groups` through metadata routing. Passing explicit split indices avoids the question.
- I did not read the full Saerens et al. text, only the abstract and metadata.

---

## Q7. Confidence intervals for AUC with small positive counts (DeLong, bootstrap)

### Takeaway
With 10-46 positives per class, AUC intervals are wide: about ±0.08 at 46 positives and about ±0.17 at 10, by the Hanley-McNeil approximation at AUC ≈ 0.8. Both standard intervals are approximate there. DeLong relies on asymptotic normality, and percentile bootstrap intervals can under-cover with few events. Use a stratified bootstrap (resampling children, so grouping is respected), report how many positives underlie each AUC, and use paired comparisons (DeLong paired test, or paired bootstrap on the same resamples) when comparing models.

### Cited Findings
- The pROC `ci.auc` documentation describes the two common methods [fetched, search snippet] — [pROC ci.auc documentation](https://search.r-project.org/CRAN/refmans/pROC/html/ci.auc.html):
  - DeLong: variance per DeLong et al. (1988), computed with the Sun & Xu (2014) algorithm, and the CI built with a normal quantile.
  - Bootstrap (the default): 2000 stratified replicates.
- DeLong's method [std] — [DeLong, DeLong & Clarke-Pearson 1988, Biometrics 44:837-845](https://doi.org/10.2307/2531595):
  - A nonparametric variance and covariance of AUC based on U-statistic structural components.
  - It allows paired comparison of correlated AUCs computed on the same cases.
- Small-sample coverage concerns [fetched, search abstracts] — [Noma et al., arXiv 2005.01457](https://arxiv.org/abs/2005.01457); [BMC Med Res Methodol 2015, s12874-015-0025-y](https://doi.org/10.1186/s12874-015-0025-y):
  - Conventional (including DeLong-based) intervals for the C-statistic can under-cover.
  - The ordinary bootstrap has finite-sample problems with small or sparse data.
  - Bootstrap AUC intervals did not always hold nominal error at small sample sizes and high accuracies.
- The Hanley-McNeil approximation [std] — [Hanley & McNeil 1982, Radiology 143:29-36](https://doi.org/10.1148/radiology.143.1.7063747):
  - SE(A) = sqrt{[A(1−A) + (n₁−1)(Q₁−A²) + (n₀−1)(Q₂−A²)]/(n₁n₀)}, where Q₁ = A/(2−A) and Q₂ = 2A²/(1+A).

### Inferences
- **Illustrative AUC uncertainty** (my arithmetic with the Hanley-McNeil formula at A = 0.80):
  - Loud vs rest (n₁ = 46, n₀ = 538): SE ≈ 0.040, a 95% CI of about ±0.08.
  - A 10-case subclass vs about 560 others: SE ≈ 0.085, a 95% CI of about ±0.17.
  - So an AUC of 0.80 on 10 positives cannot be distinguished from 0.65 or 0.95. Differences between models of less than about 0.05-0.10 on these classes are not interpretable without paired tests.
- **Bootstrap for this design:**
  - Resample children (clusters), stratified by class, from the pooled out-of-fold predictions.
  - Recompute per-class AUC, AP, macro recall, and calibration intercept and slope on each replicate.
  - Use the same replicates for every model to get paired differences.
  - This does not capture the variance from refitting models. Repeated outer CV with different seeds adds that.
- With about 2 positives per fold, per-fold AUC CIs are meaningless. This is another reason to pool (Q3) and bootstrap the pooled predictions.

### Gaps
- I found no primary simulation study that compares DeLong vs bootstrap coverage at exactly 10-50 positives. A University of Washington thesis on rare-event AUC appeared in search, but I could not read its results.
- I did not retrieve the Sun & Xu (2014) fast DeLong paper or a Python implementation reference. scikit-learn has no built-in AUC CI.
