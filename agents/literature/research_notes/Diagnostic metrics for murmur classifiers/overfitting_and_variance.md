# Overfitting, underfitting, variance and selection-optimism diagnostics for small-sample nested-CV classifiers

Context assumed throughout: ~570 children / 598 records, ~3,340 hand-made features (or 4 x 768-dim embeddings), 5-fold outer x 4-fold inner nested CV grouped by child, 2-3 imbalanced classes (smallest ~10-40 cases), inner CV picks one pipeline per task from a menu (60 pipelines / 13 families, or 17 setups / 4 families), metric = macro recall. Several pre-declared comparisons "failed" with differences within +/-0.03 and CIs of about +/-0.03-0.05.

Source-access note: Varma & Simon (via Europe PMC full text), Tibshirani & Tibshirani (arXiv PDF), Ojala & Garriga (JMLR PDF), Bates/Hastie/Tibshirani (arXiv PDF), Vabalas et al. (PLOS ONE) and the scikit-learn docs were read in full or in the relevant sections. Cawley & Talbot 2010 was read at abstract level only. Nadeau & Bengio 2003 and Bouckaert & Frank 2004 primary texts were NOT retrievable (Springer paywall / dead Waikato link); claims about them are flagged.

---

## 1. Train vs inner-validation vs outer-test gaps: what each gap means

### Takeaway
There are three scores per outer fold and two gaps. Train minus inner-validation is ordinary fitting optimism (overfitting of parameters). Inner-best-validation minus outer-test is selection optimism (overfitting of the choice of pipeline). Read together with the absolute level, they separate underfitting (all three low and close) from overfitting (train much higher than validation) from selection optimism (inner-best clearly above outer).

### Cited Findings
- scikit-learn's reading rule for training vs validation score: "If the training score and the validation score are both low, the estimator will be underfitting. If the training score is high and the validation score is low, the estimator is overfitting and otherwise it is working very well. A low training score and a high validation score is usually not possible." — [scikit-learn User Guide, Validation curves](https://scikit-learn.org/stable/modules/learning_curve.html)
- scikit-learn warns that a validation score used to pick hyperparameters is itself biased: once hyperparameters are optimized on a validation score, "the validation score is biased and not a good estimate of the generalization any longer"; a separate test set (the outer fold) is needed. — [scikit-learn User Guide, Validation curves](https://scikit-learn.org/stable/modules/learning_curve.html)
- The inner-best score is biased downward in error (upward in accuracy/recall) because the chosen setting "was chosen because it minimizes CV(theta)"; the bias Err - CV(theta-hat) "is likely to be positive". — [Tibshirani & Tibshirani 2009, Ann. Appl. Stat. (arXiv:0908.2904)](https://arxiv.org/abs/0908.2904)
- Cawley & Talbot argue that the variance of the model-selection criterion (not just its bias) is what allows "over-fitting" at the model-selection stage, and that the resulting performance degradation is "often comparable in magnitude" to the differences between learning algorithms. — [Cawley & Talbot 2010, JMLR 11:2079-2107](https://jmlr.org/papers/v11/cawley10a.html)
- CV fits models on n(K-1)/K samples, so even a perfectly honest CV estimate is slightly pessimistic relative to a model refit on all n (sample-size bias); in the parametric regime this bias is O(1/n) and "negligible compared to the variance", but in sparse high-dimensional regimes "the bias here may be appreciable". — [Bates, Hastie & Tibshirani 2023, JASA (arXiv:2104.00673), Sec. 3.3](https://arxiv.org/abs/2104.00673)

### Inferences
- Diagnostic table (per task, averaged over outer folds, and per fold):
  - Train >> inner-val, inner-val approx outer: classic overfitting of the fitted model but honest selection. Fix: more regularization, fewer features (in-fold selection, PCA/PLS), simpler family.
  - Train approx inner-val approx outer, all low: underfitting / weak signal. Fix: better features or more capacity; more data will not help much (see Section 5).
  - Inner-best >> outer (e.g. > 0.03-0.05 macro recall consistently across folds): selection optimism. Fix: shrink the candidate menu, regularize the selection (one-SE rule, prefer simpler pipelines on ties), or average/ensemble instead of picking.
  - Outer fold scores vary widely around a mean close to inner-best: high variance from small test folds; fix is repeated CV / more partitions for evaluation, not a different model.
- For a regularized linear model on p >> n data, a training macro recall near 1.0 is expected and by itself is not alarming; the train gap only becomes diagnostic when compared across settings (validation curve) rather than in absolute terms.
- Typical sizes: no source gave a general "typical" train-val gap; the selection-gap sizes found are in Section 2.

### Gaps
- I found no primary source giving typical train-vs-validation gap sizes for small clinical datasets; this depends heavily on model family (trees and kNN reach ~100% training accuracy by construction).

---

## 2. Optimism of model selection: inner-best vs outer score, menu size, and the Tibshirani & Tibshirani correction

### Takeaway
Reporting the best inner-CV score of a menu of pipelines overstates performance; on pure-noise p >> n data the overstatement reached 8-12 percentage points of error on average (Varma & Simon, n=40) and the bias grows with menu size and with p/n. Nested CV removes it (near-unbiased). Tibshirani & Tibshirani give a free correction from fold-level curves; the bias matters mainly when p >> n and differs by classifier, so comparing raw min-CV scores across families is misleading.

### Cited Findings
- Varma & Simon null simulations: >=1000 datasets of 40 samples (20/class) and 6000 features; true error 50%. Tuning shrunken centroids (Delta 0.01-1, 10-fold CV) and reporting the same CV error gave mean CV estimate 37.8% vs true 50.0% (mean bias -12.2%); 18.5% of datasets had CV error <30% and 22.2% had bias >20 points. For SVM (C and gamma grid, LOOCV, 3 features by t-statistic) mean CV estimate 41.7% vs true 50.0% (bias -8.3%), with 25.3% of datasets biased by >20 points. — [Varma & Simon 2006, BMC Bioinformatics 7:91 (Europe PMC full text)](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1397873/fullTextXML); DOI page [10.1186/1471-2105-7-91](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-7-91)
  - Note: the share of SVM datasets with CV error <30% is reported as 38% in the abstract but 22.2% in Table 1; the paper does not reconcile these. — [Varma & Simon 2006](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1397873/fullTextXML)
- Varma & Simon nested CV: shrunken centroids on null data gave mean nested-CV estimate 54.2% vs true 50.0% ("almost unbiased", slightly pessimistic); SVM on data with signal gave 35.3% vs true 32.0%. Recommendation: every step, including parameter tuning, must be repeated inside each CV loop; "A nested CV procedure provides an almost unbiased estimate of the true error." — [Varma & Simon 2006](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1397873/fullTextXML)
- Tibshirani & Tibshirani bias estimate: with e_k(theta) the error curve on fold k and theta-hat the overall CV minimizer, Bias-hat = (1/K) * sum_k [ e_k(theta-hat) - e_k(theta-hat_k) ], where theta-hat_k minimizes e_k. Adjusted estimate = CV(theta-hat) + Bias-hat (= 2 CV(theta-hat) - mean_k e_k(theta-hat_k) for equal folds). It "requires no new model fitting", and the SE of the mean over folds gives an approximate SD. — [Tibshirani & Tibshirani 2009, arXiv:0908.2904 Sec. 3](https://arxiv.org/abs/0908.2904)
- Tibshirani & Tibshirani simulations (Gaussian features, 2 balanced classes, 10-fold CV, 100 reps): in p < n (n=400, p=100) the min-CV error was close to test error (e.g. LDA no-signal 0.503 vs 0.5). In p >> n (n=40, p=1000) no-signal, nearest shrunken centroids had min CV error 0.384 vs true 0.5, and the adjusted estimate was 0.511. — [Tibshirani & Tibshirani 2009, Table 1](https://arxiv.org/abs/0908.2904)
- Their conclusion: "the bias itself is only an issue when p >> N and its magnitude varies considerably depending on the classifier. For this reason, it can be misleading to compare the CV error rates when choosing between models (e.g., choosing between NSC and SVM)". The correction overshot (too large) for KNN and GBM at n=40 with 10-fold CV (4 cases per fold); 5-fold CV improved it. They prove E[Bias] >= 0 under no signal for 0-1 loss. — [Tibshirani & Tibshirani 2009, Secs. 4-6](https://arxiv.org/abs/0908.2904)
- Vabalas et al. (Gaussian-noise data, N = 20-1000): non-nested K-fold CV with tuning/feature selection on pooled data gave accuracy "considerably higher than the theoretical chance level of 50%", largest at small N but "still present at N = 1000"; bias increased with more features, a larger SVM hyperparameter grid, and more folds. Nested CV and train/test split were not significantly different from 50% at ~96.5% of sample sizes. "Nesting feature selection is more important than parameter tuning to avoid overfitting." — [Vabalas, Gowen, Poliakoff & Casson 2019, PLOS ONE 14(11):e0224365](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0224365)
- Vabalas toy example: N=10, 2 features, tuning on pooled data gave 81% validation accuracy on pure noise vs 50% with independent validation. Survey of 55 autism ML studies: log10 sample size vs reported accuracy r = -0.70 (smaller studies report higher accuracy). — [Vabalas et al. 2019](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0224365)
- Counterpoint on when the bias matters for *choosing* (not reporting): Wainer & Cawley compared nested vs "flat" (single-loop) CV over 12 algorithms on 115 real binary datasets and found the flat procedure usually picks an algorithm of similar practical quality, provided the algorithms have relatively few hyperparameters. — [Wainer & Cawley 2021, Expert Systems with Applications 182 (UEA repository)](https://ueaeprints.uea.ac.uk/id/eprint/80048); preprint [arXiv:1809.09446](https://arxiv.org/abs/1809.09446)

### Inferences
- How menu size inflates optimism (back-of-envelope, not from a source): if M candidates had identical true performance and independent inner-CV estimates with SD s, the expected best is roughly s * sqrt(2 ln M) above the truth. With s ~ 0.03-0.05 macro recall (plausible at this n with 10-40-case classes), M = 60 gives up to ~0.09-0.14 and M = 17 up to ~0.07-0.12. Real candidates are highly correlated (same features, similar families), so actual optimism is much smaller, but the direction holds: 60 -> 17 candidates should shrink optimism, and 4 families vs 13 shrinks it more than the raw count suggests because between-family estimates are less correlated.
- What to compute here: for each outer fold, (inner-best macro recall of the selected pipeline) - (outer macro recall). Its mean across folds is the empirical selection optimism of the whole procedure; compare it between the 60-pipeline and 17-setup menus. Also compute the Tibshirani & Tibshirani Bias-hat inside each outer fold from the 4 inner-fold curves as a cheap cross-check.
- Because nested CV already makes the reported outer score honest, selection optimism does not bias the headline number; what it costs is *performance* (selection by noise picks a worse pipeline than the best fixed one) and it inflates the inner numbers people are tempted to quote.
- Tibshirani & Tibshirani's warning about comparing raw CV minima across families applies directly to "which family won" tables built from inner scores.

### Gaps
- Cawley & Talbot's specific remedies (e.g. regularizing the selection criterion, Bayesian hyperparameter integration) could not be confirmed from the full text in this session; only the abstract was read.
- No source quantified optimism as an explicit function of menu size M for correlated pipelines.

---

## 3. Selection instability across outer folds, and hyperparameters at the grid edge

### Takeaway
If the inner loop picks a different family or hyperparameter in each outer fold, the selection criterion is too noisy to discriminate the candidates; this is a variance symptom (Cawley & Talbot's mechanism) and points to fewer candidates, a tie-breaking rule toward simpler models, or ensembling. A selected value pinned at the grid edge means the grid does not contain the optimum.

### Cited Findings
- Cawley & Talbot: a model-selection criterion with non-negligible variance can be over-fitted, and this applies to any procedure optimizing a criterion over a finite sample (CV, Bayesian evidence, bounds). — [Cawley & Talbot 2010, JMLR](https://jmlr.org/papers/v11/cawley10a.html)
- Tibshirani & Tibshirani's correction itself relies on fold-to-fold disagreement: theta-hat_k (fold-k minimizer) differing from theta-hat (pooled minimizer) is exactly what produces a positive bias estimate. — [Tibshirani & Tibshirani 2009](https://arxiv.org/abs/0908.2904)
- Vabalas et al. found larger SVM hyperparameter grids increased non-nested CV bias, i.e. more choices give more room to fit noise. — [Vabalas et al. 2019](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0224365)
- Wainer & Cawley's "flat CV is fine" result is conditioned on algorithms having relatively few hyperparameters. — [Wainer & Cawley 2021](https://ueaeprints.uea.ac.uk/id/eprint/80048)

### Inferences
- Compute per task: (a) the number of distinct families and distinct pipelines chosen across the 5 outer folds (and across repeats if repeated); (b) for each outer fold, the inner-score gap between the winner and the runner-up, compared with the inner-fold SD. If the winner's margin is usually inside one SE, selection is effectively random among near-ties.
- Reading: stable choice + small outer spread = the procedure is well-determined. Unstable choice + similar outer scores whichever is chosen = candidates are interchangeable (prune the menu; prefer the simplest; or average them). Unstable choice + outer score drops when certain pipelines are chosen = selection noise is costing performance (shrink the menu, add a one-SE-to-simpler rule).
- Grid edge: if the regularization strength chosen is at the most-regularized end in most folds, extend the grid (the model wants more shrinkage, i.e. overfitting risk); if at the least-regularized end, extend the other way (underfitting / signal is strong). Flag the fraction of folds hitting an edge.

### Gaps
- No primary source found giving a quantitative threshold for "too unstable" (e.g. how many distinct winners out of 5 folds is acceptable).

---

## 4. Per-fold spread, repeated CV, corrected tests and honest CIs

### Takeaway
The SD of 5 outer-fold scores understates real uncertainty because folds share training data; naive CV intervals can miss far more often than nominal. Repeating the outer partition with different seeds separates "model difference" from "split noise"; comparisons across repeats should use a corrected resampled t-test (Nadeau & Bengio) rather than a naive t-test, and Bates et al.'s nested-CV variance estimator gives intervals with near-correct coverage at ~1.6x the naive width in a p >> n example.

### Cited Findings
- Bates et al.: CV does not estimate the error of the model fit on your data but "the average prediction error of models fit on other unseen training sets drawn from the same population". — [Bates, Hastie & Tibshirani 2023, arXiv:2104.00673](https://arxiv.org/abs/2104.00673)
- Naive CV intervals ignore correlation between fold errors, so the variance estimate is too small. In their example (n = 90, p = 1000, L1-logistic, Bayes error 20%), intervals with nominal 10% miscoverage had 31% miscoverage; the variance was ~2.65x too small, so intervals needed to be ~1.6x wider. Nested CV gave coverage near nominal even where naive intervals had "miscoverage rates two to three times larger than the nominal rate". — [Bates et al. 2023, Sec. 1.1 and abstract](https://arxiv.org/abs/2104.00673)
- Bengio & Grandvalet (2004) proved there is no unbiased estimator of the variance of K-fold CV from a single CV run (as summarized by Bates et al.). — [Bates et al. 2023, Sec. 4](https://arxiv.org/abs/2104.00673); original: [Bengio & Grandvalet 2004, JMLR 5:1089-1105](https://www.jmlr.org/papers/v5/grandvalet04a.html) (URL not opened in this session; citation details are from Bates et al.'s reference list)
- Bates et al. ran NCV with 200 random splits; it used "about 1000 times more model fits" than standard CV. Naive CV in an OLS setting had poor coverage "until n is 400", and the NCV/CV width ratio is "not that large for samples sizes of n = 100 or greater". — [Bates et al. 2023, Secs. 5-6](https://arxiv.org/abs/2104.00673)
- Bates et al. note CV is usually used to compare models, and that comparing two models is "a statistically easier task than estimating the prediction error" (citing Yang 2007; Wager 2020). — [Bates et al. 2023, Sec. 1](https://arxiv.org/abs/2104.00673)
- Nadeau & Bengio 2003 (Machine Learning 52:239-281) introduced the corrected resampled t-test, which inflates the variance of the mean of J resampled differences by (1/J + n_test/n_train) instead of 1/J to account for overlapping training sets. [Primary text not retrieved here; formula from my prior knowledge, matched by the implementation in the correctR package.] — [Nadeau & Bengio 2003, DOI](https://link.springer.com/article/10.1023/A:1024068626366); implementation: [correctR resampled_ttest.R](https://github.com/hendersontrent/correctR/blob/HEAD/R/resampled_ttest.R)
- Bouckaert & Frank 2004 define replicability as how strongly a test's outcome depends on the particular random partitioning; low replicability means the conclusion flips with the seed. They compared popular tests empirically; a later paper reports they recommend the Nadeau-Bengio-corrected r-times-repeated k-fold CV test for best replicability. [Recommendation taken from a secondary description; primary text not retrieved.] — [Bouckaert & Frank 2004, PAKDD, LNCS 3056 (Waikato repository record)](https://researchcommons.waikato.ac.nz/handle/10289/1451)
- Raschka recommends nested CV and the combined 5x2cv F-test for algorithm comparison on small datasets and discourages the holdout method for small data. — [Raschka 2018, arXiv:1811.12808](https://arxiv.org/abs/1811.12808)
- Vabalas et al. recommend reporting confidence intervals because estimates were "highly variable at small sample sizes". — [Vabalas et al. 2019](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0224365)

### Inferences
- What to compute: repeat the full 5x4 nested CV with R different outer seeds (R = 5-10 is the usual repeated-CV range; R x 5 = 25-50 outer fits). For each task report (i) the within-repeat SD of the 5 fold scores, (ii) the SD of the repeat-level means across seeds. If (ii) is comparable to the effect you are trying to detect (~0.03), single-partition comparisons cannot be trusted.
- For "is A better than B": use the same partitions for A and B (paired), take the R x 5 fold-level differences, and apply the Nadeau-Bengio correction with n_test/n_train = 1/4 for 5-fold. The correction roughly multiplies the naive variance of the mean by (1 + J*0.25) -> for J = 25 the variance grows ~7x, i.e. the SE ~2.6x; this is why naive repeated-CV t-tests look "significant" too easily.
- Bates et al.'s n = 90, p = 1000 example is closest to this project's regime (p >> n, sparse/regularized linear model); expect naive fold-SD-based CIs to be too narrow by roughly 1.5x unless using NCV-style or bootstrap-of-subjects intervals.
- Grouping: all repeats and bootstraps must resample children, not recordings (598 records / ~570 children).

### Gaps
- Did not retrieve primary text of Nadeau & Bengio 2003 or Bouckaert & Frank 2004 to quote type-I error and replicability figures directly.
- Bates et al. study binary loss / MSE; no source here addressed macro recall over imbalanced multiclass specifically.

---

## 5. Learning curves: will more data or more capacity help?

### Takeaway
Plot training and validation score against training-set size (inside the outer training folds, grouped by child). Curves that have converged at a low level mean more data will not help (bias / underfitting; improve features or capacity). A persistent gap that is still closing means more data would help (variance / overfitting; meanwhile regularize).

### Cited Findings
- A learning curve shows "the validation and training score of an estimator for varying numbers of training samples" and is "a tool to find out how much we benefit from adding more training data and whether the estimator suffers more from a variance error or a bias error." — [scikit-learn User Guide, Learning curve](https://scikit-learn.org/stable/modules/learning_curve.html)
- Converged-low example (Naive Bayes): both scores "converge to a value that is quite low with increasing size of the training set. Thus, we will probably not benefit much from more training data." Gap example (SVM): "for small amounts of data, the training score of the SVM is much greater than the validation score. Adding more training samples will most likely increase generalization." — [scikit-learn User Guide](https://scikit-learn.org/stable/modules/learning_curve.html)
- scikit-learn: collect more data only "if the true function is too complex to be approximated by an estimator with a lower variance." — [scikit-learn User Guide](https://scikit-learn.org/stable/modules/learning_curve.html)
- Vabalas et al.: on discriminable simulated data (50 features, 10 informative), nested-CV and train/test accuracy plateaued at ~77% around N ~ 700, illustrating a curve that flattens below 100%. — [Vabalas et al. 2019](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0224365)
- A related diagnostic, the validation curve, varies one hyperparameter instead of n and uses the same reading rule (both low = underfit; train high, val low = overfit). — [scikit-learn User Guide](https://scikit-learn.org/stable/modules/learning_curve.html)

### Inferences
- Practical recipe here: use `learning_curve` / `LearningCurveDisplay` with a `GroupKFold` CV (pass `groups=child_id`) and train sizes like 20%, 40%, 60%, 80%, 100% of an outer training fold, ideally for the one fixed pipeline you present (not re-selecting each time, or the curve mixes selection noise in). Use macro recall as `scoring`.
- With the smallest classes at 10-40 cases, the low end of the curve will have only a handful of minority cases per fold; the minority-class recall component will be very noisy. Use stratified-by-group splits and repeat.
- Extrapolation: if the validation curve is still rising with slope ~ +0.02 per +20% data at the right end, a doubled dataset could plausibly help; if flat over the last two points, invest in features (e.g. better segmentation, embeddings) rather than data.

### Gaps
- No source here addressed learning curves with nested selection or with grouped data specifically; no source gave quantitative rules for extrapolating learning curves.

---

## 6. Minimum detectable difference and power: "failed to beat" vs "underpowered"

### Takeaway
With ~570 children and minority classes of 10-40 cases, the uncertainty in macro recall is dominated by the smallest class, and a paired difference of 0.03 is well below what this design can reliably detect. A non-significant comparison is therefore mostly evidence of low power, not of equivalence or inferiority; pre-declared comparisons should report the CI of the paired difference and state the minimum detectable difference.

### Cited Findings
- Bates et al.: naive CV intervals are too narrow; honest intervals in a p >> n, n = 90 example are ~1.6x wider. Wider honest intervals directly raise the minimum detectable difference. — [Bates et al. 2023](https://arxiv.org/abs/2104.00673)
- Cawley & Talbot: selection-induced performance changes are "comparable in magnitude to differences in performance between learning algorithms", so small between-method differences are easily swamped. — [Cawley & Talbot 2010](https://jmlr.org/papers/v11/cawley10a.html)
- Bates et al. (citing Yang 2007; Wager 2020): comparing two models is statistically easier than estimating absolute error, which is the rationale for paired differences rather than comparing two separate CIs. — [Bates et al. 2023](https://arxiv.org/abs/2104.00673)
- Raschka recommends paired tests (5x2cv F-test, nested CV) and bootstrap uncertainty estimates for small-data comparisons. — [Raschka 2018](https://arxiv.org/abs/1811.12808)

### Inferences
- Rough arithmetic (mine, not from a source): recall on a class of n_c cases with recall r has SE ~ sqrt(r(1-r)/n_c). For n_c = 30, r = 0.6: SE ~ 0.089. Macro recall over 3 classes = mean of the three recalls, so its SE = (1/3) sqrt(sum of variances). With classes of ~30, ~100 and ~440 and recalls 0.6/0.6/0.85, SE(macro recall) ~ 0.035, i.e. a 95% CI of about +/-0.07 for one model. That matches the order of the CIs the project observed.
- For a paired difference, the variance per class is roughly (discordant fraction)/n_c. If the two models disagree on ~15% of cases in the two smaller classes and ~10% in the large one, SE(diff) ~ 0.027, 95% CI ~ +/-0.054, and the minimum detectable difference at 80% power and alpha 0.05 is ~2.8 x SE ~ 0.075. Differences of +/-0.03 are therefore expected to "fail" even if real.
- Paired bootstrap recipe: take the out-of-fold predictions of both methods (from the same partitions), resample children with replacement B = 2000 times (stratified by class if desired), recompute macro recall for both and the difference each time; report the 2.5-97.5 percentile interval of the difference. Repeat over outer seeds and pool to include split noise. This captures test-set sampling noise but not training-set variability; the corrected resampled t-test or NCV covers the latter.
- Report pre-declared results as: "difference = d (95% CI a to b); design MDD ~ m"; and if the CI lies inside a pre-specified equivalence margin, that supports "no meaningful difference", otherwise "inconclusive".

### Gaps
- I did not find (and did not have budget to search for) a primary source specifically giving power/MDD formulas for macro recall or for comparing classifiers on ~500-subject datasets; the arithmetic above is a standard binomial approximation and should be checked by simulation on the project's own out-of-fold predictions.
- Dietterich 1998 (Neural Computation, approximate tests for comparing classifiers, origin of 5x2cv) was not retrieved.

---

## 7. Permutation tests and null-label controls for leakage

### Takeaway
Re-run the whole nested pipeline with shuffled labels (permuted within the grouping structure). Under correct nesting the permuted macro recall should sit at chance (1/number of classes for macro recall); a permuted score clearly above chance signals leakage (feature selection, scaling, or child-level leakage outside the fold). Ojala & Garriga Test 1 gives the p-value; Test 2 checks whether the classifier uses feature interactions.

### Cited Findings
- Ojala & Garriga Test 1: permute labels to build randomized datasets; null = labels independent of data. Empirical p-value = (number of randomized datasets scoring as well or better + 1)/(k + 1). — [Ojala & Garriga 2010, JMLR 11:1833-1863](https://www.jmlr.org/papers/volume11/ojala10a/ojala10a.pdf); formula and implementation: [scikit-learn permutation_test_score](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.permutation_test_score.html)
- Test 1 p-values "tend to be always very low" on real data; "even a weak class structure is easily regarded as significant with Test 1" (Test 1 still rejected with 30% label noise). So passing Test 1 shows the classifier beats chance, not that it is good. — [Ojala & Garriga 2010](https://www.jmlr.org/papers/volume11/ojala10a/ojala10a.pdf)
- Test 2 permutes each feature column independently within each class; it is significant only if the classifier exploits dependencies between features. If not significant, "there might be no reason to use a complicated classifier, as simpler and faster methods, such as Naive Bayes, could provide similar accuracy". It only makes sense after Test 1 is significant. They used 1000 randomizations in experiments. — [Ojala & Garriga 2010](https://www.jmlr.org/papers/volume11/ojala10a/ojala10a.pdf)
- scikit-learn's `permutation_test_score` implements Test 1, default n_permutations = 100, p-value = (C+1)/(n_permutations+1) (best possible 1/(n+1)), and a `groups` argument that restricts shuffling to within groups and passes groups to a grouped CV splitter. — [scikit-learn permutation_test_score](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.permutation_test_score.html)
- Vabalas et al. used pure-noise data as a leakage detector: non-nested pipelines scored well above 50% on noise, nested ones did not. — [Vabalas et al. 2019](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0224365)
- Varma & Simon's null simulations play the same role: on no-signal data a correctly nested estimate is ~50% error, an incorrectly tuned one ~38-42%. — [Varma & Simon 2006](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1397873/fullTextXML)

### Inferences
- Caution on `groups` here: in scikit-learn, `groups` shuffles labels *within* each group. With child ID as group and labels constant within a child, within-group shuffling would change nothing. The right null for this project is to permute labels *at the child level* (shuffle the child -> label mapping, then propagate to that child's records), done by hand around the nested pipeline, and keep `GroupKFold` by child.
- Wrap the entire nested CV (inner selection over the full menu included) in the permutation loop; permuting only the final model misses selection leakage. With 100 permutations of a 5x4 nested run this is 100x compute; even 20-50 permutations are enough as a leakage smoke test (looking at the mean permuted score), though the p-value floor is then 1/21-1/51.
- Expected null macro recall is ~1/C (0.50 for 2 classes, 0.33 for 3) regardless of imbalance; a mean permuted macro recall of e.g. 0.40 on a 3-class task is a red flag.
- Test 2 (within-class column permutation) could tell whether nonlinear/interaction families earn their place over a linear or naive model; non-significant Test 2 supports the simpler 4-family menu.

### Gaps
- No source here addressed permutation testing around a full nested-selection pipeline with grouped/clustered data explicitly.

---

## 8. Feature-to-sample ratio (p >> n) and remedies

### Takeaway
With ~3,340 features (or 3,072 embedding dims) per ~456 training children per outer fold, p/n is ~7, squarely in the regime where selection bias and leaky feature selection are large. The evidence says: do all feature selection inside the folds, keep the hyperparameter/pipeline search small, and prefer strongly regularized or dimension-reduced models.

### Cited Findings
- Tibshirani & Tibshirani: the min-CV bias "is only an issue when p >> N" (their p >> n case was n=40, p=1000); in p < n (n=400, p=100) it was negligible. — [Tibshirani & Tibshirani 2009](https://arxiv.org/abs/0908.2904)
- Vabalas et al.: K-fold bias grew with number of features (especially with SVM-RFE) and with feature-to-sample ratio (ratios 1/3 to 20 studied); "nesting feature selection is more important than parameter tuning". They advise considering "the feature-to-sample ratio and the size of the hyperparameter search space" when judging overfitting risk. — [Vabalas et al. 2019](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0224365)
- Varma & Simon: in 40-sample, 6000-feature null data, tuning plus in-sample feature selection produced error estimates as low as <30% on pure noise for a sizeable fraction of datasets. — [Varma & Simon 2006](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1397873/fullTextXML)
- Bates et al.: in the proportional sparse regime (sparse methods with p and n large), CV's sample-size bias "may be appreciable"; their headline undercoverage example uses L1-penalized logistic regression with n=90, p=1000. — [Bates et al. 2023](https://arxiv.org/abs/2104.00673)
- Ojala & Garriga: if a complex classifier does not exploit feature interdependencies (Test 2 non-significant), a simpler model like Naive Bayes may do as well. — [Ojala & Garriga 2010](https://www.jmlr.org/papers/volume11/ojala10a/ojala10a.pdf)

### Inferences
- Remedies ranked by how directly the evidence supports them for this setting: (1) all scaling/selection/PCA fitted inside each training fold (directly supported); (2) small menus and simple regularized families (supported by Vabalas grid-size effect and Cawley & Talbot); (3) shrinkage (L2 / shrinkage-LDA), L1/elastic-net, or PCA/PLS reduction to tens of components before a linear classifier (standard practice; not specifically evaluated by the sources read here); (4) averaging/ensembling pipelines instead of hard selection (reduces selection variance; inference, not directly sourced).
- For the 4 x 768 embedding variant, pooling over the 4 auscultation spots (mean/max) or PCA per spot cuts p by 4x or more and is a cheap test of whether dimensionality is the binding constraint: if the reduced version matches the full one, the extra dimensions were mostly noise.
- Diagnostic: a validation curve over regularization strength (or number of PCA components) inside the outer training folds shows whether the chosen setting sits at a plateau (robust) or a sharp peak (fragile, overfit to the inner folds).

### Gaps
- None of the retrieved primary sources benchmarked shrinkage vs PCA/PLS vs L1 specifically for p/n ~ 5-10 classification; recommendations on those remedies are from general practice, not sourced here.
- Raschka 2018's full text (k choice, bootstrap .632+, repeated CV guidance) was read only at abstract level.
