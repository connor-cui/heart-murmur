# Combining a linear model with a small network, and testing the combination honestly (n = 598, rare classes)

Scope: per-task combination of the selected linear setup (L1/L2 LR, PLS-DA+LR, PCA->LDA) with a small MLP, metric macro recall, nested 5x4 CV x 5 partitions, paired child-level bootstrap. Searched December 2026. Where a source was read only through a search snippet or secondary summary, that is marked.

## 1. Averaging vs weighted averaging vs stacking vs per-task selection

### Takeaway
With 598 children and rare classes of 12-55, the safest combiners have zero or one free parameter: an equal-weight probability average, or a single mixing weight picked from a short pre-declared grid on inner OOF predictions. A full stacker (LR on all class probabilities from both models) is the most likely to overfit. The super learner literature suggests the cleanest framing: put the average (and any stacker) into the existing menu as extra candidates and let the same inner-CV selection choose.

### Cited Findings
- Caruana et al. greedy ensemble selection builds ensembles by forward-adding models that most improve a hillclimb (validation) set; plain greedy selection overfits that set, and the authors added three fixes: selection with replacement, sorted initialization from the top-N models, and bagged ensemble selection — [ICML 2004 abstract](https://icml.cc/Conferences/2004/proceedings/abstracts/345.htm); [mlanthology entry](https://mlanthology.org/icml/2004/caruana2004icml-ensemble) (fix details via search summary of the author PDF, [mirror](https://dcmpx.remotevs.com/org/niculescu-mizil/www/PL/papers/shotgun.icml04.revised.rev2.pdf); not read in full).
- A later study of bagged ensemble selection reports the same hillclimb-set overfitting and notes that using CV to set it greatly increases cost — [Waikato paper](https://researchcommons.waikato.ac.nz/bitstreams/1f6becd3-ba58-4a8a-ac2b-fc6be654d0c9/download) (search snippet only).
- Ting and Witten (JAIR 1999): for classification stacking, use class probabilities (not predicted labels) as level-1 inputs, and multi-response linear regression (one least-squares regression per class) as the level-1 learner; this beat cross-validated model selection and majority vote in their experiments. They found Breiman's non-negativity constraint not necessary for accuracy in classification — [arXiv 1105.5466](https://arxiv.org/pdf/1105.5466) (via search summary).
- Super learner theory: the discrete super learner (pick the candidate with lowest CV risk) is asymptotically equivalent to the oracle selector as long as the number of candidates is polynomial in n; the ensemble version performs asymptotically at least as well as any candidate. These are large-sample guarantees — [Phillips et al. 2023, IJE 52(4):1276-1285](https://arxiv.org/abs/2204.06139); oracle-inequality summary via [escholarship working paper](https://escholarship.org/content/qt4qn0067v/qt4qn0067v.pdf) and [SuperLearner CRAN manual](https://cran.r-project.org/web/packages/SuperLearner/refman/SuperLearner.html) (snippets).
- Phillips, van der Laan, Lee, Gruber recommend that when an ensemble SL is used, it be evaluated as one more candidate inside a discrete SL alongside its component learners, so the final model is whichever has lowest CV risk; "If the eSL performs better than any other candidate, the dSL will end up selecting the eSL" — [Phillips et al. PDF](https://arxiv.org/pdf/2204.06139) (read in full from PDF text).
- Phillips et al. define effective sample size for a binary outcome as n_eff = min(n, 5 x n_rare), and say that when n_eff is small, structured/parametric learners (e.g. lasso, shallow trees) likely beat data-adaptive ones; "neural nets with all but the simplest architecture" are "generally less appropriate for smaller n_eff". Their flowchart also says to include highly data-adaptive learners only "unless n_eff < 500", and to include up to n_eff/5 learners — [Phillips et al. PDF](https://arxiv.org/pdf/2204.06139).
- A dynamic-treatment-rule SL study found differences between libraries and metalearners are larger at small n, and that ensembling benefit "might be attenuated, or even result in worse performance than simpler alternatives" at small n — [arXiv 2101.12326](https://arxiv.org/pdf/2101.12326) (search snippet).
- For small rare-disease trials, an SL/TMLE paper recommends the library consist mainly of parametric working models — [arXiv 2611.15071](https://arxiv.org/pdf/2611.15071) (search snippet).
- Fumera and Roli (IEEE TPAMI 27(6), 2005) analysed linear combiners with non-negative weights: under their assumptions simple averaging is optimal when classifiers have equal accuracy and equally correlated errors; weighting pays off only when accuracies differ or error correlations differ — [Cagliari repository](https://iris.unica.it/handle/11584/7605); [SSPR 2002 version](https://rd.springer.com/content/pdf/10.1007/3-540-70659-3_44.pdf) (via search summary; full TPAMI text not read).

### Inferences
- Effective size here: by the Phillips rule applied per rare class, a 12-child class gives 5 x 12 = 60, far below the 500 line where they would even add neural nets to a library. Inside an inner training fold the rarest class has about 12 x 0.8 x 0.75 ≈ 7 children, and about 2-3 in each inner validation fold. Any combiner whose parameters are per class (multi-response LR stacker, per-class weights, vector scaling) would be fitting on single-digit counts.
- Parameter budget for a two-model combiner with K classes: equal average 0; one global weight 1; per-class weights K; LR stacker on concatenated probabilities about K x (2K+1). With K = 3-4 that is 21-36 parameters fit on ~478 children with ~10 in the rarest class: high overfitting risk.
- Recommended order, cheapest first: (a) equal average of linear + MLP probabilities; (b) one weight w from a fixed grid such as {0, 0.25, 0.5, 0.75, 1}, chosen per task on inner OOF macro recall, defaulting to 0.5 when within noise; (c) discrete selection among {linear, MLP, average} per task. Option (c) is the Phillips "eSL as a candidate in a dSL" design and fits the existing menu code. A full stacker is not recommended at this n.
- The earlier finding that top-3 averaging gave +0.01 to +0.04 is consistent with Fumera-Roli: members of similar accuracy gain most from equal weights. The MLP is weaker overall (0.606 vs 0.644), which is exactly the unequal-accuracy case where a learned weight could matter, but it is also where the weight estimate is noisiest. This is an inference, not a tested result.

### Gaps
- I found no study that measured super learner or stacking performance specifically with multi-class outcomes and minority classes of about 10-50. Small-sample statements above are from binary or regression settings.
- The exact simulation thresholds in Fumera-Roli 2005 for when weighting beats averaging were not retrieved.

## 2. Calibration before averaging, and prior/logit adjustment for macro recall

### Takeaway
Temperature scaling does not change one model's argmax, but it does change the averaged argmax because it rescales one member's confidence relative to the other. Fit one temperature per model per task on inner OOF probabilities, average, then apply a prior (logit) adjustment so the decision targets balanced error. Bias-corrected TS adds K-1 class biases; it is principled but the bias terms overlap with the prior adjustment, so use one or the other, not both stacked.

### Cited Findings
- Temperature scaling is a single-parameter version of Platt scaling, fit by minimizing NLL on a validation set; it "does not change the maximum of the softmax function", so "temperature scaling does not affect the model's accuracy" — [Guo et al. 2017, arXiv HTML](https://arxiv.org/html/1706.04599); [PMLR v70](https://proceedings.mlr.press/v70/guo17a.html).
- Guo et al. warn that matrix scaling's parameter count grows quadratically with classes, and "Any calibration model with tens of thousands (or more) parameters will overfit to a small validation set" — [arXiv HTML](https://arxiv.org/html/1706.04599).
- Alexandari, Kundaje, Shrikumar (ICML 2020) show plain TS leaves systematic bias (average predicted class proportions differ from true proportions), and propose bias-corrected temperature scaling (BCTS: one temperature plus per-class bias terms). BCTS and vector scaling had clearly lower systematic bias than TS; BCTS plus maximum-likelihood label-shift adaptation beat BBSL and RLLS — [arXiv 1901.06852](https://arxiv.org/abs/1901.06852v5); [ICML slides](https://ICML.cc/media/icml-2020/Slides/5886.pdf).
- Menon et al. (ICLR 2021) logit adjustment: shift scores by log class frequency, either post hoc on a trained model or inside the loss; it is Fisher-consistent for minimizing balanced error (the mean of per-class error rates), trading some head-class accuracy for tail-class gains — [arXiv 2007.07314](https://arxiv.org/abs/2007.07314); [ICLR 2021 poster](https://iclr.cc/virtual/2021/poster/2675).
- Christodoulou et al. found calibration was not addressed in 79% of 71 clinical LR-vs-ML comparison studies — [J Clin Epidemiol 2019, Oxford repository](https://ora.ox.ac.uk/objects/uuid:4167c905-5171-4fc7-b157-ff36d56a73db).

### Inferences
- Macro recall equals balanced accuracy (1 minus balanced error). So the Menon result says the right decision rule after averaging is argmax over classes of [averaged log-probability minus tau x log(prior)], with tau = 1 for well-calibrated probabilities. This only works if the averaged probabilities are roughly calibrated, which is the reason to temperature-scale each member first.
- An MLP and a regularized LR usually differ in sharpness (by general experience, not a sourced fact here). Without TS the sharper model dominates the average, which is effectively an unplanned weight.
- Bias terms in BCTS do the same job as the prior shift: both move class thresholds. Fitting both is double-counting. Cheapest sound pipeline: TS per member (1 parameter each), average, fixed log-prior adjustment using training-fold class frequencies (0 fitted parameters). If tau is tuned, treat it as another inner-CV hyperparameter.
- Class-weighted training (if the linear models already use balanced class weights) already shifts their logits toward balanced error. Adding the logit adjustment on top would over-correct those members. Check which members were trained with class weights before choosing tau.

### Gaps
- I found no paper measuring the effect of TS-before-averaging on macro recall specifically; Guo and Alexandari report NLL/ECE and label-shift metrics.

## 3. Measuring diversity between the linear model and the MLP

### Takeaway
Report pairwise disagreement, the Q-statistic, and the "either correct" (oracle) rate per task from the saved OOF predictions, but treat them as descriptive. Kuncheva and Whitaker found diversity measures had limited practical use for predicting ensemble gain; the inner-CV score of the average is the actual test.

### Cited Findings
- Kuncheva and Whitaker (Machine Learning 51, 2003) studied ten diversity statistics on correct/incorrect oracle outputs, including Q, disagreement, correlation, double-fault and kappa; they concluded these measures have limited practical use for building ensembles on real problems — [Kuncheva PDF](https://www.lucykuncheva.co.uk/papers/lkml.pdf) (via search summary).
- Q is computed from the 2x2 table of joint correct/wrong counts; classifiers that err on different objects drive Q negative; Q, correlation and kappa are functions of the same cell counts and are strongly intercorrelated — [Kuncheva PDF](https://www.lucykuncheva.co.uk/papers/lkml.pdf); secondary description in [arXiv 2607.20768](https://arxiv.org/pdf/2607.20768) (snippets).
- A link between Q and upper/lower limits of majority-vote accuracy has been reported, but there is no general theoretical proof — Shipp and Kuncheva, via [Bangor repository](https://research.bangor.ac.uk/portal/files/20569155/null) (snippet).
- Tang, Suganthan and Yao (Machine Learning, 2006) argue theoretically that these measures are partly ineffective by nature, explaining earlier confusing results — [Springer](https://link.springer.com/article/10.1007/s10994-006-9449-2) (snippet).

### Inferences
- For a two-member average the useful table per task is: both right, linear-only right, MLP-only right, both wrong. Averaging can at most fix the off-diagonal cells, so "either correct" minus the better single model is a hard ceiling on gain. Compute it per class too: a gain in macro recall needs the MLP to be right on rare-class children the linear model misses.
- The quality task (MLP 0.648 vs linear 0.621) is the one where off-diagonal cells are likely largest. That is a hypothesis to check from saved OOF files, not a finding.
- Granularity matters: one child in a 12-child class moves that class's recall by 1/12 ≈ 0.083 and macro recall by 0.083/K (≈0.028 for K = 3). Declared effects of +0.01 to +0.05 are therefore a handful of rare-class children.

### Gaps
- No source found that relates Q or disagreement to gains in macro recall (as opposed to accuracy) for probability averaging.

## 4. Honest evaluation: nesting, folds, repeats, 1-SE rules, CV variance, multiplicity

### Takeaway
Every combiner choice (temperatures, weight, the pick between linear/MLP/average, tau) must be fit on inner OOF predictions inside each outer training set, and the outer test fold must only score the frozen rule. Paired bootstrap CIs on pooled outer predictions are probably too narrow because they ignore training-set variability; Bates et al. show naive CV intervals undercover badly. Declare one combiner arm in advance and correct across arms and tasks (Holm).

### Cited Findings
- Varma and Simon (BMC Bioinformatics 7:91, 2006): using CV both to select a model and to estimate its error gives an optimistic estimate; nested CV gave error "very close to that obtained on the independent testing set" for shrunken centroids and SVM, on null and non-null data — [PMC1397873](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1397873/).
- Krstajic et al. (J Cheminform 6:10, 2014) list four pitfalls: variable selection before CV, choosing a model from a single CV run, reporting a CV error as the error estimate, and reporting a single nested-CV error. They repeated CV 50 times to show split-to-split variation and recommend repeated nested CV; stratification for assessment — [PMC3994246](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3994246/) (via abstract/snippets).
- Bates, Hastie, Tibshirani (JASA 2023): CV estimates the average error of models fit on other training sets from the population, not the error of the model fitted to this data. Fold accuracies are correlated, so the usual variance estimate is too small; in one simulation, 90% intervals miscovered 31% of the time. Their nested-CV variance estimator gave approximately correct coverage — [arXiv 2104.00673](https://arxiv.org/abs/2104.00673).
- Nadeau and Bengio's corrected resampled t-test inflates the variance to account for train/test overlap; Bengio and Grandvalet (2004) proved there is no unbiased estimator of k-fold CV variance; Bouckaert and Frank (2004) extended the correction to repeated k-fold and preferred it to the 5x2cv test; the corrected test is reported as conservative. R package correctR and Python port correctipy implement it — [correctR CRAN](https://cran.r-project.org/web/packages/correctR/refman/correctR.html); [correctR vignette](https://search.r-project.org/CRAN/packages/correctR/vignettes/correctR.html); [Bouckaert & Frank ICML 2004 PDF](https://icml.cc/Conferences/2004/proceedings/papers/61.pdf) (via package docs; originals not read).
- Phillips et al. fold rule (reconstructed from flowchart text, garbled in extraction): n_eff ≤ 30: leave-one-out; ≤ 500: V ≥ 20; ≤ 5000: V ≥ 10; ≤ 10000: V ≥ 5; larger: V ≥ 2. For binary Y, "Stratify on Y" and "If recommended V > n_rare, set V = n_rare" — [Phillips et al. PDF](https://arxiv.org/pdf/2204.06139). Uncertainty: the inequality symbols did not extract; thresholds match the visible numbers.
- Chen and Yang (Stats 4(4), 2021): the 1-SE rule's standard-error formula is justified only asymptotically under fast convergence; in simulations it can over- or under-estimate the CV error's SD depending on fold count, and its effect on selection varies — [MDPI](https://www.mdpi.com/2571-905X/4/4/51).
- Christodoulou et al.: 68% of 71 clinical studies had potential bias in validation. Among 145 low-risk-of-bias comparisons the LR-ML difference in logit(AUC) was 0.00 (95% CI -0.18 to 0.18); among 137 high-risk-of-bias comparisons ML appeared better by 0.34 (0.20-0.47) — [Oxford repository](https://ora.ox.ac.uk/objects/uuid:4167c905-5171-4fc7-b157-ff36d56a73db).
- Tibshirani and Tibshirani (2009) offer a cheap bias correction for the minimum CV error when nesting is too costly — [CMU PDF](https://www.stat.cmu.edu/~ryantibs/papers/cvbias.pdf).

### Inferences
- The saved inner OOF probabilities are the right input: for each outer fold, fit TS and the weight/selection on the 4 inner folds' OOF predictions only, then apply that frozen rule to the outer-test predictions of members refit on the full outer-training set. The MLP needs inner OOF predictions saved in the same layout; if it only has outer predictions, the combiner cannot be nested yet.
- Folds: the Phillips rule would ask for V ≥ 20 at n_eff ≈ 60, but also caps V at the rare count. With inner 4-fold, the rarest class has 2-3 children per inner validation fold, so inner macro recall for that class moves in steps of ~0.33-0.5. Repeating the inner 4-fold (e.g. 3-5 inner repeats with different seeds) and averaging OOF scores is a cheaper way to reduce selection noise than raising V. Stratify by every task's labels jointly where possible. This is an inference from the sources, not a tested recommendation.
- Selection rule: because the 1-SE rule's SE is unreliable here (Chen and Yang), a simpler declared tie-break is safer: prefer the equal average (or the current linear model) unless another option beats it on inner OOF macro recall by a declared margin, e.g. 0.01, averaged across inner repeats.
- Uncertainty: the paired child-level bootstrap resamples test children but not training sets, so by Bates et al. it likely understates variance. Options: report the spread across the 5 partitions alongside the bootstrap CI; use the Nadeau-Bengio/Bouckaert-Frank corrected repeated-CV test as a conservative second check; or Bates' nested-CV variance if compute allows. Five partitions reduce partition-choice noise, not sampling noise from having only 598 children.
- Multiplicity: one pre-declared combiner arm x 4 tasks = 4 contrasts, plus any overall contrast. Holm across those is simple and fits the project's declare-in-advance rule. Every extra combiner variant tried (weighted, stacked, BCTS) adds to the family and must be declared before results.
- Prior expectation: Christodoulou's null difference between LR and ML at low risk of bias, plus small n and rare classes, suggests realistic gains are of the size already seen (+0.01 to +0.05) and likely not significant on their own. A pre-declared, single-arm test is the honest way to report it.

### Gaps
- No source found giving the variance of repeated nested CV macro recall at n ≈ 600 with multi-class rare outcomes; the Bates miscoverage number comes from their simulations, not this setting.
- Original Nadeau-Bengio (2003) and Bouckaert-Frank (2004) papers were not read directly.

## 5. Heart-sound and small biomedical studies combining linear models and networks

### Takeaway
PhysioNet/CinC 2022 (CirCor pediatric murmur data) entries did fuse feature-based models with CNNs, sometimes through a logistic regression combiner, with weighted-accuracy scores in the 0.74-0.84 range, but none reported a clean ablation of linear-alone vs net-alone vs combined. Broader clinical evidence finds no average advantage of ML over LR once validation is sound.

### Cited Findings
- Summerton et al. ("Murmur Mia!", CinC 2022) combined a gradient-boosting model on time-frequency features with a CNN ensemble on MFCCs, fused through logistic regression plus rules turning recording outputs into patient predictions; weighted accuracy 0.737 on the validation set. A Manchester-hosted version describes linear regression for the murmur-score combination, so the exact fusion method is uncertain — [Manchester PDF](https://personalpages.manchester.ac.uk/staff/david.wong/assets/Papers/2022cinc.pdf); [CinC preprint](https://cinc.org/2022/Program/accepted/322_Preprint.pdf) (via search summary).
- Other CirCor 2022 entries: a CNN on mel-spectrograms concatenated with physician-inspired features (weighted accuracy 0.835); a Bayesian ResNet combined with demographic and signal features via XGBoost (0.771 on hidden test, fourth for murmur); an ensemble of fine-tuned YAMNet CNNs (0.831) — [CinC2022-241](https://www.physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-241.pdf); [arXiv 2305.16691](https://arxiv.org/pdf/2305.16691); [CinC2022-065](https://www.physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-065.pdf) (via search summary; which score belongs to which PDF not individually verified).
- CirCor DigiScope: 5,282 recordings from 1,568 patients — via the same search summary of challenge papers above (not checked against the dataset paper).
- Christodoulou et al. 2019 systematic review (71 studies): "no evidence of superior performance of ML over LR for clinical prediction modeling" — [Oxford repository](https://ora.ox.ac.uk/objects/uuid:4167c905-5171-4fc7-b157-ff36d56a73db).

### Inferences
- CirCor challenge teams had about 2.6x this project's children and still used mostly one or two fixed fusion parameters or rules. This supports keeping the combiner tiny here.
- Challenge scores are not comparable with this project's macro recall per task (different labels, metric, and test sets).

### Gaps
- I found no heart-sound study that reported linear vs MLP vs averaged ensemble on the same folds with a significance test. I also found no small tabular biomedical study (n < 1000) with that specific ablation; this remains unanswered.
- The search did not cover 2024-2026 heart-sound ensemble papers in depth.
