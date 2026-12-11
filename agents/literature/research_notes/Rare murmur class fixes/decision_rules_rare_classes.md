# Decision-layer methods for rare classes on fixed probabilities

Scope: post-hoc rules applied to frozen class probabilities (class-weighted LR, PCA+LDA with equal priors, PLS-DA+LR) to raise macro recall (balanced accuracy) on rare murmur classes (12-72 children per class, about 465 Normal), tuned only on inner out-of-fold (OOF) probabilities. Already tried in the project (do not re-propose as new): fixed prior shift tau 1.5 (score = log p − 0.5 log π), hard presence gate at P(murmur) < 0.5, soft gate, temperature scaling by class-balanced log loss (41 values, D46 Tier 2), an inner-CV "Normal offset" b ∈ [−3, 3] on log P(Normal) (D42, −0.001 / +0.003, not adopted), joint timing x shape decoding with PMI prior (lambda ∈ {0, 0.5, 1}), standard and prior-adjusted conformal sets, and selective classification at 70% coverage (project file `agents/literature/reports/Model C simple full method history.md`).

## Q1. Bayes-optimal decision rule for macro recall / balanced accuracy

### Takeaway
With calibrated posteriors p(y|x) and training priors π_y, the Bayes-optimal rule for balanced error is argmax_y p(y|x)/π_y, that is logits minus log π (tau = 1 logit adjustment). A model trained with balanced class weights already approximates the balanced posterior, so for C-simple's class-weighted heads plain argmax is, in theory, already the balanced-accuracy rule; the project's tau 1.5 is a further over-correction whose benefit must come from miscalibration (shrinkage), not from the theory.

### Cited Findings
- Menon et al. (ICLR 2021) show the balanced-error Bayes classifier is argmax_y P^bal(y|x) with P^bal(y|x) ∝ P(y|x)/P(y) ∝ P(x|y); with softmax logits s_y this is argmax s_y(x) − ln P(y). Logit adjustment is Fisher-consistent for balanced error and can be applied post hoc or in the loss — [Menon et al., Long-tail learning via logit adjustment (ar5iv)](https://ar5iv.labs.arxiv.org/html/2007.07314); [arXiv abstract](https://arxiv.org/abs/2007.07314)
- Post-hoc rule in Menon et al.: argmax_y f_y(x) − τ·log π_y; τ = 1 is the plug-in case; other τ act like a temperature. The paper suggests picking τ on a holdout via calibration measures, but its main tables fix τ = 1; the τ* rows use the best τ with no stated selection procedure, so they may be optimistic — [Menon et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2007.07314)
- Balanced error (%), ERM → post-hoc τ = 1 → post-hoc τ*: CIFAR-10-LT 27.16 → 22.60 → 19.08; CIFAR-100-LT 61.64 → 58.24 → 57.90; ImageNet-LT 53.11 → 49.66 → 49.56; iNaturalist 38.66 → 33.98 → 33.80. So τ = 1 gives most of the gain and τ tuning adds 0.1-3.5 points — [Menon et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2007.07314)
- Menon et al. warn that applying post-hoc adjustment on top of a model already trained with a balancing (logit-adjusted) loss double-counts the prior and is expected to hurt — [Menon et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2007.07314)
- Collell, Prelec & Patil (Neurocomputing 2018): Theorem 1 proves that thresholding posteriors at the class priors maximises macro-accuracy (TPR+TNR)/2; for multiclass the rule is argmax_j P(y=j|x)/P(y=j), with thresholds fixed from training priors (no tuning). The proof is binary and stated to "trivially generalize" to multiclass — [Collell et al., PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC5750819/); [arXiv 1606.08698](https://arxiv.org/abs/1606.08698v1)
- Collell et al. argue that keeping the original class distribution in training (no rebalancing) gives better-calibrated posteriors, and that the prior-divided rule then needs no validation set — [Collell et al., PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5750819/)
- Narasimhan et al. (JMLR 2022): consistent plug-in algorithms for arbitrary confusion-matrix metrics that "post-shift" a pre-trained model; in their baselines the prior-reweighted plug-in rule is consistent for balanced 0-1 loss and plain argmax for 0-1 loss — [Consistent Multiclass Algorithms for Complex Metrics and Constraints](https://arxiv.org/pdf/2210.09695)
- Earlier consistency theory for plug-in classifiers on non-decomposable metrics: Narasimhan, Vaish & Agarwal (NeurIPS 2014) and Ramaswamy, Narasimhan & Agarwal (2015, concave functions of the confusion matrix); Tavker, Ramaswamy & Narasimhan (NeurIPS 2020) add constraints with O(1/ε²) plug-in calls — [NeurIPS 2014 poster](https://nips.cc/virtual/2014/poster/4700); [arXiv 1501.00287](https://arxiv.org/pdf/1501.00287.pdf); [NeurIPS 2020 paper](https://proceedings.nips.cc/paper_files/paper/2020/file/eab1bceaa6c5823d7ed86cfc7a8bd824-Paper.pdf)

### Inferences
- C-simple's LR heads use sample weight n/(K·n_c) and LDA uses equal priors, so their outputs estimate p^bal(y|x), not p(y|x). The project's "tau = 1 = cell as fitted" is therefore already the theoretical balanced-accuracy rule; tau 1.5 subtracts an extra 0.5·log π. Applying the full Menon/Collell correction a second time (tau = 2) would be the double-counting Menon et al. warn about. This explains the project's observation that prior *correction* (multiplying by π) fixes calibration but lowers macro recall (timing 0.588 → 0.450).
- Why tau 1.5 still helps on 3 of 4 partitions: strongly regularised p ≫ n models (L1/L2 at C 0.03-0.3, PLS k = 2) shrink rare-class logits toward the mean, so even after class weighting the rare classes are under-predicted. Tau > 1 compensates for this shrinkage. The gain is therefore an empirical calibration fix whose right size depends on which setup inner CV picked, which fits its partition-to-partition swing (+0.035/+0.036/+0.044/+0.000).
- The theoretically clean alternative: recalibrate the class-weighted outputs to p^bal on inner OOF (a likelihood fit, Q2), then take argmax with no further prior term.

### Gaps
- I did not find a published result specifically on post-hoc logit adjustment for models already trained with inverse-frequency weights plus heavy regularisation, which is the project's exact situation.
- Narasimhan & Menon (NeurIPS 2021, over-parameterised models and non-decomposable objectives) was not checked in full text, so it is not used here.

## Q2. Per-class offsets / threshold tuning on inner OOF probabilities: overfitting and shrinkage

### Takeaway
Tuning one scalar (τ or a temperature) on inner OOF is low-risk and is what the literature mostly does; free per-class offsets maximised directly on a step-function metric with 10-40 positives per class overfit, and the documented remedies are smoothing the objective, fitting offsets by a smooth likelihood (bias-corrected temperature scaling or vector scaling) instead of by recall, and regularising per-class parameters toward the one-parameter solution.

### Cited Findings
- Lin & Lin (CIKM 2023) note that, for infrequent labels, directly tuning the threshold to optimise F-measure "has been observed to overfit easily". They define rare as < 10 positives and medium as 10-100, the range of every rare murmur class here. They explain the overfitting, show the older FBR heuristic (fall back to a conservative threshold when the validation optimum is below a cut-off fbr, itself chosen by an outer CV, i.e. two CV levels) has hidden problems, and propose smoothing the tuned metric (pseudo-counts on the confusion counts), proving that with proper parameters smoothing gives the tuned threshold desirable properties; their methods beat FBR consistently on text and node-classification data — [Lin & Lin 2023, On the Thresholding Strategy for Infrequent Labels](https://www.csie.ntu.edu.tw/~cjlin/papers/thresholding/smooth_acm.pdf)
- Collell et al. note that test-set-oracle "full potential" thresholds exceed their fixed-prior rule by only 1.9% macro-accuracy (decision trees), against 2.3-4.7% for under/over-sampling and SMOTE ensembles, and that F1 threshold search on small datasets is "susceptible to the Winner's curse" — [Collell et al., PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5750819/)
- Collell et al. multiclass results (15 KEEL datasets): fixed-prior PT bagging 0.789 macro-accuracy vs 0.756 for under/over-bagging, only trend-level (P ≈ 0.095). On binary data PT beat Platt-scaled thresholding on macro-accuracy 34/0/2 — [Collell et al., PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5750819/)
- Guo et al.'s vector scaling (per-class scale plus per-class bias) tended to do slightly worse than one-parameter temperature scaling on ECE. Alexandari, Kundaje & Shrikumar (ICML 2020) found temperature scaling leaves large systematic per-class biases, and that adding only per-class bias terms (Bias-Corrected Temperature Scaling, BCTS: K + 1 parameters, fitted by NLL on held-out data) or vector scaling gives significantly lower systematic bias; BCTS with EM label-shift estimation is "hard to beat" — [Alexandari et al., arXiv 1901.06852](https://arxiv.org/abs/1901.06852v5); [ar5iv](https://ar5iv.labs.arxiv.org/html/1901.06852)
- Kull et al. (NeurIPS 2019) Dirichlet calibration: a linear map on log-probabilities, of which temperature scaling (scaled identity, zero bias) is a special case. Unregularised matrix scaling overfits small validation sets; the ODIR penalty (off-diagonal and intercept regularisation) makes Dirichlet/matrix scaling beat temperature scaling "on many occasions". Reviewers asked whether ODIR is so strong that it collapses to vector scaling, and one reported near-identical performance — [Kull et al., arXiv 1910.12656](https://arxiv.org/pdf/1910.12656); [NeurIPS reviews](https://papers.nips.cc/paper_files/paper/2019/file/8ca01ea920679a0fe3728441494041b9-Reviews.html); [Calibration survey, arXiv 2112.10327](https://arxiv.org/pdf/2112.10327)
- Musaev (arXiv preprint, Aug 2026; not peer reviewed): 45 binary tasks, nested CV, threshold picked on an inner validation fold. The F1 gain from threshold tuning is near zero below 1:5 imbalance, peaks at +0.120 for 1:15-1:40, and is +0.045 beyond 1:100. ECE or Brier on validation did not predict the gain (r = −0.087, +0.137) — [arXiv 2608.16147](https://arxiv.org/abs/2608.16147)
- scikit-learn's TunedThresholdClassifierCV docs warn against tuning the threshold on the training data (overfitting risk) and recommend repeated stratified CV on small datasets to see how much the threshold varies across splits — [scikit-learn user guide, 3.3](https://scikit-learn.org/dev/modules/classification_threshold.html); [example](https://scikit-learn.org/1.10/auto_examples/model_selection/plot_cost_sensitive_learning.html)

### Inferences
- Sampling noise is the core issue. With n_c = 12 (Mid), one child moves that class's recall by 0.083. At recall near 0.5, the binomial SE is sqrt(0.25/12) ≈ 0.14 (n = 24: 0.10; n = 40: 0.08). Inner OOF has about 80% of these counts (about 10 Mid). A coordinate-ascent search over K − 1 offsets per task on a step-function objective therefore chases differences of one or two children. The project's own "Normal offset" (one parameter, inner-CV chosen, ≈ 0 effect) and D46's +0.044 null winner's curse for the best fixed tau/gate setting show the same scale of selection noise.
- Ranked from least to most variance, suited to 10-40 positives:
  1. Fixed rule, no tuning (argmax of balanced posteriors, or a tau set in advance)
  2. One scalar τ on inner OOF, using a smoothed criterion (e.g. a class-balanced log loss, or macro recall averaged over a grid neighbourhood)
  3. BCTS: temperature plus K biases fitted by class-balanced NLL on inner OOF, then argmax. This is a smooth convex likelihood, not a recall step function, and is the closest published analogue of "per-class offsets done honestly"
  4. Per-class offsets fitted by direct macro-recall search, but shrunk toward the one-τ solution: an L2 penalty on b_c − τ·(−log π_c), or pseudo-count smoothing of per-class recall as in Lin & Lin, with offsets bounded to a small grid
  5. Full vector, matrix or Dirichlet scaling. Not advisable here: ODIR exists because these overfit small validation sets
- Fit any calibrator on pooled inner OOF across the 4 inner folds (about 470 children), not per inner fold. Bagging the tuned offsets over repeated inner splits (the D46 "top-20 rescored on 2 extra inner repeats" idea) cuts variance further.
- The hard gate and τ interact: τ changes only the ranking among murmur classes once the gate fires. Tuning τ on gate-positive children's MO is a cleaner one-parameter target than tuning it on the full macro recall.

### Gaps
- No source found that reports balanced-accuracy gains of per-class offset tuning vs single-τ tuning with 10-40 minority examples. The evidence above is for F-measure, multi-label or large-data settings.
- The Lin & Lin smoothing formula and numbers were not extracted beyond the abstract and definitions.
- I found no direct published comparison of BCTS against direct recall-optimised offsets for balanced accuracy.

## Q3. Hierarchical / two-stage decisions, cost-sensitive rules, abstention and conformal sets

### Takeaway
A presence gate followed by an attribute decision is standard in PhysioNet 2022 murmur systems but is set by hand-picked or fixed confidence thresholds, and I found no evidence that it is tuned systematically. For rare-class coverage, prevalence-adjusted conformal scores p(y|x)/p(y) are the principled set-valued analogue of the balanced Bayes rule, and classwise conformal is unusable at these class sizes.

### Cited Findings
- Ding, Fermanian & Salmon (arXiv 2025, revised Feb 2026): Proposition 1 says that thresholding p(y|x)/p(y) optimally trades expected set size against macro-coverage (mean class-conditional coverage). The prevalence-adjusted softmax score is s_PAS = −p̂(y|x)/p̂(y), and standard CP with it keeps 1 − α marginal coverage — [Ding et al., Conformal Prediction for Long-Tailed Classification](https://arxiv.org/html/2507.06867v3)
- On Pl@ntNet-300K at α = 0.1, standard CP had average set size 1.57 with 421 classes below 50% coverage; with PAS, set size 2.57 and 180 classes below 50%; classwise CP, set size 780 and none below 50%. Their Interp-Q mixes class and marginal thresholds, q_y = τ·q_y^CW + (1 − τ)·q, guaranteeing ≥ 1 − 2α marginal coverage (empirically close to 1 − α). At τ = 0.99 the set size falls from 780 to 7.6 — [Ding et al.](https://arxiv.org/html/2507.06867v3)
- Ding et al. (2023) clustered conformal: classwise CP gets over-conservative when classes have little data, so similar classes are pooled. In the 2025 paper, rare classes that cannot be clustered fall back to standard CP — [Class-Conditional Conformal Prediction with Many Classes](https://arxiv.org/pdf/2306.09335); [Ding et al. 2025](https://arxiv.org/html/2507.06867v1)
- A 2026 paper (Bhattacharyya, Ding, Barber) gives formal macro-coverage guarantees when many classes are rare — [Conformal Prediction with Macro-Coverage Guarantees, arXiv 2606.28598](https://arxiv.org/pdf/2606.28598)
- PhysioNet/CinC 2022 two-stage designs:
  - Murmur Mia! ran "unknown" detectors first and flagged a patient only when a model reached a threshold confidence, then combined per-recording gradient-boosting outputs into patient labels with hand-crafted rules (weighted accuracy 0.755 on the hidden test set) — [CinC 2022 paper 151 preprint](https://cinc.org/2022/Program/accepted/151_Preprint.pdf)
  - Other teams used a stage-1 CNN with a stage-2 patient-level decision network, or a fixed "labeling via threshold" step — [CinC2022-439](https://www.physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-439.pdf); [CinC2022-249](https://www.physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-249.pdf)
  - The Challenge metric was designed to penalise under-calling murmurs that echo later confirmed — [Manchester CinC 2022 paper](https://personalpages.manchester.ac.uk/staff/david.wong/assets/Papers/2022cinc.pdf)
- A turku two-stage murmur detector ("deep and expert features") also exists — [UTU record](https://research.utu.fi/converis/portal/detail/Publication/178544267)
- Cost-sensitive plug-in theory: in the Narasimhan et al. framework, any linear cost on the confusion matrix gives a plug-in rule argmax_y Σ_k c_{k,y}·p(k|x), and constrained or non-linear metrics are solved by iterated plug-in calls — [Narasimhan et al. JMLR 2022](https://arxiv.org/pdf/2210.09695); [Tavker et al. NeurIPS 2020](https://proceedings.nips.cc/paper_files/paper/2020/file/eab1bceaa6c5823d7ed86cfc7a8bd824-Paper.pdf)

### Inferences
- The project's prior-adjusted conformal score (Plateau coverage 0.302 → 0.774, Blowing 0.887, sets of 1.67-2.31) is the PAS score of Ding et al. It is literature-backed and can be reported as such; there is no need to re-run it as a new method.
- Interp-Q is worth noting if per-class coverage of Mid matters: classwise thresholds need roughly n_c ≥ 9 to exist at α = 0.1 (my inference from the quantile formula, not stated by the authors). With about 10 Mid children in a calibration split, classwise CP is at its limit, so a τ-weighted interpolation is the practical choice.
- The gate is a hard threshold of 0.5 on P(murmur), so it is itself a tunable one-parameter decision. Choosing it by inner OOF macro recall, with the same smoothing cautions as Q2, is the only gate change the literature supports. Cost-sensitive decoding with a confusion-cost matrix c_{k,y} is a generalisation: penalise Plateau → Decrescendo/Diamond or Blowing → Harsh errors. With costs fixed in advance (e.g. c ∝ 1/π_true) this reduces to the balanced rule, while tuning the costs brings back the K² overfitting problem.
- Selective classification sheds rare classes first, as the project found (Decrescendo kept 0.427). Abstention for macro recall should use the PAS / p(y|x)/π ranking rather than max p.

### Gaps
- None of the CinC 2022 papers found reports how the gate threshold was chosen or compares threshold choices, and none addresses murmur *attribute* classes (timing, shape, pitch, quality).
- No source found on conformal or abstention for heart-sound attribute tasks.

## Q4. Published evidence on heart-sound or small medical tabular data with tiny minority classes

### Takeaway
I found no peer-reviewed study that tunes per-class decision offsets for heart-sound murmur attributes or reports macro-recall gains from post-hoc rules at n_c ≈ 10-40. The closest evidence is small-sample benchmark work (Collell: KEEL/UCI; Musaev: 45 binary tasks) and the CinC 2022 hand-set thresholds, so the project's own measured +0.00 to +0.044 range is the best estimate for its setting.

### Cited Findings
- Collell et al.'s multiclass benchmark (15 KEEL datasets, mostly small) shows fixed-prior thresholding ahead of resampling ensembles, but only at trend level (0.789 vs 0.756, P ≈ 0.095) — [Collell et al., PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5750819/)
- Musaev reports that a single dataset can reverse conclusions about threshold tuning (fraud data ΔF1 = −0.002 vs +0.101 ± 0.134 across 45 tasks for random forests) — [arXiv 2608.16147](https://arxiv.org/abs/2608.16147)
- CinC 2022 murmur systems used fixed or hand-set confidence thresholds and rule-based patient aggregation — [CinC 2022 paper 151 preprint](https://cinc.org/2022/Program/accepted/151_Preprint.pdf); [CinC2022-439](https://www.physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-439.pdf)

### Inferences
- Effect sizes in the literature (Menon: 0.3-4.5 balanced-error points from τ; Collell: about 3 points macro-accuracy; Musaev: up to +0.12 F1 at 1:15-1:40) are of the same order as the project's +0.02 to +0.06. They come from far larger evaluation sets, so a stable post-hoc gain above the project's minimum detectable difference of 0.04-0.06 should not be expected.
- A defensible, pre-declarable decision layer in line with this literature:
  1. Calibrate with BCTS (temperature plus per-class bias, class-balanced NLL) on pooled inner OOF.
  2. Apply argmax with the hard gate.
  3. Optionally add one inner-CV-tuned τ over a coarse grid ({1, 1.25, 1.5, 2}), chosen by a smoothed criterion, and report the tuned value per fold as a stability check.

  This replaces the fixed τ = 1.5, which was picked after seeing results.

### Gaps
- No heart-sound or medical tabular paper found that runs decision-threshold tuning inside nested CV with per-class counts this small. A targeted search (e.g. "nested cross-validation threshold" in clinical prediction journals) was not completed within budget.
- I did not verify the contents of arXiv 2611.03654 ("Towards Automatic Heart Murmur Characterization from Multi-spot Phonocardiograms"). It may report attribute decision rules and should be checked against the project's existing Nogueira notes.
