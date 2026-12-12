# Feature reduction + neural networks (and related learners) for small, wide tabular data with rare classes

Context assumed throughout: n = 598 children, p = 3,340 features, 4 multi-class targets (about 5 classes each, Normal about 470, rarest class 12-55), metric = macro recall, nested 5x4 CV x 5 partitions, CPU only, about 1 GB free RAM. Current best is a linear menu at 0.644; a 32-unit MLP on PCA/F-score inputs scored 0.606.

Research budget note: about 20 tool calls. Several papers were read only at abstract level (Kadra 2021, RealMLP, Grinsztajn 2022, McElfresh 2023, TabM paper). Where a detail comes from a README or abstract rather than the full paper, it is labelled. Anything not found in a source is in Gaps or marked as my inference.

## Q1. When do networks help on small tabular data? (benchmark evidence)

### Takeaway
At n of a few hundred, the benchmark literature says a tuned L2 logistic regression is very hard to beat. Plain MLPs rarely beat it. The only consistent winners in that regime are tabular foundation models (TabPFN family), and even TabPFN v2 loses to logistic regression once the feature count reaches the thousands. Your 0.644 (linear) vs 0.606 (MLP) result is what the literature predicts.

### Cited Findings
- PMLBmini: 44 binary datasets, n = 32 to 500. L2 logistic regression came within 3% AUC of the best AutoML/deep method on 55% of datasets and matched or beat the best on 16%. AutoGluon and HyperFast were not significantly better than LR. AutoPrognosis and TabPFN were (p < 0.05), but TabPFN's result is flagged as likely optimistic because its prior was tuned on about 45% of these datasets. The authors' advice is to start with an LR baseline. The meta-feature analysis found no clear effect of n or dimensionality on when complex methods win. — [Knauer & Rodner, PMLBmini, arXiv 2409.01635](https://arxiv.org/html/2409.01635v1)
- In PMLBmini's appendix, LightGBM roughly matched LR's median AUC, while XGBoost and CatBoost came out lower. — [PMLBmini](https://arxiv.org/html/2409.01635v1)
- High-dimensional subset (18 scikit-feature datasets, d = 2,000 to 22,283, n = 50 to 7,000) in "A Closer Look at TabPFN v2". Average ranks (lower is better): RealMLP 2.14, Logistic Regression 2.27, CatBoost 2.82, TabPFN v2 3.36, ModernNCA 4.41. Vanilla TabPFN v2 falls behind LR on wide data. — [Ye et al., arXiv 2502.17361](https://arxiv.org/html/2502.17361v2)
- On the same paper's 273 general datasets (n < 10,000), TabPFN v2 untuned was the top method on 26.0% of datasets, against 11.8% for ModernNCA and 9.8% for TabM. Baselines got 100 Optuna trials. — [arXiv 2502.17361](https://arxiv.org/html/2502.17361v2)
- McElfresh et al. (19 algorithms, 176 datasets): the "NN vs GBDT" debate is overemphasized. Light tuning of a GBDT often matters more than the choice of model family. GBDTs handle skewed or heavy-tailed features and other irregularities better than NNs. TabPFN, run on at most 3,000 training points, outperformed all others on average. — [McElfresh et al., NeurIPS 2023, arXiv 2305.02997](https://arxiv.org/abs/2305.02997) (abstract only)
- Grinsztajn et al. (45 datasets, about 10K samples): trees stay state of the art on medium-sized data. Tabular NNs need to be robust to uninformative features, preserve the data's orientation (no rotation invariance), and be able to learn irregular functions. — [Grinsztajn et al., NeurIPS 2022, arXiv 2207.08815](https://arxiv.org/abs/2207.08815) (abstract only)
- TabArena v0.1 (51 curated datasets, 16 models): TabM and RealMLP match or beat GBDTs, and foundation models do well on small data. Datasets with fewer than 500 training samples are excluded, so your n is at the very edge of its scope. — [TabArena, arXiv 2506.16791](https://arxiv.org/pdf/2506.16791)
- A NeurIPS 2026 slide deck from the TabArena group (BeyondArena) reports that foundation models lead on IID tiny-to-medium data, while tuned, ensembled MLPs and GBDTs match or beat them on grouped and large data. — [neurips.cc slides 139490](https://neurips.cc/media/neurips-2026/Slides/139490.pdf) (seen via search snippet only; not opened)

### Inferences
- Your problem is "tiny n, wide p, many classes, rare classes", which is the regime where LR is strongest and plain MLPs weakest. The realistic goal for networks is to match 0.644 and add diversity for an ensemble, not to win clearly.
- The best-supported candidate to beat LR is a TabPFN-family model run on reduced features (Q3). Second is an MLP ensemble such as TabM, also on reduced inputs (Q4).

### Gaps
- I found no benchmark restricted to multi-class, n ≈ 600, p ≈ 3,000 with macro recall as the metric. All the comparisons above use accuracy or AUC on mostly binary tasks.
- TabArena per-dataset numbers for n near 500 were not extracted.

## Q2. Supervised reduction before a network; networks residual to a linear model

### Takeaway
I found no small-n study showing that LDA, PLS, SIR, NCA or supervised-PCA projections fed into an MLP beat the same projection followed by a linear classifier. The direct evidence on "linear skip" and "wide & deep" designs comes from large-data settings. The one feature-reduction result specific to TabPFN (bagged random 500-feature subsets) is the best-sourced "reduce, then deep model" design for wide data. The pieces in the Inferences below are my own design suggestions, not findings.

### Cited Findings
- TabPFN v2* for wide data: draw m random feature subsets of d' = 500 features each, with m = ceil(d / d'), run TabPFN v2 on each, and majority-vote (classification). This gave the highest mean accuracy on the 18 high-dimensional datasets (numbers shown only in a figure). A PCA variant (reduce to 500 with different projections, then bag) was also tested and ranked below random-subset bagging. — [arXiv 2502.17361](https://arxiv.org/html/2502.17361v2)
- For p = 3,340 and d' = 500, that rule gives m = 7 subsets (my arithmetic from their formula).
- Peaking phenomenon: with a classifier trained from samples, error first falls and then rises as features are added. The optimal count depends on sample size. For LDA it shrinks as feature correlation rises, and need not grow monotonically with n. Polynomial SVMs tolerate large feature sets better than LDA. — [Hua et al., Bioinformatics 2005, PMC/abstract](https://members.cbio.mines-paristech.fr/~jvert/svn/bibli/local/Hua2005Optimal.pdf)
- A Dougherty-group example: in one highly correlated LDA case, the optimal feature count was 3 at n = 80 and only 8 at n = 200. — [search summary of a related Dougherty-group paper; PMC1524820](https://pmc.ncbi.nlm.nih.gov/articles/PMC1524820) (not opened; medium confidence)
- A "linear skip layer" (a single fully connected linear layer from the input embedding straight to the output) is one of the "simple modifications" proposed to make tabular NNs competitive with GBDTs. Its effect was not isolated for small data. — [Fiedler, arXiv 2108.03214](https://arxiv.org/pdf/2108.03214v2) (via search snippet)
- Wide & Deep combines a linear ("wide") component with a deep component trained jointly. It was proposed for large-scale recommendation, not small n. — [Cheng et al., arXiv 1606.07792](https://arxiv.org/abs/1606.07792) (not opened in this session; well-known paper)

### Inferences (design suggestions, not tested in the literature I found)
- **LDA/PLS scores as network input are a poor bet.** LDA gives at most K-1 = 4 dimensions for 5 classes. An MLP on 4 dimensions can add only a little nonlinearity, and with 10 or so rare-class children per training fold it would likely overfit. Expect at best a tie with PCA->LDA.
- **Residual-on-linear network (most promising "network" design for this data).** logits(x) = W_LR x + g(x). W_LR is the fitted L2-LR solution on the same reduced inputs, kept frozen or trained with a 10x smaller learning rate. g is a 1-hidden-layer MLP (16 to 64 units) whose final layer starts at zero. The network then starts exactly at the LR solution and can only improve on it as far as weight decay allows. Suggested settings: AdamW, lr 1e-3, weight decay on g of 1e-3 to 1e-1 picked by inner CV, dropout 0.2 to 0.5, a fixed epoch count picked by inner CV (50 to 300 full-batch steps), and an average over 5 to 10 seeds. Inputs: inner-fold top-k F-score features with k in {64, 128, 256}, standardized.
- **What dimension.** With about 10 training examples in the rarest class per outer fold (about 7 to 8 per inner fold), keep the space a covariance-based or nonlinear learner sees small. Use K-1 dims for LDA, 8 to 32 for PCA->shrinkage-LDA, and up to 64 to 256 F-score features only for strongly penalized LR, TabPFN or ensembled MLPs. This follows from Hua et al.'s peaking result plus the fact that F-score selection already wins your inner CV. Treat these as ranges to tune, not thresholds from a paper.

### Gaps
- I found no study testing SIR, NCA or supervised PCA as preprocessing for networks at n < 1,000.
- No paper found tests "initialize from LR, learn a residual" on small tabular data. This is an open design that would need your own test.

## Q3. Tabular foundation models (TabPFN v2 / 2.5 / 3 / 3.5, TabICL, TabPFN-Wide)

### Takeaway
TabPFN v2 is the most practical choice for your hardware. Its weights are small and Apache-licensed with attribution, its CPU limit of 1,000 samples covers your about 480 training children, and it accepts up to about 500 features and up to 10 classes. Feed it inner-fold F-score top-k features (k = 100 to 500), or bag random 500-feature subsets. Newer checkpoints (2.5, 3, 3.5) are stronger on benchmarks but have non-commercial weight licenses, need a Prior Labs login, and (for 3.5) likely don't fit in 1 GB of RAM.

### Cited Findings
- TabPFN v2 (Nature 2025) was designed for at most 10,000 samples, 500 features and 10 classes. — [TabPFN-Wide, arXiv 2510.06162](https://arxiv.org/html/2510.06162v1); [arXiv 2502.17361](https://arxiv.org/html/2502.17361v2)
- TabPFN-2.5 (Nov 2025) targets up to 50,000 rows and 2,000 features, a 20x increase in data cells over v2. It ranks as the best default model on TabArena and beats v2 on almost all v2-compatible datasets. Weights are under the "TABPFN-2.5 License v1.0" (non-commercial). It includes distillation into an MLP or tree ensemble. — [TabPFN-2.5, arXiv 2511.08667](https://arxiv.org/pdf/2511.08667)
- TabPFN-3 was released 2026-05-12, with separate classifier (about 53M params) and regressor (about 58M params). TabPFN-3.5 was released 2026-09-15: a single multitask model of about 220M params, recommended up to 1M rows and 6,000 features (20,000 with more estimators), and up to 2x slower than v3. TabPFN-3.5-Fast has about 84M params. — [Wikipedia: TabPFN](https://en.wikipedia.org/wiki/TabPFN) (developer-reported figures; primary reports not opened)
- The `tabpfn` package (9.0.0, 2026-09-15) defaults to TabPFN-3.5. Older checkpoints are chosen with `TABPFN_MODEL_VERSION=v2` (also v2.5, v2.6, v3) or `create_default_for_version()`. Code is Apache-2.0. TabPFN-2 weights are Apache 2.0 plus an attribution requirement. Weights for 2.5, 2.6, 3, 3.5 and 3.5-Fast are non-commercial. — [PriorLabs/TabPFN GitHub](https://github.com/PriorLabs/TabPFN); [Wikipedia](https://en.wikipedia.org/wiki/TabPFN)
- CPU: a GPU is recommended. On CPU, the limit is 5,000 samples for v3/3.5/3.5-Fast and 1,000 for older versions (overridable with `TABPFN_ALLOW_CPU_LARGE_DATASET=true`). — [TabPFN GitHub](https://github.com/PriorLabs/TabPFN)
- First use opens a browser for a Prior Labs login and license acceptance. Headless use needs `TABPFN_TOKEN`. Weights can be downloaded manually from Hugging Face and passed via `model_path`. The README says data stays local. — [TabPFN GitHub](https://github.com/PriorLabs/TabPFN)
- Many classes: tabpfn-extensions has a `many_class` module. Ye et al. propose decimal output codes with sqrt(C) random permutations. — [TabPFN GitHub](https://github.com/PriorLabs/TabPFN); [arXiv 2502.17361](https://arxiv.org/html/2502.17361v2)
- Wide-data degradation: in needle-in-a-haystack tests, TabPFN v2 degrades from about 1,000 features and TabICL from about 100. On four multi-omics datasets (26K to 61K features, 247 to 440 patients), vanilla TabPFN v2 scored AUROC 0.875 to 0.902. TabICL ranged 0.718 to 0.943. RealMLP-TD (0.952 to 0.987), Random Forest and XGBoost were close to TabPFN-Wide (0.953 to 0.989). Logistic regression was not evaluated. — [TabPFN-Wide, arXiv 2510.06162](https://arxiv.org/html/2510.06162v1)
- On a 57-sample gene-expression task, TabPFN beat SVC and XGBoost and almost matched logistic regression. The authors say linear models suffice there. — [McCarter, "What exactly has TabPFN learned to do?", arXiv 2502.08978](https://arxiv.org/pdf/2502.08978) (via search snippet)
- TabICL (ICML 2025, open source) was pretrained with at most 10 classes and handles more by hierarchical classification. It reports handling 500K samples x 500 features on about 20 GB of GPU memory. Early releases were pretrained on at most 100 features. TabICLv2 (Feb 2026) claims to beat RealTabPFN-2.5 untuned on TabArena and TALENT. — [TabICL, arXiv 2502.05564](https://arxiv.org/html/2502.05564v2); [TabICLv2, arXiv 2602.11139](https://arxiv.org/pdf/2602.11139) (snippets)

### Inferences
- **RAM.** 220M fp32 params is about 0.9 GB for TabPFN-3.5 weights alone, which would not fit in about 1 GB free RAM. TabPFN-3 (53M, about 0.2 GB) or v2 (smaller; exact size not checked) should fit. This is my arithmetic, not a documented requirement.
- **Recommended design A (TabPFN v2, CPU).** For each outer and inner fold: F-score top-k on the training fold, k in {100, 200, 500}, then TabPFNClassifier(v2, n_estimators 4 to 8). Alternatively, bag 7 random 500-feature subsets and average probabilities. TabPFN has no hyperparameters to tune, so inner CV only picks k (or nothing at all), which reduces selection noise. All four targets have at most 10 classes, so the class limit isn't an issue.
- **Design B.** Bag TabPFN over different PCA-500 or F-score views and average the probabilities with your linear menu (stacking or a simple mean).
- **Fit cost.** Nested 5x4 CV x 5 partitions x 4 tasks gives about 500 fits per configuration (my count), and each TabPFN fit is a forward pass. CPU time per fit at n ≈ 480 and 500 features is not documented in what I read. It is probably seconds to a minute, but time one fit first.
- Feature names and values are anonymous numeric spectro-temporal statistics. They look like smooth continuous features, close to TabPFN's synthetic prior, which the PMLBmini analysis links to TabPFN gains (weak, correlational evidence).

### Gaps
- No source gave measured CPU time or RAM for TabPFN v2 or v3 inference at n ≈ 500.
- I did not verify whether `TabPFNClassifier` has a built-in class-balancing option (I believe a `balance_probabilities` flag exists, but did not confirm it). Post-hoc prior division (Q5) works either way.
- Mitra, TabDPT and CARTE were not researched in this budget. CARTE targets string or entity tables, so it is likely irrelevant to purely numeric features (unverified).
- No evidence was found on fine-tuning TabPFN at n ≈ 500. With 12 rare examples, fine-tuning would likely overfit (inference).

## Q4. Other small-data learners: TabM, RealMLP, MLP cocktails, GBDT, kernels

### Takeaway
If you try one more network, make it an ensembled MLP (TabM, or simply 10 to 32 seeds averaged) on F-score top-k inputs, with strong weight decay and a fixed epoch count. RealMLP has well-tuned defaults and did well on wide omics data. GBDTs are not favored at this n (PMLBmini).

### Cited Findings
- TabM is a parameter-efficient ensemble of k MLPs trained together. Each member's prediction is weak, but the average is strong. It is the best tabular DL model in its authors' large benchmark. — [Gorishniy et al., arXiv 2410.24210](https://arxiv.org/abs/2410.24210)
- TabM defaults from the README: k = 32 (16 to 24 for quick runs). n_blocks is tuned over 1 to 5 (avoid 1 unless the tuning budget is large). d_block is 64 to 1024. AdamW defaults lr = 2e-3, weight decay = 3e-4. Tuning spaces: lr log-uniform 1e-4 to 5e-3; weight decay 0 or log-uniform 1e-4 to 1e-1. Optional piecewise-linear embeddings (n_bins 2 to 128, d_embedding 8 to 32). Train on the mean of the k losses and average probabilities (not logits) at inference. Use `tabm-mini` for speed. The paper's tuning used 100 TPE trials, and the README says 30 to 50 is reasonable. Apache-2.0. — [yandex-research/tabm GitHub](https://github.com/yandex-research/tabm)
- RealMLP uses meta-tuned defaults (meta-train 118, meta-test 90 datasets, 1K to 500K samples) and is competitive with GBDTs. RealMLP plus GBDTs with good defaults is strong without tuning. Code is in pytabkit. — [Holzmüller et al., NeurIPS 2024, arXiv 2407.04491](https://arxiv.org/abs/2407.04491)
- RealMLP-TD scored among the best on the wide multi-omics tasks (AUROC 0.952 to 0.987, n = 247 to 440). — [arXiv 2510.06162](https://arxiv.org/html/2510.06162v1)
- RealMLP ranked best on the d ≥ 2,000 subset (2.14) and on the many-class subset (1.42) in Ye et al. — [arXiv 2502.17361](https://arxiv.org/html/2502.17361v2)
- Kadra et al.: plain MLPs with a per-dataset search over a "cocktail" of 13 regularizers beat specialized architectures and XGBoost on 40 datasets. — [arXiv 2106.11189](https://arxiv.org/abs/2106.11189) (abstract only; the regularizer list, architecture and budget were not verified here)
- Logistic regression is less prone to overfitting at small n, and LightGBM roughly matched it while XGBoost and CatBoost were lower (PMLBmini appendix). — [arXiv 2409.01635](https://arxiv.org/html/2409.01635v1)

### Inferences
- **Design C (TabM-mini on reduced inputs).** Inputs: inner-fold F-score top-k, k in {64, 128, 256}, robust-scaled. Settings: k = 32, n_blocks 2, d_block 128 to 256, dropout 0.1 to 0.3, AdamW lr 2e-3, weight decay in {3e-4, 1e-2, 1e-1}, full batch or batch 64. Use a logit-adjusted loss (Q5) and a fixed epoch count picked in inner CV. Keep the grid to 6 to 12 configurations so nested CV doesn't add selection noise. Kadra-style 13-regularizer searches assume budgets and data sizes far beyond yours.
- **Design D (RealMLP-TD defaults via pytabkit)** on top-k features, untuned. It costs one configuration and has good evidence on wide data.
- **Cheap non-network checks:** shrinkage LDA (Ledoit-Wolf) on F-score top 16 to 64; RBF-SVM or kernel ridge on PCA-32 with class_weight balanced; LightGBM with num_leaves 4 to 8, min_child_samples 5, strong L2 and feature_fraction 0.3. These are untested design suggestions. The evidence above suggests the GBDT will trail LR.

### Gaps
- No source here reports SNN, NODE or Gaussian-process classification results at n < 1,000 with p in the thousands. I did not research them within budget.
- The RealMLP component list and default values were not read (abstract only).

## Q5. Rare-class handling inside networks (and for every model)

### Takeaway
For a macro-recall metric, the best-founded and cheapest fix is logit adjustment. Train normally, then predict argmax over [log p(y|x) − τ·log π_y], with τ = 1 (or tune τ in inner CV), or train with the adjusted loss. It works the same for TabPFN, MLPs and LR. Resampling (SMOTE, oversampling) damages calibration and did not improve discrimination in clinical LR studies.

### Cited Findings
- Logit adjustment adds per-label offsets of τ·log(prior) to the logits, either post hoc or inside the softmax cross-entropy loss. It is Fisher-consistent for the balanced error, i.e., the average per-class error, which is exactly 1 − macro recall. — [Menon et al., ICLR 2021, arXiv 2007.07314](https://arxiv.org/abs/2007.07314)
- LDAM loss plus deferred re-weighting (DRW): train with plain ERM until the learning rate is annealed, then switch to inverse-frequency re-weighting at a lower learning rate. Re-weighting or re-sampling from the start was worse than vanilla ERM before annealing. — [Cao et al., NeurIPS 2019, arXiv 1906.07413](https://arxiv.org/abs/1906.07413v2)
- Random under-/oversampling and SMOTE with (ridge) logistic regression gave strongly miscalibrated models with no AUC gain. Shifting the probability threshold gave similar sensitivity and specificity gains without the calibration damage. — [van den Goorbergh et al., JAMIA 2022, PMC9382395](https://pmc.ncbi.nlm.nih.gov/articles/PMC9382395); follow-up with ML models: [Carriero et al., arXiv 2404.19494](https://arxiv.org/html/2404.19494v1)
- A survey that frames mixup as a generalization of SMOTE for deep imbalanced classification exists. — ["From SMOTE to Mixup for Deep Imbalanced Classification", arXiv 2308.15457](https://arxiv.org/pdf/2308.15457) (title only; not read)

### Inferences
- **Apply post-hoc prior division to TabPFN.** It is trained to output p(y|x) under the training priors, so dividing its probabilities by class frequency (τ = 1) targets macro recall directly. This step is probably required for TabPFN to compete on your metric.
- **In networks**, use the logit-adjusted cross-entropy with τ = 1, or plain CE plus post-hoc adjustment. LDAM-DRW was designed for long training schedules on images, and with about 10 rare examples it has little room to act.
- Mixup or SMOTE in feature space: no small-tabular evidence found. Given the calibration findings, rank them below logit adjustment.

### Gaps
- No tabular study comparing balanced softmax, logit adjustment, class-balanced loss and mixup at n < 1,000 was found.

## Q6. Regularization and model selection with tiny data

### Takeaway
Ensembling (seeds or TabM-style) is the most consistently supported regularizer in the tabular DL literature. Keep inner-CV search spaces tiny, because selection noise with 12-example classes can easily exceed the gaps between models.

### Cited Findings
- TabM's gains come from averaging many weak sub-MLPs, and the README suggests monitoring the ensemble and stopping when it is optimal. — [arXiv 2410.24210](https://arxiv.org/abs/2410.24210); [TabM GitHub](https://github.com/yandex-research/tabm)
- In Ye et al., TabPFN v2 untuned beat baselines that had 100 Optuna trials each on n < 10,000 data. — [arXiv 2502.17361](https://arxiv.org/html/2502.17361v2)
- McElfresh et al. found that light tuning often matters more than the model family. — [arXiv 2305.02997](https://arxiv.org/abs/2305.02997)
- PMLBmini attributes LR's competitiveness at small n to less overfitting. — [arXiv 2409.01635](https://arxiv.org/html/2409.01635v1)

### Inferences
- **Early stopping without a validation split:** pick a fixed epoch count (and weight decay) in the inner CV, then retrain on the full outer-training fold for that many epochs. Average 5 to 10 seeds. SWA over the last 25% of epochs is a cheap extra (unsourced here).
- **Weight decay:** search on a log grid from 1e-4 to 1e-1 (TabM's range). At n ≈ 480 the upper end is likely to win.
- **Selection noise:** with about 10 rare-class children per fold, one child changes that class's recall by about 10 points and macro recall by about 2 points over 5 classes (my arithmetic). Prefer default or untuned learners (TabPFN, RealMLP-TD) or grids of at most 6 to 12 points, and report repeat-partition spread.

### Gaps
- I found no tabular-specific evidence on SWA or snapshot ensembles at n < 1,000, and none on how inner-CV fold count affects selection quality for such small classes.
