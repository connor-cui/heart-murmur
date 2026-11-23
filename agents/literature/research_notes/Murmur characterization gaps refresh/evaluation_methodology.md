# Evaluation methodology for a small, imbalanced medical-audio classification study

Scope: recommendations to refine `docs/evaluation_protocol.md` (v2) in light of `agents/reviews/critique_round_1.md`. Study facts used below come from those two files and `results/tables/precision_analysis_label_counts_only.csv`: 568 children (598 records), five attribute tasks with 3–4 classes (rarest: Mid timing n = 12), UMS = macro recall on pooled out-of-fold (OOF) predictions from one grouped 5-fold partition, a paired child-level stratified bootstrap (2,000 resamples), 14 arms, a primary endpoint of M − B0-cw on macro-UMS over four non-grading tasks, δ = 3 points, and Holm over five per-task contrasts.

How this file separates facts from advice: **Cited Findings** are statements from sources that were opened (or, where marked, only their abstract/metadata or a secondary summary). **Inferences** are recommendations or reasoning by the researcher, not claims made by the sources. Note: `results/run_logs/setup/precision_mdd_log.txt` is 0 bytes, so no paired minimum-detectable-difference (MDD) numbers exist in the repo yet; the only precision numbers are single-model CI half-widths of 4.7–8.5 UMS points per task (`precision_analysis_label_counts_only.csv`).

---

## Q1. Comparing two models evaluated by CV on the same small dataset: is a paired bootstrap of pooled OOF predictions adequate, and should repeated CV (e.g. 3×5) be added?

### Takeaway
The paired child-level bootstrap of pooled OOF predictions is a reasonable and common way to quantify **test-sample** uncertainty for a fixed set of trained models, but it treats the OOF predictions as fixed and so ignores **training-set, partition and seed variability**. Bates, Hastie & Tibshirani show that naive CV intervals undercover because fold results are correlated. The proportionate fix is to keep the declared analysis as primary, label its CI as conditional on the trained models, and add a declared 3×5 repeated-partition **sensitivity analysis** for the primary contrast only (M vs B0-cw), with an optional corrected repeated-CV t-test as a second opinion.

### Cited Findings
- Bates, Hastie & Tibshirani prove for OLS that CV does not estimate the error of the model fitted to the data at hand. It estimates the average prediction error of models fitted on other training sets from the same population. They say the same holds for data splitting, bootstrapping and Mallows' Cp. Published in JASA (DOI 10.1080/01621459.2023.2197686). — [arXiv 2104.00673](https://arxiv.org/abs/2104.00673); [Semantic Scholar record with JASA DOI](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1080/01621459.2023.2197686?fields=title,year,venue,abstract,externalIds)
- Bates et al.: standard CV confidence intervals "may have coverage far below the desired level". Because each point is used for both training and testing, fold accuracies are correlated and the usual variance estimate is too small. — [arXiv 2104.00673](https://arxiv.org/abs/2104.00673)
- In their opening example, intervals with nominal 10% miscoverage had 31% miscoverage. To reach nominal coverage they had to be widened by a factor of about 1.6. Naive CV intervals elsewhere had miscoverage two to three times the nominal rate. — [Bates et al., full text PDF (arXiv)](https://arxiv.org/pdf/2104.00673)
- Bates et al. propose nested CV to estimate the variance and obtain roughly correct coverage. They report needing a large number of random splits (for example 200) for the estimate to stabilise, and they say nested CV is more computationally intensive. — [Bates et al., full text PDF](https://arxiv.org/pdf/2104.00673)
- Bates et al. note, citing Yang (2007) and Wager (2020), that for CV, comparing two models is statistically easier than estimating prediction error. They do not develop model-comparison intervals themselves. — [Bates et al., full text PDF §1.2](https://arxiv.org/pdf/2104.00673)
- Bates et al. (abstract): when producing CIs from simple data splitting, one should not refit the model on the combined data, because doing so invalidates the CIs. — [Semantic Scholar abstract](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1080/01621459.2023.2197686?fields=title,year,venue,abstract,externalIds)
- Nadeau & Bengio (NIPS 1999 version, abstract only): ML papers often use significance tests that do not account for variability from the choice of training set. The authors analyse the variance of the CV estimate, including training-set variability, propose two new variance estimators, and find in simulation that these perform well compared with the statistics Dietterich (1998) considered. — [NeurIPS proceedings page](https://papers.nips.cc/paper/1661-inference-for-the-generalization-error)
- The corrected resampled t-test (Nadeau & Bengio, later rewritten by Bouckaert & Frank for repeated k-fold CV) replaces the naive variance factor 1/n with (1/n + n_test/n_train), where n is the number of fold-level differences. *Secondary sources only (the R package `correctR` and its documentation); the original 2003 Machine Learning paper was paywalled.* — [correctR resampled_ttest documentation](https://search.r-project.org/CRAN/refmans/correctR/html/resampled_ttest.html); [correctR source](https://github.com/hendersontrent/correctR/blob/HEAD/R/resampled_ttest.R)
- Bouckaert & Frank (PAKDD 2004, "Evaluating the replicability of significance tests for comparing learning algorithms", DOI 10.1007/978-3-540-24775-3_3) report that some common tests give different conclusions when the experiment is rerun with different random splits. Tests that use multiple runs of k-fold CV (for example 10×10 with the variance correction) are more replicable, and 5×2cv has low replicability. *Secondary summary from search results; the primary PDF link returned HTTP 410.* — [search summary citing the paper](https://www.scribd.com/document/420835230/Bouckaert-Calibrated-Tests); [Semantic Scholar record](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1007/978-3-540-24775-3_3?fields=title,year,venue)
- Dietterich (1998), "Approximate statistical tests for comparing supervised classification learning algorithms", Neural Computation 10(7):1895–1923 (DOI 10.1162/089976698300017197). *The abstract and text could not be retrieved (403 and an unreadable PDF), so its conclusions are not restated here as fact.* — [Semantic Scholar record](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1162/089976698300017197?fields=title,year,venue)
- Raschka (2018), in an arXiv review that cites this literature, recommends "the combined F-test 5x2 cross-validation and nested cross-validation" for comparing algorithms when datasets are small, and bootstrap methods for uncertainty in performance estimates. — [arXiv 1811.12808](https://arxiv.org/abs/1811.12808)
- Varoquaux (2017 preprint): CV error bars at typical neuroimaging sample sizes are large, about ±10% for 100 samples, and the standard error across folds strongly underestimates the true uncertainty. — [arXiv 1706.07581](https://arxiv.org/abs/1706.07581)
- Ojala & Garriga describe repeating a CV error estimate r times because CV error varies with the random split. They found r = 10 repetitions (with k = 100 permutations) gave "sufficiently stable results". — [JMLR 11 (2010), PDF p. 1838](https://www.jmlr.org/papers/volume11/ojala10a/ojala10a.pdf)

### Inferences
- **What the current paired bootstrap captures:** sampling variability of *which children* are in the evaluation set, given one fixed set of OOF predictions, with pairing cancelling child-level difficulty shared by both models. **What it does not capture:** (a) variability from which children were in the training folds (training-set variability, the central point of Nadeau & Bengio and Bates et al.); (b) variability from the particular 5-fold partition (seed 76); (c) seed or initialisation variability of M, partly averaged by the 3-seed ensemble; (d) correlation between OOF predictions from overlapping training sets, which by Bates et al.'s argument makes intervals that assume independent test points too narrow. The CI should therefore be described as *"uncertainty over children, conditional on the trained models and this partition"*, a wording the protocol §5 already approaches. It should not be described as a CI for the true generalisation difference.
- **Recommendation (proportionate):** keep the declared single-partition paired bootstrap as the primary analysis, since changing it now adds forking-path risk. Add, as a **declared sensitivity analysis for the primary contrast only (M vs B0-cw)**:
  1. Two more grouped, stratified 5-fold outer partitions (3×5 in total). Choose their seeds by the same label-count-only rule (every Formulation-A class in every four-spot test fold). Rebuild the inner folds inside each and rerun only M and B0-cw. This addresses critique item C7.
  2. For each partition, report the pooled-OOF macro-UMS difference with its paired bootstrap CI. Then report the **range across the 3 partitions** and a repeat-averaged estimate: for each bootstrap draw of children, average the per-partition differences, which keeps the children paired across partitions.
  3. Optionally, as a second opinion only, run the Bouckaert–Frank corrected repeated k-fold t-test on the 15 fold-level differences in **macro-UMS over the four tasks**, using the factor (1/15 + n_test/n_train ≈ 1/15 + 0.25). Do not run it per task: with Mid timing n = 12, each test fold holds only about 2–3 Mid children, so per-fold UMS is unstable.
  4. Pre-state the reading: "robust" means that the sign of the difference, and the superiority or non-inferiority verdict, is the same in all three partitions. If it differs, report the result as partition-sensitive.
- Do **not** attempt Bates-style nested CV: it needs hundreds of splits and would exceed a student CPU budget.
- Do not refit on all data and then report the CV CI as that refitted model's CI. This is consistent with Bates et al.'s data-splitting warning.

### Gaps
- Could not open Dietterich (1998) or the original Nadeau & Bengio (2003) Machine Learning article (paywall or 403). The formula above comes from secondary implementations.
- Could not open Bouckaert & Frank's primary PDF (HTTP 410). The replicability claims are from a secondary summary.
- Found no source that directly validates a *paired bootstrap over pooled OOF predictions* for macro-recall differences. Its coverage under training-set variability is unverified. A small simulation (for example, synthetic data with a known zero difference and repeated partitions) would be needed to check it.

---

## Q2. Non-inferiority/superiority margins and multiple comparisons

### Takeaway
Bender & Lange (2001) directly support the protocol's structure. A single primary endpoint needs no adjustment. A confirmatory family should be adjusted with Holm, which is as simple as Bonferroni and more powerful. Exploratory analyses may go unadjusted but must be labelled exploratory and not used for decisions. No ML-specific methodological standard for choosing δ was found. Published AI studies justify margins ad hoc. δ should therefore be justified by an explicit argument and checked against the paired MDD, which has not yet been computed.

### Cited Findings
- Bender & Lange: adjustments for multiple testing "are required in confirmatory studies whenever results from multiple tests have to be combined in one final conclusion and decision." — [J Clin Epidemiol 2001;54:343–9 (PDF copy)](https://www.alanaragonblog.com/wp-content/uploads/2012/12/2001-Adjusting-for-multiple-testing%E2%80%94when-and-how.pdf)
- Bender & Lange: in exploratory studies without a prespecified key hypothesis, adjustments "are not strictly required"; the authors prefer no adjustment, say "significant" exploratory results should be clearly labelled as exploratory, and say multiplicity corrections cannot rescue inference on data-generated hypotheses. — [same PDF](https://www.alanaragonblog.com/wp-content/uploads/2012/12/2001-Adjusting-for-multiple-testing%E2%80%94when-and-how.pdf)
- Bender & Lange: the simplest approach to multiple endpoints is to specify a single primary endpoint, which makes adjustment unnecessary, but all other endpoints are then subsidiary and have "only … an exploratory rather than a confirmatory interpretation." — [same PDF](https://www.alanaragonblog.com/wp-content/uploads/2012/12/2001-Adjusting-for-multiple-testing%E2%80%94when-and-how.pdf)
- Bender & Lange: Bonferroni has low power and should be used only when the number of tests is small (about fewer than 5) and the test statistics are only weakly correlated. Holm "is just as simple and generally applicable as the Bonferroni method, but much more powerful". Both still ignore correlation; resampling-based adjustment is more powerful for highly correlated tests but computer-intensive. — [same PDF](https://www.alanaragonblog.com/wp-content/uploads/2012/12/2001-Adjusting-for-multiple-testing%E2%80%94when-and-how.pdf)
- Bender & Lange: closed-testing procedures allow tests of single components within a primary family while preserving the family-wise error rate. Whatever the choice, authors should state why and how analyses were done and which error rate is controlled. Subgroup differences call for interaction tests, which generally have low power. — [same PDF](https://www.alanaragonblog.com/wp-content/uploads/2012/12/2001-Adjusting-for-multiple-testing%E2%80%94when-and-how.pdf)
- The FDA's guidance "Non-Inferiority Clinical Trials to Establish Effectiveness" (final, November 2016) covers how to choose the NI margin and test the NI hypothesis. *Only the landing page was opened; the M1/M2 margin method was not read.* — [FDA guidance page](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/non-inferiority-clinical-trials)
- CONSORT extension for non-inferiority and equivalence trials (Piaggio et al., JAMA 2012, DOI 10.1001/jama.2012.87802). *Metadata only; contents not opened.* — [Semantic Scholar record](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1001/jama.2012.87802?fields=title,year,venue)
- Examples of AI-study margins found by search: a dental-crown generation study used a 5-percentage-point margin chosen a priori as "conservative" and borrowed from dental trials, acknowledging the endpoints differ. A cardiovascular-screening ML audit pre-specified a 0.005 AUROC margin, said to lie below any plausibly meaningful difference. These are ad hoc, not methodological standards. — [arXiv 2512.21890](https://arxiv.org/pdf/2512.21890); [arXiv 2609.11838](https://arxiv.org/pdf/2609.11838)

### Inferences
- **The structure is sound.** One primary endpoint (no adjustment) plus a Holm-adjusted per-task family plus unadjusted, CI-only exploratory and robustness arms matches Bender & Lange's confirmatory/exploratory split. Two refinements:
  1. **State the error-rate structure explicitly**, as Bender & Lange require. The simplest defensible version is a **gatekeeping (fixed-sequence) rule**: test the five per-task H1 contrasts with Holm at α = 0.05 *only if* the primary endpoint shows superiority (or non-inferiority, whichever is declared). This keeps family-wise error at 0.05 across both levels, a closed-testing argument. If instead the per-task family is tested regardless, say it is a separate family with its own α = 0.05, so the overall FWER exceeds 0.05.
  2. Because the five per-task contrasts share children and are positively correlated, Holm is conservative. That is acceptable at this scale. A resampling-based max-T adjustment (Westfall–Young style, computable from the same 2,000 paired bootstrap draws) is a possible upgrade, but it is optional for a student project.
- **Remove p-values from non-confirmatory output.** `run_compare` currently prints `p_two_sided_approx_bootstrap_sign` for every pair. For explanatory and robustness arms, print the difference and its 95% CI only (critique C1.2), as Bender & Lange's "label as exploratory" implies.
- **Justifying δ (recommendation; no ML-specific standard was found):** write a three-part justification in `decisions.md` before any FULL run.
  1. *Practical irrelevance:* 3 macro-UMS points over four tasks corresponds to roughly one in 33 children per class being re-classified. Say why the student judges a loss of that size unimportant for a characterization tool. This is a judgement, so state it as one.
  2. *Noise floor:* δ should be at least as large as non-substantive variation. Compare it with the seed-to-seed SD of pooled UMS (already reported, §5) and the across-partition spread from Q1. If seed SD alone is about 2–3 points, δ = 3 is barely above noise.
  3. *Detectability:* compute the **paired** MDD for the primary macro endpoint (critique C2; the log file for this is empty). If the 95% CI half-width of the paired macro difference exceeds δ, non-inferiority at δ = 3 is close to unreachable even when the models are equal. The protocol must say so in advance and either widen δ with a justification or state that only large effects are detectable. Do not tune δ after seeing results. If it is changed, report both values, as the protocol already says.
- Keep superiority and non-inferiority reported as *one* CI read against two thresholds (0 and −δ). This is standard and needs no extra multiplicity correction for the switch, provided both are declared in advance.

### Gaps
- No primary methodological source on choosing NI margins for ML benchmark comparisons was found. The FDA guidance (M1/M2, preserving a fraction of the control effect) was not opened beyond its landing page, so the analogy is not detailed here.
- No paired MDD numbers exist in the repo yet, so whether δ = 3 is detectable is unknown.

---

## Q3. Confidence intervals for macro recall / balanced accuracy with very rare classes

### Takeaway
The protocol's resampling scheme (children resampled with replacement within each true class) is a **stratified cluster bootstrap**. It is appropriate because recall is conditional on true class, and it guarantees every class is present in every resample. Its weak point is per-class recall for classes of 9–14 children, where percentile bootstrap intervals are coarse and collapse at 0% or 100%. Report per-class recall with a score-type interval (Wilson or Jeffreys) and the counts. Keep the bootstrap for UMS and for paired differences.

### Cited Findings
- Ojala & Garriga give the Monte Carlo standard deviation of a resampling-based p-value as √(p(1−p)/k), bounded by 1/(2√k). The same logic applies to bootstrap tail estimates: precision depends on the number of resamples. — [JMLR 11 (2010), PDF p. 1837](https://www.jmlr.org/papers/volume11/ojala10a/ojala10a.pdf)
- Varoquaux: standard errors across CV folds strongly underestimate the true uncertainty, and error bars are about ±10% at n = 100. — [arXiv 1706.07581](https://arxiv.org/abs/1706.07581)
- Brodersen et al. (ICPR 2010), "The balanced accuracy and its posterior distribution" (DOI 10.1109/ICPR.2010.764), is the primary reference for a Bayesian (beta-posterior) interval on balanced accuracy. *Metadata only; the abstract was not retrievable.* — [Semantic Scholar record](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1109/ICPR.2010.764?fields=title,year,venue)
- Brown, Cai & DasGupta (Statistical Science 2001, DOI 10.1214/ss/1009213286), "Interval estimation for a binomial proportion", is the standard reference comparing Wald, Wilson, Jeffreys and Agresti–Coull intervals. *The page returned no text, so its conclusions are not quoted here.* — [Project Euclid page](https://projecteuclid.org/journals/statistical-science/volume-16/issue-2/Interval-Estimation-for-a-Binomial-Proportion/10.1214/ss/1009213286.full)
- TRIPOD+AI item 23a asks authors to report model performance estimates with confidence intervals, including for any key subgroups. — [TRIPOD+AI checklist PDF](https://www.tripod-statement.org/wp-content/uploads/2019/12/TRIPODAI_checklist.pdf)

### Inferences
- **Keep** the stratified-by-true-class child bootstrap for UMS and for paired UMS differences. Stratification fixes the class sizes, which suits recall (a per-class conditional quantity) and avoids resamples with an empty class, a case where `hm.eval.metrics.ums` errors. Pure cluster (child) resampling without stratification would sometimes draw 0 Mid children (n = 12 of 583). Mention this in the protocol as the reason for stratification.
- **Per-class recall:** report `x/n` and a **Wilson** (or Jeffreys) 95% interval rather than a bootstrap percentile interval. With n = 12, a bootstrap percentile interval for observed 12/12 is [100%, 100%], which is misleading. Wilson gives a non-degenerate lower bound. *This rests on background knowledge of Brown, Cai & DasGupta (2001), which could not be opened here.*
- **UMS CI method:** percentile intervals from 2,000 resamples are adequate for a student project. If the bootstrap distribution of UMS is visibly skewed (likely for timing), BCa is a cheap upgrade, but not required. Report the number of resamples, the stratification and the unit (child) in the table caption.
- **Minimum reporting set per task and arm:** pooled UMS with 95% CI; per-class recall with x/n and a Wilson CI; the confusion matrix (counts); murmur-class UMS among true-Present children with its CI. Flag classes with n < 15 (already done). Per-fold UMS can be shown, but say that fold-to-fold spread understates uncertainty (Varoquaux).
- **Do not** compute per-class recall p-values or claim per-class "wins" for Mid (n = 12) or AV (n = 9). A ±25–30-point interval is expected at these sizes.

### Gaps
- Could not open the abstracts or text of Brodersen 2010 or Brown–Cai–DasGupta 2001. The Wilson/Jeffreys preference is stated from background knowledge.
- No source was found that evaluates bootstrap coverage specifically for macro recall with classes of about 10, so coverage of the UMS CI at this size is unverified.

---

## Q4. Label-permutation tests and negative controls as leakage checks

### Takeaway
Ojala & Garriga's Test 1 permutes the class labels, reruns the **entire** CV procedure on each permuted dataset, and computes p = (#{permuted ≥ observed} + 1)/(k + 1). They used 1,000 permutations for small datasets and 100 for medium ones. For this study, permute at the **child** level, jointly across all labels, within outer folds. Given the cost of M, use about 99 permutations for B0-cw and 19–99 for M. One "significant" negative-control CI among about 10 is expected by chance, so pre-state a family-level rule.

### Cited Findings
- Ojala & Garriga Test 1 builds the null distribution by permuting labels, testing whether the classifier found real class structure. Test 2 permutes features within class, testing whether the classifier uses dependencies between features. — [JMLR 11:1833–1863 (2010), abstract](https://www.jmlr.org/papers/v11/ojala10a.html)
- Their empirical p-value is p = (|{D′ : e(f, D′) ≤ e(f, D)}| + 1)/(k + 1). The +1 is justified because the original data is itself one randomisation. — [Ojala & Garriga PDF p. 1837](https://www.jmlr.org/papers/volume11/ojala10a/ojala10a.pdf)
- Monte Carlo SD of the p-value is √(p(1−p)/k). Sequential-testing approaches often need only about 30 permutations for inference at α = 0.05. — [Ojala & Garriga PDF p. 1837](https://www.jmlr.org/papers/volume11/ojala10a/ojala10a.pdf)
- In their experiments they ran the full CV procedure on each randomised dataset, using 1,000 randomised datasets for small datasets and 100 for medium ones. They found r = 10 repeats of the original CV with k = 100 permutations sufficiently stable. — [Ojala & Garriga PDF pp. 1838, 1851](https://www.jmlr.org/papers/volume11/ojala10a/ojala10a.pdf)
- Phipson & Smyth: permutation p-values in the literature are often understated by about 1/m (m = number of permutations). This matters in multiple-testing contexts. They argue permutation p-values should never be zero. — [Stat Appl Genet Mol Biol 2010, DOI 10.2202/1544-6115.1585 (abstract)](https://api.semanticscholar.org/graph/v1/paper/DOI:10.2202/1544-6115.1585?fields=title,year,venue,abstract)
- Kapoor & Narayanan (Patterns 2023): leakage was found in 17 fields affecting 294 papers. They propose a taxonomy of eight leakage types, from textbook errors to open research problems, and "model info sheets" for researchers to test for each type. In their civil-war case study, complex ML models did not substantively beat logistic regression once leakage was corrected. — [Patterns 2023, DOI 10.1016/j.patter.2023.100804 (abstract)](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1016/j.patter.2023.100804?fields=title,year,venue,abstract); [arXiv 2207.07048](https://arxiv.org/abs/2207.07048)

### Inferences
- **What to permute:** the unit is the child, so permute the *label vector* across children, never across records or spots. Each child keeps all its recordings and spots, and all its labels (five attributes, presence and location) move together as one block. This preserves inter-label correlations, which matters for the multitask heads. Keep `group_id` and fold membership fixed and permute **within each outer fold**. Each test fold's class composition then stays as it was (the folds were stratified on labels), and the null becomes "no association between audio and labels, given fold class counts". Rebuild class weights and z-score statistics inside each permuted run, exactly as in the real pipeline. A permutation test that skips these steps does not test the pipeline.
- **How many:** the cost of each permutation is a full outer CV.
  - B0-cw (fast): 99–199 permutations (smallest attainable p = 0.01 or 0.005).
  - M (3 seeds × 5 folds; expensive): use 1 seed and 19 permutations (smallest p = 0.05) as a sanity check, or 99 if CPU time allows.
  - Always use the (b + 1)/(k + 1) formula (Ojala; Phipson & Smyth), never b/k.
- **What the permutation test adds beyond the synthetic negative control:** the synthetic null (§8) checks that the pipeline cannot invent signal from labels alone. A real-data label permutation also checks real-data-specific leaks, such as duplicate or near-duplicate recordings across the 140 repeat-campaign children, or metadata correlated with fold assignment. Both map onto Kapoor & Narayanan's call to test each leakage type. A one-page "model info sheet" listing each leakage type and the check that addresses it would also be a strong, cheap addition to `student_guide.md`.
- **Interpreting a single significant result in many tests:** the negative control produces about 10 CIs (B0 and M × 5 attributes). If they were independent, P(at least one excludes chance | no leakage) ≈ 1 − 0.95¹⁰ ≈ 40%. Pre-declare one of these rules:
  - **Holm across the leakage family** (declare "leakage" only if a Holm-adjusted p < 0.05), or
  - **magnitude plus replication:** declare leakage if any task exceeds chance by more than a pre-set amount (for example, 5 UMS points), or if the same task exceeds chance again on the replicate null draw. The protocol commit mentions a "negative control + replicate".

  Also report the *mean* null UMS per task against 1/K, since a systematic small excess across all tasks is more worrying than one outlier.
- The current §8 criterion ("each attribute's CI must include 1/K") is strict and will fail by chance fairly often. Revise it to one of the rules above before running it.

### Gaps
- Ojala & Garriga do not discuss grouped or clustered data. Permuting within folds at the child level is the researcher's adaptation, not a quoted recommendation.
- Kapoor & Narayanan's taxonomy labels (L1.1 and so on) were not visible in the abstract pages opened, so specific type names are not listed here.

---

## Q5. Handling a confounded label (grade ≈ number of auscultation sites where the murmur was heard)

### Takeaway
No source found addresses this exact confound. Two adjacent sources do bear on it. Hidden-stratification work shows that aggregate metrics can mask large failures in subsets defined by spurious correlates, and TRIPOD+AI asks for performance with CIs in key subgroups. The proportionate analysis is a **pre-declared stratified evaluation** within the "heard at all four" stratum, the oracle reference rule (already declared), and a **model-based spread control**. "Partial dependence" in the usual sense does not apply, because spread is not a model input.

### Cited Findings
- Oakden-Rayner et al. (ML4H workshop at NeurIPS 2019): hidden stratification means a model performs poorly on clinically important subsets that were not identified during training or testing, although overall performance looks high. They observed relative performance differences above 20% on such subsets, which arose in low-prevalence subsets, low-label-quality subsets, subsets with subtle features, and subsets with spurious correlates. They recommend evaluating hidden stratification as a core part of medical imaging ML deployment. — [arXiv 1909.12475](https://arxiv.org/abs/1909.12475)
- TRIPOD+AI 23a: report performance with CIs "including for any key subgroups". 12d: describe how heterogeneity in performance across clusters was handled. 23b: report heterogeneity across clusters if examined. — [TRIPOD+AI checklist PDF](https://www.tripod-statement.org/wp-content/uploads/2019/12/TRIPODAI_checklist.pdf)
- Bender & Lange: to show that an effect differs between subgroups, a test of interaction is appropriate, though such tests generally have low power. A priori subgroups with hypotheses can be tested with multiplicity adjustment. A posteriori subgroups are exploratory. — [J Clin Epidemiol 2001 (PDF)](https://www.alanaragonblog.com/wp-content/uploads/2012/12/2001-Adjusting-for-multiple-testing%E2%80%94when-and-how.pdf)
- Study facts (from the protocol and critique, not external sources): Loud ⇒ heard at all four spots, 46/46; heard at all four ⇒ Loud, 46/71 (25 are II/VI Soft); I/VI ⇒ heard at fewer than four, 46/46. The annotation-based reference rule gets grading UMS 0.886. — `docs/evaluation_protocol.md` §7; `agents/reviews/critique_round_1.md` B1, C4

### Inferences
- **Recommended analyses, in priority order (all declared before FULL runs):**
  1. **Within-stratum discrimination, the only clean test of loudness.** In the "heard at all four" stratum (25 Soft vs 46 Loud), report Soft and Loud recall, with Wilson CIs and counts, and their mean (a 2-class within-stratum UMS, chance = 0.5) for M, B0 and B0-cw. Pre-state: *"Grading is interpreted as loudness estimation only if the within-stratum UMS lower 95% bound exceeds 0.5."* With 25 Soft children, the Soft recall CI will be about ±18–20 points, so state that this test only detects large effects.
  2. **Oracle reference rule (0.886):** keep it, labelled as an annotation-based ceiling or comparator, not a model.
  3. **Model-based spread control** (critique C4.3): predict "murmur heard at this spot" per spot (targets already exist for B0-heard), count predicted spots, and apply "Loud iff 4". If this audio-only spread rule matches M's grading UMS within its paired CI, the grading head adds nothing beyond spread. This is the most informative single analysis and is cheap given the B0-heard arm.
  4. **Conditional analysis instead of partial dependence:** spread is a property of the annotations, not an input, so partial-dependence plots do not apply. The analogous analysis is a small table or logistic model of *predicted Loud* against *true grade* and *heard-at-all-four* (two binary factors, true-Present children only). A non-zero true-grade effect *within* spread levels is evidence of loudness information. With these counts this is descriptive only, and the interaction test will have low power (Bender & Lange).
  5. **Error audit (hidden stratification):** list the 25 Soft-at-all-four children and show which arms call them Loud. A case-level failure table is cheap and convincing for judges.
- Keep grading out of the primary endpoint (already done in v2). Report grading as a secondary endpoint *always* alongside items 1–3.

### Gaps
- No medical-ML or epidemiology source was found on a label that is nearly a deterministic function of an annotation-derived covariate. The recommendations are adapted from the subgroup and hidden-stratification literature. Shortcut-learning sources (for example Geirhos et al. 2020; DeGrave et al. 2021) were not opened in this pass.

---

## Q6. Calibration reporting for multiclass medical classifiers: is it worth adding?

### Takeaway
It is worth adding in a limited form. Report a multiclass Brier score plus a reliability diagram for **presence** (and optionally the most-audible location), and fit a single-parameter temperature on inner-fold predictions. Temperature scaling cannot change argmax predictions, so UMS is unaffected and the main endpoint is not touched. Calibration curves for 12-child classes are not estimable, so do not report per-rare-class calibration. TRIPOD+AI explicitly asks how class-imbalance methods affect calibration, which applies directly to class-weighted training.

### Cited Findings
- Guo et al. (ICML 2017): modern neural networks are poorly calibrated, and depth, width, weight decay and batch normalisation affect calibration. Temperature scaling, a single-parameter variant of Platt scaling, is "surprisingly effective" on most datasets. — [arXiv 1706.04599 (abstract)](https://arxiv.org/abs/1706.04599)
- Van Calster et al. (BMC Medicine 2019), "Calibration: the Achilles heel of predictive analytics": calibration of regression and ML risk models gets little attention, and poor calibration can mislead and harm decisions. They advise balancing model complexity against sample size at development, assessing calibration at validation, and note that calibration curves require sufficiently large samples. *Abstract only; the full text redirected to a login.* — [Semantic Scholar abstract, DOI 10.1186/s12916-019-1466-7](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1186/s12916-019-1466-7?fields=title,year,venue,abstract)
- TRIPOD+AI 12e: specify all measures and plots used to evaluate performance (for example discrimination, calibration, clinical utility) and, if relevant, to compare multiple models. Item 13: if class-imbalance methods were used, state why and how, "and any subsequent methods to recalibrate the model or the model predictions". — [TRIPOD+AI checklist PDF](https://www.tripod-statement.org/wp-content/uploads/2019/12/TRIPODAI_checklist.pdf)
- The TRIPOD+AI glossary says calibration "is best assessed graphically", with predicted values on the x axis and observed values on the y axis. — [TRIPOD+AI, BMJ 2024;385:e078378](https://www.bmj.com/content/385/bmj-2023-078378)
- CLAIM 2024 item 38 asks for estimates of diagnostic accuracy with uncertainty (for example 95% CIs) and mentions calibration curves. — [CLAIM 2024, PMC11304031](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031)
- Critique C8 notes that the structured report thresholds presence at 0.5 on a class-weighted model, which shifts probabilities toward rare classes, so the threshold is not neutral. — `agents/reviews/critique_round_1.md` C8

### Inferences
- **Recommendation (small, declared secondary analysis):**
  1. For **presence** (3 classes, Present about 119 children) and, optionally, **location** (n = 120), report the multiclass Brier score on pooled OOF probabilities, plus a top-label reliability diagram with about 5 equal-count bins, both before and after temperature scaling.
  2. Fit the temperature *per outer fold* on that fold's inner-validation predictions only (inner fold 0, where early stopping is already chosen). Apply it to the outer test fold, never fit it on OOF test predictions. Because T rescales all logits equally, argmax and hence all UMS results are unchanged. State this so judges see the primary endpoint is untouched.
  3. Report ECE only as a secondary number, with its bin count. Treat it cautiously at these sample sizes: it is bin-dependent and noisy with about 100 events. *This is a background-knowledge caution, not quoted from a source opened here.*
  4. Do **not** report calibration for attribute classes with fewer than about 50 children (Mid, Diamond, High, AV). Per Van Calster et al., curves need large samples.
  5. If the "structured report" framing with probabilities stays, describe the class-weighting → calibration effect and the temperature fix under TRIPOD+AI item 13.
- If CPU or time is short, this is the lowest-priority item here. It does not affect any declared hypothesis.

### Gaps
- Van Calster et al.'s specific sample-size guidance for calibration curves (and their calibration hierarchy) was not visible in the abstract, so no number is given here.
- No source opened gives a minimum sample size for reliable multiclass ECE.

---

## Q7. Reporting guidelines: TRIPOD+AI, CLAIM, CONSORT-AI. Which items apply to a retrospective public-dataset model-development study?

### Takeaway
**TRIPOD+AI (2024)** is the primary guideline. It covers development and/or evaluation of prediction models using regression *or* ML, and its "D" items apply to this study. **CLAIM 2024** is written for medical imaging but has transferable items on partitions, patient-level separation, the reference standard, uncertainty and failure analysis, so it is a useful supplementary checklist. **CONSORT-AI** is for randomised trials of AI interventions and does not apply.

### Cited Findings
- TRIPOD+AI (Collins et al., BMJ 2024;385:e078378): it covers studies that develop and/or evaluate prediction models using any regression or ML method and supersedes TRIPOD 2015. It has 27 main items (52 subitems), marked D (development), E (evaluation) or D;E, plus a 13-item abstract checklist. — [BMJ](https://www.bmj.com/content/385/bmj-2023-078378); [tripod-statement.org](https://www.tripod-statement.org/)
- TRIPOD+AI items most relevant here, with wording from the official checklist — [TRIPOD+AI checklist PDF](https://www.tripod-statement.org/wp-content/uploads/2019/12/TRIPODAI_checklist.pdf):
  - **10 (D;E):** explain how the study size was arrived at and justify that it was sufficient to answer the research question.
  - **11 (D;E):** missing data handling.
  - **12a (D):** how data were used for development and evaluation, including whether they were partitioned.
  - **12c (D):** model type, rationale, all model-building steps including hyperparameter tuning, and the method of internal validation.
  - **12d (D;E):** heterogeneity across clusters (refers to TRIPOD-Cluster).
  - **12e (D;E):** all measures and plots and their rationale, and how multiple models were compared.
  - **13 (D;E):** class-imbalance methods and any recalibration.
  - **14 (D;E):** fairness approaches.
  - **18c–18f:** protocol access, registration (or a statement of none), data and code sharing.
  - **23a/23b:** performance with CIs including key subgroups, and heterogeneity across clusters.
  - **25:** interpretation, including fairness.
  - **26:** limitations, including sample size, overfitting and their effect on statistical uncertainty.
- The TRIPOD+AI glossary defines internal validation as evaluating performance in the same population the model was developed on, with cross-validation as an example. Evaluation data should be distinct from data used for training, hyperparameter tuning or model selection. — [BMJ](https://www.bmj.com/content/385/bmj-2023-078378)
- tripod-statement.org lists TRIPOD-LLM (for large language models) and a TRIPOD Clustered Data section. Neither is the main guideline for this study. — [tripod-statement.org](https://www.tripod-statement.org/)
- CLAIM 2024 (Tejani et al., Radiology: AI 2024;6(4):e240300) has 44 items.
  - Item 19: assignment of data to training, optimisation and test partitions.
  - Item 20: sets "should be disjoint at the patient level or higher".
  - Items 14–15: reference-standard method and rationale, including its errors and biases.
  - Items 28–29: metrics, and statistical measures of significance and uncertainty.
  - Item 30: robustness and sensitivity analysis.
  - Items 37–38: performance with uncertainty such as 95% CIs, and calibration curves.
  - Item 39: failure analysis of incorrect results.
  - Scope is medical imaging; it was not extended to radiomics or pathomics.

  — [PMC11304031](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031)

### Inferences
- **Recommendation:** add a `docs/reporting_checklist.md` (or an appendix to REPORT) that maps each **TRIPOD+AI D and D;E item** to the file or section that answers it, and marks E-only items (12f, 12g, 24) as "not applicable: no external evaluation". The mappings that need new text are:
  - **Item 10, sample size:** state that the cohort size is fixed by the public dataset and cite the precision and MDD tables as the sufficiency argument. This makes the paired MDD computation (Q2) a reporting requirement, not just good practice.
  - **Item 12d / 23b, clusters:** treat the two CirCor campaigns (2014 and 2015) as clusters. The optional leave-one-campaign-out analysis (critique C9) answers this directly.
  - **Item 13, class imbalance:** describe inverse-frequency class weights and, if adopted, the temperature recalibration (Q6).
  - **Item 14 / 23a / 25, fairness and subgroups:** report UMS by age group and sex if CirCor metadata allows. Otherwise say it was not assessed. The grade-spread strata (Q5) are also "key subgroups" for 23a.
  - **Items 18c–18d:** point to `docs/evaluation_protocol.md` and its git history as the protocol. State the study was **not registered** in a public registry, but was pre-declared with timestamps in git.
- Use **CLAIM** as a secondary cross-check, especially items 14–15 (single-annotator reference standard and its label noise, critique C10), 20 (child-level disjointness with `group_id`), 30 (robustness arms) and 39 (failure analysis, for example the Soft-at-all-four children in Q5). Say explicitly that CLAIM targets imaging and is used here only by analogy.
- **CONSORT-AI** (and SPIRIT-AI) are for clinical trials of AI interventions. Say "not applicable (no prospective trial)". *Its scope was not verified in an opened source this pass; stated from background knowledge.*

### Gaps
- The CONSORT-AI scope statement was not opened. No audio- or auscultation-specific reporting guideline was searched for or found.
- The TRIPOD+AI "Explanation and Elaboration" paper was not opened, so the detailed expectations behind each item (for example what counts as adequate sample-size justification for an ML development study) are not summarised.
