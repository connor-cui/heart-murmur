# Designing and running a very large pipeline search on a small medical dataset without fooling yourself, and how to line it up with ISEF

Accessed 2026-12-04. Project context read (read-only): `REPORT.md` (C-cycle already does a nested choice among 60 scikit-learn pipelines per task; three partitions with seeds 76, 6 and 45; paired MDD ≈ 0.04–0.06, D26), `docs/evaluation_protocol.md` (v2 plus Amendment A), and `research_notes/ISEF and CinC requirements/isef_cinc_requirements.md`. That earlier note already covers forms, the public-data exemption, AI rules and timing, and this note does not repeat them.

**How sources are marked.**
- "(fetched)": I read the page this session. For most of these, only the abstract or landing page was available.
- "(search summary)": the claim came from a search-engine synthesis and the full text was not read.
- "(URL from prior knowledge, UNVERIFIED this session)": I know the reference, but its page was not retrieved here. The report writer should check these before quoting.

---

## 1. Selection bias and the winner's curse when picking the best of many configurations

### Takeaway
The best inner-CV score among many configurations is biased upward. The bias grows with the number of configurations and with the variance of the selection criterion, and on small data it can be as large as real differences between algorithms. The only honest performance estimate of a "search then pick" procedure comes from treating the whole search as the learning algorithm and wrapping it in an outer loop (nested CV). At this project's noise level, roughly 100 effectively independent, equally good configurations push the expected optimism of the best one up to about the MDD (an inference, worked through below).

### Cited Findings
- Cawley & Talbot (2010) argue that a low-variance selection criterion matters as much as an unbiased one. Over-fitting the selection criterion causes a "surprisingly large" loss of performance, "of comparable magnitude to differences in performance between learning algorithms". Some common evaluation practices are biased by it, and the problem applies to any criterion optimised over a finite sample, not just CV. — [JMLR 11:2079–2107, abstract page (fetched)](https://jmlr.org/papers/v11/cawley10a.html)
- scikit-learn's nested-vs-non-nested example uses an SVM grid on Iris over 30 trials. Non-nested CV beats nested CV by an average of 0.0076 accuracy (SD 0.0078). The page says the non-nested score is "overly-optimistic", attributes the analysis to Cawley & Talbot, and says the size of the effect depends mainly on dataset size and model stability. — [scikit-learn nested CV example (fetched)](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)
- Tibshirani & Tibshirani (2009): "The minimum value of the cross-validation error can be biased downward as an estimate of the test error at that same value of the tuning parameter." They propose a bias estimate built from the per-fold error curves: the gap between each fold's curve at the chosen θ̂ and that fold's own minimum. It needs essentially no extra computation. They present it as a cheap alternative to Varma & Simon's nested CV. — [arXiv 0908.2904 abstract (fetched)](https://arxiv.org/abs/0908.2904); [Annals of Applied Statistics 3(2):822–829, DOI (search summary)](https://www.doi.org/10.1214/08-AOAS224)
- In later simulations, the Tibshirani correction removed the downward bias but sometimes introduced upward bias. — [Guan 2018, arXiv 1801.02817 (search summary)](https://arxiv.org/pdf/1801.02817)
- Varma & Simon (2006) is the original paper that showed CV error is biased when tuning parameters are chosen by CV on the same data, and that nested CV gives an almost unbiased estimate. The page could not be fetched (redirect or bot check), so no numbers from it are given here. — [BMC Bioinformatics 7:91 (UNVERIFIED this session: fetch blocked)](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-7-91)
- Bates, Hastie & Tibshirani: standard CV confidence intervals can have coverage "far below the desired level". Each point is used for both training and testing, which correlates the fold errors, so the naive variance estimate is too small. Their nested CV variance estimate gives "approximately correct coverage" in many cases where naive intervals fail. For OLS, CV estimates the average error of models trained on other datasets from the same population, not the error of the specific fitted model. — [arXiv 2104.00673 (fetched)](https://arxiv.org/abs/2104.00673). The related DOI 10.1080/01621459.2023.2197686 points to JASA 2023 (the journal is inferred from the ISSN, not stated on the page).

### Inferences
- **Rule S1. The search is the algorithm.** Every pipeline choice, including the order of steps, must be made inside the inner loop of each outer training fold. The outer test fold is scored once, on the winner of that fold's search. The project already does this for C-cycle's 60 pipelines (REPORT §C-cycle). Scaling up to hundreds or thousands of configurations does not change the rule. It only makes breaking it more expensive.
- **Rule S2. Never report the best inner-CV score, or the best of the outer scores across configurations, as a performance estimate.** If the agent ranks configurations by their outer-fold scores and reports the top one, that is the non-nested estimate in Cawley & Talbot's sense, and it is biased upward.
- **Rule S3. How many configurations before the optimism exceeds the MDD?** This is my own worked calculation, not taken from a source. Treat it as an order-of-magnitude guide.
  - Suppose K configurations all have the same true macro recall, and their estimated differences from a reference have standard error σ.
  - The expected maximum of K independent N(0, σ²) draws is about E[max Z_K]·σ. Standard order-statistic values: E[max Z] ≈ 1.54 for K = 10, 2.51 for K = 100 and 3.24 for K = 1000.
  - An MDD of 0.05 at 80% power and two-sided α = 0.05 implies σ ≈ 0.05 / 2.8 ≈ 0.018.
  - Expected optimism of the apparent winner is therefore ≈ 0.028 at K = 10, ≈ 0.045 at K = 100 and ≈ 0.058 at K = 1000.
  - So at roughly 100 effectively independent configurations, the optimism reaches the MDD band (0.04–0.06).
  - Configurations that share features or folds are positively correlated, so the effective K is far below the raw count. Thousands of near-duplicates may behave like tens.
  - The agent could estimate the effective K empirically, for example from the eigenvalues of the matrix of per-child correctness across configurations. That is a suggestion, not a sourced method.
- **Rule S4. Report a selection-bias estimate.** Report (a) the nested outer estimate as the headline, (b) the non-nested best score next to it, and (c) the gap between them. Optionally also report the Tibshirani–Tibshirani-corrected minimum. A large gap is itself a finding: the search over-fitted.
- **Rule S5. Keep the selection criterion low-variance.** This follows Cawley & Talbot's point about variance. Options include repeated inner CV, choosing the simplest configuration within one SE of the inner best (the "one-standard-error rule"; UNVERIFIED this session as to source), and selecting on macro recall pooled over the inner folds rather than an average of noisy per-fold values.

### Gaps
- No source found gives a closed-form "configurations before bias > MDD" number for grouped, stratified, nested CV. S3 is my derivation.
- The Varma & Simon numerical results (null data, inflated accuracy) could not be retrieved, and Cawley & Talbot's specific remedies (for example regularising the selection criterion) were not confirmed from the full text.

---

## 2. Design of experiments for the pipeline search: factorial, fractional, staged, and order factors

### Takeaway
Full factorial designs estimate every interaction but grow multiplicatively. Fractional factorial and screening designs (Plackett–Burman, Taguchi) estimate main effects cheaply but confound interactions. Adaptive methods (successive halving, Hyperband, Bayesian optimisation) find a good configuration fast but give no clean effect estimates. fANOVA can attribute performance variance to factors after the fact. For an honest ISEF project, the defensible design has two parts. First, a pre-declared, enumerated grid (full factorial over a few factors, fractional over the rest), run entirely inside nested CV. Second, a functional-ANOVA-style decomposition of the results for explanation, not selection.

### Cited Findings
- Hyperband (Li et al.) treats hyperparameter search as a pure-exploration, infinite-armed bandit problem. It allocates resources such as epochs or data subsets adaptively and calls successive halving repeatedly with different budget trade-offs. — [JMLR 18(185):1–52 (URL from prior knowledge, UNVERIFIED this session)](https://jmlr.org/papers/v18/16-558.html)
- fANOVA (Hutter, Hoos & Leyton-Brown 2014) fits a random-forest surrogate to configuration-to-performance data. It decomposes the surrogate's variance into main effects and pairwise interactions of hyperparameters, giving each factor's "importance". — [PMLR v32 (ICML 2014) (URL from prior knowledge, UNVERIFIED this session)](https://proceedings.mlr.press/v32/hutter14.html)
- scikit-learn provides `HalvingGridSearchCV` and `HalvingRandomSearchCV` (successive halving) alongside the exhaustive `GridSearchCV`. — [scikit-learn grid search user guide (URL from prior knowledge, UNVERIFIED this session)](https://scikit-learn.org/stable/modules/grid_search.html)
- ISEF's science rubric rewards "Variables and controls are defined, appropriate, and complete". Popular ISEF guidance stresses testing one variable at a time. — [ISEF Grand Award Criteria (fetched)](https://www.societyforscience.org/isef/grand-award/criteria/); one-variable-at-a-time point from a search summary of Society for Science pages (not individually verified).

### Inferences
- **Rule D1. Freeze a factor table before running anything.** List each factor (for example: feature set, scaler, feature selector and k, resampler, classifier family, class weighting) with its levels. Count the full factorial. If it is under about 2,000 cells per task per partition at the measured fit cost (REPORT: under 1 s for most families, but 85 s for RBF SVM and 258 s for LDA on 3,340 features), run it in full. Otherwise use a resolution-IV or higher fractional design over the cheap factors and a full factorial over the 2–3 factors you have hypotheses about.
- **Rule D2. Prefer factorial to one-factor-at-a-time (OFAT) for the search.** OFAT, which is what the project's explanatory arms do ("Only one factor changes per explanatory arm", protocol §4), cannot detect interactions. For example, a resampler may help only with a linear model. The two framings fit together. Present the factorial as a designed experiment with declared factors (this answers the "variables and controls" criterion). Keep the confirmatory comparisons as pre-declared single contrasts.
- **Rule D3. Order and permutation factors.** Handle step order with explicit levels, not free permutations.
  - Most orderings are either equivalent or invalid. For example, scaling is irrelevant to tree models, and resampling must come after any step fitted on the class distribution, inside training only.
  - Enumerate only the orderings that are valid and could plausibly differ (for example, select-then-scale versus scale-then-select for univariate filters). Encode each one as a level of a factor called "order".
  - Fit every step on inner-training children only. This includes resampling (SMOTE and similar), which must never touch validation or test children.
  - Synthetic children must not cross group boundaries. That is a sourced-in-principle rule (all fitting on training only; protocol §2); applying it to resamplers is my extension.
- **Rule D4. Explain afterwards with fANOVA or ordinary ANOVA, but do not select with it.** Run the variance decomposition on the outer-fold scores after the search and report it as exploratory ("which factors mattered"). Doing it on inner scores is fine for diagnosis. Never feed the decomposition back into a second round of selection that is scored on the same outer folds.
- **Rule D5. Only stage the search if every stage happens inside each outer fold.** Successive halving or Hyperband may be used inside the inner loop to save compute, because it is just part of the algorithm. Using it across outer folds, or pruning based on outer results, turns the outer folds into a validation set.

### Gaps
- I did not fetch primary sources on Plackett–Burman or Taguchi designs, or on fractional-factorial resolution, for ML pipelines. Those are standard design-of-experiments textbook material, but they are uncited here.
- I found no paper that specifically studies "order of preprocessing steps" as a factor in ML pipelines.

---

## 3. Multiple-comparison control and honest reporting of all combinations

### Takeaway
Use different tools for different questions.
- **Confirmatory, few contrasts:** the existing paired child bootstrap with Holm (already declared).
- **Pairwise comparisons on correlated CV scores:** Nadeau–Bengio corrected resampled t-test, or the Bayesian correlated t-test with a ROPE set to the MDD.
- **Ranking many pipelines:** a Friedman test with a Nemenyi or critical-difference diagram, over folds × partitions as blocks.
- **Showing everything:** a specification curve or multiverse plot, as description, not as a test of the winner.

### Cited Findings
- Nadeau & Bengio's corrected resampled t-test inflates the variance of the mean difference by a factor of (1/J + n_test/n_train) over J splits, because overlapping training sets make naive t-tests anti-conservative. — [Nadeau & Bengio 2003, "Inference for the Generalization Error", Machine Learning 52 (search summary via ResearchGate)](https://www.researchgate.net/publication/227049463_Inference_for_the_Generalization_Error); R implementation: [correctR](https://hendersontrent.github.io/correctR/)
- Bouckaert & Frank (2004) recommended the corrected test for repeated k-fold CV for replicability. It is conservative. — [search summary citing arXiv 2606.04010](https://arxiv.org/pdf/2606.04010) (secondary; UNVERIFIED against the original)
- Benavoli et al. (2017) argue that ML should abandon null-hypothesis significance testing (NHST) for comparing classifiers and use Bayesian analysis instead. — [JMLR 18(77), abstract page (fetched)](https://jmlr.org/papers/v18/16-305.html). The Bayesian correlated t-test with correlation ρ = n_test/n_total and a region of practical equivalence (ROPE) comes from the same paper's body and is UNVERIFIED this session (only the abstract was read).
- Demšar (2006) recommends the Wilcoxon signed-rank test for two classifiers and Friedman with Nemenyi post-hoc for many, shown as a critical-difference diagram. — [JMLR 7:1–30 (URL from prior knowledge, UNVERIFIED this session)](https://jmlr.org/papers/v7/demsar06a.html). Caveat: Demšar's blocks are independent datasets. With one dataset, folds and partitions are not independent blocks, so the diagram is descriptive only (inference).
- Multiverse analysis (Steegen, Tuerlinckx, Gelman & Vanpaemel 2016): run all reasonable processing paths and report the whole set, so readers can see how much arbitrary choices matter and selective reporting becomes visible. — [Perspectives on Psychological Science 11(5):702–712 (search summary)](https://www.psychologicalscience.org/journals/perspectives/1745691616658637/); [PDF copy](https://errorstatistics.com/wp-content/uploads/2016/10/steegen-et-al-2016-increasing-transparency.pdf)
- Critiques: Rohrer and colleagues warn against treating multiverse results as the default answer, and against including specifications that are not equally reasonable. — [Rohrer et al. draft (search summary)](https://sites.stat.columbia.edu/gelman/research/unpublished/rohrer_multiverse.pdf). Olsson-Collentine et al. (Psychological Methods 2023) found that multiverse results often fail to replicate across samples, and recommend preregistering a preferred analysis and reporting the multiverse openly. — (search summary, same search; UNVERIFIED primary)
- Specification curve analysis (Simonsohn, Simmons & Nelson 2020, Nature Human Behaviour 4:1208–1214): plot every reasonable specification's estimate in sorted order, with an indicator panel showing which choices produced each one. Joint inference uses a permutation or bootstrap null. — [Nature Human Behaviour (UNVERIFIED this session: fetch redirected to a login)](https://www.nature.com/articles/s41562-020-0912-z)

### Inferences
- **Rule M1. Keep the confirmatory family tiny and unchanged.** The grid adds no new confirmatory hypotheses unless they are declared before results, for example "the nested-search winner (as a procedure) versus M or the B0-cw reference, macro recall over 4 tasks, Holm with the existing family". Every per-configuration contrast is exploratory, so no p-values (consistent with Amendment A: "no p-values for explanatory or robustness arms").
- **Rule M2. If a family of many configurations must be tested, use Holm for strong control of the family-wise error rate,** or Benjamini–Hochberg for false-discovery-rate control when the aim is screening. BH assumes independence or positive dependence, which is plausible for correlated pipelines but unverified. Apply the correction to child-level paired bootstrap p-values, which already respect the unit of analysis.
- **Rule M3. Equivalence before superiority.** Set a ROPE of ±0.04 (the lower edge of the MDD). Then most of the grid can be honestly reported as "practically equivalent to the reference", which is the expected and publishable result at n = 598.
- **Rule M4. Use a specification curve as the main "we tried every combination" figure.**
  - Plot the outer-fold macro recall of each configuration, sorted, with 95% bootstrap CIs.
  - Below it, add an indicator panel showing the level of each factor.
  - Mark the MDD band around the reference.
  - Shade the nested-search procedure's own estimate separately. It is not a point on the curve, because it uses a different winner in each fold.
  - Caption it as descriptive. Per Rule S2, the best point on the curve is not an estimate.

### Gaps
- No source found on applying Friedman or Nemenyi when the blocks are CV folds of one dataset. The treatment above is an inference.
- The Simonsohn 2020 full text could not be retrieved to confirm the exact steps of its permutation inference.

---

## 4. Confirmation layer when partitions share children

### Takeaway
The three partitions (primary, rep1, rep2) contain the same 598 children. Agreement across them shows robustness to how the folds were cut, not independent replication. A real confirmation layer needs either data never touched by the search, or a locked, pre-registered final nested CV whose procedure was fixed before its results were seen.

### Cited Findings
- Bates et al.: CV estimates the expected error over training sets from the population, and naive intervals ignore the correlation between folds. — [arXiv 2104.00673 (fetched)](https://arxiv.org/abs/2104.00673)
- The project already defines "robust" as a lower bound above 0 in all three partitions, and notes that this "still covers only partition variability". — REPORT.md (local, read-only)
- Olsson-Collentine et al.: multiverse results often fail to replicate across samples. — (search summary in §3; UNVERIFIED primary)

### Inferences
- **Rule C1. Select on primary, then confirm the procedure on rep1 and rep2.** Freeze the search procedure (grid, inner CV, tie-break rule, code hash) after looking at the primary partition, then run it unchanged on rep1 and rep2. Do not freeze the winning configuration: re-running the search on rep1 and rep2 is the honest version, because a frozen winner was chosen using children who are test children in the other partitions. Re-scoring a primary-chosen configuration on rep1 and rep2 leaks information, since every rep1 test child influenced the primary selection.
- **Rule C2. Name it as what it is.** In writing, call cross-partition agreement "partition-robustness". Do not call it "replication" or "external validation".
- **Rule C3. Hold the external option in reserve.** Before any grid runs, write down an external dataset (for example a different public PCG set) as a future confirmation. Do not use it during the search. If no such dataset fits the label set, say so as a limitation.
- **Rule C4. Pool across partitions only for description.** Averaging over 3 partitions × 5 folds reduces the variance of the estimate, which protects against noise, but it does not remove selection bias. Repeated-CV variance is the reason for the Nadeau–Bengio correction.

### Gaps
- I did not retrieve a source that formally analyses re-using the same children across repeated partitions as a "confirmation" step.

---

## 5. Reproducibility and audit for long unattended runs

### Takeaway
Pre-register the grid, give every job a content-addressed ID, write results atomically to an append-only store, make the queue resumable, and record the seeds, code hash, environment and partition for every row. Report against TRIPOD+AI (prediction-model reporting) and, if imaging-style AI checklists are wanted, CLAIM.

### Cited Findings
- TRIPOD+AI (Collins et al., BMJ 2024;385:e078378) is a 27-item reporting checklist for prediction models built with regression or machine learning. It replaces TRIPOD 2015. — [BMJ (URL from prior knowledge, UNVERIFIED this session)](https://www.bmj.com/content/385/bmj-2023-078378)
- The CLAIM checklist (Checklist for Artificial Intelligence in Medical Imaging) was updated in 2024 (Tejani et al., Radiology: AI). Its scope is imaging, so applying it to audio is by analogy. — [Radiology: AI 2024 (URL from prior knowledge, UNVERIFIED this session)](https://pubs.rsna.org/doi/10.1148/ryai.240300)
- The protocol already requires TRIPOD+AI (Amendment A) and a resumable synthetic end-to-end gate (§8). — `docs/evaluation_protocol.md` (local)
- ISEF judges score "Reproducibility of results" and examine the student notebook. — [ISEF Grand Award Criteria (fetched)](https://www.societyforscience.org/isef/grand-award/criteria/)

### Inferences (operational rules for the overnight agent)
- **A1. Pre-register first.** Commit `grid.yaml` (factors, levels, the fractional design if any, selection metric, tie-break rule, confirmatory contrasts, ROPE) plus a decision-log entry (D46+) before the first scored job. Record the git commit hash in every result row.
- **A2. Give each job an ID.** Job ID = hash(config, task, partition, outer fold, seed, code hash). Write results to `results/grid/<job_id>.json` via temp-file-then-rename. On restart, skip any job ID whose file exists. A manifest CSV lists all planned job IDs, so completion is measurable.
- **A3. Seed everything** (numpy, sklearn `random_state`, resampler, torch), and derive per-job seeds from the job ID.
- **A4. Fail safely.** Log failures as rows with a status code, never as silent omissions. Time out over-long fits and log them. Cap joblib workers to avoid the OOM already seen with LDA on 3,340 features (REPORT).
- **A5. Lock the outer folds.** Outer test predictions are written per job but are not read by any selection code. A unit test should assert that selection functions only receive inner-fold scores.
- **A6. Run controls first.** Run the synthetic positive and negative controls (§8 of the protocol) on the grid code path before the real run. The negative control matters most here: a grid search on null data should give a nested estimate near chance, while the non-nested best will sit above chance. That gap is a direct demonstration of the winner's curse that can go on the poster (suggestion).
- **A7. Stop and leave a report.** The agent stops after the pre-registered grid. It writes a summary (counts, failures, nested estimates, specification curve) and does not start a second, results-driven grid without a new logged decision.

### Gaps
- TRIPOD+AI and CLAIM item texts were not fetched this session.

---

## 6. ISEF: judging criteria, research-plan expectations, past heart-sound winners, AI and data rules

### Takeaway
ISEF scores out of 100. The breakdown is Research Question 10, Design and Methodology 15, Execution 20, Creativity and Impact 20, and Presentation 35 (poster 10, interview 25). Execution explicitly rewards "Reproducibility of results", "Appropriate use of mathematical and statistical methods" and "enough data to support the interpretation". The interview rewards understanding of "limitations". A heart-murmur ML project (HM-Detect) won a First Award in Systems Software at ISEF 2025, so the topic is competitive in a computing category.

### Cited Findings
- Science rubric: I Research Question (10: clear focused purpose, contribution to field, testable); II Design and Methodology (15: well-designed plan and data collection; variables and controls defined, appropriate, complete); III Execution (20: systematic collection and analysis; reproducibility; appropriate mathematical and statistical methods; sufficient data); IV Creativity and Potential Impact (20); V Presentation (35 = poster 10 + interview 25). The interview covers clear answers, basic science, "interpretation and limitations of results", degree of independence, impact and ideas for further research. Engineering projects swap in Research Problem, Design (explores alternatives, identifies a solution, prototype) and Construction and Testing (prototype tested under multiple conditions). Judges examine the student notebook. Creativity and Presentation get special emphasis. The page has no specific guidance for computational projects. — [ISEF Grand Award Judging Criteria (fetched)](https://www.societyforscience.org/isef/grand-award/criteria/)
- Research Plan elements (Rationale; question/hypothesis/goal; procedures including the data source; Risk and Safety; Data Analysis; Bibliography), written before experimentation; public-dataset exemption; AI rules (Form 2A disclosure, prompt log, no AI-written plan, abstract or poster). — see `research_notes/ISEF and CinC requirements/isef_cinc_requirements.md` Q1–Q3, sourced to the [2027 Forms PDF](https://sspcdn.blob.core.windows.net/files/Documents/SEP/ISEF/2027/Forms/All.pdf), [Human Participants](https://www.societyforscience.org/isef/international-rules/human-participants/) and the [AI Use Table](https://sspcdn.blob.core.windows.net/files/Documents/SEP/ISEF/2026/Rules/Generative-AI-Use-Table.pdf). The AI Use Table allows AI to "help identify appropriate statistical tests or software tools" with a prompt log, but "Interpretation of data must be done by the student researcher."
- Past winners in heart-sound and medical-audio ML:
  - **ISEF 2025, Systems Software (SOFT057):** "HM-Detect: Murmur Detection and Classification Methodology Using A Novel C^2-LSTM Architecture for Multi-Modal Signals", Ram Sivaraman, Acton Boxborough Regional HS (MA). First Award, $6,000. — [Regeneron ISEF 2025 Full Awards (fetched)](https://www.societyforscience.org/press-release/regeneron-isef-2025-full-awards/). Its abstract (dataset, metrics) was not found.
  - **ISEF 2025, Biomedical Engineering (ENBM033):** "Wearable Stethoscope Array for Cardiopulmonary Sound Localization and Interference Suppression Using Beamforming", Kayley Xu, The Bishop's School (CA). Second Award, $2,400. — [same page (fetched)](https://www.societyforscience.org/press-release/regeneron-isef-2025-full-awards/)
  - **"The Virtual Cardiologist", Robotics and Intelligent Machines,** Shiv Mehrotra-Varma (Clovis North HS). Fourth Award, $500, plus ACM and INCOSE special awards. It tested 26 deep-learning models across three tasks, including pathologic-murmur detection (LSTM autoencoder, AUC 0.92). Each model was tested on two independent datasets, and the murmur model was clinically validated on 323 outpatients with a custom stethoscope. — [ISEF abstract database (fetched)](https://abstracts.societyforscience.org/Home/FullAbstract?ISEFYears=0%2C2022%2C&Category=Any+Category&AllAbstracts=True&FairCountry=Any+Country&FairState=CA&ProjectId=25252). **Year conflict:** the page shows "2024", but the URL filter says 2022 and the INCOSE prize mentions the "2022 INCOSE International Symposium", so 2022 is more likely. Unresolved.
  - **ISEF 2021:** "Employing Adversarial Machine Learning and Computer Audition for Smartphone-Based Real-Time Arrhythmia Classification in Heart Sounds", Aditya Kendre. Listed among special awards, not confirmed as a Grand Award. — [Regeneron ISEF 2021 Special Awards (search summary)](https://www.societyforscience.org/press-release/2021-regeneron-isef-sao-awards/)
  - **ISEF 2016 (outside the 2018–2026 window, for context):** "Investigations into Cardiology: Categorizing Heart Rhythms using Machine Learning", Oliver Hamilton. Grand Award. — [Intel ISEF 2016 Grand Award winners (search summary)](https://www.societyforscience.org/press-release/intel-isef-2016-grand-award-winners/)

### Inferences
- **Rule I1. Map the grid onto the rubric.**
  - *Design and Methodology (15):* the pre-registered factor table is the "variables and controls"; the reference arm and the synthetic controls are the controls.
  - *Execution (20):* nested CV, three partitions, the paired child bootstrap and the job manifest give "systematic", "reproducible" and "appropriate statistics".
  - *Creativity (20):* showing the winner's curse (non-nested versus nested gap, null-data demo) and the specification curve is unusual at ISEF. That is an inference: no source on how common it is.
  - *Interview (25):* the student must be able to explain, in their own words, why the best configuration's score is not the result. This is the "limitations" criterion. The AI Use Table requires the student to do the interpretation.
- **Rule I2. Choose the category deliberately.** HM-Detect won in Systems Software, and Virtual Cardiologist placed in Robotics and Intelligent Machines. A rigorous-evaluation project with no hardware fits Computational Biology and Bioinformatics (CBIO) or Systems Software. I did not fetch the category definitions.
- **Rule I3. A null or equivalence result is reportable.** The rubric rewards sound method and understanding of limitations, not a winning number. "Hundreds of pipelines, none beats the reference by more than the MDD, and here is the proof we didn't fool ourselves" is a legitimate conclusion.
- **Rule I4. Keep AI provenance.** The overnight agent's work counts as AI-generated code and analysis under the AI Use Table. Keep the prompt and run logs for the Form 2A attachment. The student writes the plan amendments, interpretation, abstract and poster text.

### Gaps
- The current CBIO and Systems Software category definition pages were not fetched.
- The HM-Detect abstract, and any 2018–2024 Grand Award heart-sound project abstracts, were not found. The abstract database search was not done systematically.
- I found no published sub-point breakdown below the five headline criteria beyond the bullets quoted.
