# What "research grade" means for a clinical-audio ML study (pediatric murmur characterization on CirCor v1.0.3)

Scope note: these notes cover reporting guidelines, risk-of-bias tools, statistics for model comparison, sample size, calibration/fairness, external validation, leakage, and publishing venues. Project facts are taken from the brief and from the project's own `docs/data_card.md` (four-spot cohort: 598 patients; per-task eligible n 583-584; Normal 465; murmur classes: Timing Early 41 / Mid 12 / Holo 65; Shape Decrescendo 24 / Diamond 22 / Plateau 72; Pitch Low 55 / Medium 33 / High 31; Quality Blowing 53 / Harsh 65; Grading Soft 73 / Loud 46; singletons Late-systolic, Crescendo, Musical excluded). Items marked "(not fetched this session)" are from prior knowledge and should be checked before citing.

## Q1. What do TRIPOD+AI (2024), PROBAST+AI (2025), CLAIM (2024), DECIDE-AI (2022) and REFORMS (2024) require, and which items apply to a retrospective multiclass audio classification study?

### Takeaway
TRIPOD+AI (27 items) is the primary reporting guideline and applies almost in full to a development-plus-internal-validation study; PROBAST+AI is the matching risk-of-bias tool reviewers will mentally apply; REFORMS (32 items, 8 modules) covers the ML-science specifics (leakage, baselines, model selection, uncertainty) that TRIPOD+AI treats briefly. CLAIM 2024 is imaging-specific and applies only by analogy; DECIDE-AI applies only to live clinical evaluation and is not applicable here.

### Cited Findings
**TRIPOD+AI (Collins et al., BMJ 2024;385:e078378, checklist version 11-Jan-2024)**
- 27-item checklist plus a 13-item TRIPOD+AI for Abstracts checklist; supersedes TRIPOD 2015, which "should no longer be used"; applies irrespective of whether regression or ML is used — [PMC record / search summary](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11025451/); [Birmingham record](https://research.birmingham.ac.uk/en/publications/tripodai-statement-updated-guidance-for-reporting-clinical-predic/)
- Item wording below is from the official checklist PDF — [TRIPOD+AI checklist PDF](https://www.tripod-statement.org/wp-content/uploads/2019/12/TRIPODAI_checklist.pdf):
  - 3a: explain healthcare context "including whether diagnostic or prognostic"; 3b: target population, intended purpose in the care pathway and intended users; 3c: "Describe any known health inequalities between sociodemographic groups".
  - 5a/5b: data sources, rationale, representativeness; dates of participant accrual.
  - 6a-c: setting, number and location of centres, eligibility criteria.
  - 7: data pre-processing and quality checking, "including whether this was similar across relevant sociodemographic groups".
  - 8a-c: outcome definition and consistency of assessment across groups; 8b: "If outcome assessment requires subjective interpretation, describe the qualifications and demographic characteristics of the outcome assessors"; 8c: blinding of outcome assessment.
  - 9a-c: predictor choice and pre-selection; definition; qualifications of predictor assessors where subjective.
  - 10: "Explain how the study size was arrived at ... and justify that the study size was sufficient to answer the research question. Include details of any sample size calculation."
  - 11: missing data handling.
  - 12a: how data were used/partitioned "considering any sample size requirements"; 12c: model type, rationale, "all model-building steps, including any hyperparameter tuning, and method for internal validation"; 12d: heterogeneity across clusters (see TRIPOD-Cluster); 12e: "Specify all measures and plots used ... (e.g., discrimination, calibration, clinical utility) and, if relevant, to compare multiple models".
  - 13 (Class imbalance): "If class imbalance methods were used, state why and how this was done, and any subsequent methods to recalibrate the model or the model predictions".
  - 14 (Fairness): "Describe any approaches that were used to address model fairness and their rationale".
  - 15 (Model output): probabilities vs classification, "how the thresholds were identified".
  - 16: differences between development and evaluation data.
  - 18c-f (Open science): protocol access, registration ("or state that the study was not registered"), data sharing, code sharing.
  - 19: patient and public involvement "or state no involvement".
  - 20a-c: participant flow (diagram), characteristics table incl. demographics and number of outcome events, differences across demographic groups.
  - 21: "Specify the number of participants and outcome events in each analysis (e.g., for model development, hyperparameter tuning, model evaluation)".
  - 22: full model specification (code/object) to allow third-party evaluation.
  - 23a: "Report model performance estimates with confidence intervals, including for any key subgroups (e.g., sociodemographic)"; 23b: heterogeneity across clusters.
  - 25-27: interpretation incl. fairness; limitations "(such as a non-representative sample, sample size, overfitting, missing data)"; handling of poor-quality inputs; user expertise; next steps for applicability and generalizability.

**PROBAST+AI (Moons et al., BMJ 2025;388:e082505, published 24 March 2025)**
- Two parts (model development; model evaluation), each with four domains: participants and data sources, predictors, outcome, analysis; applicability rated for the first three domains; 16 signalling questions for development (quality + applicability) and 18 for evaluation (risk of bias + applicability) — [search summary of BMJ article via Oxford ORA](https://ora.ox.ac.uk/objects/uuid:8b15c087-459b-43fa-ad03-1f66ed6ba370); [Birmingham record](https://research.birmingham.ac.uk/en/publications/probastai-an-updated-quality-risk-of-bias-and-applicability-asses/)
- Overall rating driven by the worst domain (one high-concern domain gives high concern overall), per a review that applied the tool — [arXiv 2507.16876](https://arxiv.org/pdf/2507.16876)
- Emphasises bias and fairness, evaluation of training datasets, stakeholder involvement; aligned with TRIPOD+AI; may replace original PROBAST — [Oxford NDORMS news](https://www.ndorms.ox.ac.uk/news/probast-ai-guidelines-updated-to-improve-ai-quality-assessment)

**REFORMS (Kapoor et al., Science Advances 2024;10(18):eadk3452)**
- 32 items in 8 modules, consensus of 19 researchers across CS, statistics, social and biomedical sciences; intended for authors, referees and journals — [Princeton project page](https://reforms.cs.princeton.edu/); [PMC11092361](https://pmc.ncbi.nlm.nih.gov/articles/PMC11092361)
- Items most relevant here (from Table 1) — [PMC11092361](https://pmc.ncbi.nlm.nih.gov/articles/PMC11092361):
  - 1a "State the population or distribution about which the scientific claim is made"; 1c motivation for ML.
  - 2a-e computational reproducibility: dataset DOI, code DOI/version, compute infrastructure, README, "a reproduction script to produce all results reported in the paper".
  - 3e "State the sample size and outcome frequencies"; 3f missing data "split by class for a categorical outcome variable"; 3g representativeness.
  - 4a-c exclusions with rationale, corrupt samples, transformations (flow chart).
  - 5c evaluation method; 5d "Describe the method for selecting the model(s) reported in the paper"; 5e hyperparameter tuning; 5f "Justify that model comparisons are against appropriate baselines".
  - 6a preprocessing/modeling use only training information; 6b "Describe methods used to address dependencies or duplicates between the training and test datasets"; 6c each feature legitimate.
  - 7a all metrics + justification of selection metric; 7b "State uncertainty estimates ... and give details of how these are calculated"; 7c justify statistical tests and check assumptions.
  - 8a evidence of external validity; 8b "contexts in which the authors do not expect the study's findings to hold".
- REFORMS text: baselines must be trained and tuned with the same care or they are "weak"; choosing the best model on the test set is over-optimistic and nested CV is suggested when data are limited; predictive multiplicity (equal-accuracy models disagreeing on individuals); reporting uncertainty preferred over tests alone; bootstrapping within the test set is a suggested uncertainty method — [PMC11092361](https://pmc.ncbi.nlm.nih.gov/articles/PMC11092361)

**CLAIM 2024 update (Tejani et al., Radiology: AI 2024, doi 10.1148/ryai.240300)**
- Delphi with 72 panel members; each item now answered Yes / No / Not Applicable; reported as 44 items (42 in 2020) — [EQUATOR entry](https://www.equator-network.org/reporting-guidelines/checklist-for-artificial-intelligence-in-medical-imaging-claim-a-guide-for-authors-and-reviewers/); [PMC11304031](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031)

**DECIDE-AI (Vasey et al., Nat Med 2022;28:924-933 and BMJ 2022;377:e070904)**
- Stage-specific guideline for "early, small scale and live clinical evaluation" of AI decision support; 17 AI-specific items (28 sub-items) + 10 generic items; covers clinical utility, safety, human factors, implementation — [PMC9116198](https://pmc.ncbi.nlm.nih.gov/articles/PMC9116198); [BMJ](https://www.bmj.com/content/377/bmj-2022-070904)

### Inferences
- Applicable in full: TRIPOD+AI items 1-16, 18c-f, 19 (state "no involvement"), 20-23, 25-27; REFORMS all 8 modules.
- Partly applicable: TRIPOD+AI 6c (treatments; likely N/A), 12f/24 (updating, N/A unless recalibration), 12d/23b (no hospital clusters, but CirCor has two screening campaigns and four auscultation spots which could be treated as clusters); 15 (model outputs a class; thresholds/argmax rule must be stated).
- 8b/9c are notable for CirCor: murmur characteristics were labeled by a single cardiac physiologist (Reyna et al. 2023, below), so assessor qualifications and single-rater labels must be reported as a limitation.
- CLAIM: use by analogy (ground truth, partitions, model, training, evaluation sections) but cite TRIPOD+AI as the primary guideline; DECIDE-AI: state explicitly it is not applicable (no live clinical use).
- Project mapping: preregistration maps to TRIPOD+AI 18c/18d (protocol, registration) and REFORMS 5d (selection method fixed in advance); nested CV grouped by child maps to TRIPOD+AI 12c and REFORMS 6b; paired child bootstrap maps to 23a and REFORMS 7b; shuffled-label null maps to REFORMS 7c and to the PhysioNet permuted-label check (Q6).

### Gaps
- I could not retrieve PROBAST+AI's signalling questions verbatim (BMJ full text not fetched); the analysis-domain questions on sample size, overfitting, and calibration should be checked against the paper.
- I could not retrieve the CLAIM 2024 item list verbatim.

## Q2. Sample size: how do Riley et al. methods apply to multiclass models; minimum events per class for stable macro recall/AUC; handling very rare classes?

### Takeaway
Pate, Riley et al. (2023) extend the Riley criteria to multinomial models: size is driven by each class's events and by the expected R² of each one-vs-one sub-model, so the rarest class is what limits the study. No guideline gives a magic events-per-class number for macro recall; the honest approach is to show how precise each per-class recall is, report CIs, and say plainly when a class is too small. Here the smallest classes (Mid-systolic 12, Diamond 22, Decrescendo 24) are the binding constraint.

### Cited Findings
- Pate et al. (Statistical Methods in Medical Research 2023) extend Riley's binary criteria to multinomial logistic regression with three criteria: (i) limit overfitting, (ii) small gap between apparent and adjusted Nagelkerke R², (iii) precise overall risk estimation — [PMC10012398](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10012398/); [arXiv 2207.12892](https://arxiv.org/abs/2207.12892)
- For criterion (i) the sample size "must be based on the anticipated Cox-snell R2 of distinct 'one-to-one' logistic regression models corresponding to the sub-models", and n should be considered relative to events (E_k) and predictor parameters (p_k) for each category k — [arXiv 2207.12892](https://arxiv.org/abs/2207.12892)
- `pmsampsize` currently covers continuous, binary and survival outcomes; the authors planned to add the multinomial criteria — [CRAN pmsampsize](https://cran.r-project.org/web/packages/pmsampsize/refman/pmsampsize.html); [arXiv 2207.12892](https://arxiv.org/abs/2207.12892)
- TRIPOD+AI item 10 requires justifying that study size was sufficient and giving any sample size calculation; item 21 requires numbers of participants and outcome events in each analysis — [TRIPOD+AI checklist](https://www.tripod-statement.org/wp-content/uploads/2019/12/TRIPODAI_checklist.pdf)
- Collins et al. note many validation studies are "too small", giving imprecise performance estimates; sample size for validation is deferred to part 3 of the BMJ series — [Collins et al., BMJ 2024;384:e074819](https://pmc.ncbi.nlm.nih.gov/articles/PMC10772854)
- Varoquaux & Cheplygina recommend test sets of "at least several hundreds samples, ideally thousands or more" with CIs on the metric — [npj Digit Med 2022;5:48](https://pmc.ncbi.nlm.nih.gov/articles/PMC9005663)
- REFORMS 3e requires stating sample size and outcome frequencies; 3f requires missingness split by class — [PMC11092361](https://pmc.ncbi.nlm.nih.gov/articles/PMC11092361)
- Nogueira et al. (arXiv 2611.03654, Aug 2026), the closest prior work on CirCor murmur characterization, found that adding all minority-class segments to balance training *degraded* patient-level performance — [arXiv 2611.03654](https://arxiv.org/abs/2611.03654)

### Inferences
- Worked precision check (my arithmetic, binomial SE = sqrt(p(1-p)/n) at p = 0.5): one class's recall with n = 12 has SE ≈ 0.144 (95% half-width ≈ 0.28); n = 22-24 gives ≈ 0.20; n = 65 gives ≈ 0.12. For Timing macro recall (Normal 465, Early 41, Mid 12, Holo 65), the SE of the average is about sqrt(Σ 0.25/n_k)/4 ≈ 0.044, so a 95% half-width of about ±0.09 from test sampling alone, before CV and seed variance. Differences between configurations smaller than about 0.05-0.10 macro recall are therefore unlikely to be resolvable in this dataset; the paired bootstrap helps because the comparison is paired.
- Estimating one recall to within ±0.10 at p = 0.5 needs about 96 cases (1.96² × 0.25 / 0.01). No murmur class here reaches that, which is a fair limitation to state under TRIPOD+AI 10 and 26.
- How to handle rare classes, all consistent with the guidelines: (a) pre-specify exclusion of singleton classes (the project already excludes Late-systolic, Crescendo, Musical with n = 1; report them in the flow diagram per TRIPOD+AI 20a); (b) pre-specify merges (the project already merges Grading to Soft I-II vs Loud III); (c) report per-class recall with CIs alongside macro recall, so a single 12-case class's weight in the mean is visible; (d) avoid AUC claims for classes with very few events.
- Riley-style formulae assume a regression model with known predictor parameters; for a grid of audio/deep models, a learning-curve or precision-based justification (above) is the usual substitute and should be stated as such.

### Gaps
- I did not retrieve Riley et al.'s BMJ 2024 part 3 (external validation sample size) numbers, or any published minimum events per class for multiclass macro recall or AUC. I found no guideline that sets such a threshold.
- No 2019-2026 source found that specifically addresses sample size for multiclass *audio* classifiers.

## Q3. How should comparison among many candidate models be reported (nested CV, winner's curse, CV CIs, corrected t-test, patient bootstrap, equivalence/TOST, MCID)?

### Takeaway
Reviewers expect: model selection kept separate from performance estimation (nested CV), CIs that account for CV correlation (Bates et al. nested CV, or a paired bootstrap over patients), a stated selection rule, baselines tuned with equal effort, and claims framed as superiority or equivalence relative to a pre-stated margin rather than bare p-values. A permuted/shuffled-label null is an accepted check (the PhysioNet 2022 organisers used one).

### Cited Findings
- Bates, Hastie & Tibshirani (JASA 2024;119(546):1434-1445): CV estimates the average error of models fit on other training sets from the same population, not the error of the specific fitted model; naive CV intervals are too narrow (miscover at 2-3x nominal rate in their examples) because folds are correlated; nested CV gives intervals with approximately correct coverage; for data-splitting CIs, do not refit on combined data — [arXiv 2104.00673](https://arxiv.org/abs/2104.00673); [RePEc record](https://econpapers.repec.org/RePEc:taf:jnlasa:v:119:y:2024:i:546:p:1434-1445)
- Nadeau & Bengio (2003) corrected resampled t-test: standard t-tests on CV scores underestimate variance (inflated type I error, per Dietterich 1998); correction approximates the correlation term, e.g. ρ ≈ 1/k; implemented in R `correctR` (two-model comparisons only) and Python `correctipy` — [correctR README](https://cran.r-project.org/web/packages/correctR/readme/README.html)
- Demšar (JMLR 2006) discusses corrected resampled t-tests, 5x2cv and McNemar and warns against naive t-tests after CV — [Demšar 2006 PDF](https://jmlr2020.csail.mit.edu/papers/volume7/demsar06a/demsar06a.pdf)
- Statistical significance does not imply practical significance (Bayesian correlated t-test literature) — [arXiv 1609.08905](https://arxiv.org/pdf/1609.08905v1)
- REFORMS: selecting the best model on the test set is over-optimistic; nested CV suggested; baselines must be tuned with equal care; hyperparameter search effort can flip rankings; report predictive multiplicity — [PMC11092361](https://pmc.ncbi.nlm.nih.gov/articles/PMC11092361)
- Varoquaux & Cheplygina: in 5 of 8 Kaggle medical-imaging challenges, evaluation noise exceeded the winner's margin; recommend superiority testing "by a sizable margin" relative to variation from data sampling or seeds; a non-significant result does not show no effect; "overfitting by observer" when tuning against CV test folds — [PMC9005663](https://pmc.ncbi.nlm.nih.gov/articles/PMC9005663)
- PhysioNet Challenge 2022 organisers retrained entries on permuted labels; 18 of 53 entries crashed or did as well or better with shuffled labels — [Reyna et al., PLOS Digit Health 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10495026/)
- TRIPOD+AI 12e asks for measures used "if relevant, to compare multiple models"; 21 asks for participant/event counts in each analysis incl. hyperparameter tuning — [TRIPOD+AI checklist](https://www.tripod-statement.org/wp-content/uploads/2019/12/TRIPODAI_checklist.pdf)
- Collins et al. recommend bootstrap (≥500 resamples) or k-fold CV for internal validation and discourage single data splits — [BMJ 2024;384:e074819](https://pmc.ncbi.nlm.nih.gov/articles/PMC10772854)

### Inferences
- Project mapping: nested CV grouped by child (meets REFORMS 5c-5e and the Bates recommendation); paired child bootstrap for the winner-vs-baseline difference (meets REFORMS 7b, TRIPOD+AI 23a); preregistered grid and selection rule (REFORMS 5d; guards against "overfitting by observer"); shuffled-label null (REFORMS 7c; mirrors the Challenge's permuted-label test). Using only 4 outer partitions limits how well CV variance can be estimated; this should be stated, and the bootstrap or repeated outer splits used for the headline CI.
- For a "big search did not beat a simple baseline" claim, the strongest framing is equivalence or non-inferiority: pre-state a margin (e.g., the smallest macro-recall difference that would matter) and show the paired CI of (best - baseline) lies within it. Without a margin, "not significantly better" is an absence of evidence (Varoquaux & Cheplygina).
- Winner's curse: the selected configuration's inner-CV score is biased upward; report the outer-loop (nested) estimate for the selected configuration, and the shuffled-label null distribution of the best-of-110 score to show how much "best of many" inflates scores under no signal.
- Report the selection rule's stability (how often the same configuration wins across outer folds/bootstrap), echoing REFORMS's predictive-multiplicity point.

### Gaps
- I found no 2019-2026 source directly on TOST/equivalence testing for ML classifier comparison, and no published minimum clinically important difference for murmur characterization recall. A clinically important difference would have to be argued (e.g., from inter-rater agreement), and CirCor has only one annotator for murmur features, so this cannot be anchored in rater agreement from this dataset.
- Cawley & Talbot (JMLR 2010, "On over-fitting in model selection and subsequent selection bias in performance evaluation") is the classic winner's-curse/nested-CV reference, but I could not verify it this session (not fetched).

## Q4. Calibration, decision-curve analysis, subgroup/fairness analysis (age, sex, pregnancy, auscultation location); expectations for pediatric data

### Takeaway
TRIPOD+AI expects discrimination, calibration and clinical utility to be considered (item 12e), fairness approaches to be described (14), and performance with CIs for key subgroups (23a). For a multiclass characterization model that outputs labels and is not tied to a treatment decision, calibration of class probabilities is expected if probabilities are reported; decision-curve analysis is usually only expected for a model tied to a decision threshold. Subgroup results by age group, sex, pregnancy status and spot should be reported descriptively with CIs, acknowledging small n.

### Cited Findings
- TRIPOD+AI 3c (known health inequalities), 7 (pre-processing similar across groups), 8a (outcome assessment consistent across groups), 12e (discrimination, calibration, clinical utility), 13 (recalibration after class-imbalance methods), 14 (fairness), 20b (differences across demographic groups), 23a (performance with CIs for key subgroups), 25 (interpret fairness) — [TRIPOD+AI checklist](https://www.tripod-statement.org/wp-content/uploads/2019/12/TRIPODAI_checklist.pdf)
- PROBAST+AI places more emphasis on bias and fairness, including evaluation of training datasets — [Oxford NDORMS news](https://www.ndorms.ox.ac.uk/news/probast-ai-guidelines-updated-to-improve-ai-quality-assessment)
- Collins et al.: evaluate performance in key subgroups (e.g., sex/gender, ethnic group) as part of checking algorithmic fairness, especially when sample sizes allow — [BMJ 2024;384:e074819](https://pmc.ncbi.nlm.nih.gov/articles/PMC10772854)
- Calibration hierarchy (mean, weak, moderate, strong calibration); moderate calibration as the practical target — [Van Calster et al. 2016 J Clin Epidemiol (via search summary)](https://repub.eur.nl/pub/87511); [CalibrationCurves vignette](https://cran.r-project.org/web/packages/CalibrationCurves/vignettes/CalibrationCurves.html)
- Multinomial (multicategory) risk model calibration and updating addressed by Van Calster et al. — [Diagn Progn Res 2017](https://diagnprognres.biomedcentral.com/track/pdf/10.1186/s41512-016-0002-x)
- Varoquaux & Cheplygina recommend multiple metrics incl. calibration and choosing the false-detection/miss trade-off by health benefit; papers often omit demographics; models can be overestimated for subgroups such as sex — [PMC9005663](https://pmc.ncbi.nlm.nih.gov/articles/PMC9005663)
- CirCor/Challenge population: mostly pediatric (neonates to adolescents); pregnant participants included but without recorded ages; pregnancy status True for about 7% of records; sex roughly balanced; outcome prevalence differed across Challenge splits — [Reyna et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10495026/)
- Murmur labels came from a single annotator; murmurs were not classified as pathological vs innocent; noise and high heart rates left in the data on purpose — [Reyna et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10495026/)

### Inferences
- Minimum expected (project mapping): a Table 1 of demographics (age group, sex, pregnancy, height/weight if used, campaign) for the eligible cohort and per class; per-subgroup macro recall with bootstrap CIs; an explicit statement that subgroup n's are too small for formal fairness testing (e.g., neonates, pregnant participants). Pregnant participants are adults with no recorded age, so a pediatric claim should either exclude them or report results with and without them (REFORMS 1a/3g: state the population the claim is about).
- Auscultation location: since the murmur is not heard at every spot (data card: of 120 four-spot murmur patients, heard at 1 spot for 12, at 4 spots for 70), per-spot or most-audible-location stratification is a natural "subgroup" analysis and links to TRIPOD+AI 12d/23b if spots are treated as clusters.
- If the models output probabilities, report multiclass calibration (e.g., per-class one-vs-rest calibration curves or a reliability diagram) and note any class-weighting/resampling and whether predictions were recalibrated (TRIPOD+AI 13). If only argmax labels are used, state that calibration was not assessed and why (item 12e asks to justify chosen measures).
- Decision-curve analysis: likely "not applicable" for characterization labels with no linked treatment threshold; say so explicitly rather than omit.

### Gaps
- Not fetched this session: Van Calster et al. 2019 BMC Medicine "Calibration: the Achilles heel of predictive analytics" and Vickers' decision-curve analysis papers; search summary could not attribute the "Achilles heel" phrase.
- No pediatric-specific AI reporting guideline retrieved (I did not search for e.g. pediatric extensions); gap.

## Q5. External validation: when is internal validation alone acceptable; temporal vs geographic validation; transportability

### Takeaway
Internal validation alone (bootstrap or CV, not a single split) is acceptable for a development study when the data are large and representative and claims are scoped to that population; external validation is needed for claims of transportability. With 120 murmur patients from one Brazilian screening programme, the project should frame its claims as internal (reproducibility within CirCor's population) and list external validation as future work.

### Cited Findings
- Collins et al. (BMJ 2024;384:e074819): bootstrapping (≥500) or k-fold CV recommended; "Splitting data at the moment of model development should generally be avoided"; internal-external CV preferred for heterogeneity across clusters; if development data are large and representative and internal validation is done properly, "an immediate external validation might not even be needed" — [PMC10772854](https://pmc.ncbi.nlm.nih.gov/articles/PMC10772854)
- Types: temporal ("same or similar setting in a different time period"), geographic ("different centres"), domain/setting (intentionally different population); validation is a continuum from reproducibility (similar data) to transportability (dissimilar data); one validation per intended target population — [PMC10772854](https://pmc.ncbi.nlm.nih.gov/articles/PMC10772854)
- REFORMS 8a "Describe evidence of external validity"; 8b contexts where findings are not expected to hold; distinguishes external validity of observed patterns, fitted models (distribution shift), and learning algorithms — [PMC11092361](https://pmc.ncbi.nlm.nih.gov/articles/PMC11092361)
- TRIPOD+AI 16 (differences between development and evaluation data), 26 (limitations incl. non-representative sample), 27c (next steps for applicability and generalizability) — [TRIPOD+AI checklist](https://www.tripod-statement.org/wp-content/uploads/2019/12/TRIPODAI_checklist.pdf)
- CirCor data come from primarily pediatric patients in rural Brazil (1452 patients in the Challenge); murmur characteristics are provided only for the public training set, not for the hidden validation/test sets — [Reyna et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10495026/)
- Varoquaux & Cheplygina: validation should span multiple datasets; benchmark reuse is an implicit multiple-comparison problem — [PMC9005663](https://pmc.ncbi.nlm.nih.gov/articles/PMC9005663)

### Inferences
- Because the hidden Challenge test set has no murmur-characteristic labels, no external test set exists within CirCor for these tasks; the 598 public four-spot patients are the whole development population. Internal-only validation is therefore the only option on public data and should be stated as a design constraint, not an oversight.
- A "pseudo-temporal/geographic" internal-external analysis is possible if CirCor's two screening campaigns (or recording dates) are usable as clusters (TRIPOD+AI 12d); this should be labelled internal-external, not external.
- Claims to make: method comparison on this population. Claims to avoid: performance in other countries, devices, adult cohorts, or clinical settings (REFORMS 8b).

### Gaps
- I did not verify which other public pediatric PCG datasets have murmur timing/shape/pitch/quality/grade labels (needed for real external validation); none were found in this session.
- Riley et al. part 3 sample size for external validation not retrieved.

## Q6. Data leakage taxonomy (Kapoor & Narayanan 2023) and common leakage in PhysioNet 2022/CirCor papers

### Takeaway
Kapoor & Narayanan define 8 leakage types in three groups (no clean train/test separation; illegitimate features; test not drawn from the target distribution). For CirCor the main risks are patient non-independence (multiple spots and recordings per child), preprocessing/segmentation or feature selection fitted on all data, and test-set sampling bias; the closest prior CirCor characterization paper does not clearly state a patient-disjoint split and uses data not available publicly.

### Cited Findings
- Kapoor & Narayanan, Patterns 2023 (doi 10.1016/j.patter.2023.100804): leakage found in at least 294 papers across 17 fields (one secondary source says 329) — [PMC10499856](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856); [project site](https://reproducible.cs.princeton.edu/)
- Taxonomy — [PMC10499856](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856):
  - L1.1 no test set; L1.2 pre-processing on training and test set (e.g., imputation, over/under-sampling before split); L1.3 feature selection on training and test set; L1.4 duplicates across sets.
  - L2 illegitimate features (unavailable at prediction time / outcome proxies).
  - L3.1 temporal leakage; L3.2 non-independence between training and test samples (e.g., same patients in both); L3.3 sampling bias in test distribution (e.g., excluding borderline cases).
- Model info sheets support three arguments: clean train/test separation, every feature legitimate, test set drawn from the distribution of scientific interest; block CV suggested for non-independence — [PMC10499856](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856)
- Civil-war case study: after fixing leakage, complex models did not beat logistic regression; 9 of 12 papers had no significance tests or uncertainty — [PMC10499856](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856)
- Challenge 2022 kept patients who attended multiple campaigns in one split to prevent leakage — [Reyna et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10495026/)
- Varoquaux & Cheplygina: splitting repeated measures from one person across sets lets models recognize patients; feature selection before CV is circular; separate test data before any transformation — [PMC9005663](https://pmc.ncbi.nlm.nih.gov/articles/PMC9005663)
- Other heart-sound work: a 2026 paper guarantees only recording-level separation without patient IDs and finds a sub-database identifier alone predicts labels with AUC 0.787 (shortcut risk); other CirCor work uses patient-disjoint splits and patient-level aggregation; a canine heart-sound paper warns that multiple cycles per recording leak across splits — [arXiv 2611.22556](https://arxiv.org/pdf/2611.22556); [arXiv 2610.34183](https://arxiv.org/pdf/2610.34183); [arXiv 2507.05950](https://arxiv.org/pdf/2507.05950)
- Nogueira et al. (arXiv 2611.03654) evaluate five patient-level characterization tasks on 735 four-spot patients; the abstract does not state whether the train/test split was patient-disjoint — [arXiv 2611.03654](https://arxiv.org/abs/2611.03654). The project's data card notes 735 cannot be reproduced from public v1.0.3 (598 four-spot patients) — project file `docs/data_card.md`.

### Inferences
- CirCor-specific leakage checklist (project mapping in brackets):
  - L3.2: group all recordings and spots of a child in one fold [done: nested CV grouped by child]; also check children appearing in both campaigns share one ID.
  - L1.2/L1.3: fit normalisation, feature selection, class-balancing/oversampling, PCA, and any segmenter or pretrained-feature fine-tuning inside the training fold only. A heart-sound segmenter (e.g., an HSMM/Springer-style model) trained on CirCor's annotated segmentations of all patients would leak if those patients are later test patients; state the segmenter's training data.
  - Test-time augmentation is not leakage by itself, but choosing the TTA scheme by test-fold performance is selection on the test set (REFORMS 5d).
  - L1.4: check for duplicate or near-duplicate recordings (multiple recordings per spot exist in CirCor).
  - L2: demographic features (age, pregnancy, height/weight) are legitimate if available at prediction time; murmur-location annotations or "most audible location" are annotator outputs and would be illegitimate inputs if they come from the same annotation as the labels.
  - L3.3: excluding Unknown-murmur patients and singleton classes changes the test distribution; report it so the population claim matches (REFORMS 1a, 4a).
- The project's test file `code/tests/test_leakage.py` (per data card) is a good way to show this; cite it in the paper's leakage section/model info sheet.

### Gaps
- I found no paper that reruns the same CirCor models under recording-level vs patient-level splits to quantify inflation; any claim about the size of that inflation is unsupported.
- I did not read individual PhysioNet 2022 team papers for segmenter or TTA leakage; no specific offending papers are cited here.

## Q7. Preregistration and venues that accept "a big search did not beat a simple baseline"

### Takeaway
TRIPOD+AI now asks every study to state protocol and registration (or that none exists), so a preregistered grid is a direct strength. Negative/null ML results are explicitly welcomed by the "I Can't Believe It's Not Better" (ICBINB) workshop series and argued for by an ICML 2024 position paper; Varoquaux & Cheplygina call for publishing negative results and registered reports in medical ML.

### Cited Findings
- TRIPOD+AI 18c protocol access, 18d registration "or state that the study was not registered", 18e/18f data and code sharing — [TRIPOD+AI checklist](https://www.tripod-statement.org/wp-content/uploads/2019/12/TRIPODAI_checklist.pdf)
- REFORMS 2a-2e require dataset and code identifiers, README and a full reproduction script — [PMC11092361](https://pmc.ncbi.nlm.nih.gov/articles/PMC11092361)
- ICBINB workshops (NeurIPS 2020, 2022, 2023; ICLR 2025) aim to "promote slow science" around surprising and negative results; the ICLR 2025 edition focused on applied deep learning — [NeurIPS 2022 ICBINB](https://neurips.cc/virtual/2022/workshop/49960); [ICLR 2025 ICBINB](https://iclr.cc/virtual/2025/workshop/23987); [NeurIPS 2020](https://neurips.cc/virtual/2020/workshop/16124)
- ICML 2024 position paper "Embracing Negative Results in Machine Learning": defines a negative result as failure to reject that a method is not better than existing ones; argues neglect causes publication bias — [arXiv 2406.03980](https://arxiv.org/html/2406.03980v1)
- Varoquaux & Cheplygina: publish negative results and replications to counter the file drawer; in 410 ACM papers using significance tests, 97% reported p < 0.05; registered reports are hard in ML because new data are rarely collected — [PMC9005663](https://pmc.ncbi.nlm.nih.gov/articles/PMC9005663)
- PhysioNet/CinC require open-source containerised code for Challenge entries, supporting reproducibility — [Reyna et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10495026/)
- Kapoor & Narayanan's civil-war case study is a published precedent showing complex models not beating logistic regression once leakage was fixed — [PMC10499856](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856)

### Inferences
- Candidate venues for this project: CinC (4-page proceedings; topical; annual), ICBINB-style workshops, and journals whose criteria are rigor over novelty (e.g., PLOS ONE, PLOS Digital Health, which published the Challenge paper). Physiological Measurement and IEEE JBHI typically expect methodological novelty or external validation; npj Digital Medicine typically expects clinical relevance and, often, external or prospective validation. These venue characterisations are my judgment, not verified editorial policy.
- The preregistration should be timestamped (e.g., OSF or a frozen git commit hash) before outer-fold results were seen; report any deviations from protocol as a table.

### Gaps
- I did not verify current author guidelines of CinC, IEEE JBHI, Physiological Measurement, npj Digital Medicine or PLOS ONE regarding negative results, preregistration, or required checklists; editorial expectations above are inference.
- No ML venue offering formal registered reports was confirmed this session.

## Q8. Consolidated checklist and mapping to this project

### Takeaway
The project already covers the items most often failed in this literature (patient-grouped nested CV, preregistered selection, paired patient bootstrap, shuffled-label null, leakage tests). The main remaining gaps for "research grade" are: a sample-size/precision justification, per-class and subgroup results with CIs, a calibration statement, an explicit equivalence margin for the null-result claim, a TRIPOD+AI/REFORMS checklist appendix, and clear scoping of claims to CirCor's population given no external dataset.

### Cited Findings
- All item numbers below come from the [TRIPOD+AI checklist](https://www.tripod-statement.org/wp-content/uploads/2019/12/TRIPODAI_checklist.pdf) and [REFORMS Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC11092361); statistics from [Bates et al.](https://arxiv.org/abs/2104.00673), [Collins et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10772854), [Varoquaux & Cheplygina 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9005663); leakage from [Kapoor & Narayanan 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856); CirCor facts from [Reyna et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10495026/).

### Inferences
Checklist (status for this project: MET = design already covers it; PARTIAL; TODO; N/A):

| # | Requirement | Source items | Project status |
|---|---|---|---|
| 1 | Title/abstract identify a multivariable prediction (classification) model development + internal validation, target population (pediatric, CirCor four-spot), outcomes | TRIPOD+AI 1, 2 (13-item abstract list) | TODO at write-up |
| 2 | State the population the claim is about; justify ML; contexts where findings won't hold | REFORMS 1a-c, 8b; TRIPOD+AI 3b, 26 | PARTIAL: decide whether pregnant adults are in the claim |
| 3 | Data source, dates, setting, centres, eligibility; representativeness | TRIPOD+AI 5a-b, 6a-b; REFORMS 3a-c, 3g | PARTIAL: data card exists |
| 4 | Outcome definitions; single-annotator labels; assessor qualifications; blinding | TRIPOD+AI 8a-c | TODO: state single cardiac physiologist rater as limitation |
| 5 | Flow diagram with exclusions (Unknown 13, no systolic label 1, singleton classes) | TRIPOD+AI 20a; REFORMS 4a | PARTIAL: counts exist in data card |
| 6 | Table of demographics overall and by class; missing data by class | TRIPOD+AI 20b; REFORMS 3e-f | TODO |
| 7 | Sample size justification (precision-based; note rarest class n=12) | TRIPOD+AI 10, 21; Pate et al. 2023 | TODO |
| 8 | All preprocessing, segmentation, features, model grid, tuning described; leakage-safe (inside folds) | TRIPOD+AI 7, 9, 12b-c; REFORMS 4c, 5a-e, 6a | MET/PARTIAL: confirm segmenter/normalisation fitted per fold |
| 9 | Patient-level grouping; duplicates; legitimate features | REFORMS 6b-c; Kapoor L1.4, L2, L3.2 | MET (grouped by child, leakage tests) |
| 10 | Model selection rule pre-specified; nested CV; outer estimate reported for selected model | REFORMS 5d; Bates et al.; TRIPOD+AI 12c | MET (preregistered grid, nested CV) |
| 11 | Baselines tuned with equal care | REFORMS 5f | Check: simple baseline must get same tuning budget |
| 12 | Metrics justified (macro recall); per-class recall reported | REFORMS 7a; TRIPOD+AI 12e | PARTIAL: add per-class recall tables |
| 13 | CIs on all estimates incl. differences; method described | TRIPOD+AI 23a; REFORMS 7b | MET (paired child bootstrap); note only 4 outer partitions |
| 14 | Tests justified with assumptions; winner's-curse control | REFORMS 7c; Challenge permuted-label test | MET (shuffled-label null) |
| 15 | Equivalence/superiority margin for the main comparison | Varoquaux & Cheplygina | TODO: pre-state or clearly label as post hoc |
| 16 | Calibration (if probabilities) or justification; class-imbalance handling and recalibration | TRIPOD+AI 12e, 13 | TODO |
| 17 | Clinical utility / DCA | TRIPOD+AI 12e | N/A with justification |
| 18 | Fairness approach; subgroup results with CIs (age group, sex, pregnancy, spot/campaign) | TRIPOD+AI 3c, 14, 23a, 25; PROBAST+AI | TODO (descriptive, small-n caveat) |
| 19 | Heterogeneity across clusters (campaign, spot) | TRIPOD+AI 12d, 23b | Optional |
| 20 | External validity evidence or explicit absence; future external validation | TRIPOD+AI 16, 27c; REFORMS 8a; Collins et al. | PARTIAL: state internal-only; no labelled external set exists |
| 21 | Protocol and registration info; deviations | TRIPOD+AI 18c-d | MET (preregistration); add deviations table |
| 22 | Data DOI, code DOI/version, compute, README, reproduction script | TRIPOD+AI 18e-f, 22; REFORMS 2a-e | PARTIAL: archive code with a DOI at submission |
| 23 | Funding, COI, ethics (public de-identified data) | TRIPOD+AI 17, 18a-b | TODO at write-up |
| 24 | Patient and public involvement (or "none") | TRIPOD+AI 19 | TODO (one sentence) |
| 25 | Compare with prior CirCor characterization work and explain non-reproducible numbers | TRIPOD+AI 3a, 25 | PARTIAL: discrepancy table vs Nogueira et al. already in data card |
| 26 | Live clinical evaluation items | DECIDE-AI | N/A (state explicitly) |

### Gaps
- PROBAST+AI signalling-question-level mapping not done (full text not retrieved).
- No venue-specific checklist requirements (e.g., whether JBHI or npj Digital Medicine require a TRIPOD+AI checklist at submission) were verified.
