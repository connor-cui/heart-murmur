# Baselines, citations and reporting standards for a CirCor murmur-description extended abstract

Checked 2026-12-21. Every source below was opened this session unless marked UNVERIFIED. Read alongside `docs/cinc2027/paper_draft.md` and `agents/literature/reports/CirCor papers gaps methods datasets.md`; corrections to those files are listed under each question.

## Q1. Exact, verified citations (dataset, PhysioNet record, Challenge, Nogueira, Springer)

### Takeaway
All five core references are confirmed with DOIs. Two things in the current draft need fixing: the reference list is incomplete (no PhysioNet record, no PhysioNet platform citation, partial author lists), and Nogueira et al. does not say which CirCor portion its 735 patients came from or how S1 was located, so the abstract should describe the rebuild as "our re-implementation of the published recipe" rather than "their method".

### Cited Findings
**Ready-to-paste references (Vancouver-style, as CinC/IEEE-like venues use):**
1. Oliveira J, Renna F, Costa PD, Nogueira M, Oliveira C, Ferreira C, Jorge A, Mattos S, Hatem T, Tavares T, Elola A, Rad AB, Sameni R, Clifford GD, Coimbra MT. The CirCor DigiScope dataset: from murmur detection to murmur classification. IEEE J Biomed Health Inform. 2022;26(6):2524–2535. doi:10.1109/JBHI.2021.3137048. PMID 34932490 — [PubMed](https://pubmed.ncbi.nlm.nih.gov/?term=CirCor+DigiScope+dataset+murmur+detection+murmur+classification); PMCID PMC9253493 appears in the [PMC URL](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9253493/) returned by search (PMCID not opened). The DOI carries a 2021 stamp because it appeared online first; the PhysioNet page cites it as "Oliveira et al. (2021)" — [PhysioNet](https://physionet.org/content/circor-heart-sound/). Use 2022 with volume/issue.
2. Oliveira J, Renna F, Costa P, Nogueira M, Oliveira AC, Elola A, Ferreira C, Jorge A, Bahrami Rad A, Reyna M, Sameni R, Clifford G, Coimbra M. The CirCor DigiScope Phonocardiogram Dataset (version 1.0.3). PhysioNet. 2022. doi:10.13026/tshs-mw03. Published 10 May 2022; licence Open Data Commons Attribution v1.0 — [PhysioNet](https://physionet.org/content/circor-heart-sound/). Note the PhysioNet record title is "...Phonocardiogram Dataset", not "...Dataset: From Murmur Detection...". The page also lists a "latest version" DOI 10.13026/g02k-a047; cite the version-specific one.
3. PhysioNet platform citation: the CirCor page now asks for **Pollard T, et al. PhysioNet as a global platform for biomedical research. Nature Health. 2026. doi:10.1038/s44360-026-00096-z**, not the older Goldberger et al. 2000 Circulation paper — [PhysioNet](https://physionet.org/content/circor-heart-sound/). UNVERIFIED beyond the PhysioNet page (I did not open the Nature Health article; full author list, volume and pages not checked).
4. Reyna MA, Kiarashi Y, Elola A, Oliveira J, Renna F, Gu A, Perez Alday EA, Sadr N, Sharma A, Kpodonu J, Mattos S, Coimbra MT, Sameni R, Rad AB, Clifford GD. Heart murmur detection from phonocardiogram recordings: the George B. Moody PhysioNet Challenge 2022. PLOS Digit Health. 2023;2(9):e0000324. doi:10.1371/journal.pdig.0000324. Published 11 Sep 2023 — [PLOS](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
5. Springer DB, Tarassenko L, Clifford GD. Logistic regression-HSMM-based heart sound segmentation. IEEE Trans Biomed Eng. 2016;63(4):822–832. doi:10.1109/TBME.2015.2475278 — confirmed via DBLP and Oxford repository records in [search results](https://dblp.dagstuhl.de/rec/journals/tbe/SpringerTC16.html); code: Springer D. Logistic Regression-HSMM-based Heart Sound Segmentation (v1.0). PhysioNet 2019. doi:10.13026/vnt9-kf93 — [PhysioNet hss](https://physionet.org/content/hss/1.0/). (Vol/pages from DBLP snippet; I did not open the IEEE page.)
6. Nogueira M, Oliveira JH, Ferreira CG, Coimbra MT, Jorge AM. Towards automatic heart murmur characterization from multi-spot phonocardiograms. arXiv:2611.03654 [cs.LG]. 2026 (v1, 26 Aug 2026). doi:10.48550/arXiv.2611.03654. No journal reference listed; a preprint, not peer-reviewed — [arXiv abs](https://arxiv.org/abs/2611.03654)

**What the Challenge paper covers:**
- The 2022 Challenge scored murmur *presence* only (present / unknown / absent) and a normal-vs-abnormal clinical outcome; timing, shape, pitch, quality and grade were annotated but not scored. Top individual hidden-test weighted accuracy 0.780 — [Reyna 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- Weighted accuracy weights murmur-present cases 5× and unknown 3× relative to absent — [Reyna 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)

**What Nogueira et al. report (opened full HTML):**
- Five patient-level tasks (timing, shape, pitch, quality, grade), 735 CirCor patients with all four spots (AV, PV, MV, TV); Normal is an explicit class in every task (625 patients, ~85%). Grade has three classes: Normal, soft (Levine I–II/VI), loud (III–IV/VI) — [arXiv HTML](https://arxiv.org/html/2611.03654v1)
- Metric: unweighted mean sensitivity (UMS) plus per-class recall — [arXiv abs](https://arxiv.org/abs/2611.03654). UMS is the same quantity as macro recall.
- Best UMS per task, late fusion with maximum-severity rule (Table 2): timing 86.52 (RF/XGBoost, 6 MFCC); shape 86.47 (RF, 3 MFCC); pitch 85.56 (XGBoost, 3 MFCC); quality 86.97 (XGBoost, 4 MFCC); grade 93.81 (XGBoost, 6 MFCC). Synchronous multi-input CNN: 78.26 / 73.86 / 76.11 / 80.00 / 78.16. Multi-output CNN: 72.59–79.40 — [arXiv HTML](https://arxiv.org/html/2611.03654v1)
- Validation: patient-level stratified 5-fold CV, run once; no repeated or nested CV described. Classical-model hyperparameters from an internal 5-fold CV plus "author-guided manual exploration"; MFCC count chosen by manual comparison; CNNs tuned by manual exploration with a 20% validation split. The paper does not state that the per-task model/MFCC choice was made on data separate from the reported folds — [arXiv HTML](https://arxiv.org/html/2611.03654v1)
- Preprocessing: band-pass filter, normalise to [-1, 1], 3-s segments aligned to S1 onset; the paper does not say how S1 was located (no mention of Springer or the dataset's annotations). One segment per recording chosen by k-means (k by silhouette), nearest to the largest cluster's centroid. MFCCs 25 ms window / 10 ms hop — [arXiv HTML](https://arxiv.org/html/2611.03654v1)
- Balancing (grade only): balanced late-fusion SVM 77.89 vs 93.81 unbalanced; authors blame the max-severity rule and noisy minority segments — [arXiv HTML](https://arxiv.org/html/2611.03654v1)
- Code not released; "available from the corresponding author upon reasonable request" — [arXiv HTML](https://arxiv.org/html/2611.03654v1)
- The paper calls the dataset "publicly accessible" but does not say which portion the 735 came from — [arXiv HTML](https://arxiv.org/html/2611.03654v1). PhysioNet says the public release is 60% of 1,568 subjects; the other 40% is held for Challenge scoring, "to be released ... after the end of the Challenge" — [PhysioNet](https://physionet.org/content/circor-heart-sound/)

### Inferences
- 735 four-spot patients exceeds the 568 children/598 records with all four spots in the public release (project count), so Nogueira's cohort almost certainly includes non-public CirCor data. The project's literature report states this as fact ("drawn from all 1,568"); the paper does not say it. Abstract wording: "735 patients, more than the public release contains" or "a larger CirCor cohort", not "including the hidden test set".
- The existing report says Nogueira used "no nested selection" and picked "the model ... on the same folds". More precise: classical hyperparameters had an inner CV, but the classifier type and MFCC count per task were chosen by manual comparison, and the paper does not say this was done on separate data. Soften to "the per-task configuration was chosen by comparing results, without a stated held-out selection set".
- Because Nogueira does not say how S1 was found, the project's rebuild had to choose (presumably the dataset's own marks or Springer). The abstract should say "re-implemented from the paper's description" and name the S1 source used; "the published method scored 0.456" would overstate fidelity.
- Comparing 0.456 (project rebuild, five-task or four-task macro recall on public children) with 85–87 (Nogueira, same metric, different cohort and selection) is legitimate only with both caveats stated. The draft table row "Published recipe, rebuilt (one split)" should also be run on all partitions (already flagged in the draft).
- Draft reference 1 lists "Oliveira J, et al." — fine for a 1,000-word abstract if the venue allows et al. after 3–6 authors; full list given above.

### Gaps
- Pollard et al. 2026 (Nature Health) not opened; volume/pages unknown. If the venue wants the classic PhysioNet citation, Goldberger AL et al., Circulation 2000;101(23):e215–e220 is the long-standing one (from memory, UNVERIFIED this session).
- PubMed would not load for the Springer and Elola records (cookie wall); their volume/pages come from DBLP/arXiv metadata only.
- Did not check whether Nogueira 2611.03654 has a v2 or a peer-reviewed version after v1.

## Q2. Other published work predicting timing, shape, pitch, quality or grade on CirCor

### Takeaway
No new peer-reviewed, patient-level, all-four-attribute paper turned up beyond what the project's literature report already lists. The comparison table there holds; the only verified hidden-test result for any attribute is still Elola et al.'s grading (UMS 86.3 CV → 80.4 hidden test). For the abstract, one honest sentence suffices: published attribute results either use non-public patients, recording/segment-level splits, plain accuracy, or tune on the reported folds, and none reports repeated partitions.

### Cited Findings
- Elola A, Aramendi E, Oliveira J, Renna F, Coimbra MT, Reyna MA, Sameni R, Clifford GD, Bahrami Rad A. Beyond heart murmur detection: automatic murmur grading from phonocardiogram. IEEE J Biomed Health Inform. 2023. doi:10.1109/JBHI.2023.3275039 (arXiv:2209.13385v2). Ensemble of 15 residual CNNs on Mel spectrograms; 1,007 patients (3,456 recordings) in stratified 10-fold CV, 442 patients (1,538 recordings) hidden test; UMS 86.3% / F1 81.6% in CV, 80.4% / 75.8% on hidden test; per-class CV sensitivity absent 90.7, soft 75.8, loud 92.3 — [arXiv abs](https://arxiv.org/abs/2209.13385). Volume/pages UNVERIFIED (PubMed 37163396 would not load).
- Nogueira 2026 is the only multi-attribute, patient-level, four-spot paper; UMS 85.56–93.81, one 5-fold run — [arXiv](https://arxiv.org/html/2611.03654v1) (details in Q1).
- Florea et al. 2025 (arXiv 2501.13884): fine-tuned audio LLM on 11 tasks built from CirCor labels; reports strong timing/shape/pitch/quality classification but poor grading; split unit not stated — [search summary of arXiv 2501.13884](https://arxiv.org/pdf/2501.13884); numbers as in project report (accuracy 100 on four attributes, 33.4 grade) not re-opened this session.
- Fakhry et al. 2026 (arXiv 2604.16563): Gabor dictionary + vision transformer, systolic murmur shape, 95.96% accuracy, segment-level — [arXiv HTML](https://arxiv.org/html/2604.16563v1) (seen in search results only this session; project report has the split detail).
- Deep CardioSound 2022 (arXiv 2204.07420): multi-label timing/pitch/grade/quality/shape, segment-level F1 0.990 with overlapping windows — [arXiv](https://arxiv.org/pdf/2204.07420) (search snippet).
- A hierarchical multi-task detection + grading paper exists (Health Inf Sci Syst, doi:10.1007/s13755-023-00249-4) — [Unpaywall link from search](https://unpaywall.org/10.1007%2FS13755-023-00249-4); page blocked by Springer login, design and numbers UNVERIFIED.
- Teshager 2025 AAU thesis (HMS-Net, all five attributes, murmur-only patients, one 80:20 split) — [AAU record](https://etd.aau.edu.et/handle/123456789/5611).
- Cross-dataset transfer: a 2026 J Clin Med paper (jcm-15-08058) reports poor transfer of CirCor-trained models to other datasets (AUROC ~0.61–0.68 in one direction) — [MDPI PDF via search](https://mdpi-res.com/d_attachment/jcm/jcm-15-08058/article_deploy/jcm-15-08058.pdf?version=1792219577). Search snippet only, UNVERIFIED; supports the project's "outside data looks different" finding if opened and confirmed.
- The original CirCor paper warns that some recordings do not allow a trustworthy murmur description and that pitch is hard to describe from auscultation — [search summary of arXiv 2108.00813](https://arxiv.org/pdf/2108.00813) (snippet; worth one quote check before use).

### Inferences
- Suggested positioning sentence (my wording): "Published murmur-attribute results on CirCor come from larger cohorts that include non-public patients, from segment-level splits, or from configurations chosen on the reported folds [Nogueira; Elola]; the one hidden-test result, for grade, fell from 86.3 to 80.4 UMS [Elola]." This is supported by Q1/Q2 sources.
- Elola's 6-point drop is the best citable evidence that fold-level tuning inflates attribute scores — it justifies the nested CV and pre-declared rules without making claims about other authors' intent.
- Do not claim "first" anything. "First to repeat the evaluation over several partitions with pre-declared rules" was not checked exhaustively and is risky in an abstract.

### Gaps
- Did not re-open Florea, Fakhry, Özcan, Xu, Wu, ST-CAG this session; their entries rely on the project's earlier report.
- Health Inf Sci Syst hierarchical multi-task paper and the 2026 JCM cross-dataset paper not opened.
- No 2025–2026 peer-reviewed version of Nogueira found.

## Q3. Reporting standards: TRIPOD+AI, repeated CV, pre-registration — the 5 to 8 items worth stating

### Takeaway
TRIPOD+AI (BMJ 2024) is the right primary guideline; its 13-item abstract checklist maps almost one-to-one onto a 1,000-word extended abstract. REFORMS (Sci Adv 2024) adds the ML-specific items on leakage, baselines and uncertainty. Bates–Hastie–Tibshirani and Varoquaux–Cheplygina back the design choices (nested CV, intervals, many-comparisons risk, pre-registration). Citing TRIPOD+AI once ("reported following TRIPOD+AI") is cheap and signals rigour.

### Cited Findings
- Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024;385:e078378. doi:10.1136/bmj-2023-078378 — [PMC11019967](https://pmc.ncbi.nlm.nih.gov/articles/PMC11019967/)
- TRIPOD+AI for Abstracts (13 items): title naming development/evaluation, population and outcome; background; objectives (development, evaluation or both); data sources; eligibility and setting; outcome; model type, model-building steps and internal validation method; performance measures; number of participants and outcome events; summary of predictors; performance estimates with confidence intervals; overall interpretation; registration number/repository — [PMC11019967](https://pmc.ncbi.nlm.nih.gov/articles/PMC11019967/)
- Main-checklist items that apply: 10 sample size justification; 11 missing data; 12a data use and partitioning; 12c model type, "all model-building steps, including any hyperparameter tuning, and method for internal validation"; 12d heterogeneity across clusters; 12e performance measures; 13 class imbalance; 15 model output and thresholds; 18c–f protocol, registration, data and code availability; 21 participants and events per analysis; 23a performance with CIs; 26 limitations (bias, statistical uncertainty, generalisability); 27c future research on applicability and generalisability — [PMC11019967](https://pmc.ncbi.nlm.nih.gov/articles/PMC11019967/)
- TRIPOD+AI glossary: internal validation is "Evaluating the performance of a prediction model on the same population on which the model was developed" — [PMC11019967](https://pmc.ncbi.nlm.nih.gov/articles/PMC11019967/)
- Kapoor S, Cantrell EM, Peng K, Pham TH, et al. REFORMS: consensus-based recommendations for machine-learning-based science. Sci Adv. 2024;10(18):eadk3452. doi:10.1126/sciadv.adk3452 — [PMC11092361](https://pmc.ncbi.nlm.nih.gov/articles/PMC11092361/). 32 items in 8 modules. Relevant: 5c evaluation method incl. CV fold details; 5d model selection method; 5e hyperparameter tuning; 5f "Justify that model comparisons are against appropriate baselines"; 6a preprocessing/modeling use only training data; 6b dependencies/duplicates between train and test; 7a all metrics; 7b "State uncertainty estimates (e.g., confidence intervals, standard deviations)" and how computed; 7c justify statistical tests; 8a evidence of external validity; 8b "contexts in which the authors do not expect the study's findings to hold" — [PMC11092361](https://pmc.ncbi.nlm.nih.gov/articles/PMC11092361/)
- Bates S, Hastie T, Tibshirani R. Cross-validation: what does it estimate and how well does it do it? doi:10.1080/01621459.2023.2197686 (J Am Stat Assoc; arXiv:2104.00673). CV estimates "the average prediction error of models fit on other unseen training sets drawn from the same population", not the error of the specific fitted model; naive CV intervals under-cover because folds are correlated; nested CV gives approximately correct coverage — [arXiv abs](https://arxiv.org/abs/2104.00673). Journal name/volume/pages not shown on arXiv page: JASA 2024;119(546):1434–1445 is from memory, UNVERIFIED.
- Varoquaux G, Cheplygina V. Machine learning for medical imaging: methodological failures and recommendations for the future. NPJ Digit Med. 2022;5:48. doi:10.1038/s41746-022-00592-y — [PMC9005663](https://pmc.ncbi.nlm.nih.gov/articles/PMC9005663/). Test sets need "at least several hundreds samples, ideally thousands"; in 6 of 8 Kaggle challenges the top-10% gains were within evaluation noise; reusing one dataset creates "an implicit multiple comparison problem"; warns of "overfitting by observer" (tuning against CV folds); "Preregistration or registered reports can bring more robustness and trust"; leakage from splitting repeated measures of one individual across train/test — [PMC9005663](https://pmc.ncbi.nlm.nih.gov/articles/PMC9005663/)

**Recommended 7 items to state in the 1,000-word abstract (with the guideline each satisfies):**
1. **Data source, eligibility, counts:** public CirCor v1.0.3, Brazilian screening campaigns, 568 children with all four spots in the test cohort (+ other records used for training only), number with murmur per class — TRIPOD+AI abstract items 4, 5, 9; main 21.
2. **Outcome definition and label provenance:** four attribute tasks with a Normal class, one expert annotator, grade excluded and why — abstract item 6; main 11 (missing labels left missing, not counted as Normal).
3. **Model type and building steps:** C-simple (linear, inner-CV choice among 17 setups), multi-task residual network, equal-weight average; how S1/S2 marks were obtained — abstract item 7; main 12c; REFORMS 5a, 5e.
4. **Internal validation design:** nested 5×4 CV grouped by child, six partitions, all tuning inside inner folds — abstract item 7; main 12a/12c; REFORMS 5c, 6a, 6b. Cite Bates et al. for why nested.
5. **Pre-declared comparison and success rule:** one comparison and rule committed before each result; the confirmatory sixth partition — abstract item 13 (registration/repository: say "time-stamped in the project repository"; no formal registry) ; main 18c–d; Varoquaux–Cheplygina on preregistration and multiple comparisons.
6. **Metric, chance level and uncertainty:** mean macro recall over four tasks (= Nogueira's UMS), chance 0.271, paired child-level bootstrap 95% CIs (2,000 resamples) for every gain — abstract items 8, 11; main 12e, 23a; REFORMS 7a–7c.
7. **Baseline:** the published recipe re-implemented on the same folds, plus C-simple as the reference the combined model must beat — REFORMS 5f.
8. (If space) **Code/data availability:** public dataset; code availability statement (after anonymous review) — TRIPOD+AI main 18e–f.

### Inferences
- "Mean macro recall" and Nogueira's "UMS" are the same formula; saying so once lets readers compare without implying the cohorts match.
- Reporting six partitions with a per-partition interval is the direct answer to Bates et al.'s point that one CV run's CI under-covers; the abstract should give the range of per-partition gains and the confirmatory partition's CI rather than a single pooled CI.
- Since no formal registry was used, describe the pre-declaration accurately ("written and committed to version control before the result was computed") — TRIPOD+AI item 18d asks to say when there is no registration.
- The ~600-child test cohort sits at Varoquaux–Cheplygina's "several hundred" floor; that supports stating the detectable-difference caveat.

### Gaps
- No guideline found specifically on reporting *several CV partitions* of one dataset; the support is indirect (Bates et al. on CV variance; REFORMS 7b on uncertainty).
- REFORMS guideline text for 8a/8b and TRIPOD+AI's explanation section for item 26 were truncated in fetches; item wording above is from the checklist tables.
- Did not check TRIPOD-LLM, CLAIM or PROBAST+AI; not needed for a non-imaging, non-LLM abstract.

## Q4. How to phrase limits for a non-clinically-validated research prototype

### Takeaway
The guidelines ask for limits to be stated in terms of bias, statistical uncertainty and generalisability (TRIPOD+AI 26), and for authors to name contexts where the findings should not be expected to hold (REFORMS 8b). No source gives model sentences; the wording below is my drafting, built to satisfy those items without hedged or inflated language.

### Cited Findings
- TRIPOD+AI item 26: "Discuss any limitations of the study" and their effects on biases, statistical uncertainty and generalisability; item 27c: future research "with a specific view to applicability and generalisability of the model" — [PMC11019967](https://pmc.ncbi.nlm.nih.gov/articles/PMC11019967/)
- TRIPOD+AI: "Evaluation data should be representative of the population in whom the model is to be used"; under-representative development data mean "the resulting model might not perform as expected" — [PMC11019967](https://pmc.ncbi.nlm.nih.gov/articles/PMC11019967/)
- REFORMS 8a "Describe evidence of external validity"; 8b "Describe contexts in which the authors do not expect the study's findings to hold"; authors "are best positioned to identify the boundaries of applicability of their claims" — [PMC11092361](https://pmc.ncbi.nlm.nih.gov/articles/PMC11092361/)
- Varoquaux–Cheplygina: external validity needs multi-institutional data or differently recruited cohorts; models should document limitations and training choices — [PMC9005663](https://pmc.ncbi.nlm.nih.gov/articles/PMC9005663/)
- Elola et al.'s CV→hidden-test drop (86.3→80.4 UMS) is concrete evidence that internal CV on CirCor overstates performance on unseen patients — [arXiv 2209.13385](https://arxiv.org/abs/2209.13385)
- CirCor's 40% hidden portion is still not released, so no external test on CirCor attributes is possible for public-data users — [PhysioNet](https://physionet.org/content/circor-heart-sound/)

### Inferences
Draft limitation wording for the abstract (my drafting; check against the project's numbers before use):
- "All estimates are internal: the six partitions reuse the same 568 children, so they measure stability across splits, not performance on new children, devices or sites [TRIPOD+AI; Bates]."
- "No external test set exists for these attributes; the 40% of CirCor held back for the 2022 Challenge has not been released, and a related grading model lost about six points of UMS from cross-validation to hidden test [Elola]."
- "One expert labelled every murmur, so label error cannot be separated from model error."
- "About 120 children have murmurs, and some classes have 12 to 24, so per-class recalls carry wide intervals."
- "This is a research prototype evaluated retrospectively; it is not a medical device, has no clinical validation, and the results should not be read as screening performance."
- "Many model changes were tested on the same children; the pre-declared rules and the confirmatory partition reduce but do not remove the risk of a chance finding [Varoquaux & Cheplygina]."
- Avoid: "deployable", "clinically ready", "outperforms state of the art", "first". Prefer "on these data", "in internal cross-validation".
- Map: limits 1–2 → generalisability; 3–4 → bias/uncertainty; 5 → intended use; 6 → multiple comparisons. That covers TRIPOD+AI 26 and REFORMS 8b in about 110 words.

### Gaps
- Found no editorial or guideline with verbatim exemplary limitation sentences for internally validated ML prototypes; the wording above is original and unsourced as text.
- Did not check the target venue's own policy on "not a medical device" statements.
