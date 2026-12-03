# Evaluation metrics and error analysis in the CinC 2022 / CirCor murmur literature

Scope: how the PhysioNet/CinC 2022 challenge and the CirCor murmur papers score models, and which error stratifications they use to explain failures. General CirCor background (cohort sizes, the Nogueira benchmark's reproducibility problems, encoder choice) is already in `reports/Multi spot murmur characterization.md` and is not repeated here.

Access notes (2026-12-02): pmc.ncbi.nlm.nih.gov and pubmed.ncbi.nlm.nih.gov showed a browser/captcha check and were not bypassed. The CirCor paper was read from the arXiv preprint and the Elola paper from the arXiv PDF (both extracted locally with pdftotext). ahajournals.org, medRxiv and tandfonline returned 403. Abstracts were taken from Europe PMC instead.

## Q1. CinC 2022 challenge scoring (Reyna et al. 2023)

### Takeaway
The challenge ranked murmur models by a class-weighted accuracy (weights Present 5, Unknown 3, Absent 1, applied by true class), and ranked outcome models by a mean per-patient cost. It also reported AUROC, AUPRC, macro F-measure and plain accuracy. Algebraically, weighted accuracy is a recall average weighted by weight × prevalence, so it differs from UMS (equal weights per class). The paper reports no subgroup or error stratification.

### Cited findings
- **Paper**: Reyna MA, Kiarashi Y, Elola A, Oliveira J, Renna F, et al. "Heart murmur detection from phonocardiogram recordings: The George B. Moody PhysioNet Challenge 2022." *PLOS Digital Health* 2023, doi 10.1371/journal.pdig.0000324 — [PLOS DH 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- **Weighted accuracy, as implemented in the official scorer** (`evaluate_model.py`): `murmur_classes = ['Present', 'Unknown', 'Absent']`. The weight matrix is `[[5,3,1],[5,3,1],[5,3,1]]`, multiplied elementwise with the confusion matrix, and the score is `trace(B)/sum(B)`. For outcome, `outcome_classes = ['Abnormal','Normal']` with weights `[[5,1],[5,1]]` — [evaluation-2022 scorer](https://raw.githubusercontent.com/physionetchallenges/evaluation-2022/master/evaluate_model.py) (repo: [github.com/physionetchallenges/evaluation-2022](https://github.com/physionetchallenges/evaluation-2022))
  - In the paper's notation the confusion matrix M has rows = model output and columns = annotator label, so the weights attach to the **true** class. Written out: W = (5·m_PP + 3·m_UU + m_AA) / (5·Σ_i m_iP + 3·Σ_i m_iU + Σ_i m_iA) — [PLOS DH 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324) (formula transcribed from the scorer, since the paper's equation is an image).
- **Why these weights**: "murmur present cases have five times the weight of murmur absent cases" and Unknown cases three times. The stated rationale is that clinicians "may tolerate multiple false alarms to avoid a single missed diagnosis" — [PLOS DH 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- **Clinical outcome cost** (scorer constants): algorithm pre-screening costs `10*m`. Expert screening costs `(25 + 397*(m/n) - 1718*(m/n)**2 + 11296*(m/n)**4) * n`, where m = patients referred and n = all patients. Treatment costs `10000*m` and missed or late treatment `50000*m`. `compute_cost` returns the **mean cost per patient** (lower is better) — [evaluation-2022 scorer](https://raw.githubusercontent.com/physionetchallenges/evaluation-2022/master/evaluate_model.py)
- **Why the cost metric**: the expert-cost curve was built so that "the mean cost of expert screening was lowest when only 25% of the patient cohort received an expert screening" (the system's "optimal capacity"). The authors concede "healthcare cost can be a poor proxy for health needs" — [PLOS DH 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- **Other metrics reported**: AUROC, AUPRC, macro F-measure and accuracy appear in the paper's tables and figures, with Spearman correlations between metrics — [PLOS DH 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324). In the scorer:
  - the output header is `AUROC,AUPRC,F-measure,Accuracy,Weighted Accuracy,Cost`;
  - AUROC and AUPRC are computed one-vs-rest per class from the continuous outputs, then `nanmean`'d across classes;
  - F-measure is per-class 2TP/(2TP+FP+FN), then `nanmean`'d (macro F1);
  - accuracy is trace/sum, plus per-class accuracy.
  
  Source: [evaluation-2022 scorer](https://raw.githubusercontent.com/physionetchallenges/evaluation-2022/master/evaluate_model.py)
- **Headline numbers**: top individual hidden-test murmur weighted accuracy 0.780; top outcome cost 11144. Post-hoc voting ensembles reached 0.790 (GBT) and 0.789 (RF) for murmur and 11357 / 11687 for cost, "modest performance improvements, if any" — [PLOS DH 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- **Robustness check**: of 53 working entries, 18 "either crashed or achieved the same or a better score" after label permutation and were excluded from the robustness assessment — [PLOS DH 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- **No subgroup error analysis**: the paper reports no performance by grade, location, age, sex, pregnancy or recording quality. The outcome task was "relatively poor" on all metrics, which the authors attribute to using PCG alone — [PLOS DH 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- **Stated limitations**:
  - a single murmur annotator, and "disagreements between annotators" expected;
  - noise and high pediatric heart rates deliberately left in the data;
  - no innocent/pathological distinction;
  - pregnant participants have no recorded age.
  
  Source: [PLOS DH 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)

### Inferences
- Weighted accuracy rewrites as W = Σ_c [w_c n_c / Σ_k w_k n_k] · recall_c, a recall average weighted by w_c × n_c. UMS is the special case with equal class weights (1/K). On the 942-patient public training set (Present 179, Unknown 68, Absent 695; class totals from the McDonald matrix in Q3), the effective weights are about 50% Present, 11% Unknown and 39% Absent (my calculation). So W is close to "mean of Present and Absent recall, with Unknown down-weighted". The project's UMS and the challenge's W are therefore not interchangeable: they rank models differently whenever Unknown recall differs.
- The challenge scorer already computes macro one-vs-rest AUROC and AUPRC from probabilities. Reusing that definition per attribute (timing, shape, pitch, and so on) would give threshold-free numbers comparable in form to the challenge tables.

### Gaps
- The numeric AUROC, AUPRC and F-measure values in Reyna Tables 5–6 were not extractable (rendered as images/tables).
- The per-patient expert cost at the 25% optimum is not stated in the text. Plugging s = 0.25 into the polynomial gives 61.0 × n (my arithmetic only).

## Q2. Metrics, per-class results and error locations in the CirCor attribute papers (Oliveira 2022; Nogueira 2026)

### Takeaway
The CirCor dataset paper (Oliveira et al., JBHI 2022) trains no classifier and reports no metrics. Its relevant content is how labels and segmentations were made, and it flags several label artefacts. Nogueira et al. score every attribute by UMS (macro recall), with per-class precision, recall and F1 and pooled confusion matrices. Every late-fusion error is a murmur patient predicted "normal"; there is no confusion between subtypes. They report no stratification by spot, age, grade, AUROC, calibration or thresholds.

### Cited findings
- **Oliveira et al.** "The CirCor DigiScope Dataset: From Murmur Detection to Murmur Classification", *IEEE JBHI* 2022 (preprint "to appear Dec 2021", doi 10.1109/JBHI.2021.3137048). It is descriptive only, with no baseline model or metric — [arXiv 2108.00813](https://arxiv.org/abs/2108.00813)
- **Expert segmentation is algorithm-assisted and quality-selected.** Recordings "were automatically segmented using the three algorithms proposed by [33], [30] and [38]", where [33] is the Springer logistic-regression HSMM. Two cardiac physiologists each reviewed a separate subset ("they did not over-read each other's annotations"). They accepted a recommended segmentation or tried another, and if they rejected all of them they hand-segmented "at least five heartbeat cycles". Labels "were retain[ed] for sections of the data for which the cardiac physiologists indicated were high quality representative segments. The remainder of the signal may include both low and high quality data" — [arXiv 2108.00813](https://arxiv.org/abs/2108.00813)
- **Murmur labels were made without segmentation**: one annotator classified and characterized murmur events "blindly, and independent of other clinical notes", at the spot where each murmur is most audible — [arXiv 2108.00813](https://arxiv.org/abs/2108.00813)
- **Grade label artefacts**: when not all locations were recorded, "murmurs were classified by default as grade I/VI". Grade III/VI "actually include[s] murmurs that could potentially be of grade III/VI or higher", because grades IV–VI need palpation of a thrill — [arXiv 2108.00813](https://arxiv.org/abs/2108.00813)
- **Shape label artefact**: plateau murmurs make up 59.8% against diamond 18.5%, although diamond is usually more prevalent in children. The authors suggest the plateau excess "might be explained by the fact that digital filters can attenuate or modify the murmur shape" — [arXiv 2108.00813](https://arxiv.org/abs/2108.00813)
- **Pitch label artefact**: "pitch analysis from auscultation is not trivial or easy to describe", and pitch perception "varies across different stethoscopes" because their transfer functions differ — [arXiv 2108.00813](https://arxiv.org/abs/2108.00813)
- **Location**: in children up to about 3 years old the pulmonary and tricuspid spots "partially overlap", and the recordings "can be very similar to each other". PV and TV are where most murmurs were heard loudest. This is an annotation statistic, not a classifier result — [arXiv 2108.00813](https://arxiv.org/abs/2108.00813)
- **Noise**: the data contain noise sources ranging "from the stethoscope rubbing noise to a crying or laughing sound" — [arXiv 2108.00813](https://arxiv.org/abs/2108.00813)
- **Nogueira et al. metrics** (arXiv 2611.03654, 2026): UMS = (1/K) Σ Recall_i is primary. Per-class precision, recall and F1 come from the aggregated confusion matrix, with accuracy secondary; always predicting "normal" gives about 85% accuracy. No AUROC, kappa, calibration or threshold analysis is reported — [arXiv 2611.03654](https://arxiv.org/html/2611.03654v1)
- **Nogueira late-fusion per-class recall (Table 8)**:
  - timing: normal 100, early 81.48, mid 83.33, holo 81.25;
  - shape: normal 99.84, plateau 80.36, diamond 81.08, decrescendo 84.62;
  - pitch: normal 99.84, low 80.00, medium 81.40, high 80.85;
  - grading: normal 99.84, soft 90.00, loud 90.00;
  - quality: normal 99.84, blowing 80.00, harsh 81.08.
  
  Source: [arXiv 2611.03654](https://arxiv.org/html/2611.03654v1)
- **Where the errors sit (pooled matrices)**: murmur patients predicted normal were:
  - grading: 4 soft and 7 loud;
  - timing: 5 early, 3 mid and 12 holo;
  - shape: 11 plateau, 7 diamond and 2 decrescendo;
  - pitch: 4 low, 8 medium and 9 high;
  - quality: 7 blowing and 14 harsh.
  
  All cells between murmur subtypes are 0. Normal→murmur errors number at most 1 per task — [arXiv 2611.03654](https://arxiv.org/html/2611.03654v1)
- **Nogueira multi-input CNN per-class recall (text)**: timing early 62.96; shape decrescendo 61.54 and plateau 64.29; pitch low 75.00, medium 69.77, high 63.83; quality blowing 71.43, harsh 74.32. Pitch loses the most minority-class recall — [arXiv 2611.03654](https://arxiv.org/html/2611.03654v1)
- **Nogueira balancing experiment**: balanced training on grading (SVM late fusion) gave UMS 77.89 against 93.81 unbalanced — [arXiv 2611.03654](https://arxiv.org/html/2611.03654v1)

### Inferences
- With zero subtype confusions, Nogueira's late-fusion attribute scores measure murmur **detection** more than **characterization**. A model whose errors are mostly between subtypes (for example plateau↔diamond) is failing at a different and harder problem. The project should report presence-conditional attribute UMS (on true-present patients only) next to the Normal-included formulation so the two failure modes can be separated.
- CirCor's "expert" segmentation is not an independent gold standard. It is Springer-HSMM-style output that a physiologist accepted or corrected, kept only on segments judged high quality. An expert-vs-automatic segmentation gap therefore mixes two effects: boundary errors, and loss of that quality-based segment selection. The two can be separated by running automatic segmentation only inside the expert-marked windows.
- Shape and pitch labels carry device and filter effects that the dataset authors themselves name. A lower ceiling on these tasks is expected and is not a model defect.

### Gaps
- The CirCor paper reports no inter- or intra-rater agreement for any attribute, and no second annotator exists.
- Nogueira reports no per-spot results, even though per-spot models are trained.

## Q3. Error analyses in Elola (JBHI 2023), McDonald (CinC 2022 / PLOS DH 2024) and others

### Takeaway
Two analyses recur. First, **soft or grade I murmurs are missed most**: Elola soft recall 75.8% in CV and 65.2% on test; McDonald grade 1 detection 87.5% against 100% for grades 2–3; Chorba sensitivity rises from 76.3% to 90.0% when grade 1 is excluded. Second, the **Unknown/quality class is nearly unlearnable** (McDonald Unknown recall 30.9%). Segmentation is the third theme. Elola avoided it because automatic segmenters fail on murmur recordings. McDonald fixed segmentation with RNN posteriors decoded by murmur-aware parallel HSMMs. Fixes that worked:
- ensembles;
- uncertainty-based rejection;
- patient-level decision rules that mirror the labelling convention;
- low-pass spectrograms;
- class weighting;
- longer recordings / more windows.

### Cited findings
**Elola et al.**, "Beyond Heart Murmur Detection: Automatic Murmur Grading from Phonocardiogram", IEEE JBHI 2023, doi 10.1109/JBHI.2023.3275039 (arXiv v2, Apr 2023) — [arXiv 2209.13385](https://arxiv.org/abs/2209.13385)
- Metrics: per-class sensitivity, UMS ("unweighted (arithmetic) mean of sensitivities"), per-class F1 and mean F1. Patient-wise stratified 10-fold CV on the public training/validation patients with Unknowns removed (under 8% of the data), then a single run on the hidden test set (Unknowns removed) — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385v2)
- CV confusion matrix (rows = true, columns = predicted Absent/Soft/Loud): Absent 727/75/0, Soft 23/116/14, Loud 1/3/48. That gives UMS 86.3% and F1 81.6%. Sensitivity (F1) is 90.7% (93.6%) for absent, 75.8% (66.8%) for soft and 92.3% (84.2%) for loud. "Soft murmurs were the most challenging class": 98 errors sit on the absent↔soft border, 17 on soft↔loud, and only 1 absent↔loud. That one patient's "recordings ... were identified to be noisy" — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385v2)
- Hidden-test confusion matrix: Absent 306/37/0, Soft 12/45/12, Loud 1/3/26. UMS 80.4% and F1 75.8%, both down about 5 points from CV. Per-class recall (my arithmetic) is absent 89.2%, soft 65.2% and loud 86.7%, so soft recall is where the CV→test drop concentrates — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385v2)
- Patient-level rule: the most severe recording label wins when all four locations exist. Otherwise any murmur becomes "soft", "to be consistent with the annotation criteria". Patient-level UMS/F1 (86.3/81.6) beat recording-level (79.6/77.8). Absent sensitivity falls at patient level (90.7% vs 95.0%) because a patient is absent only if every recording is absent — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385v2)
- Stratification by recording length (3 s windows): in CV, recordings with ≤7 windows reached UMS/F1 78.1/76.4 against 80.8/79.3 for ≥7. On test, >7 windows gave 77.7/75.4 and <7 gave 74.2/73.3. Using only the first 3–5 windows cost 1–3 points. Windows of 1 s or 5 s did worse than 3 s — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385v2)
- Architecture ablation as error analysis: regular convolutions instead of separable gave similar F1 (82.1 vs 81.6) but dropped UMS from 86.3 to 82.7, "the highest decrease ... in the sensitivity of soft murmurs, from 75.8% to 60.8%". Removing SE blocks cost about 1 point — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385v2)
- Ensemble: 1 model gave UMS/F1 83.4/75.8 and 15 models 86.3/81.6. Soft F1 rose from 57.3% to 66.9%. Twenty models added +0.2 UMS but −0.9 F1 — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385v2)
- Uncertainty (ensemble standard deviation) separates errors. Median patient uncertainty was 0.11 (IQR 0.08–0.14) when correct and 0.15 (0.13–0.18) when wrong (p < 0.001); on test, 0.12 against 0.16. Rejecting fewer than 7% of patients raised UMS and F1 by about 2 points — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385v2)
- Why no segmentation: background noise in mobile recordings complicates automatic segmentation, and "automatic segmentation algorithms usually perform worse when murmurs are present, and their error may propagate into the main algorithm" — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385v2)
- Limitations: a single annotator ("Murmur grading annotations are subjective"), one population, one three-level scale, and systolic murmurs only — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385v2)

**McDonald, Gales & Agarwal** (Cambridge, team CUED_Acoustics): "Detection of Heart Murmurs in Phonocardiograms with Parallel Hidden Semi-Markov Models", CinC 2022 — [CinC 2022 #20](https://cinc.org/2022/Program/accepted/20.html). Journal version: "A recurrent neural network and parallel hidden Markov model algorithm to segment and detect heart murmurs in phonocardiograms", *PLOS Digital Health* 2024 — [PMC11588198](https://pmc.ncbi.nlm.nih.gov/articles/PMC11588198/)
- By grade: "For grade 1 (quiet) murmurs, 87.5% of cases are detected", rising "to 100% for grades 2 (moderate) and 3 (loud)" — [PMC11588198](https://pmc.ncbi.nlm.nih.gov/articles/PMC11588198/)
- 5-fold CV confusion matrix on the 942 public patients (rows = true Murmur/Unknown/No murmur, columns = predicted): 166/1/12, 19/21/28, 117/39/539. The table extraction was garbled and cells were reconstructed. As a check, (5·166 + 3·21 + 539)/(5·179 + 3·68 + 695) = 0.798, which matches the reported weighted accuracy (my arithmetic). Recalls are present 92.7%, Unknown 30.9% and absent 77.6%, with PPV 55.0% (present) and 93.1% (absent). Macro F1 is 0.621. On test, W = 0.776 and macro F1 = 0.623 — [PMC11588198](https://pmc.ncbi.nlm.nih.gov/articles/PMC11588198/)
- Unknown: the label is "subjective and highly dependent" on annotation conditions. "The algorithm's predictions often disagreed with the signal quality label assigned by the clinician." Example: a recording the clinician marked Unknown was segmented with confidence 0.91 and called absent — [PMC11588198](https://pmc.ncbi.nlm.nih.gov/articles/PMC11588198/)
- Segmentation failure: segmentation struggles "in the presence of strong murmurs or noise". Greedy per-frame decoding is "very prone to false positive murmur predictions" and allows impossible transitions. No quantitative segmentation accuracy is reported — [PMC11588198](https://pmc.ncbi.nlm.nih.gov/articles/PMC11588198/)
- Fixes:
  - an RNN that outputs per-frame state posteriors;
  - four parallel HSMMs (normal, holosystolic, early-systolic, mid-systolic), with a murmur called when the murmur-HSMM fit beats the normal one (decision C(M−N) > 0);
  - segmentation confidence reused as a quality estimate (patient Unknown if confidence < 0.65 and no murmur);
  - heart rate estimated from RNN posteriors (30–180 bpm);
  - spectrogram limited to 0–800 Hz "to reduce overfitting to noise";
  - per-frequency z-scoring;
  - inverse-frequency class weights.
  
  Diastolic murmurs remain undetectable by design — [PMC11588198](https://pmc.ncbi.nlm.nih.gov/articles/PMC11588198/)
- Outcome link: many abnormal-outcome patients have no audible murmur. The **clinician's** murmur label, used as an outcome predictor, has sensitivity 42.3% and specificity 88.9% (cost 16083). The algorithm's murmur output gives 55.5% / 77.4% (cost about 13643), against 12581 for a random classifier. The final CatBoost outcome model reached test cost 11144 — [PMC11588198](https://pmc.ncbi.nlm.nih.gov/articles/PMC11588198/). That figure equals the top individual outcome cost in [Reyna 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324).

**Chorba et al.**, "Deep Learning Algorithm for Automated Cardiac Murmur Detection via a Digital Stethoscope Platform", *JAHA* 2021;10(9) (Eko; adults; echo plus 3 cardiologists as reference)
- Overall sensitivity 76.3% and specificity 91.4%; excluding grade 1 murmurs raised sensitivity to 90.0% — [PubMed 33899504](https://pubmed.ncbi.nlm.nih.gov/33899504/) (abstract figures as relayed by [DI Cardiology 2021](https://www.dicardiology.com/content/eko-digital-stethoscope-ai-analysis-algorithm-validated-detecting-heart-murmurs)); also cited by Elola as "improved from 76.3% to 90.0% when discarding grade I murmurs" — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385v2)

### Inferences
- For this project, the grade-stratified analysis with the most support is recall split by Levine grade (I, II, III) **within** the Present class, for presence and for each attribute. Every source that stratified by grade found the misses concentrated in grade I or soft murmurs. A grade × spot table for present patients would extend this; no CirCor paper reports one.
- Errors concentrate on the absent↔soft border in both Elola and Nogueira (murmur→normal), not between attribute subtypes. Most remaining loss is therefore detection of faint murmurs. Grade-I murmurs are, by CirCor's definition, those "not heard/present ... in all auscultation locations", so spot-level coverage matters. Using the "murmur locations" field to restrict which spots carry a murmur label is the obvious fix suggested by this (inference; untested in the sources).
- The project's auto-segmentation drop fits both Elola's and McDonald's diagnoses: segmenters fail where murmurs are loud and where noise is present. McDonald's fix is murmur-aware decoding, so that a murmur in systole doesn't break S1/S2 detection. A diagnostic would be to stratify the expert-vs-auto loudness-feature gap by grade and timing. A larger gap in holosystolic or loud murmurs would point to murmur-corrupted boundaries.
- Recording length matters (Elola). Stratifying errors by number of beats or windows per spot is cheap and has precedent.
- The null result of extra outcome supervision is consistent with McDonald's finding that the outcome label is only weakly tied to audible murmurs (clinician-label sensitivity 42.3% for outcome). Reyna also found the outcome task poor from PCG alone.

### Gaps
- No CirCor paper found reports per-auscultation-site or per-age-group classifier error rates. CirCor only notes PV/TV overlap under age 3.
- The HearHeart winning entry (Lu et al., top W 0.780) was not read. Whether it reports grade or location stratification is unknown.
- No source quantifies S1/S2 segmentation accuracy on CirCor as a function of murmur presence or grade.
- No source in this search evaluated CNN14/PANNs embeddings or extra "audibility" supervision for murmur attributes. The project's negative results there cannot be benchmarked against the literature.

## Q4. Inter-annotator reliability and label noise; implied ceiling

### Takeaway
CirCor has one annotator and no agreement statistics for any attribute. Clinical studies show only moderate agreement even for "any murmur" (median κ about 0.64–0.67), with agreement driven by murmur intensity. No kappa for pitch, quality or shape was found. Scores near 100% on these attributes are not plausible evidence of clinical-grade characterization.

### Cited findings
- Andersen S, Davidsen AH, Schirmer H, Melbye H, Spigt M, Aviles-Solis JC. "Interrater and intrarater agreement on heart murmurs." *Scand J Prim Health Care* 2022 (17 GPs, 8 cardiologists, 8 students rating recordings):
  - intrarater agreement on "any murmur" averaged 83%, median κ 0.64 (range 0.09–0.86);
  - agreement with the reference averaged 81%, median κ 0.67 (range 0.29–0.90): GPs 0.65, cardiologists 0.69, students 0.51;
  - a "distinct murmur" (OR 2.41), more than 5 years of practice (OR 2.19) and cardiology specialty (OR 2.53) predicted agreement.
  
  Source: [Europe PMC / PMID 36598178](https://europepmc.org/article/MED/36598178), doi [10.1080/02813432.2022.2159204](https://doi.org/10.1080/02813432.2022.2159204)
- Keren R, Tereschuk M, Luan X. "Evaluation of a novel method for grading heart murmur intensity." *Arch Pediatr Adolesc Med* 2005;159:329–334. Design: 100 students, residents and pediatric attendings each graded 20 recorded murmurs on the 6-point Levine scale, before and after training to use the heart sounds as an internal reference. Grading accuracy improved by 5% (95% CI −0.1 to 10.0) relative to controls. The largest gain was for grade 2 murmurs (+20%), with consistency κ gains of +0.22 for grade 2 and +0.16 for grade 3. Pediatric Levine grading by clinicians is therefore measurably inaccurate and inconsistent at baseline, especially for grade 2 — [Europe PMC / PMID 15809384](https://europepmc.org/article/MED/15809384)
- Pediatric family physicians against a pediatric cardiologist on normal/innocent/pathologic murmur: κ = 0.679 (95% CI 0.630–0.727) — [PMC3275982](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3275982/) (seen in search snippet only; not opened)
- Pediatric cardiologists distinguishing ejection click from split S1: multi-rater κ = 0.01 — [Emory ETD](https://etd.library.emory.edu/concern/etds/47429971p) (search snippet only)
- CirCor dataset authors: a single annotator; pitch is hard to describe and depends on the stethoscope; plateau shape may be over-called because of digital filtering; grade I is partly an artefact of missing locations — [arXiv 2108.00813](https://arxiv.org/abs/2108.00813). Elola: "Murmur grading annotations are subjective" — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385v2). Reyna: annotator disagreement expected — [PLOS DH 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324). McDonald: the Unknown/quality label is "subjective and highly dependent" on conditions — [PMC11588198](https://pmc.ncbi.nlm.nih.gov/articles/PMC11588198/)

### Inferences
- If one expert's attributes agree with a second expert only at κ of roughly 0.4–0.7 (presence is the best case; pitch and quality are probably worse, though this is unmeasured), then a model's UMS against one annotator is bounded by that annotator's own noise. Very high attribute UMS such as Nogueira's 85–94% implies either easy cases (detection-dominated, as the confusion matrices show) or optimistic selection, not superhuman characterization.
- For the project, a defensible framing is: report results with CIs, treat pitch, shape and quality as noisy-label tasks, and do not claim a model "fails" when UMS sits near plausible human-agreement levels.

### Gaps
- No published inter-rater κ for murmur **pitch, quality, shape or timing** (pediatric or adult) was found in this search.
- The full-text κ values for Levine grade agreement (Keren 2005 baseline interrater κ) were not available; only the abstract was read.

## Q5. Calibration, per-attribute AUROC, threshold tuning

### Takeaway
Calibration and thresholds are handled only in the presence and grading papers, never for the attributes. McDonald shows a near-linear reliability diagram and tunes thresholds to the challenge metric. Elola uses ensemble uncertainty as a reject option. Nogueira reports no AUROC, calibration or thresholds. The challenge scorer defines macro one-vs-rest AUROC and AUPRC.

### Cited findings
- McDonald: the reliability diagram of murmur likelihood against observed murmur frequency is "approximately linear" (well calibrated). The murmur threshold C(M−N) > 0 was chosen because the weighted metric penalizes false negatives, and a higher threshold is suggested for specificity-oriented screening. The outcome classifier threshold is 0.4738, chosen to minimize challenge cost, with abnormal-class weight 1.8. Binary present-vs-absent AUROC is 0.947 on the 874 clean patients (Unknown removed), with sensitivity 92.7% and specificity 83.2% — [PMC11588198](https://pmc.ncbi.nlm.nih.gov/articles/PMC11588198/)
- Elola: no AUROC and no threshold tuning; argmax of averaged window probabilities. Instead, ensemble standard deviation is an uncertainty score, and rejecting the most uncertain fewer than 7% of patients gains about 2 UMS points (Fig. 6, performance vs fraction included) — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385v2)
- Nogueira: "calibration, threshold tuning, or operating-point analysis" is not reported, and AUROC is not reported — [arXiv 2611.03654](https://arxiv.org/html/2611.03654v1)
- Challenge scorer: macro AUROC and AUPRC (one-vs-rest per class, nanmean) are computed from submitted probabilities and sit alongside the thresholded metrics — [evaluation-2022 scorer](https://raw.githubusercontent.com/physionetchallenges/evaluation-2022/master/evaluate_model.py)

### Inferences
- Per-attribute macro AUROC and a reliability diagram or ECE per head would be new for CirCor attribute work, which so far reports only thresholded UMS. Elola's coverage-vs-UMS curve (selective prediction) is a ready-made, cited format for showing whether model confidence tracks correctness.
- Because UMS is a thresholded macro recall, any class-prior or threshold adjustment (for example, shifting argmax by log class priors) can move it substantially without changing the ranking ability measured by AUROC. Reporting both separates "can't rank" from "wrong threshold".

### Gaps
- No CirCor paper found reports per-attribute AUROC, calibration error or tuned thresholds for timing, shape, pitch or quality.
