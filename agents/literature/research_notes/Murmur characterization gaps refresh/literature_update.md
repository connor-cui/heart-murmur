# Murmur characterization gaps refresh: literature update and verification (to 17 Nov 2026)

How to read these notes: "opened" means I fetched the page myself on 17 Nov 2026. "Full text" means I read the body of the paper (for two PDFs, by extracting text locally from the downloaded file). "Abstract only" means I saw only an abstract or index record. Any line labelled as inference is my reasoning and has no source behind it. These notes add to `research_notes/Multi spot murmur characterization/` and leave that folder unchanged.

Novelty claims (a)–(d) referred to below:
- (a) cross-spot attention for attribute prediction
- (b) a supervised most-audible-location head compared against an attention readout
- (c) a presence→attribute hierarchy with masking
- (d) frozen pretrained encoders for attributes

## Q1. Papers from Aug–Nov 2026 that cite or extend Nogueira et al. (arXiv 2611.03654) or PAHNet (MICCAI 2026)

### Takeaway
I found no paper that cites either work. Both have zero indexed citations on Semantic Scholar. Two Aug–Nov 2026 journal papers on CirCor multitask learning (Zhang et al., MBEC, Sept 2026; Han et al., PESM, Oct 2026) overlap the project's design space. Neither is shown to cite Nogueira or PAHNet, and neither predicts more than one murmur attribute.

### Cited Findings
- **Citations of Nogueira 2611.03654.** The Semantic Scholar citations endpoint returned `{"offset": 0, "data": []}` again on 17 Nov 2026, so there are zero indexed citing papers. — [S2 API](https://api.semanticscholar.org/graph/v1/paper/arXiv:2611.03654/citations?fields=title,year,externalIds,publicationDate) (opened)
- **Citations of PAHNet.** The Semantic Scholar title match finds "Physiology-Aligned Hierarchical Network for Heart Murmur Detection" (2026, paperId bccf4b862065ac8363f8ca1209f4960315ca5e63) with **citationCount 0**. — [S2 match API](https://api.semanticscholar.org/graph/v1/paper/search/match?query=Physiology-Aligned%20Hierarchical%20Network%20for%20Heart%20Murmur%20Detection&fields=title,year,citationCount,citations.title,citations.publicationDate) (opened)
- **arXiv "murmur" search, newest first.**
  - Among papers submitted Jul–Nov 2026, the only heart-murmur papers are:
    - 2611.03654 (Nogueira, submitted 26 Aug 2026)
    - **2609.37161**, "The Vote Hides the Failure: Aggregation Choice and Noise Robustness in Heart Murmur Detection" (Ladislaus, Emmanuel, Buol; v1 29 Sep 2026, v2 7 Nov 2026)
    - 2608.12944, CardioState-JEPA, a shared ECG/PPG/PCG encoder
  - The rest of the hits are "murmurations" in number theory.
  - Source: [arXiv search](https://arxiv.org/search/?query=murmur&searchtype=all&order=-announced_date_first&size=50) (opened)
- **2609.37161 in detail.** It is a GlobalSouthAI @ NeurIPS 2026 workshop paper. It compares native aggregation rules with majority voting over window predictions under noise, for murmur *detection*. Its abstract mentions neither murmur attributes nor Nogueira. — [arXiv abs](https://arxiv.org/abs/2609.37161) (abstract only)
- **OpenReview.** A search for "heart murmur" turned up no 2026 murmur-characterization paper. The only 2026 murmur item was "A Low-Cost AI Stethoscope for Resource-Constrained Heart Murmur Screening" (MIRASOL 2026, created 2026-06-30), and I saw its title only. — [OpenReview API search](https://api2.openreview.net/notes/search?term=heart%20murmur&limit=50&source=forum) (opened; first 100k characters only)
- **Europe PMC (published Jun 2025 – Nov 2026)** returned three relevant new papers. — [Europe PMC search](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=(murmur%20AND%20(grading%20OR%20timing%20OR%20pitch%20OR%20quality%20OR%20characterization)%20AND%20(CirCor%20OR%20PCG))%20AND%20FIRST_PDATE:[2025-06-01%20TO%202026-11-17]&format=json&pageSize=60&resultType=lite&sort=P_PDATE_D%20desc) (opened)
  - **Han A, Tang H, Wang M, Long J, Zhao Q, Liang X, Chen Y, "A swin transformer with cross-task attention and gating for cardiac murmur detection and grading" (ST-CAG).** Phys Eng Sci Med, epub 29 Oct 2026, DOI 10.1007/s13246-026-01818-z, PMID 42965767, not open access.
    - Method: CWT input to a Swin Transformer, with spatial attention, cross-task attention between the detection and grading tasks, and "a gating mechanism for grading consistency".
    - Data: CirCor.
    - Results: detection accuracy 98.99%, macro-F1 94.28%; "three-class severity grading" accuracy 95.00%, macro-F1 94.07%, on an "independent test set".
    - The abstract mentions neither auscultation locations nor multiple recordings per patient. It describes sliding-window segmentation.
    - Source: [Europe PMC core record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:42742861%20OR%20EXT_ID:42965767&format=json&resultType=core) (abstract only; PubMed served a cookie wall)
  - **Zhang Y, Zhou Y, Li Y, Zhang Z, "Multi-feature fusion with bidirectional cross-modal attention for joint multi-task classification of heart sounds".** Med Biol Eng Comput 64(10):3947–3958, epub 15 Sep 2026, DOI 10.1007/s11517-026-03672-3, PMID 42742861, not open access. See Q2. — same [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:42742861%20OR%20EXT_ID:42965767&format=json&resultType=core) (abstract only)
  - **Kutlu H et al., "Cross-Dataset Generalization in Phonocardiogram Murmur Classification ..."** J Clin Med, 17 Oct 2026, PMC13706609. Presence only; see Q4. — [Europe PMC full text](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13706609/fullTextXML) (opened, first 100k characters)

### Inferences
- Nogueira was posted about 12 weeks ago and PAHNet was published in Sept 2026. Zero citations is consistent with indexing lag, so it does not show that no follow-up work exists. The search should be re-run before submission.
- ST-CAG matters for claim (c). A detection→grading link with a consistency gate is now published, though for grading only. Its 95% / 94% grading numbers on an "independent test set" with sliding-window segmentation look like segment- or recording-level evaluation that cannot be compared with patient-level UMS. That is inference from the abstract wording; I have not verified it.

### Gaps
- I did not attempt Google Scholar "cited by", because the earlier pass hit a bot check. Scopus and Web of Science need logins.
- I could not read the full text of ST-CAG (paywalled). Unknown: whether it cites Nogueira or Elola, its split level, its grade classes (absent/soft/loud is likely but not confirmed), and how it handles locations.
- I read only the first 100k characters of the OpenReview result set.

## Q2. Verification of six partly-seen papers, and impact on novelty claims (a)–(d)

### Takeaway
None of the six papers predicts several attributes with location-aware attention across four spots, and none uses a frozen general-audio encoder for attributes. Two papers narrow the novelty claims: Wu 2024 already uses patient-level attention pooling for one attribute, and the MBEC 2026 paper already uses label masking with uncertainty weighting for missing labels. So "attention pooling" and "label masking" are not new as techniques. What remains new is applying them location-aware across spots to five attributes, with presence→attribute masking.

### Cited Findings

**1. Xu et al. 2023, Health Inf Sci Syst 12(1):2 ("Cardiac murmur grading and risk analysis ... adaptable heterogeneous-modality multi-task learning")** — [PMC10692066](https://pmc.ncbi.nlm.nih.gov/articles/PMC10692066/) (full text opened)
- Tasks:
  - detection (present/absent/unknown)
  - Levine grading with classes **NAN, I/VI, II/VI, III/VI**, where NAN is scored as its own class (F1 93.36) rather than masked
  - binary organic-disease risk
- Cohort: CirCor. The authors "merge all the datasets after preprocessing" and then "randomly split the whole dataset into 60% and 20% and 20%". The paper never says the split is patient-level.
- Multi-spot handling:
  - Each location channel is encoded by a ResNet. For grading, channel features are stacked into a (c·h, w) matrix.
  - Average, max and min pooling were compared; average was best.
  - There is no attention across locations, and missing locations are not addressed.
- Grading is described in the dataset section as "a grading of the murmur in the diastolic period". This conflicts with the systolic framing elsewhere in the paper and is unexplained.
- Losses: tasks are combined "hierarchically" (HMT), with no explicit weighting or masking. Random masks are used only for interpretability.
- Numbers:
  - grading F1: NAN 93.36, I/VI 26.96, II/VI 26.25, III/VI 74.62, mean 55.30
  - detection: weighted accuracy 0.783, accuracy 0.884, F1 0.765, AUPRC 0.778, AUROC 0.882
  - risk: overall F1 0.64
- No pretrained encoder. Code availability is not stated.
- Effect on novelty: (a) no; (b) no; (c) only partial prior art, as a "hierarchical" detection+grading design without label masking, where NAN is a class; (d) no.

**2. Wu, Huang, Li, Zhao, Pan 2024, Appl. Sci. 14(15):6825 ("Heart Murmur Quality Detection Using Deep Neural Networks with Attention Mechanism")** — [PDF via Semantic Scholar](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf) (full text; I downloaded the PDF and extracted its text locally because MDPI returned 403)
- Task: systolic quality, harsh vs blowing. Musical was excluded as too rare (2.2%).
- Cohort selection, which is new information:
  - Starting point: public CirCor (942 patients, 3,163 recordings).
  - Only recordings at locations where a murmur was annotated as present were used: "the heart sounds in those auscultation locations where murmurs were present were studied only". This gave 174 patients and 604 recordings.
  - After dropping recordings without segmentation labels: **164 patients, 1,266 segments** (747 harsh, 519 blowing), each about 4.1 s and cut from the .tsv annotations.
- Model: log-Mel input to a 2D-CNN with SE channel attention and a Bi-GRU per segment. A "Feature Attention" module (max and average pooling, then two FC layers) then weights the features of **all N segments of a patient**, which are pooled across locations with no location identity.
- Split: patient-grouped 5-fold CV ("the separation of five folds was based on patients"). No pretrained encoder. I saw no code statement.
- Patient-level results (Table 6, mean ± SD over folds):

| Aggregation | Accuracy | Harsh recall | Harsh F1 | Blowing recall | Blowing F1 |
|---|---|---|---|---|---|
| Feature weighting (attention) | 73.6 ± 6.3 | 83.0 | 76.8 | 63.3 | 67.8 |
| Voting | 69.5 | — | — | — | — |
| Averaging | 68.1 | — | — | — | — |

- By my arithmetic from these recalls, macro recall (UMS) is about 73.2.
- Error analysis: accuracy was lower for early-systolic/decrescendo and for grade II/VI murmurs, and higher for high-pitch murmurs.
- Effect on novelty:
  - (a) partial prior art. Attention-weighted pooling over a patient's segments for one attribute exists already. But it is not spot-aware, and it selects recordings using the ground-truth "Murmur locations" field, which means oracle location information is used at test time.
  - (b), (c), (d): no.

**3. Florea, Jiang, Mesgarani, Jiang, arXiv 2501.13884 (Jan 2025), "Exploring Finetuned Audio-LLM on Heart Murmur Features"** — [arXiv HTML](https://arxiv.org/html/2501.13884) (full text opened)
- Data: "5,282 recordings ... across 1,568 patients". The class mix is quoted as 74/19/7 (absent/present/unknown).
- Split: "a 75/25% split" after stratifying by class. The paper never says whether the split is patient- or recording-level, how locations are used, or whether nan/absent counts as an answer class. Train/test sizes are not reported.
- Method:
  - Qwen2-Audio fine-tuned with LoRA on 11 multiple-choice tasks, with distractor answers padded to 6 options.
  - Optional SSAMBA segmentation.
  - Audio resampled to "16,000 kHz", a likely typo for 16 kHz.
- Results with segmentation (plain accuracy):

| Task | Accuracy |
|---|---|
| Systolic timing | 100 |
| Systolic shape | 100 |
| Systolic grading | **33.4** |
| Systolic pitch | 100 |
| Systolic quality | 100 |
| Diastolic shape | 42.7 |
| Murmur weighted accuracy | 75.6 (vs M2D+AST baseline 83.2) |

- The paper gives no explanation for the 100% results and no variance. The authors attribute the poor grading to the model's "limited understanding of Roman numerals".
- Effect on novelty:
  - (d) partial: a fine-tuned audio-LLM has been applied to attributes, but not a frozen general-audio encoder with probes or attention heads under patient-level UMS.
  - (a), (b), (c): no.

**4. Fakhry & Brery, arXiv 2604.16563 (17 Apr 2026), "Classification of systolic murmurs in heart sounds using multiresolution complex Gabor dictionary and vision transformer"** — [arXiv HTML v1](https://arxiv.org/html/2604.16563v1) (full text opened)
- Task: systolic **shape** only. The four classes are diamond, plateau, decrescendo and crescendo; timing classes are not used.
- Cohort: CirCor, **178 recordings / 4,337 segments**.
  - By site: AV 19, PV 61, MV 42, TV 56.
  - By class (recordings): diamond 31, plateau 111, decrescendo 34, **crescendo 2**.
  - The number of patients is not stated.
- Split: stratified 5-fold CV at the **segment level**, with no patient or recording grouping. Segments from the same recording can sit in both train and test.
- Model: complex-OMP Gabor-dictionary features fed to a ViT trained from scratch. No pretrained model.
- Results:
  - accuracy 95.96%, macro specificity 98.43, **macro F1 81.87**
  - per-class F1: diamond 93.4, plateau 96.9, decrescendo 77.3, crescendo 59.1
- Internal inconsistencies: the crescendo count is "22 recordings, 2727 segments" in the text but 2/27 in Table 1, and the strongest baseline is named inconsistently.
- Effect on novelty: none on (a)–(d). Processing is per recording with no multi-spot fusion.

**5. Zhang, Zhou, Li, Zhang, Med Biol Eng Comput 2026 (DOI 10.1007/s11517-026-03672-3)** — [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:42742861%20OR%20EXT_ID:42965767&format=json&resultType=core) (**abstract only**; Springer redirected to login and PubMed to a cookie wall)
- Tasks: murmur detection, clinical outcome, and signal-quality assessment.
- Data: CirCor plus a multi-source signal-quality dataset.
- Method:
  - raw waveform, MFCC and statistical features fused by bidirectional cross-modal attention
  - "task masking" and homoscedastic-uncertainty loss weighting, so the model can train on heterogeneous data with missing labels
- Results:
  - murmur weighted accuracy **0.766 ± 0.026**
  - screening cost 10490 ± 491
  - outcome cost 10553 ± 1134
  - signal quality macro-F1 0.845 ± 0.015
- The abstract does not mention murmur attributes or auscultation locations. The split is not stated.
- Effect on novelty:
  - (c) narrowed. Label masking with uncertainty weighting is published for heart-sound multitask learning, applied across datasets and tasks rather than within a presence→attribute hierarchy. The project should cite it as the source of the masking and weighting technique.
  - (a), (b), (d): no.

**6. Althaph & Challa, Sci. Rep. 15:37991 (30 Oct 2025), "Explainable attention-based deep learning for classification and interpretation of heart murmurs using phonocardiograms" (EHST)** — [Europe PMC full text PMC12575608](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12575608/fullTextXML) (full text opened; nature.com redirected to login)
- Datasets:
  - "HeartWave": 1,353 recordings in nine classes. It is called both "in-house" and public, so its provenance is unclear.
  - also CirCor, PhysioNet 2016, Pascal A/B and Shenzhen
- Task: disease and normal classification (e.g. AS, MR, PS, MS, AR, VSD, MVP, normal). It does **not** predict murmur timing, shape, grade, pitch or quality. Murmur results appear only as overlap/IoU on HeartWave and as rare-class F1 on Pascal.
- Attention: self-attention over time frames within a heartbeat segment, plus Grad-CAM and SHAP. Auscultation sites are not handled anywhere.
- Results:
  - CirCor: accuracy 94.1%, F1 92.6%, AUC 0.95, against a best baseline of 91.6 / 89.9 / 0.93. The CirCor label definition is not visible in the parts I read.
  - abstract headline: accuracy 96.7%, macro-F1 95.5%
- The split level (patient vs segment) is never stated. Data are available "from the corresponding author on reasonable request", and there is no code statement.
- Effect on novelty: none on (a)–(d).

**Additional new item: Han et al. 2026 ST-CAG (see Q1).** Abstract only. It covers detection plus three-class grading, with cross-task attention and a gate "for grading consistency". Effect on novelty: (c) narrowed. A detection→grading consistency mechanism is now published for one attribute. The abstract shows no location handling.

### Inferences
- Revised novelty status (inference from the findings above):

| Claim | Status | What it now rests on |
|---|---|---|
| (a) Cross-spot attention for attributes | Still open in the specific form: location-aware attention over the four spots, with spot identity, no oracle selection via the "Murmur locations" field, covering five attributes | Wu 2024 must be cited as prior attention pooling for quality |
| (b) Supervised most-audible head vs attention readout | Still open | PAHNet (weak readout only) remains the only prior work; nothing new in Aug–Nov 2026 |
| (c) Presence→attribute hierarchy with masking | The specific combination is still open. "Hierarchy" and "masking" separately are prior art | Xu 2023 (hierarchical detection+grading), Han 2026 (detection-grading gating), Zhang 2026 (task masking + uncertainty weighting) |
| (d) Frozen pretrained encoders for attributes | Still open; only a fine-tuned audio-LLM (Florea 2025) exists, and it was evaluated with plain accuracy | — |

- Wu 2024's oracle selection is a methodological point the project can make explicitly. A deployable model cannot know where the murmur was heard. If the project's attention model reaches similar quality performance on all four spots without oracle selection, that is a fair comparison point. The cohorts differ, though (164 vs about 118), so the numbers are not directly comparable.
- Every high-accuracy attribute result (Fakhry 95.96%, Florea 100%, ST-CAG 95%, EHST 94%) comes from segment-level or unstated splits, or from plain accuracy. The pattern supports the report's existing warning against treating these as benchmarks.

### Gaps
- Not read in full: MBEC 2026 (Zhang) and PESM 2026 (Han ST-CAG), both paywalled. Their split level, location handling and exact masking mechanics are unverified.
- Xu 2023 never states whether its random split is patient-level.
- Florea 2025 never states its split level or how it uses locations.
- EHST: I did not find where its CirCor label definition (presence vs outcome) is stated.

## Q3. Work analysing CirCor grade vs number of locations, or CirCor attribute label quality

### Takeaway
I found no paper that quantifies how CirCor grade relates to the number of recorded or murmur-positive locations. Elola et al. (JBHI 2023) is the only work found that builds the dependency into its method. It forces "soft" whenever not all locations are available, and it labels recordings "absent" at sites where the annotator did not hear the murmur.

### Cited Findings
- **Elola et al. ("Beyond Heart Murmur Detection: Automatic Murmur Grading from Phonocardiogram", arXiv 2209.13385; JBHI 2023).** Full text was extracted locally from the arXiv PDF. — [arXiv PDF](https://arxiv.org/pdf/2209.13385) (full text)
  - Label grouping: "Soft" is grades I–II, and "by convention, if not all the locations were available and murmurs were present, it was considered that the patient had soft murmurs." Grades above III "correspond to murmurs that are audible in the main four locations; but in our dataset all four locations are not always available (missing data). In these cases, the patient was labeled as soft."
  - Recording labels: each recording takes the patient label "except those recordings/locations where the annotator could not hear the murmurs. In that case, the labels were absent." In other words, Elola used the per-site murmur-location annotations, which Nogueira did not.
  - Decision rule (Algorithm 1): if all locations are available, take the most severe recording label; else if all recordings are absent, absent; otherwise **soft**, "in order to be consistent with the annotation criteria".
  - They analysed only systolic murmurs. The single diastolic-only patient was relabelled absent.
- **Dataset definitions, already in the earlier notes.** The definitions themselves tie grade to location coverage: I/VI means "not heard/present or not recorded in all auscultation locations", and missing locations default to I/VI. — [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/) (opened in the earlier pass)
- **Label-quality search.** A web search for analyses of CirCor grade versus location count or label noise returned only the dataset documentation and Elola. — [Elola arXiv](https://arxiv.org/pdf/2209.13385); [PhysioNet](https://physionet.org/content/circor-heart-sound/)
- **Wu 2024 on label structure.** Wu 2024 states that "all auscultation locations with murmurs in a single patient correspond to only one murmur quality", confirming that attributes are patient-level. — [Wu 2024 PDF](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf) (full text)

### Inferences
- In the four-spot cohort, "missing location" no longer applies. The definitions then imply that I/VI vs II/VI is decided mostly by whether the murmur was heard at all four sites, i.e. by the length of the "Murmur locations" list. This can be checked locally with a cross-tabulation of grade against the number of murmur locations. If the relationship is near-deterministic, grade I vs II is largely a spatial-spread label. A cross-spot attention model would have a structural advantage on it, and that should be reported as a finding rather than as "loudness" learning. Nogueira merges I and II into "soft", which hides most of this.
- Elola's use of site-level "absent" labels is a published precedent for not copying patient-level attributes onto spots where no murmur was heard. It strengthens the report's critique of Nogueira's per-spot labelling.

### Gaps
- No inter-rater study of CirCor attributes exists in what I found.
- No paper reports the grade × number-of-murmur-locations table. It has to come from the local audit.

## Q4. Public datasets with murmur ATTRIBUTE labels usable for external validation

### Takeaway
I found no public human dataset released in 2025–2026 with timing, shape, grade, pitch or quality labels. CirCor is still the only public human PCG set with all five attributes. BMD-HS, Yaseen, PhysioNet 2016 and ZCHSound carry disease or normal/abnormal labels only. HLS-CMDS has murmur-timing classes, but it was recorded from a manikin.

### Cited Findings
- **BMD-HS (BUET Multi-disease Heart Sound).**
  - Labels: multi-label AS, AR, MR, MS, multi-disease and normal, coded 0/1 in train.csv. **No murmur attributes.**
  - Recording: 8 positions per patient (recording_1–8, with sites not named on the page), about 20 s each at 4 kHz.
  - Size: 59 patients and 872 .wav files according to the repository README.
  - Licence: **CC BY-NC-ND 4.0**.
  - Journal paper: Ali et al., Comput Methods Programs Biomed Update 9:100237 (2026), DOI 10.1016/j.cmpbup.2026.100237.
  - Source: [GitHub sani002/BMD-HS-Dataset](https://github.com/sani002/BMD-HS-Dataset) (opened). The older mHealthBuet repository URL now returns 404 ([link](https://github.com/mHealthBuet/BMD-HS-Dataset), opened).
  - The arXiv preprint (2409.00724, 1 Sep 2024) reports 864 recordings in five classes, and its paper licence is CC BY-NC-SA 4.0. — [arXiv abs](https://arxiv.org/abs/2409.00724) (opened). The counts (864 vs 872) and the licences (paper vs data) differ between sources.
- **HLS-CMDS.**
  - Source of audio: a clinical **manikin**, recorded with a Littmann CORE.
  - Size: 535 recordings (50 heart, 50 lung, 145 mixed plus their sources), 15 s at 22,050 Hz.
  - Heart codes: NH, LDM, MSM, LSM, AF, S4, ESM, S3, T, AVB. UCI leaves them undefined.
  - Heart sites: Apex, RUSB, LUSB, LLSB, RC, LC.
  - No grade, pitch, quality or shape fields.
  - Licence CC BY 4.0; donated to UCI on 12 Aug 2025.
  - Source: [UCI dataset 1202](https://archive.ics.uci.edu/dataset/1202) (opened)
  - A search snippet expands the codes to Late Diastolic, Mid Systolic, Late Systolic and Early Systolic Murmur, and gives the paper as Torabi, Shirani, Reilly, IEEE Data Descriptions 2025, DOI 10.1109/IEEEDATA.2025.3566012. — [Mendeley listing](https://data.mendeley.com/datasets/8972jxbpmp/3) (snippet only; the fetch failed)
- **PhysioNet/CinC 2016 and Yaseen 2018.** PhysioNet 2016 has binary normal/abnormal labels on 3,240 mostly adult recordings with no patient IDs. Yaseen 2018 has five disease classes (normal, AS, MR, MS, MVP) on 1,000 recordings. Neither has murmur-attribute labels. — [Kutlu et al. 2026, J Clin Med (Europe PMC full text)](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13706609/fullTextXML) (opened)
  - The same benchmark used 753 CirCor patients / 2,531 recordings with record-level present/absent/unknown labels, and found no 2025–2026 attribute dataset. — same source
- **ZCHSound (Zhejiang University Children's Hospital).**
  - 1,259 participants (2020–2022), split into clean and noisy subsets.
  - Labels: normal vs pathological / CHD diagnosis. A random forest reached F1 90.3% on the clean subset.
  - Access: zchsound.ncrcch.org.cn. Published in IEEE TBME (DOI 10.1109/TBME.2023.3348800).
  - I found no murmur-attribute fields.
  - Source: [oa.mg record](https://oa.mg/work/10.1109/tbme.2023.3348800) (**search snippet only, not opened**). The bohrium page mislabels it as arXiv 2409.00724, which is actually the BMD-HS ID. — [bohrium](https://bohrium.dp.tech/paper/arxiv/2409.00724) (snippet)
- **New sites for presence/disease data only, not attributes.** These appeared in the Europe PMC search: StethAid (Still's murmur, IEEE TBME 2026) and HSBP-DB (PCG with blood pressure, Data Brief 2026). — [Europe PMC search](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=(murmur%20AND%20(grading%20OR%20timing%20OR%20pitch%20OR%20quality%20OR%20characterization)%20AND%20(CirCor%20OR%20PCG))%20AND%20FIRST_PDATE:[2025-06-01%20TO%202026-11-17]&format=json&pageSize=60&resultType=lite&sort=P_PDATE_D%20desc) (titles only)

### Inferences
- External validation of the attribute heads is not possible on any public dataset I found. The realistic options are:
  1. Internal repeated CV only, stated as a limitation.
  2. A weak, disease-proxy external check on BMD-HS: for example, whether predicted "harsh" or "diamond" is enriched in AS patients and "blowing/holosystolic" in MR. This would be exploratory, and it is limited by the NC-ND licence, by the unnamed sites, and by an adult population versus CirCor's paediatric one.
  3. A timing-only sanity check on HLS-CMDS (early/mid/late systolic). This is manikin audio at 22 kHz, so it shows face validity, not clinical validity.
- The CirCor hidden validation and test sets carry attributes in principle, but the earlier notes found no public release, and I found nothing new.

### Gaps
- I did not open the ZCHSound site or paper, so I could not confirm whether it holds murmur-grade fields. That should be checked on zchsound.ncrcch.org.cn before ruling it out completely.
- BMD-HS auscultation sites are not named on the README. Their mapping to AV/PV/TV/MV is unknown.
- I did not check Kaggle or figshare for re-annotated CirCor attribute releases. One figshare hit was HLS-CMDS itself.
