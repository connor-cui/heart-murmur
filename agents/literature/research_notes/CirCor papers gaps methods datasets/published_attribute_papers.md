# Published papers on CirCor murmur attributes and murmur location (as of 3 Dec 2026)

How to read these notes:
- **Read levels.** "Read this pass (3 Dec 2026)" means I fetched the source today. For PDFs, "full text" means I extracted the text locally. "Prior pass" means the fact comes from the project's own 17–18 Nov 2026 notes, which read that source. I re-cite the original source URL and did not re-read it today. Those notes are `Murmur characterization gaps refresh/literature_update.md` and `Murmur methodology overhaul options/attribute_prediction_comparators.md`. "Abstract only" is marked wherever it applies.
- **Inferences.** Lines marked as inference are my reasoning, with no source behind them.
- **Metrics.** UMS = patient-level unweighted mean of per-class recalls (macro recall).

---

## Q1. New papers since mid-November 2026, and older papers the 17 Nov list missed

### Takeaway
- **Nothing new since mid-November.** No new paper or preprint on CirCor murmur attributes, grading or murmur location appeared between 17 Nov and 3 Dec 2026. Nogueira 2611.03654 is still at v1 with zero indexed citations. The only new CirCor-adjacent record in Europe PMC (17 Nov 2026) is about congenital heart disease on ZCHSound.
- **Three older works the 17 Nov list missed:**
  1. A May 2025 Addis Ababa University MSc thesis that predicts all five attributes and publishes code.
  2. Rohr et al., CinC 2022, which trains on per-location murmur labels.
  3. H-LDM (BIBM 2025, arXiv Nov 2025), a generative model that conditions on CirCor metadata.
- The prior project notes also already hold Deep CardioSound (2022), Özcan (2024), Fernando (2024) and Rohr (PLOS DH 2024). They were missing from the brief's list.

### Cited Findings

**Searches for new work (run 3 Dec 2026)**
- **Semantic Scholar citations.** The citations endpoint for arXiv:2611.03654 returns `{"offset": 0, "data": []}`, so no citing papers are indexed. — [S2 API](https://api.semanticscholar.org/graph/v1/paper/arXiv:2611.03654/citations?fields=title,year,externalIds,publicationDate,venue) (read this pass)
  - The Semantic Scholar keyword search returned HTTP 429 (rate limited), so I could not run a citation sweep of the CirCor dataset paper. — [S2 search](https://api.semanticscholar.org/graph/v1/paper/search?query=CirCor%20murmur%20grading%20timing%20pitch%20quality&fields=title,year,publicationDate,venue,externalIds&limit=50) (failed)
- **Nogueira versions.** The arXiv abs page for 2611.03654 lists only v1 (26 Aug 2026, 192 KB). It shows no journal-ref and no comments field, so no venue is stated, and it links no code. — [arXiv abs](https://arxiv.org/abs/2611.03654) (read this pass)
- **Companion preprint.** arXiv 2608.21499, "Selection of Heart Sound Segments for Synchronous Classification of Multi-channel Heart Sounds" (Nogueira, Oliveira, Ferreira, Coimbra, Jorge), is v1 only (21 Aug 2026).
  - Abstract: 96.5% overall accuracy for the synchronous approach, a 9.1% gain over the best single-channel and asynchronous methods, p = 0.003 against random segment selection, 735 four-spot patients.
  - The abstract does not name the target label (attributes vs presence).
  - Source: [arXiv abs](https://arxiv.org/abs/2608.21499) (abstract only)
- **arXiv "murmur" search, newest first.** The heart-related hits are, in order: 2611.03654 (Nogueira); 2609.37161 (aggregation and noise, detection only, 29 Sep 2026); 2608.12944 (CardioState-JEPA, multimodal encoder); 2606.24885 (veterinary murmur detection); 2604.16563 (Fakhry); 2511.14312 (H-LDM); 2511.02140 (QuPCG, HLS-CMDS); 2511.00966 (edge-AI presence, CirCor); 2509.18424 (Scattering Transformer, detection); 2507.07058 (CNN vs BEATs, detection); 2506.01148 (codec + spectral fusion); 2501.13884 (Florea). **Nothing after 2611.03654 concerns murmur attributes.** — [arXiv search](https://arxiv.org/search/?query=murmur&searchtype=all&order=-announced_date_first&size=50) (read this pass; first 100k of ~110k characters)
- **Europe PMC (1 Oct – 3 Dec 2026).** The search covered CirCor / "PhysioNet 2022" / "pediatric phonocardiogram" + murmur + grading/timing/pitch/quality/shape/location. It returned 4 records. — [Europe PMC search](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=(CirCor%20OR%20%22PhysioNet%202022%22%20OR%20%22pediatric%20phonocardiogram%22)%20AND%20murmur%20AND%20(grading%20OR%20grade%20OR%20timing%20OR%20pitch%20OR%20quality%20OR%20shape%20OR%20characteri*%20OR%20location%20OR%20localization)%20AND%20FIRST_PDATE:[2026-10-01%20TO%202026-12-03]&format=json&pageSize=100&resultType=lite&sort=P_PDATE_D%20desc) (read this pass)
  1. Han et al. ST-CAG (29 Oct 2026), already known.
  2. Kutlu & Çolak, J Clin Med (17 Oct 2026), presence only, already known.
  3. Jindal et al., Med Sci (27 Oct 2026), a perspective on cardiac amyloidosis.
  4. **Khan K., "Congenital Heart Disease Diagnosis Using Minimax Guided Context Attention (MG-CAT) Transformer Framework"**, Diagnostics 16(22):3835, published **17 Nov 2026**, PMC13802437.
     - Its abstract names only the **ZCHSound** dataset and congenital heart disease diagnosis. It has no CirCor data, no murmur attributes and no locations. — [Europe PMC core record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:43088915&format=json&resultType=core) (abstract only; the full-text fetch timed out)
- **Web searches.** Searches for 2026 CirCor grading/timing/pitch work and for CinC 2025/2026 attribute papers surfaced only Nogueira, ST-CAG, Elola and the dataset papers. I found no CinC 2025 or CinC 2026 paper on murmur attributes. — [search result list incl. PubMed 42965767](https://pubmed.ncbi.nlm.nih.gov/42965767/); [arXiv 2611.03654](https://arxiv.org/pdf/2611.03654)

**Older works missing from the brief's list**
- **Teshager, H. M. (supervisor Asmare, M. H.), "Deep Learning-Based Murmur Detection and Murmur Characteristics Classification from Phonocardiogram"**, MSc thesis, Addis Ababa University, dated **20 May 2025**. It predicts all five attributes on public CirCor; details are in Q2. — [AAU ETD PDF](https://etd.aau.edu.et/bitstreams/8882b86b-1395-41de-9bc3-098e7cdcbeba/download) (full text, read this pass)
- **Rohr, Müller, Dill, Güney, Hoog Antink, "Two-Stage Multitask-Learner for PCG Murmur Location Detection"**, CinC 2022 (team Heart2Beat). It trains on per-location labels derived from the murmur-location annotations; details in Q2. — [CinC 2022 PDF](https://cinc.org/archives/2022/pdf/CinC2022-138.pdf) (full text, read this pass)
- **Xu, Li, Wang, "H-LDM: Hierarchical Latent Diffusion Models for Controllable and Interpretable PCG Synthesis from Clinical Metadata"**, arXiv 2511.14312 (v1 18 Nov 2025, v2 12 Feb 2026), accepted to IEEE BIBM 2025.
  - It generates CirCor PCGs under "17 distinct conditions", with a VAE latent split into rhythm, heart sounds and murmur.
  - Reported numbers: FAD 9.7, "92% attribute disentanglement", "87.1% clinical validity" by cardiologists, and +11.3% rare-disease classification accuracy from augmentation.
  - The abstract does not list which conditions are used (for example timing or shape), and no code link is given.
  - Source: [arXiv abs](https://arxiv.org/abs/2511.14312) (abstract only)
- **Already in the project's prior notes but missing from the brief's list:** Deep CardioSound (Guo et al., arXiv 2204.07420, Apr 2022); Özcan et al. (Health Inf Sci Syst, Aug 2024, pitch + grading); Fernando et al. (Biomed Phys Eng Express, Dec 2024, quality, abstract only); Rohr et al. (PLOS Digit Health 2024, MIL presence); Althaph & Challa (Sci Rep, 30 Oct 2025, disease classes not attributes). — [comparators notes sources: arXiv 2204.07420](https://arxiv.org/pdf/2204.07420); [PMC11344737](https://pmc.ncbi.nlm.nih.gov/articles/PMC11344737/); [PLOS DH Rohr](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000461) (prior pass)
- **Ordinal grading and explainability.** A search for ordinal or Levine-scale ML grading returned only Elola (JBHI 2023) for CirCor. I found no CirCor paper using an ordinal loss. — [PubMed 37163396](https://pubmed.ncbi.nlm.nih.gov/37163396/). The prior pass concluded the same: Elola, Nogueira, Xu, Özcan and ST-CAG all treat grade as nominal classes. — [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2) (prior pass)

### Inferences
- The set of papers on CirCor attribute prediction is small and stable. Counting peer-reviewed papers, preprints and one thesis, about 10 works predict at least one attribute:
  - Nogueira, Elola, Xu, Wu, Deep CardioSound, Özcan, Florea, Fakhry, ST-CAG, and the Teshager thesis
  - plus Fernando (quality, no number in the abstract)
- Only three works predict all five attributes: Nogueira, Deep CardioSound and the Teshager thesis. Florea also covers all five, as multiple-choice questions.
- The 17-day window since 17 Nov is short. Indexing lag could hide preprints, so this check should be re-run before any submission.

### Gaps
- Semantic Scholar search and CirCor citation sweeps were rate-limited (429). Google Scholar was not attempted.
- The CinC 2025 and 2026 programmes were not browsed directly on cinc.org. Only web search was used.
- The MG-CAT full text was not read, but the abstract makes it clearly off-topic.

---

## Q2. Paper-by-paper fact base: split, cohort, non-public data, location labels, metric, variance, code, and comparability with patient-level UMS

### Takeaway
- **Comparable to UMS:** only three works report patient-level, patient-grouped macro recall on attributes. Two of them include a Normal class.
  1. **Elola 2023**, grading: CV 86.3, hidden test 80.4.
  2. **Nogueira 2026**, all five: 85.56–93.81, but on a 735-patient cohort that includes non-public data, with model selection done on the reported folds.
  3. **Wu 2024**, quality: about 73.2 by arithmetic, 2-class, murmur-present patients only, with oracle location selection.
- **Not comparable:** every other number is plain or weighted accuracy, F1, a segment- or window-level or unstated split, or a murmur-present-only subset.
- **Location labels:** three works use the CirCor murmur-location labels as training supervision (Elola, Rohr 2022) or as an oracle input filter (Wu, Deep CardioSound). PAHNet uses them only for evaluation.

### Cited Findings

**1. Nogueira et al., "Towards Automatic Heart Murmur Characterization from Multi-spot Phonocardiograms", arXiv 2611.03654 (v1 26 Aug 2026)**
- What it does:
  - MFCC features from one representative 3 s S1-aligned segment per spot, selected with K-means.
  - Per-spot SVM/RF/XGB/DT/CNN models combined by max-severity late fusion.
  - Also a multi-input CNN and a multi-input multi-output CNN.
  - S1 onsets come from the CirCor .tsv annotations, so segmentation is manual.
- Cohort: 735 patients with all four spots, drawn from all 1,568 CirCor patients, so it **includes non-public challenge data**. Its 70 "loud" patients exceed the 46 III/VI patients in the public set.
- Evaluation: patient-level stratified 5-fold CV, run **once**. Model, MFCC count and spot mix were chosen on the same reported folds, with no nested CV. No Additional-ID grouping is mentioned.
- Metric: UMS.
- Results:
  - late fusion: grading 93.81, timing 86.52, shape 86.47, pitch 85.56, quality 86.97
  - multi-input CNN: 73.86–80.00
  - multi-output CNN: 72.59–79.40
- Grading per-class recalls: normal 99.84, soft 90.00, loud 90.00.
- Location labels: spots are labelled with patient-level attributes, and murmur locations are not used.
- Code: none; available "upon reasonable request".
- Sources: [arXiv HTML v1](https://arxiv.org/html/2611.03654v1) (prior pass, full text); [arXiv abs](https://arxiv.org/abs/2611.03654) (read this pass: v1 only, no code link)
- Comparability: same metric, different cohort. Its 85–94 cannot be compared directly with the project's 0.644 mean or with public-only results.

**2. Elola et al., "Beyond Heart Murmur Detection: Automatic Murmur Grading from Phonocardiogram", IEEE JBHI 2023 (arXiv 2209.13385, v1 Sep 2022; PubMed 37163396)**
- Method:
  - log-Mel on 3 s windows into an ensemble of 15 ResNets with SE attention
  - per-recording labels, then a patient rule: the most severe label if all locations are present, otherwise "soft"
- Cohort: Challenge training + validation, 1,007 patients (Unknown removed). Hidden test: 442 patients. This **includes non-public validation data**, and the test is the hidden set.
- Evaluation: patient-wise stratified 10-fold CV, with the hyperparameter grid search done on the same CV. Plus a single hidden-test run.
- Metrics: UMS and F1.
- Results:
  - CV: UMS 86.3, F1 81.6 (absent 90.7, soft 75.8, loud 92.3)
  - **hidden test: UMS 80.4, F1 75.8**
- Location labels: **used as training supervision**. A recording is labelled "absent" where the annotator did not hear the murmur.
- No segmentation. Systolic murmurs only. Code: none stated.
- Sources: [arXiv PDF](https://arxiv.org/pdf/2209.13385v2) (prior pass, full text); [PubMed](https://pubmed.ncbi.nlm.nih.gov/37163396/) (search result this pass)
- Comparability: the closest like-for-like grading comparator, a 3-class absent/soft/loud task scored with UMS. It has the only external hidden-test number in this literature.

**3. Xu et al., "Cardiac murmur grading and risk analysis … heterogeneous-modality multi-task learning", Health Inf Sci Syst 12:2 (Dec 2023)**
- Method: per-location ResNet channels with stacked features (average pooling was best). Tasks are grading (NAN/I/II/III), detection and risk.
- Split: a random 60/20/20 split of the merged data. **The split level is not stated.**
- Metric and results: per-class F1. Grading F1: NAN 93.36, I 26.96, II 26.25, III 74.62, mean 55.30.
- No CI, no pretrained encoder, code not stated.
- The paper calls grading "in the diastolic period", which is an unexplained inconsistency.
- Source: [PMC10692066](https://pmc.ncbi.nlm.nih.gov/articles/PMC10692066/) (prior pass, full text)
- Comparability: no. It uses F1, an unstated split and 4-class Levine grading.

**4. Wu et al., "Heart Murmur Quality Detection Using Deep Neural Networks with Attention Mechanism", Appl Sci 14:6825 (Aug 2024)**
- Task: systolic quality, harsh vs blowing. Musical was excluded.
- Cohort: 164 patients / 1,266 segments, using only recordings at annotated murmur locations. This is **oracle use of the murmur-location labels at test time**.
- Method: log-Mel into a CNN + SE + BiGRU, with attention pooling over all of a patient's segments and no spot identity.
- Evaluation: patient-grouped 5-fold CV.
- Results: accuracy 73.6 ± 6.3; harsh recall 83.0, blowing recall 63.3, which gives macro recall of about 73.2 (prior-pass arithmetic). Voting gave 69.5 and averaging 68.1.
- No code seen.
- Source: [Semantic Scholar PDF](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf) (prior pass, full text)
- Comparability: partly. It is patient-level macro recall, but 2-class, with no Normal class, on murmur-present patients only, with oracle locations.

**5. Guo, Davenport, Peng, "Deep CardioSound", arXiv 2204.07420 (Apr 2022)**
- Method: sequences of 10 annotated S1–systole beats into a DenseNet with multi-label heads.
- Cohort: 942 public patients, 178 of them murmur-present.
- Split: sliding-window samples (step 1) with a random 10% hold-out "of data" per position, so **overlapping samples fall in both train and test**.
- At patient level "only recordings of murmur presence are selected", which is **oracle use of location labels**.
- Metric: plain accuracy. Patient accuracy is about 96.8–97.0 for all attributes; sample F1 is about 0.99.
- No code.
- Source: [arXiv PDF](https://arxiv.org/pdf/2204.07420) (prior pass, full text)
- Comparability: no.

**6. Özcan et al., Health Inf Sci Syst (Aug 2024)**
- Tasks: pitch and grading. Method: OpenL3 fine-tuned on mel images (MATLAB).
- Cohort: 474 patients, with classes balanced to 259/278 images per class.
- Split: 3 s windows with 1.5 s overlap; "five-fold CV" alongside a stated 70/30 split. Patient grouping is not stated.
- Results (accuracy): pitch 92.26, grading 96.8.
- No code mentioned.
- Source: [PMC11344737](https://pmc.ncbi.nlm.nih.gov/articles/PMC11344737/) (prior pass, first 100k characters)
- Comparability: no.

**7. Florea, Jiang, Mesgarani, Jiang, "Exploring Finetuned Audio-LLM on Heart Murmur Features", arXiv 2501.13884 (23 Jan 2025)**
- Method: Qwen2-Audio fine-tuned with LoRA on 11 multiple-choice tasks.
- Split: a 75/25 stratified split of unstated level.
- Metric: plain accuracy. Systolic timing, shape, pitch and quality all score 100; grading 33.4; diastolic shape 42.7.
- No variance reported. Code not stated.
- Source: [arXiv HTML](https://arxiv.org/html/2501.13884) (prior pass, full text)
- Comparability: no.

**8. Fakhry & Brery, arXiv 2604.16563 (17 Apr 2026)**
- Task: systolic shape, 4 classes, with no Normal class.
- Method: complex-OMP Gabor dictionary features into a ViT trained from scratch.
- Cohort: 178 recordings / 4,337 segments.
- Split: **segment-level** stratified 5-fold CV.
- Results: accuracy 95.96, macro-F1 81.87.
- The class counts are inconsistent between the text and the tables.
- Source: [arXiv HTML v1](https://arxiv.org/html/2604.16563v1) (prior pass, full text)
- Comparability: no.

**9. Han et al., "A swin transformer with cross-task attention and gating for cardiac murmur detection and grading" (ST-CAG), Phys Eng Sci Med, epub 29 Oct 2026, DOI 10.1007/s13246-026-01818-z**
- Method: CWT input to a Swin Transformer with cross-task attention, a grading-consistency gate and sliding windows.
- Results on an "independent test set": grading accuracy 95.00, macro-F1 94.07.
- Split level, location handling and code are not stated in the abstract.
- **Abstract only.** Springer redirected to login again today. — [Europe PMC core](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:42742861%20OR%20EXT_ID:42965767&format=json&resultType=core) (prior pass); [Springer](https://link.springer.com/article/10.1007/s13246-026-01818-z) (login redirect, this pass)
- Comparability: not established.

**10. Zhang, Zhou, Li, Zhang, Med Biol Eng Comput 64(10):3947–3958, epub 15 Sep 2026, DOI 10.1007/s11517-026-03672-3**
- Tasks: presence, outcome and signal quality, with **no murmur attributes**.
- Method: bidirectional cross-modal attention, task masking, and homoscedastic-uncertainty loss weighting.
- Result: murmur weighted accuracy 0.766 ± 0.026.
- Split not stated. **Abstract only.**
- Source: [Europe PMC core](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:42742861%20OR%20EXT_ID:42965767&format=json&resultType=core) (prior pass)

**11. Lin et al., "Physiology-Aligned Hierarchical Network for Heart Murmur Detection" (PAHNet), MICCAI 2026** (full text, read this pass)
- Data: public training set only, "3,163 PCG recordings from 942 patients".
- Split: "5-fold cross-validation … folds are generated using a patient-level split". Results are mean ± SD over folds.
- Main task: presence (3-class).
  - Weighted accuracy 0.814 ± 0.034, accuracy 0.840 ± 0.022.
  - Macro precision 0.734, **macro recall 0.643 ± 0.036**, F1 0.672, AUC 0.880, AUPRC 0.713.
  - Baselines it reports: HearHeart weighted accuracy 0.903, CUED_Acoustics 0.878.
- Location labels: **used for evaluation only**. "An explicit site-level loss is omitted", and training uses patient-level labels plus a phase-constraint loss.
  - Murmur localization (single ablation table, no SD): accuracy 0.933, precision 0.802, recall 0.668, F1 0.721, AUC 0.855, hit rate 0.667.
  - Most-audible site: accuracy 0.849, precision 0.521, recall 0.472, F1 0.478, AUC 0.796.
- "Only one patient sample exhibits a diastolic heart murmur", so the phase task was reduced to systolic detection.
- No murmur attributes predicted. Code "N/A" per the prior pass.
- Source: [MICCAI 2026 PDF](https://papers.miccai.org/miccai-2026/paper/1443_paper.pdf) (text extracted locally this pass)
- Comparability: no attributes. Its presence macro recall of 0.643 is a 3-class presence UMS, not an attribute score.

**12. Rohr et al., "Two-Stage Multitask-Learner for PCG Murmur Location Detection", CinC 2022 (team Heart2Beat)** (full text, read this pass)
- Method: a pooling-based network (PANN) with recording location one-hot encoded as an input. It is inspired by multiple-instance learning.
- Location labels as **training targets**: "If murmur is present, the locations marked as hearable are labeled 'Present', the rest 'UNK'."
- Per-location accuracy on recordings of murmur-present patients (n = 2,803 high-quality recordings): AV 0.733, PV 0.754, TV 0.800, MV 0.756, total 0.761.
- Patient level:
  - 10-fold stratified CV: murmur weighted accuracy 0.715 (SD 0.077), AUROC 0.831
  - official hidden test: weighted accuracy 0.751, ranked 12th
- The extracted text does not state whether the folds are patient-grouped. No murmur attributes predicted.
- Source: [CinC 2022 PDF](https://cinc.org/archives/2022/pdf/CinC2022-138.pdf)
- Comparability: no (weighted accuracy, presence task).

**13. Teshager (MSc thesis, Addis Ababa University, 20 May 2025)** (full text, read this pass)
- Method: adapts HMS-Net, the PhysioNet 2022 winner, on 3 s crops of 2 kHz audio. Each attribute is trained and evaluated as a separate task.
- Cohort: murmur-present patients only, with rare classes dropped. Class counts:

| Attribute | Classes kept (counts) |
|---|---|
| Timing | early-systolic 59, holosystolic 101 |
| Pitch | high 42, medium 49, low 87 |
| Grade | I/VI 104, II/VI 28, III/VI 46 |
| Shape | plateau 111, decrescendo 34, diamond 31 |
| Quality | blowing 78, harsh 96 |

- Split: "80:20 train-test ratio using sklearn … train test split with a fixed random state = 42". It is a **single split, with test sets of 32–36 patients** per attribute.
- No CV, no CI, no Normal class.
- Metric: accuracy, plus a custom weighted accuracy with 3:2 minority weights, F1, AUROC and AUPRC.

| Attribute | Accuracy | F1 |
|---|---|---|
| Timing | 0.781 | 0.755 |
| Quality | 0.743 | 0.695 |
| Shape | 0.759 | 0.494 |
| Pitch | 0.815 | 0.568 |
| Grade | 0.815 | 0.578 |

- Presence: accuracy 0.931.
- **Code is public:** GitHub repos under Hafi96 (murmur-timing-classification, murmur-pitch-classification, murmur-grading-classification and others).
- Source: [AAU ETD PDF](https://etd.aau.edu.et/bitstreams/8882b86b-1395-41de-9bc3-098e7cdcbeba/download)
- Comparability: no.

**14. Teams and papers that are not about attributes (context only)**
- McDonald et al., PLOS DH 2024 (CUED): uses timing labels to define murmur segments, but scores presence only. — [PMC11588198](https://pmc.ncbi.nlm.nih.gov/articles/PMC11588198/) (prior pass)
- Kutlu & Çolak, J Clin Med, 17 Oct 2026: presence only. — [PMC13706609](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13706609/fullTextXML) (prior pass)
- Ladislaus et al., arXiv 2609.37161, 29 Sep 2026: aggregation and noise for detection. — [arXiv](https://arxiv.org/abs/2609.37161) (abstract, prior pass)

**Summary grid** ("n.s." = not stated). Rows are paper-level metadata; every value comes from the entries above.

| Paper (date) | Split level | Patients | Non-public data | Location labels used | Metric | Repeats / CI | Code | Comparable to UMS? |
|---|---|---|---|---|---|---|---|---|
| Nogueira (Aug 2026) | patient, 5-fold once | 735 | yes | no | UMS | fold mean only, no CI | on request | metric yes, cohort no |
| Elola (2023) | patient 10-fold + hidden test | 1,007 + 442 | yes (val/test) | training labels | UMS, F1 | single hidden-test run | none | yes (grading) |
| Xu (Dec 2023) | random 60/20/20, n.s. | n.s. (CirCor) | n.s. | no | F1 | none | n.s. | no |
| Wu (Aug 2024) | patient 5-fold | 164 | no | oracle filter | acc, recall | ±SD over folds | none seen | partly (2-class) |
| Deep CardioSound (Apr 2022) | sample-level, leaky | 178 present | no | oracle filter | acc / F1 | folds | none | no |
| Özcan (Aug 2024) | window-level, n.s. | 474 | no | no | acc | single run | none | no |
| Florea (Jan 2025) | 75/25, n.s. | n.s. | n.s. | n.s. | acc | none | n.s. | no |
| Fakhry (Apr 2026) | segment 5-fold | n.s. (178 rec.) | no | no | acc, F1 | folds | n.s. | no |
| ST-CAG (Oct 2026) | n.s. (abstract) | n.s. | n.s. | n.s. | acc, F1 | n.s. | n.s. | unknown |
| PAHNet (MICCAI 2026) | patient 5-fold | 942 | no | evaluation only | WA, macro P/R/F1 | ±SD | N/A | presence only |
| Rohr (CinC 2022) | 10-fold, grouping n.s. + hidden test | 942 + hidden | hidden test | training targets | WA | ±SD | n.s. | no |
| Teshager (May 2025) | single 80:20 | 160–178 present | no | no | acc, F1, WA | none | GitHub | no |

### Inferences
- The project's 598-child four-spot cohort is smaller than Nogueira's 735 because Nogueira includes non-public data. Among public-only attribute studies, it is the only one with every patient (including Normal) scored on all four attribute tasks plus grading at patient level.
- Several pairs of numbers look comparable but are not:
  - Teshager's grade accuracy of 0.815 is on murmur-present patients only, with I/II/III classes, so there is no Normal class to inflate or deflate it. The project's grading includes Normal (and so does Nogueira's), so the two do not line up.
  - Wu's ≈73.2 is 2-class quality with no Normal class. The project's quality UMS includes Normal.
- The only defensible external anchors for the project are:
  - grading: Elola hidden test 80.4 and CV 86.3
  - timing, shape, pitch and quality: no auditable public-cohort comparator exists apart from the project's own Nogueira reimplementation (prior notes: 0.46 mean)
- The project's annotation-only rule reaches grading UMS 0.886. That sits between Elola's CV (86.3) and Nogueira (93.81), which suggests published grading scores may largely reflect the spread-across-locations definition rather than loudness. Elola's patient rule even forces "soft" based on location availability.

### Gaps
- The Nogueira full text was not re-read this pass for a v2 or erratum, but the abs page shows only v1.
- ST-CAG's and Zhang's split level, location use and code remain unverified (paywalled).
- Whether Rohr 2022's folds are patient-grouped is not visible in the extracted text.
- Teshager's split unit: the class counts (695/179, 160, 178) match patient counts, so the 80:20 split is probably on patient rows. This is inference; the thesis does not say "patient-level".

---

## Q3. What each paper has that the project lacks, and what the project has that they lack

### Takeaway
- **What the literature has that the project lacks:**
  - fine-tuned or end-to-end deep networks: Elola ensemble, ST-CAG Swin, Florea LoRA, Özcan OpenL3
  - time–frequency or wavelet inputs: CWT in ST-CAG, Gabor in Fakhry
  - cross-task attention and gating (ST-CAG); uncertainty loss weighting with task masking (Zhang)
  - an external hidden test (Elola, Rohr)
  - weak per-location supervision (Rohr, Elola)
  - murmur localisation and most-audible-site outputs (PAHNet)
  - diastolic tasks (Florea only, and poorly)
  - generative augmentation (H-LDM)
  - public per-attribute code (Teshager)
- **What the project has that none of them have:**
  - pre-declared, git-timestamped test rules
  - nested CV
  - three fold partitions and a paired child-level bootstrap
  - child-level grouping that covers repeat participants
  - a public-only four-spot cohort with a Normal class in every attribute task
  - a fully automatic pipeline with a trained, cross-fitted segmenter
  - interpretable linear models
  - the grade-versus-spread analysis
  - no use of location labels as input

### Cited Findings

**Nogueira 2026**
- Has: representative-segment selection with a significance test (p = 0.003) — [arXiv 2608.21499](https://arxiv.org/abs/2608.21499); late fusion beating the multi-input CNN by 7–16 points — [arXiv 2611.03654](https://arxiv.org/abs/2611.03654).
- Lacks:
  - automatic segmentation (it uses .tsv S1 onsets)
  - nested selection
  - repeated partitions or CIs
  - public-only data
  - code
  - Source: [arXiv HTML v1](https://arxiv.org/html/2611.03654v1) (prior pass)

**Elola 2023**
- Has: an external hidden-test evaluation (80.4) and site-level "absent" labels. — [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2)
- Lacks: timing, shape, pitch and quality; nested CV (the grid search used the same CV); repeated partitions; segmentation (by design); code. — same source

**Xu 2023**
- Has: per-location channels and a risk task. — [PMC10692066](https://pmc.ncbi.nlm.nih.gov/articles/PMC10692066/)
- Lacks: a stated patient-level split, macro recall, variance and code. — same source

**Wu 2024**
- Has: attention pooling over a patient's segments. — [S2 PDF](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf)
- Lacks: a Normal class, spot identity, and a deployable (non-oracle) input set. — same source

**ST-CAG 2026**
- Has: CWT input, cross-task attention and a consistency gate. — [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:42742861%20OR%20EXT_ID:42965767&format=json&resultType=core) (abstract only)
- Its split level and patient aggregation are unknown.

**Zhang MBEC 2026**
- Has: task masking with homoscedastic-uncertainty weighting. — same Europe PMC record (abstract only)
- Lacks: attribute tasks.

**PAHNet 2026**
- Has: phase-, cycle- and site-hierarchical modelling; site-aware fusion with masking of missing sites; a phase-constraint loss; evaluated murmur-localisation and most-audible-site outputs; and fold SDs. — [MICCAI PDF](https://papers.miccai.org/miccai-2026/paper/1443_paper.pdf)
- Lacks: attributes, CIs beyond SD, and code.

**Rohr CinC 2022**
- Has: per-location weak labels, recording location as a model input, and a hidden-test score. — [CinC 2022 PDF](https://cinc.org/archives/2022/pdf/CinC2022-138.pdf)
- Lacks: attributes.

**Florea 2025**
- Has: a fine-tuned audio-LLM and diastolic tasks. — [arXiv 2501.13884](https://arxiv.org/html/2501.13884)
- Lacks: a stated split level, macro metrics and variance. — same

**Fakhry 2026**
- Has: a sparse Gabor time–frequency dictionary. — [arXiv 2604.16563v1](https://arxiv.org/html/2604.16563v1)
- Lacks: a patient or recording split and a Normal class. — same

**Özcan 2024**
- Has: a fine-tuned pretrained audio encoder (OpenL3) for pitch and grading. — [PMC11344737](https://pmc.ncbi.nlm.nih.gov/articles/PMC11344737/)
- Lacks: patient aggregation, a stated patient split and natural class balance. — same

**Teshager 2025**
- Has: all five attributes and public code. — [AAU PDF](https://etd.aau.edu.et/bitstreams/8882b86b-1395-41de-9bc3-098e7cdcbeba/download)
- Lacks: CV, a Normal class, rare classes and repeated splits. Its test sets are 32–36 patients. — same

**H-LDM 2025**
- Has: metadata-conditioned PCG synthesis for augmentation. — [arXiv 2511.14312](https://arxiv.org/abs/2511.14312) (abstract only)

**Where the project stands on location labels and segmentation**
- The project never uses murmur locations as input. In contrast:
  - Wu and Deep CardioSound use them as an oracle filter at test time — [S2 PDF](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf); [arXiv 2204.07420](https://arxiv.org/pdf/2204.07420)
  - Elola and Rohr use them as training labels — [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2); [CinC 2022 PDF](https://cinc.org/archives/2022/pdf/CinC2022-138.pdf)
- Elola avoids segmentation because segmenters fail on murmur recordings, and Nogueira and Deep CardioSound use the manual .tsv annotations. — [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2); [arXiv 2204.07420](https://arxiv.org/pdf/2204.07420)
  - None of the attribute papers reports a trained, cross-fitted segmenter in a fully automatic attribute pipeline. This is inference from the above. McDonald 2024 has a learned segmenter, but only for presence. — [PMC11588198](https://pmc.ncbi.nlm.nih.gov/articles/PMC11588198/)

### Inferences
- **Methodological novelty.** The project's strongest claims are about method, not architecture:
  - It would be the first CirCor attribute study with pre-registered rules, nested selection, repeated partitions and a paired bootstrap.
  - It would be the first with a fully automatic, segmenter-in-the-loop attribute pipeline evaluated at patient level on public data.
  - The finding that grade nearly equals spread count has no published counterpart. Elola uses the dependency in a rule but never quantifies it.
- **Gaps that cannot easily be closed:**
  - External hidden-test evaluation (Elola, Rohr) is out of reach because the hidden data are not public.
  - Diastolic attributes are nearly absent in the public data: PAHNet and Elola each report about one diastolic-only patient.
- **Techniques worth citing as untried alternatives, not as gaps that invalidate the project:**
  - wavelet or Gabor input
  - cross-task attention
  - uncertainty weighting
  - fine-tuning (the project's frozen AST and frozen CNN14 differ from fine-tuning)

### Gaps
- No paper reports interpretability of attribute predictions in the sense of feature weights tied to band × time bins. EHST (Althaph 2025) uses Grad-CAM and SHAP for disease classes, not attributes (prior pass). I found no attribute-explainability paper.
- I could not check whether ST-CAG uses grade-consistency rules related to location spread (paywalled).

---

## Q4. Limitations that recur across the literature

### Takeaway
Seven limitations recur:
1. Splits that are leaky or unstated (segment or window level, or random splits of unstated unit).
2. Plain or weighted accuracy on heavily imbalanced or artificially balanced classes.
3. Oracle or training-time use of the murmur-location field.
4. Use of non-public challenge data, which makes results irreproducible.
5. Model selection on the reported folds, with no CIs or repeated partitions.
6. A grade definition tied to how many locations the murmur is heard at, which is rarely acknowledged.
7. A single annotator with no inter-rater data, and almost no diastolic cases.

Only Elola reports an external test, and only Teshager (a thesis) releases code.

### Cited Findings
- **Leaky or unstated splits:**
  - Deep CardioSound: sliding-window samples with a random hold-out — [arXiv 2204.07420](https://arxiv.org/pdf/2204.07420)
  - Fakhry: segment-level CV — [arXiv 2604.16563v1](https://arxiv.org/html/2604.16563v1)
  - Özcan: overlapping windows with patient grouping not stated — [PMC11344737](https://pmc.ncbi.nlm.nih.gov/articles/PMC11344737/)
  - Florea: 75/25 split of unstated level — [arXiv 2501.13884](https://arxiv.org/html/2501.13884)
  - Xu: random 60/20/20 — [PMC10692066](https://pmc.ncbi.nlm.nih.gov/articles/PMC10692066/)
  - ST-CAG: not stated in the abstract — [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:42742861%20OR%20EXT_ID:42965767&format=json&resultType=core)
- **Repeat participants.** CirCor's "Additional ID" marks children who took part in both screening campaigns. Neither Elola's nor Deep CardioSound's full text mentions it, and Nogueira says only "patient-level". — [PhysioNet CirCor 1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/); [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1) (prior pass)
- **Accuracy instead of macro recall:**
  - Florea: 100 on four attributes and 33.4 on grading — [arXiv 2501.13884](https://arxiv.org/html/2501.13884)
  - Deep CardioSound: about 97 on every attribute — [arXiv 2204.07420](https://arxiv.org/pdf/2204.07420)
  - Teshager: accuracy plus a custom 3:2 weighted accuracy — [AAU PDF](https://etd.aau.edu.et/bitstreams/8882b86b-1395-41de-9bc3-098e7cdcbeba/download)
  - Özcan: balanced resampling before accuracy — [PMC11344737](https://pmc.ncbi.nlm.nih.gov/articles/PMC11344737/)
- **Oracle or label use of murmur locations:**
  - Wu and Deep CardioSound select recordings by annotated murmur location — [S2 PDF](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf); [arXiv 2204.07420](https://arxiv.org/pdf/2204.07420)
  - Rohr and Elola use them as training labels — [CinC 2022 PDF](https://cinc.org/archives/2022/pdf/CinC2022-138.pdf); [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2)
- **Non-public data:**
  - Nogueira's 735 four-spot patients and 70 loud patients exceed the public counts (598 and 46) — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1) (prior pass)
  - Elola uses Challenge validation data and the hidden test — [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2)
- **Selection on reported folds, and no CIs:**
  - Nogueira selects model, MFCC count and spots on the same folds it reports — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
  - Elola's grid search used the same 10-fold CV, and its CV-to-hidden-test drop was 86.3 to 80.4 — [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2)
  - Teshager uses a single random_state = 42 split with 32–36 test patients — [AAU PDF](https://etd.aau.edu.et/bitstreams/8882b86b-1395-41de-9bc3-098e7cdcbeba/download)
  - PAHNet and Wu report only fold SDs — [MICCAI PDF](https://papers.miccai.org/miccai-2026/paper/1443_paper.pdf); [S2 PDF](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf)
- **Grade definition:**
  - CirCor defines I/VI partly by not being heard at all locations — [PhysioNet CirCor 1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
  - Elola forces "soft" when locations are missing, "to be consistent with the annotation criteria" — [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2)
  - Teshager's own background section describes Grade I as "often heard only in one location" — [AAU PDF](https://etd.aau.edu.et/bitstreams/8882b86b-1395-41de-9bc3-098e7cdcbeba/download)
- **Diastolic scarcity:**
  - PAHNet: "only one patient sample exhibits a diastolic heart murmur" — [MICCAI PDF](https://papers.miccai.org/miccai-2026/paper/1443_paper.pdf)
  - Elola relabelled its single diastolic-only patient as absent — [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2)
- **Rare classes dropped:**
  - Teshager keeps only early-systolic and holosystolic timing, and drops crescendo and musical — [AAU PDF](https://etd.aau.edu.et/bitstreams/8882b86b-1395-41de-9bc3-098e7cdcbeba/download)
  - Wu drops musical (2.2%) — [S2 PDF](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf)
  - Fakhry's crescendo class has 2 recordings in its Table 1 — [arXiv 2604.16563v1](https://arxiv.org/html/2604.16563v1)
- **Pitch label reliability:** the CirCor dataset paper cautions that pitch is not easy to describe from auscultation and varies across stethoscopes. — [arXiv 2108.00813](https://arxiv.org/html/2108.00813v1) (search snippet this pass)
- **Code availability:**
  - "Upon reasonable request": Nogueira
  - "N/A": PAHNet
  - Not stated or none: Elola, Xu, Wu, Florea, Fakhry, ST-CAG
  - Public GitHub: Teshager
  - Sources: [arXiv 2611.03654](https://arxiv.org/abs/2611.03654); [MICCAI PDF](https://papers.miccai.org/miccai-2026/paper/1443_paper.pdf); [AAU PDF](https://etd.aau.edu.et/bitstreams/8882b86b-1395-41de-9bc3-098e7cdcbeba/download)

### Inferences
- The high-scoring papers (Deep CardioSound ≈97, Florea 100, Özcan 92–97, ST-CAG 95, Fakhry 96) share at least one of these problems: a segment- or window-level split, an unstated split, plain accuracy, or balanced resampling. The two papers with auditable patient-level macro recall on public or hidden data (Elola, Wu) land at 73–86.
- The project's limitations overlap with the literature on two points: a single annotator, and no external test. It differs on the rest. It could cite this pattern directly when explaining why its 0.644 is not "worse" than published 85–97% figures.

### Gaps
- No inter-rater reliability study for CirCor attribute labels was found in this or the prior pass.
- Whether ST-CAG reports patient-level results is unknown (paywalled).
