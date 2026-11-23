# Murmur-attribute prediction on CirCor: published comparators, methods, and evaluation quality (2022 to Nov 2026)

How to read these notes (written 18 Nov 2026):
- "Full text" means I or an earlier pass in this project read the body of the paper. "Abstract only" means only an abstract or index record was seen.
- Lines marked as inference are my reasoning and have no source behind them.
- Some findings are carried over from earlier project notes that were verified against full text on 17 Nov 2026. Those are cited to the original paper URL, with the local note path in brackets.
- Chance-level UMS (macro recall) is 1/K: 25 for 4-class timing, shape and pitch (with Normal), and 33.3 for 3-class grading and quality (with Normal). Our project's numbers (598-patient public four-spot cohort, child-grouped 5-fold CV, UMS with a Normal class) are: grading 0.80, pitch 0.68, quality 0.62, shape 0.53, timing 0.52. The Nogueira reimplementation averages 0.46 over timing, shape, pitch and quality.

## Q1. Which papers report per-attribute results on CirCor, and with which methods?

### Takeaway
I found 11 works that report CirCor murmur-attribute results, plus 3 adjacent ones that do presence or location only. Only three use a patient-level split that is stated and auditable, with a balanced metric:
- Nogueira 2026: five attributes, but a non-public 735-patient cohort.
- Elola 2023: grading only, with a hidden-test result.
- Wu 2024: quality only, using oracle murmur locations.

Every number above about 90% outside Nogueira and Elola comes from window- or segment-level splits, unclear splits, plain accuracy, or balanced resampling. None of those numbers can be compared with our numbers.

### Cited Findings

**Comparison table.** Numbers are as reported. "UMS" means macro recall. Rows marked ⚠ are not comparable with patient-level UMS on the public four-spot cohort.

| # | Paper (date, venue) | Attributes | Features / model | Aggregation across spots | Segmentation use | Cohort | Split protocol | Metric | Per-attribute numbers | Code / licence |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Nogueira et al., arXiv 2611.03654 (v1 26 Aug 2026) | timing, shape, pitch, grading, quality (each with "normal") | MFCC (2–6 coeffs × 300 frames) from one representative 3 s S1-aligned segment per spot (K-means selection); SVM/RF/XGB/DT/CNN per spot; also a multi-input CNN and a multi-input multi-output CNN | Late fusion by a max-severity rule over per-spot predictions; spots labelled with patient-level attributes | S1 onsets from the CirCor .tsv annotations (companion paper) | 735 patients with all 4 spots, drawn from all 1,568 CirCor patients, so it includes non-public Challenge validation/test data | Patient-level stratified 5-fold CV, run once; model, MFCC count and spot mix chosen on the same reported folds; no Additional-ID grouping mentioned | UMS | Late fusion: grading 93.81, timing 86.52, shape 86.47, pitch 85.56, quality 86.97. Multi-input CNN 73.86–80.00. Multi-output CNN 72.59–79.40 | No repo; segment selection and CNN code "upon reasonable request" |
| 2 | Elola et al., IEEE JBHI 2023 (arXiv 2209.13385, v1 Sep 2022) | grading (absent/soft/loud) | Log-Mel on 3 s non-overlapping windows; ensemble of 15 ResNets with separable convs and SE channel attention | Per-recording labels, then a rule-based patient grade: most severe if all locations are present, otherwise "soft" | None (argued against) | Challenge training + validation: 1,007 patients / 3,456 recordings (Unknown removed); hidden test 442 patients / 1,538 recordings | Patient-wise stratified 10-fold CV, with hyperparameters grid-searched by 10-fold CV on the same training set; plus a single run on the hidden test | UMS, F1 | CV: UMS 86.3, F1 81.6 (absent 90.7, soft 75.8, loud 92.3). Hidden test: UMS 80.4, F1 75.8 | None stated |
| 3 | Xu et al., Health Inf Sci Syst 12:2 (Dec 2023) | grading (NAN, I/VI, II/VI, III/VI) + detection + risk | Per-location ResNet channels; heterogeneous-modality multi-task learning (HMT) | Stacked channel features; average pooling beat max and min | Not used for grading | CirCor (public), merged | Random 60/20/20; patient-level not stated | F1 per class | Grading F1: NAN 93.36, I 26.96, II 26.25, III 74.62, mean 55.30 | Not stated |
| 4 | Wu et al., Appl. Sci. 14:6825 (Aug 2024) | quality (harsh vs blowing; no Normal class) | Log-Mel; 2D-CNN with SE and Bi-GRU per ~4.1 s segment; "feature attention" across all of a patient's segments | Attention pooling over segments pooled across locations, without spot identity | Segments cut from the .tsv annotations | 164 murmur-present patients / 1,266 segments; only recordings at annotated "murmur locations" (oracle) | Patient-grouped 5-fold CV | Accuracy, per-class recall/F1 | Acc 73.6 ± 6.3; harsh recall 83.0, blowing recall 63.3 (≈73.2 UMS, my arithmetic); voting 69.5, averaging 68.1 | None seen |
| 5 ⚠ | Guo, Davenport, Peng, "Deep CardioSound", arXiv 2204.07420 (Apr 2022) | timing, pitch, quality, shape, grading (with Normal) | Sequences of 10 annotated S1–systole segments → DenseNet encoder, multi-label heads; one model per position, plus one position-independent model | Patient label = mode of window predictions; at patient level "only recordings of murmur presence are selected" (oracle) | Uses .tsv S1/systole segments; diastole discarded | 942 public patients; 178 murmur-present after excluding 68 Unknown and 1 diastolic-only | "Randomly held out 10% of data (TD) from each body position" plus 10-fold CV on samples built by a step-1 sliding window, so overlapping samples from the same recording fall in train and test | Sample-level F1; patient-level plain accuracy | Sample F1 ≈0.99. Patient accuracy: timing 96.96, pitch 96.89, quality 96.84, shape 96.82, grading 96.84 | None found |
| 6 ⚠ | Özcan et al., Health Inf Sci Syst (Aug 2024) | pitch (healthy/low/med/high), grading (healthy/soft/loud) | Mel spectrogram → OpenL3 fine-tuned, softmax head (MATLAB) | None; each window/image is classified independently | None | 474 patients (Unknown excluded); classes balanced to 259 (pitch) and 278 (grading) images per class | "Five-fold CV" with a stated 70/30 split; 3 s windows with 1.5 s overlap; patient grouping not stated | Accuracy; per-class values from a single run | Pitch acc 92.26 (recalls: high 96.2, med 94.9, low 85.9, healthy 98.7). Grading acc 96.8 (loud 98.8, soft 95.2, healthy 97.6). YAMNet 54.1, VGGish 45.7 on pitch | None mentioned |
| 7 ⚠ | Florea et al., arXiv 2501.13884 (Jan 2025) | 11 tasks incl. systolic and diastolic timing, shape, grading, pitch, quality | Qwen2-Audio fine-tuned with LoRA as multiple choice; optional SSAMBA segmentation | Not stated | SSAMBA (optional) | States "5,282 recordings … 1,568 patients" (full-dataset totals) | 75/25 stratified split; level not stated | Plain accuracy | With segmentation: systolic timing 100, shape 100, grading 33.4, pitch 100, quality 100; diastolic shape 42.7 | Not stated |
| 8 ⚠ | Fakhry & Brery, arXiv 2604.16563 (Apr 2026) | systolic shape (diamond/plateau/decrescendo/crescendo; no Normal class) | Multiresolution complex Gabor dictionary (OMP) → ViT from scratch | None (per recording) | Segments | 178 recordings / 4,337 segments; patients not stated | Stratified 5-fold CV at segment level | Acc, macro-F1 | Acc 95.96, macro-F1 81.87 (diamond 93.4, plateau 96.9, decrescendo 77.3, crescendo 59.1) | Not stated |
| 9 ⚠ | Han et al., "ST-CAG", Phys Eng Sci Med (epub 29 Oct 2026) | detection + 3-class grading | CWT → Swin Transformer with spatial attention, cross-task attention, and a gating module for grading consistency | Not stated in abstract | Sliding-window segmentation | CirCor | "Independent test set"; level not stated | Acc, macro-F1 | Grading acc 95.00, macro-F1 94.07; detection acc 98.99, macro-F1 94.28 | Paywalled; not stated |
| 10 ⚠ | Fernando et al., Biomed Phys Eng Express (Dec 2024) | quality (plus presence and outcome) | Wav2Vec encoder + AdaBoost abstain classifier for quality; AST/1D-CNN for outcome | Not stated | Not stated | PhysioNet 2022 | Not stated | Validation accuracy | Presence 81.08, outcome 68.23; **no quality number in the abstract** | Paywalled |
| 11 | PAHNet / PHANet, Lin et al., MICCAI 2026 | presence + most-audible site (readout) + murmur localisation | Phase/cycle/site hierarchy; site-aware prediction fusion with masking of missing sites | Weighted sum of site logits, with weights σ(FC) | Cycle/phase level | CirCor | Not re-verified here | Acc/F1/AUC | Most-audible site: Acc 0.849, P 0.521, R 0.472, F1 0.478, AUC 0.796; murmur localisation F1 0.721 | Code "N/A" |

**Adjacent works with no attribute numbers.** These are excluded from the table.
- Zhang et al., Med Biol Eng Comput 64(10) (Sep 2026): task masking plus uncertainty weighting for presence, outcome and signal quality. Abstract only.
- Rohr et al., PLOS Digit Health 2024: MIL weak-label temporal localisation, presence/outcome, hidden-test weighted accuracy 0.714.
- McDonald et al. (CUED), PLOS Digit Health 2024: uses clinician timing labels to define murmur segments for an RNN+HSMM, but scores presence only.
- Kutlu et al., J Clin Med 2026: presence only.
- Althaph & Challa, Sci Rep 2025: disease classes, not attributes.

**Sources for the table and the adjacent list:**
- Nogueira row: [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1) (full text; local `Multi spot murmur characterization/nogueira_2026_extraction.md`)
- Elola row: [arXiv 2209.13385v2 PDF](https://arxiv.org/pdf/2209.13385v2) (full text extracted 18 Nov 2026: Sec. III cohort, Sec. IV-C/D/G protocol, Sec. V results, Discussion B–C)
- Xu row: [PMC10692066](https://pmc.ncbi.nlm.nih.gov/articles/PMC10692066/) (full text)
- Wu row: [Semantic Scholar PDF](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf) (full text)
- Deep CardioSound row: [arXiv 2204.07420 PDF](https://arxiv.org/pdf/2204.07420) (full text extracted 18 Nov 2026: Data section, Tables 2–3 and 6–8)
- Özcan row: [PMC11344737](https://pmc.ncbi.nlm.nih.gov/articles/PMC11344737/) (full text, first 100k characters)
- Florea row: [arXiv 2501.13884](https://arxiv.org/html/2501.13884) (full text)
- Fakhry row: [arXiv 2604.16563v1](https://arxiv.org/html/2604.16563v1) (full text)
- ST-CAG and Zhang: [Europe PMC core record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:42742861%20OR%20EXT_ID:42965767&format=json&resultType=core) (abstract only)
- Fernando row, plus the Rohr and Özcan abstracts: [Europe PMC core records](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:39637440%20OR%20EXT_ID:40292817%20OR%20EXT_ID:38502666%20OR%20EXT_ID:39188905%20OR%20EXT_ID:41095690&format=json&resultType=core) (abstract only); [bohrium listing](https://www.bohrium.com/paper-details/machine-learning-based-heart-murmur-detection-and-classification/1074559971946922018-39988)
- PAHNet row: [MICCAI 2026 PDF](https://papers.miccai.org/miccai-2026/paper/1443_paper.pdf) (full text, earlier pass; local `phanet_and_citing_check.md`)
- Rohr: [PLOS Digit Health](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000461)

**Literature sweep.**
- A Europe PMC query (CirCor/PhysioNet 2022 + murmur + grading/timing/pitch/quality/shape/characterisation, 2022 – 18 Nov 2026) returned 37 records. Of these, only Xu, Elola, Özcan, Fernando and ST-CAG carry attribute tasks. — [Europe PMC search](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=(CirCor%20OR%20%22PhysioNet%202022%22%20OR%20%22Challenge%202022%22)%20AND%20murmur%20AND%20(grading%20OR%20grade%20OR%20timing%20OR%20pitch%20OR%20%22murmur%20quality%22%20OR%20shape%20OR%20characteri*)%20AND%20FIRST_PDATE:[2022-01-01%20TO%202026-11-18]&format=json&pageSize=100&resultType=lite&sort=P_PDATE_D%20desc)
- Web searches for CinC 2023–2025, Sensors, CIBM, BSPC and JBHI attribute papers found nothing further.
- The ICASSP 2025 CirCor repository (rsarka34) is presence classification only. — [GitHub](https://github.com/rsarka34/CirCor-HS-classification-ICASSP2025)
- Nogueira's grading per-class recalls are normal 99.84, soft 90.00, loud 90.00 (search snippet of the HTML, consistent with UMS 93.81). — [arXiv 2611.03654 HTML](https://arxiv.org/html/2611.03654)

### Inferences
- The only like-for-like external comparator for our grading 0.80 is Elola's **hidden-test** UMS of 80.4. It uses a 3-class absent/soft/loud task on a bigger, all-location cohort, so it is close in spirit but not identical. Elola's CV-to-test drop was about 6 points (86.3 → 80.4). That drop is a useful calibration of the optimism in CV numbers that were tuned on the same folds.
- For timing, shape and pitch, no auditable public-cohort comparator exists apart from our own Nogueira reimplementation (0.46 mean). Nogueira's 85.6–87.0 rest on a non-public cohort with more murmur patients and selection on the test folds.
- For quality, Wu's ≈73 UMS is binary (no Normal class) and uses oracle locations, so it is not directly comparable with our 3-class 0.62.

### Gaps
- Not read in full (paywalled): ST-CAG, Zhang (MBEC 2026), Fernando 2024. Their split level, location handling and quality numbers are unknown.
- Florea's handling of locations and split level is not stated in the paper.
- I did not do a per-paper GitHub search beyond the papers' own statements, and Google Scholar was not used (bot checks in earlier passes). CinC 2023–2025 proceedings were checked only via web search, not by browsing the cinc.org archive index, so a CinC attribute paper could have been missed.
- I did not re-check the PAHNet split protocol in this pass.

## Q2. Do any use cycle segmentation, beat-level features, fine-tuned deep encoders, multi-task learning, or ordinal grading, and what gains over their own baselines do they report?

### Takeaway
The largest within-paper gains come from patient-level aggregation choices: Elola's decision rule and Nogueira's late fusion of per-spot models. Gains from attention pooling, segment selection and SE attention are smaller. Fine-tuned large encoders have no credible evidence behind them on attributes, multi-task learning hurts in the one fair test (Nogueira), and nobody uses ordinal losses for grading.

### Cited Findings
- **Cycle segmentation and beat-level input.**
  - Nogueira uses 3 s windows starting at annotated S1 onsets, keeping one representative segment per spot chosen by K-means. The companion paper reports a significant gain over random segment selection (p = 0.003). — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1); [arXiv 2608.21499](https://arxiv.org/html/2608.21499)
  - Deep CardioSound feeds sequences of 10 annotated S1-to-systole-end beats and discards diastole. It has no no-segmentation baseline. — [arXiv 2204.07420](https://arxiv.org/pdf/2204.07420)
  - Wu cuts its ~4.1 s segments from the .tsv annotations. — [Wu 2024](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf)
  - Florea reports results "with segmentation" using SSAMBA. — [arXiv 2501.13884](https://arxiv.org/html/2501.13884)
  - Elola deliberately uses **no** segmentation, arguing that segmentation fails on noisy, murmur-laden PCGs and that its errors propagate. — [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2)
- **Aggregation across recordings and spots.**
  - Elola: the patient-level rule gives UMS 86.3 vs 79.6 at recording level, a gain of 6.7 points in CV. — [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2)
  - Nogueira: per-spot late fusion beats the multi-input CNN by 7–16 UMS points and the multi-output CNN by 6–21 points. — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
  - Wu: attention-weighted pooling over a patient's segments scores accuracy 73.6, against 69.5 for voting and 68.1 for averaging. — [Wu 2024](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf)
  - Xu: average pooling of location channels beat max and min. — [PMC10692066](https://pmc.ncbi.nlm.nih.gov/articles/PMC10692066/)
  - Deep CardioSound: position-specific models beat a single position-independent model by only 0.4 points of patient-level accuracy. — [arXiv 2204.07420](https://arxiv.org/pdf/2204.07420)
- **Architecture details (Elola).**
  - Separable convolutions (≈33k parameters) gave UMS 86.3, against 82.7 with regular convolutions (≈312k). Soft-class sensitivity fell from 75.8 to 60.8 with regular convolutions.
  - Removing SE blocks cost about 1 point (UMS 85.3).
  - 1D-CNN, VGG-like and hand-crafted-feature alternatives were all "inferior".
  - Source: [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2)
- **Pretrained or fine-tuned encoders.**
  - Özcan: fine-tuned OpenL3 reached 92.3% pitch accuracy, against YAMNet 54.1 and VGGish 45.7, on window-level balanced data. — [PMC11344737](https://pmc.ncbi.nlm.nih.gov/articles/PMC11344737/)
  - Florea: Qwen2-Audio with LoRA. Its murmur weighted accuracy of 75.6 is *below* the M2D+AST baseline at 83.2. — [arXiv 2501.13884](https://arxiv.org/html/2501.13884)
  - Fernando: wav2vec + AdaBoost for quality, with no number reported. — [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:39637440&format=json&resultType=core)
  - Nogueira, Elola, Wu and Xu all train from scratch.
- **Multi-task learning.**
  - Nogueira: the multi-output CNN (equal task losses) is the weakest of its three strategies. — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
  - Xu: hierarchical detection+grading, with no single-task ablation that I recorded. — [PMC10692066](https://pmc.ncbi.nlm.nih.gov/articles/PMC10692066/)
  - ST-CAG: cross-task attention plus a consistency gate. Its gain over baselines is not visible in the abstract. — [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:42742861%20OR%20EXT_ID:42965767&format=json&resultType=core)
  - Deep CardioSound: joint multi-label heads, with no single-task baseline. — [arXiv 2204.07420](https://arxiv.org/pdf/2204.07420)
- **Ordinal grading.** I found no CirCor paper using an ordinal loss or ordinal metric for grading. Elola, Nogueira, Xu, Özcan and ST-CAG all treat grade as nominal classes. Elola's patient rule is "most severe recording label" plus an all-locations constraint, which is an ordinal *aggregation*, not an ordinal *loss*. — [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2); [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- **Class imbalance.**
  - Elola under-samples the absent class and over-samples soft and loud during training. — [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2)
  - Nogueira reports that naive minority oversampling hurt performance. — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)

### Inferences
- Ingredients that seem to drive the credible best results, all inference:
  1. A patient-level decision rule that uses CirCor's label semantics. Grade I/VI is defined by spread across locations, and both Elola's rule and Nogueira's max-severity fusion exploit this.
  2. Small, regularised models trained on short windows or beats, rather than large networks.
  3. Choosing or weighting informative segments or recordings (Nogueira's representative segment, Wu's attention).
  4. A dominant Normal class with near-perfect recall, which lifts any UMS that includes it. For example, Nogueira's normal recall of 99.84 is one third of the grading UMS.
- Our 0.80 on grading sits between Elola's CV and hidden-test numbers, so grading looks competitive. Timing (0.52) and shape (0.53) are the weakest attributes relative to chance (25). That matches the literature: no credible published method shows strong timing or shape results except Nogueira, whose figures cannot be reproduced.
- What is plausibly worth importing: beat- or S1-aligned windows for timing and shape (timing is defined relative to S1/S2), a max-severity or all-spot rule for grading, and segment or attention selection. Fine-tuned big encoders and LLMs are both unproven and expensive to fine-tune on a CPU with 5.8 GB of RAM.

### Gaps
- No paper reports a clean segmentation-vs-no-segmentation ablation for attributes.
- No ordinal-grading work was found on CirCor, so its likely gain is unknown.
- ST-CAG's gains over its own baselines are unknown because the paper is paywalled.

## Q3. What evaluation pitfalls appear in this literature, and which reported numbers are likely inflated?

### Takeaway
Almost every headline number above 90% is inflated by one or more of these: window- or segment-level splits with overlapping windows, random splits of unclear level, oracle selection of murmur-positive recordings, class-balanced resampling of the test data, plain accuracy dominated by the Normal class, or model selection on the reported folds. I saw no paper that groups CirCor's repeat-campaign children by "Additional ID".

### Cited Findings
- **Repeat-child leakage.** CirCor defines "Additional ID" as "the second record identifier for subjects that participated to both screening campaigns". — [PhysioNet CirCor 1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/). Neither Elola's nor Deep CardioSound's full text mentions Additional ID or campaign-linked subjects (text search of both extracted texts, 18 Nov 2026). Nogueira says only "patient-level" CV. — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- **Window- or segment-level splits.**
  - Deep CardioSound builds samples with a step-1 sliding window over beat sequences, then randomly holds out 10% "of data" per body position. Sample-level F1 is 0.99. — [arXiv 2204.07420](https://arxiv.org/pdf/2204.07420)
  - Özcan uses 3 s windows with 1.5 s overlap, and its patient grouping is not stated. — [PMC11344737](https://pmc.ncbi.nlm.nih.gov/articles/PMC11344737/)
  - Fakhry uses stratified 5-fold CV at segment level. — [arXiv 2604.16563v1](https://arxiv.org/html/2604.16563v1)
  - ST-CAG uses sliding-window segmentation with an "independent test set" of unstated level. — [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:42742861%20OR%20EXT_ID:42965767&format=json&resultType=core)
  - Xu uses a random 60/20/20 split, never stated to be patient-level. — [PMC10692066](https://pmc.ncbi.nlm.nih.gov/articles/PMC10692066/)
  - Florea uses a 75/25 split of unstated level. — [arXiv 2501.13884](https://arxiv.org/html/2501.13884)
- **Oracle location use.**
  - Wu keeps only recordings at annotated murmur locations. — [Wu 2024](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf)
  - Deep CardioSound's patient-level evaluation says "Only recordings of murmur presence are selected". — [arXiv 2204.07420](https://arxiv.org/pdf/2204.07420)
- **Metric choice.**
  - Deep CardioSound reports patient-level plain accuracy of ≈96.8–97.0 for every attribute, nearly constant across folds (96.75–97.22). — [arXiv 2204.07420](https://arxiv.org/pdf/2204.07420)
  - Florea reports plain accuracy of 100 on four systolic attributes but 33.4 on grading. — [arXiv 2501.13884](https://arxiv.org/html/2501.13884)
  - Özcan reports accuracy on test classes balanced to 259 or 278 images, with per-class tables from a single run. — [PMC11344737](https://pmc.ncbi.nlm.nih.gov/articles/PMC11344737/)
  - Xu reports per-class F1 only. — [PMC10692066](https://pmc.ncbi.nlm.nih.gov/articles/PMC10692066/)
- **Model selection on the reported folds.**
  - Nogueira chooses among {SVM, RF, XGB, DT, CNN} × {2, 3, 4, 6 MFCCs} × spot mixes on the same cross-validated results it reports, with no nested or held-out test. — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1) (local `nogueira_2026_extraction.md`)
  - Elola grid-searches hyperparameters "using 10-fold cross-validation … on the training set" and reports 10-fold CV. Its single hidden-test run is 5.9 UMS points lower. — [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2)
- **Cohort that cannot be reproduced.**
  - Nogueira's 735 four-spot patients exceed the 598 available in public v1.0.3. Its 70 "loud" patients exceed the 46 III/VI patients in the whole public set. — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1); local count on `training_data.csv` (local `nogueira_2026_extraction.md`)
  - Elola's 1,007 + 442 patients come from the Challenge training, validation and hidden test data. — [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2)
  - Florea quotes the full-dataset totals of 5,282 recordings and 1,568 patients. — [arXiv 2501.13884](https://arxiv.org/html/2501.13884)
- **Label propagation.**
  - Nogueira copies patient-level attributes onto every spot, whereas Elola labels a site "absent" where the annotator did not hear the murmur. — [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2); [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
  - Deep CardioSound assigns patient labels to every systolic beat and acknowledges that some segments will be mislabelled. — [arXiv 2204.07420](https://arxiv.org/pdf/2204.07420)

### Inferences
- Likely inflation by paper, all inference:

| Paper | Inflation | Main reasons |
|---|---|---|
| Deep CardioSound | Severe | Overlapping-window leakage, oracle selection, accuracy over a Normal-dominated set |
| Özcan | Severe | Window leakage, balanced test, single-run per-class values |
| Florea | Severe or uninterpretable | Accuracy, unknown split, 100% results |
| Fakhry | High | Segment-level CV |
| ST-CAG | Likely high | Windowing and accuracy; unverified |
| Xu | Uncertain | Random split; but its grading is honestly hard (I/II F1 ≈ 26) |
| Nogueira | Moderate | Test-fold selection and a richer non-public cohort; patient-level split is sound |
| Elola | Low on hidden test | CV figure optimistic by about 6 points |
| Wu | Moderate | Oracle locations; murmur-only patients |

- Our protocol (child-grouped CV, public cohort, UMS with Normal) is stricter than every paper listed here. Gaps against published numbers should be read in that light.
- Pre-declaring model choices, or using nested selection, and reporting repeated partitions protects against the Nogueira and Elola optimism. Our existing repeated-partition check (D28) fits this.

### Gaps
- I could not check whether Nogueira or Elola grouped linked Additional-ID subjects implicitly, for example if the Challenge splits keep them together. Not stated in either paper.
- The size of the Additional-ID leakage effect on attribute metrics has not been measured in any published paper I found.

## Q4. What does the CirCor dataset paper (Oliveira et al. 2022) say about attribute annotation and inter-rater reliability?

### Takeaway
One expert annotated every murmur, blind to clinical notes, by listening to and viewing unfiltered, unsegmented signals. No inter-rater or intra-rater reliability is reported for any attribute. Grade is a patient-level, multi-site judgement capped at III/VI.

### Cited Findings
- **Annotator.**
  - "The murmur annotation was performed by the same annotator for the entire dataset." A cardiac physiologist classified murmurs "blindly, and independent of other clinical notes". — [PhysioNet CirCor 1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
  - The JBHI paper calls the annotator a "cardiopulmonologist". — [Oliveira et al. 2022, PMC9253493](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/) (local `circor_label_definitions.md`)
- **Annotation process.** The annotator used Audacity on non-filtered signals, and "no segmentation data is used by the expert in order to detect and characterize murmur events". — [PhysioNet CirCor 1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/) (local `circor_label_definitions.md`)
- **Inter-rater agreement.**
  - None is reported. — [PMC9253493](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/)
  - The Challenge paper lists the "single human annotator" as a limitation and the murmur labels carry no innocent/pathological status. — [Reyna et al. 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- **Grading definitions.**
  - I/VI: "barely audible and not heard/present or not recorded in all auscultation locations". Murmurs default to I/VI when not all locations are available.
  - II/VI: "soft, but easily heard in all auscultation locations".
  - III/VI: covers III/VI and above, because higher grades need palpation of a thrill.
  - Most audible location: "Auscultation location where murmurs sounded more intense for the annotator."
  - Source: [PhysioNet CirCor 1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- **Data release.** The public release is 60% of the data (the Challenge training set). The validation and test sets (40%) stay private. — [PhysioNet CirCor 1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- **Attributes are patient-level.** Wu notes that all murmur locations of a patient share one quality label. — [Wu 2024](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf)

### Inferences
- With one rater and no agreement study, the ceiling on attribute accuracy is unknown. Pitch, quality and shape are qualitative auditory judgements, and in general auscultation they are likely to have lower agreement than presence. This is inference; no CirCor-specific reliability data exists. Reported near-perfect attribute accuracies are therefore implausible as measures of clinical performance.
- On the four-spot cohort, I/VI vs II/VI is largely determined by spatial spread. Grading is thus partly a "number of murmur-positive spots" task, which may explain why grading is our best attribute and why spot-aggregating rules help.

### Gaps
- A search-result snippet says that 27% of systolic murmurs were grade III or above. I did not verify that figure against the paper text.
- No inter-rater study of CirCor attributes exists in anything I found.
