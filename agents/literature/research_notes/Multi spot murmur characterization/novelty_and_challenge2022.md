# Novelty check: multi-spot heart-murmur characterization on CirCor (coverage to 17 Nov 2026)

Planned contribution under test: one model that takes the AV/PV/TV/MV PCGs of a CirCor patient, pools or attends across spots, and jointly predicts murmur presence, most-audible location, and systolic timing/shape/grading/pitch/quality, using a (possibly pretrained) audio encoder and multitask/hierarchical losses with missing-label masking.

Reading notes: "opened" means I opened the link myself. "Abstract only" means I saw only the abstract or a review page, not the full text. Numbers come from the linked page unless marked otherwise. The searches were run on 17 Nov 2026. Semantic Scholar's citation API returned HTTP 429, so I could not pull a formal citing-papers list for arXiv 2611.03654 or for the CirCor dataset paper. Citing-paper coverage below rests on web search only.

## Q1. Papers that predict CirCor murmur ATTRIBUTES (not just presence)

### Takeaway
Six works predict CirCor murmur attributes. Only Nogueira et al. 2026 predicts all five systolic attributes at patient level from all four spots, and it does so with a non-pretrained CNN and no attention. Its multi-output variant is the closest thing to a single joint model. Everything else covers one attribute (grading or quality), or reports near-perfect accuracies that cannot be compared with UMS.

### Cited Findings
- **Dataset label structure.** CirCor v1.0.3 has 1,568 subjects and 5,272 recordings. Patient-level fields are Murmur (Present/Absent/Unknown), Murmur locations, Most audible location (PV/TV/AV/MV/Phc), systolic timing (early/mid/late/holo), shape (crescendo/decrescendo/diamond/plateau), pitch (low/medium/high), grading (I/VI, II/VI, III/VI, where III includes IV–VI) and quality (blowing/harsh/musical), plus the diastolic equivalents. Attribute fields are filled only when a murmur is present; otherwise they hold "nan". Diastolic fields can also be "nan" when a murmur is present. — [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/) (opened)
- **Nogueira, Oliveira, Ferreira, Coimbra, Jorge, "Towards Automatic Heart Murmur Characterization from Multi-spot Phonocardiograms", arXiv 2611.03654.** The arXiv page shows v1 dated 26 Aug 2026.
  - Cohort: 735 CirCor patients with all four spots (AV, PV, MV, TV). One representative 3 s segment is selected per recording, using clustering-based segment selection.
  - Tasks: five patient-level tasks, each with "normal" as an extra class. Timing is normal/early/mid/holo-systolic. Shape is normal/decrescendo/diamond/plateau. Pitch is normal/low/medium/high. Grading is normal/soft (I–II)/loud (III–IV). Quality is normal/blowing/harsh.
  - Three strategies: (1) per-spot classifiers with late fusion by a max-severity rule; (2) a multi-input CNN, one per task; (3) a multi-input multi-output CNN that predicts all five attributes from one shared representation.
  - Protocol and metric: patient-level stratified 5-fold CV, scored by unweighted mean sensitivity (UMS) and per-class recall.
  - Results: late fusion reached 85.56–93.81% UMS across tasks. The multi-input CNN was 7–16 points lower. The multi-output model reached 72.59–79.40%. Naive minority-class oversampling hurt performance.
  - What it does not do: no attention, no pretrained encoder, no use of most-audible location, no separate presence stage, and no missing-label masking (it avoids missing spots by restricting the cohort). Severity order is defined clearly only for grading.
  - The authors say the multi-output model uses equally weighted task losses and does not exploit hierarchical constraints among attributes. That statement comes from a search-result snippet of the HTML, and I did not confirm the wording myself.
  - Links: [arXiv abs](https://arxiv.org/abs/2611.03654), [HTML](https://arxiv.org/html/2611.03654) (both opened)
- **Elola et al., "Beyond Heart Murmur Detection: Automatic Murmur Grading from Phonocardiogram".** arXiv v1 27 Sep 2022, v2 13 Apr 2023. Journal version: IEEE JBHI 2023, DOI 10.1109/JBHI.2023.3275039.
  - Task: grading as absent/soft/loud.
  - Method: an ensemble of 15 residual CNNs with channel-wise (squeeze-and-excitation) attention on Mel spectrograms, one recording at a time. Patient grade comes from a decision rule over all available recordings.
  - Protocol: CV on 1,007 patients and 3,456 recordings. Hidden test set of 442 patients and 1,538 recordings.
  - Results: CV UMS 86.3% and F1 81.6%. Per-class sensitivity: absent 90.7, soft 75.8, loud 92.3. Hidden test UMS 80.4%, F1 75.8%.
  - Link: [arXiv](https://arxiv.org/abs/2209.13385) (abstract page opened)
- **Xu, Li et al., "Cardiac murmur grading and risk analysis of cardiac diseases based on adaptable heterogeneous-modality multi-task learning".** Health Inf Sci Syst 12(1):2, published 1 Dec 2023.
  - Tasks: detection (present/absent/unknown), Levine grading (NAN, I/VI, II/VI, III/VI), and organic-disease risk. The HMT module handles detection and grading hierarchically.
  - Multi-spot handling: per-channel (per-location) outputs are pooled. Average pooling beat max and min pooling (AUROC 0.882).
  - Protocol: random 60/20/20 split.
  - Grading per-class F1: NAN 93.36, I/VI 26.96, II/VI 26.25, III/VI 74.62, average 55.30. Detection weighted accuracy 78.3.
  - The paper describes grading as diastolic, which it does not explain. It does not describe how missing labels are handled.
  - Link: [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10692066/) (opened)
- **Wu, Huang, Li, Zhao, Pan, "Heart Murmur Quality Detection Using Deep Neural Networks with Attention Mechanism".** Appl. Sci. 14(15):6825; PDF metadata dated Aug 2024.
  - Task: harsh vs. blowing quality.
  - Cohort: 164 patients and 1,266 segments of about 4.1 s.
  - Method: log-Mel input to a CNN with channel attention and a GRU, plus a "feature attention" module that weights segments within a patient. Trained with cross-entropy and evaluated by 5-fold CV.
  - Results: accuracy 73.6%. Harsh F1 76.8 (recall 83.0). Blowing F1 67.8 (recall 63.3).
  - The MDPI page returned 403, so I read the Semantic Scholar PDF. Only the abstract and metadata were legible. Location handling is unknown.
  - Link: [PDF](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf)
- **Guo, Davenport, Peng, "Deep CardioSound: An Ensembled Deep Learning Model for Heart Sound MultiLabelling".** arXiv, 15 Apr 2022.
  - Task: multi-label prediction of timing, pitch, grading, quality and shape.
  - Results: segment-level F1 0.990; patient-recording-level accuracy 0.969, "on the holdout data".
  - Location handling and split are not described on the abstract page.
  - Link: [arXiv](https://arxiv.org/abs/2204.07420) (abstract only)
- **Florea, Jiang, Mesgarani, Jiang, "Exploring Finetuned Audio-LLM on Heart Murmur Features".** arXiv, 23 Jan 2025.
  - Method: fine-tunes Qwen2-Audio, with optional SSAMBA-based segmentation.
  - Tasks: 11 features, namely murmur weighted accuracy plus systolic and diastolic timing, shape, grading, pitch and quality.
  - Protocol: 75/25 split stratified by murmur class. How locations are used is not stated.
  - Systolic accuracy: timing 100, shape 100, grading 33.4, pitch 100, quality 100. Murmur weighted accuracy 75.6, against 83.2 for the M2D+AST baseline.
  - Metric is plain accuracy.
  - Link: [arXiv HTML](https://arxiv.org/html/2501.13884) (opened)
- **Fakhry and Brery, "Classification of systolic murmurs ... multiresolution complex Gabor dictionary and vision transformer".** arXiv, 17 Apr 2026.
  - Task: four "types of systolic murmurs" on CirCor (types not named in the abstract), at 95.96% accuracy.
  - Processing is per recording, over multiple segments.
  - Link: [arXiv](https://arxiv.org/abs/2604.16563) (abstract only)

### Inferences
- Florea's 100% accuracies sit next to 33% on grading, and Deep CardioSound reports about 97% on every attribute. My reading is that plain accuracy with a dominant "nan/absent" class, or with segment-level splits, explains most of this. These numbers should not be compared with Nogueira's or Elola's patient-level UMS, and they do not show the task is solved.
- Nogueira 2026 is the direct competitor. Its own numbers favour late fusion over joint learning: the multi-output model is 6–21 points below late fusion. So a joint attention model that closes this gap would be a real contribution. A joint model that merely exists would not be.
- Every attribute paper that reports minority classes finds them hard. Examples are soft grade, I/VI and II/VI grades, and blowing quality.

### Gaps
- I could not open the full text of Deep CardioSound or of the Wu et al. Applied Sciences paper (403), so their split and location handling are unverified.
- The Semantic Scholar citation API was rate-limited, so the list of papers citing 2611.03654 is incomplete. The web search for the arXiv ID found no citing papers, which is consistent with a paper roughly three months old.
- The date on 2611.03654 needs checking. The ID prefix normally means a November 2026 submission, but the page I read reported v1 as 26 Aug 2026. The other researcher should confirm this from the PDF.

## Q2. Attention or MIL across auscultation locations; most-audible location

### Takeaway
Several papers already pool across locations with learned weights. PHANet (MICCAI 2026) uses sigmoid site weights with masking, but only for presence. The patient-level QA paper (Mar 2026) uses a Perceiver over clips. Xu 2023 uses mean pooling. I found no paper that predicts the "Most audible location" field as a target. No paper reports whether cross-site attention or weights agree with the annotated most-audible location; a MICCAI reviewer said exactly this was unvalidated for PHANet.

### Cited Findings
- **Lin, Guan, Soon, Lei, Chui, "Physiology-Aligned Hierarchical Network for Heart Murmur Detection" (PHANet/PAHNet).** MICCAI 2026, LNCS 16885, Sept 2026.
  - Hierarchy: phase, then cardiac cycle, then auscultation site.
  - Site fusion: an "SAPF" module with sigmoid (not softmax) site weights.
  - Missing cycles and sites are zero-padded and masked.
  - Data: 942 CirCor patients, patient-level 5-fold CV. Primary task is presence. A rebuttal table also reports localisation and site prediction.
  - A reviewer noted the site-weighting matrix was not clinically checked.
  - The paper claims SOTA precision/F1/AUC/AUPRC but not best weighted accuracy. I saw no numbers.
  - Link: [MICCAI page](https://papers.miccai.org/miccai-2026/0784-Paper1443.html) (abstract, reviews and rebuttal only)
- **Wu, Wang, Zumarraga, et al., "Patient-Level Multimodal Question Answering from Multi-Site Auscultation Recordings".** arXiv, 9 Mar 2026.
  - Architecture: a Perceiver Resampler attends jointly across all clips and time. Site labels (e.g. "AV") are inserted as text next to each audio token. The audio is aligned to a frozen LLM by gated cross-attention.
  - Encoders compared: raw, Mel, Wav2Vec2, Whisper and CLAP.
  - Results: CaReSound F1-macro 0.865.
  - The paper gives no per-attribute numbers and no analysis of attention against most-audible location.
  - Link: [arXiv HTML](https://arxiv.org/html/2603.13362v1) (opened)
- **Rohr, Müller, Dill, Güney, Hoog Antink, "Multiple instance learning framework can facilitate explainability in murmur detection".** PLOS Digit Health 3(3):e0000461, 19 Mar 2024.
  - MIL operates within a recording: a U-Net produces sample-level instances, which are softmax-pooled.
  - Location is a one-hot input to a PANN stage. A feed-forward second stage combines locations into a patient-level prediction.
  - The model has no most-audible selection.
  - Results: hidden test weighted accuracy 0.714, rank 12 of 40.
  - Link: [PLOS](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000461) (opened)
- **Festag et al. (team UKJ FSU), CinC 2022.**
  - Method: four TCNs, one per location. The stated motivation is that "most murmurs are best audible at one location".
  - Outputs are combined to one patient decision.
  - Result: validation weighted accuracy 0.567.
  - Link: [CinC 2022-137 PDF](https://www.cinc.org/archives/2022/pdf/CinC2022-137.pdf) (opened, text extracted)
- **Wu et al. 2024 (quality)** uses a feature-attention module across a patient's segments (see Q1).
- **Xu et al. 2023** pools per-location features by average, max or min (see Q1).

### Inferences
- Attention or weighted pooling across sites is now standard for presence detection: PHANet, the QA Perceiver, Wu 2024 and Xu 2023 all do some form of it. "Attention across spots" on its own is not novel.
- What looks open is the combination of three things: (a) cross-spot attention for attribute prediction, (b) predicting most-audible location as an explicit target, and (c) a quantitative test of attention weights against the annotated most-audible location, for example top-1 agreement or rank correlation. The PHANet reviewer comment is direct evidence that (c) had not been done for that model as of Sept 2026.

### Gaps
- PHANet's localisation and site-prediction numbers (rebuttal Table 2) were not visible. Its "localisation" may be temporal rather than spatial. The full LNCS paper should be checked before claiming (b) or (c) is unclaimed.
- A Sci. Rep. 2025 paper, "Explainable attention-based deep learning for classification and ..." ([link](https://www.nature.com/articles/s41598-025-21971-x)), came up in searches. Nature redirected to a login, so I could not check whether it uses CirCor or location attention. It is unverified.

## Q3. Hierarchical (presence → attributes) or multitask murmur models; missing-label handling

### Takeaway
Multitask CirCor models exist: Xu 2023 (detection plus grading, described as hierarchical), Nogueira 2026 (five attributes, equal losses), PHANet (hierarchy over phase, cycle and site, not over labels), and a 2026 Med Biol Eng Comput paper that, per search snippets, uses task masking and uncertainty weighting for presence/outcome/quality. I found no paper with an explicit presence → five-attribute label hierarchy that masks attribute losses for murmur-absent or "nan" patients.

### Cited Findings
- Xu et al. 2023: the HMT module handles detection and grading "hierarchically". The paper gives no combined loss and does not describe missing-label handling. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10692066/)
- Nogueira 2026: the multi-output CNN predicts five attributes with "normal" folded into each task as a class. Restricting to 735 four-spot patients avoids missing spots, and there is no masking. — [arXiv HTML](https://arxiv.org/html/2611.03654)
- PHANet: binary masking of missing cycles and sites, which is input masking rather than label masking. — [MICCAI](https://papers.miccai.org/miccai-2026/0784-Paper1443.html)
- "Multi-feature fusion with bidirectional cross-modal attention for joint multi-task classification of heart sounds", Med Biol Eng Comput, 2026 (DOI 10.1007/s11517-026-03672-3).
  - From search snippets only: joint murmur detection, clinical outcome and signal-quality tasks, with task masking for heterogeneous or missing labels and homoscedastic-uncertainty loss weighting.
  - Murmur weighted accuracy 0.766±0.026. It does not appear to predict attributes.
  - Springer redirected to a login, so this is unverified. — [Springer](https://link.springer.com/article/10.1007/s11517-026-03672-3)

### Inferences
- Folding "normal" into every attribute head, as Nogueira does, is the simple alternative to hierarchy plus masking. The planned design — a presence head, then attribute heads trained only on murmur-present patients with "nan" masked — is a defensible point of difference. It also keeps "Unknown" murmur patients out of the attribute losses. Whether it helps is an empirical question.

### Gaps
- I could not read the full Springer 2026 paper to confirm its masking details.

## Q4. Pretrained general-audio or heart-sound foundation encoders on CirCor

### Takeaway
Pretrained encoders have been applied to CirCor many times, but almost always for presence (and outcome), not for attributes. Wav2vec2 reached weighted accuracy 0.80. Among frozen encoders, M2D was best (0.737) and BEATs worst (0.381). CLAP, HeAR, OPERA-CT and Audio-MAE were adapted at CinC 2025. The only pretrained model used for attributes is the Qwen2-Audio LLM (Florea 2025). No encoder study combines attributes with four-spot fusion.

### Cited Findings
- **Shariat Panah, Hines, McKeever, "Exploring wav2vec 2.0 model for heart murmur detection".** EUSIPCO 2023.
  - Method: wav2vec2 pretrained and fine-tuned on CirCor (963 patients, 3,163 recordings). Recording predictions become patient-level by rule, "present if at least one…".
  - Results: hidden-holdout weighted accuracy 0.80, UAR 0.70.
  - Link: [PDF](https://eurasip.org/Proceedings/Eusipco/Eusipco2023/pdfs/0001010.pdf) (opened, text extracted)
- **Niizumi et al., "Assessing the Utility of Audio Foundation Models for Heart and Respiratory Sound Analysis".** arXiv, 25 Apr 2025.
  - Frozen encoders on CirCor presence: AST (weighted accuracy 0.604, UAR 0.631), BYOL-A (0.618/0.566), BEATs (0.381/0.493, mostly predicts "unknown"), M2D (0.737/0.693). OPERA-CT was also evaluated.
  - Location aggregation is not described.
  - Link: [arXiv HTML](https://arxiv.org/html/2504.18004) (opened)
- **Biermann, Han, Mascolo, "Adapting Audio Foundation Models for Heart Sound Analysis".** CinC 2025, vol 52, DOI 10.22489/CinC.2025.253.
  - Models and adaptation: linear probing, fine-tuning and continued pretraining of Audio-MAE and OPERA-CT on CirCor Murmur, CirCor Outcome and PhysioNet 2016.
  - Preliminary runs: HeAR was comparable to the others under linear probing, and CLAP was best on every task.
  - Continued pretraining improved results by up to 13%.
  - Link: [CinC PDF](https://cinc.org/archives/2025/pdf/CinC2025-253.pdf) (opened, text extracted)
- Rohr et al. 2024 used a PANN backbone. — [PLOS](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000461)
- The QA paper (Mar 2026) found Wav2Vec2 slightly below CLAP. — [arXiv](https://arxiv.org/html/2603.13362v1)
- Florea 2025 fine-tuned Qwen2-Audio on attributes (Q1). — [arXiv](https://arxiv.org/html/2501.13884)

### Inferences
- A pretrained encoder alone is not novel. A pretrained encoder (for example CLAP, M2D or BEATs with fine-tuning) applied to five-attribute characterization with four-spot fusion and a patient-level UMS protocol appears unreported. Frozen encoders do poorly on noisy CirCor, so the plan should include fine-tuning or continued pretraining.

### Gaps
- I did not verify any HuBERT, AST-fine-tuned or OPERA work on CirCor attributes. Searches found none.

## Q5. PhysioNet/CinC Challenge 2022: top murmur teams, location handling, and why the scores are not comparable

### Takeaway
The Challenge scored only ternary presence (Present/Unknown/Absent) per patient, with a 5/3/1-weighted accuracy. The top hidden-test murmur scores were about 0.76–0.78. Leading teams combined locations with simple patient-level rules such as "any recording positive → present", or with ensemble voting. These numbers measure detection and cannot be compared with per-attribute UMS.

### Cited Findings
- Reyna et al., "Heart murmur detection from phonocardiogram recordings: The George B. Moody PhysioNet Challenge 2022", PLOS Digit Health 2(9):e0000324, Sept 2023.
  - Participation: 87 teams submitted 779 algorithms; 53 had working entries and 40 were ranked.
  - Annotators recorded location, timing, shape, pitch, quality and grade, but scoring assessed only murmur identification.
  - Voting ensembles of team outputs reached 0.790 (gradient boosting) and 0.789 (random forest), against 0.780 for the best single entry.
  - Link: [PLOS](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324) (opened)
- The murmur metric is a weighted accuracy over Present/Unknown/Absent, with weights 5/3/1 in both numerator and denominator. Outcome is scored by a separate cost metric ($10 per prescreen, $10,000 per treatment, $50,000 per missed case, plus an expert-screening cost). — [PhysioNet Challenge 2022](https://physionet.org/content/challenge-2022/1.0.0/) (opened)
- Official hidden-test murmur ranking: HearHeart 0.780 (1st), CUED_Acoustics 0.776 (2nd), HearTech+ 0.776 (2nd), PathToMyHeart 0.771 (4th), CAU_UMN 0.767 (5th), Care4MyHeart 0.757 (6th). — [official_murmur_scores.tsv](https://moody-challenge.physionet.org/2022/results/official_murmur_scores.tsv) (opened)
- **HearHeart (Lu et al., CinC 2022, DOI 10.22489/CinC.2022.165).**
  - Method: a lightweight CNN on 128-band Mel spectrograms of 15 s crops, with "wide" demographic and statistical features. Weighted CE with weights 5/3/1. The 5-fold CV models are ensembled by voting.
  - Results: hidden test 0.780 (1st); hidden validation 0.791.
  - In the extracted text I did not find the exact rule that combines recordings into a patient decision.
  - Link: [PDF](https://physionet-open.s3.amazonaws.com/challenge-2022/1.0.0/papers/CinC2022-165.pdf) (opened, text extracted)
- **CUED_Acoustics (McDonald, Gales, Agarwal; CinC 2022; extended in PLOS Digit Health 3(11):e0000436, 25 Nov 2024).**
  - Method: an RNN predicts heart-sound states, and two parallel HSMMs (normal vs. murmur) are fitted to them.
  - Patient rule: present if any recording shows a murmur. Otherwise unknown if model confidence is below 0.65, else absent.
  - Results: murmur 0.776. First prize after the top team was ruled ineligible for prizes. Also first in outcome (cost 11144).
  - Link: [PLOS](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000436) (opened)
- **PathToMyHeart:** Dual Bayesian ResNet, 0.771, 4th. — search snippet of [CinC 2022 #355](https://cinc.org/2022/Program/accepted/355.html) (not opened)
- **Heart2Beat (Rohr et al.):** location one-hot input with a second-stage network, 0.714, 12th. **UKJ FSU:** per-location TCN ensemble. (See Q2.)

### Inferences
- **Why the scores are not comparable.**
  1. The Challenge score is a single patient-level ternary presence metric that rewards Present recall five times more than Absent. UMS averages recall equally across the classes of one attribute, including "normal".
  2. The Challenge used a hidden 40% test split. Nogueira used 5-fold CV on a 735-patient four-spot subset that excludes some patients.
  3. Attributes exist only for murmur-present patients, about 180 in the public training portion per the wav2vec2 and PHANet papers. Attribute tasks are therefore far smaller and more imbalanced.
  4. "Unknown" murmur patients have no attributes.
- Detection (binary or ternary) and fine-grained characterization should be reported separately. A planned paper can still report Challenge-style weighted accuracy for its presence head, for context only, if it uses the official split.

### Gaps
- I did not extract HearTech+ or CAU_UMN methods, and did not find HearHeart's exact patient-level rule.

## Q6. Methodology evidence (primary sources) for a ~735-patient imbalanced dataset

### Takeaway
The standard primary references for each design choice are below. None is specific to PCG.

### Cited Findings
- Attention MIL pooling: a learned, permutation-invariant weighted average of instance embeddings, where the weights indicate each instance's contribution. Ilse, Tomczak, Welling, ICML 2018. — [arXiv 1802.04712](https://arxiv.org/abs/1802.04712) (opened)
- Multitask loss weighting by homoscedastic task uncertainty, which removes hand-tuned weights. Kendall, Gal, Cipolla, CVPR 2018. — [arXiv 1705.07115](https://arxiv.org/abs/1705.07115) (opened)
- Focal loss: down-weights well-classified examples in cross-entropy so training focuses on hard ones. Lin et al., 2017 (ICCV 2017). — [arXiv 1708.02002](https://arxiv.org/abs/1708.02002) (opened; the abstract page does not show the formula, FL = −α(1−p_t)^γ log p_t)
- Calibration: modern networks are poorly calibrated, and single-parameter temperature scaling fixes this on most datasets. Guo et al., ICML 2017. — [arXiv 1706.04599](https://arxiv.org/abs/1706.04599) (opened)
- Class-weighted CE in this domain: HearHeart weighted classes 5/3/1 (Present/Unknown/Absent). — [CinC 2022-165](https://physionet-open.s3.amazonaws.com/challenge-2022/1.0.0/papers/CinC2022-165.pdf)
- Label/task masking for missing labels: used in the 2026 MBEC multitask heart-sound paper (snippet only; see Q3). PHANet masks missing sites in the input.
- Domain evidence on imbalance: Nogueira reports that naive minority oversampling hurt patient-level results. — [arXiv HTML](https://arxiv.org/html/2611.03654)

### Inferences
- With roughly 735 patients and only a few hundred murmur-present ones, four practices look necessary: attribute losses masked to murmur-present patients, class-weighted or focal CE, temperature-scaled calibration reported alongside UMS, and patient-level CV identical to Nogueira's for direct comparison.

### Gaps
- I did not find a primary source that benchmarks these loss choices specifically on CirCor attributes.

## Q7. Bottom-line verdict

### Takeaway
The core idea, one CirCor model predicting all five systolic attributes from four spots, was published by Nogueira et al. (arXiv 2611.03654, 2026). The novelty left lies in how it is done: cross-spot attention, presence → attribute hierarchy with masking, most-audible-location prediction, attention-vs-annotation agreement, and pretrained encoders for attributes.

### Cited Findings (basis for the verdict; see sections above for links)

| Aspect | Status | Closest paper |
|---|---|---|
| Patient-level five-attribute prediction from all four spots | (a) done | [Nogueira 2026](https://arxiv.org/abs/2611.03654) |
| Single shared multi-output model for all attributes | (a) done, weaker than late fusion (72.6–79.4% vs 85.6–93.8% UMS) | [Nogueira 2026](https://arxiv.org/abs/2611.03654) |
| Joint multitask detection plus attribute (grading only) | (b) partial | [Xu 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10692066/) |
| Attention or weighted pooling across spots | (b) partial: done for presence only | [PHANet, MICCAI 2026](https://papers.miccai.org/miccai-2026/0784-Paper1443.html); [QA Perceiver, Mar 2026](https://arxiv.org/html/2603.13362v1) |
| Cross-spot attention for attribute prediction | (c) apparently open | [Nogueira 2026](https://arxiv.org/abs/2611.03654) has no attention |
| Predicting "Most audible location" as a target | (c) apparently open (PHANet "site prediction" unverified) | [PHANet](https://papers.miccai.org/miccai-2026/0784-Paper1443.html) |
| Checking attention weights against annotated most-audible location | (c) apparently open (a reviewer flagged it as unvalidated for PHANet) | [PHANet](https://papers.miccai.org/miccai-2026/0784-Paper1443.html) |
| Presence → attribute hierarchy with attribute-label masking | (c) apparently open for attributes; (b) partial for masking in general | [Xu 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10692066/); [MBEC 2026](https://link.springer.com/article/10.1007/s11517-026-03672-3) (snippet) |
| Pretrained audio encoder on CirCor | (a) done for presence | [wav2vec2 2023](https://eurasip.org/Proceedings/Eusipco/Eusipco2023/pdfs/0001010.pdf); [Niizumi 2025](https://arxiv.org/html/2504.18004); [Biermann 2025](https://cinc.org/archives/2025/pdf/CinC2025-253.pdf) |
| Pretrained encoder for attributes | (b) partial: an audio-LLM only, plain accuracy | [Florea 2025](https://arxiv.org/html/2501.13884) |
| Pretrained encoder, four-spot fusion and five attributes with UMS | (c) apparently open | none found |
| Multitask uncertainty weighting or focal loss for attributes | (c) apparently open (Nogueira used equal weights, per snippet) | [Nogueira 2026](https://arxiv.org/html/2611.03654) |

### Inferences
- A defensible framing is: "the first attention-based, pretrained-encoder, hierarchical model for joint presence, most-audible-location and attribute prediction on CirCor, with a check of whether spot attention agrees with clinician-annotated most-audible location, benchmarked against Nogueira et al.'s late-fusion and multi-output baselines under the same 735-patient 5-fold UMS protocol."
- The burden of proof is high. Nogueira's late fusion is a strong baseline, so the joint model must beat or match it to be convincing.

### Gaps
- The verdict could change with: PHANet's full paper (site prediction and localisation), the MBEC 2026 paper (masking details), the Sci. Rep. 2025 attention paper, and any papers citing 2611.03654 after mid-November 2026. The citation APIs were unavailable.
