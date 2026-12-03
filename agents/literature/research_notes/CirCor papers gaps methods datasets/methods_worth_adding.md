# Methods worth adding to a small pediatric murmur-characterization project (CirCor v1.0.3, CPU-only)

Research date: 2026-12-03. Every number below comes from the cited source. Where a source page was only an abstract, this is noted. The project's figures (0.644 main score, 0.647 automatic, S1 F1 0.89, 73% of soft murmurs found, smallest detectable difference about 0.075) are the brief's own facts and were not checked here.

Comparing numbers across papers needs care. Most CinC 2022 papers report **weighted accuracy (W.acc)** on the 3-class Present/Unknown/Absent *detection* task. This project reports **patient-level macro recall** on attribute tasks. "UAR" and "UMS" (unweighted mean sensitivity) are the same quantity as macro recall, but only on the same task with the same class definitions.

---

## 1. Segmentation: can a murmur-aware segmenter beat LR + duration-constrained Viterbi (S1 F1 0.89)?

### Takeaway
No public source reports a segmenter beating S1 F1 0.89 on CirCor under a comparable protocol. The CUED parallel-HSMM paper, the strongest murmur-aware option, publishes **no** segmentation F1. Its value for this project is that the competing HSMMs give a timing hypothesis (holosystolic / early-systolic / mid-systolic), not better S1/S2 boundaries. Its licence is academic and non-commercial.

### Cited Findings
- **CUED parallel HSMM (McDonald, Gales, Agarwal).** CinC 2022 paper, then journal version in PLOS Digital Health, published 2024-11-25 (received 2023-12-22; medRxiv preprint 10.1101/2023.12.26.23300540).
  - Architecture: a 3-layer bidirectional GRU (hidden size 60) feeds FC layers of 60 and 40 units and a 5-way softmax. Input is a log-spectrogram (4 kHz audio, 50 ms Hann window, 20 ms step, 0–800 Hz, per-frequency z-score).
  - Parallel HSMMs run under different murmur hypotheses (normal, holosystolic, early-systolic, mid-systolic). Training took 38 min, versus 18 h 51 min for the top entry on an NVIDIA T4; the hardware for CUED's own training is not stated.
  - The paper reports **no** S1/S2 F1 or tolerance figures and no numeric comparison with Springer's LR-HSMM.
  - Murmur-detection results: cross-validation W.acc 0.798 and macro F1 0.621; hidden test W.acc 0.776 and macro F1 0.623. Cross-validated sensitivity 92.7%, specificity 83.2%, AUROC 0.947.
  - Sensitivity by grade: **87.5% for grade 1 (quiet) murmurs, 100% for grades 2 and 3.**
  - It was second on the test set, 0.004 below the top entry, and took first prize after the top team was ruled ineligible.
  - No timing-classification accuracy is reported, and late-systolic and diastolic murmurs are left as future work.
  - Source: [PLOS Digital Health, McDonald et al. 2024](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000436); [search result summary of the CinC 2022 version](https://www.cinc.org/archives/2022/pdf/CinC2022-020.pdf)
- **CUED code** is at am2234/parallel-hsmm-murmur, last pushed 2024-07-31.
  - Licence: the "Available Source Licence (ASL)", which grants rights "in an academic non-commercial setting". GitHub lists it as "Other", not an OSI licence.
  - Requirements: torch 1.11.0, numpy 1.21.2, scipy 1.7.3, scikit-learn 1.0.2, catboost 1.0.4, Cython (the Viterbi step is a .pyx file).
  - Run commands: `train_model.py` and `run_model.py`. The Docker route mentions nvidia-docker2.
  - Sources: [GitHub repo](https://github.com/am2234/parallel-hsmm-murmur); licence and requirements read through the GitHub API on 2026-12-03.
- **CirCor's own S1/S2 labels are not independent of HSMMs.** They were produced by three algorithms (an HSMM, deep CNNs, and an adaptive sojourn-time HSMM) and then manually corrected. Scoring any segmenter against the .tsv files therefore favours HSMM-like outputs. — [search summary citing PMC11469632 / CirCor description](https://pmc.ncbi.nlm.nih.gov/articles/PMC11469632/)
- **Renna et al., U-Net-style deep CNN segmenter (pre-CirCor):**
  - EUSIPCO 2018 version: average sensitivity 93.4% and PPV 94.5% for S1/S2 detection.
  - IEEE JBHI 2019 version (doi 10.1109/jbhi.2019.2894222): PPV about 94%.
  - No F1 is stated in the abstracts. These are not CirCor numbers; this work predates CirCor and comes from the same Porto group. — [EUSIPCO 2018 PDF](https://new.eurasip.org/Proceedings/Eusipco/Eusipco2018/papers/1570436805.pdf); [PubMed 30668487](https://www.pubmed.gov/30668487/)
- **Other reported S1/S2 F1 values (protocols differ, so not directly comparable):**
  - A combined heart- and lung-event model: F1 94.2% (S1) and 92.7% (S2). [arXiv 2301.06078](https://arxiv.org/pdf/2301.06078)
  - A pediatric congenital-heart-disease TBLSTM: S1 F1 90.25%, S2 F1 86.04%, overall 94.15%. [PMC11428210](https://pmc.ncbi.nlm.nih.gov/articles/PMC11428210/)
  - A Shannon-energy segmenter on CirCor: boundary error 0.28 ms (S1) and 0.29 ms (S2), and 97.44% sensitivity for positive segments. [PMC11469632](https://pmc.ncbi.nlm.nih.gov/articles/PMC11469632/)
  - The dataset and tolerance behind each of these numbers were seen only in search snippets.
- **pyPCG** (Müller, Hatvani, Koller, Goda), *Physiological Measurement* 45:125007, December 2024, version 0.1b4.
  - Segmentation: envelope peak detection and an `LR_HSMM` class.
  - Features: time, frequency, wavelet and complexity features.
  - Signal quality indices: autocorr_max, env_std, periodicity_score, raw_kurt, sentropy.
  - The docs page shows no accuracy figures and no licence. — [pyPCG docs](https://pypcg-toolbox.readthedocs.io/en/latest/)

### Inferences
- An S1 F1 of 0.89 against labels that are partly HSMM-generated is in the same range as the published pediatric numbers (about 0.90 for S1 in the TBLSTM paper). Any gain from swapping segmenters is likely to be small and hard to see downstream, since the automatic pipeline (0.647) already matches the label-based one (0.644).
- The CUED model is the one segmenter with a murmur-specific advantage: its HSMM chooses between holo-, early- and mid-systolic hypotheses. The Viterbi path or per-hypothesis likelihoods could be used as **timing features** or a timing classifier, rather than as a new S1 finder.
  - It is CPU-trainable in principle (a small GRU), but it is pinned to torch 1.11 / numpy 1.21 / Cython, which may be awkward on Windows.
  - Its ASL licence is fine for a non-commercial school or academic project, but it is not permissive.
- pyPCG's LR-HSMM is the cheapest way to get a Springer-style baseline and the SQIs (sentropy, periodicity) as quality covariates. Its licence must be checked before relying on it.

### Gaps
- I found no source giving Springer LR-HSMM's S1 F1 on CirCor. Springer's original 2016 figures were not retrieved, so none is quoted.
- No source compares CUED, Springer, U-Net and pyPCG on the same CirCor split with the same tolerance. The CUED paper shows only qualitative S1/S2 confidence plots.
- pyPCG's licence and validation numbers were not visible on the docs page.

---

## 2. Features: which handcrafted or time-frequency features helped grading or attribute tasks?

### Takeaway
The only attribute-level CirCor evidence found for classical features is MFCC-based: Nogueira et al. (arXiv, 2026-08-26). They used per-spot classifiers on a few MFCCs from one representative 3-s segment per spot, with maximum-severity late fusion. They report patient-level UMS of 85.6–93.8% across the five attributes (grade 93.81%). If this holds up, it is far above the project's 0.644. Grade evidence from a deep model (Elola et al.) shows **soft murmurs are the weak class there too** (75.8% sensitivity). I found no CirCor attribute evidence for wavelet/CWT, spectral entropy, Shannon energy, murmur-band ratios, or cycle-synchronous averaging.

### Cited Findings
- **Nogueira, Oliveira, Ferreira, Coimbra, Jorge, "Towards Automatic Heart Murmur Characterization from Multi-spot Phonocardiograms"**, arXiv 2611.03654, submitted 2026-08-26.
  - Data: 735 CirCor patients with complete four-spot recordings.
  - Segment selection: S1-aligned 3-s segments are clustered with k-means (k chosen by silhouette); the segment nearest the largest cluster's centroid is kept.
  - Features: MFCCs (25 ms window, 10 ms hop, 300 frames), with the number of coefficients tuned over 2, 3, 4 and 6.
  - Classifiers: SVM-RBF, random forest (400 trees), XGBoost and rpart, all in R.
  - Evaluation: patient-level stratified 5-fold CV, grouped by patient.
  - Grade classes: Normal, Soft (I–II/VI), Loud (III–IV/VI).
  - **Best late fusion (UMS / F1):**

    | Attribute | Model (MFCCs) | UMS | F1 |
    |---|---|---|---|
    | Timing | RF/XGB, 6 | 86.52 | 92.20 |
    | Shape | RF, 3 | 86.47 | 91.95 |
    | Pitch | XGB, 3 | 85.56 | 91.60 |
    | **Grading** | XGB, 6 | **93.81** | 96.49 |
    | Quality | XGB, 4 | 86.97 | 92.02 |

  - The multi-input CNN trailed late fusion by 7–16 points. The multi-output CNN reached 72.59–79.40 UMS.
  - No code is released (available "upon reasonable request"). — [arXiv HTML](https://arxiv.org/html/2611.03654); [abstract](https://arxiv.org/abs/2611.03654)
- **Elola et al., "Beyond Heart Murmur Detection: Automatic Murmur Grading from Phonocardiogram"** (arXiv 2209.13385, v2 2023-04-13; IEEE JBHI per DOI 10.1109/JBHI.2023.3275039, venue not confirmed on the page).
  - Model: Mel spectrogram into an **ensemble of 15 residual CNNs with channel-wise attention**, plus a patient-level decision rule.
  - Data: 1,007 development patients (3,456 recordings); hidden test of 442 patients.
  - Patient-level stratified 10-fold CV results:
    - 3-class UAR 86.3%; average F1 81.6%.
    - **Sensitivity: absent 90.7%, soft 75.8%, loud 92.3%.**
    - F1: absent 93.6%, soft 66.8%, loud 84.2%.
  - Hidden test: UAR 80.4%, F1 75.8%.
  - No ablation is reported. — [arXiv 2209.13385](https://arxiv.org/abs/2209.13385)
- **Grade labels have built-in noise.** In CirCor, murmurs in patients without all four sites were set by default to grade I/VI. Grades of III and above can be underestimated because thrills need palpation. Diastolic murmurs do not follow the Levine scale. — [CirCor paper, arXiv 2108.00813](https://arxiv.org/pdf/2108.00813); [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- pyPCG packages wavelet, frequency-domain and complexity features (see section 1), but publishes no attribute results. — [pyPCG docs](https://pypcg-toolbox.readthedocs.io/en/latest/)

### Inferences
- **The Nogueira numbers need care before anyone treats them as a target.**
  - (a) Their cohort is 735 patients; this project uses 568 children (598 records). The definitions may differ, and if "Normal" (no murmur) patients are included in the timing, shape, pitch and quality tasks, those tasks become easier.
  - (b) The maximum-severity rule plus one hand-picked "representative" segment per spot is a design choice, not a model.
  - (c) There is no code, and the R pipeline is not public.
  - The cheap and informative experiment is still to **replicate their pipeline inside this project's nested grouped CV**: one representative beat-aligned segment per spot, a small MFCC set, RF/XGBoost per spot, and max-severity fusion. It is CPU-trivial. A gap of 0.2 or more would be detectable with ~600 children. Either confirming or failing to reproduce it would be a strong result for the project.
- The project's per-beat band-by-time loudness grid is already a murmur-aware feature (S1/systole/S2/diastole bins). MFCC deltas and spectral entropy mostly repeat this information. The plausible gain from adding them is small (likely below 0.075) unless the classifier changes too, for example to tree ensembles that can use non-linear interactions.
- Elola's soft-class sensitivity (75.8%) is close to the project's 73% for soft murmurs. Soft-murmur weakness looks like a property of the labels and data, not only of this project's model, so a large soft-recall jump should not be expected.

### Gaps
- No CirCor attribute or grade results were found for CWT/wavelet scalograms, MFCC deltas, spectral entropy, Shannon energy, murmur-band energy ratios, or cycle-synchronous averaging. These appear in detection or segmentation papers, but no grade/attribute ablation was found.
- Nogueira's exact per-task cohort (whether no-murmur patients are included in non-grade tasks) was not visible in the extraction, so it should be checked in the PDF.
- Florea et al. (arXiv 2501.13884, 2025-01-23): Qwen2-Audio fine-tuned on 11 CirCor murmur features, with SSAMBA-based segmentation. The abstract claims it beats SOTA on 8 of 11 features, but no numbers were visible on the abstract page. A GPU is almost certainly needed (not stated). — [arXiv 2501.13884](https://arxiv.org/abs/2501.13884)

---

## 3. Small-data learning: augmentation, self-supervised pretraining, ensembling, loss choices

### Takeaway
Evidence on CirCor is thin and mostly from murmur detection, not attributes.
- Mixup and Cutout helped in one study, while SpecAugment did not.
- Spectrogram augmentation mattered more than ImageNet pretraining in another.
- Ensembling consistently helps a little: challenge voting gave +0.01 W.acc, and Elola used a 15-model ensemble.
- Naive minority-class oversampling *hurt* patient-level grading (Nogueira).
- Contrastive or masked self-supervised pretraining helped on CirCor detection in CinC 2022 and later papers, but the margins over supervised baselines were not retrievable.
- I found no CirCor evidence for ordinal losses, focal loss, or label smoothing.

### Cited Findings
- **Augmentation.**
  - One 2024 *Engineering Applications of AI* paper tested Mixup, Cutout, CutMix, FFM and SpecAugment for murmur detection. It reports that Cutout and Mixup clearly improved evaluation performance, while SpecAugment and FFM made no substantial difference. Numbers were not retrievable (paywall, HTTP 403). — [ScienceDirect S0952197624013149](https://www.sciencedirect.com/science/article/pii/S0952197624013149), via search snippet
  - A ResNet-50 CirCor ablation found spectrogram augmentation mattered more than ImageNet pretraining. — [PMC13554475](https://pmc.ncbi.nlm.nih.gov/articles/PMC13554475/), via search snippet
  - PCGmix is a heartbeat-structure-aware Mixup. — [ResearchGate](https://www.researchgate.net/publication/383919232_PCGmix_A_Data-Augmentation_Method_For_Heart-Sound_Classification)
  - A systematic study of augmentations for SSL on PCG exists (arXiv 2312.00502), but its numbers were not retrieved. — [arXiv 2312.00502](https://arxiv.org/pdf/2312.00502)
- **Balancing.** Adding all minority-class segments for grading improved some single-spot SVMs, but lowered patient-level late fusion: balanced SVM UMS 77.89% versus 93.81% for unbalanced XGBoost. The authors blame the max-severity rule amplifying spot-level false positives, and the noisy unfiltered segments that were added. — [Nogueira et al. 2026](https://arxiv.org/html/2611.03654)
- **Weighted loss.** The HearHeart murmur CNN used weighted cross-entropy over present/unknown/absent. — [CinC 2022 paper 165](https://www.physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-165.pdf), via search snippet
- **Ensembling.**
  - The challenge organisers' GBT/RF voting over team outputs reached W.acc 0.790 / 0.789, versus 0.780 for the best single entry. — [Reyna et al., PLOS Digit Health, 2023-09-11](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
  - Niizumi et al. report that ensembling pretrained-model systems scored higher than any single one. — [arXiv 2404.17107](https://arxiv.org/abs/2404.17107)
  - Elola's grade model is a 15-network ensemble. — [arXiv 2209.13385](https://arxiv.org/abs/2209.13385)
- **Self-supervised pretraining.**
  - Listen2YourHeart (CinC 2022): a contrastive-SSL CNN backbone improved over end-to-end supervised training on CirCor murmur detection. — [CinC2022-298](https://www.cinc.org/archives/2022/pdf/CinC2022-298.pdf)
  - SS-DPPN (arXiv 2510.10719, October 2025) combines dual-path contrastive pretraining with a prototypical classifier, evaluated on CirCor. — [arXiv 2510.10719](https://arxiv.org/html/2510.10719)
  - Margins over supervised baselines were not visible in the snippets for either paper.
- **Supervised contrastive learning** was reported to beat SOTA on CirCor murmur detection, grading and risk analysis. Numbers were not retrieved. — [ResearchGate](https://www.researchgate.net/publication/368978586_Murmur_Identification_Using_Supervised_Constrastive_Learning)
- **Label-robustness check.** 18 of 53 challenge entries crashed or scored the same or better when trained on permuted labels. This shows how easily small-data PCG models learn nothing real. — [Reyna et al. 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)

### Inferences
- With a 0.1–0.3 train/validation gap, a linear or PLS model, and 12–72 children per class, augmentation of the *audio* mostly matters for neural models, which already lose here (0.564–0.590). For the per-beat feature pipeline, the closest equivalent is **beat-level bagging or averaging**: more beats per child, aggregated by median. That effectively regularises without needing new labels.
- An ensemble of the existing three linear models (LR + PLS-DA + PCA→LDA) by probability averaging is close to free. The literature suggests only about +0.01 on detection, which is below the 0.075 detectable here.
- SSL pretraining on the 344 non-cohort CirCor children plus PhysioNet 2016 is plausible in principle, but it is GPU-hungry and published gains are unquantified. Low priority on a CPU laptop.
- Avoid naive oversampling for grade under max-severity fusion; it is shown to hurt.

### Gaps
- No CirCor (or pediatric PCG) evidence found for ordinal regression losses for grade, focal loss, class-balanced loss (Cui et al.), or label smoothing.
- The size of the Mixup/Cutout gains and of the SSL margins could not be retrieved (paywall or snippet only).
- No evidence found on time-stretch or pitch-shift for attribute labels. Pitch shift could corrupt the "pitch" attribute label, which is an untested risk.

---

## 4. Pretrained encoders usable on CPU with permissive licences (status at 2026-12)

### Takeaway
The only head-to-head **frozen-feature** CirCor comparison (Niizumi et al., 2025-04-25) found **M2D** best: UAR 0.693 on 3-class murmur detection. AST scored 0.631, BYOL-A 0.566 and BEATs 0.493. M2D fine-tuned reached UAR 0.713. This fits the project's weak frozen-AST result (0.590). M2D's code licence is a custom NTT licence (GitHub: "Other", in LICENSE.pdf, not read). BEATs (MIT) and OPERA (MIT) are permissive but did badly or were respiratory-only. HeAR is under Google's HAI-DEF terms, is trained on coughs and breathing, and has no heart results. CardioPHON claims to be the first public pretrained heart-sound model, but its licence and weights could not be confirmed.

### Cited Findings
- **Niizumi et al. 2025, "Assessing the Utility of Audio Foundation Models for Heart and Respiratory Sound Analysis"** (arXiv 2504.18004, 2025-04-25, NTT).
  - Setup: frozen encoder plus an MLP or 4-block transformer task head.
  - CirCor murmur results:

    | Model | W.acc | UAR | Present recall | Unknown recall | Absent recall |
    |---|---|---|---|---|---|
    | AST | 0.604 | 0.631 | 0.776 | 0.788 | 0.327 |
    | BYOL-A | 0.618 | 0.566 | 0.618 | 0.396 | 0.683 |
    | BEATs | 0.381 | 0.493 | 0.431 | 0.878 | 0.170 |
    | **M2D** | **0.737** | **0.693** | 0.676 | 0.525 | 0.879 |

  - Fine-tuned SOTA for comparison: Panah et al. 0.80/0.70; CUED 0.80/0.68; fine-tuned M2D 0.832/0.713.
  - OPERA-CT (respiratory-specific) underperformed general audio models on respiratory tasks and was not reported on CirCor.
  - CLAP, HeAR and CNN14 were not evaluated.
  - On the cleaner BMD-HS heart dataset, frozen BEATs reached accuracy 0.952 and F1 0.875. The authors note CirCor is noisier.
  - Evaluation code: nttcslab/eval-audio-repr (GitHub licence "Other"). The paper is CC BY-NC-ND 4.0.
  - Sources: [arXiv 2504.18004](https://arxiv.org/html/2504.18004v1); licence via the GitHub API, 2026-12-03.
- **Niizumi et al. 2024 (IEEE EMBC 2024)**, arXiv 2404.17107: fine-tuned M2D gives W.acc 0.832 and UAR 0.713 on CirCor murmur detection. Present/Absent/Unknown counts were 179/695/68. Reproduction code is in `nttcslab/m2d/app/circor`, which includes weights `m2d_vit_base-80x608p16x16-220930-mr7_enconly` (ViT-Base) and a copy of Walker et al.'s repo. — [arXiv 2404.17107](https://arxiv.org/abs/2404.17107); [GitHub nttcslab/m2d](https://github.com/nttcslab/m2d), README read through the GitHub API
- **M2D licence.** GitHub reports "Other"; the LICENSE file points to LICENSE.pdf, which was not read. — [GitHub nttcslab/m2d](https://github.com/nttcslab/m2d)
- **BEATs** is in microsoft/unilm, which is MIT licensed per the GitHub API. **CLAP** (LAION-AI/CLAP) code is CC0-1.0 per the GitHub API. Checkpoint licences may differ and were not checked.
- **PANNs CNN14** (qiuqiangkong/audioset_tagging_cnn) is MIT per the GitHub API.
- **OPERA** (evelyn0414/OPERA) is MIT.
  - Pretraining data: about 136K samples (440 h) of respiratory audio: UK COVID-19, COVID-19 Sounds, CoughVID, ICBHI, HF Lung, Coswara and others. No heart sounds are listed.
  - Features are 768-dimensional. — [GitHub OPERA](https://github.com/evelyn0414/OPERA)
- **HeAR** (google/hear on Hugging Face).
  - Terms: HAI-DEF terms of use, which must be accepted on login.
  - Input: 2-s, 16 kHz mono clips; output is a 512-dim embedding.
  - Architecture: ViT-L, which the page describes as too large for on-device use. It uses TF-Keras and was trained in JAX.
  - Training data: health-acoustic YouTube clips (coughs and breathing). Evaluations are on cough and spirometry datasets only, with no heart-sound results. — [HF model card](https://huggingface.co/google/hear)
- **CardioPHON** (Despotovic, Pocta, Zgank), arXiv 2511.04533 (2025-11-06); *Biomedical Signal Processing and Control* 113 (2026) 109047.
  - Self-supervised pretraining on six small and mid-sized heart-sound datasets, plus a quality-assessment model.
  - Claims "best ranking on the official leaderboard" of PhysioNet 2022 for the multimodal model, and total rank 4 for the unimodal model. The abstract gives no metric values.
  - Code is at git.lih.lu/vdespotovic/cardiophon, but the licence and weights were not visible.
  - A secondary aggregator says the backbone is BYOL-A on log-Mel with about 13k clips; this is unverified.
  - Sources: [arXiv 2511.04533](https://arxiv.org/abs/2511.04533); [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1746809425015587); [GitLab](https://git.lih.lu/vdespotovic/cardiophon)

### Inferences
- If one more frozen encoder is tried, **M2D (ViT-Base)** is the one with CirCor evidence.
  - Feature extraction for about 2,400 spot recordings should be feasible on CPU (ViT-Base), though slow. Parameter count and runtime were not checked.
  - Its frozen detection UAR (0.693) is still below the fine-tuned SOTA, and detection is easier than attribute prediction. Expect it to *match, not beat*, the handcrafted grid on attributes.
  - Its most plausible use is as extra features stacked with the existing grid. Check M2D's LICENSE.pdf first.
- The AdaBN fix for CNN14 is a reasonable diagnostic. Note that Niizumi did not report frozen CNN14 on CirCor, so there is no published target.
- HeAR is not a good fit:
  - Its terms require acceptance, which is an account step the user must do.
  - It is ViT-L and has no heart-sound training or evaluation.
- BEATs did worst on CirCor despite its MIT licence.
- CardioPHON is the most on-topic encoder, but its licence and weight availability must be confirmed by hand on the GitLab page or README before any plan relies on it.

### Gaps
- No frozen-feature CirCor results were found for CLAP, HeAR, CNN14 or CardioPHON's own embeddings, and none on attribute tasks for any encoder.
- M2D's LICENSE.pdf terms and CardioPHON's licence and weights were not read.
- "Frozen" in Niizumi 2025 means a trained MLP or transformer head, not a linear probe, so it is not identical to plugging embeddings into logistic regression.

---

## 5. Top CinC 2022 murmur entries: what drove their scores, and what transfers to attributes?

### Takeaway
The leading entries were all fairly simple spectrogram CNN/RNN models with class weighting and patient-level aggregation:
- HearHeart (Lu et al.): lightweight CNN, test 0.780.
- CUED (McDonald et al.): GRU plus parallel HSMMs, test 0.776.
- PathToMyHeart (Walker et al.): Dual Bayesian ResNet, test about 0.771.
- HearTech+ (Xu et al.): hierarchical multi-scale CNN plus quality-based label correction, 0.806 on *validation*.

The summary paper does not analyse which components mattered. The ideas that transfer to attributes are CUED's timing hypotheses, Xu's recording-quality filtering, and patient-level decision rules.

### Cited Findings
- **Challenge scale:** 87 teams, 779 entries, 40 officially ranked. The top individual murmur W.acc on hidden test was 0.780. The summary paper (2023-09-11) does not describe which techniques drove the top results. — [Reyna et al. 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- **HearHeart (Hui Lu et al.), CinC 2022 paper 165.**
  - Method: a lightweight CNN for murmurs and a random forest for outcome, with weighted cross-entropy.
  - Reported 0.780 hidden-test murmur score (1st) in a TUHH record. The CinC abstract gives 0.751, so the sources conflict. CV score was 0.793.
  - Sources: [TUHH record](https://tore.tuhh.de/handle/11420/15354); [CinC 2022 paper 165](https://www.physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-165.pdf)
- **CUED (McDonald et al.):** test W.acc 0.776; full details in section 1. — [PLOS Digit Health 2024](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000436)
- **PathToMyHeart (Walker, Krones, Kiskin, Parsons, Lyons, Mahdi), "Dual Bayesian ResNet".**
  - Method: overlapping log-mel spectrograms feed two binary Bayesian ResNets (present vs. rest; unknown vs. rest). A second model feeds their outputs plus demographics and signal features into XGBoost.
  - Hidden-test W.acc: 0.771 (arXiv) or 0.768 (CinC abstract); 4th place. — [arXiv 2305.16691](https://arxiv.org/abs/2305.16691); [CinC 355](https://cinc.org/2022/Program/accepted/355.html)
- **HearTech+ (Yujia Xu, Xinqu Bao, Hak-Keung Lam, Ernest Kamavuako).**
  - Method: a hierarchical multi-scale CNN, with recording-quality assessment using frequency-density distribution to correct labels on poor-quality segments.
  - Score: W.acc 0.806 on the *validation* phase (1st). The test-set score was not found. — [KCL news](https://nms.kcl.ac.uk/hk.lam/HKLam/index.php/89-latest-news/147-1st-place-in-the-challenges-2022); [KCL Pure](https://kclpure.kcl.ac.uk/portal/en/publications/hierarchical-multi-scale-convolutional-network-for-murmurs-detect/)

### Inferences
- The top teams sit within about 0.01 W.acc of each other on detection. No single "trick" is worth 0.075 there, and the same is likely for attributes.
- What transfers:
  1. **CUED's murmur-hypothesis HSMM as a timing feature.**
  2. **Quality-based exclusion or down-weighting of bad recordings**, as in Xu et al. This is cheap to try with pyPCG SQIs or the project's own segmenter confidence. It may help soft murmurs, which are easily masked by noise.
  3. **Patient-level aggregation rules.** CUED's "any recording positive" rule, Nogueira's maximum-severity rule, and Elola's decision rule are all cheap and could matter for grade, where the loudest spot defines it.
- Bayesian or ensemble CNNs need GPU-scale training and have already been shown to underperform here (0.564).

### Gaps
- No ablations from HearHeart or HearTech+ were retrieved, and Lu et al.'s exact architecture size was not visible.
- HearTech+ test-set score was not found. The HearHeart 0.780 vs 0.751 discrepancy is unresolved.

---

## 6. Ranked candidates, expected gain, and testability on ~600 children (smallest detectable difference about 0.075)

### Takeaway
Only one candidate has published attribute-level evidence large enough to be detectable here: the **Nogueira-style per-spot MFCC + tree ensemble + max-severity fusion** pipeline, if its 86–94% UMS is real and comparable. Every other candidate has expected gains (where any evidence exists) in the 0.01–0.04 range, which is below what this cohort can resolve. Those are better framed as robustness or secondary analyses than as headline tests.

### Cited Findings
(All numbers repeat sections 1–5; see the sources cited there.)
- Nogueira 2026 late-fusion grade UMS 93.81%, other attributes 85.56–86.97% (5-fold patient-level CV, 735 patients). — [arXiv 2611.03654](https://arxiv.org/html/2611.03654)
- Elola grade CV UAR 86.3%, test 80.4%, soft sensitivity 75.8% (1,007 patients). — [arXiv 2209.13385](https://arxiv.org/abs/2209.13385)
- Frozen M2D detection UAR 0.693 vs AST 0.631 (a +0.06 gap on detection). — [arXiv 2504.18004](https://arxiv.org/html/2504.18004v1)
- Voting ensemble +0.010 W.acc over the best single entry. — [Reyna 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- CUED grade-1 detection sensitivity 87.5%. — [McDonald 2024](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000436)

### Inferences
Expected gains below are my judgement unless a number is cited.

| Rank | Candidate | Evidence | Compute / data | Licence / code | How it plugs in | Expected gain; testable at 0.075? |
|---|---|---|---|---|---|---|
| 1 | **Replicate Nogueira: representative beat-aligned 3-s segment per spot (k-means + silhouette), 2–6 MFCCs, RF/XGBoost per spot, max-severity fusion** | CirCor, pediatric, attribute-level, 5-fold patient CV, UMS 85.6–93.8% (2026-08 preprint, no code) | CPU-trivial; uses the project's own segmenter for S1 alignment | No code; method fully described; XGBoost/sklearn are permissive | A new arm in the nested grouped CV, plus fusion-rule variants (max-severity vs. mean) applied to the existing grid features | Unknown, possibly large if the result is reproducible. **Yes, testable.** A failure to reproduce is also informative. Check cohort and task definitions first. |
| 2 | **Patient-level fusion rule: max-severity over spots for grade (and "any spot" for presence)** applied to the current per-beat model | Used by Nogueira (helped) and CUED; Elola uses a decision rule | Free | n/a | Swap the per-child aggregation of spot probabilities | Small to moderate on grade; probably **not** detectable alone. Cheap, and should be done anyway as part of #1. |
| 3 | **Tree ensembles (RF/XGBoost) on the existing 8×26 grid** | Nogueira's best models were trees on simple features | CPU-trivial | Permissive | Another classifier in the same CV | Small; may reduce, or may worsen, the overfitting gap. Likely below 0.075. |
| 4 | **Recording-quality weighting or exclusion** (pyPCG SQIs, or segmenter confidence) | Xu et al. label correction (detection, validation 0.806); Nogueira's noisy-segment finding | CPU-trivial | pyPCG licence unknown; can be computed by hand | Drop or down-weight low-quality spots or beats before aggregation | Small; could help soft murmurs. Below 0.075; report as secondary. |
| 5 | **CUED parallel-HSMM hypothesis likelihoods as timing features** | CirCor detection W.acc 0.776 test; holo/early/mid HSMMs; no timing accuracy published | CPU training of a small GRU is plausible (38 min, hardware unstated); torch 1.11 / Cython pins | ASL (academic non-commercial) | Run CUED on each spot and add per-hypothesis scores as features for the timing and shape tasks | Unknown for timing; only holo/early/mid are modelled. Timing classes are small, so likely **not** detectable. |
| 6 | **Frozen M2D embeddings stacked with the grid** | CirCor frozen detection UAR 0.693 (best of 4 encoders, 2025-04) | CPU feature extraction with ViT-Base, slow but one-off; 16 kHz input | Custom NTT licence (LICENSE.pdf, not read) | Pool embeddings per beat phase or spot, then PCA, then concatenate with the grid | Probably ≤ 0.03 on attributes, given that the frozen AST attempt failed. Not detectable. |
| 7 | **Ensemble of the existing LR + PLS-DA + PCA→LDA** | Ensembles add about 0.01 on detection (Reyna); Elola uses 15 nets | Free | n/a | Average the probabilities | About 0.01; not detectable. Good as a stability check. |
| 8 | **Mixup/Cutout-style augmentation (beat-level)** | Helped detection CNNs in one CirCor study (no numbers); SpecAugment did not | Matters mainly for neural models | n/a | Only if a neural arm is kept | Unknown; neural arms are already behind. Low priority. |
| 9 | **SSL pretraining (contrastive or masked) on unlabeled CirCor + PhysioNet 2016, or CardioPHON weights** | CirCor detection gains reported qualitatively (Listen2YourHeart 2022, SS-DPPN 2025, CardioPHON 2025–26) | GPU-scale for pretraining from scratch; CardioPHON weights may avoid that | CardioPHON licence unknown | Feature extractor, as in #6 | Unknown; not testable within compute limits except via ready-made weights. |
| — | HeAR, BEATs, OPERA, a new segmenter for S1 alone | HeAR has no heart data and needs a terms-gated account; BEATs did worst on CirCor; OPERA is respiratory only; no segmenter shown to beat about 0.89 S1 F1 under comparable labels | — | HAI-DEF / MIT / MIT | — | Not recommended. |

- Ordinal, focal or class-balanced losses and label smoothing are cheap to add to logistic regression (class weights, or an ordinal logit for Normal < Soft < Loud). There is **no PCG evidence**, so any test should be reported as exploratory. Expect at most small changes in soft-class recall.

### Gaps
- No public code exists for the top-ranked candidate (#1). Its cohort definition (735 patients versus this project's 568) and whether non-grade tasks include no-murmur patients need to be read from the full PDF before setting expectations.
- No CirCor evidence exists on ordinal losses, focal loss or label smoothing, or on CWT/wavelet, Shannon-energy, band-ratio or cycle-synchronous-averaging features for attributes.
- Licence text not confirmed for M2D (LICENSE.pdf), CardioPHON or pyPCG.
