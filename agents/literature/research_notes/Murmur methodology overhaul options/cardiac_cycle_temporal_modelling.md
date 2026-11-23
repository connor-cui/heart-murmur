# Cardiac-cycle / temporal structure modelling for murmur characterization (timing, shape, pitch, quality, grade)

Scope note. Searched 2026-11-18 (about 22 tool calls). Project context used for judgement: CirCor DigiScope v1.0.3, 4 kHz, four spots, expert S1/S2 `.tsv` files; current model mean-pools a frozen AST embedding over 10.24 s chunks; timing UMS 0.52 and shape UMS 0.53 (chance 0.25, murmur-present patients); in-house S1 detector F1 0.59 vs expert; CPU only, 5.8 GB RAM. All "Inferences" are mine, not the sources'.

## 1. Segmentation: state of the art (Springer LR-HSMM, Renna CNN-HSMM, RNN/BiGRU/U-Net segmenters, pyPCG); accuracy on CirCor; licences; CPU cost

### Takeaway
Published segmenters reach roughly 0.92-0.97 S1/S2 detection or frame-accuracy figures on PhysioNet-style data, far above the project's S1 F1 of 0.59. No source I found reports a clean, tolerance-based S1/S2 F1 on CirCor. The CirCor reference labels were themselves made by voting among Springer-HSMM, Renna-CNN and a third HSMM variant, so a Springer- or Renna-style segmenter is the "native" choice. All the candidates are cheap enough for CPU inference.

### Cited Findings
- CirCor segmentation provenance: the S1/S2 annotations were produced by voting among three machine algorithms (an HSMM, a deep CNN and an adaptive sojourn-time HSMM), then reviewed and corrected by human experts. The `.tsv` codes are 1=S1, 2=systole, 3=S2, 4=diastole (0 = unannotated). — [CirCor v1.0.3 on PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/); [v1.0.0 page](https://physionet.org/content/circor-heart-sound/1.0.0/)
- Renna, Oliveira and Coimbra, "Deep Convolutional Neural Networks for Heart Sound Segmentation", IEEE JBHI 2019 (doi 10.1109/jbhi.2019.2894222). An image-segmentation-style CNN produces emission probabilities for an HMM/HSMM. On PhysioNet 2016 it reports average sensitivity 93.9% and PPV 94.0% for S1/S2 detection, and claims to beat the state of the art (Springer). — [PubMed 30668487](https://www.pubmed.gov/30668487/)
- Springer LR-HSMM (Springer, Tarassenko, Clifford, IEEE TBME 2016): the reference MATLAB code is GPL-3.0 (README: "Copyright (C) 2016 David Springer ... GNU General Public License ... version 3"). It includes `runSpringerSegmentationAlgorithm.m`, the training scripts and a C Viterbi (`viterbi_Springer.c`). — [GitHub davidspringer/Springer-Segmentation-Code](https://github.com/davidspringer/Springer-Segmentation-Code)
- A commonly cited benchmark is an average F1 of 95.63% on a 10,172-recording dataset. The segmental-CNN arXiv paper attributes it to the Schmidt/Springer HSMM line (I did not open the original TBME paper to confirm the attribution). — [Segmental CNN, arXiv 1612.01943](https://arxiv.org/pdf/1612.01943v1.pdf)
- pyPCG (Müller, Hatvani, Koller, Goda; Physiological Measurement, Dec 2024) is a Python toolbox covering envelopes, peak detection and sorting, an LR-HSMM segmentation module (loads pretrained JSON models; its docs say internal training is "not recommended to use right now"), feature extraction and SQI. Best model: S1 detection F1 97.1%, MAE 10.8 ± 7.9 ms at a 30 ms tolerance, validated on a fetal set (50 × 1 min abdominal recordings) plus a filtered PhysioNet 2022 (CirCor) subset. It is benchmarked against Neurokit2 peak detection and the original Springer HSMM. — [arXiv 2408.12966](https://arxiv.org/html/2408.12966v1); [docs](https://pypcg-toolbox.readthedocs.io/en/main/validation.html)
- pyPCG code licence: GPL-3.0 (GitHub API). — [GitHub mulkr/pyPCG-toolbox](https://github.com/mulkr/pyPCG-toolbox)
- McDonald, Gales, Agarwal (Cambridge), PLOS Digital Health 3(11): e0000436, Nov 2024. A 3-layer BiGRU (hidden 60) on a log-spectrogram (50 ms Hann window, 20 ms hop, 0-800 Hz) outputs per-frame posteriors over five states: S1, systole, S2, diastole, murmur. Four parallel HSMMs then decode it. The paper gives no tolerance-based S1/S2 metrics on CirCor, only qualitative examples. Training took about 38 min on a T4 GPU, against 18 h 51 min for the top competitor. — [PLOS DH](https://journals.plos.org/digitalhealth/article?id=10.1371%2Fjournal.pdig.0000436)
- McDonald et al. code licence: "Available Source Licence (ASL)". It permits academic non-commercial use only and is explicitly "not an open-source licence". — [GitHub am2234/parallel-hsmm-murmur](https://github.com/am2234/parallel-hsmm-murmur)
- Alquran et al., PLoS One 2025 (e0320297): GRU, Bi-GRU and Bi-LSTM four-state segmenters. On CirCor (2,919 recordings), Bi-GRU reaches accuracy 92.5% and F1 91.8%, against Bi-LSTM 88.5/87.7 and GRU 86.3/85.3. By valve: MV 96.8%, TV 95.1%, PV 86.8%, AV 81.7%. PhysioNet 2016 Bi-GRU accuracy is 97.3%. No tolerance window or separate S1/S2 F1 is given, so these look like frame/state-level metrics. Training times are 1,000-7,000 min, hardware unstated. No code. The paper has internal inconsistencies (97.2 vs 97.3; 92.5 vs 92.6). — [PMC11996215](https://pmc.ncbi.nlm.nih.gov/articles/PMC11996215/)
- A Shannon-energy, noise-robust segmenter evaluated on CirCor plus an in-house set reports S1 boundary error of 0.28 ms (±0.02). I did not verify this against the full text. The figure is implausibly small for a 4 kHz signal (one sample is 0.25 ms), so treat it as unverified. — [PMC11469632](https://pmc.ncbi.nlm.nih.gov/articles/PMC11469632/)
- The Temporal-Framing Adaptive Network (transformer encoder plus Bi-LSTM, per-frame logits over four states, no prior on state duration) is another learned segmenter. Its numbers were not extracted. — [arXiv 2005.04426](https://arxiv.org/html/2005.04426)
- The McDonald et al. authors argue that an HSMM stage is needed because segmenters often fail to find S1/S2 under strong murmurs or noise. — [PLOS DH](https://journals.plos.org/digitalhealth/article?id=10.1371%2Fjournal.pdig.0000436)

### Inferences
- Metrics are not comparable across these papers. The figures mix tolerance-based event F1 (pyPCG, 30 ms), Se/PPV (Renna), and frame-state accuracy (Alquran). The project's S1 F1 0.59 should be re-scored under a stated tolerance (for example ±30 or ±50 ms, matched one-to-one) before it is compared with any of them.
- Because the expert labels came from voting among Springer-HSMM, Renna-CNN and an HSMM variant, running Springer's or Renna's family on CirCor should agree with the "expert" labels unusually well. Some of that agreement is circular.
- CPU feasibility: Springer HSMM inference (MATLAB/Octave or a Python port) and pyPCG are pure CPU and take seconds per recording. A McDonald-style BiGRU (3 layers, hidden 60, 20 ms hop, 0-800 Hz) has on the order of 10^5 parameters and can be trained on CPU in hours, not days. It fits comfortably in 5.8 GB.
- Licence: Springer and pyPCG are GPL-3 (fine to use, but any redistributed derivative code must stay GPL). McDonald's ASL code is fine for academic, non-commercial work only. Reimplementing the idea from the paper (CC BY 4.0) avoids the code licence.
- The expert `.tsv` files cover the public CirCor recordings, so the project can (a) train a segmenter on them and (b) run an "oracle segmentation" arm at test time. The oracle arm must be reported as privileged information, because deployment would not have expert labels.

### Gaps
- I found no paper reporting tolerance-based S1/S2 event F1 for Springer, Renna or pyPCG on CirCor specifically. pyPCG used a "filtered" PhysioNet 2022 subset, and I did not extract its separate numbers.
- I did not confirm whether every CirCor recording has full-length segmentation, or how many regions are labelled 0 (unannotated).
- The Renna 2019 code repository and its licence were not located.

## 2. Beat/cycle-level modelling, time-normalised cycles, per-beat classification plus aggregation (MIL): reported gains over whole-recording models

### Takeaway
The best-documented cycle-aware result on CirCor is McDonald et al.'s segmentation-plus-HSMM murmur detector: weighted accuracy 0.776 on the hidden test set, and it took First Prize after the top entry was disqualified. It was much cheaper to train and generalised better than many end-to-end entries. I found no controlled ablation that isolates the gain of cycle-level over whole-recording modelling for murmur attributes. The evidence for MIL is qualitative (localisation), not a measured accuracy gain.

### Cited Findings
- McDonald et al. 2024: hidden-test weighted accuracy 0.776, micro accuracy 0.763, macro F1 0.623. Training-set CV: weighted accuracy 0.798. On the "clean" subset (Unknown removed), AUROC 0.947, sensitivity 92.7%, specificity 83.2%. It was the second-highest score (0.004 below the top entry), and that entry was later disqualified, so this one received First Prize for murmur detection. The same pipeline won the outcome task (cost 11144). The authors say many end-to-end deep models overfit, with teams far worse on test than on train. — [PLOS DH e0000436](https://journals.plos.org/digitalhealth/article?id=10.1371%2Fjournal.pdig.0000436)
- McDonald et al. turn the clinician timing label into frame-level murmur supervision inside systole. Early-systolic labels the first 50% of systole as murmur, mid-systolic the middle 50%, and holosystolic the whole of systole. One parallel HSMM replaces the systole state with the murmur posterior, and others constrain where the murmur may sit (after S1, within systole). Diastolic murmurs are not modelled. — [PLOS DH e0000436](https://journals.plos.org/digitalhealth/article?id=10.1371%2Fjournal.pdig.0000436)
- Rohr et al. (Heart2Beat), PLOS Digital Health 3(3): e0000461, 2024. MIL-U-Net with softmax pooling over instances, trained from one weak label per recording and with no segmentation. A PANN variant uses adaptive max/avg/min pooling. Challenge test weighted accuracy was 0.714 (rank 12/40). Per-recording CV murmur accuracy was 0.784. Murmur activations concentrate in systole: on CirCor, per-phase "precision" of systolic-murmur activations tended toward 1.0. Handcrafted Springer-segmentation features did not improve CV performance. The paper has no pooling-function ablation and no conventional whole-recording baseline. — [PLOS DH e0000461](https://journals.plos.org/digitalhealth/article?id=10.1371%2Fjournal.pdig.0000461); [medRxiv](https://www.medrxiv.org/content/10.1101/2022.12.08.22283240v1.full)
- The UZ-ULPGC team used a U-Net segmenter to extract each cardiac cycle before classification. Their numbers were not retrievable (the IEEE page was empty). — [IEEE 10081854](https://ieeexplore.ieee.org/document/10081854/)
- Challenge 2022 overview (Reyna et al., PLOS Digital Health 2023): entries ranged from engineered clinical and statistical features to pure deep learning. — [PMC10495026](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10495026/)
- Nogueira et al. (arXiv 2611.03654) cut recordings into 3 s segments aligned to the start of S1. They select one representative segment per spot via KMeans plus silhouette, then build 4-branch spot models with patient-level late fusion (max-severity rule). See Q5 for numbers. — [arXiv 2611.03654](https://arxiv.org/html/2611.03654)
- A heart sound survey (arXiv 2301.09362) reports that, in the literature it reviewed, performance improved when segmentation information was incorporated. — [arXiv 2301.09362](https://arxiv.org/pdf/2301.09362)
- Aggregation sensitivity, from a non-segmentation model: Niizumi et al. averaged recording probabilities per patient instead of using the Present > Unknown > Absent rule. This raised W.acc and UAR for every model except M2D, which dropped. — [arXiv 2404.17107](https://arxiv.org/html/2404.17107v1)
- "The Vote Hides the Failure: Aggregation Choice and Noise Robustness in Heart Murmur Detection" (Ladislaus, Emmanuel, Buol; arXiv 2609.37161v2, CC BY-SA 4.0) is directly about aggregation choice. Its content could not be extracted (binary PDF). — [arXiv 2609.37161](https://arxiv.org/pdf/2609.37161)

### Inferences
- The McDonald label-to-mask rule is the most directly reusable idea for the project's weakest task. It converts the patient-level timing label into weak frame targets within systole. Murmur posteriors per time-normalised systole bin then yield timing (the occupied fraction of systole) and, combined with an envelope, shape.
- Per-beat modelling plus MIL fits the label structure well. Timing and shape labels are patient-level, but the murmur is most audible at one spot, so attention or max pooling across beats and spots should beat uniform mean pooling, which dilutes beats from spots where the murmur is inaudible. No published number confirms this for attributes.
- Time-normalising each cycle to fixed systole and diastole bins (for example 20 + 40 bins) removes heart-rate variation, which is large in pediatric data. Early, mid and holo then map to fixed bin ranges. No paper found reports this specific ablation for CirCor attributes.

### Gaps
- No controlled study found of per-beat vs whole-chunk modelling for CirCor timing or shape.
- The Reyna et al. overview was not mined for a tally of which top-10 teams used segmentation.
- The 2609.37161 aggregation paper's results are unknown.

## 3. Phase-specific representations (systole-only spectrograms, within-systole envelope/shape features, phase-pooled frame embeddings) and work explicitly targeting timing or shape

### Takeaway
I found no peer-reviewed paper that explicitly models within-systole envelope shape (crescendo, decrescendo, diamond, plateau) for CirCor with a reported per-class result. The clinical definitions map directly onto envelope descriptors, so an engineered systole-envelope feature set on time-normalised cycles is well motivated and the cheapest test available. It is still unvalidated in the literature.

### Cited Findings
- CirCor attribute definitions: timing (early, mid, late, holo for systolic or diastolic), shape (crescendo, decrescendo, diamond, plateau), pitch (high, medium, low), quality (blowing, harsh, musical), and grade (Levine I-VI; systolic grade is collapsed to I/VI, II/VI, III/VI in the data). Labels come from a single expert annotator. Most detected murmurs are plateau. — [CirCor JBHI 2022 / arXiv 2108.00813](https://arxiv.org/pdf/2108.00813v1); [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Clinical shape semantics: decrescendo is loudest early and falls; crescendo rises and peaks in mid or late systole; diamond rises to a peak then falls; plateau is roughly constant. Late systolic murmurs start after S1 and are crescendo. — [Practical Clinical Skills](https://learn.practicalclinicalskills.com/heart-murmur); [Wikipedia: Heart murmur](https://en.wikipedia.com/wiki/Heart_murmur) (teaching sources, not research)
- McDonald et al. produce a per-frame "murmur" state posterior at a 20 ms hop alongside S1, systole, S2 and diastole. This is a phase-specific representation from which timing can be read. — [PLOS DH e0000436](https://journals.plos.org/digitalhealth/article?id=10.1371%2Fjournal.pdig.0000436)
- Rohr et al. show weakly supervised frame-level murmurness concentrates in the labelled phase (systolic precision close to 1.0 on CirCor). This is evidence that frame-level outputs carry phase information without explicit segmentation. — [PLOS DH e0000461](https://journals.plos.org/digitalhealth/article?id=10.1371%2Fjournal.pdig.0000461)
- HS-Vectors (JBHI 2022) pool TDNN frame-level features with statistics pooling for abnormal-sound detection. The authors note their slicing "is not a segmentation (S1, systole, S2, diastole) but a simple slice". — [doi 10.1109/jbhi.2022.3227585](https://doi.org/10.1109/jbhi.2022.3227585)
- Fakhry and Brery (arXiv 2604.16563, Apr 2026) classify "four types of systolic murmurs" on CirCor using a multiresolution complex Gabor dictionary plus a ViT, processing "single or multiple murmur segments", and report 95.96% accuracy. The abstract does not name the classes (timing or shape?), the split, or the segmentation method. Unverified and not comparable. — [arXiv 2604.16563](https://arxiv.org/abs/2604.16563)
- An MDPI Applied Sciences 2024 paper (14(15):6825) on murmur quality with attention-based DNNs reports quality accuracy 68.8% and Harsh F1 73.9%, with some per-class timing and shape F1 in its tables (search snippet only; the page returned 403). — [MDPI 2076-3417/14/15/6825](https://www.mdpi.com/2076-3417/14/15/6825)

### Inferences
- A concrete, CPU-trivial feature set to test: per beat, take the expert or automatic S1/S2 boundaries and the systole interval [S1 end, S2 start]. Compute a band-limited envelope (for example a 100-400 Hz Shannon or homomorphic envelope, or murmur-band log energy) in N = 10-20 time-normalised bins. Then take the median across beats, per spot. From it derive the onset and offset fraction (timing), the argmax position, skewness, the rise and fall slopes and a flatness index (shape), and spectral centroid and bandwidth within systole (pitch). Feed these to a logistic regression or GBM, alone and concatenated with the AST embedding. This directly encodes the variables the labels describe. Mean-pooling a 10 s AST chunk cannot represent "where in systole" at all.
- Normalise the systolic envelope against the diastolic baseline, or against S1 and S2 energies. Otherwise loud S1 or S2 bleeding into the edge bins will look like decrescendo or crescendo. Trimming about 20-30 ms after S1 and before S2 helps.
- Shape labels are imbalanced (plateau dominant) and single-annotator. Expect a ceiling well below 1.0 even with perfect features.

### Gaps
- I found no published per-class shape results from envelope features on CirCor. Whether hand-crafted systole envelopes beat learned models for shape is untested in the literature I found.
- The MDPI quality paper's methods (whether it segments) and its full tables were not accessible.

## 4. Sequence models over frames or beats (CNN-BiGRU/LSTM, TCN, transformers over frame tokens) vs global pooling for heart sounds

### Takeaway
Recurrent frame-level models are the established best practice for segmentation and for the strongest cycle-aware murmur detector: a BiGRU at a 20 ms hop with an HSMM won CinC 2022. Global-pooling models with large pretrained encoders can match or beat it on murmur presence (M2D fine-tuned, W.acc 0.832, not the official test set). For presence, the evidence does not show sequence models beating global pooling. For timing and shape, which are intrinsically temporal, no direct comparison exists.

### Cited Findings
- On CirCor segmentation, Bi-GRU (accuracy 92.5%, F1 91.8) beats Bi-LSTM (88.5/87.7) and GRU (86.3/85.3). — [PMC11996215](https://pmc.ncbi.nlm.nih.gov/articles/PMC11996215/)
- McDonald et al.'s BiGRU plus parallel HSMM reaches test weighted accuracy 0.776 (First Prize). Its authors attribute its robustness to the RNN doing only segmentation, not end-to-end outcome prediction. — [PLOS DH e0000436](https://journals.plos.org/digitalhealth/article?id=10.1371%2Fjournal.pdig.0000436)
- Niizumi et al. (EMBC 2024, arXiv 2404.17107) fine-tune general audio encoders on 5 s segments (2.5 s stride for training, non-overlapping at test, resampled to 16 kHz), with a BN plus linear head. Segment logits are averaged per recording, then a Present > Unknown > Absent rule is applied per patient. Means over three splits: CNN14 W.acc 0.582 / UAR 0.548; BYOL-A 0.556 / 0.556; AST 0.654 / 0.672; M2D 0.832 / 0.713. All are fully fine-tuned; no frozen or linear-probe results are given. The paper uses its own splits of the public data, so it is not comparable to the challenge hidden test. Code is in nttcslab/m2d (circor folder; licence given as a PDF, NOASSERTION on GitHub) and needs a 24 GB GPU. — [arXiv 2404.17107](https://arxiv.org/html/2404.17107v1); [GitHub nttcslab/m2d](https://github.com/nttcslab/m2d)
- TFAN applies a transformer encoder plus Bi-LSTM over frames for four-state segmentation. — [arXiv 2005.04426](https://arxiv.org/html/2005.04426)
- Rohr et al.: frame-level MIL with softmax pooling gives systole-localised outputs, and also uses a PANN with global max/avg/min pooling. Test W.acc 0.714. — [PLOS DH e0000461](https://journals.plos.org/digitalhealth/article?id=10.1371%2Fjournal.pdig.0000461)

### Inferences
- For the project, fine-tuning AST or M2D is not feasible on CPU with 5.8 GB. A small BiGRU (McDonald scale) or a 1-D TCN over a 20 ms log-spectrogram, or over the AST token sequence, is feasible. A light attention pooling layer over frozen AST tokens is also feasible and is the smallest change to the current pipeline.
- The useful comparison for timing and shape is pooling over time vs pooling by phase or bin. Global mean pooling, which the current model uses, removes order by construction, which is a plausible reason timing and shape are the weakest tasks.

### Gaps
- No head-to-head for heart sounds of global pooling vs attention pooling vs sequence model on frozen pretrained features was found.
- I did not find a TCN-specific heart-sound result in this search.

## 5. Papers on CirCor murmur ATTRIBUTE prediction (timing, shape, pitch, quality, grade), especially ones using segmentation, with per-attribute numbers

### Takeaway
Only a handful of attribute papers exist, and every high number I found is non-comparable to the project's setting (patient-level, murmur-present only, macro recall). They either include the dominant no-murmur class, use recording-level splits that probably leak patients, or report segment-level accuracy. The closest methodological match (Nogueira et al., INESC TEC, same group as CirCor) uses S1-aligned 3 s segments and patient-level CV. Its UMS still includes a "Normal" class that is 85% of patients.

### Cited Findings
- Nogueira, Oliveira, Ferreira, Coimbra, Jorge, "Towards Automatic Heart Murmur Characterization from Multi-spot Phonocardiograms", arXiv 2611.03654 (the page header shows "26 Aug 2026", which conflicts with the ID; date unverified). Patient-level 5-fold stratified CV on 735 patients with all four spots. MFCC inputs (25 ms window, 10 ms hop, 300 frames) on one S1-aligned 3 s segment per spot. It is not stated whether S1 came from the expert files or automatic detection. UMS = macro recall.
  - Best late-fusion results (UMS / F1): timing 86.52 / 92.20 (RF/XGB); shape 86.47 / 91.95 (RF); pitch 85.56 / 91.60; grading 93.81 / 96.49; quality 86.97 / 92.02.
  - Multi-input CNN (UMS / F1): timing 78.26 / 71.90; shape 73.86 / 78.45; pitch 76.11 / 77.98; grading 78.16 / 78.76; quality 80.00 / 78.88.
  - Multi-input multi-output CNN: UMS from 72.59% (pitch) to 79.40% (quality).
  - Classes include "Normal" (625 of about 735 patients in every task). Timing: Normal 625, early 27, mid 18, holo 64. Shape: Normal 625, decrescendo 13, diamond 37, plateau 56 (no crescendo). Grading: Normal 625, soft 40, loud 70.
  - Minority-class recall: early-systolic 81.48% (late fusion) vs 62.96% (CNN); decrescendo 84.62% vs 61.54%; plateau 80.36% vs 64.29%.
  - No public code; available on request. — [arXiv 2611.03654](https://arxiv.org/html/2611.03654)
- Florea, Jiang, Mesgarani, Jiang (Columbia), "Exploring Finetuned Audio-LLM on Heart Murmur Features", arXiv 2501.13884 (Jan 2025). Qwen2-Audio (8.2B) with LoRA, set up as multiple-choice QA over 11 tasks, with an optional SSAMBA heartbeat/silence front-end. Reports accuracy (not macro): systolic timing 100, shape 99.7-100, pitch 99.7-100, quality 99.2-100, grading 33.4; diastolic grading 39.5-42.7; murmur W.acc 63.7 (no segmentation) / 75.6 (with segmentation). The split is a 75/25 class-stratified split of recordings, with no patient grouping stated. The authors note performance with and without the segmentation front-end is "comparable". — [arXiv 2501.13884](https://arxiv.org/html/2501.13884v1)
- Guo, Davenport (spelled "Darvenport" in the PDF), Peng, "Deep CardioSound", arXiv 2204.07420 (Apr 2022). Ensembled deep multilabel model over CirCor timing, pitch, grading, quality and shape. Reports segment-level sensitivity 0.990, specificity 0.999, F1 0.990, and patient-level accuracy 0.969. Per-attribute accuracies as quoted by Florea et al.: systolic timing 96.6, shape 96.3, grading 96.6, pitch 96.6, quality 96.5. I did not read the full text. — [arXiv 2204.07420](https://arxiv.org/pdf/2204.07420); [as tabulated in arXiv 2501.13884](https://arxiv.org/html/2501.13884v1)
- MDPI Applied Sciences 2024, 14(15):6825 (murmur quality, attention DNN): accuracy 68.8%, Harsh F1 73.9%. Timing and shape per-class F1 appear in its tables (snippet only). — [MDPI](https://www.mdpi.com/2076-3417/14/15/6825)
- McDonald et al. claim the method also characterises systolic murmur type and location. Their timing-to-mask scheme is in Q2. No per-attribute metrics were extracted. — [PLOS DH e0000436](https://journals.plos.org/digitalhealth/article?id=10.1371%2Fjournal.pdig.0000436)
- Fakhry and Brery 2026: "four types of systolic murmurs", 95.96% accuracy, classes and split unstated. — [arXiv 2604.16563](https://arxiv.org/abs/2604.16563)

### Inferences
- Comparability flags:
  - Nogueira's UMS includes an easy "Normal" class with recall near 1. If the minority recalls quoted (63-85%) were averaged with a Normal recall of about 0.99, a 4-class UMS of about 0.86 would follow. So their murmur-present-only timing UMS is probably around 0.75-0.8 for late fusion. That is my rough back-calculation, not a reported number.
  - Florea's 99-100% accuracies almost certainly include the dominant "nan"/no-murmur answer. With recording-level splits, the same patient's other spots can sit in both train and test. Treat them as non-comparable and likely optimistic.
  - Deep CardioSound's figures are segment-level or include absent patients, so they are likewise non-comparable.
- The most informative external benchmark for the project is Nogueira's per-class minority recalls (early-systolic, decrescendo, plateau), obtained from S1-aligned segments with patient-level CV. They suggest S1-aligned segment inputs with spot-specific models plus max-severity fusion are competitive. Their class sets differ from the project's (no late-systolic, no crescendo), so a direct comparison needs matching class definitions.
- Pitch is consistently the hardest attribute in Nogueira. Grading is hardest for audio-LLMs.

### Gaps
- No paper found reports CirCor attribute results restricted to murmur-present patients with a patient-level split and macro recall, which is the project's protocol. A truly comparable external number does not appear to exist.
- I could not verify Deep CardioSound's split or per-attribute table directly, or the MDPI paper's full results.

## 6. Practical: can frame-level AST tokens be mapped to S1/S2 phases; any published token-level, phase-aligned pooling of pretrained audio transformers?

### Takeaway
They can be mapped, but coarsely. AST's patch tokens step every 100 ms in time (16×16 patches, stride 10 on a 10 ms-hop fbank), not every 10 ms. A pediatric systole of about 200-300 ms therefore spans only about 2-3 token columns, each with a 160 ms receptive field and global self-attention context. I found no published use of phase-aligned pooling of pretrained audio-transformer tokens for heart sounds.

### Cited Findings
- AST (Gong, Chung, Glass, Interspeech 2021): a 128-bin log-mel fbank with a 25 ms window and 10 ms hop. 10.24 s gives 1024 frames, split into 16×16 patches with an overlap of 6 in time and frequency (stride 10). That yields 12 (frequency) × 101 (time) = 1212 patches plus [CLS]/[DIST] tokens. — [arXiv 2104.01778](https://arxiv.org/abs/2104.01778)
- In Niizumi et al., AST fine-tuned on 5 s CirCor segments reached W.acc 0.654 / UAR 0.672, below M2D (0.832 / 0.713). No token-level or phase pooling was reported. — [arXiv 2404.17107](https://arxiv.org/html/2404.17107v1)
- The search for pretrained audio-transformer tokens combined with S1/systole/S2/diastole pooling for PCG found nothing. The nearest items are HS-Vectors (statistics pooling of TDNN frames, not phase-aware), TFAN (a from-scratch transformer segmenter), Wav2Vec 2.0 frame embeddings used for classification, and an audio-LLM with an SSAMBA segmentation front-end. — [HS-Vectors](https://doi.org/10.1109/jbhi.2022.3227585); [TFAN](https://arxiv.org/html/2005.04426); [arXiv 2501.13884](https://arxiv.org/html/2501.13884v1)

### Inferences
- Mapping recipe: for time-column index j (0-100), the patch covers fbank frames [10j, 10j+16), i.e. about [0.10j, 0.10j+0.16] s plus the 25 ms window. Average the 12 frequency tokens per column to get a 101 × 768 time sequence. Assign each column the expert phase with maximum overlap, or weight it by overlap fraction. Then pool per phase (S1, systole, S2, diastole) or per time-normalised systole third. Concatenate [systole-mean, diastole-mean, systole-minus-diastole]. On CPU this needs only one extra forward pass that keeps the last-layer tokens (or a middle layer, which is often more local). Memory is about 1212 × 768 floats per chunk, which is trivial.
- Limits:
  - At 100 ms stride, early / mid / holo distinctions (thirds of a 200-300 ms systole, so 70-100 ms each) sit at or below one token step. Shape (within-systole envelope trajectory) is essentially unresolvable from AST tokens alone.
  - Self-attention mixes in context, so a "systole token" is not purely systolic.
  - The 4 kHz signal upsampled to 16 kHz leaves AST mel bins above 2 kHz empty.
  - Phase-pooled AST tokens are therefore more promising for pitch and quality (spectral and textural, systole-vs-diastole contrast) than for timing and shape.
- For timing and shape, a native-resolution path (a 10-20 ms hop envelope or log-spectrogram over time-normalised systole bins, or a small BiGRU with McDonald-style murmur masks) is better matched to the label semantics. Ranked by cost on this hardware (CPU, 5.8 GB):
  1. Expert-segmentation systole-envelope features plus GBM/LR (hours of work, seconds per patient).
  2. Phase-pooled frozen AST tokens (one re-extraction pass).
  3. A small BiGRU frame model with timing-derived murmur masks, trained on CPU.
  4. Improving the automatic S1 detector (pyPCG GPL or a Springer port) so the pipeline works without expert labels.
- Evaluate each with oracle (expert) vs automatic segmentation, so that segmentation error (current S1 F1 0.59) is separated from representation gains.

### Gaps
- No published phase-aligned pooling of AST, BEATs, M2D or other pretrained audio transformers on PCG was found. The value of this approach is untested.
- How local the deep-layer AST tokens remain for heart sounds is unknown. It would need a probing check, for example predicting the expert phase per token column.
