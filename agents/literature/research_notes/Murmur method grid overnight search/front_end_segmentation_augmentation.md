# Front ends, segmentation, aggregation, denoising, augmentation and encoders: a factor-level catalogue for the CirCor murmur grid

Scope note. This builds past the earlier notes in `research_notes/` (segmentation_and_encoders.md, cardiac_cycle_temporal_modelling.md, methods_worth_adding.md, representations_and_finetuning.md, pretrained_encoders.md). Those notes already cover Springer, Renna, pyPCG, the CUED parallel HSMM, the BiGRU segmenter, Niizumi's encoder table, HeAR, OPERA, BEATs, CardioPHON and licences. This note does not repeat those findings. It adds primary-source feature settings, new evidence on denoising, augmentation, aggregation and scattering, and new 2025–2026 items. **CPU cost** figures are my own estimates for this laptop (CPU only, 5.8 GB RAM, about 3,100 recordings of about 20 s each at 4 kHz, about 17 h of audio). They are marked "est." and are not measured. "Cheap" means minutes for the whole cohort. "Expensive" means hours.

## Q1. Which handcrafted feature families have evidence, and which settings matter?

### Takeaway
The best-documented handcrafted recipe is per-cardiac-state features: band power in 9 narrow bands from 25 to 400 Hz, 13 MFCCs per state, interval statistics and amplitude ratios, plus skewness and kurtosis per state, averaged over beats. It won PhysioNet 2016 together with a CNN. It is very close to the project's C-simple design, so the main untested axes are MFCC/cepstral, higher-order statistics, entropy and complexity per state, and the exact band edges. Wavelet scattering is the one "new" family with recent CirCor evidence: a training-free scattering model reaches W.acc 0.786 on detection, but plain scattering features scored only 0.481. In CinC 2022, pure handcrafted-feature entries ranked low on murmur detection (W.acc 0.53–0.63). None of them reports attribute (timing, shape, pitch, quality) results.

### Cited Findings
- **Potes et al. (PhysioNet 2016 winner, Philips)** resampled to 1,000 Hz, band-passed 25–400 Hz, removed spikes (Schmidt method) and segmented with Springer. Their 124 features were (a) 36 time-domain features: the mean and SD of RR, S1, S2, systolic and diastolic intervals, systole/RR, diastole/RR and systole/diastole ratios, the systole-to-S1 and diastole-to-S2 mean-absolute-amplitude ratios, and the skewness and kurtosis of amplitude in each of the 4 states; (b) 36 spectral features: the median power in 9 bands (25–45, 45–65, 65–85, 85–105, 105–125, 125–150, 150–200, 200–300, 300–400 Hz) × 4 states, from a Hamming-windowed DFT, averaged over cycles; (c) 52 MFCC features: 13 MFCCs × 4 states, averaged over cycles. The classifier was AdaBoost-abstain on decision stumps. A parallel CNN took each cycle split into 4 bands (25–45, 45–80, 80–200, 200–400 Hz), zero-padded to 2.5 s. The ensemble scored Se 0.9424, Sp 0.7781, overall 0.8602 on the hidden test (1st place). — [Potes et al., CinC 2016](https://moody-challenge.physionet.org/2016/papers/potes.pdf) (full text read)
- The search snippet for Potes et al. says the top ten selected features were MFCCs, and 59 of the 124 features were kept. I could not confirm the ranking table in the extracted text. — [Potes et al.](https://moody-challenge.physionet.org/2016/papers/potes.pdf) (snippet-level; unverified)
- **Melbourne Kangas (Monash), CinC 2022**, denoised with NMF separation into heart and noise (STFT window 512, hop 256, FFT 1024, KL divergence, sparsity 0.1, 20 bases each). They segmented with an age-aware HSMM (heart-rate priors: neonate 110–200 bpm, infant 70–200, child 60–170, adolescent 40–170). Features came from the whole recording and per state: (1) variance, skewness and kurtosis of the signal and its autocorrelation; (2) sample, Shannon, Rényi and Tsallis entropy; (3) total power, power ratios across 100–1000 Hz, 3 dB bandwidth, spectral quartiles and IQR, mean frequency, power centroid and maximum power; (4) 13 MFCCs plus log energy (25 ms window, 15 ms overlap), summarised by min, max, mean, median, mode, variance and skewness; (5) autocorrelation prominence, sinusoid correlation and Hjorth activity; plus PhysioNet 2016 winner features. mRMR selection performed best at about 50 features and plateaued around 40. RUSBoost on these features gave murmur W.acc 0.632 on the hidden test (29th of 41), better than their MFCC-BiLSTM (validation 0.460 vs 0.626). Fusing the two decreased CV performance. — [Imran et al., CinC 2022 paper 310](https://physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-310.pdf)
- **AIMS-LAB (Müller and Goda, the pyPCG authors), CinC 2022** resampled to 1 kHz, dropped the first and last second, applied coif5 SURE wavelet denoising and suppressed breathing (detail in Q4). They segmented by db6 level-4 wavelet → Shannon-entropy envelope (60 ms moving mean) → Hilbert phase zero-crossings, and compared this with a Springer HSMM. Per-state features: length, RMS, kurtosis, zero-crossing rate, HRV (RMSSD of S1 onsets), peak frequency in 5–30 and 45–70 Hz, energy ratio split at 35 Hz, spectral kurtosis, db6 level-1 wavelet energy, and the Lyapunov exponent (delay 5 ms, embedding dimension 3). Whole-recording features: kurtosis, energy ratios over 24–144, 144–200 and 200–500 Hz, and the maximum autocorrelation peak between 0.3 and 2.5 s. They took the mean and SD over beats, then the min, max, mean, median, variance and SD across a patient's recordings. With PCA (99% variance) or ANOVA top-110 features, then SVM or RF, the best validation murmur score was 0.574 (no official test score). — [Müller and Goda, CinC 2022 paper 280](https://physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-280.pdf)
- **lubdub (Ding, Li, Xu), CinC 2022** downsampled to 1 kHz, filtered 25–400 Hz (2nd-order Butterworth) and removed spikes in 500 ms MAA windows. A mel-spectrogram CNN was combined with "physician-inspired" per-state features in one network. Murmur W.acc was 0.525 (33rd of 40). Handcrafted plus spectrogram fusion did not rescue performance. — [Ding et al., CinC 2022 paper 065](https://physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-065.pdf)
- **Wavelet scattering (kymatio) with a 1D-CNN on CirCor (Zewail et al., arXiv 2303.11423 v2):** kymatio 1D scattering with **J = 4, Q = 2**, 500 Hz 5th-order Butterworth low-pass, and 4 s non-overlapping segments. Segment length mattered (F1 0.54 / 0.553 / 0.623 / 0.616 for 1 / 3 / 4 / 5 s), and overlapping segments "cause extreme over-fitting". The MFCC baseline used nFFT 128, hop 16, 10 coefficients. WST gave the best results. E1 (3-class, original labels): accuracy 74.4%, W.acc 78.1%, F1 62.3%, AUROC 82.1%. **Caveat:** recordings are treated "recording-wise and not patient-wise", and segments are split 70/15/15, so patient leakage is likely and the numbers are probably optimistic. — [arXiv 2303.11423](https://arxiv.org/pdf/2303.11423v2)
- **Scattering Transformer (Zewail, MEDI 2025, arXiv 2509.18424 v2):** scattering features per time segment, combined by parameter-free scaled dot-product attention (no backpropagation), then a quadratic-kernel SVM. Input: 8 kHz resampled, 5 s clips with 2.5 s overlap, a patient-level 75/25 split, minority oversampling and patient-level averaging of SVM logits. CirCor detection W.acc 0.786, UAR 0.697, Unknown recall 0.692. In the same table, M2D scores 0.832/0.713, CUED 0.80/0.68, AST 0.654/0.672, BYOL-A 0.556/0.556 and CNN14 0.582/0.548. The plain scattering baseline reached only W.acc 0.481. J and Q are not stated, and no runtime is reported. — [arXiv 2509.18424 HTML](https://arxiv.org/html/2509.18424v2)
- A 2025 bioRxiv preprint argues that MFCC alone is insufficient and combines WST with MFCC features. I found no head-to-head CirCor numbers. — [bioRxiv 2025.09.07.674773](https://www.biorxiv.org/content/10.1101/2025.09.07.674773.full.pdf) (search snippet only)
- The survey by Ren et al. reports that, in the literature it reviewed, performance improved when segmentation information was incorporated. — [arXiv 2301.09362](https://arxiv.org/pdf/2301.09362) (already cited in earlier notes; restated for context)

### Inferences
Candidate factor levels for the grid. Each family slots into the existing per-beat, phase-binned pipeline (median + IQR across beats). Costs are est.

| Family / factor | Levels worth testing | Evidence strength | CPU cost (est.) |
|---|---|---|---|
| Band edges for log band energy | (a) current 8 bands 25–2,000 Hz; (b) Potes 9 narrow bands 25–400 Hz; (c) hybrid: Potes 9 + 400–800 + 800–2,000 Hz; (d) mel-spaced 16 or 24 bands 25–1,000 Hz | Potes (2016 winner) uses 25–400 Hz only. Several CinC 2022 teams low-pass at 400–500 Hz. The Ballas augmentation study found a 250 Hz low-pass helpful (Q5). Pitch and harsh/musical quality may need >400 Hz, which is untested. | Cheap (seconds to minutes) |
| Number of phase bins | 26 (current) vs 4 (state means, Potes) vs 12 vs 52 | Potes uses 4 state means only. More bins should help shape and timing but add dimensions with about 350 children. | Cheap |
| MFCC per state | 13 MFCC (+Δ) × 4 states, beat mean (Potes); or 13 MFCC per phase bin | MFCCs were the top-ranked features in Potes (snippet). Monash used 13 MFCC + log energy, 25 ms window. | Cheap (librosa, minutes) |
| Higher-order amplitude statistics | Skewness and kurtosis per state; systole/S1 and diastole/S2 amplitude ratios | Potes and AIMS-LAB | Cheap |
| Interval features | RR, systole and diastole durations and ratios (mean, SD), HRV RMSSD | Potes and AIMS-LAB. These come free from the segmenter. | Free |
| Entropy | Sample, Shannon, Rényi, Tsallis entropy per state | Monash (with mRMR) | Sample entropy is O(n²): use only short systole windows or downsample; minutes to tens of minutes |
| Spectral shape | Centroid, quartiles, IQR, 3 dB bandwidth, spectral kurtosis, mean frequency per state | Monash and AIMS-LAB | Cheap |
| Autocorrelation and periodicity | Max autocorrelation peak in 0.3–2.5 s, Hjorth activity | Monash and AIMS-LAB. Doubles as a quality index (Q4). | Cheap |
| Nonlinear | Lyapunov exponent (delay 5 ms, dim 3), fractal dimension | AIMS-LAB only (weak entry). No attribute evidence. | Moderate (minutes to an hour) |
| Wavelet energy | db6 detail energies per level per state (DWT) | AIMS-LAB; pyPCG ships wavelet features | Cheap |
| Scattering (kymatio 1D) | J = 4, Q = 2 (Zewail); J = 6–8, Q = 8 (common audio default, unverified for PCG); time-averaged per phase bin | Plain scattering is weak on CirCor (0.481). Contextualised scattering reaches 0.786 for detection only. | Moderate: J = 8, Q = 8 on 17 h at 4 kHz with the numpy backend is probably tens of minutes to about 1–2 h; memory is fine if done per recording |
| Systole-only window | All features restricted to systole (trim 10–15% at the edges to avoid S1/S2 bleed) | Earlier note (cardiac_cycle_temporal_modelling.md) | Cheap |
| Feature selection | mRMR to 40–50 features; ANOVA top-k; PCA at 99% | Monash: plateau at about 40 features. The project already uses PCA/PLS. | Cheap |

- Pure handcrafted CinC 2022 entries reached only 0.53–0.63 W.acc on detection, below the CNN entries (about 0.78). Feature breadth alone did not win there. The project's own evidence (C-simple > AST) concerns attributes, which those teams never scored. Expect diminishing returns from adding families to an 835-dimensional vector with about 350 training children. Grid factors that *replace* (Potes bands vs current bands) are likely more informative than factors that *add* features.
- MFCCs computed at 4 kHz with a 25 ms window put about 40 mel filters over 0–2 kHz. With 26 ms frames, systolic murmurs give only about 10–15 frames per beat at pediatric heart rates. MFCC per *phase bin* is therefore noisy; per *state* (systole as a whole) is the safer level.

### Gaps
- No paper found that reports per-attribute (timing, shape, pitch, quality) results for any handcrafted family on CirCor. All evidence is detection or 2016 normal/abnormal.
- The Potes feature-ranking table was not readable in the extracted text.
- The J and Q used in the Scattering Transformer were not stated. No runtime figures for kymatio on PCG were found.
- No direct comparison of Shannon-energy, homomorphic and Hilbert envelopes *as classifier features* (as opposed to segmentation inputs) was found.

## Q2. Segmentation options beyond those already catalogued

### Takeaway
The earlier notes already cover Springer, Schmidt, pyPCG, CUED, BiGRU, Renna and TopSeg. New this pass: a wavelet-plus-Shannon-entropy envelope peak picker (AIMS-LAB, 2022) as a cheap no-training baseline, and an age-dependent heart-rate prior for the HSMM (Monash, 2022), which matters for a pediatric cohort. Denoising helps when applied *only* to the input of the segmenter (Q4). The project's trained LR + ordered decoder (S1 F1 0.89) is already in the published pediatric range. Segmenter variants are worth adding to the grid mainly as robustness levels, not as expected gains.

### Cited Findings
- **WT-SE peak picker:** db6 level-4 detail → Shannon-entropy envelope smoothed with a 60 ms moving mean → Hilbert instantaneous phase; positive-slope zero-crossings mark sound events. Events are refined by an RMS centroid, merged when too close, and labelled S1 or S2 by a "systole shorter than diastole" rule. Boundaries sit where RMS falls below 60% of the centroid value. The authors also trained a Springer HSMM for comparison. No F1 was reported in the extracted text. — [Müller and Goda, CinC 2022 paper 280](https://physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-280.pdf)
- **Age-aware HSMM heart-rate priors** (neonate 110–200, infant 70–200, child 60–170, adolescent 40–170, young adult 40–130 bpm). — [Imran et al., CinC 2022 paper 310](https://physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-310.pdf)
- **Denoising the segmenter input** (Wiener spectral subtraction) improved downstream PhysioNet 2016 classification from 0.827 to 0.850 when features were still computed on the raw signal (Q4). — [Asmare et al., KU Leuven](https://lirias.kuleuven.be/retrieve/657793)
- The CinC 2022 entry "Murmur Mia!" used the Springer-Segmentation-Python port. — search snippet for [CinC 2022 accepted papers](https://cinc.org/2022/Program/accepted/241.pdf) (not opened)

### Inferences
Segmentation factor levels:

| Level | Description | Expected S1 agreement | CPU cost (est.) |
|---|---|---|---|
| S0 expert | CirCor .tsv (oracle; report as such) | 1.0 by definition | Free |
| S1 current | Trained per-20 ms LR + ordered decoder (D42) | 0.89 | Already built; seconds per recording |
| S2 LR + age prior | S1 plus age-specific duration and heart-rate priors in the decoder (Monash ranges) | Unknown; likely small change | Cheap |
| S3 Springer LR-HSMM (pyPCG pretrained) | No CirCor training | Unknown on CirCor (earlier gap) | Cheap (seconds per recording, about 10–30 min total) |
| S4 WT-SE peak picker | No training | Likely below S1 | Cheap |
| S5 denoise → S1 | Spectral subtraction on the segmenter input only; features from raw audio | Unknown | Cheap |
| S6 no segmentation (fixed windows) | Negative control | n/a | Free |

- S3 and S4 measure how much the expert-trained segmenter matters. S5 is the one segmentation variant with published (2016) evidence of a downstream gain.

### Gaps
- No F1 on CirCor for WT-SE or for age-prior HSMMs was found.
- No study found that ties segmenter error to attribute-classification error.

## Q3. Aggregation across beats and across spots

### Takeaway
Aggregation choice measurably changes results. Niizumi's ablation shows that averaging probabilities across recordings instead of the "any Present" rule changes W.acc by -0.04 to +0.03 depending on the encoder, and UAR by up to +0.06. A 2026 workshop paper shows that the aggregation rule can flip noise-robustness conclusions. For beats, the published handcrafted pipelines use the beat mean (Potes) or mean + SD (AIMS-LAB). The project's median + IQR is already more robust. Untested levels include percentiles, trimmed mean and quality-weighted beats.

### Cited Findings
- **Niizumi et al. (arXiv 2404.17107):** segment logits are averaged within a recording; the patient label is Present if any recording is Present, else Unknown if any is Unknown, else Absent. Averaging patient probabilities across recordings instead gave CNN14 0.611/0.604 (vs 0.582/0.548 with the rule), BYOL-A 0.569/0.598 (vs 0.556/0.556), AST 0.673/0.705 (vs 0.654/0.672) and M2D 0.796/0.684 (vs 0.832/0.713) in W.acc/UAR. — [arXiv 2404.17107 HTML](https://arxiv.org/html/2404.17107v1)
- **"The Vote Hides the Failure" (Ladislaus, Emmanuel, Buol; GlobalSouthAI @ NeurIPS 2026, arXiv 2609.37161 v2):** compares HMS-Net and BiLSTM pipelines under each model's native aggregation and under majority vote. Under salt-and-pepper noise, HMS-Net's native aggregation degraded much less than majority vote. BiLSTM's majority-vote accuracy rose after noise-augmented training although its per-window predictions did not improve. The authors conclude that "noise-robustness conclusions can depend as much on evaluation choices as on the models themselves". Only the abstract was read; the dataset and numbers were not visible. — [arXiv 2609.37161](https://arxiv.org/abs/2609.37161)
- **Monash (CinC 2022)** fused per-recording probabilities with voting rules such as the "mean probabilistic maximum" (mean over outputs, then argmax). — [CinC 2022 paper 310](https://physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-310.pdf)
- **AIMS-LAB** summarised beats as mean and SD per state, then took min, max, mean, median, variance and SD across a patient's four recordings, i.e. symmetric pooling across spots rather than concatenation. — [CinC 2022 paper 280](https://physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-280.pdf)
- **Potes** used the mean over beats for both spectral and MFCC features. — [Potes 2016](https://moody-challenge.physionet.org/2016/papers/potes.pdf)
- **Scattering Transformer** averaged SVM logits across a patient's clips. — [arXiv 2509.18424](https://arxiv.org/html/2509.18424v2)

### Inferences
Aggregation factor levels:

| Axis | Levels | Notes | Cost |
|---|---|---|---|
| Across beats | mean; median; median + IQR (current); 10/50/90th percentiles; 20% trimmed mean; mean + SD (AIMS-LAB); quality-weighted mean (weights from a per-beat SQI such as envelope periodicity or systolic/diastolic energy outlier score) | Percentiles help grading (the loudest beats) and quality. The trimmed mean protects against beats that the segmenter got wrong. | Cheap |
| Across spots (features) | concatenation in fixed AV/PV/TV/MV order (current, 4 × 835); symmetric pooling (min/max/mean/SD across spots, AIMS-LAB style, which is invariant to spot order and halves the dimensions); max-energy-spot only; concatenation + symmetric summary | Symmetric pooling reduces dimensions by 4× and could ease variance-limited fitting (D36 learning curve). Concatenation keeps location information, which matters for most-audible location. | Cheap |
| Across spots (decisions) | per-spot model + mean probability; + max probability; + "any present" rule; + learned stacker (LR on the 4 spot probabilities) | Niizumi shows these change results by several points, and the direction depends on the model. | Cheap |

- Because attribute labels are patient-level, per-spot models need spot-level targets (the earlier audibility head found no effect). Feature-level aggregation is therefore the more natural grid axis for C-simple.

### Gaps
- No PCG paper was found that compares beat-level percentiles, trimmed means or quality weighting.
- The full text of 2609.37161 (dataset, effect sizes) was not read.

## Q4. Denoising, signal quality and discarding poor recordings

### Takeaway
The clearest evidence warns against denoising: applying any of four denoisers (three spectral-subtraction variants and wavelet thresholding) before feature extraction *lowered* PhysioNet 2016 performance, because murmurs were removed as noise. Applying them only before segmentation, with features taken from raw audio, *raised* it (0.827 → 0.834–0.850). For the grid: "denoise the segmenter input only" is a sensible level, and "denoise the feature input" is a likely-harmful control. Quality indices are better used as covariates or beat weights than as hard exclusion, because exclusion biases the cohort.

### Cited Findings
- **Asmare, Woldehanna, Janssens and Vanrumste (KU Leuven), "Can Heart Sound Denoising be Beneficial in Phonocardiogram Classification Tasks?"**, PhysioNet 2016 data and challenge scoring. Experiment I (denoise, then segment and extract features from denoised audio) gave the following Se / Sp / score:

  | Configuration | Se | Sp | Score |
  |---|---|---|---|
  | No denoising | 0.967 | 0.687 | 0.827 |
  | Magnitude spectral subtraction | 0.788 | 0.793 | 0.791 |
  | Power spectral subtraction | 0.808 | 0.813 | 0.811 |
  | Wiener spectral subtraction | 0.755 | 0.847 | 0.801 |
  | Wavelet thresholding | 0.788 | 0.793 | 0.791 |

  In Experiment II (denoise for segmentation only, features from the original signal), scores were 0.834, 0.839, 0.850 (Wiener best: Se 0.960, Sp 0.740) and 0.840 (wavelet). — [Asmare et al.](https://lirias.kuleuven.be/retrieve/657793) (full text read)
- **AIMS-LAB breathing suppression (CinC 2022):** the signal is expanded (threshold −25 dB, ratio 7) and high-passed at 200 Hz (10th order). An RMS envelope is used as an amplitude-reduction factor when the envelope spectrum shows a breathing periodicity (0.5–1 Hz vs 1–2 Hz for heart sounds). A compressor (−25 dB, ratio 5) then follows. They also applied coif5 SURE wavelet denoising and dropped the first and last second of each recording, which "in most cases" contained equipment noise bursts. They found the suppression most useful before segmentation. — [CinC 2022 paper 280](https://physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-280.pdf)
- **NMF heart/noise separation** (Monash): 20 bases each, KL divergence, sparsity 0.1, trained from a reference database of clean heart and noise sounds. It was used before feature extraction in their best (handcrafted) model, whose test W.acc was only 0.632. — [CinC 2022 paper 310](https://physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-310.pdf)
- **Spike removal** (Schmidt-style): split into 500 ms windows, flag a window whose maximum absolute amplitude exceeds 3× the median, and zero the spike between surrounding zero-crossings. Used by Potes (2016) and lubdub (2022). — [Potes 2016](https://moody-challenge.physionet.org/2016/papers/potes.pdf); [CinC 2022 paper 065](https://physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-065.pdf)
- **Quality classification without segmentation:** across 7,893 recordings, ten quality features were used. The degree of periodicity alone gave 73.1% binary accuracy, the top five features 92%, and a 3-class scheme about 85.7%. — [PMC7929673](https://pmc.ncbi.nlm.nih.gov/articles/PMC7929673) (search snippet; full text not read)
- **Noise-only segments in CirCor:** Zewail et al. relabelled noise-only segments. In 3-class detection, Unknown-class recall rose from 18.6% to 78.0%. This was segment-level, with likely patient leakage. — [arXiv 2303.11423](https://arxiv.org/pdf/2303.11423v2)
- **CardioPHON** uses a quality-assessment stage to drop recordings below a minimum quality before classification. — [arXiv 2511.04533](https://arxiv.org/html/2511.04533v1) (abstract-level)

### Inferences
Denoising and quality factor levels:

| Level | Applied to | Expected effect | Cost |
|---|---|---|---|
| None (current) | – | baseline | – |
| Trim first/last 1 s | features and segmenter | removes equipment bursts; cheap | Free |
| Spike removal (500 ms MAA rule) | features and segmenter | standard in 2016/2022 pipelines | Cheap |
| Wiener spectral subtraction | segmenter input only | +0.02 in the 2016 evidence | Cheap (STFT; minutes) |
| Wavelet thresholding (coif5/db6, SURE) | segmenter input only | similar | Cheap |
| Either denoiser | feature input | likely harmful (murmurs removed): negative control | Cheap |
| Breathing suppression | segmenter input | plausible for crying or breathing children | Cheap to moderate |
| Quality index as a feature (periodicity, autocorrelation peak, fraction of beats rejected by the decoder) | classifier input | lets the model discount bad spots | Cheap |
| Beat rejection by SQI (drop beats whose duration or energy is an outlier) | beat pooling | complements median/IQR | Cheap |
| Spot exclusion when SQI < threshold | spot pooling | risky: changes the cohort; use only with symmetric pooling that tolerates missing spots | Cheap |

### Gaps
- No CirCor-specific denoising ablation was found. The KU Leuven evidence is PhysioNet 2016 (mostly adults, normal/abnormal).
- No evidence on how denoising affects *pitch* or *quality* attributes, which depend on high-frequency content and are the most at risk.

## Q5. Augmentation for small, imbalanced PCG datasets

### Takeaway
PCG-specific evidence says generic audio augmentation is risky. Pitch shift, time stretch and noise injection hurt in one 2022 study. In a 2023–2024 SSL study, high-pass filtering, large scaling and strong noise hurt, while low-pass filtering and random flip helped. SpecAugment helped CNN14 a lot on CirCor (W.acc 0.374 → 0.582) but did not help M2D. PCGmix (segment, reassemble and interpolate beats) beat generic time-series augmentation on a 2016-scale set. For the project's linear models on beat-pooled features, audio augmentation adds little. The relevant analogue is beat resampling: bootstrapping beats within a recording to create jittered feature vectors.

### Cited Findings
- **Zhou et al., BMC Med Inform Decis Mak 22 (2022), "domain-specific" PCG augmentation:** pitch shifting, time stretching or compressing, noise injection, vertical flipping and random colour filters *negatively* impacted performance. Horizontal spectrogram flipping was best, and time and frequency masking also did well. Noise injection can mimic murmurs. — [BMC MIDM 10.1186/s12911-022-01942-2](https://bmcmedinformdecismak.biomedcentral.com/articles/10.1186/s12911-022-01942-2) (search snippets only; the full text was blocked, so numbers are unverified)
- **Ballas et al., arXiv 2312.00502 v5 (augmentations for SSL PCG representations):** data from PhysioNet 2016, PhysioNet 2022 (3,163 recordings), Pascal, Ephnogram and FPCGDB, all resampled to 2 kHz in 5 s windows. The table below gives Cohen's d on out-of-distribution micro-F1 (trained on PhysioNet 2022, tested on PhysioNet 2016). The low-pass filter (250 Hz pass, 300 Hz stop) appeared in the best model for every downstream task. The best PhysioNet 2022 recipe was low-pass vs (random flip p = 0.7 + scale 1.0–1.5). Time stretch, pitch shift, masking and cropping were *not* tested. The effect sizes come from a single OOD setting, and the paper is internally inconsistent about the noise type. — [arXiv 2312.00502 HTML](https://arxiv.org/html/2312.00502v5)

  | Augmentation | d |
  |---|---|
  | Random flip (reverse + invert, p = 0.5) | +1.80 |
  | Low-pass 500 / 750 / 250 Hz | +1.33 / +1.28 / +1.26 |
  | Scale 1.0–1.5 | +0.21 |
  | Noise ±0.01 | +0.12 |
  | Reverse alone, inversion alone | ≈ 0 |
  | High-pass 250 / 500 / 750 Hz | −0.21 / −0.11 / −0.47 |
  | Scale 0.5–2.0 | −0.40 |
  | Noise ±0.1 | −0.33 |
- **SpecAugment on CirCor (Niizumi et al.):** frequency/time mask widths were CNN14 20/200, BYOL-A 20/50, AST 40/100 and M2D 0/0. Without SpecAugment, W.acc/UAR were CNN14 0.374/0.374 (vs 0.582/0.548 with it), BYOL-A 0.536/0.524 (vs 0.556/0.556) and AST 0.670/0.617 (vs 0.654/0.672). For AST, W.acc fell slightly and UAR rose. Preliminary M2D runs showed no benefit. No mixup was used. — [arXiv 2404.17107 HTML](https://arxiv.org/html/2404.17107v1)
- **PCGmix (Susič, Gradišek, Gams; IEEE JBHI 2024, doi 10.1109/JBHI.2024.3458430)** segments PCG recordings and reassembles them with interpolation. On 851 normal/abnormal recordings it was "superior to the compared state-of-the-art time-series augmentation". With limited data, it matched no-augmentation models trained on 31–69% larger datasets. — [Informatica / CAS catalogue record](https://katalog.lib.cas.cz/KNAV/EdsRecord/cmedm,39255074) (abstract-level; JBHI full text not read)
- **Warning example, Valaee and Shirani (Diagnostics 2025, CirCor, MiniROCKET):** used Gaussian noise, pitch shift, time shift and STFT time warp, plus 0–20 ms time and frequency masks. They report W.acc 79.8% → 99.7% with augmentation, but augmented copies were included in *both* train and test, test sets were tiny (47 groups), and reported figures are inconsistent across tables. This is leakage, not evidence for augmentation. — [PMC12523318 via Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12523318/fullTextXML)
- **Segment-length and overlap effects:** in Zewail et al., overlapping training segments caused "extreme over-fitting" (with a segment-level split). — [arXiv 2303.11423](https://arxiv.org/pdf/2303.11423v2)
- **Naive minority oversampling hurt patient-level grading** (Nogueira 2026). — already in `methods_worth_adding.md`; not re-verified here.

### Inferences
Augmentation factor levels. Apply augmentation only to training folds, and never create test copies.

| Level | Applies to | Evidence | Attribute risk | Cost |
|---|---|---|---|---|
| None (current) | – | – | – | – |
| Beat bootstrap: resample beats with replacement within a recording, recompute median/IQR, K = 5 copies per training recording | linear models on pooled features | Analogue of PCGmix (beat-level recombination); no direct PCG evidence for linear models | Low: labels unchanged | Cheap (features are already per beat) |
| PCGmix-style beat reassembly with interpolation | neural models | PCGmix (JBHI 2024) | Low | Cheap |
| Random flip (reverse + invert, p = 0.5) | neural models | Ballas d = +1.80 | **High for timing and shape**: time reversal turns crescendo into decrescendo and early into late. Use only for presence. | Cheap |
| Low-pass augmentation at 250–750 Hz | neural models | Ballas | Medium for pitch and quality | Cheap |
| Gain scaling 1.0–1.5 | all | Ballas small positive | **Grading risk** (loudness label) unless features are relative | Cheap |
| SpecAugment (frequency 20 / time 50–200 frames) | spectrogram CNNs | Niizumi: large gain for CNN14 | Frequency masks may hide pitch cues | Cheap |
| Pitch shift, time stretch | – | Zhou 2022: harmful | Pitch shift corrupts the pitch label; stretch changes heart rate and intervals | Do not include, or include only as a negative control |
| Noise injection | – | harmful or mixed (Zhou; Ballas at strong levels) | Can mimic murmurs | Negative control only |
| Mixup | neural models | no PCG evidence found | Unclear for ordinal and attribute labels | Cheap |

### Gaps
- No PCG evidence on mixup, or on any augmentation for attribute labels (timing, shape, pitch, quality, grade).
- Zhou 2022 numbers could not be read (paywall and captcha). PCGmix's exact effect sizes were not read.

## Q6. Pretrained or self-supervised encoders usable on CPU (new items beyond the earlier notes)

### Takeaway
Since the earlier notes, the new evidence is mostly cautionary. A NeurIPS 2026 controlled benchmark (CardioSSL) finds that SSL helps only when labels are scarce (+9 balanced-accuracy points at 10% labels, none at full labels), and that strong in-distribution AUROC (0.94–0.95) collapses to chance (0.49–0.52) on CirCor transfer. SS-DPPN (Oct 2025) claims a cardiac-audio foundation model but gives no CirCor numbers and no confirmed weights. The training-free Scattering Transformer (W.acc 0.786) beats frozen AST (0.654) on CirCor detection and is the cheapest "encoder" level. No new permissively licensed heart-sound foundation model with CirCor results was found for 2026.

### Cited Findings
- **CardioSSL (Fonya, Aman, Uiso, Gatimu, Emmanuel, Mukamakuza; NeurIPS 2026 poster)** compares SimCLR, BYOL, MAE, DINO and JEPA against a randomly initialised encoder and a supervised CNN, all with the same backbone and protocol. All conditions scored 0.938–0.954 AUROC in-distribution but 0.49–0.52 on CirCor transfer; training within CirCor reached 0.636. At 10% labels, JEPA and MAE gained +9.44 and +8.89 balanced-accuracy points over the control. No method significantly beat the control at full supervision, and the supervised CNN matched the transformer control. Code and weights are not stated. — [NeurIPS 2026 virtual page](https://neurips.cc/virtual/2026/162724)
- **SS-DPPN (arXiv 2510.10719, Oct 2025):** dual-path (1D waveform + 2D spectrogram) contrastive pretraining with a hybrid loss and a prototypical-network classifier. It claims state of the art on four cardiac audio benchmarks and about 3× label efficiency. Pretraining data, size, CirCor numbers and weights are not given on the abstract page. — [arXiv 2510.10719](https://arxiv.org/abs/2510.10719)
- **Scattering Transformer:** training-free; W.acc 0.786 / UAR 0.697 on CirCor detection (patient split). In the same table: AST 0.654/0.672, CNN14 0.582/0.548, BYOL-A 0.556/0.556. — [arXiv 2509.18424](https://arxiv.org/html/2509.18424v2)
- **Niizumi per-encoder CirCor table** (fine-tuned, 16 kHz resampled, 5 s windows): CNN14 0.582/0.548, BYOL-A 0.556/0.556, AST 0.654/0.672, M2D 0.832/0.713. — [arXiv 2404.17107 HTML](https://arxiv.org/html/2404.17107v1)
- **Audio foundation models for heart rate on CirCor (arXiv 2505.20745, May 2025)** benchmarked six speech and audio encoders. An in-house CLAP audio encoder beat the baseline for heart-rate estimation. This is a heart-rate task, not murmurs. — [arXiv 2505.20745](https://arxiv.org/html/2505.20745v1) (search snippet)
- **CardioPHON** was published in BSPC 2026 (earlier notes cover its weights at git.lih.lu and its BYOL-A backbone). — [arXiv 2511.04533](https://arxiv.org/abs/2511.04533v1)

### Inferences
Encoder factor levels (frozen features → the same linear back end as C-simple):

| Level | Licence (from earlier notes unless stated) | Evidence on CirCor | CPU cost (est.) |
|---|---|---|---|
| None (handcrafted only; current) | – | C-simple 0.636–0.647 primary | – |
| Kymatio 1D scattering, phase-binned | BSD-3 (kymatio; not re-verified) | plain scattering weak (0.481 detection); contextualised 0.786 | Tens of minutes to about 2 h |
| Scattering + parameter-free attention + SVM (Zewail recipe) | reimplementation | 0.786 detection | Same as above plus seconds |
| AST frozen (already run) | BSD-3 | project: C-ast 0.555 | 5.4 h (measured, REPORT §9) |
| CNN14 + AdaBN, 20–1,950 Hz (already run, D43) | CC-BY 4.0 | project 0.500 | about 1 h (est.) |
| CardioPHON frozen (BYOL-A, 3,072-d) | check the repository | unknown on attributes | Probably under 30 min (BYOL-A is small) |
| OPERA-CE (EfficientNet-B0) | MIT | no CirCor attribute numbers; respiratory pretraining | About 10–30 min |
| BEATs, HeAR, CLAP, wav2vec2 | MIT / HAI-DEF / various | BEATs frozen 0.381 W.acc (earlier note); others untested | 0.5–2 h each |

- CardioSSL's "chance on CirCor transfer" result and the project's own C-ast < C-cycle result agree: frozen general or SSL representations are unlikely to beat the phase-binned handcrafted features on attributes at this data size. In a large grid, encoders should get few levels (scattering + CardioPHON at most). The C-ast result already covers AST.
- CardioSSL's low-label gain (+9 points at 10% labels) suggests SSL could matter for the rarest attribute classes (Mid timing n = 12). This is untested, and SSL pretraining is GPU-scale, so it does not fit an overnight CPU grid.

### Gaps
- CardioSSL's in-distribution dataset and its exact external cohort were not clear from the page. Code availability is unknown.
- SS-DPPN weights and licence were not found.
- No 2026 heart-sound encoder with released weights *and* CirCor attribute results was found.
- Kymatio's licence and PCG runtimes were not verified in this pass.
