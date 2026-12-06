# Pretrained audio embeddings, random-convolution time-series classifiers and small neural models as frozen, beat-synchronous feature families for CirCor murmur characterization (CPU only)

Scope note: "Shown" means a cited paper reports it. Anything under Inferences is my reasoning or estimate and has not been run. Project facts come from the repository files named inline.

## Q1. MiniRocket / MultiRocket / Hydra / QUANT on PCG: published results, CPU runtime, and use on beat-aligned envelopes or band-energy curves

### Takeaway
No peer-reviewed, leakage-free result exists for any ROCKET-family or QUANT method on PhysioNet 2016 or 2022 heart sounds. The only CirCor MiniRocket paper put augmented copies in train and test, so it is not evidence. These methods are still the cheapest new family to try. aeon's BSD-3 versions run in minutes on CPU, and they fit naturally on the project's fixed-length, beat-aligned band-energy curves. That is where they would act on shape and timing.

### Cited Findings
- MiniRocket keeps "essentially the same accuracy" as ROCKET while running up to 75x faster on larger datasets. It trains and tests on all 109 UCR datasets in under 10 minutes. The abstract gives no hardware detail. — [Dempster et al., arXiv 2012.08791](https://arxiv.org/abs/2012.08791)
- QUANT uses one feature type, quantiles over fixed (dyadic) intervals, with an off-the-shelf classifier. It matches the most accurate interval methods and claims state-of-the-art accuracy on 142 UCR datasets, with total train plus test under 15 minutes on a single CPU core. — [Dempster et al., arXiv 2308.00928](https://arxiv.org/abs/2308.00928)
- Hydra (competing random convolutional kernels, a dictionary-style method) is "faster and more accurate than the most accurate existing dictionary methods" and can be combined with ROCKET variants to raise accuracy further. — [Dempster et al., arXiv 2203.13652](https://arxiv.org/abs/2203.13652)
- MultiRocket adds pooling operators and the first-difference series. At its default 50,000 features it is about 10x slower than MiniRocket. MultiRocket-Hydra is the strongest Hydra combination in the 2023 bake-off. — [MultiRocket, arXiv 2102.00457](https://arxiv.org/pdf/2102.00457); [Bake-off redux, arXiv 2304.13029](https://arxiv.org/pdf/2304.13029)
- A 2025 study ensembling Hydra and QUANT on large MONSTER datasets reports both are competitive while training in under an hour. — [arXiv 2512.06666](https://arxiv.org/pdf/2512.06666)
- The CirCor MiniRocket paper (Valaee and Shirani, *Diagnostics* 2025) passes Mel spectrograms through a ViT and then MiniRocket, with 10 random augmentations per four-recording set. The project's earlier review found augmented copies in both train and test. — [Diagnostics 15(19):2471](https://mdpi.com/2075-4418/15/19/2471); [PMC12523318](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12523318/); project review in `reports/Murmur method grid overnight search.md`
- A search for ROCKET on PhysioNet 2016 found no paper. — search on 2026-12-06 (no hit; see Gaps)
- Licences. The authors' reference repositories `angus924/minirocket`, `angus924/hydra` and `angus924/quant` are **GPL-3.0**. aeon and sktime are **BSD-3-Clause** (GitHub license API, checked 2026-12-06). — [aeon](https://github.com/aeon-toolkit/aeon); [sktime](https://github.com/sktime/sktime); [minirocket repo](https://github.com/angus924/minirocket)
- aeon's MiniRocket declares `capability:multivariate` and multithreading, so an 8-band curve can enter as one 8-channel series. The project's earlier review notes that MiniRocket rejects unequal-length input. — [aeon source, _minirocket.py](https://github.com/aeon-toolkit/aeon/blob/main/aeon/transformations/collection/convolution_based/_minirocket.py); [aeon MiniRocket docs](https://www.aeon-toolkit.org/en/stable/api_reference/auto_generated/aeon.transformations.collection.convolution_based.MiniRocket.html)
- Project evidence on beat-level cost: with the D42 finder there are about 36 beats per recording. A per-beat instance matrix (about 600 children x 4 spots x 36 beats) made the MIL cells take more than 35 CPU-minutes each, unfinished, so they were cut. — `docs/decisions.md` (D46 amendment 3)

### Inferences
- **Recommended input (not raw audio).** Use the existing D42 S1/S2 marks to build, per spot, the **median beat curve** of each of the 8 band envelopes. Resample S1-onset to S2-onset and S2-onset to the next S1-onset separately, to a fixed length such as 64 + 96 samples. This is the existing 26-bin representation at finer resolution. The result is an 8-channel x 160-sample series per spot, 4 spots per child, so about 2,400 short series. A second variant takes the IQR curve or the 90th-percentile curve as extra channels. Raw 20 s, 4 kHz audio (80,000 samples) would ignore the cardiac alignment the project's gains come from, and it costs about 500x more per series.
- **Cost estimate.** MiniRocket on 2,400 series of 8 x 160 is a small UCR-sized problem, so the transform should take seconds to a few minutes. QUANT on the same data, with about 8 channels x a few hundred quantiles, should be similar. Hydra and MultiRocket are a few times slower and still under an hour. These are estimates scaled from the UCR timings above, not measurements.
- **Why it could help attributes.** QUANT's interval quantiles directly encode *where in systole* energy sits (early, mid, late, holosystolic) and how it rises or falls (crescendo, decrescendo, plateau, diamond). The 26 fixed bins encode this coarsely. MiniRocket's dilated kernels capture slopes and shapes at several time scales. Pitch and quality depend more on the band layout than on temporal shape, so expect less there.
- **Nested-CV recipe.** MiniRocket kernels and biases are fitted on data (`fit` picks bias quantiles from the training series). Either refit inside each inner training fold, or use a fixed random state with biases drawn from a public or unlabelled pool, such as non-cohort children, so the transform becomes unsupervised and cacheable. Concatenate with the phase-band block after per-block standardisation. Use a block-weighted ridge or L2-LR (about 10,000 MiniRocket features per spot against n of about 470 per training fold needs strong penalties), and tune the block weight in the inner loop. Average at least 3 kernel seeds inside each fold, using common random numbers across configurations, as the grid report already requires.
- **Licence choice.** Use aeon (BSD-3), not the authors' GPL-3 reference code, if the project code might be shared under a permissive licence.

### Gaps
- No published PCG result (PhysioNet 2016, 2022, or any murmur attribute) for MiniRocket, MultiRocket, Hydra or QUANT under a patient-level split. All four papers report only UCR/UEA-style benchmarks.
- No reported CPU timing on heart audio or on band-energy curves. It has to be measured.
- The QUANT abstract does not say which datasets the 15-minute figure covers, beyond the benchmark set.

## Q2. Frozen pretrained audio models on CPU: which were tested on heart sounds, gains over MFCC baselines, licences, and the 4 kHz sample-rate problem

### Takeaway
Frozen general-audio encoders do poorly on CirCor murmur presence. Frozen M2D reaches UAR 0.693, but its licence is restricted. AST reaches 0.631, and BEATs (0.493) and BYOL-A (0.566) are weaker. Linear probes of OPERA-CT and Audio-MAE reach a macro AUROC of only about 0.67. CLAP was best in a preliminary CinC 2025 comparison, with no numbers given. HeAR has never been tested on heart sounds. No paper compares these encoders with an MFCC baseline on CirCor, and none tests a murmur attribute. All 16 kHz models get 4 kHz audio upsampled, which leaves the 2 to 8 kHz half of their input empty.

### Cited Findings
- **Frozen encoders on CirCor murmur (3-class), Niizumi et al. 2025.** Encoders were frozen, with an MLP or 4-block transformer head:

  | Model | W.acc | UAR |
  |---|---|---|
  | M2D | 0.737 | 0.693 |
  | AST | 0.604 | 0.631 |
  | BYOL-A | 0.618 | 0.566 |
  | BEATs | 0.381 | 0.493 |

  BEATs did well on BMD-HS (accuracy 0.952) but failed on CirCor. The paper states "No heart sound foundation model is publicly available." — [Niizumi et al., arXiv 2504.18004](https://arxiv.org/html/2504.18004)
- **Fine-tuned encoders on CirCor murmur, Niizumi et al. 2024.** All parameters were trained. M2D: W.acc 0.832, UAR 0.713. AST: 0.654, 0.672. CNN14: 0.582, 0.548. BYOL-A: 0.556, 0.556. Recordings were converted to 16 kHz, with 5 s segments (2.5 s stride in training). Segment logits were averaged per recording, followed by an "any recording Present" patient rule. M2D from random initialisation scored only 0.595 / 0.536. — [Niizumi et al., arXiv 2404.17107](https://arxiv.org/html/2404.17107v1)
- **wav2vec 2.0**, pretrained and fine-tuned on CirCor (Panah and Hines, EUSIPCO 2023): W.acc 0.80, UAR 0.70. This needs a GPU-scale pretraining and fine-tuning run. No frozen-feature result was found. — [EUSIPCO 2023 PDF](https://eurasip.org/Proceedings/Eusipco/Eusipco2023/pdfs/0001010.pdf); summarised in [arXiv 2404.17107](https://arxiv.org/html/2404.17107v1)
- **OPERA-CT and Audio-MAE, Biermann et al., CinC 2025.** Official 2022 splits, macro AUROC on CirCor murmur:
  - Linear probe: OPERA-CT 0.673, Audio-MAE 0.671.
  - Fine-tuning: 0.757 and 0.744.
  - In-corpus continued pretraining + linear probe: 0.688 and 0.756.
  - Continued pretraining + fine-tuning (Audio-MAE): about 0.84.
  - CirCor outcome stays at 0.57 to 0.64 throughout.
  - "LP alone is insufficient for heart sound analysis."
  - No preprocessing or resampling details were reported beyond PhysioNet 2016 being resampled to 2 kHz.
  - Preliminary runs: "HeAR performed comparably to Audio-MAE and OPERA-CT in LP but showed smaller gains after FT. CLAP achieved the highest performance across all downstream tasks in both LP and FT." No CLAP numbers and no CLAP variant were given.
  - Continued pretraining and fine-tuning need training the transformer (GPU-scale).
  — [Biermann, Han, Mascolo, CinC 2025-253](https://cinc.org/archives/2025/pdf/CinC2025-253.pdf)
- **Training-free wavelet scattering + parameter-free attention + quadratic SVM** ("Scattering Transformer"): CirCor murmur W.acc 0.786, UAR 0.697, on 8 kHz-resampled 5 s clips. It used the authors' own 75/25 patient split, so the comparison with published numbers is not like-for-like. Plain scattering alone reached W.acc 0.481. No runtime was reported. — [arXiv 2509.18424](https://arxiv.org/html/2509.18424v2)
- **HeAR**: ViT-L masked autoencoder, 16 kHz mono, 2 s clips, 512-dimensional embedding. It is governed by the Health AI Developer Foundations terms. Its evaluation covered health acoustic events, cough and spirometry, not heart sounds. The model card says it is "too large for on-device deployment". — [HeAR model card](https://developers.google.com/health-ai-developer-foundations/hear/model-card); [HeAR paper, arXiv 2403.02522](https://arxiv.org/abs/2403.02522)
- **CardioPHON** (2025/2026, *BSPC* 113:109047) is self-supervised on six heart-sound datasets. It is the first publicly released pretrained heart-sound model, by its own claim. Its multimodal version ranked first on the official 2022 leaderboard, and its audio-only version ranked first among unimodal entries. The abstract page does not give architecture, sample rate, weight licence or attribute results. — [arXiv 2511.04533](https://arxiv.org/abs/2511.04533v1)
- **YAMNet** has been used as a frozen backbone for multichannel CAD heart sounds, with 1024-dimensional pooled embeddings and early fusion. No CirCor or murmur-attribute result was found. No PCG benchmark of VGGish or OpenL3 was found. — [Curtin PReMI paper](https://ddfe.curtin.edu.au/yurong/PReMI.pdf)
- **No MFCC baseline.** None of the encoder papers above reports an MFCC + linear baseline on the same CirCor split. — [arXiv 2504.18004](https://arxiv.org/html/2504.18004); [arXiv 2404.17107](https://arxiv.org/html/2404.17107v1); [CinC 2025-253](https://cinc.org/archives/2025/pdf/CinC2025-253.pdf)
- **Licences** (GitHub license API, 2026-12-06, plus licence files):

  | Model | Repository | Licence |
  |---|---|---|
  | BEATs | microsoft/unilm | MIT |
  | MS-CLAP | microsoft/CLAP | MIT |
  | LAION-CLAP | LAION-AI/CLAP | CC0-1.0 |
  | OPERA | evelyn0414/OPERA | MIT |
  | EAT | cwx-worst-one/EAT | MIT |
  | PANNs | qiuqiangkong/audioset_tagging_cnn | MIT |
  | EnCodec (code) | facebookresearch/encodec | MIT |
  | DAC | descriptinc/descript-audio-codec | MIT |
  | Kymatio | kymatio/kymatio | BSD-3 |
  | Audio-MAE | facebookresearch/AudioMAE | Conflict: LICENSE file is CC BY-NC 4.0, README says CC-BY 4.0. Treat as non-commercial. |
  | M2D | nttcslab/m2d | Separate LICENSE.pdf, not read. The project already excluded M2D for licence reasons (`docs/decisions.md`, D9 and line 519). |

  Weight licences on Hugging Face can differ from code licences. I checked code repositories only. — [unilm](https://github.com/microsoft/unilm); [MS-CLAP](https://github.com/microsoft/CLAP); [LAION-CLAP](https://github.com/LAION-AI/CLAP); [OPERA](https://github.com/evelyn0414/OPERA); [EAT](https://github.com/cwx-worst-one/EAT); [AudioMAE](https://github.com/facebookresearch/AudioMAE); [m2d](https://github.com/nttcslab/m2d); [encodec](https://github.com/facebookresearch/encodec); [DAC](https://github.com/descriptinc/descript-audio-codec)
- **Project CPU cost.** AST pads every input to 10.24 s, and smoke timing was 1.0 to 1.2 s per chunk on 12 threads. M's full AST extraction took 5.4 h on CPU. Project frozen-encoder arms: C-ast 0.555, M-CNN14 0.357 (cause understood, D27), CNN14 with AdaBN 0.500. — `docs/decisions.md:50`; `REPORT.md:39, 357`; `reports/Murmur method grid overnight search.md`

### Inferences
- **Sample rate.** CirCor's 4 kHz audio has nothing above 2 kHz. A 16 kHz model with a 0 to 8 kHz mel front end (AST, BEATs, CNN14, HeAR, CLAP) sees about 75% of its mel range as near-zero or resampling noise. That is a strong distribution shift and a likely partial cause of the poor frozen results. Candidate mitigations, none tested in a cited heart paper:
  1. Upsample and accept the shift. This is the published default in Niizumi's papers and the BEATs cycle paper.
  2. Add low-level noise or high-pass "dither" to the empty band.
  3. The "speed-up" trick: play the 4 kHz samples as 16 kHz, a 4x time compression that maps 0 to 2 kHz onto 0 to 8 kHz. This distorts timing and pitch relations, so it is a poor fit for the timing and pitch labels.
  4. Prefer models with configurable or low-rate front ends: scattering at native 4 kHz, or the project's unfinished 750 Hz CNN14 variant.
- **CPU cost estimate for ~2,400 recordings x 20 s (about 13.3 h of audio).**
  - From the project's AST figure (about 1 s per 10 s forward pass), ViT-B-class models (AST, BEATs, EAT, Audio-MAE, OPERA-CT, CLAP audio towers) should take roughly 1.5 to 6 h for one pass per recording.
  - HeAR (ViT-L, 2 s clips, about 24,000 clips) is likely several hours or more. Unmeasured.
  - CNN14 and YAMNet/VGGish are CNNs and should be faster.
  - EnCodec and DAC encoders are small convolutional encoders and should also be fast.
  - All of these are estimates.
- **Order of plausibility.** Given the CirCor evidence, the frozen encoders worth one cheap control each are a CLAP model (MS-CLAP or LAION-CLAP: permissive licences and the only "best" signal, though preliminary) and OPERA-CT (MIT, health-audio pretraining, published CirCor LP number). BEATs has already failed frozen on CirCor in a published paper, and the project grid already rates AST, CNN14 and BEATs as "already run or weak". HeAR is low priority: custom terms, the largest compute, untested on heart, and only "comparable" in Biermann's preliminary LP. EnCodec/DAC tokens and YAMNet/VGGish have no heart-murmur evidence, and YAMNet/VGGish's roughly 1 s windows are too coarse for phase pooling.
- **Fine-tuning is out.** The two strongest CirCor routes, wav2vec2 pretraining plus fine-tuning and Audio-MAE continued pretraining plus fine-tuning, need training the transformer. They are out of scope on this laptop.

### Gaps
- No CLAP, EAT, HeAR, EnCodec/DAC or YAMNet/VGGish numbers on CirCor exist in public form. Biermann gives CLAP and HeAR only qualitatively.
- No paper reports a frozen encoder against an MFCC or handcrafted baseline on the same CirCor split.
- No paper measured how upsampling 4 kHz audio to 16 kHz affects heart-sound embeddings.
- CardioPHON's weight licence, sample rate and attribute performance were not on the abstract page. The guessed repository `dsuedholt/cardiophon` returned "Not Found".
- The Hugging Face weight licences for BEATs, EAT, OPERA and the CLAP checkpoints were not checked individually.
- The OPERA benchmark itself (respiratory tasks) was not checked for any heart task.

## Q3. Phase-pooled embeddings: pooling frame embeddings within systole and diastole instead of over the whole clip

### Takeaway
Direct evidence is thin. One 2025 CirCor study found that beat-aligned (cycle-normalised) input **helped frozen BEATs + k-NN** (AUROC 0.657 to 0.701) but **hurt a CNN trained from scratch** (0.795 to 0.754). I found no paper that pools frame embeddings separately within systole and diastole. The project's own phase-band result is the strongest argument that phase pooling matters.

### Cited Findings
- Heart-cycle normalisation (chunks of 10 or 12 complete S1-to-S1 cycles, time-stretched to a fixed length, patient-grouped 10-fold CV on 816 CirCor patients) reported these AUROCs:

  | Model | Fixed-length windows | Cycle-normalised |
  |---|---|---|
  | BEATs (frozen) + k-NN | 0.657 | 0.701 |
  | CNN trained from scratch | 0.795 | 0.754 |

  The authors blame stretching artefacts and losing 48% of the audio, since chunks without enough annotated cycles were dropped. BEATs input was resampled to 16 kHz. — [arXiv 2507.07058](https://arxiv.org/html/2507.07058v1)
- Elola et al.'s grading CNN used **non-aligned** 3 s windows, not beat-aligned ones. — [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2)
- Niizumi et al. pooled 5 s segment logits by averaging, so they did no phase pooling. — [arXiv 2404.17107](https://arxiv.org/html/2404.17107v1)
- The project recorded that mean-pooled frozen AST "discards where the murmur sits in the cardiac cycle". It cited McDonald et al. (CUED, the 2022 murmur winner) and Nogueira (S1-aligned segments beat random ones) as support for cycle-aligned representations, but found "no published attribute ablation". — `docs/decisions.md:172`
- The project's next-actions list in the gaps report already declares an S1-aligned systole/diastole frame-pooling arm for CNN14 and AST. — `reports/Murmur characterization gaps refresh.md` (row 10)

### Inferences
- **Recipe that costs one forward pass per recording.**
  1. Run the encoder once on the whole recording, or on overlapping windows. Keep frame or patch tokens with their time stamps rather than the pooled clip vector.
  2. Assign each token to a phase using the D42 S1/S2 marks (S1, systole, S2, diastole), or to the 4 to 12 coarse phase bins already in the grid.
  3. Mean-pool within each phase per beat. Then take the median and IQR across beats, the same as the handcrafted block.
  4. Reduce each phase block with PCA fitted inside the training fold (for example 768 to 32 dimensions per phase), then concatenate with the 4-spot phase-band features.
- **Time resolution decides feasibility.** Paediatric systole lasts only a few hundred milliseconds. Models whose token stride is about 100 ms or finer (AST-style 10 ms-hop patches, codec frames, or a CNN's earlier feature map) can be phase-pooled. CNN14's final map (about 32x downsampled) and 1 s-window models (YAMNet, VGGish, HeAR's 2 s clips) cannot. They would need per-beat crops instead. I have not verified the exact token strides here, so treat them as approximate.
- **Per-beat crops are expensive.** About 36 beats x 2 phases x 2,400 recordings is about 170,000 forward passes. With AST's 10.24 s padding at about 1 s each, that is roughly 48 h. Only small models (CNNs, scattering, codecs) are affordable that way.
- **Wavelet scattering (Kymatio, BSD-3) is the natural "embedding" for phase pooling.** It is training-free, runs at native 4 kHz with no upsampling, has an adjustable time support, and has one leakage-free-ish CirCor presence result (W.acc 0.786 with attention + SVM, own split). Pooling first- and second-order coefficients per phase is directly comparable to the phase-band block.

### Gaps
- No paper pools frame embeddings within cardiac phases and reports the effect.
- No phase-pooling result exists for any murmur attribute.
- The 2507.07058 comparison is presence-only, uses k-NN, and confounds alignment with time-stretching and data loss.

## Q4. Small CNNs on beat-aligned spectrograms trained on CPU, knowledge distillation from C-simple, and mean-teacher SSL with unlabelled CirCor children

### Takeaway
Elola's grading network is tiny and CPU-trainable: about 33,000 parameters using separable convolutions, 15-model ensemble. In their hands, separable convolutions beat a regular CNN of about 312,000 parameters on UMS (86.3% vs 82.7%). Its inputs were 3 s, 0 to 800 Hz log-mel windows, not beat-aligned. Mean teacher has one detection-level result (murmur score 0.82 with unlabelled PhysioNet 2016). I found no PCG paper that distils from a handcrafted or linear teacher, and no small-CNN or SSL result for timing, shape, pitch or quality.

### Cited Findings
- Elola et al. (CirCor grading; 1,007 patients for 10-fold CV, plus a 442-patient hidden test):
  - Input: 3 s non-overlapping windows; log-mel with 25 ms Hamming windows, 50% overlap, 512-point FFT, **0 to 800 Hz**, 32 mel bands, so a 32 x 239 matrix per window.
  - Network: residual network with SepConv layers, squeeze-and-excitation (r = 8) and global average pooling to 64 features. "Separable convolutions reduced the number of trainable parameters (≈33,000)". Regular convolutions (≈312,000) gave a similar F1 (81.6% vs 82.1%) but a lower UMS (82.7% vs 86.3%), mostly through soft-murmur sensitivity.
  - Training: 15 epochs, Adam; 15 models on 14/15 subsets with different seeds.
  - Results: UMS 86.3% in CV, 80.4% on the hidden test.
  — [Elola et al., arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2); [abstract](https://arxiv.org/abs/2209.13385)
- Mean teacher on labelled PhysioNet 2022 plus unlabelled PhysioNet 2016: murmur score 0.82, AUC 0.90, described as comparable to fully supervised models. Presence only. Only the abstract and snippets were read. — [Luo et al., *Sensors* 2024, 24(20):6646](https://www.mdpi.com/1424-8220/24/20/6646); [PMC11511235](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11511235/)
- SSL helped CirCor-scale heart models only with few labels. At full supervision there was no gain, and out-of-distribution CirCor transfer was near chance (0.49 to 0.52). — [NeurIPS 2026 CardioSSL](https://neurips.cc/virtual/2026/162724), as summarised in `reports/Murmur method grid overnight search.md`
- Project CPU facts:
  - The 0.13 M-parameter CNN trains in 1 to 6 minutes per fold.
  - Its 5-seed ensemble scored 0.617, +0.026 over M (fix B, not shown).
  - A declared 2-D time-frequency CNN measured 1.3 s per batch of 32 (about 1.7 min per epoch), which exceeded the 45-min-per-fold budget.
  - Earlier small CNNs scored 0.56 to 0.62, against C-simple's 0.647.
  — `reports/Murmur method grid overnight search.md`; `docs/decisions.md:242`
- Project segmenter provenance: the D42 finder for outer fold k is trained on the other folds plus CirCor children outside the four-spot cohort. Those children are therefore already used, but only for segmentation, never for attribute labels. — `reports/Murmur method grid overnight search.md`

### Inferences
- **Beat-aligned SepConv recipe.**
  - Input per spot: the log-mel (0 to 800 Hz, plus a second 0 to 2 kHz channel for pitch and quality) of one beat, cut S1-onset to the next S1-onset and resampled to a fixed width (for example 32 x 64). Alternatively, the median-beat spectrogram across beats, which is far fewer training items.
  - Network: Elola-style about 33k-parameter SepConv-SE-ResNet, one head per task, class-weighted loss, 5 to 15 seeds.
  - As a **frozen feature family**: take the 64-dimensional GAP embedding from a network trained only on the inner training fold, pool it per beat as median + IQR, and concatenate it with the phase-band features in the linear model. Training must be repeated per (outer, inner) fold, or the embedding leaks.
  - Cost scales with the project's CNN: minutes per fold, so a 5x5 nested run with 5 seeds is hours, not days. Estimate only.
- **Distillation from C-simple.** Train the small CNN on C-simple's out-of-fold soft probabilities, computed *inside* each outer training fold, mixed with the true labels. The aim is to smooth the CNN's targets for rare classes (12 to 24 children). The teacher must be fitted only on inner-training rows, or the student sees leaked labels. I found no PCG evidence for this, so it is speculative. Its likely benefit is variance reduction for the CNN arm, not beating C-simple, since the student learns to mimic it.
- **Mean teacher with the ~350 non-cohort children.** It is feasible on CPU because the CNN is tiny. Unlabelled children enter only the consistency loss, and only within training folds. Their audio is already safely used by the segmenter. Augmentations must not change attribute labels: no time reversal, pitch shift or gain on the grade task, per the project's augmentation analysis. Only presence-level evidence exists, and the CardioSSL finding (no gain at full supervision) argues for low expectations. CirCor non-cohort children are not truly unlabelled: many have presence and attribute labels from fewer spots. A supervised partial-spot route (`reports/CirCor papers gaps methods datasets.md`, item 2) may beat SSL.

### Gaps
- No public code or weights for Elola's network were confirmed. No CPU training time was reported.
- No PCG paper uses knowledge distillation from a handcrafted or linear teacher.
- Luo et al.'s full ablations (how much the unlabelled data adds over supervised-only) were not read.
- No mean-teacher or SSL result exists for any murmur attribute.

## Q5. Which methods have shown gains specifically for timing, shape, pitch or quality, and overall ranking

### Takeaway
None of the embedding, time-series or small-network methods above has a published result on CirCor timing, shape, pitch or quality. Every cited number is for murmur presence, grade (Elola), outcome or PhysioNet 2016 normal/abnormal. The project's own attribute evidence (handcrafted phase-band features beat frozen AST, CNN14 and small CNNs) is the only attribute-level evidence, so any new family should be judged as an *addition* to C-simple, not a replacement.

### Cited Findings
- On CirCor, frozen-encoder papers report presence (W.acc, UAR, AUROC) and outcome only. — [arXiv 2504.18004](https://arxiv.org/html/2504.18004); [arXiv 2404.17107](https://arxiv.org/html/2404.17107v1); [CinC 2025-253](https://cinc.org/archives/2025/pdf/CinC2025-253.pdf); [arXiv 2509.18424](https://arxiv.org/html/2509.18424v2); [arXiv 2507.07058](https://arxiv.org/html/2507.07058v1)
- Elola reports grade only (UMS 86.3% CV / 80.4% test). — [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385v2)
- Luo reports presence only. — [Sensors 2024](https://www.mdpi.com/1424-8220/24/20/6646)
- Project attribute results:
  - C-simple 0.647 [0.606, 0.688] (trained finder). M is 0.054 lower.
  - C-ast 0.555. M-CNN14 0.357. CNN14 + AdaBN 0.500. Small CNNs 0.56 to 0.62.
  - Mean-pooled AST timing 0.524 and shape 0.534 were the weakest heads.
  - With the old segmenter, C lost −0.154 on shape and −0.140 on pitch, while M lost only 0.002. Beat-aligned features carry the attribute signal but depend on segmentation quality.
  — `reports/Research grade audit and future work.md`; `docs/decisions.md:172`; `reports/Murmur method grid overnight search.md`; `REPORT.md`
- CirCor remains the only public real-patient dataset with timing, shape, pitch, quality and grade labels, so no external attribute benchmark exists. — `reports/Research grade audit and future work.md` (citing [Han et al., CinC 2024](https://cinc.org/archives/2024/pdf/CinC2024-023.pdf))

### Inferences
**Ranked list**, each item as a frozen, beat-synchronous family added to the phase-band features under nested CV. The ranking weighs expected attribute gain, CPU cost, licence and evidence strength.

1. **QUANT on median-beat 8-band envelope curves** (aeon, BSD-3).
   - Evidence: UCR state of the art, under 15 min on one core for the whole benchmark. No PCG prior.
   - Cost: minutes (estimate).
   - Why first: interval quantiles map almost one-to-one onto timing (where in systole) and shape (rise/fall pattern). Deterministic, so there is no seed variance.
   - Recipe: per spot, 8 x (64 systole + 96 diastole) curves → QUANT features → per-fold scaling → block-weighted ridge or L2-LR with the phase-band block.
2. **MiniRocket / MultiRocket on the same curves** (aeon, BSD-3).
   - Evidence: UCR, up to 75x faster than ROCKET. The only CirCor paper is leaky.
   - Cost: minutes. MultiRocket about 10x MiniRocket.
   - Needs 3 or more seeds and strong ridge penalties (about 10k features per spot).
   - Add Hydra (Hydra + MultiRocket) only if MiniRocket shows a signal.
3. **Wavelet scattering pooled per cardiac phase** (Kymatio, BSD-3).
   - Evidence: CirCor presence W.acc 0.786 / UAR 0.697 (own patient split, with attention + SVM). Plain scattering 0.481.
   - Runs at native 4 kHz, so there is no upsampling issue.
   - Cost: unmeasured. Likely minutes to an hour for first and second order at J of about 6 to 8 (estimate).
   - Pitch and quality could benefit because scattering keeps fine spectral modulation.
4. **Small SepConv CNN (about 33k parameters) on beat-aligned 0 to 800 Hz and 0 to 2 kHz log-mel.** Trained per task per fold, then frozen; its 64-dimensional embedding is pooled per beat.
   - Evidence: Elola grade UMS 86.3% (not beat-aligned).
   - Cost: hours for nested runs.
   - Optional mean teacher on non-cohort children: presence-level evidence only, low expected gain.
   - Optional distillation from C-simple's inner-fold OOF probabilities: speculative.
   - Project small CNNs already scored 0.56 to 0.62, so treat this as a second-opinion block for stacking rather than a winner.
5. **CLAP audio tower (MS-CLAP MIT, or LAION-CLAP CC0), phase-pooled tokens.**
   - Evidence: "highest performance across all downstream tasks" in preliminary CinC 2025 runs, with no numbers.
   - Cost: a few hours of CPU (estimate). 16 kHz upsampling issue applies.
   - Run one control cell only.
6. **OPERA-CT (MIT), phase-pooled.**
   - Evidence: CirCor murmur LP AUROC 0.673; fine-tuning 0.757 (GPU).
   - Cost: a few hours (estimate).
   - Low expected gain.
7. **BEATs (MIT), phase-pooled or cycle-normalised.**
   - Evidence: cycle normalisation raised frozen BEATs + k-NN AUROC 0.657 to 0.701, but frozen CirCor UAR was only 0.493 in Niizumi 2025, and the project grid rates it "already run or weak".
   - Low priority.
8. **HeAR** (HAI-DEF custom terms, ViT-L, 2 s clips).
   - No heart evidence; "comparable" to Audio-MAE/OPERA in preliminary LP.
   - Largest CPU cost. Too coarse for phase pooling without per-beat crops.
   - At most one control, and only if the student accepts the terms.
9. **wav2vec2 / HuBERT frozen.** Only the GPU pretrain + fine-tune result (W.acc 0.80) exists. Frozen use is unshown. Low.
10. **EnCodec / DAC codec tokens or latents** (MIT code). No heart evidence found. Fine time resolution suits phase pooling. Exploratory only.
11. **YAMNet / VGGish.** Only a CAD YAMNet paper. Roughly 1 s windows are too coarse for systole/diastole pooling. Lowest.

Excluded:
- **M2D** (best frozen CirCor UAR 0.693): licence; the project already excluded it in D9.
- **Audio-MAE**: CC BY-NC conflict; LP 0.671 only.
- **Fine-tuning or continued pretraining of any transformer**: GPU.

**Combination and nested-CV rules common to all families.**
- Fixed, unsupervised transforms (QUANT, scattering, frozen encoders, MiniRocket with biases fitted on a non-cohort pool) can be computed once and cached.
- Everything fitted on labels (scalers, PCA per phase block, block weights, CNN embeddings, distillation teachers) must be refit inside each (outer, inner) training fold.
- Cross each new block with at least L2-LR, ridge and shrinkage LDA, since the project found the classifier ranking reverses with the feature set.
- Cross each beat-dependent block with the D42 finder and expert marks.
- Score as "phase-band + new block" minus "phase-band" with the paired child bootstrap on all partitions, using the D46-style rule.

### Gaps
- No published attribute-level (timing, shape, pitch, quality) result exists for any method in this list. Every ranking above beyond the project's own numbers is reasoned, not shown.
- No CPU timings on this dataset exist for QUANT, MiniRocket, scattering, CLAP, OPERA-CT or HeAR. Each needs a smoke test on about 20 recordings before scheduling.
