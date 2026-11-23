# Representations and fine-tuning for PCG murmur detection and characterization

Researched 2026-11-18. Scope: which audio representations work for CirCor-style murmur tasks, and whether frozen generic encoders (the project's frozen AST, macro UMS 0.59) lose to fine-tuned or heart-sound-specific models. Project constraints: CPU only, 5.8 GB RAM, permissive licences only.

**Comparability warning that applies everywhere below.** Few numbers here can be compared directly:
- **Official challenge scores** are patient-level murmur weighted accuracy (W.acc) on the *hidden* CirCor test set.
- **Most post-challenge papers** (Niizumi et al., Panah et al.) use a random 65/10/25 patient-stratified split of the *public* CirCor training data (942 patients) and report W.acc and UAR.
- **Biermann et al.** report macro AUROC.
- **None of these** is the project's macro UMS over timing, shape, pitch and quality (characterization). Murmur *detection* results are only indirect evidence for characterization.

## Q1. What did the top PhysioNet/CinC 2022 murmur-detection entries use?

### Takeaway
The top official murmur entries were supervised CNNs trained from scratch on 4 kHz log-mel spectrograms, with augmentation, weighted losses and ensembles. None of the top-ranked teams I could verify used a frozen pretrained encoder. The top scores sit tightly at 0.75–0.78 W.acc, and post-challenge fine-tuned SSL models (wav2vec2 pretrained in-domain, M2D) report about 0.80–0.83 on random public-data splits, which cannot be compared with the hidden-test scores.

### Cited Findings
- **Official hidden-test murmur leaderboard (W.acc):**

  | Rank | Team | W.acc | AUROC |
  |---|---|---|---|
  | 1 | HearHeart | 0.780 | 0.884 |
  | 2 (tie) | CUED_Acoustics | 0.776 | 0.757 |
  | 2 (tie) | HearTech+ | 0.776 | 0.771 |
  | 4 | PathToMyHeart | 0.771 | 0.880 |
  | 5 | CAU_UMN | 0.767 | 0.763 |
  | 6 (tie) | Care4MyHeart | 0.757 | — |
  | 6 (tie) | SmartBeatIT | 0.757 | — |
  | 8 | CeZIS | 0.756 | — |
  | 9 (tie) | ISIBrno-AIMT | 0.755 | — |
  | 9 (tie) | Murmur Mia! | 0.755 | — |
  | 11 | PhysioDreamfly | 0.752 | — |
  | 12 | Heart2Beat | 0.751 | — |

  — [official_murmur_scores.tsv](https://moody-challenge.physionet.org/2022/results/official_murmur_scores.tsv)
- In the challenge summary paper, gradient-boosting and random-forest voting over all entries scored 0.790 and 0.789 W.acc, against 0.780 for the best individual entry. Voting did not help the clinical-outcome task (best individual cost 11144; voting 11357 and 11687). The authors describe outcome performance as "relatively poor" — [Reyna et al., PLOS Digital Health 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- **HearHeart** (Lu et al., CinC 2022, DOI 10.22489/CinC.2022.165), rank 1:
  - Murmur model: a lightweight CNN on 128-bin Mel-spectrogram features, plus "wide" socio-demographic and statistical features.
  - Clinical outcome model: a random forest.
  - Training: noise injection, time/frequency SpecAugment and weighted loss.
  - Scores: 0.780 murmur (1st) and outcome cost 12110 (10th). Another version of the abstract reports 0.751, and cross-validation gave 0.793, so versions differ.
  - Representation trained from scratch.
  — [CinC 2022 paper 165](https://www.physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-165.pdf)
- **CAU_UMN** (Lee et al., Chung-Ang University, "Deep Learning Based Heart Murmur Detection Using Frequency-time Domain Features of Heartbeat Sounds", CinC 2022 paper 071): best model was a log-mel spectrogram into a Light CNN, plus peak-interval features. Scored 0.767 W.acc, 5th of 40, trained from scratch — [CinC 2022 paper 071](https://www.physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-071.pdf); [ScienceDirect journal follow-up](https://www.sciencedirect.com/science/article/pii/S0952197624013149). The team name comes from matching the 0.767 score to the leaderboard. A search tool tied this paper to "HearTech+", but the score fits CAU_UMN.
- **CUED_Acoustics** (rank 2, 0.776): the challenge summary's reference list includes "Dual Bayesian ResNet: A Deep Learning Approach to Heart Murmur Detection" — [Reyna et al. 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324). Niizumi et al. quote CUED at 0.80 W.acc and 0.68 UAR (recall: Present 0.93, Unknown 0.34, Absent 0.78) as a prior state of the art — [Niizumi et al., arXiv 2404.17107](https://arxiv.org/html/2404.17107v1). Its input representation was not verified in this session (see Gaps).
- **Listen2YourHeart** (Ballas et al., CinC 2022): a self-supervised (contrastive) approach. It reported 0.737 on the test set — [CinC 2022 paper 298](https://www.cinc.org/archives/2022/pdf/CinC2022-298.pdf)
- **Other approaches** named in the summary's reference list: "Using Mel-Spectrograms and 2D-CNNs to detect Murmurs in Variable Length Phonocardiograms" and "Ensemble Transformer-Based Neural Networks Detect Heart Murmur In Phonocardiogram Recordings" — [Reyna et al. 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- **Post-challenge wav2vec2** (Panah, Hines and McKeever, EUSIPCO 2023):
  - Pretraining: wav2vec2-base was pretrained *from scratch* on unlabelled CirCor segments with fairseq, taking 24–31 h on two V100 GPUs.
  - Setup: 5 s segments with a 2.5 s stride, resampled from 4 kHz to 16 kHz, mean pooling plus an FC layer.
  - Patient-level results (random 65/10/25 split):

    | Configuration | W.acc | UAR |
    |---|---|---|
    | Frozen feature extraction (FE) | 0.75 | 0.65 |
    | Fine-tune context network (FT1) | 0.77 | 0.68 |
    | Full fine-tune (FT2) | 0.78 | 0.69 |
    | Best: pretrained on absent+present, FT2 | 0.80 | 0.70 |

    Fine-tuning on 13% of the labels stayed competitive.
  — [Panah et al., EUSIPCO 2023](https://eurasip.org/Proceedings/Eusipco/Eusipco2023/pdfs/0001010.pdf)
- **CardioPHON** (Despotovic, Pocta and Zgank; BSPC 113 (2026) 109047): its abstract claims best official leaderboard rank for its multimodal model (audio plus socio-demographics) and 1st among unimodal approaches (total rank 4). This is a post-hoc claim, not an official 2022 entry — [arXiv 2511.04533](https://arxiv.org/abs/2511.04533v1)

### Inferences
- The winning recipe in 2022 was not a large pretrained encoder. It was a small CNN on log-mel spectrograms built at PCG-appropriate resolution (4 kHz input, filterbank over the real PCG band), plus SpecAugment, class weighting and patient-level aggregation rules.
- The project's frozen-AST approach is outside what the leaderboard validated. Because the top teams sit within 0.03 W.acc of each other, the representation mattered less than training and aggregation details.
- For characterization (timing, shape, pitch, quality), a from-scratch log-mel CNN is the obvious missing baseline against the frozen AST. It is cheap on CPU.

### Gaps
- I did not verify the input representations of CUED_Acoustics (the name suggests a Bayesian ResNet on spectrograms, but that is not confirmed), HearTech+, PathToMyHeart or other top-10 teams. I also did not verify the top clinical-outcome teams by name. The tables in the summary paper are images and the medRxiv full text returned 403.
- I found no 2022 top-10 entry that used a frozen AudioSet encoder, but I did not check all 40 papers.
- Challenge entries that also predicted murmur characteristics (timing, grade and so on) were not surveyed. The challenge scored only presence and outcome.

## Q2. Heart-sound-specific or biosignal foundation models (2023–2026): weights, licences, sample rate, PCG results

### Takeaway
No mature, permissively licensed, public "PCG foundation model" with strong CirCor results is established yet.
- **Respiratory model (OPERA):** generic audio models beat the respiratory-specific OPERA-CT.
- **Most promising route:** *continued pretraining* of a generic model (Audio-MAE, CC-BY 4.0) on heart sounds, which gave the largest gains on CirCor in 2025. Its compute cost (GPU-scale) rules it out here.
- **Google HeAR:** under custom HAI-DEF terms, not a standard permissive licence.
- **M2D:** the best generic model on CirCor, but the project already rejected it for licence reasons.

### Cited Findings
- **Niizumi et al., arXiv 2504.18004 (Apr 2025)**, frozen encoders with an MLP or 4-block transformer head, CirCor W.acc/UAR:

  | Model | W.acc | UAR | Recall P | Recall U | Recall A |
  |---|---|---|---|---|---|
  | AST | 0.604 | 0.631 | 0.776 | 0.788 | 0.327 |
  | BYOL-A | 0.618 | 0.566 | 0.618 | 0.396 | 0.683 |
  | BEATs | 0.381 | 0.493 | 0.431 | 0.878 | 0.170 |
  | M2D | 0.737 | 0.693 | 0.676 | 0.525 | 0.879 |

  No frozen model reached the fine-tuned state of the art (about 0.80). On the cleaner BMD-HS murmur dataset, frozen BEATs reached Acc 0.952 / F1 0.875 and frozen AST Acc 0.924 / F1 0.816, against a fine-tuned baseline of 0.80. General-purpose models (AST, BYOL-A, M2D, BEATs) beat the respiratory-specific OPERA-CT; on ICBHI, for example, OPERA-CT scored 48.97 and M2D 59.38. The authors conclude that frozen features struggle on noisy data such as CirCor because noise gets encoded, so fine-tuning or denoising is needed — [Niizumi et al., arXiv 2504.18004](https://arxiv.org/html/2504.18004)
- **Biermann, Han and Mascolo, CinC 2025** ("Adapting Audio Foundation Models for Heart Sound Analysis", DOI 10.22489/CinC.2025.253). Compares Audio-MAE and OPERA-CT using linear probing (LP), full fine-tuning (FT) and continued pretraining (CP) of the SSL objective on unlabelled heart sounds. CP data came from CirCor, PhysioNet 2016, PASCAL and ZCHSound. Macro AUROC, mean of 5 seeds:

  | Task | Strategy | OPERA-CT | Audio-MAE |
  |---|---|---|---|
  | CirCor murmur | LP | 0.673 | 0.671 |
  | CirCor murmur | FT | 0.757 | 0.744 ± 0.072 |
  | CirCor murmur | CP(in-corpus) + LP | 0.688 | 0.756 |
  | CirCor murmur | CP(in-corpus) + FT | 0.732 | 0.841 |
  | CirCor murmur | CP(all) + FT | 0.722 | 0.839 |
  | CirCor outcome | LP | 0.571 | 0.593 |
  | CirCor outcome | FT | 0.606 | 0.606 |
  | CirCor outcome | CP(all) + FT | 0.596 | 0.642 |

  - FT beats LP by up to 12%, but fine-tuned models transferred worse to other tasks. OPERA fine-tuned on CirCor murmur and then linear-probed on PhysioNet 2016 scored 0.622, below the 0.831 of the frozen baseline.
  - In preliminary runs, HeAR matched Audio-MAE and OPERA-CT under LP but gained less from FT. CLAP was best on all tasks under both LP and FT (no numbers given).
  - No preprocessing or augmentation was used. The paper says it followed the official 2022 challenge splits (whether the hidden test set was used is unclear).
  — [Biermann et al., CinC 2025](https://cinc.org/archives/2025/pdf/CinC2025-253.pdf)
- **OPERA** (Zhang et al., NeurIPS 2024 Datasets and Benchmarks): OPERA-CT, OPERA-CE and OPERA-GT were pretrained on respiratory audio (more than 400 h of breathing, cough and lung sounds, per Biermann et al.) with a 19-task respiratory benchmark. The repository is MIT-licensed, weights are on Hugging Face and Zenodo (`evelyn0414/OPERA`), and the example uses `input_sec=8` with 768-d output. The README does not state a sample rate — [OPERA GitHub](https://github.com/evelyn0414/OPERA); [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/2f803abdcad9de35b45d5a656dade45c-Paper-Datasets_and_Benchmarks_Track.pdf)
- **Google HeAR:** a transformer masked autoencoder trained on health-related audio (174,000 h per Biermann et al.), giving low-dimensional embeddings of 2 s clips.
  - Licence: the Hugging Face card lists "other / health-ai-developer-foundations", and access requires accepting the HAI-DEF terms. Google calls the weights "open-weight, not open-source" with prohibited-use terms. Only the accompanying code is Apache-2.0.
  - Sample rate: the example code feeds 32,000 samples per 2 s clip, implying 16 kHz. This is inferred from code, not documented.
  — [HeAR model card](https://developers.google.com/health-ai-developer-foundations/hear/model-card); [HAI-DEF FAQ](https://developers.google.com/health-ai-developer-foundations/faqs); [HF google/hear-pytorch](https://huggingface.co/google/hear-pytorch)
- In a 2026 wearable-cough benchmark, OPERA-CT, OPERA-CE and OPERA-GT underperformed HeAR and M2D+Resp, and HeAR was best overall. That is cough, not PCG — [BCoughBench, arXiv 2606.25116](https://arxiv.org/html/2606.25116v1)
- **Audio-MAE** (Meta): the repository states "This project is under the CC-BY 4.0 license", with no separate licence for checkpoints. That is permissive (attribution) — [AudioMAE GitHub](https://github.com/facebookresearch/AudioMAE)
- **CardioPHON** (Nov 2025) claims to be "the first publicly released pretrained model in the domain of heart sound recordings". It was self-supervised on six small and mid-sized heart sound datasets and includes a quality-assessment module. The abstract page gives no architecture, sample rate, weights link or licence for the weights, and the article itself is CC BY-NC-ND 4.0 — [arXiv 2511.04533](https://arxiv.org/abs/2511.04533v1); [BSPC article](https://www.sciencedirect.com/science/article/abs/pii/S1746809425015587)
- **Other self-supervised PCG models without confirmed public weights:**
  - SS-DPPN, a self-supervised dual-path prototypical network presented as a cardiac-audio foundation model (Oct 2025) — [arXiv 2510.10719](https://arxiv.org/pdf/2510.10719v1)
  - SCONE, SimCLR-style ConvNeXt pretraining followed by fine-tuning — [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2666521226000359)
  - A digital-stethoscope PCG+ECG foundation model preprint — [Research Square](https://www.researchsquare.com/article/rs-4732737/v1.pdf)
- **Other 2025–2026 directions** (search snippets only, numbers not verified):
  - A training-free "Scattering Transformer" for CirCor, presented as a lightweight alternative to audio foundation models — [arXiv 2509.18424](https://arxiv.org/pdf/2509.18424)
  - Fusion of neural-audio-codec representations with spectral features — [arXiv 2506.01148](https://arxiv.org/pdf/2506.01148)
  - AudioFM, reporting +4.7 macro-F1 points over the best baseline on CirCor murmur classification with linear probing — [arXiv 2610.34183](https://arxiv.org/html/2610.34183v1)

### Inferences
- **Feasible and permissive here:** OPERA-CT (MIT, CPU inference possible), Audio-MAE (CC-BY 4.0), and AST and BEATs as generic models. CardioPHON is only feasible if its weights turn out to be released under a permissive licence; check its repository.
- **Ruled out:**
  - M2D: evaluation-only licence.
  - HeAR: custom HAI-DEF terms. It may be acceptable for research but is not a standard permissive licence, so it fails the project's rule.
  - Continued pretraining: GPU-scale cost (wav2vec2 in-domain pretraining took 24–31 h on two V100s).
- **Expected value of switching frozen encoders:** frozen generic audio encoders top out around 0.6–0.74 W.acc on CirCor, and the respiratory-specific OPERA does no better than generic models. Swapping one frozen encoder for another is unlikely to help much. Training something (FT, partial FT or a small CNN from scratch) is where the documented gains are.
- Frozen BEATs did very poorly on CirCor (0.381 W.acc) despite being best on the clean BMD-HS data. Under frozen probing, rankings change between datasets, so AST against BEATs has to be tested on this project's own task.

### Gaps
- I could not confirm whether CardioPHON weights are actually downloadable, or their licence, architecture and sample rate.
- I did not confirm OPERA's input sample rate or spectrogram settings from the README. The paper was not opened.
- I did not verify the BEATs (Microsoft unilm; believed MIT) or wav2vec2-base (believed Apache-2.0) licences in this session.
- I found no "HeartBEiT"-style PCG model. HeartBEiT is an ECG-image model and was not checked.

## Q3. Frozen probe vs full fine-tuning vs parameter-efficient fine-tuning (PEFT) on small medical audio datasets

### Takeaway
On CirCor, every direct comparison shows full fine-tuning beating frozen probing:
- AST: about +0.05 W.acc
- wav2vec2 (in-domain pretrained): +0.03 to +0.05 W.acc
- M2D: about +0.10 W.acc
- OPERA and Audio-MAE: +0.07 to +0.09 macro AUROC

The gains come with worse cross-task transfer, and on noisy data the frozen-probe gap is largest. For PEFT, I found no PCG evidence, only general-audio evidence on AST, where adapters or LoRA come within about 1 point of full fine-tuning while linear probing trails by about 12 points.

### Cited Findings
- **AST, same group and similar protocol:**
  - Frozen AST with an MLP or transformer head: 0.604 W.acc / 0.631 UAR — [arXiv 2504.18004](https://arxiv.org/html/2504.18004)
  - Fully fine-tuned AST: 0.654 / 0.672. Setup: lr 3e-5, batch 64, 50 epochs, 5 s inputs at 16 kHz, SpecAugment, mean of 15 runs.
  - Fully fine-tuned M2D: 0.832 / 0.713, against 0.737 / 0.693 frozen. M2D trained from random initialisation scored only 0.595 / 0.536, so pretraining matters.
  - Fine-tuned CNN14: 0.582 / 0.548. Fine-tuned BYOL-A: 0.556 / 0.556.
  - Ensembling AST+M2D gave 0.832 / 0.733.
  — [Niizumi et al., arXiv 2404.17107](https://arxiv.org/html/2404.17107v1)
- **wav2vec2 pretrained on CirCor:** frozen with an FC layer gave 0.75 W.acc / 0.65 UAR; fine-tuning the transformer only gave 0.77 / 0.68; full fine-tuning gave 0.78 / 0.69 — [Panah et al., EUSIPCO 2023](https://eurasip.org/Proceedings/Eusipco/Eusipco2023/pdfs/0001010.pdf)
- **OPERA-CT and Audio-MAE on CirCor murmur (macro AUROC):** LP 0.673 / 0.671, FT 0.757 / 0.744. In-corpus continued pretraining plus LP (0.756 for Audio-MAE) matched full FT, and CP plus FT gave 0.841. Fine-tuned models generalised worse to other tasks — [Biermann et al., CinC 2025](https://cinc.org/archives/2025/pdf/CinC2025-253.pdf)
- **PEFT for AST** (Cappellazzo et al., "Parameter-Efficient Transfer Learning of Audio Spectrogram Transformers", arXiv 2312.03694): across four benchmarks, adapters and LoRA consistently beat the other PEFT methods. Adapters were more efficient in few-shot settings, and LoRA scaled better as trainable parameters grew — [arXiv 2312.03694](https://arxiv.org/abs/2312.03694v3)
- **ESC-50 accuracy** reported in the follow-up "soft mixture of adapters" paper (taken from search snippets, not checked against the table):

  | Method | Accuracy | Trainable parameters |
  |---|---|---|
  | Linear probe | 75.85% | — |
  | Prefix tuning | 82.93% | — |
  | Deep prompt tuning | 86.52% | 230K |
  | LoRA | 86.45% | 221K |
  | Full fine-tuning | 87.48% | 85.5M |
  | Bottleneck adapter | 88.65% | 470K |
  | Soft mixture of adapters | 89.55% | 535K |

  — [arXiv 2402.00828](https://arxiv.org/html/2402.00828v2)

### Inferences
- **Typical gains on CirCor-scale data:** moving from frozen probe to full fine-tuning gives about +0.03 to +0.10 W.acc and +0.04 to +0.09 macro AUROC, depending on the encoder. Fine-tuning AST in particular gave a small gain (+0.05 W.acc), with an absolute level (0.65) still below small CNNs trained from scratch on the challenge test set (0.75–0.78). This is a cross-split comparison, so treat it as indicative only.
- **Expected PEFT gains:** general-audio evidence suggests adapters or LoRA on AST would recover most of the full fine-tuning gain while training under 1% of parameters. This lowers memory, but not much compute (see Q6).
- **Recommended frozen-probe check:** because fine-tuning harmed cross-task transfer (Biermann), check whether a model fine-tuned on presence or absence helps or hurts the four characterization heads. Multi-task fine-tuning on all heads together is the natural guard.

### Gaps
- I found no PEFT (LoRA, adapters, prompt tuning) study on PCG or other small medical audio datasets specifically.
- I found no published last-k-layer tuning study for AST on PCG. The closest is wav2vec2 FT1 (transformer only, CNN frozen).

## Q4. Layer choice (intermediate vs last) and token pooling

### Takeaway
I found no PCG-specific layer-wise study for AST, BEATs or wav2vec2. General evidence says the best layer is task-dependent, and intermediate layers often beat the last layer for acoustic or paralinguistic properties. The usual remedy is a learnable softmax-weighted sum over layers, or a test of several layers, rather than last-layer mean pooling. Every PCG paper found here used simple mean or average pooling.

### Cited Findings
- **Probing speech transformers:** wav2vec2 encodes some acoustic properties best in its middle layers (speech-focused models) — [Probing audio transformers, arXiv 2101.00387](https://arxiv.org/pdf/2101.00387)
- **Layer-wise analysis of SSL speech models:** some models show an autoencoder-like pattern, with initial and final layers resembling the input and middle layers diverging. The last layer is therefore pretraining-objective-specific — [arXiv 2211.03929](https://arxiv.org/pdf/2211.03929)
- **Learnable layer weighting:** a BEATs-based audio-assessment model applies a softmax-normalised learnable weighted sum over all BEATs layer outputs instead of picking one layer — [arXiv 2509.03292](https://arxiv.org/pdf/2509.03292)
- **Task-dependent best layer:** a patent covering AST and CNN models reports that the best intermediate layer pair depends on the downstream task, and that combining several layers' features raises accuracy across tasks (mostly speech tasks) — [USPTO 12542128](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12542128)
- **AST intermediate structure:** intermediate AST blocks keep the time-frequency structure of the input, a structural rather than accuracy result for environmental sound — [arXiv 2412.17212](https://arxiv.org/html/2412.17212v1)
- **PCG pooling choices:**
  - Panah et al.: average pooling plus an FC layer — [EUSIPCO 2023](https://eurasip.org/Proceedings/Eusipco/Eusipco2023/pdfs/0001010.pdf)
  - Niizumi et al.: segment logits averaged per recording, then patient-level rules — [arXiv 2404.17107](https://arxiv.org/html/2404.17107v1)
  - Niizumi et al. 2025: a 4-block transformer head over frozen features as one option, which is effectively learned attentive pooling — [arXiv 2504.18004](https://arxiv.org/html/2504.18004)

### Inferences
- **Layers to extract:** the current pipeline (last layer, mean over all 1,212 AST patch tokens) is the least informed choice. AST was fine-tuned for AudioSet labels, so its last layer is the most label-specific, and the likely beneficiaries of intermediate layers are pitch and quality, which are spectral. Storing a mean-pooled 768-d vector for each of the 13 hidden states per chunk is cheap (13 × 768 floats). The probe can then learn a softmax layer weighting.
- **Why mean pooling may hurt timing and shape:** AST patch tokens form a 12 (frequency) × 101 (time) grid for a 10.24 s input. Murmur timing (systolic or diastolic, early or late) and shape (crescendo, plateau and so on) are *temporal* properties tied to the cardiac cycle. Mean-pooling over time throws away exactly the information these heads need.
- **Better pooling, ordered by cost:**
  1. Mean plus std statistics pooling per layer.
  2. Average over the frequency axis only, keeping a 101-step time sequence per layer (about 101 × 768 × 2 bytes ≈ 155 KB per chunk in fp16), then apply attentive pooling or a small temporal conv or GRU head.
  3. Segmentation-aware pooling: pool tokens within systole versus diastole using S1/S2 timing from an HSMM segmenter.

  All three are frozen-encoder, CPU-friendly changes.

### Gaps
- No source compared intermediate and last layers for AST or BEATs on PCG or other medical audio.
- No source compared mean against attentive or statistics pooling for PCG encoders.

## Q5. Feeding 4 kHz audio into encoders pretrained at 16 kHz

### Takeaway
Every PCG transfer paper found simply resampled 4 kHz to 16 kHz (Niizumi, Panah). Nobody I found tested frequency-axis rescaling for PCG. Other domains do adapt filterbank parameters or treat the signal as time-stretched (underwater acoustics, high-rate speech MOS). The project's band-limited input leaves most of AST's mel grid empty, not only CNN14's, so frequency remapping is a plausible, untested and cheap experiment.

### Cited Findings
- Niizumi et al. converted CirCor to 16 kHz to match model input, with no band filtering described — [arXiv 2404.17107](https://arxiv.org/html/2404.17107v1)
- Panah et al. resampled 4 kHz segments to 16 kHz for wav2vec2 and normalised amplitude — [EUSIPCO 2023](https://eurasip.org/Proceedings/Eusipco/Eusipco2023/pdfs/0001010.pdf)
- **Underwater acoustics, transferring PANNs at a different sample rate:** window length, hop size and the upper cut-off frequency were scaled (to one half and one quarter) relative to the 32 kHz model, and augmentation widths were scaled by the rate ratio — [arXiv 2409.13878](https://arxiv.org/pdf/2409.13878)
- **HighRateMOS:** a 16 kHz SSL encoder can treat 48 kHz audio as 16 kHz content slowed down three times, a time-stretch or pitch-shift reinterpretation — [arXiv 2506.21951](https://arxiv.org/pdf/2506.21951)
- **Ultrasonic band into AST:** another approach heterodynes a 50–100 kHz band down into the range a 16 kHz AST expects before resampling — [search result, arXiv 2610.17048](https://arxiv.org/pdf/2610.17048)

### Inferences
These are my calculations. The AST mel settings (128 Kaldi mel bins, roughly 20 Hz to 8 kHz) should be confirmed against the feature-extractor config.
- **Empty bins in AST:** on the mel scale (m = 2595·log10(1 + f/700)), 20 Hz ≈ 32 mel, 750 Hz ≈ 821 mel and 8 kHz ≈ 2840 mel. Only about 28% of AST's 128 bins (about 36 bins, or 3–4 of its 12 frequency patch rows) cover the 20–750 Hz band, so about 72% of the AST input is empty after the 20–750 Hz band-pass. The CNN14 problem therefore also applies to AST, just less severely.
- **Option (a), sample-rate reinterpretation:** declare the 4 kHz samples to be 16 kHz without resampling, which is a ×4 pitch and speed change. 20–750 Hz maps to 80–3000 Hz (about 62% of bins), but a 10.24 s window then covers about 41 s of real audio, and a cardiac cycle shrinks to about 0.2 s, roughly 20 frames. A ×2 reinterpretation is a middle ground.
- **Option (b), custom filterbank:** keep real time, but compute the 128 mel bins over about 20–1000 Hz (or a linear or log filterbank) so the full grid is used. The model then sees spectral shapes at shifted positions, which conflicts with AST's learned positional embeddings, so this probably needs fine-tuning.
- **Option (c), for CNN14:** use the 16 kHz CNN14 (not 8k) with reinterpretation, or drop CNN14.
- **No evidence** shows any of these beats plain resampling for PCG. Treat them as ablations, with the risk that timing and shape heads suffer under time compression.

### Gaps
- No PCG study of pitch-shifting or frequency rescaling into 16 kHz encoders was found.
- The exact AST feature-extractor mel range was not re-verified in this session.

## Q6. CPU feasibility (about 2,400 recordings, CPU only, 5.8 GB RAM)

### Takeaway
On this hardware:
- **Full fine-tuning of AST, BEATs or wav2vec2-base** over 10.24 s inputs is not realistic in a few hours. A rough estimate is 10+ hours per epoch, with memory near the 5.8 GB limit.
- **Continued SSL pretraining** is far out of reach.
- **Realistic within a few hours:** richer frozen-feature probes (multi-layer, temporal or attentive pooling), training only the last 1–2 AST blocks on cached intermediate tokens (with shorter inputs), and training a small log-mel CNN from scratch, the 2022 winners' recipe.

### Cited Findings
- **Reference costs from the literature (all GPU):**
  - In-domain wav2vec2 pretraining on CirCor took 24–31 h on two V100 GPUs — [Panah et al.](https://eurasip.org/Proceedings/Eusipco/Eusipco2023/pdfs/0001010.pdf)
  - Fine-tuning used 5 s inputs and 50 epochs (AST batch 64, about 87.3M parameters; M2D about 85.4M; CNN14 about 79.9M; BYOL-A about 5.3M) — [Niizumi et al., arXiv 2404.17107](https://arxiv.org/html/2404.17107v1)
  - Continued pretraining costs more than FT, but CP plus LP can match FT — [Biermann et al.](https://cinc.org/archives/2025/pdf/CinC2025-253.pdf)
- HearHeart's winning murmur model was a lightweight CNN on 128-bin mel spectrograms — [CinC 2022 paper 165](https://www.physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-165.pdf)

### Inferences
Back-of-envelope estimates, not measured. Measure one batch before planning.
- **AST forward cost:** with 1,212 tokens, d = 768 and 12 layers, the linear layers cost about 12·d²·N ≈ 8.6 GMAC per layer and attention about 2·N²·d ≈ 2.3 GMAC per layer. That is about 130 GMAC (about 260 GFLOP) per 10.24 s chunk forward, and about 3× that (about 0.8 TFLOP) for a training step.
- **Full fine-tuning time:** at 50–150 GFLOP/s effective fp32 PyTorch on a laptop CPU, one training step takes about 5–15 s per chunk. Roughly 5,000 chunks per epoch gives about 7–20 h per epoch. Not feasible.
- **Full fine-tuning memory:** parameters plus AdamW state for about 87M parameters is about 1.4 GB. Attention maps (12 heads × 1,212² × 4 bytes ≈ 70 MB per layer) plus activations make batch size 1–2 the ceiling within 5.8 GB.
- **5 s inputs** (Niizumi's choice, about 600 tokens) cut cost by more than 2×, which is still too slow.
- **LoRA or adapters** cut memory, not compute. The backward pass still goes through every layer above the lowest adapted layer, so they do not fix the time problem on CPU.
- **Last-k-layer tuning with caching:** cache the layer-(12−k) token tensors once (one frozen forward pass over everything, about 2–5 s per chunk, or about 3–7 h for 5,000 chunks). The full 1,212 × 768 fp16 tensor is about 1.9 MB per chunk, about 9 GB for 5,000 chunks, so store it on disk. Training 1–2 blocks then costs about 20–65 GMAC per chunk, about 0.5–2 h per epoch. Borderline but possible over a few epochs. Pooling the frequency axis before caching shrinks storage by about 12×, but changes what the blocks see.
- **Richer frozen probes:** one re-extraction pass that saves all 13 hidden states, mean- and std-pooled plus a frequency-averaged time sequence (about 101 steps), costs about the same single forward pass. MLP or attention heads over those features train in minutes. This is the cheapest way to test Q4's hypotheses.
- **Small log-mel CNN from scratch** (about 0.1–1M parameters, 4 kHz input, mel bins over 20–750 or 1000 Hz, SpecAugment): roughly minutes per epoch on CPU for about 2,400 recordings, so many seeds and folds fit in a few hours. This is the most feasible way to get a trained representation, and it is the approach validated by the 2022 leaderboard.

### Gaps
- No published CPU timing for AST, BEATs or wav2vec2 fine-tuning on PCG was found. All figures above are my estimates.
- No published comparison of a CirCor-trained from-scratch CNN against frozen-AST probing *on characterization labels* (timing, shape, pitch, quality) was found. That comparison would be new work in this project.
