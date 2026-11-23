# Learning paradigms for small, imbalanced, single-annotator heart-sound (PCG) datasets

Scope note: the target is CirCor DigiScope v1.0.3 (about 598 patients with all four spots in the project subset, 465 no-murmur, attribute classes down to n=12), a frozen-AST-embedding -> MLP -> spot-attention -> multi-task pipeline, CPU only, 5.8 GB RAM. Most PCG literature reports murmur *presence* (Present/Unknown/Absent, weighted accuracy "W.acc") or normal/abnormal on PhysioNet 2016, not murmur *attributes*. Numbers across papers are rarely comparable: they differ in split (hidden test vs CV vs random holdout), unit (patient vs recording vs segment), class set (3-class vs binary) and metric. Each number below carries its setting. Research done 2026-11-18; about 25 tool calls; several full texts (PMC, medRxiv, CinC 2025 PDF) were blocked (captcha/403) and are listed as gaps.

## 1. Self-supervised / contrastive pretraining on unlabeled PCG, then fine-tuning

### Takeaway
In-domain SSL on PCG gives real but modest and protocol-dependent gains for murmur presence (about +0.1 W.acc over a weak supervised baseline in one CinC 2022 study, and +10% relative F1 at 25% labels in another). The strongest CirCor presence results come from *fine-tuning* a general-audio SSL model (M2D, W.acc 0.832), not from frozen embeddings. Frozen AST is among the weakest frozen encoders on CirCor (W.acc 0.604). That bears directly on this project's frozen-AST design.

### Cited Findings
- Listen2YourHeart (Ballas, Papapanagiotou, Delopoulos, Diou; CinC 2022, arXiv v4 Oct 2022). SimCLR-style NT-Xent pretraining (temperature 0.1, LARS, batch 256) of a 5-layer 1D CNN on PhysioNet 2016 (3,541 recordings) plus the CirCor training split. The backbone is then frozen and a 3-layer FC head is trained. Internal test murmur W.acc: **SSL 0.668 vs fully supervised baseline 0.558**. Official hidden test W.acc **0.737, rank 13/40** (validation 0.671). — [arXiv 2208.14845](https://arxiv.org/html/2208.14845v4)
- In that study the best single augmentations for SSL views were low-pass 250 Hz, rewind (time reversal) and uniform noise (0.02), each >0.80 internal *accuracy*, not W.acc. The best pairs reached about 0.84-0.85 accuracy. The submitted pipeline used view 1 = high-pass 250 Hz -> rewind (p=0.5) -> invert (p=0.5) and view 2 = uniform noise 0.02 -> upsample x2 (p=0.5). — [arXiv 2208.14845](https://arxiv.org/html/2208.14845v4)
- "Which Augmentation Should I Use?" (Ballas, Papapanagiotou, Diou; arXiv Dec 2023, v6 Jan 2025, IEEE Access). In the authors' cross-dataset tests, fully supervised PCG models lost **up to 32%** effectiveness on unseen datasets versus **about 10%** for SSL models, which sometimes improved. Improper augmentations "can cause substantial performance degradation". Only the abstract was retrieved; the specific best augmentations and effect sizes were not. — [arXiv 2312.00502](https://arxiv.org/abs/2312.00502)
- SS-DPPN (Muna et al., arXiv Oct 2025). Dual-path (1D waveform + log-mel) contrastive + Wasserstein pretraining **on CirCor only**, with a prototypical-network head on a frozen backbone. It reports CirCor murmur test accuracy 0.910 and F1 0.868 (binary/segment-type setting, not challenge W.acc, so not comparable). Label efficiency: with **25% labels it matched or beat a supervised model trained on 75%**, with >10% relative F1 gain at 25% data, and the gain shrinks as labels grow. Its own table lists a supervised method (Manshadi et al., F1 0.910) that beats it. Trained on an RTX 3060 Ti; the authors call the design computationally intensive. — [arXiv 2510.10719](https://arxiv.org/html/2510.10719)
- Panah et al. (EUSIPCO 2023). wav2vec 2.0 pretrained on CirCor heart sounds, then fine-tuned: holdout W.acc **0.80**, UAR 0.70, described as robust to small fine-tuning sets. — [Niizumi et al. 2024 Table II, arXiv 2404.17107](https://arxiv.org/html/2404.17107v1); [EUSIPCO 2023 PDF](https://eurasip.org/Proceedings/Eusipco/Eusipco2023/pdfs/0001010.pdf)
- Niizumi et al. (NTT, arXiv Apr 2024), "Exploring pre-trained general-purpose audio representations for heart murmur detection". This is *full fine-tuning* on CirCor (963 patients, stratified 65:10:25 split, 3 seeds x 5 runs, 5-s windows, class-weighted CE, SpecAugment):

  | Model | W.acc | UAR |
  |---|---|---|
  | M2D | **0.832** | 0.713 |
  | AST | 0.654 | 0.672 |
  | CNN14 | 0.582 | 0.548 |
  | BYOL-A | 0.556 | 0.556 |

  An AST+M2D ensemble reached W.acc 0.832 and UAR 0.733. M2D from random initialisation dropped to W.acc 0.595, so pretraining was essential. — [arXiv 2404.17107](https://arxiv.org/html/2404.17107v1)
- Niizumi et al. (arXiv Apr 2025), *frozen* foundation models on CirCor 3-class murmur:

  | Model | W.acc | UAR | Absent recall |
  |---|---|---|---|
  | M2D | **0.737** | 0.693 | |
  | BYOL-A | 0.618 | 0.566 | |
  | AST | **0.604** | 0.631 | 0.327 |
  | BEATs | 0.381 | 0.493 | |

  On cleaner BMD-HS, frozen AST did well (acc 0.924, F1 0.816) and frozen BEATs was best (acc 0.952). The authors conclude frozen models fall short of SOTA on noisy data such as CirCor, where fine-tuning "appears necessary". — [arXiv 2504.18004](https://arxiv.org/html/2504.18004)
- A CinC 2025 paper, "Adapting Audio Foundation Models for Heart Sound Analysis", benchmarks linear probing and then three domain-adaptation techniques across four heart-sound databases. The full text was blocked (403), so its numbers are not available here. — [CinC 2025 preprint 253](https://cinc.org/2025/Program/accepted/253_Preprint.pdf)
- Earlier label-efficiency evidence: contrastive learning on heart and lung sounds (2021/22, PMC) reports that the best augmentation depends on data type. It also proposes using clinical metadata to choose positive and negative pairs. — [PMC8767307](https://pmc.ncbi.nlm.nih.gov/articles/PMC8767307/)
- SCONE (2026, ScienceDirect) uses SimCLR-style contrastive pretraining with ConvNeXt on PCG spectrograms, followed by fine-tuning. Its numbers were not retrieved. — [ScienceDirect S2666521226000359](https://www.sciencedirect.com/science/article/pii/S2666521226000359)

### Inferences
- The biggest representation lever for this project is probably the encoder choice and frozen-vs-adapted, not SSL from scratch. Frozen M2D beat frozen AST by about 0.13 W.acc on CirCor presence (0.737 vs 0.604, same protocol, same authors). Swapping or concatenating embeddings (M2D, BYOL-A) is cheap on CPU because it needs only one forward pass per clip. Whether M2D weights run in 5.8 GB RAM on CPU still has to be checked.
- Full SSL pretraining (SimCLR / wav2vec-style) on PhysioNet 2016 + CirCor + BMD-HS on CPU is feasible only for small 1D CNNs like Listen2YourHeart's 5-layer CNN. Even then it needs batch-256 contrastive training for tens of epochs, which will be slow. The best reported gain (+0.11 W.acc) was over a weak baseline (0.558), well below what frozen general-audio encoders already give.
- A cheaper middle path is light adaptation of the frozen encoder's output. Examples are a small SSL or contrastive projection trained on pooled embeddings from all public PCG, or patient-level contrastive learning on embeddings. No paper was found that tests this exact setup; it is an extrapolation.
- SSL's documented benefit is mainly robustness to domain shift (32% vs 10% degradation). For a single-dataset CV evaluation, the visible gain will likely be smaller.

### Gaps
- No paper reports SSL gains for murmur *attributes* (timing, shape, pitch, grade, quality); all SSL evidence is for presence or normal/abnormal.
- The CinC 2025 domain-adaptation numbers and the full augmentation table from arXiv 2312.00502 were not retrieved.
- No CPU-time estimates for PCG SSL pretraining were found.

## 2. Data augmentation for PCG

### Takeaway
PCG-specific evidence exists for SpecAugment (large effect for some backbones, none for others), filtering, time reversal, inversion, noise and scaling (in SSL view design), and heartbeat-aware mixup (PCGmix, which helps most at small data sizes). No clean PCG ablation isolates time-stretch or pitch-shift. With a frozen-embedding pipeline, augmentation must be applied before embedding, by re-embedding augmented audio, which costs CPU time.

### Cited Findings
- SpecAugment ablation in fine-tuned CirCor murmur detection (Niizumi et al. 2024). Removing it collapsed CNN14 from W.acc 0.582 to 0.374 and BYOL-A from 0.556 to 0.536. For AST, W.acc went from 0.654 to 0.670 (no SpecAugment slightly *higher*) while UAR fell from 0.672 to 0.617. M2D was used without SpecAugment and was reportedly unaffected. — [arXiv 2404.17107](https://arxiv.org/html/2404.17107v1)
- Augmentation families tested for PCG SSL views: high/low-pass cut-off filters (250/500/750 Hz), rewind, invert, random scaling (0.5-2.0), uniform noise, x2 upsampling with crop. Low-pass 250 Hz, rewind and noise were the best singles (Section 1). — [arXiv 2208.14845](https://arxiv.org/html/2208.14845v4)
- PCGmix (IEEE JBHI 2024, Susic et al.) is a mixup-like method that splices and interpolates heartbeats while keeping the durations of the cardiac states. It was compared with noise injection, time masking, magnitude and time warping, respiratory scaling, Mixup and Manifold Mixup on subsets of 10-554 recordings of a public normal/abnormal dataset. It outperformed them in the limited-data regime. Plain linear Mixup was reported "significantly worse". Exact accuracy deltas were not retrieved, and one snippet suggests no clear gain at larger data sizes. — [PubMed 39255074](https://pubmed.ncbi.nlm.nih.gov/39255074/); [DOI 10.1109/JBHI.2024.3458430](https://doi.org/10.1109/jbhi.2024.3458430)
- Mean-teacher PCG work trained with Gaussian noise (p=0.5) and mel time/frequency masking, with no ablation isolating the augmentations. — [PMC11511235](https://pmc.ncbi.nlm.nih.gov/articles/PMC11511235/)
- CAU UMN (CinC 2022, log-mel + LCNN, hidden-test murmur W.acc 0.767, rank 5) credits several augmentation techniques for generalisation. No per-augmentation numbers were retrieved. — [CinC2022-071](https://www.cinc.org/archives/2022/pdf/CinC2022-071.pdf)
- In general physiological time series (ECG, PTB-XL), mix-based augmentation (cutmix, mixup) gave the top results. This is not PCG evidence. — [arXiv 2309.09970](https://arxiv.org/pdf/2309.09970)

### Inferences
- For this project, the evidenced options are band-pass/low-pass filtering, time reversal, polarity inversion, gain scaling and additive noise. PCGmix-style beat splicing applies if beat segmentation is available (CirCor ships segmentation .tsv files). Each requires re-running AST on augmented audio. A practical CPU plan is to pre-compute K augmented embeddings per recording offline and sample among them during MLP training.
- Embedding-space mixup between patients of the same or different classes is cheap. It is untested in PCG, and one paper found plain Mixup worse than beat-aware mixing.
- Time reversal and time stretching change timing and shape semantics: a crescendo reversed becomes a decrescendo, and stretching moves early/mid/late boundaries. They should be label-aware or excluded for the timing and shape heads. This is reasoning from the label definitions, not a cited result.
- Spot-dropout (randomly masking auscultation spots in the attention pool) has no PCG-specific evidence found. It is cheap and analogous to instance dropout in MIL.

### Gaps
- No PCG ablation was found isolating time-stretch / heart-rate change or pitch-shift.
- No paper was found that applies augmentation to murmur attribute tasks.
- PCGmix's exact numbers were not retrieved.

## 3. Multiple-instance learning across recordings / spots / beats

### Takeaway
MIL and patient-level aggregation is standard in CirCor work. The aggregation rule matters as much as the pooling operator. For attributes, the one multi-spot characterisation paper found that per-spot classifiers with a max-severity late-fusion rule beat a jointly trained multi-input CNN by 7-16 UMS points. No head-to-head attention-MIL vs max vs mean pooling result for PCG was retrieved.

### Cited Findings
- MIL for murmur detection (PLOS Digital Health 2024; medRxiv Dec 2022). A two-stage MIL formulation: recording-level weak labels train a model that localises murmurs within recordings, then recordings from several spots plus demographics are combined at patient level. The authors emphasise explainability. Numbers were not retrieved (PMC captcha). — [PLOS Digit Health pdig.0000461](https://journals.plos.org/digitalhealth/article/file?id=10.1371%2Fjournal.pdig.0000461&type=printable); [PMC10950224](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10950224/)
- Nogueira, Oliveira, Ferreira, Coimbra, Jorge (INESC TEC; arXiv 2611.03654, dated Aug 2026), "Towards Automatic Heart Murmur Characterization from Multi-spot Phonocardiograms". CirCor, 735 patients with all 4 spots, patient-level 5-fold stratified CV, one 3-s representative segment per recording chosen by clustering, MFCC features. Class counts:

  | Task | Classes (n) |
  |---|---|
  | Timing | Early 27, Mid 18, Holo 64 |
  | Shape | Decrescendo 13, Diamond 37, Plateau 56 |
  | Pitch | Low 20, Medium 43, High 47 |
  | Grade | Soft 40, Loud 70 |
  | Quality | Blowing 35, Harsh 74 |

  Normal = 625 in every task. Best per-task late fusion (per-spot RF/XGBoost + max-severity rule) gave UMS:

  | Task | UMS |
  |---|---|
  | Timing | 86.52 |
  | Shape | 86.47 |
  | Pitch | 85.56 |
  | Grade | 93.81 |
  | Quality | 86.97 |

  A synchronous multi-input CNN reached 73.86-80.00. A single multi-output multi-task CNN reached 72.59 (pitch) to 79.40 (quality). Adding minority-class segments to balance grading *cut* late-fusion UMS from 93.81 to 77.89; the authors blame noisy added segments and the max rule amplifying false positives. — [arXiv 2611.03654](https://arxiv.org/html/2611.03654)
- Patient aggregation rule ablation (Niizumi et al. 2024). The CirCor heuristic (any Present -> Present; else any Unknown -> Unknown; else Absent) versus probability averaging across recordings: averaging *raised* W.acc and UAR for CNN14, BYOL-A and AST but *lowered* them for M2D (to 0.796 / 0.684). — [arXiv 2404.17107](https://arxiv.org/html/2404.17107v1)
- Listen2YourHeart trained with location-aware weak labels: windows from spots where the murmur is audible are labelled present, others absent. Window predictions were averaged per recording, then aggregated to patient. — [arXiv 2208.14845](https://arxiv.org/html/2208.14845v4); [CinC2022-298](https://www.cinc.org/archives/2022/pdf/CinC2022-298.pdf)
- Murmur grading (Elola et al., IEEE JBHI 2023; arXiv Sep 2022). Absent/soft/loud at patient level, using an ensemble of 15 ResNets with channel attention on mel spectrograms plus a recording-to-patient decision rule. 10-fold CV UAS 86.3%, UAF1 81.6%; soft sensitivity 75.8% (F1 66.8%); hidden test UAS 80.4%, F1 75.8%. Grade was treated nominally. — [arXiv 2209.13385](https://arxiv.org/abs/2209.13385)

### Inferences
- The project's attention-over-spots pool is a standard attention-MIL choice. Evidence suggests also trying (a) per-spot heads with max or max-severity fusion, which match how CirCor attributes are defined (the annotator describes the murmur where it is most audible), and (b) mean or LSE pooling as baselines, since rule choice flipped outcomes by encoder.
- The 2611.03654 numbers (UMS up to 93.8 from 2-6 MFCCs and tree models, on classes as small as n=13) are suspiciously high. They likely reflect optimistic segment selection and 5-fold variance on tiny classes; treat them as non-comparable until reproduced. Their direction (simple per-spot classical models beat a joint deep model at this data size) is consistent with Section 8.
- Beat-level MIL (instances = cardiac cycles from the CirCor segmentation) is a further option for timing and shape, where within-cycle position matters. No PCG evidence on attribute tasks was found.

### Gaps
- No PCG paper found compares attention-MIL against max/mean/LSE pooling head-to-head with numbers.
- The MIL PLOS paper's numbers were not retrieved.

## 4. Handling tiny classes (class-balanced loss, focal, logit adjustment, LDAM, resampling, decoupling)

### Takeaway
There is no PCG-specific head-to-head evidence. Long-tail methods are validated mainly on large image benchmarks (ImageNet-LT, iNaturalist, Places-LT), and medical comparisons are sparse. The one PCG attribute paper found that naive oversampling *hurt* patient-level performance. Decoupled classifier re-balancing fits naturally with frozen embeddings.

### Cited Findings
- Decoupling (Kang et al., ICLR 2020). Strong long-tail performance is achievable "by adjusting only the classifier" on representations learned with instance-balanced sampling (cRT, tau-normalisation, LWS). Set SOTA on ImageNet-LT, Places-LT and iNaturalist at the time. Exact numbers were not retrieved. — [arXiv 1910.09217](https://arxiv.org/abs/1910.09217)
- A 2023 long-tail survey and benchmark proposes new evaluation metrics and covers re-weighting, re-sampling, logit adjustment and decoupling families. — [arXiv 2302.01507](https://arxiv.org/pdf/2302.01507)
- Medical long-tail example (arXiv Feb 2025, Hyper-Kvasir and others): the authors' method beats decoupling and focal-loss baselines by several points in balanced accuracy, F1 and AUC. It is image data and the snippet only. — [arXiv 2502.03238](https://arxiv.org/html/2502.03238v1)
- In PCG grading, balancing by adding minority segments degraded patient-level UMS from 93.81 to 77.89. — [arXiv 2611.03654](https://arxiv.org/html/2611.03654)
- In CirCor presence work, class-proportional CE weights are the norm (e.g., Niizumi et al. 2024). The mean-teacher study used no imbalance correction, and its minority Unknown class performed poorly. — [arXiv 2404.17107](https://arxiv.org/html/2404.17107v1); [PMC11511235](https://pmc.ncbi.nlm.nih.gov/articles/PMC11511235/)

### Inferences
- With frozen embeddings, the project is already partly "decoupled". The cheap and principled options are post-hoc logit adjustment (subtract tau*log prior at inference, tuned on the inner fold) and classifier re-training with class-balanced sampling on a fixed MLP trunk. Both cost seconds on CPU and are easy to A/B.
- Focal loss and LDAM add hyperparameters that n=12-33 classes cannot tune reliably. With weighted CE already in place, gains are likely within CV noise. This is inference, not evidence.
- With n=12, any method comparison has very wide confidence intervals: one patient is about 8% of class recall. Repeated partitions (the project's D28) and paired tests are more important than the choice among loss variants.

### Gaps
- No PCG or medical-audio head-to-head of CB loss / focal / logit adjustment / LDAM / balanced softmax was found.
- The Kang et al. and Menon et al. (logit adjustment) numbers were not retrieved here.

## 5. Ordinal regression for grades; hierarchical/conditional multi-task heads; effect of multi-task on rare tasks

### Takeaway
CORN (conditional ordinal) improves on CORAL in its authors' benchmarks, but there is no PCG grading evidence. In a non-medical study CORN mostly changed error *severity* (more near-misses) rather than accuracy. On CirCor attributes, the one direct comparison found a single multi-task network worse than per-task models, though confounded with fusion strategy.

### Cited Findings
- CORN (Shi, Cao, Raschka; Pattern Analysis and Applications 2023, arXiv Nov 2021). Removing CORAL's weight-sharing constraint "improves the performance substantially" over CORAL. The abstract gives no cross-entropy comparison numbers. — [arXiv 2111.08851](https://arxiv.org/abs/2111.08851)
- Spoken language assessment (ISCA SLaTE 2025): overall accuracy was similar between categorical CE and CORN, but CORN gave more near-miss predictions. — [ISCA SLaTE 2025](https://www.isca-archive.org/slate_2025/porwal25_slate.pdf)
- Ordinal + CE dual loss for lumbar vertebra CT grading reportedly beat CE alone. It is image data and the numbers were not retrieved. — [MDPI Diagnostics 15(23):2949](https://www.mdpi.com/2075-4418/15/23/2949)
- CirCor grading has been treated nominally in published work: Elola et al. (absent/soft/loud, ResNet ensemble) and Nogueira et al. (3-class nominal). — [arXiv 2209.13385](https://arxiv.org/abs/2209.13385); [arXiv 2611.03654](https://arxiv.org/html/2611.03654)
- Multi-task vs single-task on CirCor attributes. A single multi-input multi-output CNN (5 heads, equal loss weights) reached 72.59-79.40 UMS versus 73.86-80.00 for per-task multi-input CNNs and 85.56-93.81 for per-task late fusion. The authors list equal task weighting as a limitation. — [arXiv 2611.03654](https://arxiv.org/html/2611.03654)
- A fine-tuned audio-LLM (Qwen2-Audio, arXiv Jan 2025) on 11 CirCor murmur features found timing, shape, pitch and quality learnable, but grading performed poorly. — [arXiv 2501.13884](https://arxiv.org/pdf/2501.13884)

### Inferences
- With 3 CirCor grade levels in practice (systolic I/IV, II/IV, III/IV; diastolic rarer), an ordinal head (CORN, or a cumulative-link / threshold model on the MLP output) is cheap and mainly helps the error distribution and MAE. Expect small or no accuracy change. Report MAE or quadratic-weighted kappa alongside accuracy to see any benefit.
- The project's finding that hierarchical presence->attribute was slightly worse than flat is consistent with the multi-task underperformance above, and with negative transfer to rare heads. Options: per-task heads trained separately on shared frozen embeddings; uncertainty-weighted or GradNorm task weighting (no PCG evidence found); or evaluating attributes only on murmur-present patients (conditional evaluation), which removes the 465-negative dominance.

### Gaps
- No PCG or medical-audio study comparing CORAL/CORN/cumulative-link vs CE for murmur grade was found.
- No study tests task-weighting schemes on CirCor attributes.

## 6. Label noise from a single annotator

### Takeaway
CirCor murmur labels and attributes come from one cardiac physiologist with no reliability statistics, so label noise is unquantified. No PCG study testing robust losses, label smoothing or co-teaching against annotation noise was found. General sound-event evidence shows small gains (about 2-3%).

### Cited Findings
- CirCor annotation: murmur annotation "was performed by the same annotator for the entire dataset", a cardiac physiologist who classified murmurs blindly. Outcome labels came from pediatric cardiologists who were not the auscultation annotators. No inter-rater agreement is reported. "Unknown" applies when presence was unclear to the annotator, and 119 participants with poor-quality recordings were labelled unknown. — [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Model-agnostic label-noise fixes for sound event classification (label smoothing, mixup, noise-robust losses): up to 2.5% accuracy gain across two CNNs. — [arXiv 1910.12004](https://arxiv.org/pdf/1910.12004)
- Noise-robust L_q loss on web-audio with noisy labels: +2.7% (full set) and +1.9% (noisy subset) accuracy over baseline. — [arXiv 1901.01189](https://arxiv.org/pdf/1901.01189)
- In cardiac ECG, label noise degrades classifiers, and self-learning label correction was reported to help (Physiol. Meas. 2022). It is not PCG and the snippet was fragmentary. — [IOP Physiol Meas ac89cb](https://iopscience.iop.org/article/10.1088/1361-6579/ac89cb/pdf)

### Inferences
- Label smoothing (0.05-0.1) on the attribute heads is the only near-free option. Co-teaching needs enough samples per class to tell clean from noisy by loss ranking, which n=12-33 does not provide.
- Single-annotator noise cannot be separated from model error without a second rater. The strongest practical step is to bound it with clinical consistency checks (for example, grade vs outcome, or pitch vs quality co-occurrence) rather than with a robust loss.

### Gaps
- No PCG study of annotation-noise-robust training was found. A "NoiseMix" heart-sound method claiming robustness to label noise surfaced only as a fragmentary snippet and was not verified.

## 7. Semi-supervised learning / pseudo-labelling and distillation

### Takeaway
Mean-teacher SSL with PhysioNet 2016 as unlabeled data gives measurable CirCor presence gains: +0.028 to +0.052 murmur score at 20% labels, and +0.011 at 80% labels. The gains shrink as labeled data grows and are reported on CV folds, not a hidden test. No evidence was found for attributes or for distillation from ensembles in PCG.

### Cited Findings
- Luo et al. (Sensors 2024), mean teacher, CirCor 2022 labeled + unlabeled (2022 folds or PhysioNet 2016 subset "v2016-e", 2,054 recordings):

  | Setting | Murmur score | AUC |
  |---|---|---|
  | 20% labeled, supervised | 0.7020 | 0.7951 |
  | + 20% unlabeled | 0.7298 | 0.8217 |
  | + 40% unlabeled | 0.7418 | 0.8398 |
  | + 60% unlabeled | 0.7540 | 0.8562 |
  | 80% labeled, supervised | 0.8074 | 0.8936 |
  | 80% labeled + 100% v2016-e unlabeled | 0.8180 | 0.9004 |

  Evaluation used CV validation folds with no hidden test. There was no class-imbalance correction, and Unknown performed poorly. — [PMC11511235](https://pmc.ncbi.nlm.nih.gov/articles/PMC11511235/)
- Earlier restricted-data heart-sound work (arXiv Jun 2020): semi-supervised methods beat supervised baselines when labels were scarce, and the authors suggested pseudo-labelling as promising. — [arXiv 2006.02610](https://arxiv.org/pdf/2006.02610)
- The 2022 Challenge summary reports that a voting ensemble of diverse team algorithms beat the individual algorithms for murmur detection but not for clinical outcome. — [Challenge 2022 paper, medRxiv](https://www.medrxiv.org/content/10.1101/2022.08.11.22278688v2.full); [PMC10495026](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10495026/)

### Inferences
- External unlabeled PCG (PhysioNet 2016, BMD-HS, HLS-CMDS) carries no attribute labels. Pseudo-labelling attributes on it would spread the single annotator's biases and a different recording-device distribution. The most defensible use is presence-head consistency or pseudo-labels, which can help the shared trunk. Expect attribute gains to be indirect and small.
- On frozen embeddings, mean teacher reduces to consistency regularisation of the MLP across augmented-embedding views. That is cheap on CPU once augmented embeddings are cached.
- Distilling the 3-seed ensemble into one MLP mainly saves inference cost and gives no accuracy gain by itself. Ensemble soft targets can act as label smoothing on rare classes; no PCG evidence was found.

### Gaps
- No PCG paper on pseudo-labelling for murmur attributes, or on ensemble distillation for PCG, was found.

## 8. Gradient boosting / linear models on strong embeddings vs neural heads

### Takeaway
On CirCor attributes, per-spot tree ensembles (RF/XGBoost on MFCCs) with late fusion beat jointly trained CNNs by 7-16 UMS points (one paper; numbers likely optimistic). In bioacoustics, linear probes on strong frozen embeddings are the standard few-shot baseline, but attention or prototype probes sometimes win. No head-to-head on CirCor embeddings was found.

### Cited Findings
- Per-spot SVM/RF/XGBoost/DT with max-severity fusion gave best UMS 85.56-93.81 on CirCor attributes, versus 72.59-80.00 for joint CNNs. The best model and MFCC dimensionality differed by task. — [arXiv 2611.03654](https://arxiv.org/html/2611.03654)
- Bioacoustics: Perch 2.0 embeddings are recommended for building *linear* classifiers with few labelled examples, with logistic regression at k=4-32 per class as the protocol. — [NeurIPS 2025 Perch 2.0](https://neurips.cc/virtual/2025/131491)
- Bird-MAE: prototype probes beat linear probes by up to 37 mAP points on frozen MAE features. The authors note MAE features often underperform with linear probing. — [arXiv 2504.12880](https://arxiv.org/html/2504.12880v4)
- Audio probing study: most bioacoustic benchmarks use a fixed low-capacity linear probe on the final layer; richer probing (patch tokens, multi-layer) helps. — [arXiv 2509.24901](https://arxiv.org/pdf/2509.24901)
- The CirCor 2022 Challenge winner (CUED Acoustics) used an RNN + hidden semi-Markov model (segmentation-aware) and won both tasks. Its reported sensitivity was 92.7% for murmur-present and 77.6% for murmur-absent. Top teams commonly used time-frequency features, with methods ranging from engineered features + classical ML to deep learning. — [PLOS Digit Health pdig.0000436](https://journals.plos.org/digitalhealth/article?id=10.1371%2Fjournal.pdig.0000436); [Challenge 2022](https://moody-challenge.physionet.org/2022/)

### Inferences
- For classes with n=12-33, an L2-regularised logistic regression (or a shallow LightGBM with strong regularisation) on pooled frozen embeddings per task is a strong, cheap baseline that the MLP should be required to beat under the same repeated-partition protocol. Consider also per-spot fitting plus max/attention fusion.
- Using multi-layer AST features (averaging intermediate layers) instead of only the final layer is a cheap probe upgrade with general-audio evidence (2509.24901). It has not been tested for PCG.
- Engineered timing features from the CirCor segmentation (murmur position within systole, envelope slope for shape) could help timing and shape more than any loss change, since AST embeddings are clip-pooled and may lose within-cycle position. This is inference from the label definitions; no paper was found that tests it on attributes.

### Gaps
- No paper was found comparing logistic regression / GBM vs MLP heads on frozen AST (or any foundation-model) embeddings for CirCor attributes.

## Cross-cutting feasibility summary (inference, for the report writer)

| Paradigm | Evidence in PCG | Typical reported effect | CPU / 5.8 GB feasibility |
|---|---|---|---|
| Swap or add frozen encoder (M2D, BYOL-A) | Strong (presence) | Frozen M2D vs AST +0.13 W.acc | Embedding extraction only: feasible (check M2D RAM) |
| Fine-tune encoder | Strong (presence) | M2D FT 0.832 vs frozen 0.737 W.acc | Hard on CPU; partial or last-layer only |
| In-domain SSL from scratch | Moderate | +0.11 W.acc over weak baseline; same with 3x fewer labels | Small 1D CNN only; slow |
| SpecAugment / filter / noise / reverse | Moderate | Backbone-dependent, from about 0 to +0.2 W.acc | Requires re-embedding; cache K views offline |
| PCGmix beat-splicing | Moderate (normal/abnormal) | Beats other augmentations at small n | Feasible with CirCor segmentation |
| Mean teacher with PhysioNet 2016 | Moderate (CV only) | +0.01 to +0.05 murmur score | Feasible on cached embeddings |
| Attention-MIL vs max/late fusion | Weak to moderate | Late fusion beat joint CNN by 7-16 UMS (attributes) | Trivial |
| Logit adjustment / cRT | None in PCG | Unknown here | Trivial |
| Ordinal (CORN) for grade | None in PCG | Mostly fewer far-misses | Trivial |
| Label smoothing / robust loss | None in PCG | About 2-3% in sound events | Trivial |
| LR/GBM vs MLP on embeddings | Weak (MFCC trees) | Trees beat CNNs on attributes | Trivial |
