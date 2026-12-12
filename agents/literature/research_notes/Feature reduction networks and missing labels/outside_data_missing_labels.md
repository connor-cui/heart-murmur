# Using outside PCG datasets with missing, partial or mismatched labels to improve a small CirCor murmur-attribute model

Scope: CirCor DigiScope target (598 complete-spot children + 344 partial-spot children with labels; timing/shape/pitch/quality, rare classes 12-55 children), ~7,060 outside recordings (PhysioNet 2016, ZCHSound, PASCAL, Yaseen, BMD-HS) with the same 835 band x phase features, none carrying target labels. Already tried: (1) 1-D CNN conv pretraining on per-dataset normal/abnormal heads, then fine-tuning: no gain on timing, lower on shape; (2) PCA fitted on outside recordings: 0.557 vs 0.606 for CirCor-fitted PCA. CPU only. Searched December 2026.

Source-tag convention: links marked "(canonical, not re-fetched)" are well-known papers cited from their arXiv abstract page without being re-read in this session; the claim attached is the paper's headline finding only.

## 1. Multi-task learning with masked (partial) labels

### Takeaway
A masked-loss shared encoder is the standard way to train on datasets with different label sets, and on CirCor a single multi-output model for all five attributes already works but trails per-task models. Outside-dataset heads are related tasks in name only (normal/abnormal, adult valve disease), so they should get small or adaptive weights and target-only early stopping. Gains in small biomedical data are real but often uneven across tasks.

### Cited Findings
- Masked loss is the standard approach: compute the loss only on labels a sample has, so missing labels are never treated as negatives — [dlology tutorial](https://www.dlology.com/blog/how-to-multi-task-learning-with-missing-labels-in-keras/); MultiTalent applies loss only to classes annotated in each source dataset while predicting all classes — [arXiv 2404.15718](https://arxiv.org/pdf/2404.15718).
- In few-shot biomedical relation extraction, multi-task training hurt one dataset under full data, but every dataset benefited in low-resource settings — [Springer AIR 2023](https://link.springer.com/article/10.1007/s10462-023-10484-6).
- Negative transfer can be predicted and avoided by source-task subset selection using relevance scores — [OpenReview](https://openreview.net/pdf?id=KgfFAI9f3E). Earlier: negative transfer happens when source and target distributions differ and is worse when target labels are scarce — [Wang et al. CVPR 2019, arXiv 1811.09751](https://arxiv.org/abs/1811.09751) (canonical, not re-fetched).
- Which tasks help each other is empirical and not predictable from intuition; task grouping should be searched — [Standley et al. ICML 2020, arXiv 1905.07553](https://arxiv.org/abs/1905.07553) (canonical, not re-fetched).
- Task weighting options: homoscedastic-uncertainty weighting, learned log-variance per task — [Kendall et al. 2018, arXiv 1705.07115](https://arxiv.org/abs/1705.07115); gradient-norm balancing — [GradNorm, arXiv 1711.02257](https://arxiv.org/abs/1711.02257); projecting away conflicting gradients — [PCGrad, arXiv 2001.06782](https://arxiv.org/abs/2001.06782) (all canonical, not re-fetched).
- CirCor-specific MTL evidence: Nogueira et al. (arXiv, Aug 2026) trained a four-input, five-output CNN (timing, shape, pitch, grade, quality) on 735 complete-spot CirCor patients with equal task weights; it reached unweighted mean sensitivity (UMS) 72.6% (pitch) to 79.4%, versus per-task late fusion of RF/XGBoost on MFCCs at 85.6-93.8% UMS. The authors list equal weights and no hierarchy between attributes (timing-shape, grade-quality) as limitations — [arXiv 2611.03654](https://arxiv.org/pdf/2611.03654). Caution: the late-fusion numbers are very high (grading 93.8% UMS, normal recall 99.8%) with only author-guided tuning and 5-fold CV; treat as optimistic until replicated.
- Same paper: naively balancing training by adding all minority-class segments degraded patient-level performance under max-severity fusion, because it added non-representative noisy segments — [arXiv 2611.03654](https://arxiv.org/pdf/2611.03654).
- Xu et al. (2023) used a hierarchical multi-task module specifically to prevent negative interference between murmur detection and grading on CirCor, and reported beating SOTA on detection, grading and risk (exact numbers not retrieved) — [Health Inf Sci Syst 2023, PMC10692066](https://pmc.ncbi.nlm.nih.gov/articles/PMC10692066/).
- A 2026 preprint argues partially labeled tasks can still shape a shared latent and extends the idea to medical imaging — [arXiv 2607.16285](https://arxiv.org/pdf/2607.16285) (preprint; not checked in detail).

### Inferences
- The failed CNN pretraining matches the negative-transfer pattern: binary normal/abnormal targets from mostly adult, multi-device data push the encoder toward "is this recording abnormal in dataset X" (which partly means "which device/dataset"), not toward systolic envelope shape. Shape dropping while timing stayed flat is consistent with shape needing fine within-systole envelope detail that abnormal-vs-normal does not reward.
- Recipe (CPU, minutes per fold): small MLP on the 835 features (or CirCor-fitted PCA scores), 1-2 hidden layers of 64-128, dropout 0.3-0.5. Heads: the 4 CirCor attribute heads (+ murmur present/absent and grade as auxiliary CirCor heads, which are in-domain and cover all 942 children) and optional outside heads (one per outside dataset). Loss = sum over heads of mask * CE, with outside-head weight fixed small (0.05-0.3) or learned via uncertainty weighting, but clamp so outside tasks cannot dominate. Early-stop and select on CirCor validation macro metric only. Run a "CirCor-only heads" arm first: in-domain auxiliary heads (presence, grade, the other three attributes) are the most likely to help, since they share population, device and annotator.
- Add a cheap ablation per outside dataset (leave-one-dataset-in) rather than all-at-once; Standley-style grouping says the useful subset cannot be guessed.

### Gaps
- Found no PCG paper that trains one masked-loss model jointly on CirCor attributes plus outside datasets with different label sets; evidence is indirect (other medical domains).
- No published task-weighting comparison for CirCor attributes.

## 2. Weak supervision and disease-to-murmur label mapping

### Takeaway
Mapping diagnoses to murmur attributes is clinically grounded for a few defects (VSD holosystolic, PDA continuous, Still's vibratory mid-systolic, AS crescendo-decrescendo), but the mapping is many-to-many and population-dependent, so mapped labels are best used as auxiliary heads or low-weight soft labels, not as substitutes for CirCor labels. No published PCG work was found that builds murmur-attribute labels from diagnoses.

### Cited Findings
- Pediatric murmur patterns: VSD is holosystolic at the left mid-sternal border, higher-pitched and louder when small, lower-pitched and softer when large; Still's murmur is mid-systolic, grade 2-3, musical/vibratory, and is the main innocent mimic of VSD; PDA is continuous with late-systolic accentuation; venous hum is a continuous innocent mimic with louder diastolic component — [Eur Heart J Digital Health table, PMC9707892](https://pmc.ncbi.nlm.nih.gov/articles/PMC9707892/table/ztab059-T3); innocent murmurs are short and not holosystolic, holosystolic is a referral red flag — [AAFP 2022](https://www.aafp.org/afp/2022/0300/p250); [AAFP 2011](https://www.aafp.org/pubs/afp/issues/2011/1001/p793.html).
- The VSD example shows why mapping is noisy: pitch and loudness for the same diagnosis flip with defect size — [PMC9707892](https://pmc.ncbi.nlm.nih.gov/articles/PMC9707892/table/ztab059-T3).
- ZCHSound: 1,259 children, Zhejiang University Children's Hospital, electronic stethoscopes, 2020-2022, split into a filtered high-quality and a noisier low-quality subset; a later paper counts 566 CHD cases across several categories; authors' RF reached F1 90.3% for normal vs pathological — [ZCHSound, IEEE TBME 2024](https://bohrium.dp.tech/paper/arxiv/2409.00724); [arXiv 2604.24767](https://arxiv.org/pdf/2604.24767). Per-defect counts (VSD/ASD/PDA) and stethoscope model not confirmed.
- Yaseen: 1,000 recordings, 200 each of normal, AS, MR, MS, MVP, 8 kHz, mean 2.4 s (range 1.2-4.0 s) — [AuscultaBase paper, arXiv 2411.07547](https://arxiv.org/pdf/2411.07547). Very short clips mean only ~2-4 beats per recording, so beat-phase features will be noisy.
- Snorkel/data programming: a generative label model learns accuracies and correlations of labeling functions without ground truth; labeling functions may abstain; combining high-accuracy/low-coverage and low-accuracy/high-coverage sources requires quality weighting — [Snorkel, arXiv 1711.10160](https://arxiv.org/pdf/1711.10160); [Ratner et al. VLDB 2017](https://www.cl.cam.ac.uk/~ey204/teaching/ACS/R244_2018_2019/papers/Ratner_VLDB_2017.pdf). In clinical phenotyping, majority vote vs Snorkel vs Bayesian aggregation is itself a choice to test — [PMC12153169](https://pmc.ncbi.nlm.nih.gov/articles/PMC12153169).
- Clinician-in-the-loop weak labeling notes labeling functions can be "sporadically inaccurate, or even inconsistent" — [arXiv 2407.07982](https://arxiv.org/pdf/2407.07982).

### Inferences
- A label model needs several overlapping labeling functions per sample to estimate their accuracies. Here each outside recording has one diagnosis, so there is effectively one labeling function per dataset; Snorkel's main advantage (learning source accuracies from agreement) does not apply. A hand-written soft mapping table is the realistic version.
- Candidate mapping (clinical prior, unverified against data): VSD -> holosystolic, plateau, harsh, pitch uncertain; MR (Yaseen/BMD-HS) -> holosystolic, plateau, blowing, high; AS -> mid-systolic, diamond (crescendo-decrescendo), harsh, medium-high; MVP -> mid/late systolic, click-related, shape uncertain; PDA -> continuous (no CirCor systolic class matches cleanly); MS -> diastolic rumble, low (CirCor diastolic murmurs are too rare to target); normal -> "no murmur" (this one is the most reliable mapping). Several CirCor classes (early-systolic, decrescendo shape, low pitch) have no clean diagnosis source, so mapped labels cannot help the rarest classes, which are where help is needed.
- How to use safely: (a) as an auxiliary head predicting the diagnosis itself (keeps the label honest), or (b) as soft targets for the CirCor heads with weight 0.05-0.2 and label smoothing, only for the best-matching pairs (VSD/MR -> holosystolic; AS -> diamond). Check by asking whether the CirCor-trained model, applied to ZCHSound VSD recordings, already predicts holosystolic more often than for ZCHSound normals; if it does not, the domain gap is too large for mapped labels to carry signal.
- Tolerable noise: no PCG-specific number found. General deep learning results show robustness to large amounts of uniform label noise only when clean labels are plentiful; with rare classes of 12-55, noisy labels that are systematically wrong (adult AS vs pediatric diamond murmurs) are more dangerous than random noise.

### Gaps
- No published PCG example of deriving timing/shape/pitch/quality labels from diagnoses was found.
- No accuracy threshold for labeling functions in medical weak supervision was found.

## 3. Semi-supervised and self-supervised learning on tabular features (~500 labeled)

### Takeaway
On small tabular data, tree-based pseudo-labeling and strong supervised baselines (GBDT, TabPFN-style models) usually match or beat neural SSL (VIME, SCARF, SubTab). SSL helps most when the unlabeled pool shares the labeled class distribution; outside data with different classes and devices is exactly the case where SSL can hurt. In-domain priors such as band x phase features absorb much of what SSL would learn.

### Cited Findings
- SCARF (contrastive pretraining via random feature corruption) improved accuracy on 69 OpenML-CC18 datasets, most clearly when only 25% of training data was labeled, also under label noise, and boosted self-training and tri-training — [SCARF ICLR 2022, arXiv 2106.15147](https://arxiv.org/pdf/2106.15147).
- Proper pretraining improves tabular DL, sometimes enough to beat GBDTs; target-aware objectives beat unsupervised ones; simple self-prediction (masked-feature reconstruction) matches contrastive; biggest gains for plain MLPs; evaluated on 11 mid-to-large datasets (not ~500 samples) — [Rubachev et al. arXiv 2207.03208](https://arxiv.org/abs/2207.03208v2).
- Self-training with GBDTs and regularized pseudo-labels works for tabular data — [arXiv 2302.14013](https://arxiv.org/pdf/2302.14013); DIPS (data-centric pseudo-label cleaning) beat VIME across real tabular datasets — [arXiv 2406.13733](https://arxiv.org/pdf/2406.13733); CAST benchmarks VIME, SubTab, SCARF, SwitchTab with cluster-aware confidence for self-training — [arXiv 2310.06380](https://arxiv.org/pdf/2310.06380).
- Informal benchmark (not peer reviewed): XGBoost robust pseudo-labeling mean balanced accuracy 0.716 vs SCARF 0.687 vs VIME 0.686 under label scarcity; authors say pseudo-labeling is not uniformly useful — [GitHub dansuissa/tabular-foundation-ssl](https://github.com/dansuissa/tabular-foundation-ssl).
- SSL can degrade "drastically" when unlabeled data has a different class distribution than labeled data; authors suggest paying for labels rather than adding unrelated unlabeled data — [Oliver et al. NeurIPS 2018, arXiv 1804.09170](https://arxiv.org/abs/1804.09170).
- Pseudo-labeling suffers confirmation bias; mixup and a minimum share of labeled samples per batch mitigate it — [Arazo et al. arXiv 1908.02983](https://arxiv.org/abs/1908.02983) (canonical, not re-fetched). Mean teacher — [arXiv 1703.01780](https://arxiv.org/abs/1703.01780); FixMatch (confidence threshold ~0.95 on weak-augmentation pseudo-labels) — [arXiv 2001.07685](https://arxiv.org/abs/2001.07685); SubTab — [arXiv 2110.04361](https://arxiv.org/abs/2110.04361) (canonical, not re-fetched).
- TabPFN-2.5 report: default TabPFN-2.5 beats default XGBoost on 100% of small-to-medium classification datasets (up to 10k rows, 500 features) (authors' claim) — [arXiv 2511.08667](https://arxiv.org/html/2511.08667v2). An independent benchmark (older TabPFN 1.0) found tuned trees equal or better on some datasets and much faster at inference — [arXiv 2512.00888](https://arxiv.org/pdf/2512.00888v1). Original TabPFN limited to ~1k samples, numeric features — [arXiv 2207.01848](https://arxiv.org/pdf/2207.01848).
- PCG-specific: with a physiologically motivated 3-band Butterworth filterbank input, SSL (SimCLR/CycleSSL, pretrained on CirCor) beat a random frozen encoder on PhysioNet 2016 by only +0.027 AUROC (0.930 vs 0.903); without the filterbank the gap was +0.053; a 3-band energy handcrafted baseline alone reached 0.828; under end-to-end fine-tuning SSL and random encoders converged (0.960 vs 0.956); on CirCor 3-class grading (n=34 test patients, exploratory) filterbank SSL 0.818-0.873 vs random 0.802 — [Aman et al. MICCAI 2026 workshop](https://papers.miccai.org/miccai-2026-sat/paper/AFRICAI_035.pdf).

### Inferences
- The 835 band x phase features are already a strong "preprocessing prior" of the kind Aman et al. found absorbs most SSL gains. Expect small returns from SCARF/VIME/masked-feature pretraining on these features, especially with outside-only unlabeled data.
- The PCA result (outside-fitted worse than CirCor-fitted) is the tabular analogue of Oliver et al.: unsupervised structure learned on a differently distributed pool spends components on between-dataset/device variance.
- Recipes ranked by expected value:
  1. Supervised baselines first: TabPFN (check the 835 > 500 feature limit for the version used; feed CirCor-fitted PCA scores or a selected subset) and class-weighted LightGBM/XGBoost. CPU-friendly.
  2. Conservative self-training using only the most CirCor-like outside recordings (ZCHSound high-quality subset first): train on CirCor, predict outside, accept per class only the top-k most confident (k proportional to CirCor class frequency, so rare classes are not flooded), sample weight 0.1-0.3, one or two rounds, never let pseudo-labels exceed labeled count per class. Gate by the domain classifier (Section 4). Evaluate with pseudo-labeling inside each CV fold only.
  3. If an MLP is used: masked-feature reconstruction (Rubachev's self-prediction) pretraining on CirCor + ZCHSound only, then fine-tune; include a random-init control and a "pretrain on CirCor only" control (Aman et al.'s attribution ladder).
- Do not use FixMatch/mean teacher style consistency on these features unless a meaningful tabular augmentation exists (feature corruption à la SCARF is the only obvious one).

### Gaps
- No study found that tests tabular SSL at ~500 labeled samples with rare classes of 12-55 and a domain-shifted unlabeled pool.
- No result found for TabPFN in semi-supervised mode.

## 4. Domain shift: measuring it, aligning it, choosing which outside data to use

### Takeaway
PCG cross-dataset transfer is weak in both directions between CirCor and PhysioNet 2016, adversarial adaptation helps only on homogeneous targets and hurts on heterogeneous ones, and representations trained on mixed corpora tend to encode the dataset rather than the pathology. Measure shift with a domain classifier first, then use only the closest datasets/recordings, aligned with per-domain normalization or CORAL.

### Cited Findings
- Kutlu & Çolak (J Clin Med, Oct 2026): CirCor-trained models scored internal AUROC 0.82-0.90 but 0.601-0.738 zero-shot on PhysioNet 2016 (heterogeneous, multi-source); reverse direction (2016 -> CirCor) AUROC 0.612-0.677; on homogeneous Yaseen up to 0.985. DANN on a CNN-BiLSTM raised Yaseen AUROC 0.806 -> 0.916 but lowered PhysioNet 2016 0.727 -> 0.675 (both DeLong p<0.001). Removing ambiguous "unknown" CirCor recordings raised internal AUROC but lowered external transfer. Only two external targets, so the homogeneity explanation is a hypothesis — [JCM 15(20):8058](https://www.mdpi.com/2077-0383/15/20/8058).
- An autoencoder trained on two PCG corpora separated the datasets rather than the pathology classes; stethoscope-dependent variance was blamed; proposed Domain Balanced Training (balancing domains within each mini-batch) and learnable filterbanks — [Humayun et al. arXiv 1910.00498](https://arxiv.org/pdf/1910.00498).
- Sampling rates differ: Yaseen 8 kHz, PhysioNet 2016 2 kHz, CirCor 4 kHz — [arXiv 2411.07547](https://arxiv.org/pdf/2411.07547). PhysioNet 2016 is "a collection of 9 heart sound datasets, without a unified standard" — same source.
- PhysioNet 2016 recordings sampled at 2 kHz cannot contain content above 1 kHz; any band features above that are empty after resampling to 4 kHz (inference from the sampling rate; check which of the 835 features are affected).
- Alignment methods: CORAL matches second-order statistics of source to target features, no labels needed — [Sun et al. arXiv 1511.05547](https://arxiv.org/abs/1511.05547); AdaBN recomputes batch-norm statistics per domain — [Li et al. arXiv 1603.04779](https://arxiv.org/abs/1603.04779); domain-specific batch norm — [Chang et al. arXiv 1906.03950](https://arxiv.org/abs/1906.03950); DANN gradient-reversal — [Ganin et al. arXiv 1505.07818](https://arxiv.org/abs/1505.07818); shift detection via a domain classifier and two-sample tests — [Rabanser et al. "Failing Loudly", arXiv 1810.11953](https://arxiv.org/abs/1810.11953) (all canonical, not re-fetched).
- Device shift in non-PCG audio: DANN and CDAN evaluated for device invariance in acoustic scene classification — [arXiv 2607.25887](https://bytez.com/docs/arxiv/2607.25887/paper).

### Inferences
- Measure first (CPU, seconds): for each outside dataset X, fit a logistic regression or small GBDT to classify CirCor vs X on the 835 features with 5-fold CV. AUROC near 1.0 means features alone identify the dataset; anything pooled will partly learn "dataset". Repeat after per-dataset z-scoring and after CORAL to see how much shift is first/second order. Also compute CirCor-vs-X AUROC within the "normal" class only, so pathology differences do not inflate the score.
- Selection: use the domain classifier's out-of-fold probability p(CirCor | x) as a propensity. Keep outside recordings with p above a threshold, or weight them by p/(1-p) clipped to [0, 1] (importance weighting). Expected ordering by prior: ZCHSound (children, CHD, electronic stethoscope) > PASCAL > PhysioNet 2016 > BMD-HS/Yaseen (adults, valve disease; Yaseen also very short clips). Confirm with the measured AUROC rather than trusting this order.
- Alignment for tabular features: (1) per-dataset z-score (already done in the PCA test, still worse, so first/second-moment shift is not the only problem); (2) CORAL: whiten each outside dataset with its own covariance and re-color with CirCor's (on the PCA-reduced space to keep covariance estimates stable); (3) for an MLP, domain-specific batch norm. These do not fix label-conditional shift (adult AS murmurs differ from pediatric murmurs), which is the likely root cause of negative transfer here.
- DANN is the riskiest choice given that it hurt on the heterogeneous PhysioNet target and the CirCor target has rare classes where adversarial alignment can collapse class structure.

### Gaps
- No PCG study found that measures domain-classifier AUROC between public PCG datasets on handcrafted features.
- No published evidence found on CORAL/AdaBN for PCG specifically.

## 5. Heart-sound literature on outside-data pretraining (2022-2026)

### Takeaway
Published evidence that pretraining on PhysioNet 2016 or other outside PCG improves CirCor murmur attributes (timing, shape, pitch, quality) is essentially absent; reported gains are small, mostly for binary murmur detection, and often explained by preprocessing. Large multi-source body-sound foundation models did not win on CirCor murmur detection.

### Cited Findings
- The 2022 Challenge encouraged external data (PhysioNet 2016, EPHNOGRAM) for training or transfer learning — [Challenge site](https://moody-challenge.physionet.org/2022/).
- Team matLisboa pretrained part of its network on 2016 data and reported "overfitting still plagues our models"; hidden-test murmur score 0.735, ranked 15th — [CinC 2022 paper 266](https://cinc.org/archives/2022/pdf/CinC2022-266.pdf). Another team noted the 2016 data has no labels relevant to 2022 and used it for SSL — [CinC 2022 paper 298](https://cinc.org/2022/Program/accepted/298_Preprint.pdf). A multitask/transfer entry: [CinC 2022 paper 193](https://www.cinc.org/archives/2022/pdf/CinC2022-193.pdf) (results not extracted).
- Listen2YourHeart: contrastive SSL backbone pretrained on 2016 + 2022 data, frozen, with heads for murmur and outcome; SSL beat end-to-end supervised training; low-pass filtering, rewinding and uniform noise were the most useful augmentations for murmur — [CinC 2022](https://www.cinc.org/archives/2022/pdf/CinC2022-298.pdf); [arXiv 2208.14845](https://arxiv.org/html/2208.14845). Follow-up augmentation study — [arXiv 2312.00502](https://arxiv.org/pdf/2312.00502) (numbers not extracted).
- AuscultaBase (contrastive/self-supervised, 40,317 recordings, 322 h of heart, lung and bowel sounds incl. CirCor, PhysioNet 2016, Yaseen, and two private heart sets): on CirCor murmur present/absent/unknown (T8) macro-F1 41.5 vs CLAP 48.3 and OPERA-CT 44.4 (generic or respiratory audio models), i.e. the auscultation-specific model was not best on the CirCor murmur task; it was best on PhysioNet 2016 normal/abnormal (74.4) — [arXiv 2411.07547](https://arxiv.org/pdf/2411.07547).
- SS-DPPN combines contrastive and masked modeling and reports promising murmur detection — [arXiv 2510.10719](https://arxiv.org/pdf/2510.10719v1) (numbers not extracted).
- Aman et al. 2026: SSL gain over a random encoder is small under a filterbank prior; larger only on raw waveforms or harder tasks; SSL pretraining used CirCor only — [MICCAI 2026 workshop](https://papers.miccai.org/miccai-2026-sat/paper/AFRICAI_035.pdf).
- Murmur grading/attribute estimation with little data is described as an open problem; Elola et al. grading on 442 test patients reached UMS 80.4% (absent 90.7, soft 75.8, loud 84.2) — [PMC10482086](https://pmc.ncbi.nlm.nih.gov/articles/PMC10482086/); summarized in [arXiv 2611.03654](https://arxiv.org/pdf/2611.03654). Fine-tuned Qwen2-Audio on CirCor had poor performance on grading features — [arXiv 2501.13884](https://arxiv.org/pdf/2501.13884).
- Quality (harsh vs blowing) on 164 CirCor patients: 73.6% accuracy, F1 76.8 (harsh) / 67.8 (blowing) — [Wu et al. via arXiv 2611.03654](https://arxiv.org/pdf/2611.03654); [MDPI Appl Sci 14:6825](https://www.mdpi.com/2076-3417/14/15/6825).

### Inferences
- The project's null/negative pretraining results are in line with the literature, not an implementation failure. The literature supports a statement like "outside PCG pretraining is not established to help fine-grained murmur attributes".
- If SSL is retried, the most defensible design is raw-waveform or log-spectrogram contrastive pretraining on CirCor + ZCHSound only, with a random-encoder control, evaluated on the attribute tasks. On the 835 handcrafted features the expected gain is small.

### Gaps
- No paper found that pretrains on outside PCG and reports gains on CirCor timing, shape, pitch or quality specifically.
- Listen2YourHeart and augmentation-study numbers were not extracted; check before quoting.

## 6. Using the 344 partially observed CirCor children (missing spots)

### Takeaway
These children are in-domain and labeled, so they are the safest extra data available; using them almost certainly beats any outside dataset. Masked pooling over available spots (mean/max, or attention with a mask) handles missing spots; evidence suggests simple pooling does about as well as learned attention.

### Cited Findings
- CirCor patients have one to four recordings; some lack locations — [Oliveira et al. 2022](https://www.researchgate.net/publication/357234614_The_CirCor_DigiScope_Dataset_From_Murmur_Detection_to_Murmur_Classification).
- Nogueira et al. restricted to 735 complete-spot patients because the synchronous multi-input model requires all four; they list excluding incomplete patients as a limitation — [arXiv 2611.03654](https://arxiv.org/pdf/2611.03654).
- Conventions for missing locations in grading: murmur set to grade I/VI by default when not all locations available — [MDPI 14:6825](https://www.mdpi.com/2076-3417/14/15/6825); counted as "soft" when locations missing and murmur present — [PMC10482086](https://pmc.ncbi.nlm.nih.gov/articles/PMC10482086/). This matters for whether partial-spot labels are as reliable as full-spot labels.
- Multiple instance learning with patient-level labels can infer recording-level murmur presence — [PLOS Digital Health, PMC10950224](https://journals.plos.org/digitalhealth/article?id=10.1371%2Fjournal.pdig.0000461).
- Open-source project: shared CNN per position + masked attention fusion that excludes missing positions; ablations found multi-position fusion mattered more than attention weights, which performed about like mean pooling (not peer reviewed) — [GitHub open-stethoscope](https://github.com/NoahIsARider/open-stethoscope).
- Set-based pooling: Deep Sets (permutation-invariant sum/mean pooling) — [arXiv 1703.06114](https://arxiv.org/abs/1703.06114); Set Transformer — [arXiv 1810.00825](https://arxiv.org/abs/1810.00825); attention-based MIL pooling — [Ilse et al. arXiv 1802.04712](https://arxiv.org/abs/1802.04712); HeMIS (per-modality encoders, then mean and variance across available modalities, robust to missing modalities) — [arXiv 1607.05194](https://arxiv.org/abs/1607.05194) (all canonical, not re-fetched).

### Inferences
- Recipe (CPU): shared per-spot encoder (MLP on that spot's 835 features, or a linear layer on PCA scores) + learned spot-ID embedding added to each spot's representation (AV/PV/TV/MV are not interchangeable) + masked pooling: concatenate masked mean and masked max (HeMIS-style mean + variance also fine). Train with spot dropout on complete-spot children (randomly drop 1-2 spots with p≈0.3) so the model sees the same missingness pattern as the 344. Train on all 942 labeled children; report the primary metric on the 598 complete-spot children as before, plus a separate score on the partial group.
- Tree/tabular version without a network: per-patient features = masked mean, max and std over available spots of each feature, plus a missingness indicator per spot; GBDTs handle NaN natively for spot-specific columns.
- Check label comparability: if partial-spot attribute labels follow a different convention (as for grade), add a "partial" indicator input or a lower sample weight for those children.

### Gaps
- No published CirCor attribute model trained on partial-spot children was found, so the size of the gain is unknown.
