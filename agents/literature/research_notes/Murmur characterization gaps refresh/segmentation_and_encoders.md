# Heart-sound segmentation and audio encoders for the CirCor murmur project

Pages visited and repo/licence checks on 2026-11-17. GitHub metadata came from the public GitHub REST API (`api.github.com/repos/...`), and file listings from the GitLab API at git.lih.lu. No accounts were used and no gated terms were accepted. "Local measurement" means something read from this project's own files or checkpoint.

---

## A1. Reference segmentation methods and their reported performance

### Takeaway
The standard reference is Springer's LR-HSMM. It reports F1 of about 95.6% on its own 112-patient set and 98.5% / 97.2% across the eight PhysioNet 2016 databases. The CNN+HSMM method of Renna et al. reports 93.9% sensitivity and 94% PPV on PhysioNet 2016. None of these numbers are comparable to CirCor children with loud murmurs. CirCor's own segmentation labels were partly produced by these algorithms, so they are not a neutral ground truth.

### Cited Findings
- Springer, Tarassenko and Clifford (IEEE TBME 2016) segment with an HSMM, use logistic regression for the emission probabilities and decode with a modified Viterbi. On 10,172 s of PCG from 112 patients (12,181 S1, 11,627 S2) they report an average F1 of 95.63 ± 0.85%, against 86.28 ± 1.55% for the previous state of the art on unseen test recordings. — [PubMed 26340769](https://pubmed.ncbi.nlm.nih.gov/26340769/) (abstract fetched via NCBI E-utilities); [PDF on Moody Challenge site](https://moody-challenge.physionet.org/2022/refs/LR_HSMM_Segmentation_IEEE_Springer_Tarassenko_Clifford.pdf)
- Liu, Springer and Clifford (Physiol Meas 2017) evaluated the same LR-HSMM on the eight PhysioNet 2016 databases (>120,000 s, 1,297 subjects; test set of 102,306 heart sounds). Average F1 was 98.5% for S1/systole and 97.2% for S2/diastole. F1 rose as the tolerance window widened, and the tolerance effect was studied explicitly. — [PubMed abstract, Liu et al. 2017](https://archive.physionet.org/physiotools/hss/Liu_HSMM_Heartsound_Algo_IOP_July_2017.pdf) (abstract text retrieved from PubMed E-utilities)
- Renna, Oliveira and Coimbra (IEEE JBHI 2019) feed CNN emissions into HMM/HSMM temporal models. On PhysioNet they report an average sensitivity of 93.9% and an average positive predictive value of 94% for detecting S1 and S2. — [PubMed 30668487](https://pubmed.ncbi.nlm.nih.gov/30668487/) (abstract via E-utilities)
- The TFAN segmentation paper used a 100 ms tolerance and justified it from the 150 ms tolerance used for ECG R-peak detection. — [arXiv 2005.04426](https://arxiv.org/pdf/2005.04426) (search snippet only, not fully read)
- TopSeg (Zhang et al., ICASSP 2026; arXiv v2 dated 30 Jan 2026) uses multi-scale topological features with a TCN decoder and order/duration-constrained inference. It is trained on PhysioNet 2016 only and validated externally on CirCor. The abstract claims gains at low data budgets but gives no numbers. The arXiv page links no code. — [arXiv 2510.17346](https://www.arxiv.org/abs/2510.17346)
- A comparative study of GRU, BiGRU and BiLSTM segmenters on CirCor reports 92.5% accuracy and calls itself the first segmentation study on CirCor. — [PMC11996215](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11996215/) (search snippet only; tolerance and code not verified)
- How the CirCor .tsv segmentation labels were made: "The segmentation annotations were performed by voting between three state-of-the-art machine-based algorithms". The cited algorithms include Oliveira's adaptive sojourn-time HSMM and Renna's CNN. An expert then "performed a manual annotation whenever the algorithms had disagreed or were not acceptable". Labels were kept only for sections judged high quality and representative. Dataset licence: ODC-By 1.0. — [PhysioNet CirCor 1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- The project's own `onset_agreement` uses greedy one-to-one matching of S1 onsets within ±60 ms. — local file `code/src/hm/features/segmentation.py`

### Inferences
- From Renna's sensitivity and PPV, F1 works out to about 93.9–94.0% (my arithmetic, not a reported figure).
- The PhysioNet 2016 and Springer numbers come mostly from adults, use different tolerances, and are scored on interval or state agreement, not on ±60 ms onset matching. They should not be quoted as targets for the project's S1-onset F1 at ±60 ms.
- CirCor reference labels come from algorithm voting plus expert correction, and only on high-quality sections. Two consequences follow. (a) Agreement with the .tsv files flatters methods similar to Renna's CNN or HSMM approaches. (b) The hardest segments (heavy noise, possibly some loud-murmur sections) may be under-represented in the reference. Agreement on .tsv-covered sections is therefore an upper bound on real-world performance.

### Gaps
- Schmidt et al. 2010 (duration-dependent HSMM): exact F1/sensitivity and tolerance not retrieved in this pass.
- The exact tolerance in Springer 2016 was not confirmed from the full text; the abstract does not state it.
- TopSeg's CirCor numbers and the BiGRU/BiLSTM study's tolerance and code were not retrieved.
- No source was found that reports segmentation accuracy on CirCor broken down by murmur grade or pitch, which is the failure mode that matters here.

---

## A2. Openly licensed, downloadable Python implementations and weights (offline, CPU)

### Takeaway
Three usable options exist, each with a catch. pyPCG-toolbox is GPL-3.0, on PyPI and actively maintained, but it ships LR-HSMM inference with a pre-trained parameter file and no training code. The EchoStatements Springer port can train and decode but has no licence file. The CUED parallel-HSMM code is complete and murmur-aware, but it is under an academic non-commercial "Available Source Licence" and trains on CirCor labels, so it would need fold-aware use. The original Springer MATLAB code is GPL-3.0.

### Cited Findings
- **Springer original (MATLAB)**, "Logistic Regression-HSMM-based Heart Sound Segmentation" v1.0 on PhysioNet, licensed GPL-3.0. — [PhysioNet hss](https://physionet.org/content/hss/); [AWS registry entry](https://registry.opendata.aws/hss/)
- **pyPCG-toolbox** (github.com/mulkr/pyPCG-toolbox): GitHub API reports GPL-3.0, last push 2026-05-03, 15 stars. On PyPI as `pyPCG-toolbox` 0.1b5, licence "GPL-3.0-only". — [GitHub repo](https://github.com/mulkr/pyPCG-toolbox/); [PyPI JSON](https://pypi.org/pypi/PyPCG-toolbox/json)
- pyPCG's segmentation tutorial runs LR-HSMM with `sgm.load_hsmm("pre_trained.json")` and `sgm.segment_hsmm(...)`, which return per-sample states 1–4 (S1, systole, S2, diastole). It notes "model training is not included yet". It also provides an adaptive envelope peak detector (`adv_peak`) with S1/S2 sorting by interval (`peak_sort_diff`), essentially the project's current approach. — [pyPCG segmentation tutorial](https://pypcg-toolbox.readthedocs.io/en/main/tutorials/segment.html)
- **EchoStatements/Springer-Segmentation-Python** describes itself as a Python implementation of Springer's code, with a training script (`full_training_script.py`) that expects PhysioNet 2022-format .wav + .tsv files. It was "developed for and used in" Summerton et al., CinC 2022. GitHub API: `license: null` (no licence detected), last push 2023-02-19, 4 stars, no releases, no weight files. — [GitHub repo](https://github.com/EchoStatements/Springer-Segmentation-Python)
- **CUED Acoustics parallel-HSMM** (github.com/am2234/parallel-hsmm-murmur): "a hybrid recurrent neural network and hidden semi-Markov model to both segment and detect heart murmurs". It contains `train_model.py`, `run_model.py`, a Cython `viterbi_hmm.pyx` and `requirements.txt`. The Docker instructions require nvidia-docker2. Its LICENSE.md is the "Available Source Licence (ASL)", which the licence describes as "not an open-source licence because it does not allow commercial use", reciprocal like GPLv2. GitHub API: last push 2024-07-31. The `final_model` folder holds outputs on the training set; I saw no packaged trained weights in the top-level listing. — [GitHub repo](https://github.com/am2234/parallel-hsmm-murmur) (README and LICENSE read via GitHub API)
- Renna et al.'s CNN segmenter: no official public repository was found in this pass (the guessed URL returned 404).
- CardioPHON (see B1) is a classifier and quality model, not a segmenter.

### Inferences
- With pyPCG it is not documented what data `pre_trained.json` was trained on. If it is Springer's original parameters (adult data, the 2016 MATLAB release), it is leakage-free for CirCor, but it was not trained on children. Check this before relying on it.
- Any segmenter trained on CirCor .tsv labels (EchoStatements training script, CUED RNN, the GRU/BiLSTM study) must be retrained inside each CV fold on training-fold patients only. Otherwise segmentation quality on test patients is optimistically biased, and so are downstream murmur features. The project's current detector has no training step, so it needs no such care.
- EchoStatements has no licence, so by default all rights are reserved. Reading it to learn from is fine, but do not vendor or redistribute it in the project repo. pyPCG (GPL-3.0) is the cleanest dependency, though importing GPL code makes a redistributed combined work GPL. CUED's ASL is acceptable for a non-commercial student project, but any redistributed derivative must stay under ASL.
- CPU feasibility: LR-HSMM decoding is cheap (Springer's method downsamples features to about 50 Hz). The CUED RNN training cost on CPU is not documented (see Gaps).

### Gaps
- Training provenance of pyPCG's `pre_trained.json` was not determined.
- Whether CUED's repo includes trained weights deeper in `code/src/`, and how long CPU training takes, was not verified.
- No maintained, licensed Python port of Springer's training code (as opposed to inference) was confirmed. No "standard" port used by several PhysioNet 2022 teams was found; only EchoStatements (one CinC 2022 paper) was identified.

---

## A3. How PhysioNet 2022 top teams segmented, or avoided segmenting

### Takeaway
The overall winner (CUED Acoustics) made segmentation and murmur detection one problem. Several HSMMs, each assuming a different murmur pattern, segment the recording in parallel, and the most confident hypothesis wins. Their motivation is exactly the failure this project sees: standard segmenters assume a healthy cycle and break on loud murmurs. Other top deep-learning entries did murmur classification on fixed-length windows with no explicit segmentation.

### Cited Findings
- CUED Acoustics (McDonald, Gales, Agarwal) combined a recurrent neural network with HSMMs to segment and detect murmurs at once. Several HSMMs, each assuming a different murmur, give several segmentations, and their confidences are compared. The authors note that standard segmentation assumes a healthy cycle and so is susceptible to errors when structural disease produces loud murmurs. The team reports first place in both challenge tasks; code is public; a related patent application (WO2019171021A1) exists. — [medRxiv 2023.12.26.23300540](https://medrxiv.org/content/10.1101/2023.12.26.23300540v1.full.pdf+html) (search-result summary; the full-text fetch returned HTTP 403); [Cambridge Acoustics news](https://acoustics.eng.cam.ac.uk/2022/10/18/acoustics-team-wins-international-machine-learning-challenge/); [CinC 2022 paper 020](https://www.physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-020.pdf)
- The CinC 2022 proceedings abstract ("Detection of Heart Murmurs in Phonocardiograms with Parallel Hidden Semi-Markov Models") reports a validation-set score of 0.758, ranked 6th of 61. This is not the final hidden-test ranking. — [CinC 2022 abstract 20](https://cinc.org/2022/Program/accepted/20.html) (search snippet)
- Walker et al. (PathToMyHeart, "Dual Bayesian ResNet") reached hidden-test weighted accuracy 0.771 for murmurs, 4th on the murmur task. Code: github.com/Benjamin-Walker/PhysionetChallenge2022 (the GitHub API reported the repo as moved). — [arXiv 2305.16691](https://arxiv.org/pdf/2305.16691) (search snippet)
- Fine-tuned general audio encoders reached challenge-level performance without segmentation: M2D on 5-s windows with averaged logits got W.acc 0.832, UAR 0.713, against 0.80 / 0.68 for CUED. — [arXiv 2404.17107](https://arxiv.org/html/2404.17107v1)

### Inferences
- The challenge did not require segmentation to classify murmurs well. Segmentation matters for this project mainly for timing and characterisation (systolic vs diastolic, S1-aligned features) and for the interpretability of an "auto" mode, not for raw present/absent accuracy.
- The CUED idea of several hypotheses with different murmur assumptions, chosen by likelihood, could be adapted cheaply to the project's detector. For example, run the S1/S2 parity decision with and without the 25–150 Hz band, or with a murmur-energy-suppressed envelope, and keep the more self-consistent result. This is my suggestion; it is not tested.

### Gaps
- I could not read the full CUED medRxiv text (403), so their segmentation accuracy figures and the robustness of their method on loud-murmur recordings are not quoted here.
- A systematic tally of how many of the top-10 PhysioNet 2022 teams used Springer segmentation versus none was not compiled.

---

## A4. Recommendation: keep, replace, or benchmark the simple S1/S2 detector

### Takeaway
Keep the current detector as the default "auto" method, since it is transparent, training-free and leakage-free. Add one external benchmark: pyPCG-toolbox's LR-HSMM (GPL-3.0, `pip install pyPCG-toolbox==0.1b5`, github.com/mulkr/pyPCG-toolbox). Report both against the CirCor .tsv onsets at ±60 ms, stratified by murmur presence, grade and pitch. Optionally add CUED's parallel-HSMM (ASL, academic non-commercial) as a murmur-aware upper reference, trained fold-aware only.

### Cited Findings
- pyPCG gives a ready LR-HSMM decoder plus a peak-picking baseline under GPL-3.0 and is maintained (pushed 2026-05-03). — [pyPCG tutorial](https://pypcg-toolbox.readthedocs.io/en/main/tutorials/segment.html); [GitHub](https://github.com/mulkr/pyPCG-toolbox/)
- Springer's HSMM is the field's usual reference (98.5% / 97.2% F1 on PhysioNet 2016 databases). — [Liu et al. 2017](https://archive.physionet.org/physiotools/hss/Liu_HSMM_Heartsound_Algo_IOP_July_2017.pdf)
- CUED's method was built for the loud-murmur failure case. — [medRxiv](https://medrxiv.org/content/10.1101/2023.12.26.23300540v1.full.pdf+html); [GitHub](https://github.com/am2234/parallel-hsmm-murmur)
- The CirCor .tsv references are algorithm-voted and expert-corrected on high-quality sections only. — [PhysioNet CirCor](https://physionet.org/content/circor-heart-sound/1.0.3/)

### Inferences
- Replacing the detector outright is not justified yet. Without a CirCor benchmark nobody knows whether LR-HSMM (trained on adults, assuming a healthy cycle) beats the project's local-parity detector on loud low-pitched murmurs. Springer's own envelope features (homomorphic, Hilbert, PSD, wavelet) include the low band where low-pitched murmurs sit, so it may fail the same way. The benchmark answers this cheaply.
- Concrete protocol: (1) run both detectors on every recording with .tsv labels; (2) report S1-onset precision, recall and F1 at ±60 ms (and ±100 ms for comparison with the TFAN convention); (3) stratify by murmur Absent/Present, systolic grade and pitch (CirCor metadata); (4) report the share of recordings where each method's S1/S2 parity is flipped. The pyPCG pre-trained model needs no training, so no fold handling is needed, provided its parameters were not fit on CirCor (to verify).
- If the benchmark shows a large gap on loud-murmur recordings, the lowest-effort fix inside the current code is a murmur-robust envelope: take per-frame minimum energy across sub-bands, or suppress sustained energy between peaks. Another option is CUED-style two-hypothesis parity selection. Either keeps the detector training-free.

### Gaps
- No published head-to-head of simple envelope detectors against LR-HSMM on CirCor murmur-present children was found.

---

## B1. Frozen general-audio vs heart-sound-specific encoders on CirCor/PhysioNet; availability and licences today

### Takeaway
Frozen general-audio encoders are mediocre on CirCor murmur detection. With a trained head, frozen M2D gives UAR 0.693 and frozen AST 0.631, against about 0.71 for fine-tuned M2D. Linear probing alone was judged insufficient at CinC 2025. As of 2026-11-17 the only heart-specific pretrained encoder with openly downloadable weights is CardioPHON (BYOL-A, 25 MB checkpoint, pretrained without CirCor), but its repository carries no licence. HeAR is gated, so it is excluded under the project's no-gated-terms rule. OPERA and M2D are respiratory or general models with permissive or custom licences.

### Cited Findings
- **Niizumi et al., arXiv 2504.18004 (EMBC 2025).** Frozen AST, BYOL-A, M2D and BEATs (all AudioSet-pretrained) plus the respiratory OPERA-CT, each with a trained task network (MLP for ablations; a 4-block transformer for the main ICBHI/SPRS results). CirCor murmur W.acc / UAR: M2D 0.737±0.023 / 0.693±0.024; AST 0.604±0.024 / 0.631±0.020; BYOL-A 0.618±0.019 / 0.566±0.029; BEATs 0.381±0.126 / 0.493±0.070. Fine-tuned SOTA is about 0.80 W.acc. On the cleaner BMD-HS murmur set, frozen models beat a fine-tuning baseline (BEATs 0.952, M2D 0.933, AST 0.924 accuracy vs 0.80). General-audio models outperformed the respiratory OPERA-CT on respiratory tasks. The paper states "No heart sound foundation model is publicly available." Code: github.com/nttcslab/eval-audio-repr (GitHub API licence "Other/NOASSERTION", last push 2026-02-19). — [arXiv 2504.18004 HTML](https://arxiv.org/html/2504.18004); [abstract](https://arxiv.org/abs/2504.18004)
- **Niizumi et al., arXiv 2404.17107 (EMBC 2024), fine-tuned.** All recordings converted to 16 kHz; 5-s segments, logits averaged per recording. CirCor W.acc / UAR: CNN14 0.582 / 0.548; BYOL-A 0.556 / 0.556; AST 0.654 / 0.672; M2D 0.832 / 0.713 (vs CUED 0.80 / 0.68). — [arXiv 2404.17107](https://arxiv.org/html/2404.17107v1)
- **Biermann, Han, Mascolo, "Adapting Audio Foundation Models for Heart Sound Analysis" (CinC 2025).** OPERA-CT and Audio-MAE with linear probing (LP), fine-tuning (FT) and continued pretraining (CP); official PhysioNet 2022 splits; "No pre-processing or data augmentation". CirCor murmur macro-AUROC: LP 0.673 (OPERA) / 0.671 (Audio-MAE); FT 0.757 / 0.744; in-corpus CP + LP Audio-MAE 0.756; CP + FT Audio-MAE up to 0.841. Conclusion: "LP alone is insufficient for heart sound analysis", and FT models generalise poorly across datasets. In preliminary runs, HeAR "performed comparably to Audio-MAE and OPERA-CT in LP", and CLAP "achieved the highest performance across all downstream tasks in both LP and FT". The paper also notes "a public heart sound foundation model does not yet exist". — [CinC 2025 paper PDF](https://mobile-systems.cl.cam.ac.uk/papers/cinc25.pdf)
- **CardioPHON (Despotovic, Pocta, Zgank; BSPC vol. 113, 2026; arXiv 2511.04533).** BYOL-A pretrained self-supervised on Pascal, HSCT11, CDHS, Ephnogram, OpenHeart and CinC16 (13,026 recordings). CirCor22 was held out from pretraining. Input is 96×64 log-mel; output is 3,072-d. 4 kHz input performed "substantially better" than 1 kHz. On the CirCor outcome task (not murmur), frozen features gave AUROC 0.658 and fine-tuning 0.663 at 4 kHz audio-only. The README calls it "the first publicly released pretrained model in the domain of heart sound recordings". — [arXiv 2511.04533](https://arxiv.org/html/2511.04533); [repo](https://git.lih.lu/vdespotovic/cardiophon)
- CardioPHON availability, checked 2026-11-17: the repo tree contains `heart_sound_classification/checkpoints/pretrained_physionet_2022_4kHz.pth`. A HEAD request returned HTTP 200 with Content-Length 25,340,651 and no login. The README says the software was tested on Python 3.9.17 / PyTorch 2.0.0. No LICENSE file appeared at the repo root, and the README states no licence. The arXiv paper itself is CC BY-NC-ND 4.0. — [CardioPHON GitLab](https://git.lih.lu/vdespotovic/cardiophon)
- **HeAR** (`google/hear-pytorch` on Hugging Face) is gated: users "have to accept the conditions to access its files", under the Health AI Developer Foundations terms. Input is 2-s, 16 kHz mono. The model card does not mention heart sounds. — [HF google/hear-pytorch](https://huggingface.co/google/hear-pytorch)
- **OPERA** code (github.com/evelyn0414/OPERA): MIT per GitHub API, last push 2025-03-11. — [GitHub](https://github.com/evelyn0414/OPERA)
- **M2D** (github.com/nttcslab/m2d): the licence is a separate LICENSE.pdf (GitHub API: NOASSERTION); last push 2026-02-23. — [GitHub](https://github.com/nttcslab/m2d)
- **AST** `MIT/ast-finetuned-audioset-10-10-0.4593`: HF model card licence bsd-3-clause. Preprocessor: 16 kHz, 128 mel bins, AudioSet normalisation mean −4.2677, std 4.5690. — [HF model card](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593)
- **PANNs**: Zenodo record 3987831 is CC-BY-4.0 and includes `Cnn14_8k_mAP=0.416.pth`; the code repo is MIT. — [Zenodo 3987831](https://zenodo.org/record/3987831); [audioset_tagging_cnn](https://github.com/qiuqiangkong/audioset_tagging_cnn)
- SS-DPPN (arXiv 2510.10719, Oct 2025) calls itself a self-supervised "foundation model" for cardiac audio. Weight availability was not verified. — [arXiv 2510.10719](https://arxiv.org/abs/2510.10719)

### Inferences
- The project's synthetic result (AST clip embeddings much stronger than CNN14 clip embeddings) matches the literature direction. Fine-tuned on CirCor, CNN14 was weakest-but-one (UAR 0.548) and AST clearly better (0.672). Frozen AST UAR is about 0.63 even with a trained head. Expect frozen-encoder features to be a modest add-on, not the main source of performance.
- M2D is the strongest frozen general-audio encoder on CirCor in the only head-to-head found. If a third encoder is ever added, M2D is the evidence-backed choice. Its custom LICENSE.pdf must be read first (not verified here).
- CardioPHON is the only heart-specific candidate with downloadable weights and no CirCor in pretraining, so it is leakage-safe on that axis. But the checkpoint filename contains "physionet_2022", so confirm it is the pretrained-only checkpoint and not one fine-tuned on CirCor; the README says it is the six-dataset pretrained model. It also has no licence, which means all rights reserved by default. Using it privately for research is a grey area, and redistributing the weights is not allowed. It is a BYOL-A (CNN) encoder, which on its own did poorly on CirCor in Niizumi 2024 (UAR 0.556 with general BYOL-A).
- HeAR cannot be used under the "no gated terms" constraint.

### Gaps
- M2D licence terms (PDF) and OPERA weight hosting/licence were not read.
- No CirCor murmur result for frozen CardioPHON was found; the paper evaluates the outcome task only.
- No paper compared frozen PANNs CNN14 (any variant) with AST on CirCor murmur under identical heads. CNN14 numbers above are fine-tuned only.

---

## B2. Frame-level features with learned pooling vs clip-level embeddings for short events (CNN encoders)

### Takeaway
No heart-sound-specific study directly comparing frame-level CNN14 features with learned pooling against CNN14 clip embeddings was found. The general sound-event-detection literature, and the heart-sound papers that did best with frozen encoders, both favour keeping time resolution and learning the aggregation (attention pooling or a small transformer head) over a fixed global max+mean clip vector.

### Cited Findings
- Weakly supervised SED: embedding-level models generally beat instance-level ones, and attention pooling gives a better trade-off between clip-level and frame-level performance than global max or average pooling. — [arXiv 1905.10091](https://arxiv.org/pdf/1905.10091) (search snippet)
- A comparison of global max, global average and attention pooling under frame-probability and embedding-level multiple-instance strategies. — [arXiv 2002.09661](https://arxiv.org/pdf/2002.09661) (search snippet)
- Learned attention aggregation vs mean pooling of frozen pretrained audio embeddings, not heart-specific. — [arXiv 2312.14005](https://export.arxiv.org/pdf/2312.14005) (search snippet; not read in full)
- Heart sounds: Ren et al. used global attention pooling over frames for heart sound classification (HSS corpus, 3-class UAR 51.2%). — [arXiv 2101.04979](https://arxiv.org/pdf/2101.04979) (search snippet)
- Niizumi 2025 fed frozen features to a trained MLP or a 4-block transformer task network, not a linear probe on a pooled vector. Biermann et al. attribute part of their LP shortfall to "the use of a simple linear head", noting "more expressive heads, like a Transformer, have been shown to significantly improve performance". — [arXiv 2504.18004](https://arxiv.org/html/2504.18004); [CinC 2025 paper](https://mobile-systems.cl.cam.ac.uk/papers/cinc25.pdf)
- Local measurement: the project's `Cnn14_8k.forward` averages over frequency, then takes `max over time + mean over time` before `fc1`. The time axis is downsampled 32× by five 2×2 average pools (hop 80 samples at 8 kHz → 10 ms frames → about 320 ms per output frame). — `code/src/hm/features/panns_cnn14.py` lines 89–97

### Inferences
- With about 320 ms per CNN14 output frame, a 100–150 ms murmur or S1/S2 event already shares a frame with its neighbours. Clip-level max+mean then removes any systole/diastole timing. For murmur timing this pooling throws away the information that matters most. The cheap fix is to take the `(B, 2048, T')` tensor before the time pooling (or the `conv_block5` output for finer time resolution), align frames to the detected S1 onsets, and pool within systole and diastole separately (S1-aligned "phase pooling"), or learn attention pooling inside each CV fold.
- AST already gives patch tokens (about 10 ms hop, 16×16 patches with stride 10), so the same phase-aligned pooling can be applied to AST tokens.
- Learned pooling adds trainable parameters, so it must be fit within training folds only. With roughly 900 patients, a small attention or phase-pooling head is preferable to a transformer.

### Gaps
- No direct heart-sound evidence on frame-level vs clip-level pooling for PANNs was found. This would need a project-internal ablation.

---

## B3. Upsampling 4 kHz audio for 16 kHz encoders, and band-passing 20–750 Hz before a pretrained encoder

### Takeaway
Upsampling 4 kHz to 16 kHz is standard practice in the CirCor papers (Niizumi 2024 "converted to 16 kHz"). The best CinC 2025 adaptation study applied no preprocessing. No study was found that ablates band-passing before a pretrained encoder. The project's own checkpoint shows that CNN14-8k's mel filterbank has zero weight below 62.5 Hz, so part of the S1/S2 band is invisible to it. The 20–750 Hz band-pass also leaves about 70% of CNN14's mel bands and about 70% of AST's empty. Band-passing before the encoders is not supported by evidence and should at least be ablated.

### Cited Findings
- Niizumi 2024: "All recordings were converted to a sampling rate of 16 kHz to match the model input in advance." No band-pass is mentioned. — [arXiv 2404.17107](https://arxiv.org/html/2404.17107v1)
- Biermann et al. 2025: "No pre-processing or data augmentation techniques are applied" when adapting OPERA-CT and Audio-MAE. — [CinC 2025 paper](https://mobile-systems.cl.cam.ac.uk/papers/cinc25.pdf)
- CardioPHON: 4 kHz input performed substantially better than 1 kHz input, which the authors attribute to information lost when downsampling. — [arXiv 2511.04533](https://arxiv.org/html/2511.04533)
- Nie et al. (Interspeech 2025) ran speech and audio encoders (HuBERT, wav2vec2, WavLM, Whisper, CLAP) at 16 kHz on PCG that was low-pass filtered at 2 kHz, for heart-rate estimation. — [arXiv 2505.20745](https://arxiv.org/pdf/2505.20745) (search snippet)
- AST feature extraction (HF `ASTFeatureExtractor`): mel filterbank from `min_frequency=20` to `max_frequency=sampling_rate // 2`, 128 bins at 16 kHz. — [transformers source, feature_extraction_audio_spectrogram_transformer.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/audio_spectrogram_transformer/feature_extraction_audio_spectrogram_transformer.py); [AST preprocessor_config.json](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593)
- Local measurement of the PANNs checkpoint (`Cnn14_8k_mAP=0.416.pth`, `logmel_extractor.melW`): the lowest FFT bin with non-zero weight is 62.5 Hz. The first mel band spans about 62–94 Hz (centre about 84 Hz). Only 19 of the 64 mel bands are centred at or below 750 Hz. FFT resolution is 31.25 Hz (N_FFT 256 at 8 kHz). — local checkpoint read via `code/src/hm/features/panns_cnn14.py`
- Local computation (HTK mel formula, 20–8000 Hz, 128 bins, an approximation of the Kaldi fbank used by AST): about 36 of 128 AST bands are centred at or below 750 Hz, and about 8 at or below 150 Hz. The project's `embeddings.py` resamples to `encoder_fs = 16000` with `resample_poly`. — local calculation; `code/src/hm/features/embeddings.py` line 42/93

### Inferences
- Upsampling 4 → 16 kHz adds no information; everything above 2 kHz is empty either way. It is still the accepted way to feed CirCor to 16 kHz encoders, and it is harmless apart from compute. The 20–750 Hz band-pass empties the 750–2000 Hz region as well. On AudioSet-normalised log-mel inputs these bins become near-constant very negative values, which is far from the encoder's training distribution. It does not add information, and it can shift normalisation-sensitive layers (CNN14's `bn0` uses fixed AudioSet statistics per mel bin).
- For CNN14-8k specifically, anything below about 62 Hz (much of S1/S2 and low-pitched murmur energy) never reaches the network, and the 62–150 Hz region is covered by only about 3 mel bands. Together with clip-level pooling (B2), this plausibly explains why CNN14 clip embeddings were much weaker than AST on the synthetic PCG data. This is my inference; it has not been tested.
- Recommendation: give the encoders the raw recording, or a mild 20–25 Hz high-pass to remove baseline wander, resampled to the encoder rate. Keep the 20–750 Hz band-pass only for the handcrafted features and the segmenter. Run one ablation per encoder (band-passed vs unfiltered) inside the existing CV.
- A frequency-shift trick (pitch-shifting PCG up so heart energy lands in better-resolved mel bands) is sometimes discussed for low-frequency signals, but no evidence for it was found in this pass. Do not adopt it without an ablation.

### Gaps
- No published ablation of band-pass filtering before frozen AST or PANNs on PCG was found.
- The exact `fmin`/`fmax` used to train `Cnn14_8k` was not confirmed from the PANNs paper. The 62.5 Hz cut-off above is measured from the checkpoint's stored filterbank, which is what matters in practice.

---

## B4. Concrete encoder recommendations for this project

### Takeaway
Keep frozen AST as the main learned encoder. Change CNN14-8k from clip embeddings to S1-aligned frame-level pooling, or drop it. Stop band-passing before the encoders, pending an ablation. If one heart-specific encoder is added, CardioPHON is the only downloadable, CirCor-free candidate, but its missing licence and weak BYOL-A base make it a low-priority, private-use-only comparison. M2D is the stronger general-audio option if its licence allows.

### Cited Findings
- Frozen M2D > AST > BYOL-A > BEATs on CirCor murmur UAR. — [arXiv 2504.18004](https://arxiv.org/html/2504.18004)
- LP alone is insufficient; expressive heads and continued pretraining help. — [CinC 2025 paper](https://mobile-systems.cl.cam.ac.uk/papers/cinc25.pdf)
- CardioPHON weights are downloadable and CirCor-free; no licence. — [CardioPHON repo](https://git.lih.lu/vdespotovic/cardiophon)
- HeAR is gated. — [HF](https://huggingface.co/google/hear-pytorch)

### Inferences
- Priority order for a CPU-only laptop: (1) remove the encoder-side band-pass and re-run AST and CNN14 (cheap; the embeddings are cached and only need recomputing); (2) frame-level, S1-aligned systole/diastole pooling for both encoders; (3) optionally add M2D as a frozen encoder if its LICENSE.pdf permits. Continued pretraining and fine-tuning (the 0.84 AUROC route) are probably too expensive on CPU and risk fold leakage unless done per fold.
- Report frozen-encoder results honestly against the literature range: frozen AST UAR 0.63 and frozen M2D 0.69 on CirCor with a trained head.

### Gaps
- CPU wall-clock cost of M2D or CardioPHON feature extraction on about 3,000 recordings was not estimated.
