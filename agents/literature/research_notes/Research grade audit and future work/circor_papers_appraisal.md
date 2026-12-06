# Critical appraisal of published murmur-characterization work on CirCor DigiScope (2022–2026)

Search and verification date: 2026-12-06. These notes build on three earlier reports and their notes: `reports/CirCor papers gaps methods datasets.md`, `reports/Murmur characterization gaps refresh.md`, `reports/Multi spot murmur characterization.md`, and the notes `published_attribute_papers.md` and `recent_work_data_reruns.md`. They do not repeat the earlier summaries. They add three things: (a) papers the earlier passes missed, (b) a fresh full-text check of the key numbers, which found several new problems, and (c) a per-paper "what would make this research grade or comparable" audit.

**Verification legend** (used in every table row and bullet):
- **[V]** = checked against the paper's full text in this pass (6 Dec 2026)
- **[P]** = full text read in a prior project pass (17 Nov – 4 Dec 2026), not re-read today; the number is taken from those notes, which cite the original
- **[A]** = abstract or metadata only
- **[U]** = unverified (search snippet only)

**Project reference point:**
- Cohort: CirCor v1.0.3 public, 598 four-spot records from 568 children, grouped by child including *Additional ID*.
- Metric: mean macro recall (UMS) over timing, shape, pitch and quality, with a Normal class in every task, under nested 5×4 cross-validation on 3 partitions.
- Scores: best simple model ≈ 0.647 fully automatic (0.644 with expert segmentation); large search ≈ 0.665 on one partition; C-simple 0.678 over five tasks; the project's re-implementation of Nogueira's late fusion (B0) scored 0.497 over five tasks on the same folds ([project report summarised in `reports/CirCor papers gaps methods datasets.md`](../../reports/CirCor%20papers%20gaps%20methods%20datasets.md)).

---

## Q1. Which papers predict murmur characteristics on CirCor, and what do they report?

### Takeaway
About 12 works predict at least one CirCor murmur characteristic. Searches of Europe PMC, the arXiv API, CinC, and the web, run today, found **no new attribute paper since the 4 Dec pass**. Three items are newly logged: a CinC 2022 Challenge entry (uke-cardio) that trains timing, shape, grading, pitch and quality as *auxiliary heads* but never reports them; an LLM spectrogram-QA benchmark (CaReCoS, Jul 2026) that includes CirCor attribute questions but reports no per-attribute scores; and an ACM conference paper on pitch, which could not be accessed. Several names in the brief turn out not to be CirCor attribute papers. "Lu" is HearHeart (presence only). "Zhou" is a co-author of Zhang et al. MBEC 2026 (presence, outcome and quality only), or the author of a 2022 augmentation paper (presence). No CirCor attribute paper by "Ranipa" exists in any index searched. "Guo" is Deep CardioSound.

### Cited Findings

**Master table: papers that predict at least one murmur characteristic on CirCor**

Abbreviations: T = timing, Sh = shape, P = pitch, Q = quality, G = grade, Loc = location. "Pt" = patient; "n.s." = not stated.

| # | Paper (venue, date) | Task(s) | Input | Model | Split unit | CV vs held-out | Metric | Reported scores | Verif. |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Nogueira et al.**, arXiv 2611.03654 (v1, 26 Aug 2026; no venue) | T, Sh, P, G, Q (each with a Normal class) | 735 four-spot patients; one K-means-chosen 3 s S1-aligned segment per spot; MFCC 2–6 | Per-spot SVM/RF/XGB/DT with max-severity late fusion; multi-input CNN; multi-input multi-output CNN | Patient, stratified 5-fold, run once | CV only | UMS | Late fusion: T 86.52, Sh 86.47, P 85.56, G 93.81, Q 86.97. Multi-input CNN: 78.26 / 73.86 / 76.11 / 78.16 / 80.00. Multi-output: range 72.59 (P) to 79.40 (Q) | [V] |
| 2 | **Elola et al.**, IEEE JBHI 2023 (arXiv 2209.13385) | G (absent / soft = I+II / loud = III) | All recordings, log-mel 3 s windows, no segmentation | Ensemble of 15 SepConv-ResNets with SE, about 33k parameters each; patient rule | Patient-wise stratified 10-fold on 1,007 patients (Challenge train + validation) | CV **plus** a single run on the 442-patient hidden test | UMS, F1 | CV: UMS 86.3, F1 81.6 (Se absent 90.7, soft 75.8, loud 92.3). Hidden test: UMS 80.4, F1 75.8 | [V] |
| 3 | **Wu et al.**, Appl Sci 14:6825 (Aug 2024) | Q (harsh vs blowing; no Normal) | 164 murmur patients, 1,266 segments, **recordings only from annotated murmur locations**, cut with CirCor .tsv labels | CNN + SE + BiGRU; "Feature Attention" pooling over a patient's segments | Patient, 5-fold | CV only | Acc, per-class P/R/F1 (fold mean ± SD) | Patient-level: acc 73.6 ± 6.3; harsh recall 83.0, blowing recall 63.3 (macro recall ≈ 73.2 by arithmetic). Voting 69.5, Max 72.7, Average 68.1 | [V] |
| 4 | **Guo, Davenport, Peng — Deep CardioSound**, arXiv 2204.07420 (Apr 2022) | T, P, Q, Sh, G (multi-label, with Normal) | 10-beat S1–systole sequences from .tsv; murmur recordings windowed with step 1 | Per-location DenseNet ensemble | "Randomly held out 10% of data" per location; samples overlap | 10-fold CV on 90%, plus a 10% hold-out of samples | Plain accuracy | Patient-level average accuracy 96.90 (T 96.96, P 96.89, Q 96.84, Sh 96.82, G 96.84) | [V] |
| 5 | **Xu et al.**, Health Inf Sci Syst 12:2 (Dec 2023) | G (NAN / I / II / III), detection, risk | Per-location channels stacked | ResNet, heterogeneous multi-task | "Random" 60/20/20; unit n.s. | Held-out | Per-class F1 | Grading F1: NAN 93.36, I 26.96, II 26.25, III 74.62, mean 55.30 | [P] |
| 6 | **Özcan et al.**, Health Inf Sci Syst (Aug 2024) | P, G | 474 patients; 3 s windows with 1.5 s overlap; classes balanced | Fine-tuned OpenL3 (MATLAB) | Windows; patient grouping n.s.; "five-fold CV" and 70/30 both mentioned | n.s. | Accuracy | P 92.26, G 96.8 | [P] |
| 7 | **Florea et al.**, arXiv 2501.13884 (Jan 2025) | 11 multiple-choice items (systolic and diastolic T, Sh, G, P, Q; murmur) | Audio upsampled ("16,000 kHz" sic) | Qwen2-Audio + LoRA | "Stratify patients by class" then 75/25 | Held-out, single run | Accuracy | Systolic (W.S): T 100, Sh 100, G 33.4, P 100, Q 100. Diastolic: T 100, Sh 100, G 42.7, P 100, Q 100. Murmur W.acc 75.6 (vs 83.2 baseline) | [V] |
| 8 | **Teshager** (MSc thesis, Addis Ababa Univ., 20 May 2025) | T, Sh, P, G, Q, each separate; murmur-present only | 3 s crops at 2 kHz | Adapted HMS-Net | Single 80:20 `train_test_split`, random_state = 42; 32–36 test patients | Held-out, single | Acc, custom weighted acc, F1 | Acc / F1: T 0.781 / 0.755; Q 0.743 / 0.695; Sh 0.759 / 0.494; P 0.815 / 0.568; G 0.815 / 0.578 | [P] |
| 9 | **Fakhry & Brery**, arXiv 2604.16563 (Apr 2026) | Sh (4 classes, no Normal) | 178 recordings / 4,337 segments | Complex-OMP Gabor dictionary + ViT from scratch | Segments (the paper also mentions an 80/20 split) | Stratified 5-fold | Acc ("macro-accuracy" in Table 4), macro-F1 | Acc 95.96 ± 0.82, F1 81.87 ± 1.41; crescendo F1 59.1 ± 10.6 from 2 recordings / 27 segments | [V] |
| 10 | **Han et al. — ST-CAG**, Phys Eng Sci Med, epub 29 Oct 2026 | Detection + 3-class G | CWT images, sliding windows | Swin Transformer + cross-task attention + grade gate | n.s. | "Independent test set" | Acc, macro-F1 | G acc 95.00, macro-F1 94.07; detection acc 98.99 | [A] |
| 11 | **Fernando et al.**, Biomed Phys Eng Express (Dec 2024) | Presence, outcome; abstract names pitch, shape, timing and a quality method | "PhysioNet 2022 dataset" | ML (details n.s.) | n.s. | "Training and validation" | Acc | Presence 81.08, outcome 68.23; **no attribute numbers in the abstract** | [A] |
| 12 | **Knorr, Bremer, Schnabel (uke-cardio)**, CinC 2022 (preprint 224) | Murmur (main) + T, Sh, G, P, Q as **auxiliary** losses | Mel-spectrograms from up to four spots; cutmix across patients | 2D-CNN, multi-task | Patient-wise, stratified 6-fold (one fold imitates the test) | CV + hidden test | Weighted accuracy | Murmur W.acc 0.68 on the hidden test; **no attribute scores reported** | [V] |

Sources for each row: 1 [arXiv HTML](https://arxiv.org/html/2611.03654v1); 2 [arXiv PDF v2](https://arxiv.org/pdf/2209.13385v2); 3 [S2 PDF of Appl Sci 14:6825](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf); 4 [arXiv PDF](https://arxiv.org/pdf/2204.07420); 5 [PMC10692066](https://pmc.ncbi.nlm.nih.gov/articles/PMC10692066/); 6 [PMC11344737](https://pmc.ncbi.nlm.nih.gov/articles/PMC11344737/); 7 [arXiv HTML](https://arxiv.org/html/2501.13884); 8 [AAU ETD PDF](https://etd.aau.edu.et/bitstreams/8882b86b-1395-41de-9bc3-098e7cdcbeba/download); 9 [arXiv HTML v1](https://arxiv.org/html/2604.16563v1); 10 [PubMed 42965767](https://pubmed.ncbi.nlm.nih.gov/42965767/), [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1007/s13246-026-01818-z&format=json&resultType=core); 11 [Europe PMC record, PMID 39637440](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:39637440&format=json&resultType=core); 12 [CinC 2022 preprint 224](https://cinc.org/2022/Program/accepted/224_Preprint.pdf).

**Adjacent works (location, auxiliary use of attribute labels, or benchmarks), not attribute classifiers**
- **PAHNet** (Lin et al., MICCAI 2026): presence, plus most-audible-site readout at accuracy 0.849 but F1 0.478, on the public 942 patients with patient-level 5-fold CV. It predicts no attributes. [P] — [MICCAI PDF](https://papers.miccai.org/miccai-2026/paper/1443_paper.pdf)
- **Rohr et al.** (CinC 2022, Heart2Beat): uses murmur-location labels as training targets. Per-location accuracy 0.733–0.800; hidden-test murmur W.acc 0.751. [P] — [CinC 2022 PDF](https://cinc.org/archives/2022/pdf/CinC2022-138.pdf)
- **McDonald et al.** (CUED, PLOS DH 2024): turns timing labels into time masks to train a murmur-aware segmenter, but scores presence only. [P] — [PLOS DH](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000436)
- **Zhang, Zhou, Li, Zhang** (MBEC 2026): detection, outcome and signal quality, with no attributes; murmur W.acc 0.766 ± 0.026. [A] — [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1007/s11517-026-03672-3&format=json&resultType=core)
- **CaReCoS** (Rajgarhia et al., arXiv 2607.03356, 3 Jul 2026): 1,600 Gemini-generated CirCor QA items scored zero-shot on spectrogram images by nine multimodal LLMs. The best CirCor score is GPT-5.1 at 49.8 (LLM-judge accuracy). There are **no per-attribute scores**, and the split is not described. The abstract's "maximum accuracy of 51.2%" is the ICBHI score, not CirCor. [V] — [arXiv HTML](https://arxiv.org/html/2607.03356)
- **Wu, Wang et al.** (arXiv 2603.13362, 9 Mar 2026): multi-site QA on CaReSound (built partly from CirCor), F1-macro 0.865. Site metadata such as "AV" is fed as text input. No CirCor per-attribute results. "Code will be released upon acceptance." [V] — [arXiv HTML](https://arxiv.org/html/2603.13362v1)
- **Nogueira et al. companion** (arXiv 2608.21499): the target is patient-level **normal vs abnormal**, not an attribute. "Overall" 0.965 is (Se+Sp)/2 under 10-fold CV on 735 patients. [V] — [arXiv HTML](https://arxiv.org/html/2608.21499)
- **QiVC-Net** (arXiv 2511.05730): appeared in "murmur grading/timing" searches but predicts **presence only** on CirCor, using one recording per patient chosen with the *most audible location* label. [V] — [arXiv HTML](https://arxiv.org/html/2511.05730)
- **Hsieh et al.** (Sci Rep 2025): **not CirCor** (500 private Taiwanese children). It is cited here only because it reports presence sensitivity by Levine grade: grade 1 62.5% (n = 16) against ≥ 91.7% for grades 2–4. [V] — [Europe PMC full text](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12126548/fullTextXML)
- **"A Deep Learning approach to infer morphological characteristics of the heart from cardiac sound analysis"** (ACM, DOI 10.1145/3586139.3586148): a search snippet says low-pitch murmurs reached F1 ≈ 0.40 and high-pitch ≈ 0.80 on CirCor. The page returned 403, so authors, split and all numbers are **[U]**. — [ACM DL](https://dl.acm.org/doi/fullHtml/10.1145/3586139.3586148)
- **Today's searches:** Europe PMC (CirCor/PhysioNet 2022 + murmur + attribute words, 2022–2026) returned 37 records. Ten candidate abstracts were screened; only Fernando 2024 names attributes, with no numbers. — [Europe PMC search](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=(CirCor%20OR%20%22PhysioNet%202022%22%20OR%20%22George%20B.%20Moody%22)%20AND%20murmur%20AND%20(grading%20OR%20grade%20OR%20timing%20OR%20pitch%20OR%20%22murmur%20quality%22%20OR%20shape%20OR%20characteristics%20OR%20characterization)%20AND%20PUB_YEAR%3A%5B2022%20TO%202026%5D&format=json&pageSize=100&resultType=lite). The newest 25 arXiv "murmur" entries contain only two attribute papers (2611.03654, 2604.16563). — [arXiv API](https://export.arxiv.org/api/query?search_query=all:murmur&sortBy=submittedDate&sortOrder=descending&max_results=25)

### Inferences
- Counting strictly, only **four** works report numbers for all five attributes: Nogueira, Deep CardioSound, Teshager and Florea. Only **one** of them (Nogueira) includes a Normal class *and* scores with macro recall at patient level.
- The literature has not grown since late November. The project's comparison set is effectively closed, apart from paywalled ST-CAG and possible CinC 2026 papers.

### Gaps
- ST-CAG, Zhang MBEC and Fernando full texts are paywalled. The ACM pitch paper is inaccessible.
- CinC 2026 proceedings were not indexed by any tool used.
- Xu and Özcan full texts could not be re-fetched today (Europe PMC returned 500, PMC returned a browser check), so their rows rest on the prior pass [P].
- No CirCor paper by "Ranipa" was found. If the brief meant a specific paper, its title is needed.

---

## Q2. Paper-by-paper methodological audit: split, drops, test-time information, CV, CIs, metric, code — and what would make each research grade

### Takeaway
None of the 12 works meets all five basic criteria: a split grouped by child (including *Additional ID*), no oracle inputs, selection kept out of the test folds, intervals over children, and public code with a licence. Elola comes closest: a patient split, no oracle at test time, and an external hidden test. Today's full-text checks also turned up **four problems not recorded in earlier project notes**:
1. Wu 2024 additionally fed *ground-truth* timing, shape, grade and pitch labels into the network as inputs.
2. Deep CardioSound's patient-level accuracy appears to be computed on all patients, including training patients, with no stated hold-out.
3. Elola's text gives hidden-test class counts that do not add up to its stated 442 patients.
4. Nogueira's Normal class (625 = 735 − 110) leaves the handling of Unknown-quality patients unstated.

### Cited Findings

**Audit grid** (✔ = yes, ✘ = no, ? = not stated)

| Paper | Split by patient? | *Additional ID* grouping? | Poor-quality or rare classes dropped | Test-time info used | Selection outside test folds? | CIs | Metric | Code |
|---|---|---|---|---|---|---|---|---|
| Nogueira 2026 | ✔ (5-fold) | ? (not mentioned) | Late-systolic, crescendo, musical silently absent; Unknown handling ? | .tsv-based S1 alignment (expert-corrected segmentation) | ✘: MFCC count and CNN chosen by "author-guided manual exploration"; no nested CV | ✘ (no SD, no CI) | UMS | On request |
| Elola 2023 | ✔ (10-fold) + hidden test | ? | Unknown (< 8%) dropped; the one diastolic-only patient relabelled absent | Location labels used only for recording-level training labels; patient rule uses recording availability | ✘ in CV (grid search on the same 10-fold); ✔ for the hidden test (single run) | ✘ | UMS, F1 | None stated |
| Wu 2024 | ✔ (5-fold) | ? | Musical (2.2%) dropped; patients without .tsv dropped | **Oracle:** only recordings at annotated murmur locations; **also ground-truth T/Sh/G/P labels as extra inputs in Section 5.5** | ✘: best aggregator picked on the same folds | ±SD over folds only | Acc, per-class recall/F1 | None; data statement only |
| Deep CardioSound 2022 | ✘ (sample-level random 10%; overlapping windows) | ✘ | Diastolic dropped; 68 Unknown + 1 patient removed | **Oracle:** "Only recordings of murmur presence are selected"; .tsv segmentation | ✘ | ✘ | Accuracy | None |
| Xu 2023 | ? ("randomly split the whole dataset") | ? | ? | Per-location stacking | ? | ✘ | F1 | n.s. |
| Özcan 2024 | ? (overlapping windows) | ? | Classes balanced by resampling | ? | ? | ✘ | Accuracy | None |
| Florea 2025 | Implied ("stratify patients") | ? | ? | ? | ? | ✘ (no runs/seeds stated) | Accuracy | n.s. |
| Teshager 2025 | Probably (patient rows; inference) | ? | Murmur-present only; mid- and late-systolic, crescendo, musical dropped | ? | Single split, random_state 42 | ✘ | Acc, custom W.acc, F1 | Public GitHub, **no licence shown** |
| Fakhry 2026 | ✘ (segments) | ✘ | Crescendo kept with 2 recordings | Recordings "screened for murmurs at each site" | ? | ±SD over folds | Acc, macro-F1 | None |
| ST-CAG 2026 | ? | ? | ? | ? | ? | ? | Acc, macro-F1 | n.s. |
| uke-cardio 2022 | ✔ (6-fold) + hidden test | ? | Unknown re-derived by thresholding | Attribute labels used as auxiliary targets only | Inner folds repeated 5× | ✘ | W.acc | Challenge entries were released as code (see Q4) |

Per-cell sources and quotes:
- **Nogueira:**
  - "patient-level five-fold stratified cross-validation". MFCC dimensionality (2, 3, 4 or 6) chosen via an "author-guided combination of manual exploration and model-performance comparison"; the CNN architecture likewise.
  - No SDs or CIs. Code "available from the corresponding author upon reasonable request".
  - Table 1 counts: Normal 625; timing early 27, mid 18, holo 64; shape decrescendo 13, diamond 37, plateau 56; pitch low 20, medium 43, high 47; grading soft 40, loud 70; quality blowing 35, harsh 74.
  - Source: [arXiv HTML](https://arxiv.org/html/2611.03654v1) [V]
- **Elola:**
  - "Every hyper-parameter … was tuned using 10-fold cross-validation and a grid-search on the training set". "A single run was performed on the test subset". Unknown patients "were discarded, which constituted less than 8% of the data". The diastolic-only patient "was labeled as absent".
  - Patient rule: most severe label if all locations are available, absent if all recordings are absent, otherwise soft.
  - Source: [arXiv PDF v2](https://arxiv.org/pdf/2209.13385v2) [V]
- **Wu:**
  - Folds "based on patients, so segments from one patient are not included simultaneously in the training and validation process". Only "auscultation locations where murmurs were present were studied". Musical (2.2%) excluded. "Some patients' PCGs could not be used due to the missing of their segmentation labels".
  - Section 6.3 discusses the gain from "'Timing' or 'Shape' labels feeding" into the network, and the Conclusions say performance "can be improved … with other labels (e.g., 'Timing') added into the inputs".
  - Source: [S2 PDF](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf) [V]
- **Deep CardioSound:**
  - "applied a sliding window (size=10) over the segment sequence (step=1)". "We randomly held out 10% of data (TD) from each body position … for testing".
  - Patient level: "We first gather all their recordings from different body positions for each patient from the dataset. Only recordings of murmur presence are selected".
  - Source: [arXiv PDF](https://arxiv.org/pdf/2204.07420) [V]
- **Fakhry:** Table 1 crescendo = 2 recordings / 27 segments, but Section 5.6 says "22 recordings, 2727 segments"; split unit never stated. — [arXiv HTML v1](https://arxiv.org/html/2604.16563v1) [V]
- **Florea:** "stratify patients by class (Present/Absent/Unknown)", "a 75/25% split"; no runs or SD reported; resampling stated as "16,000 kHz". — [arXiv HTML](https://arxiv.org/html/2501.13884) [V]
- **Teshager:** a single "80:20 … random state = 42" split; GitHub user Hafi96 has 7 public Python repositories (grading, timing, shape, quality, pitch and others), all last updated 17 Apr 2025, **none showing a licence**. — [AAU PDF](https://etd.aau.edu.et/bitstreams/8882b86b-1395-41de-9bc3-098e7cdcbeba/download) [P]; [GitHub Hafi96](https://github.com/Hafi96?tab=repositories) [V]
- **uke-cardio:** loss table lists Timing 5, Shape 5, Grading 4, Pitch 4, Quality 4 classes as auxiliary CCE terms averaged together; "The training data was split patient-wise and stratified … in 6 parts"; cutmix mixes spots "of different patients". — [CinC 2022 preprint](https://cinc.org/2022/Program/accepted/224_Preprint.pdf) [V]

**Newly found internal inconsistencies and red flags (verified today)**
- **Elola's hidden-test counts don't add up.** The text says the hidden test "contained … 442 patients …, 233 without any murmur, 50 with soft murmurs and 21 with loud murmurs" (sum 304). The Fig. 7 confusion matrix sums to 442: 343 absent, 69 soft, 30 loud (by arithmetic from the matrix). — [arXiv PDF v2](https://arxiv.org/pdf/2209.13385v2) [V]
- **Elola's optimism sits almost entirely in soft murmurs.** Reading Fig. 7 (columns = predicted), hidden-test sensitivities are absent 306/343 = 89.2%, soft 45/69 = 65.2%, loud 26/30 = 86.7%. Their mean, 80.4, matches the reported UMS. In CV the figures were 90.7 / 75.8 / 92.3. So soft-murmur sensitivity fell by about 10.6 points between CV and the external test, against ≈ 1.5 for absent. (Per-class test values are my arithmetic from the published matrix.) — [arXiv PDF v2](https://arxiv.org/pdf/2209.13385v2) [V]
- **Nogueira's grading and pitch UMS don't match their own recalls.** Grading per-class recalls 99.84 / 90.00 / 90.00 average 93.28, not the reported 93.81. Pitch recalls 99.84 / 80.00 / 81.40 / 80.85 average 85.52, not 85.56. Normal recall 99.84% = 624/625: a single false-positive Normal patient under a "most severe spot wins" fusion of four independent classifiers. — [arXiv HTML](https://arxiv.org/html/2611.03654v1) [V]
- **Nogueira's class mix is not CirCor's.** 110 of 735 patients have a murmur (15%), against 120 of 598 (20%) in public four-spot data. Loud outnumbers soft (70 vs 40), the reverse of the public set's 46 loud vs 73 soft (public counts from project audit, [prior report](../../reports/Multi%20spot%20murmur%20characterization.md)). — [arXiv HTML](https://arxiv.org/html/2611.03654v1) [V]
- **Deep CardioSound's patient table moves in steps of 0.23 points** (96.75 / 96.98 / 97.22 across folds), i.e. one patient in about 430 per step (arithmetic). The paper evaluates "each patient from the dataset", not a held-out patient set. Its own limitations admit that patient-level voting "heavily depends on the number of non-murmur present patients". — [arXiv PDF](https://arxiv.org/pdf/2204.07420) [V]
- **Florea's 100% diastolic scores reflect class absence, not skill.** Diastolic timing, shape, pitch and quality all score 100%, yet diastolic murmurs are nearly absent from CirCor (one diastolic-only patient in Elola's 1,007; "only one patient sample" in PAHNet). Grading at 33.4 is near chance for three options; the authors blame "limited understanding of Roman numerals". The paper also says CirCor has "1,568 patients", while only 942 are public. — [arXiv HTML](https://arxiv.org/html/2501.13884) [V]; [Elola](https://arxiv.org/pdf/2209.13385v2) [V]; [PAHNet](https://papers.miccai.org/miccai-2026/paper/1443_paper.pdf) [P]
- **Fakhry's crescendo class rests on 2 recordings** (27 segments) yet gets a fold-averaged F1 of 59.1 ± 10.6. That is only possible if segments of those 2 recordings sit in both train and test folds. The text also names CWT + ResNet the "strongest baseline" while CWT + PCTMF-Net scores higher (87.42 vs 85.92). — [arXiv HTML v1](https://arxiv.org/html/2604.16563v1) [V]

**What each paper would need to become research grade, or comparable with this project** (requirements are my synthesis from the audit above)

| Paper | Minimum to be research grade | Additional to compare with this project's 4-task UMS |
|---|---|---|
| Nogueira | Nested selection (MFCC count, model family and spot mix chosen inside inner folds); repeated partitions with child-level CIs; state Unknown and rare-class handling; define max-severity orderings for T/Sh/P/Q; fix the 93.81/85.56 arithmetic; release code | Re-run on the public 598/568 cohort with *Additional ID* grouping. **Done by the project as B0: 0.497 over five tasks** |
| Elola | Nested grid search; CIs on the hidden test (n = 442); reconcile the test counts; group by *Additional ID* | Not in the main metric (grade only). Comparable to the project's grading UMS only if Normal = Absent and soft = I+II. Elola's patient rule forces "soft" when spots are missing, which on the four-spot cohort does not apply |
| Wu | Remove the oracle location filter and ground-truth label inputs; nested aggregator choice; pooled (not fold-mean) recall with CIs | Add Normal; score all children. Or compare against a project number restricted to murmur-present children, 2-class harsh vs blowing, computed on all four spots |
| Deep CardioSound | Patient-grouped split; no step-1 overlap across train and test; no oracle recording selection; macro recall instead of accuracy | Everything: a fully new evaluation |
| Xu | State the split unit; patient grouping; macro recall; CIs | Grade only; 4-class Levine with NAN |
| Özcan | Patient-grouped split before windowing; natural class balance at test; macro recall | Add Normal; patient aggregation |
| Florea | State split and patient counts; macro recall; seeds; explain the 33.4 grading and 100% diastolic scores; correct cohort size | Add Normal and per-class recall; LLM-scale compute |
| Teshager | Repeated grouped CV; CIs (n = 32–36 test patients gives roughly ±14 points on accuracy by Wilson arithmetic); keep rare classes; add a licence | Add Normal; macro recall |
| Fakhry | Recording- or patient-level split; drop or merge crescendo; resolve the Table 1 vs text inconsistency | Shape only; add Normal |
| ST-CAG | Full text needed to judge | Unknown |

### Inferences
- **Two test-time leaks are now documented** that earlier notes recorded only in part. Wu uses true attribute labels as inputs in an extra experiment; its headline 73.6 does *not* use them, but the cohort filter is still an oracle. Deep CardioSound's patient-level accuracy is not on held-out patients.
- **No paper mentions *Additional ID*.** CirCor's 2014/2015 repeat participants could therefore leak across folds in every CV result above, including Nogueira's and Elola's. The size of that leak is unknown. The project's own grouping covers 140 such records.
- **Elola's CV-to-test drop is concentrated in soft murmurs.** That is direct evidence that soft-murmur recall is the quantity most inflated by within-dataset tuning. It is consistent with the project's own soft-murmur weakness: C-simple finds 73% of soft murmurs ([prior report](../../reports/CirCor%20papers%20gaps%20methods%20datasets.md)).

### Gaps
- Whether ST-CAG splits by patient, and how it defines grade classes, remains unknown (paywall).
- Nogueira's handling of Unknown patients cannot be settled without the authors. 625 Normal + 110 murmur = 735 exactly, so Unknowns were either excluded before the 735 count or merged into Normal. This is inference.
- Deep CardioSound's patient-level evaluation set size is inferred from step size (about 430), not stated.

---

## Q3. Which reported numbers are actually comparable to mean macro recall on patient-grouped CV, and which look inflated and why?

### Takeaway
Only one published number has the same *form* as the project's metric: patient-level UMS with a Normal class, over timing, shape, pitch and quality. That is Nogueira's late fusion, whose 4-task mean is **86.38** (my arithmetic from Table 2), or **77.06** for their multi-input CNN. It is still not comparable, because the cohort includes non-public patients, the segmentation is expert-corrected, and selection was done on the reported folds. The project's matched re-implementation fell to 0.497. Elola's **80.4** (hidden test) is the only clean external number, but for grade, which is outside the main score. Wu's **≈ 73.2** macro recall is the only other patient-level macro recall, on a 2-class, murmur-only, oracle-filtered task. Every number above 90% is inflated by at least one identifiable mechanism.

### Cited Findings
- **Nogueira, 4-task means (arithmetic from Table 2):** late fusion (86.52 + 86.47 + 85.56 + 86.97)/4 = 86.38; multi-input CNN (78.26 + 73.86 + 76.11 + 80.00)/4 = 77.06. — [arXiv HTML](https://arxiv.org/html/2611.03654v1) [V]
- **Project B0** (Nogueira recipe on public children, nested CV, same folds as C-simple): macro recall 0.497 against C-simple's 0.678 over five tasks; B0's murmur errors are 63–74% "called Normal". — [prior project report](../../reports/CirCor%20papers%20gaps%20methods%20datasets.md)
- **Elola:** CV UMS 86.3 vs hidden test 80.4, "both dropped ≈ 5 percentage points compared to the 10-fold cross-validation". — [arXiv PDF v2](https://arxiv.org/pdf/2209.13385v2) [V]
- **Wu:** harsh recall 83.0 ± 11.3 and blowing recall 63.3 ± 7.9 (fold means), so macro recall ≈ 73.2 (arithmetic); n = 164 (90 harsh, 74 blowing). — [S2 PDF](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf) [V]
- **Teshager:** accuracy 0.74–0.82 on murmur-present patients only, single split [P]. Murmur-only accuracy is not the project's metric; the closest project analogue would be accuracy conditional on true presence. — [AAU PDF](https://etd.aau.edu.et/bitstreams/8882b86b-1395-41de-9bc3-098e7cdcbeba/download)

**Inflation mechanisms by paper** (each traced to the audit evidence in Q2)

| Reported number | Inflation mechanism(s) | Direction and rough size |
|---|---|---|
| Deep CardioSound ≈ 97% | Overlapping step-1 windows across train and test; oracle recording selection; patient evaluation apparently includes training patients; plain accuracy on Normal-heavy data | Large; not interpretable |
| Florea 100% (T/Sh/P/Q, all diastolic) | Plain accuracy; near-empty classes; unstated split; LLM answer-format artefacts (G 33.4) | Large; not interpretable |
| Özcan 92–97% | Window overlap without stated patient grouping; balanced resampling; accuracy | Large (unknown) |
| Fakhry 95.96% | Segment-level folds (2-recording crescendo class scored); accuracy vs macro-F1 81.87 | Large; macro-F1 is the more honest number |
| ST-CAG 95% grading | Unknown split; sliding windows; grade partly encodes spread across spots | Unknown |
| Nogueira 85.6–93.8 | Non-public cohort with a different class mix; expert .tsv segmentation; selection on reported folds; arithmetic errors (+0.53 on grading); no *Additional ID* grouping | Matched re-run: 0.497 (five tasks) |
| Elola CV 86.3 | Grid search on the reported folds | −5.9 UMS on hidden test, mostly soft murmurs |
| Wu 73.6 | Oracle murmur-location filter; aggregator chosen on the same folds; no Normal class (which removes the hardest Normal-vs-soft boundary) | Likely optimistic for a deployable system |
| Teshager 0.74–0.82 | Single split with 32–36 test patients; rare classes dropped; murmur-only | Imprecise (≈ ±14 points) rather than clearly biased |
| Xu mean F1 55.3 | Unstated split; F1 | Low score despite possible leakage |

- **Grade spread:** grading scores also absorb the CirCor grade definition. Grade I/VI is "not heard … in all auscultation locations". The project's annotation-only rule ("Loud if heard at all four") reaches grading UMS 0.886, close to Nogueira's 93.81. — [PhysioNet CirCor](https://physionet.org/content/circor-heart-sound/1.0.3/); [prior project report](../../reports/Murmur%20characterization%20gaps%20refresh.md)
- **Wu sees the grade definition too.** Wu notes independently that "The murmurs were classified as I/VI by default when not all of a patient's auscultation locations were recorded", so II/VI "may have the highest proportion of low-intensity PCGs". This is a second published acknowledgement of the grade–spread coupling, alongside Elola's patient rule. — [S2 PDF](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf) [V]
- **External reference for faint murmurs.** Outside CirCor, presence sensitivity for grade-1 murmurs is 62.5% (n = 16) against ≥ 91.7% for grades 2–4 (Hsieh 2025, private cohort). Faint murmurs are the universal failure mode. — [Europe PMC full text](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12126548/fullTextXML) [V]

### Inferences
- The defensible framing for the project is that **no published number can be placed on the same axis as 0.647/0.665**. The two closest anchors are Nogueira re-implemented on matched folds (0.497, done) and Elola's external grading UMS (80.4, grade only).
- Two cheap analyses would let the project quote Wu and Teshager on equal terms:
  1. macro recall for quality (harsh vs blowing) restricted to murmur-present children;
  2. per-attribute accuracy and macro recall conditional on true presence.
  Both would be secondary, explanatory analyses, declared as such. If the project's conditional numbers land near Wu's 73 *without* the oracle filter, that is a reportable point.
- The ≈ 6-point CV-to-test drop in Elola, which used non-nested tuning, is a published estimate of selection optimism. It supports the project's nested design, and it suggests that non-nested 4-task UMS numbers in this literature should be discounted by roughly that amount before any informal comparison. This is a heuristic, not a correction.

### Gaps
- No paper reports patient-level macro recall for timing, shape or pitch other than Nogueira, so there is no second anchor for those tasks.
- Wu's fold-mean recalls are not pooled recalls, so 73.2 is approximate.

---

## Q4. Which methods could be re-implemented on this project's splits as fair baselines, and with how much effort?

### Takeaway
Under the project's constraints (CPU only, nested CV, public data), three published methods are realistic fair baselines.
1. **Elola-style recording-level SepConv-ResNet ensemble with location-derived "absent" recording labels**, extended from grade to all attributes. It is tiny (about 33k parameters) and needs no segmentation.
2. **Wu's Feature-Attention pooling** over a child's segments, run without the oracle filter.
3. **Deep CardioSound's multi-label beat-sequence network**, using the project's trained segmenter instead of .tsv.

Nogueira's late fusion is already done (B0). Florea (7B LLM), ST-CAG (Swin, paywalled details), Özcan (OpenL3 fine-tuning in MATLAB) and Fakhry (OMP + ViT, shape only) are poor value. Teshager's code is public but carries no licence, so it can be read for reference but not reused or redistributed.

### Cited Findings
- **Elola architecture facts:** separable convolutions gave "≈33,000" trainable parameters (vs ≈ 312,000 with regular convolutions); 3 s log-mel windows; 15 epochs; batch-balanced sampling; 15 models per training fold, 150 in total; "no segmentation algorithm was used". Regular convolutions dropped soft sensitivity from 75.8% to 60.8%. — [arXiv PDF v2](https://arxiv.org/pdf/2209.13385v2) [V]
- **Wu architecture facts:** CNN-Block (3 conv layers to 32 channels) + SE + BiGRU (hidden 64), with a Feature Attention module over N segments per patient. The segment-level model reached accuracy 68.8 against 65.9–67.5 for SqueezeNet, ECAPA-TDNN, EfficientNet-B0, MobileNetV3, ResNet50, GoogleNet and DenseNet trained from scratch. — [S2 PDF](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf) [V]
- **Deep CardioSound facts:** 10 S1–systole segments per sample, per-location DenseNet models, Adam lr 1e-4, batch 32, convergence by epoch 30. — [arXiv PDF](https://arxiv.org/pdf/2204.07420) [V]
- **Project prior results bearing on these baselines:**
  - A small CNN trained from scratch at 4 kHz (M-cnn) scored 0.564.
  - A 5-seed CNN ensemble (D43 fix B) scored 0.617, +0.026 vs M, not shown.
  - Per-spot audibility as an auxiliary head (D30) changed the main score by −0.005.
  - Source: [prior notes](./../Murmur%20method%20grid%20overnight%20search/recent_work_data_reruns.md); [prior report](../../reports/CirCor%20papers%20gaps%20methods%20datasets.md)
- **Challenge 2022 code.** Entries were open-source by Challenge design, and PhysioNet hosts a `sources/` directory for Challenge 2022. That makes uke-cardio's multi-task (auxiliary attribute heads) code and Rohr's location-target code inspectable. Licences were not checked per team. — [PhysioNet Challenge 2022 sources](https://physionet.org/content/challenge-2022/1.0.0/sources/) (directory listing seen in search results only, [U] for per-team licences)
- **CUED** parallel-HSMM code carries a non-commercial licence and pins torch 1.11 [P]. — [GitHub](https://github.com/am2234/parallel-hsmm-murmur)

**Re-implementation menu** (effort and value are my estimates)

| Method | What a fair version on project splits looks like | CPU effort (estimate) | Expected informativeness |
|---|---|---|---|
| Nogueira late fusion | Done (B0, 0.497) | — | Done |
| **Elola SepConv-ResNet ensemble** | Recording labels: the patient attribute where the murmur was heard, "absent" elsewhere (training only). Patient rule = max severity across 4 spots. Same nested folds, *Additional ID* grouped; 15 → 5 models per fold to save CPU; extend heads to T/Sh/P/Q + Normal | 2–4 days to code; about 33k parameters, so training is minutes per model on CPU; 3 partitions × 5 outer × ensemble = hours | High: the only published end-to-end deep recipe with an external test. Overlaps M-cnn and fix B, so it should be framed as "published recipe" rather than a new arm |
| **Wu Feature-Attention MIL** | Segments from all 4 spots (no oracle), attention pooling to the child, Normal class added; aggregator fixed in advance (not chosen on test folds) | 1–2 days on top of an existing segment CNN | Medium: tests whether learned pooling beats max or median over spots, a question the project's spot-fusion design raises |
| **Deep CardioSound multi-label** | 10-beat sequences from the project's cross-fitted trained finder; patient-grouped folds; mode aggregation over all recordings (no oracle) | 2–3 days; DenseNet on CPU is slow, but a small DenseNet is feasible | Medium: the only joint five-attribute network, and a check on the multi-output vs separate-heads question Nogueira raised |
| Teshager HMS-Net per attribute | Read the code for hyperparameters; reimplement independently (no licence); add Normal | 2–3 days | Low–medium |
| Özcan OpenL3 | OpenL3 has a Python port; fine-tuning on CPU is borderline | 3–5 days | Low (frozen-encoder arms already underperform: AST 0.590) |
| Xu per-location ResNet | Stack 4 spot channels; grade + presence multi-task | 2–3 days | Low (grade outside the main score) |
| Fakhry OMP-Gabor + ViT | OMP dictionary features are CPU-heavy; ViT from scratch on about 120 murmur children is unlikely to train | ≥ 1 week | Low |
| Florea Qwen2-Audio LoRA | 7B audio LLM | GPU only | Not feasible |
| ST-CAG | Paywalled; Swin + CWT | GPU; details unknown | Not feasible |
| uke-cardio multi-task CNN | Reuse the open Challenge code with attribute heads, now reported | 1–3 days | Medium: gives a published multi-task Challenge architecture an attribute score for the first time |

### Inferences
- The highest-value fair baseline is the **Elola recipe extended to all attributes**. It is cheap on CPU because of its size, it uses location labels only as training targets (legitimate), and it is the one method with an external-test track record. A fair version needs no new data.
- **Wu-style attention** is the natural test of the project's spot-fusion choice. It costs little if the project's CNN segment encoder is reused.
- All of these deep baselines will probably land near M-cnn and fix B (0.56–0.62), given the project's learning curve, which says the data, not the method, is the bottleneck. They are worth running only as *literature-anchored* comparators declared in advance, not as attempts to beat C-simple.

### Gaps
- Per-team licences in the Challenge 2022 `sources/` directory were not checked.
- Whether HMS-Net is the HearHeart architecture rests on the prior pass's reading of the thesis; not re-verified.

---

## Q5. What each paper states as limitations and future work

### Takeaway
The papers' own limitations agree with this audit on single-dataset data, a single annotator, class imbalance, and (for Nogueira) shared multi-task representations. Almost none names its own *evaluation* weaknesses: oracle inputs, selection on test folds, overlapping windows, no CIs. Future work converges on three themes: full characterization beyond one attribute, external validation, and more data (including the unreleased 40% of CirCor). None proposes nested selection, repeated partitions, or *Additional ID* grouping.

### Cited Findings
- **Nogueira 2026:**
  - Limitations: "all experiments use a single dataset"; "larger and more balanced external datasets are needed to establish the generalizability"; max-severity fusion can amplify single-spot false positives (prior pass).
  - Future work: "Future research should refine shared multi-task representations", plus class- and uncertainty-aware losses, hierarchical attribute relations, and external validation.
  - Source: [arXiv HTML](https://arxiv.org/html/2611.03654v1) [V]
- **Nogueira companion 2608.21499:**
  - Limitations: only 735 of 1,568 used; capacity confound against weaker baselines; single dataset; selection compared only with random.
  - Future work: attention for segment selection, a matched-capacity baseline, murmur-type analysis, external validation.
  - Source: [arXiv HTML](https://arxiv.org/html/2608.21499) [V]
- **Elola 2023:**
  - Four limitations: a single expert annotated all data; a specific population ("multi-center studies are needed"); a single grading scheme (three groups); systolic murmurs only.
  - Future work: "full characterization of murmurs … timing, shape, pitch, or quality"; edge-device deployment with uncertainty.
  - Notes that discarding < 7% of the most uncertain patients raised UMS and F1 by ≈ 2 points.
  - Source: [arXiv PDF v2](https://arxiv.org/pdf/2209.13385v2) [V]
- **Wu 2024:**
  - Limitations: small sample (best patient accuracy "only 73.7%"); quality labels rely "on the subjective feelings of annotators without a specific standard"; ambient noise (crying, speaking, rubbing).
  - Failure modes: "short duration, low intensity, and low pitch" murmurs (early-systolic/decrescendo, grade II, low pitch).
  - Future work: more data, a standardized quality definition, and multi-label or multi-input networks using other labels.
  - Source: [S2 PDF](https://pdfs.semanticscholar.org/c006/b23ae85b4e09feb5a7e27b0eabf26717010d.pdf) [V]
- **Deep CardioSound 2022:**
  - Limitations: dependence on upstream segmentation; systolic only; inconsistencies between label groups; patient voting "heavily depends on the number of non-murmur present patients".
  - Future work: reduce cross-label inconsistency; diastolic labelling "while the remaining 40% of the PhysioNet Circor dataset is released"; single-device caveat.
  - Source: [arXiv PDF](https://arxiv.org/pdf/2204.07420) [V]
- **Florea 2025:**
  - Grading failure attributed to "limited understanding of Roman numerals" with a frozen text encoder.
  - Murmur detection "may be possible through extra training with additional murmur present examples"; expand the task set.
  - Source: [arXiv HTML](https://arxiv.org/html/2501.13884) [V]
- **Fakhry 2026:**
  - No limitations section; mentions "the inherent class imbalance and the limited number of crescendo samples".
  - Future work: larger datasets, point-of-care deployment, clinician annotation of diastolic morphology.
  - Source: [arXiv HTML v1](https://arxiv.org/html/2604.16563v1) [V]
- **CaReCoS 2026:** no limitations section; inferred questions not clinician-validated; "domain mismatch" between medical images and spectrograms. — [arXiv HTML](https://arxiv.org/html/2607.03356) [V]
- **Xu 2023, Özcan 2024, Teshager 2025:** limitations were not extracted in the prior passes, and the full texts could not be re-read today. **[Gap]**
- **Hsieh 2025** (non-CirCor context): functional murmurs excluded; weak on small ASDs; diastolic untested; real-world accuracy below PhysioNet because PhysioNet murmurs are louder. — [Europe PMC full text](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12126548/fullTextXML) [V]

### Inferences
- Elola's 2023 future-work line, full characterization of timing, shape, pitch and quality, is exactly the project's task. Three years later, only Nogueira has delivered it at patient level with macro recall, and under weaker evaluation. The project can cite Elola as framing the open problem.
- Nogueira's future-work call ("refine shared multi-task representations", hierarchical attribute relations) has already been tested in this project: M-hier-B 0.566 vs M 0.590, and multi-task coupling did not help (prior report). That is a direct, citable answer to a published future-work item.
- Wu's failure modes (short, faint, low-pitch murmurs) match the project's weak spots (soft murmurs, timing) and the external faint-murmur evidence (Hsieh grade-1 sensitivity 62.5%; Elola soft-murmur test sensitivity 65.2%). Several independent groups therefore see the same pattern. It points to label and signal limits as much as to model limits.
- **What no paper's limitations mention, and the project can claim:**
  - child-level grouping by *Additional ID*
  - nested selection
  - repeated partitions with paired child-level bootstrap
  - no oracle location or label inputs
  - a fully automatic segmentation pipeline scored at patient level
  - the quantified grade-spread coupling

### Gaps
- Limitations and future-work text for Xu, Özcan, Teshager, ST-CAG, Zhang MBEC and Fernando was not extracted (paywall, fetch failures, or not covered in the prior pass).
- No inter-rater study of CirCor attributes exists in any paper found, so every paper's single-annotator limitation remains unquantified.
