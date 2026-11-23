# Nogueira et al. (2026), "Towards Automatic Heart Murmur Characterization from Multi-spot Phonocardiograms" (arXiv 2611.03654): replication-grade extraction

Version read: **v1 only** (submitted 26 Aug 2026, 192 KB). Both the HTML (https://arxiv.org/html/2611.03654v1) and the PDF (https://arxiv.org/pdf/2611.03654v1) were read in full and cross-checked; their text and tables match. As of 2026-11-17 the abstract page lists no v2, and the v2 HTML URL returns an empty page. The paper matches the description in the brief: 735 patients; late-fusion UMS of 93.81 (grading), 86.52 (timing), 86.47 (shape), 85.56 (pitch) and 86.97 (quality); multi-input CNN 73.86–80.00; multi-output CNN 72.59–79.40.

Notation: "Stated" means quoted or tabulated in the paper. "Inference" means my reading. Section and table numbers refer to v1.

Other sources used: the companion segment-selection preprint (Nogueira et al., arXiv 2608.21499v1, https://arxiv.org/html/2608.21499); the CirCor v1.0.3 PhysioNet page (https://physionet.org/content/circor-heart-sound/1.0.3/); and **a direct count on the local copy of CirCor v1.0.3** (`D:\Connor's_Drive\heart-murmur\data\raw\extracted\the-circor-digiscope-phonocardiogram-dataset-1.0.3\training_data.csv` plus `training_data/*.wav`).

---

## 1. Cohort selection (735 patients) and CirCor version

### Takeaway
The paper selects patients with recordings from all four of AV, PV, MV and TV, and says nothing more about the selection. The 735-patient cohort **cannot be rebuilt from the public CirCor v1.0.3 release**: the public set has 942 patients, and only 598 of them have all four spots. The companion paper says the 735 come from all 1,568 CirCor patients, which includes the Challenge's hidden validation and test patients. This is the single biggest obstacle to replication.

### Cited Findings
- Stated (Sec. 3): "The present analysis is restricted to the 735 patients for whom recordings from all four primary auscultation locations are available: aortic valve (AV), pulmonary valve (PV), mitral valve (MV), and tricuspid valve (TV)." — [arXiv 2611.03654v1 HTML](https://arxiv.org/html/2611.03654v1)
- Stated (Abstract): "735 patients from the CirCor DigiScope dataset with complete four-spot recordings". The paper gives no dataset version, file name, PhysioNet release or train/test subset. — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- The paper does not mention how repeated spots (e.g. `AV_1`/`AV_2`), Phc recordings or patients with Murmur = Unknown were handled. The Data Availability section says only that the dataset is "available on their original paper and website". — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Companion paper (same authors; its segment-selection method is reused here): "From the total of 1,568 patients in the dataset, 735 met the inclusion criterion". It used 2,940 recordings, which is 4 per patient, so one per spot. — [arXiv 2608.21499v1](https://arxiv.org/html/2608.21499)
- The CirCor v1.0.3 PhysioNet page gives the locations as AV, PV, TV, MV and Phc. Repeated recordings are named `ABCDE_XY_n.wav`. Murmur is Present, Absent or Unknown. — [PhysioNet CirCor 1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- **My count on the local public v1.0.3 data:**
  - `training_data.csv` has 942 patients and the folder holds 3,163 wav files.
  - 598 patients have all of {AV, PV, TV, MV}, whether counted from the CSV or the wav files. Of those 598, 11 have repeated spots and 1 also has Phc.
  - Murmur status in those 598: Absent 465, Present 120, Unknown 13.
  - Across all 942 public patients, systolic grading is I/VI 104, II/VI 28, III/VI 46. Only 46 public patients have III/VI, yet the paper reports 70 "loud" patients.
  — local file `data/raw/extracted/the-circor-digiscope-phonocardiogram-dataset-1.0.3/training_data.csv`

### Inferences
- No subset of the public 942 patients can produce Table 1. The public set has only 46 III/VI patients against the paper's 70 "loud". So the authors almost certainly used the full 1,568-patient CirCor collection, which includes the PhysioNet 2022 hidden validation and test patients. Several authors are CirCor dataset authors (Oliveira, Nogueira, Ferreira, Jorge, Coimbra), and the companion paper's "1,568" supports this.
- Every class sums to 625 normal + 110 murmur = 735 for grading and pitch. So the cohort is probably Absent plus Present only, with Unknown either excluded by the inclusion rule or folded into "normal". The paper does not say which.
- Each spot had to yield exactly one segment. Repeated spots were therefore either reduced to one recording or pooled before clustering. The paper does not say which.

### Gaps
- Which CirCor release and subset was used, how Unknown patients were handled, how repeated spots were handled, and whether Phc was ignored: none of this is stated.
- A public-data replication must use a different cohort, probably the 598 patients (or about 585 after dropping Unknown). Its class distribution will differ (Sec. 2 below), so the numbers will not be directly comparable.

---

## 2. Label mappings and per-class counts for the five tasks

### Takeaway
All five tasks include a "normal" class of 625 patients. Murmur subclasses are restricted to systolic categories, and some CirCor categories (late-systolic, crescendo, musical) are absent with no explanation. The task totals are 734, 731, 735, 735 and 734. The paper does not comment on the totals that fall short of 735.

### Cited Findings
- Stated (Sec. 3) task definitions:
  - "Timing: normal, early-systolic, mid-systolic, or holo-systolic"
  - "Shape: normal, decrescendo, diamond, or plateau"
  - "Pitch: normal, low, medium, or high"
  - "Grading: normal, soft (Levine grades I–II/VI), or loud (grades III–IV/VI)"
  - "Quality: normal, blowing, or harsh"
  — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Stated (Table 1) patient counts. The totals are my sums.

| Task | Normal | Classes | Total |
|---|---|---|---|
| Timing | 625 | Early 27, Mid 18, Holo 64 | **734** |
| Shape | 625 | Decrescendo 13, Diamond 37, Plateau 56 | **731** |
| Pitch | 625 | Low 20, Medium 43, High 47 | **735** |
| Grading | 625 | Soft (I–II/VI) 40, Loud (III–IV/VI) 70 | **735** |
| Quality | 625 | Blowing 35, Harsh 74 | **734** |

  — [arXiv 2611.03654v1, Table 1](https://arxiv.org/html/2611.03654v1). The row sums of the confusion matrices in Tables 3–7 match these totals exactly (my check).
- The paper does not define "normal". It does not say whether Unknown or diastolic-only murmur patients count as normal, excluded or something else. It also does not explain why the timing, shape and quality totals fall below 735. — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- CirCor's systolic categories include Late-systolic (timing), Crescendo (shape) and Musical (quality). Its systolic grading uses I/VI, II/VI and III/VI, where "III/VI covers III/VI and above". Its diastolic grading uses I/IV–III/IV. — [PhysioNet CirCor 1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- In the public data's 598-patient four-spot cohort, the 120 Present patients include 1 Late-systolic, 1 Crescendo, 1 Musical and 1 patient with diastolic-only murmur (ID 85119, Early-diastolic, systolic fields empty). — local `training_data.csv`

### Inferences
- The shortfalls look like dropped murmur patients whose CirCor category is not among the modelled classes. Timing would lose about 1 late-systolic patient (735 − 734), shape about 4 crescendo or missing-shape patients (735 − 731), and quality about 1 musical patient. I cannot confirm this, because the full-dataset counts are not public.
- Grading and pitch reach 735, which implies 110 murmur patients with a valid systolic grade and pitch. So diastolic-only Present patients either did not occur in the cohort, or were mapped somewhere the paper does not describe. They might count as "normal" because their systolic fields are empty, but that is speculation.
- "Normal" is better read as "no systolic murmur of a modelled subtype" than as a clinical label.

### Gaps
- Exact class mapping for Murmur = Unknown, diastolic-only Present patients, late-systolic, crescendo and musical: not stated.
- Whether "normal" means CirCor Murmur = Absent: not stated.

---

## 3. Grading mapping (soft/loud)

### Takeaway
The paper states soft = I–II/VI and loud = III–IV/VI, with counts of 625 normal, 40 soft and 70 loud. This matches the expected counts. However, "IV/VI" does not exist as a CirCor systolic grade value, and in the public data the I/VI-to-III/VI ratio is the reverse of what 40/70 implies.

### Cited Findings
- Stated: "soft (Levine grades I–II/VI), or loud (grades III–IV/VI)" (Sec. 3). Table 1 gives Soft (I–II/VI) 40 and Loud (III–IV/VI) 70. — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- CirCor systolic grading values are I/VI, II/VI and III/VI only, with III/VI covering grade III and above. — [PhysioNet CirCor 1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Public v1.0.3 overall counts are I/VI 104, II/VI 28, III/VI 46, giving soft:loud = 132:46. In the public four-spot subset the counts are 46, 27 and 46, giving 73:46. — local `training_data.csv`

### Inferences
- The operational mapping is presumably I/VI and II/VI to soft and III/VI to loud. "III–IV/VI" is probably notation borrowed from Elola et al. (2023), which the paper cites.
- The paper's soft:loud ratio of 40:70 is the reverse of the public data's ratio of about 3:1. Either the hidden part of CirCor has very different grading, or the mapping differs from the stated one (for example, II/VI counted as loud). Under the stated mapping, a student using public data will get far more soft than loud patients.

### Gaps
- No statement on how a patient with both systolic and diastolic grades was handled.

---

## 4. Representative segment selection

### Takeaway
The paper uses three-second segments aligned to S1, picks one per recording with K-means (K chosen by silhouette), keeps the largest cluster, and takes the segment closest to its centroid. This paper does not say whether S1 came from the CirCor .tsv files or an automatic segmenter. The companion paper says the CirCor boundary annotations were used.

### Cited Findings
- Stated (Sec. 3): segments "are grouped using K-means clustering, with the number of clusters selected through silhouette analysis. The largest cluster is retained and the segment closest to its centroid is selected as the representative segment." — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Stated (Sec. 4.1): "Recordings are divided into three-second segments aligned to the beginning of S1." — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Stated (Sec. 3): the selection gives "a statistically significant improvement over random segment selection (p=0.003)", as shown in the companion paper. — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Companion paper: S1 comes from "boundary annotations provided in the CirCor Digiscope Dataset"; "Segments of length T = 3 seconds were extracted starting from the S1 state." The summary I obtained of the companion paper did not specify segment overlap, the K search range or the clustering feature space. — [arXiv 2608.21499v1](https://arxiv.org/html/2608.21499)
- CirCor .tsv files: columns are start, end and label (0 unannotated, 1 S1, 2 systole, 3 S2, 4 diastole). They were produced by voting among three algorithms, followed by expert review. — [PhysioNet CirCor 1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)

### Inferences
- The most plausible pipeline: take each S1 onset from the .tsv (label 1). Cut a 3-second window starting there, which gives one candidate per annotated S1, overlapping when cycles are under 3 s. Cluster the candidates' MFCC matrices, flattened, or perhaps the raw signals.
- Annotated .tsv regions do not always cover the whole recording, because label 0 marks unannotated parts. How candidates near the annotation edges were handled is undefined.

### Gaps
- Clustering features, K range, K-means initialisation and seed, handling of ties, minimum number of segments per recording, and treatment of recordings shorter than 3 s from the last S1: none of these is stated in either paper as far as I read them.

---

## 5. Preprocessing

### Takeaway
This paper says only "band-pass filtered" and "normalized to [−1, 1]". The companion paper adds a 4 kHz sampling rate, no resampling, and a Butterworth band-pass of 20–750 Hz with the order unstated.

### Cited Findings
- Stated (Sec. 4.1): "Each PCG recording is band-pass filtered to suppress low-frequency motion artifacts and high-frequency environmental noise, and its amplitude is normalized to the interval [−1,1]." The paper gives no cutoffs, filter type, order or sampling rate. — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Companion: "sampled at 4KHz and with a 16-bits resolution"; "a band-pass Butterworth filter with cutoff frequencies at 20 - 750 Hz was used"; "normalized between -1 and +1". — [arXiv 2608.21499v1](https://arxiv.org/html/2608.21499)

### Inferences
- Assume 4 kHz with no resampling, a 20–750 Hz Butterworth filter (order unknown, zero-phase unknown), and normalisation by peak absolute value. It is unclear whether normalisation is applied per recording or per segment, and whether it comes before or after filtering.

### Gaps
- Filter order, causal vs zero-phase filtering, and normalisation scope.

---

## 6. MFCC features

### Takeaway
The paper uses a 25 ms window and 10 ms hop, giving 300 frames. The number of coefficients is a hyperparameter in {2, 3, 4, 6}. It does not specify n_fft, mel bands, deltas, summary statistics or library. Classical models appear to receive the full matrix rather than summary statistics.

### Cited Findings
- Stated (Sec. 4.1): MFCCs use "a 25 ms analysis window and a 10 ms hop size, yielding 300 time frames per three-second segment". "Four feature dimensionalities, 2, 3, 4, and 6 coefficients per frame, are evaluated for every model family and clinical task." The choice was "author-guided … rather than through an exhaustive automated hyperparameter search." — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Stated (Fig. 1 caption): MFCCs produce "a 300-frame time-frequency matrix … used as model input". — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Best configurations (Sec. 6.1 and Table 2): timing 6, shape 3 (RF), pitch 3 (XGBoost), grading 6 (XGBoost), quality 4 (XGBoost). — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)

### Inferences
- At 4 kHz, the window is 100 samples and the hop 40. Getting exactly 300 frames from 12,000 samples needs a specific padding or centring convention, so the library is unknown (librosa with center=True gives 301).
- For RF, mtry = 65 implies the classical models take a flattened vector of 300 × n_mfcc = 600–1,800 features. That reading is consistent with "used as model input", but the paper does not say so explicitly. No deltas or statistics are mentioned.
- Whether c0 (the energy coefficient) is included among the 2–6 coefficients is unknown.

### Gaps
- n_fft, number of mel filters, fmin/fmax, liftering, c0 inclusion, deltas, feature scaling and library.

---

## 7. Models, training and class balancing

### Takeaway
The paper gives the classical hyperparameters (implemented in R) and the CNN layer structure. It does not give epochs, batch size, seeds or the convolution kernel sizes of the multi-output CNN. The main experiments use no class balancing: no oversampling, SMOTE or class weights are mentioned. Balancing by adding all minority-class segments was tried for grading only, and it hurt patient-level results.

### Cited Findings
- Stated (Sec. 4.2):
  - "The classical models were implemented in R."
  - SVM: RBF kernel, C = 1, γ = 0.001.
  - RF: "400 trees, with m_try=65 candidate variables considered at each split and a maximum of 50 terminal nodes".
  - DT: rpart with minsplit = 2, minbucket = 1, maximum depth 30.
  - XGBoost: "gbtree booster with the multi-class probability objective (multi:softprob), multi-class log-loss … and up to 100 boosting rounds". A "stratified five-fold internal cross-validation procedure with early stopping after 20 rounds without improvement was used during parameter exploration".
  - No XGBoost eta, max_depth or subsample values are given.
  — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Stated (Sec. 4.2): single-input CNNs were also evaluated per spot. Their architecture is not given. — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Stated (Sec. 4.3), multi-input CNN:
  - Each of the four branches: Conv2D 64 × (5×1) with ReLU; MaxPool 3×1; Conv2D 32 × (5×2) with ReLU; MaxPool 3×1; Dropout 0.25; Flatten. The branch outputs are concatenated.
  - Dense layers "of 5096, 1024, and 128 ReLU units", then Dropout 0.4 and a softmax output.
  - Adam with "initial learning rate 10^−4 and decay 10^−6", categorical cross-entropy, "a 20% validation split", and the checkpoint with the lowest validation loss is kept.
  — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Stated (Sec. 4.4), multi-output CNN:
  - Each branch has two blocks of Conv2D with ReLU, BatchNorm, MaxPool 5×1 and Dropout 0.3, with 32 and then 64 filters. Kernel size is not given.
  - Five heads, each Dense 1024 with ReLU and L2 (λ = 0.001), Dropout 0.5, Dense 256 with ReLU, and softmax.
  - Loss is the unweighted sum of the five cross-entropies (Eq. 1).
  - Adam with lr 1e−4 and decay 1e−6, 20% validation split, and the checkpoint with the lowest aggregate validation loss is kept.
  — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Stated (Sec. 5 and Sec. 6.7): "In selected experiments, additional three-second segments from minority-class patients not present in the test set are included in the training data". This was done for grading. "The balanced-training experiments improved UMS for some individual spot-specific SVM models. However, their effect on patient-level late fusion was detrimental": best balanced SVM late fusion reached UMS 77.89, F1 64.90, accuracy 79.59. — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Companion paper (which may not carry over): 150 epochs, batch size 10, 10% validation. — [arXiv 2608.21499v1](https://arxiv.org/html/2608.21499)

### Inferences
- "5096" is probably a typo for 4096.
- "decay 1e−6" is legacy Keras Adam `decay`, a time-based learning-rate decay per update.
- With 300 × n_mfcc inputs and 5×2 kernels, n_mfcc = 2 leaves width 1 after the second convolution. Padding is unspecified.
- The headline late-fusion results seem to use no balancing, since Sec. 6.7 contrasts the balanced run with "the unbalanced late-fusion XGBoost result". So the baseline trains each spot model on one representative segment per training patient at the natural class distribution.
- Classical spot models are trained on the per-spot representative segment of every training patient, with the patient-level label as the target. A patient labelled "holo-systolic" therefore labels all four of its spot segments as holo-systolic, even at spots where the murmur may not be audible. The paper does not discuss this, and CirCor's murmur-location field is not used.

### Gaps
- XGBoost eta, max_depth and the other parameters; the actual number of rounds used; RF nodesize; the single-input CNN architecture; CNN epochs, batch size and kernel sizes; random seeds; software versions (R packages, Keras/TensorFlow).

---

## 8. Cross-validation

### Takeaway
The protocol is patient-level, stratified five-fold cross-validation, apparently run once. The stratification variable, the seed and the fold assignments are not given or released.

### Cited Findings
- Stated (Sec. 5): "All experiments use patient-level five-fold stratified cross-validation. Patients, and therefore all recordings belonging to a patient, are assigned exclusively to either the training or test partition of a given fold." "The natural class distribution is retained in the test folds." — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- The companion paper used ten-fold cross-validation, a different protocol. — [arXiv 2608.21499v1](https://arxiv.org/html/2608.21499)

### Inferences
- Stratification is probably by the class of the task being evaluated, so there would be a different split for each task. It is not stated whether one split was shared across tasks. The multi-output CNN needs a single split, and the paper does not say what it was stratified on.
- Model and MFCC selection ({SVM, RF, XGB, DT, CNN} × {2, 3, 4, 6}, plus four spot choices) appears to be made on the same cross-validated test results that are reported. No nested held-out test set is described, so the "best" figures are optimistically biased.

### Gaps
- Stratification label, number of repeats (none mentioned), seed, released fold lists (none), and whether the folds were shared across tasks and models.

---

## 9. Late-fusion decision rule

### Takeaway
The rule is "maximum severity": the patient gets the most severe class predicted at any of the four spots. Severity is self-evident only for grading (normal < soft < loud). **The paper never defines a severity ordering for timing, shape, pitch or quality**, so the rule cannot be implemented exactly for those four tasks.

### Cited Findings
- Stated (Sec. 4.2): "The four independently generated spot predictions are combined according to a clinically motivated maximum-severity criterion: if the predicted attribute differs across locations, the patient is assigned the most severe predicted class." "No additional multi-spot model is trained … the patient-level decision is a deterministic aggregation". — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Stated (Sec. 6.7, grading): "a patient can be assigned Normal only when all four locations are predicted as Normal." — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Stated (Sec. 4.2): fusion combines four predictions from classifiers trained per spot. The paper does not say whether the same algorithm and MFCC setting are used at all four spots, or whether they can differ by spot. Table 2 labels timing as "Late fusion (RF/XGBoost)", which suggests a mix. — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)

### Inferences
- Everyone agrees on the minimal rule: if any spot is non-normal, the patient is non-normal.
- Conflicts among non-normal classes need an ordering. Plausible options are timing by duration (early/mid < holo), pitch low < medium < high, quality blowing < harsh, and shape by some clinical convention. None of these is stated. Alternatives are the spot with the highest predicted probability, or a majority vote among the non-normal spots.
- **Every off-diagonal error in Tables 4–7 for murmur classes falls in the "normal" column.** In these confusion matrices no murmur patient is ever predicted as a different murmur subtype. So with the published models, the ordering among non-normal classes may never have mattered. That is unusual, and it also suggests (unconfirmed) that spot-level predictions rarely disagreed among non-normal classes.
- "RF/XGBoost" for timing may mean different algorithms at different spots. If so, the fused system mixes model families by spot, and the selection procedure for that mix is not described.

### Gaps
- Severity orderings for timing, shape, pitch and quality; the per-spot model and MFCC choices behind each fused result; tie-breaking.

---

## 10. Metric (UMS): per fold or pooled?

### Takeaway
UMS is macro recall. The paper says the confusion matrices are pooled across folds, and that F1 and accuracy come "from the aggregated confusion matrix". It is ambiguous whether UMS is pooled or averaged over folds. Recomputing from the published matrices reproduces timing, shape and quality exactly, but **not grading or pitch**.

### Cited Findings
- Stated (Sec. 5.1, Eq. 3): UMS = (1/K) Σ Recall_i, "also known as macro-average recall". "For every fold, predictions are compared with the true patient-level labels through a confusion matrix." "Accuracy and the F1-score computed from the aggregated confusion matrix are reported as complementary measures. The displayed confusion matrices are formed after combining predictions from all test folds." — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Stated (Table 8 caption): class recalls are "recomputed directly from the corresponding confusion matrices". — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- **My recomputation from Tables 3–7** (pooled; F1 is macro-F1):

| Task | Reported UMS / F1 / Acc | Recomputed UMS / macro-F1 / Acc | Match? |
|---|---|---|---|
| Grading | 93.81 / 96.49 / 98.64 | **93.28 / 95.94 / 98.37** | No |
| Timing | 86.52 / 92.20 / 97.28 | 86.52 / 92.20 / 97.28 | Yes |
| Shape | 86.47 / 91.95 / 97.13 | 86.47 / 91.95 / 97.13 | Yes |
| Pitch | 85.56 / 91.60 / 97.14 | **85.52 / 91.29 / 97.01** | No |
| Quality | 86.97 / 92.02 / 97.00 | 86.97 / 92.02 / 97.00 | Yes |

  — computed from [arXiv 2611.03654v1, Tables 3–7](https://arxiv.org/html/2611.03654v1)
- Grading class recalls in Table 8 are 99.84, 90.00 and 90.00, which average to 93.28, yet Table 8 lists UMS 93.81. The table is internally inconsistent. — [arXiv 2611.03654v1, Table 8](https://arxiv.org/html/2611.03654v1)

### Inferences
- For the three tasks that match, the reported F1 is macro-F1 on the pooled matrix and UMS is pooled. For grading and pitch, the headline numbers may be per-fold averages, or come from a different run than the matrix shown. Either way, the headline grading UMS of 93.81 is not supported by its own confusion matrix. The figure consistent with that matrix is 93.28.
- A replicator should report pooled out-of-fold UMS and macro-F1 (matching the three consistent tasks), and also give per-fold mean ± SD.

### Gaps
- Which aggregation produced 93.81 and 85.56; no per-fold numbers or standard deviations are reported.

---

## 11. All reported numbers

### Takeaway
The paper gives the best late-fusion and best multi-input CNN result per task, full pooled confusion matrices for late fusion only, prose recalls for the CNN, and only a range for the multi-output CNN. **No per-spot (single-location) results are reported.** Results for SVM, DT and single-input CNN are not tabulated.

### Cited Findings
- Table 2 (best results):

| Task | Late fusion (model, MFCC): UMS / F1 / Acc | Multi-input CNN (MFCC): UMS / F1 / Acc |
|---|---|---|
| Timing | RF/XGBoost, 6: 86.52 / 92.20 / 97.28 | 4: 78.26 / 71.90 / 88.83 |
| Shape | RF, 3: 86.47 / 91.95 / 97.13 | 2: 73.86 / 78.45 / 92.34 |
| Pitch | XGBoost, 3: 85.56 / 91.60 / 97.14 | 3: 76.11 / 77.98 / 91.70 |
| Grading | XGBoost, 6: 93.81 / 96.49 / 98.64 | 2: 78.16 / 78.76 / 91.56 |
| Quality | XGBoost, 4: 86.97 / 92.02 / 97.00 | 3: 80.00 / 78.88 / 91.14 |

  Accuracies are taken from Secs. 6.2–6.6. — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Late-fusion pooled confusion matrices (rows are true classes, columns predicted, same class order as row labels) — [arXiv 2611.03654v1, Tables 3–7](https://arxiv.org/html/2611.03654v1):
  - Grading (Normal/Soft/Loud): [624,0,1], [4,36,0], [7,0,63]
  - Timing (Normal/Early/Mid/Holo): [625,0,0,0], [5,22,0,0], [3,0,15,0], [12,0,0,52]
  - Shape (Normal/Plateau/Diamond/Decres.): [624,1,0,0], [11,45,0,0], [7,0,30,0], [2,0,0,11]
  - Pitch (Normal/Low/Medium/High): [624,0,1,0], [4,16,0,0], [8,0,35,0], [9,0,0,38]
  - Quality (Normal/Blowing/Harsh): [624,0,1], [7,28,0], [14,0,60]
- Per-class recalls for late fusion are given in Table 8 and Secs. 6.2–6.6. For the multi-input CNN, recalls are given in prose only:
  - Timing early 62.96
  - Shape decrescendo 61.54, plateau 64.29
  - Pitch low 75.00, medium 69.77, high 63.83
  - Quality blowing 71.43, harsh 74.32
  - No CNN confusion matrices are printed.
  — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Multi-output CNN (Sec. 6.8): "strongest UMS values range from 72.59% for pitch to 79.40% for quality". No per-task table, F1, accuracy, MFCC setting or confusion matrix is given. — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Gaps between late fusion and the multi-input CNN as stated: grading 15.65, pitch 9.45, quality 6.97 percentage points. — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Balanced grading experiment: SVM late fusion 77.89 / 64.90 / 79.59. — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)

### Inferences
- The stated grading gap of 15.65 equals 93.81 − 78.16, so it uses the inconsistent 93.81.
- Every late-fusion matrix has near-perfect normal recall and errors only of the murmur-to-normal type. A maximum-severity rule over four spots normally inflates false positives, so a normal recall of 99.84–100% across four independent spot classifiers is striking. A replicator should treat these numbers with caution.

### Gaps
- Per-spot results, results for all model × MFCC combinations, CNN confusion matrices, multi-output per-task numbers, and variance across folds.

---

## 12. Code and data availability

### Takeaway
No code is released and no GitHub link exists in the paper. Code is "available … upon reasonable request". The data are public CirCor, but the cohort appears to require the non-public portion (Sec. 1 above).

### Cited Findings
- Stated (Data Availability): "The code used to implement the segment selection algorithm and the multi-input CNN model described in this work is available from the corresponding author upon reasonable request." — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- The arXiv abstract page lists no code repository or author comments. — [arXiv abs 2611.03654](https://arxiv.org/abs/2611.03654)
- The companion paper likewise has no GitHub link; its code is "available from the corresponding author upon reasonable request". — [arXiv 2608.21499v1](https://arxiv.org/html/2608.21499)
- Corresponding author: Marcelo Nogueira, INESC TEC / FCUP (email in the paper). — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)

### Inferences
- The code request statement covers segment selection and the multi-input CNN, not the R classical models or the late-fusion rule.

### Gaps
- I did not search GitHub separately beyond the paper and arXiv page links. No repository is referenced anywhere I read.

---

## 13. Stated limitations and future work

### Takeaway
The authors acknowledge five limitations: a single dataset limited to the four-spot cohort, severe class imbalance, false-positive amplification by the fusion rule, attribute-specific optimal configurations, and equal-weight multi-task losses. They do not acknowledge the label-total discrepancies, the metric inconsistencies, or model selection on the test folds.

### Cited Findings
- Stated (Sec. 7):
  1. A single dataset and only the 735 four-spot patients, which "excludes patients with incomplete multi-spot assessments".
  2. Severe imbalance; "larger and more balanced external datasets are needed".
  3. The severity rule "may amplify spot-level false positives".
  4. The best model and MFCC setting differ by attribute.
  5. The multi-output model "uses equally weighted task losses and does not yet exploit potential hierarchical constraints among attributes".
  — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)
- Future work (Secs. 6.8 and 8): task-dependent or uncertainty-aware loss weighting; class-aware losses; hierarchical relationships among attributes; external validation; focus on pitch and the rarer shape and timing classes; communicating uncertainty. — [arXiv 2611.03654v1](https://arxiv.org/html/2611.03654v1)

### Inferences
- Limitations the paper does not acknowledge: model, MFCC and spot-mix selection on the reported folds with no held-out test set; unexplained totals below 735; grading and pitch metrics inconsistent with their matrices; labels assigned to every spot regardless of where the murmur was heard; and no released folds or code.

### Gaps
- None beyond those listed above.

---

## 14. Ambiguities that block exact reproduction (consolidated checklist)

Each item is either unstated in v1 or inconsistent.

1. **Cohort source:** 735 patients requires the full 1,568-patient CirCor (companion paper). The public v1.0.3 data gives only 598 four-spot patients (my count).
2. Handling of Murmur = Unknown, repeated spots (`_1`/`_2`), Phc, and diastolic-only Present patients.
3. Why timing, shape and quality total 734, 731 and 734 instead of 735; treatment of late-systolic, crescendo and musical.
4. "III–IV/VI" versus CirCor's maximum systolic code III/VI. The 40:70 soft:loud ratio is the reverse of the public data's ratio.
5. Source of S1 positions (the companion paper says the CirCor annotations); segment overlap; clustering feature space; K range; seeds.
6. Filter cutoffs, order and phase (companion: 20–750 Hz Butterworth); sampling rate (companion: 4 kHz); normalisation scope.
7. MFCC n_fft, mel bands, fmin/fmax, c0, padding (to get exactly 300 frames), library; how the feature matrix is fed to RF/XGBoost (flattened is implied by mtry = 65).
8. XGBoost eta, max_depth and the other parameters; the number of rounds used; RF nodesize; the single-input CNN architecture; CNN epochs, batch size and kernel sizes; "5096" (likely 4096).
9. CV stratification variable; seed; repetitions; whether folds are shared across tasks; no released folds.
10. **Severity ordering for timing, shape, pitch and quality** under the maximum-severity rule.
11. Whether one algorithm and MFCC setting is used at all four spots, or mixed by spot ("RF/XGBoost" for timing).
12. Whether UMS is pooled or a per-fold mean. Grading (93.81 vs 93.28 recomputed) and pitch (85.56 vs 85.52) do not match their own confusion matrices.
13. Model and MFCC selection appears to use the reported test folds (optimistic bias).
14. The multi-output CNN is reported only as a range (72.59–79.40). There are no per-task numbers or confusion matrices, and no per-spot results anywhere.
15. No code (available on request only).
