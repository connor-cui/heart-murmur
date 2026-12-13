# Heart murmur project summary

Written 2026-12-12. Decision numbers (D1 to D60) point to entries in `docs/decisions.md`, where each experiment was written down before its result existed.

## 1. Initial goal

A heart murmur is an extra sound made by turbulent blood flow. Most murmurs in children are harmless, but some are the first sign of a structural heart defect. When a doctor hears one, they describe it in a standard way: when it happens in the heartbeat (timing), how its loudness rises and falls (shape), how high it sounds (pitch), what it sounds like (quality) and how loud it is (grade). That description decides whether the child gets an echocardiogram, and most published machine learning work on children's heart sounds stops at whether a murmur is present. I set out to build a model that listens to a child's heart at the four standard chest spots (aortic, pulmonary, tricuspid, mitral) and writes that kind of report: is a murmur present, and if it is systolic, where is it loudest and what are its grade, timing, shape, pitch and quality.

The project started on 2026-11-17 as my final project for CS4320, an introductory machine learning course, using the public CirCor DigiScope dataset (the training portion of the 2022 PhysioNet Challenge). Each child becomes five classification tasks, each with a "Normal" class meaning no systolic murmur. The course document asks for "a focused comparison of three meaningful methods", and from D34 onward I wanted the project to rely on course methods wherever they did not make the results worse.

My first plan changed before any experiment ran. One model that predicts all five attributes from four spots had just been published by Nogueira et al. (arXiv 2611.03654), who report 85.6 to 93.8 UMS on a 735-patient cohort. That cohort was drawn from all 1,568 CirCor patients, including non-public ones, so it cannot be rebuilt from the public release. My first question therefore became a fair public-data comparison: does one multi-spot, multi-task network over frozen pretrained audio embeddings (model M) beat the published per-spot method (B0-cw) on the same children and folds? Secondary questions covered finding the loudest spot (H2) and a presence-then-attribute hierarchy (H3). After M won, the course angle took over, and the project became a series of declared tests against a simple linear model.

## 2. Final vision

The end product is a research prototype, not a medical device. A finished project is a research-grade write-up of what a simple model can and cannot say about murmur type on public data.

The research-grade audit (`agents/literature/reports/Research grade audit and future work.md`) found that the internal design (grouping by child, nested selection, rules declared in advance, a measured winner's curse) already goes further than any published CirCor murmur-attribute paper. What separates the project from research grade is mostly writing, bookkeeping and cheap statistics. Its list includes TRIPOD+AI and REFORMS reporting checklists, a murmur-only score beside the main score, per-class Wilson intervals, more label-permutation runs, a calibration statement and a locked commit for the presented model.

The audit's realistic target is a methods-and-audit paper of the kind the Computing in Cardiology (CinC) conference accepts, about one to two weeks of CPU-laptop work. Its claims would be that CirCor's grade label largely encodes how many spots carry the murmur (a spread-only rule scores 0.886), that the published recipe falls to about 0.46 to 0.50 on public children, that cycle-phase linear models beat it by about 0.19, that a cross-fitted heartbeat finder makes the pipeline fully automatic at no measurable cost, and that a pre-registered 110-cell search is Inconclusive against the simple model, with its winner's curse measured. A journal paper would also need intervals that include refitting variance, leave-one-campaign-out and leave-one-age-group-out checks, and realistically a one-shot test of the locked model on CirCor's hidden data, which only I can request.

A follow-up paper would explain why nothing beats the simple model, using a label-ceiling comparison, a protocol audit that re-scores the model under published shortcuts, and conformal prediction sets. The audit describes research grade here as an honest account in which "Inconclusive" is the result and the spread across fold partitions is shown. If the project goes to ISEF, the research plan, abstract and poster have to be in my own words, and the forms must disclose that the class-project runs came first.

## 3. Data

The source is CirCor DigiScope Phonocardiogram Dataset v1.0.3 on PhysioNet (ODC-By 1.0). All 10,434 files matched PhysioNet's official SHA-256 list. It has 942 patient records from two screening campaigns in Brazil (2014 and 2015) and 3,163 recordings at 4,000 Hz, median length 21.46 s. Each recording comes with an expert segmentation file that marks every S1 (the first heart sound), systole, S2 and diastole. The 942 records belong to 872 distinct children, because 140 records name another public record of the same child seen in the other campaign.

The main cohort is the 598 records with all four spots, which belong to 568 children. Thirty children appear twice. After removing Unknown labels and three one-child classes (Crescendo, Late-systolic, Musical), each task has 583 or 584 children:

| Task | Normal | Murmur classes |
|---|---|---|
| Grading | 465 | Soft (I to II/VI) 73, Loud (III/VI) 46 |
| Timing | 465 | Early 41, Mid 12, Holo 65 |
| Shape | 465 | Decrescendo 24, Diamond 22, Plateau 72 |
| Pitch | 465 | Low 55, Medium 33, High 31 |
| Quality | 465 | Blowing 53, Harsh 65 |
| Presence | Absent 465 | Present 120, Unknown 13 |

A missing label is never turned into Normal, and a unit test checks this. Demographics are used only to break down errors. CirCor's Outcome field is never used, because it is a clinical judgment, not a murmur label (185 of the 465 no-murmur children have Outcome = Abnormal). One annotator labeled all murmurs, with no inter-rater agreement reported. Grade is tangled with spread: all 46 Loud murmurs are heard at all four spots and no grade I murmur is, so grading is kept out of the main score.

Steps that use only one recording (filtering, peak normalization, spectrograms, heartbeat-cycle features) are safe before splitting. Anything fitted (scalers, PCA, classifiers, class weights) is fitted on training children only.

Every model is tested by nested cross-validation, split by child. The outer loop splits children into 5 folds with `StratifiedGroupKFold`, grouped on child ID so a child's four recordings and both visits always land together. Each outer fold is predicted once by a model trained on the other four, and 4 inner folds inside each outer training set make every choice (family, hyperparameter, epoch), so test children never influence what gets picked. The fold seed was chosen from label counts only, so every class appears in every test fold. There are five partitions of the same children: primary (seed 76), rep1 (seed 6), rep2 (seed 45), rep3 (seed 16, kept unscored until D46) and rep4 (made after D51 was committed, so none of the Round 3 ideas had seen it). Leakage checks include scrambling outer-test labels (predictions must not change) and synthetic data with no murmur sound (scores must sit at chance).

The 344 records without all four spots add 59 murmur children, including 5 Mid, 39 Plateau, 25 Blowing and 18 Early. They enter training only in D44, D54 and D58. Outside data came with my approval. PhysioNet 2016 (3,240 recordings), HLS-CMDS (a teaching manikin) and BMD-HS (109 adults with valve disease) came first, then ZCHSound (1,259 children), PASCAL and Yaseen, for about 7,100 usable recordings. The Jordan regurgitation set (100 patients, 400 recordings, the same Littmann 3200 stethoscope at 4 kHz) was added on 2026-12-12, and the Michigan Heart Sound and Murmur Library is saved but not used yet. None has timing, shape, pitch or quality labels, so none can be a second test set for the main score.

## 4. Models and methods

| Model | Input | Algorithm | Selection | Main score (primary) |
|---|---|---|---|---|
| B0-cw | MFCCs of one S1-aligned 3 s window per spot | Random forest or XGBoost per spot, max-severity fusion | n_mfcc and model in inner CV | 0.456 |
| B1 | Frozen AST embeddings per spot | Logistic regression probe per spot, late fusion | Inner CV | 0.526 |
| M | Frozen AST embeddings, four spots | Spot-tagged MLP, gated attention, multi-task heads | Epoch by early stopping on an inner fold | 0.590 |
| C | 3,340 cycle features per child | 60 pipelines from 13 families | Nested, per task and fold | 0.635 |
| C-simple | 3,340 cycle features per child | 17 setups from 4 linear families | Nested, per task and fold | 0.644 |

### B0 and B0-cw, the published method (D7, D8)

These re-implement Nogueira et al. on my folds. Each recording is band-passed to 20 to 750 Hz, k-means clustering picks the most typical 3 s window starting at an expert-marked S1, and MFCCs (a compact summary of the spectrum, computed every 25 ms) describe it. One classifier per spot and task is trained on the patient's label copied to every spot. Inner CV chooses the number of MFCCs from {2, 3, 4, 6} and random forest or XGBoost. For grading, the most severe spot vote wins. For the other tasks, the answer is Normal only if every spot says Normal, otherwise the murmur class with the highest mean probability among murmur-predicting spots. B0-cw adds balanced class weights and is the fair baseline, since every other model uses class weights. B0 ranks children reasonably (ROC AUC about 0.80) but calls most murmurs Normal.

### B1 and M, the pretrained-transformer models (D9, D12, D20, D29 to D32)

Both use a frozen Audio Spectrogram Transformer (AST, pretrained on general audio and never trained on CirCor) that turns up to two 10.24 s chunks per spot (20 to 750 Hz) into 768 numbers each. B1 puts a logistic regression probe on each spot and fuses late. M z-scores the embeddings using training children only, tags each with its spot, passes them through a small MLP (64 units, dropout 0.3), and lets gated attention weight the spots, with missing spots given zero weight. One shared patient summary feeds a presence head, five attribute heads and a most-audible-location head (loss weight 0.5). Training uses class-weighted cross-entropy, learning rate 0.001, weight decay 0.01, batch 32 and early stopping (patience 20) on inner fold 0, then a refit on all outer-training children. Three seeds are averaged. None of four declared changes to M (D29 to D32: cycle features, audibility supervision, a from-scratch CNN, an outcome task) was adopted. A second encoder, PANNs CNN14 (M-CNN14), scored 0.357. Its input, band-passed to 750 Hz at 4 kHz, sat far from what the encoder was trained on, and 68.6% of its embedding values were exactly zero.

### Model C, 13 course-method families (D34 to D36)

C dropped the transformer and the attention. Its features (first built in D29) follow the heartbeat, and its classifiers come from the course. With about 470 training children and 3,340 features each, overfitting is the main risk. C chose among 60 scikit-learn pipelines from 13 families, each starting with a StandardScaler fitted on its own training rows. The families were L2 and L1 logistic regression, PCA then logistic regression, PLS-DA then logistic regression, LDA, linear and RBF SVMs, PCA then KNN, PCA then Gaussian naive Bayes, a decision tree, a random forest (300 trees), gradient boosting on 64 PCA components, and an MLP with 64 ReLU units. Run alone, the linear families scored 0.597 to 0.635 and the flexible ones 0.470 to 0.568. C-ast, the same pipelines on AST features, lost 0.080 [-0.126, -0.035] to C, which showed that C's gain over M came from the features. A learning curve (refitting on 25, 50, 75 and 100% of each training fold) gave 0.545, 0.589, 0.613 and 0.635 and was still rising, with a train-test gap of about 0.22. So the model is limited by variance, and more labeled children should help more than a more flexible model.

### C-simple, the named model (D39, D41)

C-simple keeps C's features and selection and cuts the menu to four families, each with a reason tied to this data (frozen reference: `code/analysis/overnight/grid/csimple_ref.py`). The features:

1. Cleaning: a 4th-order zero-phase Butterworth high-pass at 20 Hz (no low-pass, so sound up to 2 kHz is kept), then peak normalization.
2. Spectrogram: 40 ms windows every 5 ms (25 Hz bins), power summed into 8 bands, [25, 80), [80, 150), [150, 250), [250, 400), [400, 600), [600, 900), [900, 1400) and [1400, 2000) Hz, in dB.
3. Beats: consecutive S1, systole, S2, diastole marks, kept if systole lasts 0.05 to 0.6 s and diastole 0.05 to 1.6 s.
4. Phase bins: S1 gets 3 bins, systole 12, S2 3 and diastole 8, for 26 bins that stretch with heart rate, so systole bin 6 always means mid-systole.
5. Two views of the 8 x 26 grid: absolute dB relative to the recording's peak, and relative dB, which subtracts that beat's own S1 and S2 loudness per band (a murmur-to-heart-sound ratio, closer to how a doctor listens).
6. Summary per recording: the median over beats (416 numbers), the interquartile range over beats (416) and 3 scalars (log beat count, median beat length, median systole fraction), for 835 features.
7. Child row: the four spots concatenated in AV, PV, TV, MV order, giving 3,340 features, so a linear model can weight the same bin differently at each spot.

The menu has 17 setups, scanned in this order:

| Family | Why it is there | Grid |
|---|---|---|
| L2 logistic regression | plain baseline, every bin gets a small weight | C in {0.0003, 0.001, 0.003, 0.01, 0.03, 0.1} |
| L1 logistic regression | a murmur may show in a few bins, so most weights go to 0 | C in {0.01, 0.03, 0.1, 0.3} (saga, tol 0.01) |
| PLS-DA then logistic regression | neighboring bins repeat each other; compress along label-aligned directions | k in {2, 4, 8, 16} |
| PCA then LDA (equal priors) | compress, then treat each class as a cloud around its center | k in {16, 32, 64} |

L1 and L2 are penalties that keep weights small (L1 pushes many to zero). PCA compresses correlated features without looking at labels; PLS-DA picks directions that follow the labels; LDA assigns a child to the nearest class center, allowing for spread. Data is z-scored on each fit's training rows, and logistic regressions use balanced class weights. For each task and outer fold, all 17 setups are fitted on the 4 inner training sets and scored by macro recall on the pooled inner validation predictions. A strict scan in menu order sends ties to the earlier, more regularized setup, and the winner is refitted on all outer-training children to predict the outer fold once. Presence (murmur yes or no) is fitted the same way and is used by the later gates. Against C, C-simple passed the declared rule on all three partitions (+0.009 [-0.015, +0.034], +0.003, -0.002). D39 discloses that the families were picked after their scores were known. Pitch chose PLS-DA in all 5 primary folds, and timing and shape mostly chose L1.

### The trained heartbeat finder (D42)

New patients do not arrive with expert beat marks. The old rule-based detector matched expert S1 marks with F1 0.597, and C-simple fell to 0.536 with it. The trained finder is Springer-style. Each 20 ms step gets 35 features: Hilbert envelopes in five bands (25 to 50, 50 to 100, 100 to 200, 200 to 400 and 400 to 800 Hz), low-passed, logged and robust-standardized, at seven context offsets. A logistic regression (C = 1) learns S1, systole, S2 or diastole from expert-marked steps. A Viterbi decoder, an algorithm that finds the most likely sequence of states, then forces the order S1, systole, S2, diastole within realistic lengths (S1 40 to 200 ms, systole 60 to 600 ms, S2 40 to 160 ms, diastole 60 to 1,600 ms). It is cross-fitted (a child's beats come from a finder trained without that child's marks) and uses no murmur labels. D42 also tested a tuned "Normal offset" on log P(Normal), which was not adopted.

### CNN14 with AdaBN and the other network fixes (D43)

Fix A gave CNN14 AdaBN: every BatchNorm layer's statistics are re-measured on unlabeled heart sounds from the 344 non-cohort children, so the network's internal scaling fits heart sounds, and the input is widened to 20 to 1,950 Hz. Fix B averaged five from-scratch CNNs, and fix C gave M-cycle the trained finder. The run that would separate AdaBN from the wider band never finished.

### C-simple-plus and outside checks (D44, D45)

D44 added the 344 partial-spot children to training (missing spots mean-filled) plus 40 "where in systole" features per spot. D45 tested parts of the pipeline on PhysioNet 2016, the HLS-CMDS manikin and BMD-HS adults with a recording-level logistic regression (C = 0.1, fixed).

### The D46 grid search

In this pre-registered search the whole search counts as the algorithm, so the honest number is a nested estimate of the search. Of 139 declared cells, 110 ran after budget cuts: 2 C-simple references, 100 high-priority cells, 2 bagging cells and 6 controls. Block B1 crossed an added feature family (none, 13 MFCCs per cardiac state, or 21 state statistics) with six classifiers (L2, L1, PLS-DA, PCA-LDA, shrinkage LDA, nearest shrunken centroids) and three reductions (none, an ANOVA filter, per-spot PCA). Other blocks crossed segmenters (including fixed 0.8 s windows as a control) and beat and spot pooling rules. A second tier, computed from saved probabilities, multiplied cells into candidates: a calibration temperature, a prior shift tau in {1, 0.5, 0, 1.5} (score = log p + (1 - tau) log pi, where pi is the class frequency, so tau above 1 pushes toward rare classes), a presence gate (none, soft, or hard: Normal if P(murmur) < 0.5, otherwise the best murmur class) and four-family votes, giving 1,452 candidates. Per task and fold, the top 20 by inner score were re-scored on 2 extra inner repeats and the best mean won. The primary contrast used only segmenters available for new patients.

### Round 2 (D50)

An audit found that most remaining errors are a wrong murmur type, while every attribute head trains on a cohort that is about 80% Normal. R0 is C-simple's own probabilities with tau 1.5 and a hard gate, with no refit. R1 refits the attribute heads on murmur children only (about 95 per fold). R2 adds a 155-number physics block to R1: per spot and band (25 to 150, 150 to 400, 400 to 800 Hz), nine descriptors of the systolic envelope's excess over the diastolic floor (such as onset, offset, peak position and slope), plus four spectral values, for 4 spots and a copy of the loudest one. R3 swapped in TabICL, a tabular "foundation model" pretrained on many synthetic tables that predicts a new child by comparing it with the training children in one pass, on PCA-64 plus the loudest spot's 31 descriptors. T chose timing and shape jointly by maximizing log p(t) + log p(s) + lambda x PMI(t, s), using how often pairs co-occur in training children (every Mid murmur is Diamond).

### Round 3 (D51)

This was a fixed chain on C-simple with the finder. Step A, a decision step with no refit, combined the hard gate, tau 1.5 among murmur classes, and joint timing-shape decoding with lambda in {0, 0.5, 1} chosen on inner folds. Step B refitted the 17-setup menu on all children with the 155 physics features added. Step C replaced only the timing head with TabICL.

### Round 4 (D52 to D58)

A deep dive found that each task head makes its own murmur call and piles false alarms into one class (70 of 465 Normal children called Low pitch), that the dedicated presence head has specificity 0.94 at sensitivity 0.84, and that the chosen setup changes between folds. The Round 4 arms all use expert marks and are scored on five partitions:

- D52 A applies one shared gate from the presence head to every task, with tau in {0, 0.5, 1, 1.5} chosen per fold and task on inner folds. D52 B averages the probabilities of the three best inner setups.
- D53 E adds 240 envelope descriptors to the timing and shape heads only. Each is measured per beat against that beat's own diastolic floor, then summarized by median and IQR.
- D54 S trains on all 942 children with spot-pooled features (the mean and maximum over whatever spots a child has, plus the spot count: 1,671 numbers). S0 uses them on four-spot children only.
- D55 N1 reduces first (PCA 16, 32 or 64, or ANOVA top 64 or 256), then trains one hidden layer of 32 units with dropout 0.3 and weight decay 0.001 or 0.01. N2 is a 1-D CNN over the 26 phase bins with the 32 band rows as channels (two convolutions of 8 channels, kernel 3, max-pooling, weights shared across spots). Both use class-weighted loss, Adam at 0.003, fixed epochs and 5 averaged random starts.
- D56 gives these networks a head start from about 7,064 outside recordings. P2 pretrains N2's convolutions on normal-versus-abnormal labels (6,736 labeled recordings). P1 feeds N1 a per-spot PCA learned from outside recordings.
- D57 B1 averages C-simple's and N1's probabilities. R is a residual network: a frozen class-weighted L2 logistic regression on the top 128 or 256 features, plus a 32-unit network whose output starts at zero and is added to the regression's scores. T runs TabICL on every child with the top 100 features. The P1c control fits P1's PCA on training children instead. D57 discloses that I had seen part of N1's and P1's primary results; four of the five partitions were unseen.
- D58 MR is a six-task residual network on all 942 children, where a missing label adds no loss. CL is C-simple after confident-learning cleaning, which drops children whose confident out-of-fold class disagrees with their label (only in classes with at least 40 training children). B4 averages C-simple and MR, and MRo adds outside recordings.

### D59 and D60

Both are descriptive. D59 asked whether the Jordan set, recorded with CirCor's stethoscope model, looks like CirCor. D60 reused saved predictions for a label ceiling, a detection-versus-description split, and intervals that add the spread between partitions.

## 5. Evaluation

The main score is fixed in advance. For each of timing, shape, pitch and quality, macro recall (also called UMS or balanced accuracy) is the plain average of the per-class recalls, where recall is the share of a class the model labels correctly. Every class counts equally, so always saying "Normal" scores badly. The main score is the mean of the four task scores on pooled out-of-fold predictions. Chance is 0.271, the mean of 1/K over the four tasks. Grading is reported separately.

Intervals come from a paired, class-stratified child bootstrap: 2,000 resamples of children (seed 0), drawn within each child's true class, with both models scored on the same resampled children so shared difficulty cancels out. It holds predictions fixed and leaves out refitting variance, which is why results must hold on several partitions. Before any result, D26 put the smallest detectable paired difference on the main score at about 0.04 to 0.06. D38 later noted that with about 570 children a difference interval is about ±0.035 wide, so a 0.03 equivalence margin can almost never be shown.

Earlier rules needed a lower bound above 0 on three partitions (D29 to D32, D42) or non-inferiority, a lower bound above -0.03 (D34, D38, D39). From D46 on, every confirmatory contrast gets one of four verdicts:

- Better: the 95% lower bound is above 0 on every partition (four in D46, five from D51 on).
- Equivalent: the 90% interval lies inside ±0.03 on every partition.
- Harm flag: some task's 95% upper bound is below 0 on at least two partitions.
- Inconclusive: anything else.

D50 and D52 each tested two contrasts, so they used 97.5% intervals (D50 also used ±0.04 on the murmur-only scale). The named model changes only if an arm is Better.

The murmur-only view became the primary scale in Round 2. Per task, it averages recall over the murmur classes among children who really have a murmur, with a Normal prediction counted as a miss, which measures description apart from detection. For C-simple on primary it is timing 0.484, shape 0.540, pitch 0.702 and quality 0.459. Other measures include ROC AUC (how well a model ranks children, regardless of threshold), per-class recall with Wilson intervals, confusion matrices, Cohen's kappa (agreement corrected for chance) and label-permutation nulls. In the grid null, the nested search scored 0.266 against chance 0.271, while the best configuration picked afterwards scored 0.319, a winner's curse of +0.044 from about 243 effectively independent configurations.

## 6. Results so far

| Model (primary partition) | Main score [95% CI] | Grading | Timing | Shape | Pitch | Quality |
|---|---|---|---|---|---|---|
| B0-cw | 0.456 [0.426, 0.484] | 0.635 | 0.387 | 0.445 | 0.478 | 0.515 |
| B1 | 0.526 [0.486, 0.567] | 0.712 | 0.462 | 0.507 | 0.547 | 0.588 |
| M | 0.590 [0.549, 0.635] | 0.800 | 0.524 | 0.534 | 0.682 | 0.621 |
| C-simple, expert marks | 0.644 [0.606, 0.683] | 0.812 | 0.588 | 0.630 | 0.739 | 0.621 |
| C-simple, trained finder | 0.647 [0.606, 0.688] | 0.782 | 0.625 | 0.578 | 0.712 | 0.676 |

C-simple minus B0-cw is +0.188 [+0.147, +0.229]. Against M it is +0.054 [+0.004, +0.103] on primary, +0.044 [-0.011, +0.096] on rep1 and +0.039 [-0.016, +0.090] on rep2, so I describe it as at least as good as M, not shown to be better. C-simple's own score, pooled over five partitions with the between-partition spread added (D60), is 0.637 [0.592, 0.682]. Its murmur-versus-none ROC AUC is 0.927 (M 0.902, B0 0.795). It ranks well but names rare types badly: Mid recall is 0.25, Plateau 0.347 and Blowing 0.302. About 0.29 of murmur records get the wrong type, against 0.18 called Normal.

The trained finder matches experts at S1 F1 0.894 and reaches 0.906 on 3,153 PhysioNet 2016 recordings it never trained on. With it, C-simple is 0.647, 0.643, 0.636 and 0.673, and the gap to expert marks on primary is +0.003 [-0.029, +0.038].

| Decision | What was tested | Verdict |
|---|---|---|
| D28 | M vs B0-cw on three partitions | M better on all three (+0.134 [+0.092, +0.180] on primary) |
| D29 to D32 | Four changes to M | None adopted |
| D34 | Model C vs M | Adopted as non-inferior: +0.045 [-0.003, +0.090] |
| D36 | Controls and learning curve | C-ast -0.080; automatic segmentation -0.102; curve still rising |
| D37 | My own course code inside C | Withdrawn, four launches stopped with no result |
| D38 | PCA then LDA alone | Missed the -0.03 rule by 0.004 and 0.005 |
| D39 | C-simple vs C | Adopted on all three partitions |
| D42 | Trained finder; Normal offset | Finder passes (+0.111 [+0.067, +0.157] over the old finder); offset not adopted |
| D43 | AdaBN CNN14; 5-CNN ensemble; M-cycle with finder | A fixed (0.500, still -0.090 vs M); B fixed (0.617); C not fixed |
| D44 | C-simple-plus | Not an improvement: +0.004 [-0.032, +0.042] |
| D45 | Outside checks | Finder holds up; 6 of 7 textbook directions seen on BMD-HS |
| D46 | 110-cell nested search | Inconclusive, deployable and oracle |
| D49 | Reruns of past methods | Declared, never run |
| D50 | Murmur-only heads; physics block | Both Inconclusive |
| D51 | Gate + tau + joint decoding; physics; TabICL timing | All three Inconclusive |
| D52 | Shared gate with tuned tau; top-3 average | Both Inconclusive |
| D53 to D58 | Envelope block, 942 children, networks, pretraining, blends, cleaning | Running, verdict pending |
| D59 | Jordan dataset | Descriptive: separable, no transfer |
| D60 | Label ceiling, detection vs description, pooled intervals | Descriptive |

The D46 search minus C-simple (deployable) was +0.018 [-0.013, +0.050], +0.048 [+0.019, +0.079], +0.050 [+0.022, +0.080] and -0.013 [-0.046, +0.020] on primary to rep3. That swing from fold assignment alone is about one interval wide. In D50, C1 (murmur-only heads) was below R0 on all four partitions (-0.038 to -0.016), so the Normal children help the heads. C2 (physics) was above R1 on all four (+0.005 to +0.037) but cleared 0 only on primary. R0 minus C-simple was +0.000 to +0.044 on the main score, and TabICL (R3) reached main scores of 0.680 to 0.728. In D51, step A minus C-simple was +0.019 [-0.004, +0.042] on rep3 and +0.039 to +0.060 with lower bounds above 0 on the other four, so it missed Better on rep3 only. Step B added nothing (-0.010 to +0.007), and step C gave a small timing gain (+0.012 to +0.027 murmur-only). In D52, A ranged from +0.010 to +0.055 and B from +0.011 to +0.041, positive on all five partitions but with the lower bound above 0 on only two and one. Exploratory C was highest everywhere (+0.018 to +0.064).

Outside data does not look like CirCor. Even after per-source z-scoring, gradient-boosted trees still tell every outside dataset from CirCor (AUROC 0.998 to 1.00). D59 found that the same stethoscope model does not close the gap: domain AUROC 0.998 raw and 0.999 after z-scoring, with Jordan 10 to 33 dB quieter than CirCor above 150 Hz. CirCor-trained models did not find regurgitation: AUROC 0.405 [0.343, 0.467], below the 0.5 of chance.

D60 found that on the 29 children with two visits in the cohort, C-simple agrees with the label about as well as the label agrees with itself a year later (model kappa minus label kappa -0.048 to +0.079, intervals about ±0.22). Among murmurs it detected, description beat chance on every task: grading 0.900 [0.835, 0.955], pitch 0.799 [0.726, 0.873], shape 0.596 [0.493, 0.692], timing 0.574 [0.475, 0.689] and quality 0.592 [0.487, 0.693]. The low murmur-only quality score comes mostly from murmurs called Normal (28 of 118). Pooling partitions widens contrast intervals 1.1 to 2.1 times, and only D51 A keeps a lower bound above 0, at +0.042 [+0.003, +0.081]. That look is post hoc and changes no verdict.

## 7. What is running now and what comes next

As of the morning of 2026-12-12, D52, D53, D59 and D60 have finished; the D53 verdict is not read yet. D54 to D58 run detached under `results/run_logs/round4/supervisor.ps1`, which restarts any chain without a finished marker every 180 s. At the last check, D54, D56 and D57 were at rep3 and D55 and D58 at rep2. Each chain runs its readout when its partitions finish, and `autocommit.sh` commits and pushes Round 4 results every 20 minutes until all five chains are done. Every verdict from D53 to D58 is pending.

D60 marks D51 A (shared gate, tau 1.5 and joint timing-shape decoding) as the best-supported candidate for one fresh, single declared confirmation. The next steps, in order:

1. Check the supervisor log and finished markers, and read a chain's log if one stopped with an error.
2. When the readouts exist, write the D53 to D58 verdicts (Better, Equivalent, Harm or Inconclusive) in `docs/decisions.md` and commit the tables and logs. C-simple stays the named model unless an arm is Better.
3. Unzip the Michigan library (25.8 MB, about 23 teaching recordings), read its murmur names, and decide whether it is worth a declared face-validity check. It is likely too small to train on.
4. Listen to the children that confident learning flagged in D58, to judge whether their labels look wrong.
5. Decide whether future rounds use one declared contrast each instead of the five-partition rule.

