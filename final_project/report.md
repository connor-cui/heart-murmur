# Describing Children's Heart Murmurs from Four-Spot Stethoscope Recordings

**CS4320 Final Project Report**
**Author:** [Your name]
**Date:** December 2026

## 1. Problem Statement and Motivation

A heart murmur is an extra sound made by turbulent blood flow. Most murmurs in children are harmless ("innocent"), but some are the first sign of a structural heart defect. When a doctor hears one, they describe it along a few standard axes:

- **when** it happens in the heartbeat;
- **what shape** its loudness traces;
- **how high** it sounds;
- **what it sounds like**;
- **how loud** it is.

Those descriptions decide whether the child is sent for an echocardiogram. In places without a pediatric cardiologist, a tool that listens to a stethoscope recording and produces the same description could help a general clinician decide who needs a referral.

Most published machine-learning work on children's heart sounds stops at one question: is there a murmur or not? Describing the murmur is harder and much less studied. This project builds and tests models that describe it.

**Objective.** For each child, five multi-class **classification** tasks are predicted from four stethoscope recordings (one per chest spot):

| Task | Classes |
|---|---|
| Timing | Normal, Early-systolic, Mid-systolic, Holosystolic |
| Shape | Normal, Decrescendo, Diamond, Plateau |
| Pitch | Normal, Low, Medium, High |
| Quality | Normal, Blowing, Harsh |
| Grading (loudness) | Normal, Soft (grade I-II), Loud (grade III) |

"Normal" means no systolic murmur. The classes are very unbalanced: about 80% of children are Normal, and the rarest class (Mid-systolic timing) has 12 children. Plain accuracy would reward a model that always says "Normal", so the metric is **macro recall**, the average of the per-class recalls (also called balanced accuracy or UMS, unweighted mean sensitivity). Chance level is 1/K for a task with K classes.

The **main score** is the mean macro recall over timing, shape, pitch and quality, fixed in advance. Grading is reported separately, because in this dataset loudness is tied to how many chest spots the murmur is heard at (all 46 Loud murmurs are heard at all four spots). A grading score can therefore partly measure spread instead of loudness.

## 2. Dataset

**Source.** CirCor DigiScope Phonocardiogram Dataset v1.0.3 (PhysioNet; Oliveira et al., IEEE JBHI 2022), the public training portion of the 2022 PhysioNet Challenge. It is licensed under ODC-By 1.0. The download was checked against the official SHA-256 list: all 10,434 files, 0 failures.

**Size.** 942 patient records from two screening campaigns in Brazil (2014 and 2015) and 3,163 recordings.
- All recordings are sampled at 4 kHz.
- Each recording is 5 to 65 s long (median 21.5 s).
- Recordings come from four chest spots: aortic (AV), pulmonary (PV), tricuspid (TV) and mitral (MV).
- Each recording has an expert segmentation file marking every S1, systole, S2 and diastole.

**Cohort used.** I kept the **598 patient records with all four spots**, which belong to **568 distinct children**. Thirty children appear twice, once per campaign, and are linked through CirCor's `Additional ID`. Per-task sample sizes are 583 or 584, after removing children whose label is Unknown or belongs to a class with one example (Crescendo, Late-systolic, Musical).

| Task | Normal | Murmur classes |
|---|---|---|
| Grading | 465 | Soft 73, Loud 46 |
| Timing | 465 | Early 41, Mid 12, Holo 65 |
| Shape | 465 | Decrescendo 24, Diamond 22, Plateau 72 |
| Pitch | 465 | Low 55, Medium 33, High 31 |
| Quality | 465 | Blowing 53, Harsh 65 |

**Features available.** The raw input is audio only. Age, sex, height and weight exist but are not used as model inputs. They are used only to break errors down by subgroup. CirCor's `Outcome` field (a clinical judgement) is also not used, because it is not a murmur label: in the four-spot cohort, 185 of the 465 children with no murmur have Outcome = Abnormal.

**Targets.** The five attribute labels above. One annotator labelled all murmurs, and no inter-rater agreement is reported for CirCor. A missing label is never turned into "Normal".

## 3. Methodology

### 3.1 Train, validation and test splits (leakage control)

All splits are made **by child**, not by recording or patient record. A child's four recordings, and both visits of a child recorded twice, always land in the same fold.

- **Outer split (test).** Five folds from `StratifiedGroupKFold`, grouped on the child ID. The fold seed was chosen using label counts only, so every class appears in every test fold. Each outer fold is used **once** to test a model trained on the other four.
- **Inner split (validation).** Inside each outer training set, four more grouped folds. Every choice is made with inner folds only: model family, hyperparameters and, for the neural networks, the training epoch. The outer test children are never seen during these choices.
- **Three partitions.** The whole 5 × 4 nested design was built three times with different seeds (primary, rep1, rep2). These are the same 568 children split differently, which tests whether a result depends on one lucky split.
- **Checks.** A unit test confirms that no child appears in two folds and that missing labels stay missing. A second test scrambles the outer-test labels and confirms the outer predictions do not change, which shows selection never sees them. A synthetic "no murmur sound" control sits at chance.

All results are pooled out-of-fold predictions: every child is predicted exactly once, by a model that never saw them. Confidence intervals come from a **child-level bootstrap**: 2,000 resamples of children, seed 0, with both models scored on the same resampled children for paired differences. These intervals measure uncertainty from which children were sampled. They do not include retraining noise.

### 3.2 Baseline: the published method (B0)

The baseline re-implements the most recent published CirCor attribute model (Nogueira et al., arXiv 2611.03654). Each recording is cut into a 3 s window aligned to S1. Thirteen-coefficient MFCC statistics are computed from that window. A random forest or XGBoost classifier is trained per chest spot on the patient's label, and inner CV picks between the two. The four spot predictions are then combined by "most severe wins". **B0-cw** is the same model with balanced class weights; it is the fair comparison because every other model also uses class weights.

Two intermediate models show where gains come from:
- **B1:** frozen embeddings from a pretrained Audio Spectrogram Transformer (AST, Gong et al. 2021), with a logistic-regression probe per spot.
- **M:** the same AST embeddings fed into a small multi-task network. It uses gated attention across the four spots, one output head per task plus presence and most-audible-location heads, a weighted cross-entropy loss, and a 3-seed ensemble.

### 3.3 Final model: C-simple

C-simple has two parts:
- hand-built features that follow the heartbeat;
- a small menu of regularised linear classifiers, chosen per task by nested cross-validation.

**Feature engineering: heartbeat-cycle features.** A murmur's timing and shape describe *where inside systole* the sound is and how its loudness changes. Averaging a whole recording throws that away. So each beat is cut at its S1, systole, S2 and diastole boundaries (Figure 2), and each phase is stretched to a fixed number of bins: 3 for S1, 12 for systole, 3 for S2 and 8 for diastole, 26 bins in total. Bin 6 of systole then means "the middle of systole" for a fast or a slow heart alike.

In each bin I measure the log energy in 8 frequency bands from 25 to 2,000 Hz, in two views:
- **absolute dB**, relative to the recording's peak;
- **relative dB**, relative to that beat's own S1 and S2 loudness, which is closer to how a doctor judges a murmur against the heart sounds.

Each recording is summarised by the median beat (the typical beat, robust to one noisy beat) and the interquartile range (how much the beats vary), plus 3 numbers: beat count, median beat length and systole fraction. That gives 2 × 8 × 26 × 2 + 3 = **835 features per recording**. The four spots are concatenated in a fixed order, giving **3,340 features per child**. This lets a linear model weight the same feature differently at each spot.

![Figure 1. The C-simple pipeline.](figures/fig1_pipeline.png)

![Figure 2. Band energy over four beats (left) and the median beat on the relative scale (right), for a child with no murmur (top) and a child with a loud holosystolic murmur (bottom). The murmur fills systole across most bands, which is exactly what the 8 × 26 grid records.](figures/fig2_features.png)

**Algorithms.** With about 470 training children and 3,340 features, the problem is wide and noisy, so every family is strongly regularised and linear. Each family answers one property of the data:

| Family | Why it is in the menu | Hyperparameter grid |
|---|---|---|
| L2 logistic regression | the plain baseline: every feature gets a small weight | C ∈ {0.0003, 0.001, 0.003, 0.01, 0.03, 0.1} |
| L1 logistic regression | a murmur may show up in a few bins only, so most weights go to 0 | C ∈ {0.01, 0.03, 0.1, 0.3} |
| PLS-DA → logistic regression | neighbouring bins repeat each other; compress them into a few directions aligned with the labels | k ∈ {2, 4, 8, 16} components |
| PCA → LDA (equal priors) | compress, then treat each class as a cloud around its centre | k ∈ {16, 32, 64} components |

Every pipeline starts with standardisation fitted on its own training rows. Class imbalance is handled with balanced class weights (weight ∝ 1 / class frequency) for logistic regression, and equal class priors for LDA.

**Hyperparameter tuning.** Tuning is nested. For each task and outer fold, all 17 setups are scored by 4-fold inner cross-validation on the outer-training children. The score is pooled inner out-of-fold macro recall, the same metric as the test. Ties go to the earlier, more regularised setup. The winner is refitted on all outer-training children and predicts the outer test fold once. Different tasks can and do pick different families: pitch chose PLS-DA in all 5 folds, and timing and shape mostly chose L1.

C-simple was first part of a larger 13-family version (model C, 60 pipelines, including SVMs, KNN, trees, random forests, gradient boosting and an MLP). None of the flexible families was ever selected, and the 4-family version scored the same (C-simple − C = +0.009 [−0.015, +0.034]). So the smaller menu was kept: every method in it has a reason to be there.

### 3.4 Fully automatic version: a trained heartbeat finder

The features need beat boundaries, and new patients do not come with expert marks. A rule-based heartbeat detector matched the experts' S1 only 60% of the time. I replaced it with a **trained finder**:
- logistic regression classifies every 20 ms step into S1, systole, S2 or diastole from loudness in 5 bands (with context steps);
- a Viterbi decoder then forces the order S1 → systole → S2 → diastole, with realistic length limits for each state.

The finder is **cross-fitted**: a child's beats always come from a finder trained without that child's marks. It reaches S1 F1 = **0.894** against the experts. On 3,153 recordings of a different public dataset (PhysioNet 2016, mostly adults) it reached 0.906 without ever seeing those marks.

### 3.5 Checking that model selection did not fool me

Picking the best of many configurations makes the winner look better than it is: the **winner's curse**. To measure this, I ran a pre-registered search over 110 fitted configurations (1,452 once the calibration, prior-adjustment, gating and voting variants are counted):
- front ends: segmenters, band layouts, added MFCC and per-state statistics, beat and spot pooling;
- reductions: none, ANOVA filter, per-spot PCA;
- classifiers: the four above plus shrinkage LDA and nearest shrunken centroids;
- class-imbalance, calibration and voting variants.

The honest score of this whole search is a **nested** estimate: in each outer fold, the configuration with the best *inner* score predicts that fold's test children. As a negative control, the entire search was first run on **shuffled labels**, where the true score is chance.

## 4. Results

### 4.1 Main comparison

| Model | Main score [95% CI] | Grading | Timing | Shape | Pitch | Quality |
|---|---|---|---|---|---|---|
| B0-cw (baseline) | 0.456 [0.426, 0.484] | 0.635 | 0.387 | 0.445 | 0.478 | 0.515 |
| B1 (AST + LR probe) | 0.526 [0.486, 0.567] | 0.712 | 0.462 | 0.507 | 0.547 | 0.588 |
| M (AST + attention) | 0.590 [0.549, 0.635] | 0.800 | 0.524 | 0.534 | 0.682 | 0.621 |
| **C-simple, expert marks** | **0.644 [0.606, 0.683]** | **0.812** | 0.588 | **0.630** | **0.739** | 0.621 |
| C-simple, trained finder | 0.647 [0.606, 0.688] | 0.782 | **0.625** | 0.578 | 0.712 | **0.676** |

Chance is 0.25 for timing, shape and pitch, 0.33 for quality and grading, and 0.271 for the main score.

Paired differences (same children resampled for both models):
- **C-simple − B0-cw: +0.188 [+0.147, +0.229].** The final model clearly beats the published method on every task.
- **C-simple − M: +0.054 [+0.004, +0.103]** on the primary partition. On the two other partitions the difference was +0.044 [−0.011, +0.096] and +0.039 [−0.016, +0.090]. I therefore describe C-simple as at least as good as the neural network M, not shown to be better.
- **Trained finder − expert marks: +0.003 [−0.030, +0.038].** The fully automatic version loses nothing.

![Figure 3. Main score with 95% bootstrap CI (left) and macro recall per task (right).](figures/fig3_main_scores.png)

### 4.2 ROC analysis

Macro recall depends on the decision rule. ROC curves show how well each model *ranks* children, independent of the threshold. Murmur vs no murmur, scored as 1 − P(Normal) from the grading head, gives:

| Model | ROC AUC |
|---|---|
| B0 | 0.795 |
| B1 | 0.868 |
| M | 0.902 |
| C-simple, expert marks | 0.927 |
| C-simple, trained finder | 0.929 |

Per task (macro one-vs-rest AUC), C-simple leads on grading (0.921) and pitch (0.918). M ranks slightly better on timing (0.869 vs 0.843) and quality (0.858 vs 0.818). For pitch, "High" is almost perfectly separated (AUC 0.994) while "Low" is the hardest (0.820).

![Figure 4. ROC curves for murmur detection (left), C-simple's pitch classes (middle), and macro AUC per task (right).](figures/fig4_roc.png)

### 4.3 Robustness: fold splits and segmentation

C-simple scored 0.644, 0.633 and 0.637 on the three partitions; M scored 0.590, 0.589 and 0.598. The ranking B0 < M < C-simple held on all three (Figure 9, right).

Segmentation matters a great deal for these features. With the old rule-based finder, C-simple fell to 0.536: −0.108 [−0.152, −0.063] against expert marks. The trained finder recovered all of it (0.647). The neural network M barely depended on segmentation, losing 0.002 with the old finder. That is a real trade-off between the two designs.

![Figure 9. C-simple with three heartbeat segmenters (left) and the main score on three fold partitions of the same children (right).](figures/fig9_segmentation_partitions.png)

### 4.4 Learning curve

The selected pipeline per fold was refitted on 25%, 50%, 75% and 100% of each training fold, with 3 random draws each. This curve was run on model C, the 13-family parent of C-simple.

| Training children per fold | 116 | 233 | 350 | 467 |
|---|---|---|---|---|
| Held-out test score | 0.545 | 0.589 | 0.613 | 0.635 |
| Training score | 0.912 | 0.881 | 0.868 | 0.855 |

The test score is still rising at full size: +0.022 from 75% to 100%, larger than the 0.010 spread between draws. The train–test gap is still 0.22. The model is **variance-limited**, so more labelled children should help more than a more complex model would.

![Figure 5. Learning curve for the main score.](figures/fig5_learning_curve.png)

### 4.5 Feature importance

To see what the classifiers use, I refitted the most-chosen setup per task on all children and mapped the absolute coefficients back onto the 8-band × 26-bin grid, summed over spots, views and statistics (Figure 6). Systole is 12 of 26 bins (46%), but it carries **68% of the weight for timing**, 51% for shape, 56% for pitch and 51% for quality. The models listen where murmurs actually are. Timing relies on narrow regions right after S1 and just before S2 in the 80–400 Hz bands, which is how early-systolic and holosystolic murmurs differ. Pitch and quality spread their weight across early systole in the 80–400 Hz bands.

![Figure 6. Share of absolute coefficient weight per frequency band and phase bin, for the most-chosen setup of each task.](figures/fig6_feature_importance.png)

### 4.6 Did the model search fool me? Negative control and the search result

With shuffled labels (no real signal):
- **C-simple** itself scored **0.268 and 0.281** on two permutations, against chance at 0.271.
- **The whole search, scored the honest nested way,** gave **0.275**.
- **The best single configuration picked after looking at the test results** scored **0.319**. That **+0.044 gap is pure selection luck**: it would look like a real improvement, and it is not.

The correlation between configurations' errors gives about 243 effectively independent configurations (Li and Ji method). So the search behaves like a few hundred separate tries, and the best of them looks better by luck alone. Varma and Simon (2006) describe the same optimism when the configuration is chosen on the data used to score it.

![Figure 10. Negative control. With shuffled labels, the honest nested estimate sits at chance, while the best configuration picked after the fact looks 0.044 better.](figures/fig10_null_control.png)

**On the real labels, the honest search did not reliably beat C-simple.** The deployable version of the search uses only segmenters available for a new patient (the trained finder, a denoised finder, fixed windows). I fixed the decision rule before seeing any real-label result, and scored the search on four different fold partitions of the same children:
- **Better:** the 95% lower bound is above 0 on all four partitions.
- **Equivalent:** the 90% CI stays inside ±0.03 on all four.
- **Inconclusive:** anything else.

| Partition | Search (nested) | C-simple (trained finder) | Difference [95% CI] |
|---|---|---|---|
| Primary | 0.665 | 0.647 | +0.018 [−0.013, +0.050] |
| Rep1 | 0.691 | 0.643 | +0.048 [+0.019, +0.079] |
| Rep2 | 0.686 | 0.636 | +0.050 [+0.022, +0.080] |
| Rep3 | 0.660 | 0.673 | −0.013 [−0.046, +0.020] |

The verdict is **Inconclusive**. The search was clearly ahead on rep1 and rep2 and level on primary and rep3. Scoring the search with expert heartbeat marks instead gives the same verdict. All four partitions use the same 568 children; only the fold assignment changes. So the swing from −0.013 to +0.050 shows how much a result can move from fold assignment alone, and that swing is about as wide as one confidence interval.

Shape was the one task the search improved on every partition (+0.016, +0.062, +0.084 and +0.105). Timing, pitch and quality moved both ways. On primary, the per-task results were:

| Task | Search (nested) | C-simple (trained finder) |
|---|---|---|
| Timing | 0.672 | 0.625 |
| Shape | 0.593 | 0.578 |
| Pitch | 0.730 | 0.712 |
| Quality | 0.665 | 0.676 |
| Grading | 0.833 | 0.782 |

The configurations the search picked are informative even though the total gain is unreliable:
- **Timing:** it mostly picked the per-state MFCC features added to the phase bins, with an ANOVA filter or a 4-family soft vote.
- **Grading and pitch:** it mostly picked PLS-DA after an ANOVA filter or per-spot PCA.
- **Several tasks:** it chose a "hard presence gate", where a separate murmur-vs-no-murmur model decides Normal first.

On primary, C-simple's own 17-setup menu, with a prior adjustment or presence gate on top, won 5 of the 25 task × fold choices (3 for pitch, 2 for quality). Sources: `results/tables/overnight/d46_verdict.json` and the per-partition folders in `results/tables/overnight/`.


## 5. Analysis and Discussion

### 5.1 Inspecting the misclassifications

**The model usually finds the murmur. It gets the type wrong.** For every child with a murmur who was misclassified, I checked whether the model said "Normal" (missed it) or named the wrong murmur class (Figure 8, left):

| Task | Murmur missed | Murmur found, wrong type |
|---|---|---|
| Timing | 18 | 34 |
| Shape | 16 | 48 |
| Pitch | 18 | 20 |

Murmur detection sensitivity is 0.85 to 0.86 for these three tasks, at a false-alarm rate of 0.10 to 0.15 on children with no murmur. Most errors therefore happen after the murmur has been noticed.

**Soft murmurs are where those errors pile up.** Every loud murmur is detected. A soft murmur (grade I–II) is detected 71 to 78% of the time, depending on the task, but its shape is fully correct only 34% of the time, against 64% for loud murmurs. A soft murmur's within-systole shape barely rises above the background, so the shape and quality features have little to work with.

**Specific classes carry most of the loss** (Figure 7):
- **Plateau** shape is recalled only 35% of the time (25 of 72). The rest are split across Decrescendo (18), Diamond (17) and Normal (12).
- **Blowing** quality is recalled 30% of the time (16 of 53). It is called Harsh 19 times and missed (called Normal) 18 times.
- **Mid-systolic** timing is recalled 25% of the time (3 of 12). Six of the 12 are called Holosystolic.

**Some children may be mislabeled, or are simply very hard.** For some children, all six main models (B0-cw, B1, M, C and both versions of C-simple) are wrong. That happens for:
- 5 of the 12 Mid-systolic children;
- 19 of the 53 Blowing children;
- 17 of the 72 Plateau children (Figure 8, right).

When very different models agree on a "wrong" answer, the label itself may be questionable. The children recorded twice support this: between their two visits, about a year apart, the expert labels agree only moderately. Cohen's κ is 0.61 for murmur presence, 0.64 for timing, 0.61 for shape, 0.60 for quality and 0.55 for pitch. Part of the remaining error is label noise that no model can remove.

![Figure 7. C-simple confusion matrices (counts, colour = row share).](figures/fig7_confusion.png)

![Figure 8. Missed vs wrong-type murmur errors (left), soft vs loud murmurs fully correct (middle), and the share of each class that every core model gets wrong (right).](figures/fig8_errors.png)

Errors broken down by age group, sex, height, weight, campaign, recording length, number of usable beats and segmentation quality showed no subgroup that clearly stands out once Wilson intervals are taken into account. Boys had somewhat more pitch errors than girls (0.218 vs 0.153), but the intervals overlap.

### 5.2 Limitations and trade-offs

- **Sample size.** 568 children, with some classes at 12 to 33 children. The smallest difference between two models that this design can reliably detect is about 0.04 to 0.06 on the main score. Several comparisons, including C-simple vs M, sit right at that edge.
- **One dataset, no external test set for murmur attributes.** No other public dataset has timing, shape, pitch and quality labels, so the three partitions are re-splits of the same children, not independent replication. The checks on other datasets covered only the heartbeat finder, plus a face-validity test on adults with valve disease.
- **Labels.** One annotator per recording, with only moderate agreement between visits. The scores are partly capped by label quality.
- **Segmentation trade-off.** The hand-built features are accurate but fragile: with a poor heartbeat finder they lose 0.108, while the neural network barely moves. The trained finder closes this gap, but it adds a component that must work on new equipment.
- **Grading measures spread as well as loudness.** Within murmurs heard at all four spots, C-simple's Soft/Loud macro recall is 0.807, which is above the 0.5 a spread-only rule would get. So loudness is captured, but grading is still kept out of the main score.
- **Calibration.** Class weights deliberately shift the probabilities toward the rare classes. Mean P(Normal) is 0.64, while the true rate is 0.80. The probabilities must be recalibrated before anyone reads them as real chances.
- **Simplicity vs flexibility.** Every flexible method (random forest, gradient boosting, RBF SVM, MLP, neural networks on pretrained embeddings) lost to strongly regularised linear models at this sample size. I chose the simple, explainable model over the flexible one on purpose.

## 6. Conclusion and Future Work

Cutting every heartbeat into phase-aligned bins, and letting heavily regularised linear models read those bins, describes children's murmurs better than the published method:
- **+0.188** on the main score against B0-cw, the published method with class weights;
- **0.927** ROC AUC for murmur detection against 0.795.

It also matched or beat a pretrained-transformer neural network. A trained heartbeat finder makes the method fully automatic with no loss. The model's mistakes are concentrated in soft murmurs and in a few rare or ambiguous classes, and a measurable part of the error looks like label noise. A pre-registered search over 110 configurations could not show a reliable gain over the simple model: it was ahead on two of four fold partitions and level on the other two. One shuffled-label run showed that the nested search sits at chance when there is no signal, and that picking the best configuration after the fact would have added about 0.044 by luck.

**Next steps if I continued:**
1. **More labelled children.** The learning curve is still rising, and the rarest classes have 12 to 33 examples. Adding the 344 CirCor children recorded at fewer than four spots, with proper handling of missing spots, is the cheapest source.
2. **Better soft-murmur features.** Examples include beat-level pooling that looks at the loudest beats, or within-systole envelope descriptors aimed at shape and quality.
3. **Repeated labelling.** Have a second annotator label the "every model is wrong" children, to separate label errors from model errors.
4. **Calibrated probabilities and a presence gate,** so the output can be read as a risk and not only a class.
5. **Test on a new population.** Collect recordings from another hospital or stethoscope to check that the heartbeat finder and the features carry over.

**Follow-ups already run.** After the main study I tested four follow-up ideas on the same four fold partitions, with the tests and decision rules written down before any result (decision D50 in `docs/decisions.md`). These use a narrower score, **murmur-only macro recall**: the mean recall over the murmur classes, counting only children who really have a murmur. All the versions share C-simple's murmur detector, so the score measures only how well the murmur *type* is named.
- **Training the type models only on children with a murmur** made them worse on all four partitions (−0.038, −0.021, −0.033, −0.016), mostly for timing and pitch. The Normal children help the models learn what a murmur is not.
- **Within-systole envelope descriptors** (next step 2): 155 hand-made numbers per child, such as murmur onset and offset, peak position, rising or falling loudness, and the highest frequency band still above the background. Added to those murmur-only models, they helped on all four partitions (+0.037, +0.024, +0.009, +0.005), and shape improved every time. The gain cleared the pre-set bar (lower end of the 97.5% interval above 0) only on primary, so it is not yet reliable.
- **Choosing timing and shape together.** Some pairs almost always occur together (every Mid-systolic murmur in this cohort is Diamond-shaped), so I scored each (timing, shape) pair instead of choosing the two separately. This raised the timing-plus-shape murmur-only score by +0.027, +0.029, +0.044 and +0.049. It was exploratory, so it needs its own pre-registered test.

- **A pretrained tabular model.** TabICL is a "foundation model" for tables: it was pretrained on a large number of computer-generated tables and predicts a new child by comparing them to the training children in one pass, with no tuning. I gave it 95 numbers per child (64 PCA directions of C-simple's features plus the 31 envelope descriptors of the loudest spot), on the same murmur-only children. It beat C-simple's menu in that setting on all four partitions (+0.034, +0.047, +0.048, +0.088), almost entirely by getting timing right more often. Against C-simple's own models trained on all children it was −0.004, +0.026, +0.015 and +0.072, clearly ahead only on rep3.

None of these changed the final model, which stays C-simple. The most promising next experiment is to give C-simple's own models, trained on all children, the envelope descriptors, the joint timing-shape choice and a TabICL head, and to test that with the rule written down first. Sources: `results/tables/overnight/round2/cells/round2_contrasts.csv`, `joint_decoding.csv` and `r3_tabicl.csv`.

## 7. AI Credit

[To be added by the author.]

## References

1. Oliveira, J. et al. "The CirCor DigiScope Dataset: From Murmur Detection to Murmur Classification." *IEEE Journal of Biomedical and Health Informatics* 26(6), 2022. doi:10.1109/JBHI.2021.3137048. Data: https://physionet.org/content/circor-heart-sound/1.0.3/
2. Nogueira, D. M. et al. Multi-spot murmur characterisation on CirCor. arXiv 2611.03654 (2026).
3. Gong, Y., Chung, Y.-A., Glass, J. "AST: Audio Spectrogram Transformer." *Interspeech* 2021.
4. Springer, D. B., Tarassenko, L., Clifford, G. D. "Logistic Regression-HSMM-Based Heart Sound Segmentation." *IEEE Transactions on Biomedical Engineering* 63(4), 2016.
5. Varma, S., Simon, R. "Bias in error estimation when using cross-validation for model selection." *BMC Bioinformatics* 7:91, 2006.
6. Pedregosa, F. et al. "Scikit-learn: Machine Learning in Python." *JMLR* 12, 2011.

## Appendix: Code

All code is in the `code/` folder of the submission; the full map is in `code/README.md`. The main files:

| File | What it does |
|---|---|
| `code/model_c_simple/model_c_simple.py` | The final model in one file: loads the data, builds the heartbeat-cycle features, runs nested cross-validation over the 4 families (17 setups), saves every outer-test prediction to `results/experiments/simple_c/<partition>/predictions_one_file.csv`, and prints the macro recall per task, the main score and the setups chosen |
| `code/src/heart_murmur/methods/features/heartbeat_cycle_features.py` | The 835-number heartbeat-cycle features |
| `code/analysis/trained_heartbeat_finder.py` | The trained heartbeat finder (logistic regression + Viterbi decoder), cross-fitted |
| `code/analysis/model_c_probabilities.py` | C-simple with probabilities saved (for ROC curves) on any partition |
| `code/src/heart_murmur/run/train_test_baseline_b0.py` | Baseline B0 (published method re-implementation) |
| `code/src/heart_murmur/run/train_test_model_m.py` | Model M (AST + attention network) |
| `code/src/heart_murmur/support/data/splits.py` | Child-grouped outer and inner folds |
| `code/analysis/overnight/diag/` | Diagnostic metrics (ROC/AUC, confusion, calibration, error breakdowns, label stability) |
| `code/analysis/overnight/grid/` | The pre-registered configuration search and its negative control |
| `code/analysis/overnight/d46_verdict.py` | Applies the search's pre-registered decision rule to the four partitions (Section 4.6) |
| `code/analysis/overnight/round2/` | The follow-up experiments in Section 6 (murmur-only models, envelope descriptors, joint timing × shape decoding, TabICL) |
| `final_project/make_figures.py` | Every figure in this report, drawn from saved result files |
