# Describing Children's Heart Murmurs with Model C-simple


## Problem statement and motivation

A heart murmur is the sound of turbulent blood flow. Most murmurs in children are harmless, but some are the first sign of a structural heart defect. Doctors describe a murmur by when it happens in the heartbeat, the shape of its loudness, its pitch, its quality and how loud it is, and that description decides whether the child gets an echocardiogram. Where no pediatric cardiologist is available, a tool that gives the same description from a stethoscope recording could help a general clinician decide who needs a referral. Most published work on children's heart sounds only asks whether a murmur is present, so describing it is the gap this project works on.

**Objective.** For each child, the model solves five multi-class classification tasks from four recordings, one per chest spot: timing (Normal, Early-, Mid-, Holosystolic), shape (Normal, Decrescendo, Diamond, Plateau), pitch (Normal, Low, Medium, High), quality (Normal, Blowing, Harsh) and grading (Normal, Soft, Loud). About 80% of children are Normal, so accuracy would reward always saying Normal. The metric is macro recall, the average recall over a task's classes. The main score is its mean over timing, shape, pitch and quality, with chance at 0.271. Grading is reported separately, because every loud murmur in this dataset is heard at all four spots, so grading partly measures how far a murmur spreads.


## Dataset

The data is the CirCor DigiScope Phonocardiogram Dataset v1.0.3 (Oliveira et al., 2022), the public training set of the 2022 PhysioNet Challenge: 942 patient records and 3,163 recordings from two screening campaigns in Brazil. Recordings are sampled at 4 kHz, last 5 to 65 seconds, and come with expert marks for every S1, systole, S2 and diastole. I kept the 598 records with all four chest spots, which belong to 568 children (30 were recorded twice). The only model input is the audio; age, sex, height and weight are used only to check errors by subgroup, and CirCor's Outcome field is left out because it is a clinical judgement, not a murmur label. Unknown labels and one-example classes are removed per task, and a missing label is never turned into Normal. The targets are shown below.

| Task | Normal | Murmur classes (children) |
|---|---|---|
| Timing | 465 | Early 41, Mid 12, Holo 65 |
| Shape | 465 | Decrescendo 24, Diamond 22, Plateau 72 |
| Pitch | 465 | Low 55, Medium 33, High 31 |
| Quality | 465 | Blowing 53, Harsh 65 |
| Grading | 465 | Soft 73, Loud 46 |


## Methodology and results


### Train, validation and test splits

Every split is made by child, so a child's four recordings and both visits of a twice-recorded child stay in one fold. Five outer folds (StratifiedGroupKFold) are the test sets, each used once. Four inner folds inside each outer training set are the validation sets, and every choice of model and hyperparameter is made on them alone. Standardisation is fitted on training rows only. The design was repeated on four fold partitions of the same children (primary, rep1, rep2, rep3) to check that no result depends on one split.

Three checks rule out leakage. A unit test confirms no child appears in two folds; scrambling the outer-test labels leaves the predictions unchanged; and on shuffled labels C-simple scored 0.268 and 0.281, at the chance level of 0.271. Confidence intervals come from a paired child-level bootstrap with 2,000 resamples.


### Feature engineering

Timing and shape describe where inside systole a murmur sits and how its loudness changes, which averaging over a recording would erase. Each recording is high-pass filtered at 20 Hz and turned into a spectrogram with 8 frequency bands from 25 to 2,000 Hz. Every heartbeat is cut at its S1, systole, S2 and diastole boundaries and each phase is stretched to a fixed number of bins (3, 12, 3 and 8), so bin 6 of systole means mid-systole at any heart rate. Each bin is measured in decibels relative to the recording's peak and relative to that beat's own heart sounds. The median beat, the spread across beats and three beat statistics give 835 numbers per recording, and the four spots side by side give 3,340 per child.


### Algorithms and hyperparameter tuning

With about 470 training children and 3,340 features, every model is linear and strongly regularised. The menu has 17 settings: L2 logistic regression (6 values of C), L1 logistic regression (4 values), PLS-DA then logistic regression (2 to 16 components) and PCA then LDA (16 to 64 components), with balanced class weights or equal priors so rare classes count. For each task and outer fold, every setting is scored by macro recall on the pooled inner-fold predictions, ties go to the more regularised one, and the winner is refitted and predicts the test fold once.


### Notable methods and how each led to the next


#### Published baseline and a pretrained-audio network

**What went well.** The re-implemented published method (MFCCs with a random forest or XGBoost per spot, B0) gave a fair baseline at 0.456, and a network on frozen Audio Spectrogram Transformer embeddings (M) reached 0.590. **What went wrong.** General-audio embeddings carry no idea of where in the heartbeat a sound happens. **What it changed.** We built features that follow the heartbeat.


#### Heartbeat-cycle features with 13 model families (model C)

**What went well.** The cycle features scored 0.635. The same classifiers on transformer embeddings scored 0.080 lower, so the gain came from the features. **What went wrong.** Trees, forests, boosting, KNN, naive Bayes, an RBF SVM and an MLP scored near 1.0 on training data but 0.5 to 0.6 on validation, and were almost never chosen. **What it changed.** We kept the four regularised linear families, which became C-simple.


#### C-simple and automatic heartbeat finding

**What went well.** C-simple scored 0.644 [0.606, 0.683], level with model C (+0.009), with a menu small enough to explain. **What went wrong.** It needed the experts' heartbeat marks. A rule-based detector matched the experts' S1 only about 60% of the time and dropped C-simple to 0.536. **What it changed.** A trained finder (logistic regression on 20 ms steps plus a Viterbi decoder) reached an S1 F1 of 0.894, and C-simple scored 0.647 on its beats, so the model became fully automatic.


#### Small fixes and a pre-registered search

**What went wrong.** Shifting the Normal decision moved the score by at most 0.003, and adding 344 partial-spot children with 40 extra features gave +0.004. Both sat far below the smallest detectable difference (about 0.04 to 0.06). A pre-registered search over 110 configurations then beat C-simple on two partitions but not the other two (+0.018, +0.048, +0.050, −0.013), so its verdict was Inconclusive. **What went well.** The search was scored the honest, nested way, and a shuffled-label run showed that picking the best configuration afterwards would have looked 0.044 better by luck. Shape improved on all four partitions. **What it changed.** The error analysis showed most mistakes name the wrong murmur type, so Round 2 targeted type naming.


#### Round 2: naming the murmur type

**What went wrong.** Training the type models only on murmur children made them worse on all four partitions; the Normal children help them learn the background. **What went well.** Four signals repeated without being confirmed: a prior shift with a hard presence gate added +0.035, +0.036, +0.044 and +0.000 to the main score; choosing timing and shape as a pair helped, since every Mid-systolic murmur is Diamond-shaped; envelope descriptors improved shape; and a TabICL model improved timing. **What it changed.** The next method changes how the final answer is chosen (see Conclusion and future work).


### Results: baseline against the final model

The table compares the published baseline with class weights (B0-cw), the network M and C-simple on the primary partition.

| Model | Main score [95% CI] | Timing | Shape | Pitch | Quality | Grading |
|---|---|---|---|---|---|---|
| B0-cw (published baseline) | 0.456 [0.426, 0.484] | 0.387 | 0.445 | 0.478 | 0.515 | 0.635 |
| M (transformer network) | 0.590 [0.549, 0.635] | 0.524 | 0.534 | 0.682 | 0.621 | 0.800 |
| C-simple, expert marks | 0.644 [0.606, 0.683] | 0.588 | 0.630 | 0.739 | 0.621 | 0.812 |
| C-simple, trained finder | 0.647 [0.606, 0.688] | 0.625 | 0.578 | 0.712 | 0.676 | 0.782 |

C-simple beats the baseline by +0.188 [+0.147, +0.229] and leads on every task. Against M it is +0.054 [+0.004, +0.103] on the primary partition, but +0.044 and +0.039 with intervals including zero on two other partitions, so it is at least as good, not proven better. For murmur against no murmur, its ROC AUC is 0.927, against 0.795 for the baseline and 0.902 for M.

![](../../../final_project/figures/fig4_roc.png)
*Figure 1. ROC curves for murmur detection (left), C-simple's pitch classes (middle) and macro AUC per task (right).*

The learning curve refits the chosen setting on 25 to 100% of each training fold. The test score rises from 0.545 to 0.635 and is still climbing (+0.022 from 75% to 100%), while the training score of 0.855 leaves a gap of 0.22. The model is limited by variance, so more labelled children should help more than a more complex model. (This curve was run on model C, C-simple's parent.) The feature importance map shows the models listen where murmurs are: systole is 46% of the bins but carries 68% of the weight for timing and 51 to 56% for the other tasks, and timing leans on the regions just after S1 and just before S2.

![](../../../final_project/figures/fig5_learning_curve.png)
*Figure 2. Learning curve for the main score.*

![](../../../final_project/figures/fig6_feature_importance.png)
*Figure 3. Share of coefficient weight per frequency band and phase bin, for the most-chosen setting of each task.*


## Analysis and discussion


### Misclassifications

The model usually finds the murmur and then names the wrong type. Among misclassified murmur children, 18 were called Normal and 34 got the wrong timing; for shape the split was 16 against 48. Plateau shape is right 25 times out of 72 (18 misses called Decrescendo, 17 Diamond), Blowing quality 16 of 53 (19 called Harsh, 18 Normal) and Mid-systolic timing 3 of 12. Soft murmurs are detected 71 to 78% of the time, but their shape is fully right only 34% of the time, against 64% for loud ones, because a soft murmur's shape barely rises above the background.

Some of these children may be mislabelled. All six main models are wrong on 5 of the 12 Mid-systolic, 19 of the 53 Blowing and 17 of the 72 Plateau children, and for children recorded twice the experts' labels agree only moderately (Cohen's κ 0.55 to 0.64). No subgroup by age, sex, campaign or recording quality stands out.


### Limitations and trade-offs

- **Sample size.** With 568 children and classes as small as 12, only differences of about 0.04 to 0.06 can be detected, and C-simple against M sits at that edge.
- **One dataset.** No other public dataset has these labels, so the four partitions are re-splits, not replication.
- **Labels.** One annotator labelled every murmur, so label quality caps the score.
- **Segmentation.** The cycle features need good heartbeat boundaries: the rule-based detector cost them 0.108 while M barely moved. The trained finder fixes this but must work on new equipment.
- **Calibration and simplicity.** Class weights push the mean P(Normal) to 0.64 against a true 0.80, so probabilities need recalibrating. We chose a simple, explainable model over flexible ones that lost at this sample size.

## Conclusion and future work

Cutting every heartbeat into phase-aligned bins and reading them with regularised linear models describes children's murmurs better than the published method (+0.188, and a detection AUC of 0.927 against 0.795) and matches a transformer network, and the trained finder makes it fully automatic. Its mistakes collect in soft murmurs and rare classes, partly from label noise, and a pre-registered search could not reliably beat it.

Next steps, in order:

1. **Change the decision step.** C-simple ranks types well (AUC 0.82 to 0.93) but recalls rare ones poorly (0.25 for Mid-systolic, 0.35 for Plateau, 0.30 for Blowing). Keep the features and models, and add a prior shift toward rare classes, a hard presence gate and a joint timing and shape choice. Test it on all four partitions with the rule fixed in advance, since the same setting also looked best on shuffled labels.
2. **Add the envelope descriptors and a TabICL model** for shape and timing, each tested against the step before.
3. **Collect more labelled children**, starting with the 344 partial-spot CirCor children and proper missing-spot handling.
4. **Get a second annotator** for the children every model gets wrong, and **test on a new hospital or stethoscope.**
