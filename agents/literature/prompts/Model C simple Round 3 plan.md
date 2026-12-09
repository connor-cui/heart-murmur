# Describing Children's Heart Murmurs with Multi-Task Classification

*CS4320 final project report · CirCor DigiScope heart-sound data · December 2026*


## Problem statement and motivation

A heart murmur is the sound of blood flowing turbulently through the heart. Most murmurs in children are harmless, but some are the first sign of a structural heart defect. When a doctor hears one, they describe it: when it happens in the heartbeat, the shape of its loudness, how high it sounds, what it sounds like and how loud it is. That description decides whether the child is sent for an echocardiogram. Where no pediatric cardiologist is available, a tool that gives the same description from a stethoscope recording could help a general clinician decide who needs a referral. Most published machine-learning work on children's heart sounds only asks whether a murmur is present, so describing the murmur is the gap this project works on.

**Objective.** The model's job is to describe a child's heart murmur the way a doctor would. It takes in four stethoscope recordings per child, one from each chest spot, and outputs five labels, each a multi-class classification. Every label also has the class Normal, meaning no murmur. The first label is timing, which says when the murmur happens during systole, the part of the heartbeat when the heart squeezes, between the first heart sound (S1, the "lub") and the second (S2, the "dub"). An Early-systolic murmur starts right at S1 and fades out before the middle of systole. A Mid-systolic murmur starts a moment after S1 and stops before S2. A Holosystolic murmur lasts the whole of systole, from S1 all the way to S2. The second label is shape, which says how the murmur's loudness changes: a Decrescendo murmur starts loud and fades, a Diamond murmur grows louder and then fades, and a Plateau murmur keeps the same loudness throughout. The third label is pitch, how high or low the murmur sounds. A Low-pitched murmur is a deep rumble, a High-pitched one is a thin, whistling sound, and Medium falls in between. A higher pitch usually means blood is being forced through a small opening at high pressure. The fourth label is quality, the murmur's texture: a Blowing murmur sounds soft and breathy, like air blown gently through a tube, while a Harsh murmur sounds rough and grating. The fifth label is grading, how loud the murmur is on the six-step scale doctors use (the Levine scale). Soft covers grades 1 and 2, which are faint and need careful listening, and Loud covers grade 3, which is easy to hear as soon as the stethoscope touches the chest. The data has no murmurs above grade 3.


## Dataset

The data is the CirCor DigiScope Phonocardiogram Dataset v1.0.3 from PhysioNet (Oliveira et al., 2022), the public training set of the 2022 PhysioNet Challenge. It holds 942 patient records and 3,163 recordings from two screening campaigns in Brazil in 2014 and 2015. Recordings were made at four chest spots (aortic, pulmonary, tricuspid and mitral), sampled 4,000 times a second, and last 5 to 65 seconds. Each one comes with a file in which experts marked every S1 sound, systole, S2 sound and diastole. The only model input is the audio. Age, sex, height and weight are used only to check errors by subgroup, and CirCor's Outcome field is left out because it is a clinical judgement, not a murmur label. Table 1 shows the five targets.

*Table 1.* The five tasks and how many records fall in each class. Normal means no murmur.

| Task | Normal | Murmur classes (records) |
|---|---|---|
| Timing | 465 | Early 41, Mid 12, Holo 65 |
| Shape | 465 | Decrescendo 24, Diamond 22, Plateau 72 |
| Pitch | 465 | Low 55, Medium 33, High 31 |
| Quality | 465 | Blowing 53, Harsh 65 |
| Grading | 465 | Soft 73, Loud 46 |

### Preprocessing and cleaning

I put the raw recordings and labels through five cleaning steps before any model used them:


- I first checked that every file had downloaded intact. PhysioNet publishes a SHA-256 fingerprint for each file, a long code calculated from the file's contents, and changing even one byte changes the fingerprint completely. I calculated the fingerprint of all 10,434 files I downloaded and compared each one with the official list. All of them matched, so no file was corrupted or cut short.
- I kept only the 598 records with all four chest spots, so every child has the same four inputs. They belong to 568 children, because 30 children were recorded in both campaigns.
- Some labels were "Unknown", and three classes (Crescendo, Late-systolic and Musical) had only one child each, too few to learn from. I dropped those children from that one task and kept them in the others. I never counted an unknown label as Normal, because that would teach the model that a murmur nobody could describe is no murmur at all.
- I cleaned the sound of each recording in two steps. First, I removed everything below 20 Hz, the low rumble from the child moving and the stethoscope rubbing against skin. For this I used a high-pass filter, which lets high frequencies through and blocks low ones. I chose a 4th-order Butterworth filter because it cuts steeply below 20 Hz and barely changes anything above it, so the deepest heart sounds, at about 25 Hz, come through almost untouched. I ran the filter forward over the recording and then backward. A filter normally delays the sound slightly, and the backward pass cancels that delay, which matters because every feature is tied to an exact moment in the heartbeat. Second, I scaled each recording so its loudest point is 1, which removes differences in how hard the stethoscope was pressed. After cleaning, I kept only heartbeats whose systole lasted 0.05 to 0.6 s and whose diastole lasted 0.05 to 1.6 s, which throws out beats where the experts' marks were placed wrongly. When a spot was recorded twice, I averaged the two recordings' features.
- Last, I rescaled every feature so it has an average of 0 and a spread of 1. The features come on very different scales, and the regularised models I used would otherwise treat a feature with big numbers as more important just because its numbers are big. I calculated each average and spread from the training children only and then applied those same numbers to the test children, treating them like new patients I had never seen. That way nothing about the test children leaks into training.


## Methodology and results

### Models, in the order they were built

Each model below answered a question raised by the one before it.

**Published baseline (B0-cw).** I first re-implemented the most recent published method for these labels: MFCC sound features from a 3-second window, a random forest or XGBoost per chest spot, and "most severe spot wins". Because 80% of children are Normal, I added balanced class weights (B0-cw) so rare classes count. It scored 0.456, which became the bar to beat.

**Transformer network (M).** Next I tried features learned from a large collection of general audio: frozen Audio Spectrogram Transformer embeddings, an attention layer that weighs the four spots, and one output per task. It reached 0.590. Its weakness was that these embeddings carry no idea of where in the heartbeat a sound happens, and timing and shape are defined exactly by that.

**Heartbeat-cycle features with 13 model families.** So I built features that follow the heartbeat (next section) and let nested cross-validation choose among 13 model families. It scored 0.635. Putting the same classifiers on the transformer embeddings scored 0.080 lower, so the gain came from the features. Trees, random forests, boosting, KNN, naive Bayes, an RBF SVM and an MLP scored close to 1.0 on training data but only 0.5 to 0.6 on validation, and were almost never chosen.

**Final model.** I kept only the four strongly regularised linear families. The final model scored 0.644, level with the 13-family model (+0.009), with a menu small enough that every method in it can be explained.

**Automatic heartbeat finding.** The final model still needed the experts' heartbeat marks, which a new patient does not come with. A rule-based detector matched the experts' S1 only about 60% of the time and dropped the score to 0.536. A trained finder (logistic regression on 20 ms steps, then a Viterbi decoder that keeps the S1, systole, S2, diastole order) matched S1 with an F1 of 0.894, and the final model scored 0.647 on its beats. This is the final, fully automatic model.

**Later attempts.** Shifting the Normal decision, adding 344 children recorded at fewer than four spots, a pre-registered search over 110 configurations, and models trained only on murmur children all failed to beat the final model reliably. Each changed the score by less than the smallest difference this design can detect (about 0.04 to 0.06).

### Feature engineering choices

Each setting below follows from how murmurs sound and from the small number of children (about 470 per training set):


- **20 Hz high-pass filter.** Low enough to keep the deepest heart-sound energy at about 25 Hz, high enough to remove body movement and stethoscope handling. No upper cut-off, so everything up to 2,000 Hz, the most a 4,000-per-second recording can hold, is kept.
- **40 ms window, moved 5 ms at a time.** A 40 ms window separates frequencies 25 Hz apart, fine enough for the narrowest band. A longer window would blur the short S1 sound (about 0.1 s) into systole. The small 5 ms step gives several measurements even inside S1.
- **8 frequency bands, narrow at the bottom.** 25-80, 80-150, 150-250 and 250-400 Hz are narrow because most murmur energy and the Low, Medium and High pitch differences sit below 400 Hz. 400-600, 600-900, 900-1,400 and 1,400-2,000 Hz are wider to keep the feature count down. A 9-band and an 11-band layout were tested later and never chosen.
- **26 time slices per beat: 3, 12, 3 and 8.** Systole gets the most slices (12) because the murmurs studied here happen in systole, and timing and shape need detail inside it. S1 and S2 are short, so 3 slices each is enough. Diastole gets 8 because it is only the quiet background the murmur is compared with. Each slice stretches with the heartbeat, so slice 6 of systole means mid-systole at any heart rate. Every extra slice adds 128 numbers per child, so more slices would mean more noise for the same 470 children.
- **Two loudness views.** Loudness relative to the recording's peak, and relative to that beat's own S1 and S2, which is how a doctor judges a murmur against the heart sounds.
- **Median and spread over beats.** The median beat ignores one noisy beat (crying, movement), and the interquartile range records how much beats vary. With three beat statistics this gives 835 numbers per recording, and the four spots side by side give 3,340 per child, so the model can weigh each spot separately.

### Algorithms and hyperparameter tuning

With 3,340 features and about 470 training children, a flexible model memorises the training data, so every model in the menu is linear and strongly regularised. The menu has four families and 17 settings:


- **L2 logistic regression, C from 0.0003 to 0.1.** Small values of C mean a strong penalty on large weights, which this many features need. Extending the range ten times smaller helped on only 1 of 5 tasks, so the range was kept.
- **L1 logistic regression, C from 0.01 to 0.3.** Larger than for L2, because L1 sets weights to exactly zero and very small values would remove every feature. It suits murmurs that show up in only a few slices.
- **PLS-DA then logistic regression, 2 to 16 components.** Neighbouring slices repeat each other, so a few directions lined up with the labels carry most of the signal. With at most 4 classes per task few are needed, and 16 leaves room for more complex patterns.
- **PCA then LDA, 16 to 64 components.** LDA estimates one shared spread for every class, which becomes unstable with too many dimensions for 470 children, so 64 is the ceiling. Fewer than 16 throws away signal.

Logistic regression uses balanced class weights and LDA uses equal class priors, so rare classes count as much as Normal. For each task and outer fold, every setting is scored by macro recall on the pooled inner-fold predictions; ties go to the more regularised setting, and the winner is retrained on all training children and predicts the test fold once.

### Train, validation and test splits

Every split is made by child, so a child's four recordings, and both visits of a twice-recorded child, always stay in the same fold. The 598 records were divided into 5 outer folds with StratifiedGroupKFold, which keeps every class in every test fold. Five folds give about 120 test records each, which still holds 2 or 3 Mid-systolic children; more folds would leave some test folds with none. Inside each training set, 4 inner folds act as the validation sets: every setting is trained on three of them and checked on the fourth, and test children are never seen during any choice. Table 2 shows the breakdown for the main partition.

*Table 2.* How the records were split in the main partition. Each fold is the test set once; the other four folds are the training data, which is split again into four parts for validation.

| Test fold | Training records (children) | Inner training / validation records | Test records (children) | Test records with a murmur | Mid / Plateau / Blowing in test |
|---|---|---|---|---|---|
| 1 | 478 (455) | 358-359 / 119-120 | 120 (113) | 24 | 3 / 15 / 9 |
| 2 | 479 (456) | 358-361 / 118-121 | 119 (112) | 22 | 2 / 14 / 11 |
| 3 | 478 (452) | 358-359 / 119-120 | 120 (116) | 24 | 2 / 15 / 10 |
| 4 | 478 (455) | 357-360 / 118-121 | 120 (113) | 25 | 2 / 16 / 13 |
| 5 | 479 (454) | 358-360 / 119-121 | 119 (114) | 23 | 3 / 12 / 10 |

Three checks show no leakage. A unit test confirms that no child appears in two folds. Scrambling the test labels leaves the predictions unchanged, so model selection never sees them. On shuffled labels the final model scored 0.268 and 0.281, at the chance level of 0.271. The whole design was also repeated on four different fold splits of the same children to check that no result depends on one lucky split. Confidence intervals come from 2,000 resamples of children.

### Results

Table 3 and Figures 1 to 3 compare the published baseline, the transformer network and both versions of the final model. Macro scores are averaged over timing, shape, pitch and quality; murmur detection AUC measures how well the model ranks children with a murmur above those without.

*Table 3.* How each model performed on the main partition, averaged over timing, shape, pitch and quality, with the 95% interval for the main score. Higher is better in every column.

| Model | Main score [95% CI] | Macro F1 | Accuracy | Matthews corr. | Cohen's κ | Macro ROC AUC | Murmur detection AUC |
|---|---|---|---|---|---|---|---|
| Published baseline (B0-cw) | 0.456 [0.426, 0.484] | 0.417 | 0.783 | 0.365 | 0.362 | 0.797 | 0.795 |
| Transformer network (M) | 0.590 [0.549, 0.635] | 0.557 | 0.827 | 0.516 | 0.513 | 0.868 | 0.902 |
| Final model, expert marks | 0.644 [0.606, 0.683] | 0.606 | 0.826 | 0.553 | 0.544 | 0.861 | 0.927 |
| Final model, automatic finder | 0.647 [0.606, 0.688] | 0.627 | 0.838 | 0.568 | 0.562 | 0.885 | 0.929 |

The final model beats the baseline by +0.188 [+0.147, +0.229] and is ahead on every task. Against the transformer network it is +0.054 [+0.004, +0.103] on the main partition, but only +0.044 and +0.039 on two other splits, where the intervals include zero, so the final model is at least as good as the transformer but not proven better. The automatic version scores the highest on every measure in Figure 2, with a macro F1 of 0.627, a Matthews correlation of 0.568 and a murmur detection AUC of 0.929.

![](../../../final_project/figures/report_scores.png)

*Figure 1.* How well each model describes murmurs. Left: one overall score per model, where higher is better, the dashed line is what random guessing would score, and the black whiskers show the range the score would likely fall in with a different sample of children. Right: the same score for each murmur property.

![](../../../final_project/figures/report_metrics.png)

*Figure 2.* Seven standard ways of grading a classifier, averaged over the four main tasks. Each is 1.0 for a perfect model. The automatic version of the final model (blue) is highest on every one, and the published method (gray) is lowest.

![](../../../final_project/figures/fig4_roc.png)

*Figure 3.* ROC curves show how well a model ranks children from most to least likely to have a murmur. A curve hugging the top-left corner is better; the area under it (AUC) is 1.0 for a perfect model and 0.5 for guessing. Left: murmur or no murmur. Middle: the final model's three pitch classes. Right: average AUC for each task.

Figure 4 shows how the score changes from one group of test children to the next. The learning curve (Figure 5) retrains the chosen setting on 25% to 100% of each training set. The test score rises from 0.545 to 0.635 and is still climbing at full size (+0.022 from 75% to 100%), while the training score of 0.855 leaves a gap of 0.22, so the model is limited by how much data it has more than by its design. This curve was run on the 13-family model, the final model's parent. The feature map (Figure 6) shows where the models listen: systole is 46% of the time slices but carries 68% of the weight for timing and 51 to 56% for the other tasks.

![](../../../final_project/figures/report_folds.png)

*Figure 4.* Left: the overall score on each of the five groups of test children. Right: the whole experiment repeated on four different ways of splitting the same 568 children. Scores move by several points from one group to the next, which the analysis explains.

![](../../../final_project/figures/fig5_learning_curve.png)

*Figure 5.* What happens when the model learns from fewer children. The orange line is the score on children it trained on, the blue line on children it never saw. The blue line is still rising at full size, so more children should help.

![](../../../final_project/figures/fig6_feature_importance.png)

*Figure 6.* Where in the heartbeat the model listens. Each panel is one task; time runs across the heartbeat from left to right and pitch from bottom to top. Darker cells carry more weight, and most of the weight sits in systole, where these murmurs happen.


## Analysis and discussion

### Three results worth explaining

**Grading and High pitch scored even higher than expected.** I expected these to be the easiest tasks, since loud and high-pitched murmurs stand out, but they scored even higher: grading 0.81 against 0.59 for timing, and High pitch found 87% of the time (AUC 0.994). Part of the cause is the feature layout: the code places the four spots side by side in one row per child, so a murmur heard at all four spots lights up all four blocks. All 46 loud murmurs in the data are heard at all four spots, and 30 of the 31 High-pitch murmurs are loud. Part of each score therefore measures how widely a murmur spreads, not how loud or how high it is. The published baseline shows the same effect (High pitch found 94% of the time). This is why grading is kept out of the main score. The final model still separates Soft from Loud at 0.807 among murmurs heard at all four spots, so spread explains only part of the grading score.

**The automatic heartbeat finder matched the experts.** I expected the trained finder to come close to the experts' marks, and it scored slightly higher: 0.647 against 0.644. It did better on timing (0.625 against 0.588) and quality (0.676 against 0.621) and worse on shape (0.578 against 0.630). The overall difference, +0.003 [−0.030, +0.038], is within noise. Two parts of the code explain the per-task swings. The finder's Viterbi decoder forces every beat into realistic lengths, so its beats are regular, while some expert-marked beats fail the length check and are dropped. Different beats give different features, so nested cross-validation picks different settings in some folds, and with classes of 12 to 72 children a few children decide each task.

**Scores jump between test groups and between splits.** The automatic version scored 0.555 on test fold 2 but 0.706 on fold 5, and on four splits of the same children it ranged from 0.636 to 0.673, while the larger search went from +0.050 ahead to −0.013 behind. Table 2 shows why: each test fold holds only 2 or 3 Mid-systolic children. In a fold with two, getting one more right raises Mid recall by 0.5, timing's macro recall by 0.125 and the main score by about 0.03. The fold seed in StratifiedGroupKFold decides where these few children land, so small classes make single-fold scores jumpy. This is why results are pooled over all folds and checked on four splits.

### Misclassifications

The model usually finds the murmur and then names the wrong type. Among murmur children it got wrong, 18 were called Normal and 34 got the wrong timing; for shape the split was 16 against 48. Figure 7 shows which classes are hardest. Plateau shape is right 25 times out of 72 (18 misses called Decrescendo, 17 Diamond), Blowing quality 16 of 53 (19 called Harsh, 18 Normal) and Mid-systolic timing 3 of 12, with 6 called Holosystolic. Soft murmurs are detected 71 to 78% of the time, but their shape is fully right only 34% of the time, against 64% for loud ones, because a soft murmur's shape barely rises above the background noise.

Some of these children may be mislabelled. All six main models are wrong on 5 of the 12 Mid-systolic, 19 of the 53 Blowing and 17 of the 72 Plateau children. For children recorded twice, the experts' two labels agree only moderately (Cohen's κ 0.55 to 0.64), so part of the remaining error is label noise that no model can remove. No subgroup by age, sex, campaign or recording quality stands out.

![](../../../final_project/figures/report_class_recall.png)

*Figure 7.* The share of children in each murmur class that each model labelled correctly. The final model finds most classes far more often than the published method, which almost never finds Early, Mid or Low murmurs. Mid-systolic timing, Plateau shape and Blowing quality remain hard for both.

### Limitations and trade-offs


- CirCor is the only public dataset with timing, shape, pitch and quality labels, and it has 568 usable children, with only 12 Mid-systolic cases. Other heart-sound datasets, such as PhysioNet 2016, are mostly adults and lack these labels. Using any of them would mean cleaning them first: converting sampling rates, filtering noise, finding heartbeats without expert marks and matching label definitions.
- One annotator labelled every murmur, and agreement between visits is only moderate, so label quality caps the score.
- The cycle features need good heartbeat boundaries. With the rule-based detector they lost 0.108, while the transformer network barely moved. The trained finder fixes this, but it is one more part that must work on new equipment.
- The balanced class weights in the code push the average predicted chance of Normal to 0.64 when the true rate is 0.80, so the probabilities would need recalibrating before anyone read them as real chances.
- Every flexible method lost to regularised linear models at this sample size. I chose the simple, explainable model on purpose, knowing a flexible one might win with far more data.


## Conclusion and future work

Looking back, the features mattered more than the model. Cutting each heartbeat into phase-aligned slices let simple linear models beat both the published method (+0.188 on the main score, and a murmur detection AUC of 0.929 against 0.795) and a pretrained transformer, while 13 model families gave nothing that 4 did not. I also learned to distrust my own best result: a search over 110 configurations looked better than it was until nested cross-validation and a shuffled-label run showed that picking the best one afterwards adds about 0.044 by luck. Data also sets the ceiling. The model's mistakes collect in rare classes and soft murmurs, and part of them is label noise.

If I continued the project, I would:


1. **Collect more labelled data**, especially rare classes such as Mid-systolic, Plateau and Blowing murmurs, starting with the 344 CirCor children recorded at fewer than four spots, cleaned and with missing spots handled properly.
2. **Refine the weakest parts of the model.** The model ranks murmur types well (AUC 0.82 to 0.93) but names rare ones poorly (0.25 for Mid-systolic, 0.35 for Plateau, 0.30 for Blowing), so the final decision step is the first target. Soft murmurs and the 70 Normal children called Low pitch come next.
3. **Test on a new hospital or stethoscope**, after cleaning that data the same way, to check that the heartbeat finder and the features carry over.
