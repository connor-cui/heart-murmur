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

I put the raw recordings and labels through the following cleaning steps before any model used them:

- I kept only the 598 records with all four chest spots, so every child has the same four inputs.
- Some labels were "Unknown", and three classes (Crescendo, Late-systolic and Musical) had only one child each. One example is too few to learn from, so I removed those children from that task.
- I cleaned the sound of each recording in two steps. First, I removed everything below 20 Hz, which is mostly low rumble from the child moving and the stethoscope rubbing against skin. For this I used a high-pass filter, which lets high frequencies through and blocks low ones. I chose a 4th-order Butterworth filter because it cuts steeply below 20 Hz while barely changing anything above it, so the deepest heart sounds, at about 25 Hz, lose very little volume. A filter like this reads the recording one sample at a time and can only use the sound it has already passed, so it reacts a little late and its output comes out shifted later in time. The shift is also uneven: low sounds near 20 Hz are delayed more than high ones, so parts of a murmur would drift out of line with the heart sounds around them. To undo this, I ran the filter forward over the recording and then backward, from the end to the start. The backward pass shifts every sound by the same amount in the opposite direction, so the two shifts cancel and each sound lands back at its true moment. This matters because every feature is tied to an exact moment in the heartbeat. Filtering twice also makes the cut below 20 Hz stronger.
- Second, I scaled each recording so its loudest point is 1. Without this, a recording where the stethoscope was pressed harder would look louder even if the heart sounded the same.
- Last, I standardized every feature to an average of 0 and a spread of 1. The features come in different units, like loudness in decibels and timing in seconds, so some have much bigger numbers than others. My models are penalized for leaning too hard on any one feature, and without standardizing they would favor the features with bigger numbers for no real reason. After standardizing, each feature measures how far a child is above or below a typical child, so every feature competes on equal terms. I worked out the averages and spreads from the training children only. The test children stand in for new patients the model has never seen, so letting them shape these numbers would leak a hint about them into training.


## Methodology

- **Small CNN.** My first model was a small convolutional neural network (CNN) trained from scratch. Its input is a spectrogram of a 4-second clip: time runs left to right in 16 ms steps, pitch runs bottom to top in 64 bands from 25 to 2,000 Hz, and each cell holds how loud that pitch is at that moment. That makes 250 steps × 64 bands = 16,000 numbers per clip. The network has four convolution layers. Each layer is a set of filters (64, 64, 96 and then 128 of them), and each filter is a small pattern detector that slides along the clip, looks at 3 to 5 neighboring steps across all 64 bands at once, and lights up when it finds its pattern, like a burst of high pitch or a steady hum. Between layers the clip is shrunk to half as many steps, so each layer sees a longer stretch than the one before, and by the fourth layer one step covers 128 ms. At the end, the network keeps each filter's average and peak response and squeezes them into 64 numbers that summarize the clip. It does this at each chest spot separately: a long recording is cut into 4-second clips every 2 seconds, and their summaries are averaged into one set of 64 numbers for that spot. An attention layer then weighs the four spots and gives the final labels. It scored 0.564. It had to learn every pattern from only about 470 training children, and it never knew where in the heartbeat each sound fell, which is exactly what timing and shape depend on.
- **Random forest.** Next I switched to my heartbeat features (next section) and tried a random forest, which is a crowd of decision trees. Each tree asks a chain of yes-or-no questions about the features, like "is the energy in mid-systole above this level?", until it reaches an answer. Every tree grows on a random sample of children and features, so the trees differ, and the forest lets them all vote. It scored 0.99 or higher on the children it trained on but only 0.548 on test children. It overfit: with 3,340 features and only about 470 children, each tree finds questions that split the training children perfectly by chance, and those questions don't carry over to new children.
- **Final model: the best of several linear combinations.** I ran 13 model families on the same heartbeat features, most of them methods from class: decision trees, random forests, boosting, KNN, naive Bayes, linear and RBF SVMs, an MLP, L2 and L1 logistic regression, and three combinations that first shrink the features and then classify (PCA then logistic regression, PLS-DA then logistic regression, and PCA then LDA). The flexible ones overfit the same way the random forest did, scoring 0.86 to 1.0 on training children but only 0.47 to 0.57 on new ones. The linear ones held up, and on its own PCA then LDA scored the highest (0.635). So the final model keeps four linear options, L2 logistic regression, L1 logistic regression, PCA then LDA, and PLS-DA then logistic regression (all explained below), and lets nested cross-validation pick the best one for each task. The linear options still fit their training children better than new ones, but by far less: PCA then LDA scored 0.79 on training children and 0.635 on new ones, against 0.99 and 0.548 for the random forest. The final model's validation score also landed within 0.02 of its test score, so the settings it picked held up on children it had never seen. That means I choose using the training children only, by splitting them again and testing each option on the part it didn't train on (more under the splits below). The final model scored 0.644. The same classifiers run on features from a pretrained audio transformer scored 0.080 lower, so the gain came from the heartbeat features.
- **Automatic heartbeat finding: a rule-based detector, then a trained finder.** Everything above used heartbeat marks that experts drew by hand, showing where each S1, systole, S2 and diastole starts. A new patient doesn't come with those, so the model has to find the beats itself. My first try was a rule-based detector: a set of fixed rules I wrote, with nothing learned from data. It tracks how loud the low heart-sound pitches are over time, treats the loudest peaks as heart sounds, and labels each one S1 or S2 from the gaps around it, since systole is normally the shorter gap. That rule breaks when a child's heart beats fast, which is common in children, so it matched the experts' S1 only about 60% of the time and the score dropped to 0.536. So I trained a finder on the experts' marks instead. It cuts each recording into 20 ms steps, 50 per second, short enough that even a 0.1 s heart sound covers several steps. Logistic regression guesses which phase each step belongs to, and a Viterbi decoder then picks the most likely sequence of phases for the whole recording, forcing them into the right order (S1, systole, S2, diastole) and into realistic lengths. It matched the experts' S1 with an F1 of 0.894 (F1 is high only when the finder both catches the real S1s and avoids false ones), and the final model scored 0.647 on its beats, which makes it fully automatic.

### Feature engineering choices

The heartbeat features describe how loud each range of pitches is at each moment of a typical heartbeat, from S1 to the end of diastole. The settings below multiply out to 3,340 features per child. I picked each setting below based on how murmurs sound and on how few children I had to train on, about 470 per training set.


- **40 ms window, moved 5 ms at a time.** To see how pitch changes during a beat, I cut the sound into short overlapping windows and measured the pitches inside each one, which is called a short-time Fourier transform. A longer window measures pitch more precisely, and a shorter one pins down timing more precisely. A 40 ms window can tell apart pitches 25 Hz apart, fine enough for the narrowest band, and it's still much shorter than the S1 sound (about 0.1 s), so S1 doesn't blur into systole. Sliding the window forward only 5 ms at a time gives several measurements even inside S1.
- **8 frequency bands, narrow at the bottom.** The four low bands (25-80, 80-150, 150-250 and 250-400 Hz) are narrow because most murmur energy, and most of the difference between Low, Medium and High pitch, sits below 400 Hz. The four upper bands (400-600, 600-900, 900-1,400 and 1,400-2,000 Hz) are wider to keep the feature count down. The top band stops at 2,000 Hz, the highest frequency a recording sampled 4,000 times a second can hold.
- **26 time slices per beat: 3, 12, 3 and 8.** Systole gets the most slices (12) because the murmurs studied here happen in systole, and timing and shape need detail inside it. S1 and S2 are short, so 3 slices each is enough. Diastole gets 8 because it's only the quiet background the murmur is compared against. Each slice stretches with the heartbeat, so slice 6 of systole means mid-systole whether the heart is fast or slow. Every extra slice adds 128 numbers per child, so more slices would mean more noise for the same 470 children.
- **Median and spread over beats.** A recording holds many heartbeats, so I summarized them with the median, the typical beat, which ignores the odd noisy one, and the interquartile range, the spread of the middle half of the beats, which shows how much they vary. I did this for two loudness views: against the recording's loudest point, and against that beat's own S1 and S2, which is how a doctor judges a murmur. Multiplying it out, each recording gets 2 loudness views × 8 bands × 26 slices × 2 summaries = 832 numbers, plus three for the whole recording (beat count, median beat length and systole's share of the beat), for 835. Each child has four recordings, one per chest spot, and putting them side by side gives 4 × 835 = 3,340 features per child.

### Algorithms and hyperparameter tuning

With 3,340 features and only about 470 training children, a flexible model memorizes the training children instead of learning patterns that carry over to new ones, which is called overfitting. So every option in the final model is linear, meaning it adds up weighted features, and strongly regularized, meaning it's penalized for leaning hard on any one feature. The four options have 17 settings in total:


- **L2 logistic regression, C from 0.0003 to 0.1.** Logistic regression gives each feature a weight, adds them up, and turns the total into a probability for each class. The L2 penalty pulls every weight toward zero, and C sets how hard: a smaller C pulls harder, which 3,340 features need.
- **L1 logistic regression, C from 0.01 to 0.3.** The L1 penalty sets most weights to exactly zero, so the model keeps only a few features. That suits murmurs that show up in only a few slices. Its C values are larger than for L2 because a very small C would make L1 remove every feature.
- **PLS-DA then logistic regression, 2 to 16 components.** Partial least squares builds a few new features, called components, each a weighted mix of the originals chosen to line up as closely as possible with the labels. Logistic regression then classifies using only those. This fits the data because neighboring slices largely repeat each other, so a handful of components carry most of the signal. With at most 4 classes per task only a few are needed, and 16 leaves room for more complex patterns.
- **PCA then LDA, 16 to 64 components.** PCA compresses the 3,340 features into a smaller set of components that keep most of the variation, without looking at the labels. LDA then finds the directions that best separate the classes, assuming every class shares one spread (a single covariance matrix). That shared spread becomes unstable to estimate with too many dimensions for 470 children, so 64 components is the ceiling. Fewer than 16 throws away signal.

I told both kinds of model to treat every class as equally important (balanced class weights for logistic regression, equal class priors for LDA), so a rare class counts as much as Normal. To pick a setting, I score each one by macro recall (the share of each class the model gets right, averaged over the classes) on the validation folds described below, separately for each task and outer fold. Ties go to the more regularized setting, and the winner is retrained on all the training children and then predicts the test children once.

### Train, validation and test splits

To test the model fairly, I cut the children into 5 equal groups called folds. Each fold takes one turn as the test set while the model trains on the other four, so every child is tested exactly once, by a model that never saw them. I split by child, so a child's four recordings, and both visits of a child recorded twice, always land in the same fold; otherwise the model could recognize a child it had already heard. I made the folds with StratifiedGroupKFold, a scikit-learn tool that keeps each child together and gives every fold a similar mix of classes. I chose 5 folds because each test fold then has about 120 records, enough to hold 2 or 3 of the rare Mid-systolic children; with more folds, some test folds would have none. To choose settings without peeking at the test fold, I split the four training folds again into 4 smaller inner folds. Each setting trains on three of them and is checked on the fourth, the validation fold. This split inside a split is what nested cross-validation means. Table 2 shows the numbers for the main partition, my main set of folds.

*Table 2.* How the records were split in the main partition. Each fold is the test set once; the other four folds are the training data, which is split again into four parts for validation.

| Test fold | Training records (children) | Inner training / validation records | Test records (children) | Test records with a murmur | Mid / Plateau / Blowing in test |
|---|---|---|---|---|---|
| 1 | 478 (455) | 358-359 / 119-120 | 120 (113) | 24 | 3 / 15 / 9 |
| 2 | 479 (456) | 358-361 / 118-121 | 119 (112) | 22 | 2 / 14 / 11 |
| 3 | 478 (452) | 358-359 / 119-120 | 120 (116) | 24 | 2 / 15 / 10 |
| 4 | 478 (455) | 357-360 / 118-121 | 120 (113) | 25 | 2 / 16 / 13 |
| 5 | 479 (454) | 358-360 / 119-121 | 119 (114) | 23 | 3 / 12 / 10 |

Three checks show there's no leakage, meaning nothing about the test children slipped into training. A unit test, a small automatic check in my code, confirms that no child appears in two folds. Scrambling the test children's labels leaves the predictions unchanged, so the model choices never see them. When I shuffled the labels so there was nothing real to learn, the final model scored 0.268 and 0.281, right at the 0.271 that random guessing gets. I also repeated the whole design on four different fold splits of the same children, so no result depends on one lucky split. The confidence intervals come from resampling the children 2,000 times and seeing how much the score moves.

### Results

Table 3 and Figures 1 to 3 compare both versions of the final model with two reference models. The published baseline (B0-cw) is my re-implementation of the most recent published method for these labels: MFCC sound features, a random forest or XGBoost for each chest spot, and balanced class weights. The transformer network (M) builds on a frozen Audio Spectrogram Transformer pretrained on general audio, with an attention layer that weighs the four chest spots. The main score is macro recall averaged over timing, shape, pitch and quality, and the other macro scores are averaged over the same four tasks. Murmur detection AUC measures how well the model ranks children with a murmur above those without.

*Table 3.* How each model performed on the main partition, averaged over timing, shape, pitch and quality, with the 95% interval for the main score. Higher is better in every column.

| Model | Main score [95% CI] | Macro F1 | Accuracy | Matthews corr. | Cohen's κ | Macro ROC AUC | Murmur detection AUC |
|---|---|---|---|---|---|---|---|
| Published baseline (B0-cw) | 0.456 [0.426, 0.484] | 0.417 | 0.783 | 0.365 | 0.362 | 0.797 | 0.795 |
| Transformer network (M) | 0.590 [0.549, 0.635] | 0.557 | 0.827 | 0.516 | 0.513 | 0.868 | 0.902 |
| Final model, expert marks | 0.644 [0.606, 0.683] | 0.606 | 0.826 | 0.553 | 0.544 | 0.861 | 0.927 |
| Final model, automatic finder | 0.647 [0.606, 0.688] | 0.627 | 0.838 | 0.568 | 0.562 | 0.885 | 0.929 |

The final model beats the baseline by +0.188 [+0.147, +0.229] and is ahead on every task. Against the transformer network it leads by +0.054 [+0.004, +0.103] on the main partition, but by only +0.044 and +0.039 on two other splits, where the intervals include zero. So the final model is at least as good as the transformer, but I can't claim it's better. The automatic version scores the highest on every measure in Figure 2, with a macro F1 of 0.627, a Matthews correlation of 0.568 and a murmur detection AUC of 0.929.

![](../../../final_project/figures/report_scores.png)

*Figure 1.* How well each model describes murmurs. Left: one overall score per model, where higher is better, the dashed line is what random guessing would score, and the black whiskers show the range the score would likely fall in with a different sample of children. Right: the same score for each murmur property.

![](../../../final_project/figures/report_metrics.png)

*Figure 2.* Seven standard ways of grading a classifier, averaged over the four main tasks. Each is 1.0 for a perfect model. The automatic version of the final model (blue) is highest on every one, and the published method (gray) is lowest.

![](../../../final_project/figures/fig4_roc.png)

*Figure 3.* ROC curves show how well a model ranks children from most to least likely to have a murmur. A curve hugging the top-left corner is better; the area under it (AUC) is 1.0 for a perfect model and 0.5 for guessing. Left: murmur or no murmur. Middle: the final model's three pitch classes. Right: average AUC for each task.

Figure 4 shows how the score changes from one group of test children to the next. For the learning curve (Figure 5), I retrained the chosen setting on 25% to 100% of each training set. The test score rises from 0.545 to 0.635 and is still climbing at full size (+0.022 from 75% to 100%), while the training score of 0.855 leaves a gap of 0.22. So the model is held back more by how much data it has than by its design. I ran this curve on the 13-family model, the final model's parent. The feature map (Figure 6) shows where the models listen: systole is 46% of the time slices but carries 68% of the weight for timing and 51 to 56% for the other tasks.

![](../../../final_project/figures/report_folds.png)

*Figure 4.* Left: the overall score on each of the five groups of test children. Right: the whole experiment repeated on four different ways of splitting the same 568 children. Scores move by several points from one group to the next, which the analysis explains.

![](../../../final_project/figures/fig5_learning_curve.png)

*Figure 5.* What happens when the model learns from fewer children. The orange line is the score on children it trained on, the blue line on children it never saw. The blue line is still rising at full size, so more children should help.

![](../../../final_project/figures/fig6_feature_importance.png)

*Figure 6.* Where in the heartbeat the model listens. Each panel is one task; time runs across the heartbeat from left to right and pitch from bottom to top. Darker cells carry more weight, and most of the weight sits in systole, where these murmurs happen.


## Analysis and discussion

### Three results worth explaining

**Grading and High pitch scored even higher than expected.** I expected these to be the easiest tasks, since loud and high-pitched murmurs stand out, but they scored even higher: 0.81 for grading against 0.59 for timing, and High pitch found 87% of the time (AUC 0.994). Part of the reason is the feature layout. The code places the four spots side by side in one row per child, so a murmur heard at all four spots lights up all four blocks. All 46 loud murmurs in the data are heard at all four spots, and 30 of the 31 High-pitch murmurs are loud, so part of each score measures how widely a murmur spreads, not how loud or how high it is. That's why I kept grading out of the main score. Among murmurs heard at all four spots, the final model still separates Soft from Loud at 0.807, so spread explains only part of the grading score.

**The automatic heartbeat finder matched the experts.** I expected it to come close to the experts' marks, and it scored slightly higher, 0.647 against 0.644, a difference of +0.003 [−0.030, +0.038] that is within noise. It did better on timing and quality and worse on shape. The reason is in the code: the finder's Viterbi decoder forces every beat into realistic lengths, while some expert-marked beats fail the length check and get dropped. So the two versions learn from different beats, and with classes of only 12 to 72 children, a few children decide each task.

**Scores jump between test groups and between splits.** The automatic version scored 0.555 on test fold 2 but 0.706 on fold 5, and across four splits of the same children it ranged from 0.636 to 0.673. Table 2 shows why: each test fold holds only 2 or 3 Mid-systolic children. In a fold with two, getting one more right raises Mid recall by 0.5, timing's macro recall by 0.125 and the main score by about 0.03. The fold seed in StratifiedGroupKFold decides where these few children land, which makes single-fold scores jumpy, so I pool results over all folds and check them on four splits.

### Misclassifications

The model usually finds the murmur but then names the wrong type. Among the murmur children it got wrong, 18 were called Normal and 34 were given the wrong timing; for shape the split was 16 against 48. Figure 7 shows which classes are hardest. Plateau shape is right 25 times out of 72 (18 misses called Decrescendo, 17 Diamond), Blowing quality 16 of 53 (19 called Harsh, 18 Normal) and Mid-systolic timing 3 of 12, with 6 called Holosystolic. Soft murmurs are detected 71 to 78% of the time, but their shape is fully right only 34% of the time, against 64% for loud ones, because a soft murmur's shape barely rises above the background noise.

Some of these children may be mislabeled. All six main models get 5 of the 12 Mid-systolic, 19 of the 53 Blowing and 17 of the 72 Plateau children wrong. For children recorded twice, the experts' two labels agree only moderately (Cohen's κ 0.55 to 0.64), so part of the remaining error is label noise that no model can remove.

![](../../../final_project/figures/report_class_recall.png)

*Figure 7.* The share of children in each murmur class that each model labelled correctly. The final model finds most classes far more often than the published method, which almost never finds Early, Mid or Low murmurs. Mid-systolic timing, Plateau shape and Blowing quality remain hard for both.

### Limitations and trade-offs


- CirCor is the only public dataset with timing, shape, pitch and quality labels, and it has 568 usable children, with only 12 Mid-systolic cases. Other heart-sound datasets, like PhysioNet 2016, are mostly adults and lack these labels. Adding any of them would mean cleaning them first: converting sampling rates, filtering noise, finding heartbeats without expert marks and matching label definitions.
- One annotator labeled every murmur, and labels from a child's two visits agree only moderately, so label quality puts a ceiling on the score.
- I chose a simple model on purpose. At this sample size every flexible method lost to regularized linear models, and a linear model is one I can explain. With far more data, a flexible model might win.


## Conclusion and future work

Looking back, the features mattered more than the model. Cutting each heartbeat into phase-aligned slices let simple linear models clearly beat the published method (+0.188 on the main score, and a murmur detection AUC of 0.929 against 0.795) and match a pretrained transformer, while 13 model families gave nothing that 4 didn't. I also learned to distrust my own best result. A search over 110 configurations looked better than it was, until nested cross-validation and a shuffled-label run showed that picking the best one afterward adds about 0.044 by luck. Data also sets the ceiling: the model's mistakes collect in rare classes and soft murmurs, and part of them is label noise.

If I continued the project, I would:


1. **Collect more labeled data**, especially for rare classes like Mid-systolic, Plateau and Blowing murmurs. The first place to look is the 344 CirCor children recorded at fewer than four spots, once they're cleaned and their missing spots are handled properly.
2. **Refine the weakest parts of the model.** The model ranks murmur types well (AUC 0.82 to 0.93) but names rare ones poorly (recall 0.25 for Mid-systolic, 0.35 for Plateau, 0.30 for Blowing), so the final decision step is the first thing I'd fix.
3. **Test on a new hospital or stethoscope**, after cleaning that data the same way, to check that the heartbeat finder and the features carry over.
