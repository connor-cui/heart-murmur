# Describing Children's Heart Murmurs with Multi-Task Classification

*CS4320 final project report · CirCor DigiScope heart-sound data · December 2026*


## Problem statement and motivation

A heart murmur is the sound of blood flowing turbulently through the heart. Most murmurs in children are harmless, but some are the first sign of a heart defect. When a doctor hears one, they describe it: when it happens in the heartbeat, the location of the sound, the pitch, and how loud it is. That description decides whether the child is sent for an echocardiogram, which is a painless imaging test that uses sound waves to produce a model of your beating heart. However, some of these characterizations are subjective, and training a pediatric cardiologists to characterize these features takes years of practice. A tool that gives an objective description similar to that of doctors could help a general clinician quickly decide who needs further examination, saving money and time. Most published machine-learning work on children's heart sounds only asks whether a murmur is present, so describing the murmur itself is the gap this project targets.

**Objective.** The model's job is to describe a child's heart murmur the way a doctor would. It takes in four stethoscope recordings per child, one from each chest spot, and outputs five labels, each a multi-class classification. Every label also has the class Normal, meaning no murmur. The first label is timing, which says when the murmur happens during systole, the part of the heartbeat when the heart squeezes, between the first heart sound (S1, the "lub" sound of the heartbeat) and the second (S2, the "dub" sound of the heartbeat). An Early-systolic murmur starts right at S1 and fades out before the middle of systole. A Mid-systolic murmur starts a moment after S1 and stops before S2. A Holosystolic murmur lasts the whole of systole, from S1 all the way to S2. The second label is shape, which says how the murmur's loudness changes: a Decrescendo murmur starts loud and fades, a Diamond murmur grows louder and then fades, and a Plateau murmur keeps the same loudness throughout. The third label is pitch, how high or low the murmur sounds. A higher pitch usually means blood is being forced through a small opening at high pressure. The fourth label is quality, the murmur's texture. While a Blowing murmur sounds soft and breathy, like air blown gently through a tube, a Harsh murmur sounds rough. The fifth label is grading, which is how loud the murmur is on the six-step scale doctors use, namely the Levine scale. Soft covers grades 1 and 2, which are faint and need careful listening, and Loud covers grade 3, which is easy to hear. The data has no murmurs above grade 3.


## Dataset

The data is from the CirCor DigiScope Phonocardiogram Dataset v1.0.3 from PhysioNet (Oliveira et al., 2022). It holds 942 patient records and 3,163 recordings from two screening campaigns in Brazil in 2014 and 2015. Recordings were made at four chest spots (aortic, pulmonary, tricuspid and mitral), sampled 4,000 times a second, and each recording lasted 5 to 65 seconds. Each one comes with a file in which experts marked every S1 sound, systole, S2 sound and diastole. The only model input is the audio recording.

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
- I cleaned the sound of each recording in two steps. First, I removed everything below 20 Hz, which is mostly low rumble from the child moving and the stethoscope rubbing against skin. For this I used a high-pass filter, which lets high frequencies through and blocks low ones. I chose a 4th-order Butterworth filter because it cuts steeply below 20 Hz while barely changing anything above it, so the deepest heart sounds, at about 25 Hz, lose very little volume. A filter like this reads the recording one sample at a time and can only use the sound it has already passed, so it reacts a little late and its output comes out shifted later in time. The shift is also uneven: low sounds near 20 Hz are delayed more than high ones, so parts of a murmur would drift out of line with the heart sounds around them. To undo this, I ran the filter forward over the recording and then backward, from the end to the start. The backward pass shifts every sound by the same amount in the opposite direction, so the two shifts cancel and each sound lands back at its original moment. This matters because every feature is tied to an exact moment in the heartbeat. Filtering twice also makes the cut below 20 Hz stronger.
- Second, I scaled each recording so its loudest point is 1. Without this, a recording where the stethoscope was pressed harder would look louder even if the heart sounded the same.
- Last, I standardized every feature to an average of 0 and a spread of 1. The features come in different units, so some have much bigger numbers than others. Without standardizing, my models would favor the features with bigger numbers for no real reason. After standardizing, each feature measures how far a child is above or below a typical child, so every feature competes on equal terms. I worked out the averages and spreads from the training children only. The test children stand in for new patients the model has never seen, so letting them shape these numbers would leak training information.


## Methodology

- **Small CNN.** My first model was a small CNN trained from scratch on a spectrogram, which are grids filled with information regarding the sound. Each column covers 16 ms of time, and each of the 64 rows covers one pitch band between 25 and 2,000 Hz. Each cell says how loud that pitch was during those 16 ms, so this means that reading across a row shows how one pitch changes over time, and reading down a column shows the mix of pitches at any given moment. The CNN reads the recording in 4-second clips, each a grid of 250 columns by 64 rows. Each of its four convolution layers holds a set of filters (64, 64, 96 and 128 of them). A filter is a small grid of weights covering 3 to 5 neighboring columns and all 64 rows. It slides across the clip one column at a time, multiplying the cells under it by its weights, which are learned during training, and adding them up, so its output is high wherever that part of the spectrogram matches its pattern. Each layer's output is a new grid with one row per filter, showing where in the clip that filter found its pattern, and the next layer's filters slide over this new grid. The average and the highest output of every filter are then compressed into 64 numbers that describe the clip. Recordings are usually longer than 4 seconds, so the CNN reads overlapping clips that start every 2 seconds. Averaging each of the 64 numbers across those clips gives one description per chest spot. An attention layer then combines the four spots into one description by taking a weighted average, with weights it learns in training. The last layer turns that combined description into the five labels the model outputs. However, it only scored 0.564, which makes sense because it had a lot of weights to learn and not enough data to support its complicated structure.
- **Random forest.** Next I tried a random forest, but I immediately realized it would overfit because with over 3000 features and only 470 children, the trees would be able to perfectly separate the children, so it would score almost perfectly on training but perform terribly on validation. This matched closely with what really happened when I used this model.
- **Final model:** I ran most of the models that I learned in class, including decision trees, random forests, KNN, naive Bayes, linear and SVMs, L2 and L1 logistic regression, and three combinations of models that first reduce the features and then classify (PCA then logistic regression, PLS-DA then logistic regression, and PCA then LDA). The flexible ones overfit the same way the random forest did, scoring 0.86 to 1.0 on training children but only 0.47 to 0.57 on new ones. The linear ones worked well, and PCA then LDA scored the highest (0.635). The final model keeps four linear options, L2 logistic regression, L1 logistic regression, PCA then LDA, and PLS-DA then logistic regression, and lets the nested cross-validation pick the best one. The final model's validation score also landed within 0.02 of its test score, so the specific model it picked didn’t overfit too much, and it performed well even on new patients. 
- **Automatic heartbeat finding:** Everything above used heartbeat marks that experts drew by hand, showing where each S1, systole, S2 and diastole starts. However, a new patient won’t come with these markings drawn, so I initially tried to make a rule-based detector, which is a set of fixed rules I wrote with nothing learned from the data. This detector tracked how loud the low heart-sound pitches are over time, treated the loudest peaks as heart sounds, and labeled each one S1 or S2 based on the loudness. Sadly, that rule breaks when a child's heart beats fast, which is common in children, so it matched the experts' S1 only about 60% of the time and the score dropped to 0.536. Then, I trained a finder on the data from experts' marks instead. It cuts each recording into 20 ms steps, 50 per second. Then, logistic regression guesses which phase each step belongs to, and a Viterbi decoder then picks the most likely sequence of phases for the whole recording. It does so by accounting for the fact that heartbeats must follow the order of S1, systole, S2, diastole, and it also takes into consideration the expected length for each one of these phases. Its S1 marks matched the experts' closely (an F1 of 0.894), and the final model scored 0.647 using them, about the same as the 0.644 it scored with the experts' marks, which is good enough for the heartbeat detector to be considered fully automatic.

### Feature engineering choices

The heartbeat features describe how loud each range of pitches is at each moment of a typical heartbeat, from S1 to the end of diastole. In total, I picked out 3,340 features per child based on how murmurs sound and on how few children I had to train on, about 470 per training set.


- **40 ms window, moved 5 ms at a time.** To see how pitch changes during a beat, I cut the sound into short overlapping windows and measured the pitches inside each one, which is called a short-time Fourier transform. A longer window measures pitch more precisely, and a shorter one pins down timing more precisely. A 40 ms window can tell apart pitches 25 Hz apart, which is fine enough even for the smallest differences in pitch, and it's still much shorter than the length of a typical S1 sound (about 0.1 s), so a single window never mixes the S1 sound with the start of systole, where an early murmur begins. 
- **8 frequency bands, narrow at the bottom.** The four low bands (25-80, 80-150, 150-250 and 250-400 Hz) are narrow because most of a murmur's sound falls below 400 Hz. That range is also where Low, Medium and High pitch murmurs differ the most, so narrow bands there help the model tell them apart. The four upper bands (400-600, 600-900, 900-1,400 and 1,400-2,000 Hz) are wider to keep the feature count down, and it ends at 2,000 Hz because that’s the maximum reasonable amount. 
- **26 time slices per beat.** Systole gets the most slices (12) because the murmurs studied here happen in systole, so I give it more room to capture the details that characterizing timing and shape require. S1 and S2 are short, so 3 slices each is enough. Diastole gets 8 because it's only the quiet background the murmur is compared against. I split each phase into equal parts, so the slices stretch or shrink with the heartbeat. If a child's heart beats fast, systole is short and each of its 12 slices is short too; if it beats slowly, the slices are longer. Either way, slice 6 of systole always lands in the middle of systole, so the same feature means the same moment in every child's heartbeat. I also kept the number of slices low, because each extra slice adds 128 features per child: 8 pitch bands × 2 ways of measuring loudness (against the recording's loudest moment and against that beat's own S1 and S2) × 2 numbers across beats (the median and the interquartile range) × 4 chest spots. With only about 470 children to learn from, every extra feature is one more chance for the model to latch onto noise.
- **Median and spread over beats.** A recording holds many heartbeats, so I summarized them with the median, the typical beat, which ignores the odd noisy one, and the interquartile range, the spread of the middle half of the beats, which shows how much they vary. I measured loudness in two ways: against the recording's loudest point, and against that beat's own S1 and S2, which is how a doctor judges a murmur. Multiplying it out, each recording gets 2 ways of measuring loudness × 8 bands × 26 slices × 2 (the median and the interquartile range) = 832 numbers, plus three for the whole recording (beat count, median beat length and systole's share of the beat), for 835. Each child has four recordings, one per chest spot, and putting them side by side gives 4 × 835 = 3,340 features per child.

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


- CirCor is the only public dataset with timing, shape, pitch and quality labels, and it has 568 usable children, with limited cases on the rarer observations. Other heart-sound datasets, like PhysioNet 2016, are missing these labels, so adding any of them would require cleaning them first and addressing what to do about missing labels.
- A single expert labeled every murmur, so my model learned to describe murmurs the way that one person hears them. Doctors don't always agree on how a murmur sounds, and another cardiologist could label some of the same children differently, so the model could disagree with different cardiologists. 
- I chose a simple model on purpose. At this smaller sample size, every flexible method lost to the regularized linear models, mostly because of overfitting. With far more data, a flexible model has the potential to win, but as of now, there are still too many features to learn from the available data.


## Conclusion and future work

Looking back, the features mattered much more than the model because cutting each heartbeat into slices that would align with the phases of a heartbeat allowed for simple linear models to clearly beat the published method (+0.188 on the main score, and a murmur detection AUC of 0.929 vs. the published 0.795). I also learned to not blindly trust the best result. I tried tons of versions of the model, and each varied in ways such as how the sound was cleaned, how the heartbeat features were built, and which classifier was used. If I had looked at all the model performances and just reported the highest without analyzing the results, that number would have been too high because some versions score well by pure luck. If I thought the method was getting lucky, I re-split the data, and typically, the model would perform much worse. Lastly, I learned the importance of having sufficient data because without them, I can’t train neural networks and other methods that may work for such a project. Also, my model lacks data for rare heart murmur classes and soft murmurs, so I wasn’t able to successfully train my model to recognize these instances. 

If I continued the project, I would:


1. **Collect more labeled data**, especially for rare classes like Mid-systolic, Plateau and Blowing murmurs. The first place to look is the 344 CirCor children recorded at fewer than four spots, but only once they're cleaned. I would also need to research the best way to address the fact that they are missing recordings for one or more heart locations. Perhaps, I can also contact hospitals or research facilities for such data.
2. **Retrain CNN once there's more data.** The CNN fell short mainly because about 470 children weren't enough to learn all of its weights. Since its filters already scan the whole spectrogram for patterns, with enough examples they should learn on their own to pick out S1 and S2, find where in the heartbeat the murmur sits, and describe its shape and pitch. Comparing it with the final model on the larger dataset would show whether my hand-built features are still needed or can it be more automated.
3. **Turn it into a tool and test it in a clinic.** A stethoscope app could record the four spots, find the heartbeats, and show the five labels next to a plot of where in the heartbeat the model heard the murmur. Comparing its labels with a pediatric cardiologist's diagnosis on new children would show whether it works with new patients and whether it actually helps a general doctor decide who needs an echocardiogram, which was the initial goal of this project.
