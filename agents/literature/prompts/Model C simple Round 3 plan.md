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

- **Small CNN.** My first model was a small CNN trained from scratch on a spectrogram, which is a grid filled with information regarding the sound. Each column covers 16 ms of time, and each of the 64 rows covers one pitch band between 25 and 2,000 Hz. Each cell says how loud that pitch was during those 16 ms, so reading across a row shows how one pitch changes over time, and reading down a column shows the mix of pitches at any given moment. The CNN reads each recording in 4-second clips and slides filters across them. Each filter is a small grid of weights learned during training, and it responds strongly wherever the clip matches the sound pattern it learned. The CNN then combines what its filters found across every clip and all four chest spots into the five labels. It only scored 0.564, well below the final model's 0.644, because it had far more weights to learn than about 470 children could support.
- **Random forest.** Next I tried a random forest, but I immediately realized it would overfit because with over 3000 features and only 470 children, the trees would be able to perfectly separate the children, so it would score almost perfectly on training but perform terribly on validation. This matched closely with what really happened when I used this model.
- **Final model:** I ran most of the models that I learned in class, including decision trees, random forests, KNN, naive Bayes, linear and SVMs, L2 and L1 logistic regression, and three combinations of models that first reduce the features and then classify (PCA then logistic regression, PLS-DA then logistic regression, and PCA then LDA). The flexible ones overfit the same way the random forest did, scoring 0.86 to 1.0 on training children but only 0.47 to 0.57 on new ones. The linear ones worked well, and PCA then LDA scored the highest (0.635). The final model keeps four linear options, L2 logistic regression, L1 logistic regression, PCA then LDA, and PLS-DA then logistic regression, and lets the nested cross-validation pick the best one. The final model's validation score also landed within 0.02 of its test score, so the specific model it picked didn’t overfit too much, and it performed well even on new patients. 
- **Automatic heartbeat finding:** Everything above used heartbeat marks that experts drew by hand, showing where each S1, systole, S2 and diastole starts. However, a new patient won’t come with these markings drawn, so I initially tried to make a rule-based detector, which is a set of fixed rules I wrote with nothing learned from the data. This detector tracked how loud the low heart-sound pitches are over time, treated the loudest peaks as heart sounds, and labeled each one S1 or S2 based on the loudness. Sadly, that rule breaks when a child's heart beats fast, which is common in children, so it matched the experts' S1 only about 60% of the time and the score dropped to 0.536. Then, I trained a finder on the data from experts' marks instead. It cuts each recording into 20 ms steps, 50 per second. Then, logistic regression guesses which phase each step belongs to, and a Viterbi decoder then determines the phases, using the fact that every heartbeat goes S1, systole, S2, diastole in that order and that each phase lasts about as long as expected. Its S1 marks matched the experts' closely (an F1 of 0.894), and the final model scored 0.647 using them, about the same as the 0.644 it scored with the experts' marks, which is good enough for the heartbeat detector to be considered fully automatic.

### Feature engineering choices

The heartbeat features describe how loud each range of pitches is at each moment of a typical heartbeat, from S1 to the end of diastole. In total, I picked out 3,340 features per child based on how murmurs sound and on how few children I had to train on, about 470 per training set.


- **40 ms window, moved 5 ms at a time.** To see how pitch changes during a beat, I cut the sound into short overlapping windows and measured the pitches inside each one, which is also known as a short-time Fourier transform. Longer windows measure pitch more precisely while shorter ones get more accurate timings. A 40 ms window balances the two. It is long enough to tell apart pitches only 25 Hz apart, which covers even the smallest pitch differences between murmurs, and short enough to pinpoint when each sound happens in the beat.
- **8 frequency bands, narrow at the bottom.** The four low bands (25-80, 80-150, 150-250 and 250-400 Hz) are narrow because most of a murmur's sound falls below 400 Hz. That range is also where Low, Medium and High pitch murmurs differ the most, so narrow bands there help the model tell them apart. The four upper bands (400-600, 600-900, 900-1,400 and 1,400-2,000 Hz) are wider to keep the feature count down, and it ends at 2,000 Hz because that’s the maximum reasonable amount. 
- **26 time slices per beat.** Systole gets the most slices (12) because the murmurs studied here happen in systole, so I give it more room to capture the details of the murmur’s timing and shape. S1 and S2 are short, so 3 slices each is enough. Diastole is the longest part of the beat but mostly quiet background, so it gets 8 wider slices. I kept the number of slices low because every extra slice adds more features, and with only about 470 children to learn from, more features mean a greater chance of overfitting.
- **Two ways of measuring loudness.** I measured each slice's loudness in two ways. One was compared with the loudest moment in the whole recording, and the other way is by comparing it with that beat's own S1 and S2. A recording holds many heartbeats, so for every slice I tracked the median across the beats and how spread out the beats are.

Adding three numbers about the whole recording and repeating everything for all four chest spots gives 3,340 features per child.

### Algorithms and hyperparameter tuning

With 3,340 features and only about 470 training children, a flexible model overfits instead of learning patterns from the data. That’s why the final models are simple linear models with strong regularization. I gave the model four options with 17 settings in total. No single option was best everywhere, so the validation folds picked one for each of the five tasks in each of the five outer folds, 25 picks in all. The five tasks are timing (when in systole the murmur happens), shape (how its loudness rises and falls), pitch (how high it sounds), quality (whether it sounds blowing or harsh) and grading (how loud it is).


- **L2 logistic regression, C = 0.0003, 0.001, 0.003, 0.01, 0.03 or 0.1.** This was the best model only 1 of the 25 times. Since L2 tends to shrink the weights of all 3,340 features, the model still depends on every feature, including the ones that are just adding noise. Perhaps, this is why it was often not the favored model.
- **L1 logistic regression, C = 0.01, 0.03, 0.1 or 0.3.** This was the best model 10 of the 25 times, more than any other option. Each feature is the loudness of one pitch band in one time slice of the beat, so when L1 keeps only a few features and sets the rest to zero, the model listens to only a few moments of the beat, such as the first slices after S1 where an early murmur starts. This is why it won most often for timing and shape, which are decided by a few moments like these (Figure 6).
- **PLS-DA then logistic regression, 2, 4, 8 or 16 components.** This was the best model 8 of the 25 times, including all 5 times for pitch. Since PLS-DA squeezes the 3,340 features into a couple of summary scores that follow the labels, it works best when one broad pattern decides the answer. That is the case for pitch, which depends on how much of the murmur’s sound sits in the low bands versus the high bands across all of systole (Figure 6), so PLS-DA with just 2 scores won every time.
- **PCA then LDA, 16, 32 or 64 components.** This was the best model 6 of the 25 times, half of them for quality. Since PCA keeps the main patterns of the whole sound before LDA looks at the labels, it does well when the answer is spread across many pitch bands at once. That fits quality, because whether a murmur sounds blowing or harsh depends on its texture across many bands, including the high ones (Figure 6).

In every task, about 80% of the children are Normal, meaning they have no murmur. A model that guesses Normal for every child would be right about 80% of the time, yet it would never find a single murmur. To avoid rewarding that, I score models by macro recall: for each class, the share of its children the model labels correctly, averaged over the classes. Guessing Normal every time then gets 100% on Normal but 0% on every murmur class, so it scores only 0.271 averaged over the four main tasks.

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

No child ever appears in two folds, either in the five main folds or in the smaller validation folds inside each one, so no test child is ever used in training. A unit test, a small automatic check in my code, confirms this. I also repeated the whole design on four different splits of the same children, so no result depends on one lucky split, and the confidence intervals come from resampling the children 2,000 times to see how much the score moves.

### Results

Table 3 and Figures 1 to 3 compare four models: the published baseline, the small CNN, and my final model run twice, once with the experts' heartbeat marks and once with the automatic heartbeat finder. The published baseline (B0-cw) is my copy of the most recent published method for these labels, which uses MFCC sound features and a random forest or XGBoost for each chest spot. Every score in Table 3 is averaged over timing, shape, pitch and quality, and the main score is macro recall.

*Table 3.* How each model performed

| Model | Main score [95% CI] | Macro F1 | Cohen's κ | Macro ROC AUC | Murmur detection AUC |
|---|---|---|---|---|---|
| Published baseline (B0-cw) | 0.456 [0.426, 0.484] | 0.417 | 0.362 | 0.797 | 0.795 |
| Small CNN | 0.564 [0.520, 0.608] | 0.528 | 0.413 | 0.788 | 0.821 |
| Final model, expert marks | 0.644 [0.606, 0.683] | 0.606 | 0.544 | 0.861 | 0.927 |
| Final model, automatic finder | 0.647 [0.606, 0.688] | 0.627 | 0.562 | 0.885 | 0.929 |

The automatic version of the final model is the best on every measure, with a main score of 0.647 and a murmur detection AUC of 0.929. The final model beats the published baseline by 0.19 and the small CNN by 0.08 on the main score. 

![](../../../final_project/figures/report_scores.png)

*Figure 1.* How well each model describes murmurs. Left: one overall score per model, where higher is better, the dashed line is what random guessing would score, and the black brackets show the range the score would likely fall in with a different sample of children. Right: each model's macro recall on each task, including grading.

![](../../../final_project/figures/report_metrics.png)

*Figure 2.* Five standard ways of grading a classifier, averaged over the four main tasks. 1.0 is the score for a perfect model. The automatic version of the final model (blue) is highest on every one, and the published method (gray) is lowest on most.

![](../../../final_project/figures/report_roc.png)

*Figure 3.* ROC curves show how well a model ranks children from most to least likely to have a murmur. Left: how well each model separates children with a murmur from children without one. Middle: how well the final model with the experts' marks picks out each pitch class (Low, Medium or High) from the rest. Right: each model's average AUC on each task.

Figure 4 shows how each model's score changes from one group of test children to the next. For the learning curve (Figure 5), I retrained the final model on a quarter, a half, three quarters and all of each training set. The test score is still climbing at full size, reaching 0.644, so the model is held back by how little data it has. The feature map (Figure 6) shows which parts of the heartbeat the final model relies on: systole is less than half of each heartbeat but carries most of the weight for every task.

![](../../../final_project/figures/report_folds.png)

*Figure 4.* Left: each model's overall score on each of the five groups of test children. Right: the final model with the automatic finder, run again four times, each time training and testing on a different share of the same 568 children. Scores move by a few points from one run to the next.

![](../../../final_project/figures/report_learning_curve.png)

*Figure 5.* How the final model's score changes as it learns from more children. The bottom axis shows how much of the training set it learned from. The orange line is its score on the children it trained on, and the blue line is its score on new children it never saw. The blue line keeps rising all the way to the full set, so more data would probably help, and the gap between the lines shows the model still does much better on children it has already seen.

![](../../../final_project/figures/report_feature_map.png)

*Figure 6.* Which parts of the sound the final model relies on for each task. Each panel splits one heartbeat into small cells: time runs left to right through the beat (the first heart sound S1, then systole, the second heart sound S2, then diastole), and pitch runs from low at the bottom to high at the top. The darker a cell, the more the model's answer depends on the sound in that cell. Most of the dark cells sit in systole between 80 and 400 Hz, which is when and at what pitch these murmurs happen.


## Analysis and discussion

### Three results worth explaining

**Grading and High pitch scored even higher than expected.** I expected these to be the easiest tasks, since loud and high-pitched murmurs stand out, but they outperformed my expectations: 0.81 for grading against 0.59 for timing, and High pitch found 87% of the time (AUC 0.994). Part of the reason is how I lay out each child's data. The model sees the four chest spots side by side, so it can tell how many spots a murmur shows up at. Loud murmurs are heard everywhere: all 46 in the data show up at all four spots, while most soft ones (107 of 132) show up at fewer. Nearly every high-pitched murmur is also loud (30 of 31). So the model can partly guess loudness and pitch just by counting spots, which is easier than judging how loud or how high the sound actually is. That shortcut is why I kept grading out of the main score. Counting spots doesn't explain everything, though: among murmurs heard at all four spots, the model still gets 68% of the soft ones and 93% of the loud ones right.

**The automatic heartbeat finder matched the experts.** I expected it to come close to the experts' marks, and it scored slightly higher, 0.647 against 0.644, a difference of +0.003 [−0.030, +0.038] that is within noise. It did better on timing and quality and worse on shape, so neither version is simply better. One reason is that the two versions don't learn from exactly the same heartbeats. My code throws out any beat with an unrealistic length. The automatic finder is built to only mark beats of realistic length, so its beats almost all pass, while some of the experts' marked beats are too short or too long and get dropped. With only 12 to 72 children in some murmur classes, a few children going the other way is enough to tip a task.

**Scores jump between test groups and between splits.** The automatic version scored 0.555 on test fold 2 but 0.706 on fold 5, and across four splits of the same children it ranged from 0.636 to 0.673. The reason is that some murmur types are rare. Only 12 children in the whole dataset have a Mid-systolic murmur, so each test fold gets just 2 or 3 of them (Table 2). In a fold with two, getting one more right raises Mid's recall by 0.5, which moves the whole main score by about 0.03. Which children land in which fold depends on how the data was randomly split, so one fold's score can look much better or worse than the model really is. That's why I report the score pooled over all five folds and checked it on four different splits.

### Misclassifications

The final model with the experts' marks usually finds the murmur but then describes it wrong. Among the murmur children it got wrong on timing, 34 were given the wrong timing and only 18 were called Normal; for shape it was 48 against 16. Figure 7 shows which classes are hardest. Plateau shape is right only 25 times out of 72, Blowing quality 16 of 53 and Mid-systolic timing 3 of 12. Many misses go to a similar class: Plateau murmurs get called Decrescendo or Diamond, and Mid-systolic ones Holosystolic. The small CNN finds more Mid-systolic murmurs (8 of 12), but only because it guesses Mid much more often: 30 of the 38 children it called Mid-systolic were wrong, and it found only 20% of Early and 28% of Holosystolic murmurs. Soft murmurs are hard too. The model hears most of them (71 to 78%), but gets their shape right only 34% of the time against 64% for loud ones, because a quiet murmur's shape barely stands out from the background noise.

Some of these children may be mislabeled. Every model misses the same children: 3 of the 12 Mid-systolic, 20 of the 53 Blowing and 23 of the 72 Plateau children. When the same child was recorded on two different visits, the experts' two labels agreed only moderately (Cohen's κ 0.55 to 0.64), so some of these errors are probably labeling mistakes that no model could fix.

![](../../../final_project/figures/report_class_recall.png)

*Figure 7.* The share of children in each murmur class that the published baseline, the small CNN and the final model with the experts' marks labeled correctly. The final model finds most classes far more often than the baseline, which almost never finds Early, Mid or Low murmurs. The small CNN finds the most Mid-systolic murmurs, but only by guessing Mid often. Plateau shape and Blowing quality remain hard for all three.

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
