# Model C-simple: what we tried and what comes next

C-simple is the final model. It cuts every heartbeat into 26 phase-aligned bins, measures loudness in 8 frequency bands, and lets nested cross-validation pick one of 17 regularised linear setups for each task. It scores 0.644 on the main score (mean macro recall over timing, shape, pitch and quality, where chance is 0.271), and 0.647 when a trained heartbeat finder replaces the experts' marks. Each method we tried taught us something that shaped the next one.


## Notable methods


### Heartbeat-cycle features with a 13-family menu (model C)

**What went well.** Features that follow the heartbeat scored 0.635, ahead of the pretrained-audio network at 0.590. The same classifiers on pretrained audio embeddings scored 0.080 lower, so the gain came from the features.

**What went wrong.** Trees, random forests, boosting, KNN, naive Bayes and an RBF SVM reached close to 1.0 on training data and only 0.5 to 0.6 on validation. Nested cross-validation never picked any of them.

**What it changed.** We kept only the four strongly regularised linear families, and that menu became C-simple.


### C-simple: four linear families

**What went well.** It scored 0.644, level with model C (+0.009), with a menu small enough to explain every method in it.

**What went wrong.** We chose the four families after seeing their scores, so the choice was not blind. Inner cross-validation also changed its pick from fold to fold in every task.

**What it changed.** C-simple became the named model. Its remaining weak point was that it needed the experts' heartbeat marks.


### Automatic heartbeat finding

**What went wrong.** A rule-based detector matched the experts' S1 sounds only about 60% of the time, and C-simple fell to 0.536 on its beats.

**What went well.** A trained finder (logistic regression on 20 ms steps, then a Viterbi decoder that keeps the beat order) reached an S1 F1 of 0.894. C-simple scored 0.647 on its beats, as good as with expert marks.

**What it changed.** The model became fully automatic, and every later test used the trained finder.


### Small fixes: a Normal offset and extra children

**What went wrong.** Shifting the Normal decision moved the score by at most 0.003. Adding 344 children recorded at fewer than four spots, plus 40 "where in systole" features, gave +0.004, with timing up and pitch down.

**What it changed.** Single tweaks sat far below the smallest difference we can detect (about 0.04 to 0.06). We stopped testing ideas one at a time and planned one larger, pre-registered search.


### Pre-registered method grid (D46)

**What went well.** We scored the whole search of 1,452 candidates the honest, nested way, and ran it on shuffled labels first. That control showed that picking the best configuration after the fact would have added 0.044 by luck alone. Shape improved on all four fold partitions, and the search often chose a prior shift with a hard presence gate.

**What went wrong.** The search beat C-simple on two partitions and not on the other two (+0.018, +0.048, +0.050 and −0.013), so the verdict was Inconclusive. Of the 110 cells, 83 were never chosen.

**What it changed.** The error analysis showed that most mistakes name the wrong murmur type (0.285 of murmur records) more often than they miss the murmur (0.176). Round 2 went after type naming.


### Round 2: type-naming experiments (D50)

**What went wrong.** Training the type models only on children with a murmur made them worse on all four partitions, mostly for timing and pitch. The Normal children help the models learn what background sound looks like.

**What went well.** Four signals repeated across partitions, though none was confirmed. A prior shift (τ 1.5) with a hard presence gate on C-simple's own probabilities added +0.035, +0.036, +0.044 and +0.000 to the main score. Choosing timing and shape as a pair added +0.027 to +0.049 on the murmur-only score, helped by the fact that every Mid-systolic murmur is Diamond-shaped. Physics descriptors such as murmur onset, offset and peak position improved shape every time, and a pretrained TabICL model improved timing.

**What it changed.** The Normal children stay in training, and the next step focuses on how the final answer is chosen from C-simple's probabilities.


## The next method

C-simple ranks murmur types well (AUC 0.82 to 0.93) but names the rare ones badly. Recall is 0.25 for Mid-systolic timing, 0.35 for Plateau shape and 0.30 for Blowing quality, so the weak spot is the decision step. The next method keeps C-simple's features and models and changes only that step. It applies a prior shift of τ 1.5 and a hard presence gate, then chooses timing and shape as a pair. Nothing needs retraining.

It will be tested against C-simple on all four fold partitions, with the decision rule fixed before any result. If it passes, the physics descriptors go into the timing and shape models next, and a TabICL timing model after that, each tested against the step before it. The prior shift with a gate was also the best fixed setup on shuffled labels, so part of its earlier gain may be luck, and one fixed, pre-declared test is the fair way to find out.
