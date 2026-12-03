# Why the failed methods failed (D42)

The numbers come from `code/analysis/diagnostic_metrics.py`, which reads every saved run on the primary fold partition. Full tables are in `results/tables/diagnostics/primary/`. The research on which metrics to use is in `agents/literature/reports/Diagnostic metrics for murmur classifiers.md`.

Main score = average macro recall over timing, shape, pitch and quality. Each of those tasks has a big "Normal" (no murmur) class of 465 children and murmur types of 12 to 72 children.

## What each metric is for

| Metric | What it tells you here |
|---|---|
| **Accuracy** | Share of children labelled correctly. 80% of children have no murmur, so saying "Normal" to everyone already gets 0.80. Not useful on its own. |
| **Weighted recall** | Exactly the same number as accuracy for every method and task (checked: the largest difference is 0.0), so it is not reported separately. |
| **Recall per class** | Of the children who really have this murmur type, how many were found. Macro recall is their average. |
| **Precision per class** | Of the children the model *called* this type, how many really have it. Low precision with high recall means the model calls that type too often. |
| **Predicted vs true counts** | The quickest way to see over-calling: C-simple calls 79 children "Early" when 41 are. |
| **MCC, Cohen's kappa** | Agreement that subtracts what chance would give (0 = chance, 1 = perfect). Penalizes over-calling, which macro recall ignores. |
| **Quadratic kappa (grading)** | Counts Normal → Loud as a worse miss than Normal → Soft, because the grades are in order. |
| **ROC AUC per class** | If you pick one child with the class and one without, how often the model gives the right one the higher score. 0.5 = guessing. Does not depend on the decision rule. |
| **PR AUC (average precision)** | Like ROC AUC but focused on the rare class. Chance is the class's share (e.g., 0.07 for Early), not 0.5. |
| **Brier score, log loss, mean probability vs true rate** | Whether the probabilities can be trusted as chances. |
| **Missed vs wrong type** | Splits each murmur error into "called Normal" (detection problem) and "found, but wrong type" (description problem). |
| **Soft vs loud detection** | Whether the quiet murmurs are the problem. |
| **Train / inner-validation / outer-test score** | Training much higher than validation = the model memorizes. Inner-validation much higher than outer-test = choosing among many setups made the score look better than it is. |

**How to read AUC next to recall:** low AUC means the features cannot tell that class apart, so the fix is better features. High AUC with low recall means the model does rank the children correctly but draws the line in the wrong place, so the fix is the decision rule (thresholds, class weights).

## What the numbers show

### 1. Automatic heartbeats are the biggest failure, and the cause is the heartbeat finder
- Every version that finds heartbeats automatically is worse. C-simple drops from 0.644 (experts' marks) to 0.536 (old automatic finder).
- The old finder agrees with the experts on where S1 starts only 60% of the time (`results/tables/segmentation_agreement.json`). When the beats are cut in the wrong place, the "systole" slices contain S2 or diastole, so the features describe the wrong part of the heartbeat.
- The metrics show this: with the old finder, C-auto calls murmurs in 25% of children who have none (false alarms; 10% with experts' marks), and finds 61% of soft murmurs (73% with experts' marks).
- ROC AUC per class with the old finder: High pitch 0.97, Loud 0.93, Harsh 0.84, but Early 0.62, Plateau 0.60, Low 0.65, Blowing 0.64, Decrescendo 0.67. The subtle types are close to guessing, so the features are the problem, not the decision rule. That points to fixing the heartbeat finder (fix 1 below).

### 2. Soft murmurs are the weak spot of every method
- C-simple finds 73% of soft murmurs and 100% of loud ones (averaged over the four murmur-type tasks). M: 60% and 100%. The paper's B0: 23% and 91%.
- Grading confusion matrix for C-simple (rows = truth, columns = prediction; Normal, Soft, Loud): `[412, 53, 0] / [21, 45, 7] / [0, 3, 43]`. No child is ever called Loud when Normal or the reverse. All grading errors are between neighbours, and most are Normal ↔ Soft.
- The published CirCor work finds the same thing: Elola et al. (2023) miss about a third of soft murmurs on the hidden test set, and McDonald et al. (2024) detect grade 1 murmurs 87.5% of the time against 100% for grades 2 and 3. Doctors also disagree most about faint murmurs (Keren 2005, Andersen 2022). Part of this is a ceiling set by the labels, not by the model.

### 3. Some methods failed because of their decision rule, not their features
- **The paper's B0:** ROC AUC about 0.80, but macro recall only 0.49. It ranks children reasonably well, but most of its murmur errors (63% to 74%) are murmurs called Normal. It draws the line too far toward "Normal". A threshold or class-weight change would help it more than new features would.
- **C-lda (D38):** it has the best accuracy (0.869), MCC (0.608) and kappa (0.604) of all methods, better than C-simple (0.832, 0.568, 0.560). But it misses more murmurs (55% of its murmur errors are "called Normal", against 37% for C-simple), so it loses on macro recall. It lost the D38 rule by 0.004 because of where it draws the line, not because it is a worse model. Fix 2 below tests whether tuning that line helps.
- **C-simple itself leans the other way:** it calls Early 79 times for 41 real cases, Decrescendo 58 for 24, and Low 109 for 55. The class weights make it call rare types often, which buys recall at the cost of precision (0.21 to 0.33 for those types).

### 4. Overfitting: the models memorize, but choosing the setup adds little optimism
Model C (13 families), mean over the 5 outer folds for the setup inner CV picked:

| Task | Training | Inner validation | Outer test |
|---|---|---|---|
| grading | 0.93 | 0.84 | 0.81 |
| timing | 0.91 | 0.62 | 0.58 |
| shape | 0.88 | 0.64 | 0.59 |
| pitch | 0.83 | 0.74 | 0.74 |
| quality | 0.85 | 0.67 | 0.62 |

- Training is 0.1 to 0.3 above validation, even though inner CV usually picks the strongest regularization on the menu. With 3,340 numbers per child and about 460 training children, the models can fit noise. The D36 learning curve was still rising at 100% of the data, so more children would help most.
- Inner validation is only 0.00 to 0.05 above the outer test score, so picking among 60 setups did not inflate the score much. Nested CV is doing its job.

### 5. Many "failed" arms are ties, not losses
- With these class sizes, a per-class recall has a 95% interval 0.2 to 0.5 wide, and the smallest difference in macro recall that the comparisons can reliably detect is about 0.075 (research report, section on noise).
- M-aud (D30), M-out (D32) and M-cnn + AST (D31) are within 0.01 of M on macro recall (mean of the 5 tasks), MCC and kappa, and their missed-vs-wrong-type pattern is the same as M's. There is no failure pattern to fix: the extra task or features added no information, and this many children could not show a small gain anyway.
- M-cycle (D29) is not a failure on these metrics. It is 0.03 above M on the 5-task macro recall and has the best accuracy (0.864) and MCC (0.605) of all M versions. D29 tested M-cycle + AST, which was ahead of M on all three partitions (+0.023 to +0.047) but never with a lower bound above 0, the same power problem. M-cycle alone was explanatory. Its cycle features became model C's features.

### 6. M-CNN14 is broken, not weak
Macro recall 0.386 (close to the 0.25 to 0.33 of guessing), MCC 0.12, and it calls murmurs in 36% of children who have none. D27 already found the cause: its input is about 40 dB quieter than what the pretrained network expects, so more than half of its input is silence to it. The fix is to rescale the input, then retrain. This is left as a named follow-up, because M is no longer the main model.

### 7. With probabilities saved, C's own AUC and calibration
`code/analysis/model_c_probabilities.py` reran C-simple keeping each child's class probabilities. With the experts' marks it reproduced all 2,917 saved labels exactly.
- **ROC AUC (C-simple, experts' marks):** 0.87 on average. Loud 0.99, High 0.99, Medium 0.93, Normal 0.92 are separated well. Blowing (0.69), Plateau (0.78) and Mid (0.79) are the hardest. Blowing vs Harsh is the weakest distinction the model makes. No published study measures how often doctors agree on murmur quality, so how much of this is the label itself is unknown.
- **Calibration:** the class weights shift the probabilities on purpose. The average predicted chance of "Normal" is 0.57 to 0.70 when the true rate is 0.80, and rare types are inflated (Early 0.19 vs 0.07, Low 0.25 vs 0.09). This is what the weights are for: it moves the decision toward the rare types, as van den Goorbergh et al. (2022) describe. The probabilities should not be shown as a child's real chance of a murmur type without recalibrating them first.

## The fixes (D42)
Declared in `docs/decisions.md` (D42) before their results were computed. Paired bootstrap over children, primary partition, main score.

### Fix 1: a heartbeat finder trained on the experts' marks: worked
`code/analysis/trained_heartbeat_finder.py`. (Connor's) logistic regression learns, every 20 ms, whether the sound is in S1, systole, S2 or diastole, from the loudness in 5 pitch bands; (Claude) a decoder then forces the four parts into the heart's order with realistic lengths. Each child is segmented by a finder that never saw that child's marks.

| | S1 agreement with the experts (F1) | Main score |
|---|---|---|
| Old rule-based finder | 0.60 | 0.536 |
| Trained finder | **0.89** | **0.647** |
| Experts' marks | 1.00 | 0.644 |

- Trained finder − old finder: **+0.111 [+0.067, +0.157]**. The reading rule (lower bound above 0) is met.
- Trained finder − experts' marks: +0.003 [−0.029, +0.038]. No detectable difference.
- Trained finder − model M: **+0.057 [+0.008, +0.106]**. With the old finder, C was below M (−0.054 [−0.100, −0.010]), so the D36 limitation ("for fully automatic use M is better") no longer holds on this partition.
- What changed in the metrics: average ROC AUC 0.78 → 0.89, false alarms 23% → 9%, soft murmurs found 62% → 68%, Brier score 0.42 → 0.25. The subtle types gained most (Early AUC 0.62 → 0.86, Decrescendo 0.67 → 0.86, Low 0.65 → 0.84), which is what you expect if the old finder was cutting the beats in the wrong place.
- One reason it can match the experts' marks: the experts only marked the cleaner parts of each recording, while the trained finder segments the whole recording, so it uses more heartbeats.
- **All three fold partitions** (the finder is retrained for each partition's folds; S1 agreement 0.894 on each):

  | Partition | Trained finder | Experts' marks | Model M | Trained − experts' marks | Trained − M |
  |---|---|---|---|---|---|
  | primary | 0.647 | 0.644 | 0.590 | +0.003 [−0.029, +0.038] | **+0.057 [+0.008, +0.106]** |
  | rep1 | 0.643 | 0.633 | 0.589 | +0.010 [−0.024, +0.044] | **+0.054 [+0.011, +0.097]** |
  | rep2 | 0.636 | 0.637 | 0.598 | −0.001 [−0.042, +0.043] | +0.038 [−0.022, +0.098] |

  The fully automatic C-simple is as good as the expert-mark version on every partition, and ahead of M on every partition (clearly on two). It still needs annotated recordings to *learn* from, but a new patient needs no annotation.

### Fix 2: tuning the decision rule ("Normal offset"): did not help, not adopted
Inner CV picked an offset for "Normal" in each task and fold, but on the test folds it changed the main score by −0.001 [−0.012, +0.009] (experts' marks), −0.006 (old finder) and +0.003 (trained finder). The rule needed a lower bound above 0, so it is not adopted. This fits the AUC reading: C-simple's class weights already put the line in a reasonable place, and the remaining errors come from classes the features cannot separate well (low AUC), which no threshold can fix.

## The neural-network fixes (D43)
Declared in `docs/decisions.md` (D43) before the results. `code/model_c_simple/model_c_simple.py` was not changed. Comparisons: `code/analysis/d43_fixes_readout.py`, same paired bootstrap as D42, primary partition.

### Fix C: model M with the trained heartbeat finder: better on every metric, but the rule was not met
`m_cycle_trained.yaml` gives model M the cycle features cut by the D42 trained finder instead of the old rule-based one.

| | Main score | MCC | False alarms | Soft murmurs found |
|---|---|---|---|---|
| M-cycle, old automatic finder (D29) | 0.595 | 0.528 | 8.1% | 64% |
| M-cycle, trained finder | **0.630** | **0.621** | **4.2%** | **69%** |
| M-cycle, experts' marks (D29) | 0.626 | 0.605 | 4.8% | 64% |
| Model M (AST) | 0.590 | 0.542 | 7.4% | 60% |

(MCC, false alarms and soft murmurs are averaged over the tasks, from `diagnostic_metrics.py`.)

- Trained finder − old finder: +0.035 [−0.006, +0.076]. The interval only just includes 0, so by the declared rule this fix is **not called fixed**. The gap is about half the size this many children can reliably detect (about 0.075, section 5).
- Trained finder − experts' marks: +0.004 [−0.029, +0.036]. As with C-simple, the trained finder does as well as the experts' marks.
- It has the highest MCC and kappa of any M version and the fewest missed murmurs (91 called Normal against 108 with the old finder). The direction matches what the trained finder did for C-simple, where the gain was three times larger (+0.111). The gain is smaller because the old finder cost M less to begin with (experts' marks → old finder: 0.626 → 0.595 for M, 0.644 → 0.536 for C-simple), so there was less to win back.
