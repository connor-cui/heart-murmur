# Evaluation deep dive: what C-simple gets right and wrong (2026-12-10)

Script: `code/analysis/eval_deep_dive.py` (reads saved C-simple grid cells, refits nothing).
Tables: `results/tables/eval_deep_dive/` (`metrics_by_task.csv`, `per_class.csv`, `confusion.csv`, `per_fold.csv`,
`bootstrap_ci.csv`, `presence.csv`, `strata_primary.csv`). Bootstrap: 2,000 child-level resamples, seed 0, predictions fixed.
Cells: expert marks on primary, rep1-rep3 (no rep4 cell yet); trained finder on primary, rep1-rep4.
Numbers below are expert marks, primary partition, unless marked otherwise.

## 1. Headline numbers

| Task | Accuracy | Macro recall [95% CI] | Macro F1 | MCC | Kappa | Macro AUROC | Macro AUPRC | Brier | Log loss | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| Grading | 0.856 | 0.812 [0.762, 0.859] | 0.777 | 0.630 | 0.623 (QWK 0.811) | 0.921 | 0.795 | 0.236 | 0.414 | 0.072 |
| Timing | 0.828 | 0.588 [0.512, 0.670] | 0.553 | 0.561 | 0.554 | 0.842 | 0.558 | 0.343 | 0.757 | 0.169 |
| Shape | 0.811 | 0.630 [0.557, 0.696] | 0.544 | 0.522 | 0.513 | 0.863 | 0.531 | 0.316 | 0.657 | 0.131 |
| Pitch | 0.813 | 0.739 [0.681, 0.798] | 0.704 | 0.567 | 0.550 | 0.918 | 0.686 | 0.281 | 0.508 | 0.033 |
| Quality | 0.851 | 0.621 [0.563, 0.684] | 0.624 | 0.561 | 0.560 | 0.818 | 0.601 | 0.251 | 0.546 | 0.066 |
| **Main score** (timing, shape, pitch, quality) | | **0.644 [0.605, 0.683]** | | | | | | | | |

Main score across partitions: expert marks 0.644 / 0.633 / 0.637 / 0.645; trained finder 0.647 / 0.643 / 0.636 / 0.673 / 0.654.
Per-task spread across partitions is small (SD 0.013 to 0.038); per-fold spread inside a partition is larger (SD 0.02 to 0.09).

**Murmur presence (dedicated yes/no head):** AUROC 0.960, AUPRC 0.909 (chance 0.204), sensitivity 0.840,
specificity 0.938, PPV 0.775, NPV 0.958, balanced accuracy 0.889. Same picture on every partition (AUROC 0.957 to 0.972).
(The report's 0.927 is the Normal-vs-murmur AUROC read off the grading head, not this dedicated head.)

## 2. Per-class view (primary, expert marks)

| Task | Class | Children | Predicted | Recall | Precision | AUROC |
|---|---|---|---|---|---|---|
| Timing | Early | 41 | 79 | 0.634 | 0.329 | 0.861 |
| | Mid | 12 | 13 | 0.250 | 0.231 | 0.782 |
| | Holo | 65 | 56 | 0.569 | 0.661 | 0.812 |
| Shape | Decrescendo | 24 | 58 | 0.500 | 0.207 | 0.850 |
| | Diamond | 22 | 41 | 0.773 | 0.415 | 0.885 |
| | Plateau | 72 | 49 | 0.347 | 0.510 | 0.782 |
| Pitch | Low | 55 | 109 | 0.600 | 0.303 | 0.820 |
| | Medium | 33 | 31 | 0.636 | 0.677 | 0.928 |
| | High | 31 | 32 | 0.871 | 0.844 | 0.994 |
| Quality | Blowing | 53 | 51 | 0.302 | 0.314 | 0.689 |
| | Harsh | 65 | 64 | 0.615 | 0.625 | 0.874 |
| Grading | Soft | 73 | 101 | 0.616 | 0.446 | 0.842 |
| | Loud | 46 | 50 | 0.935 | 0.860 | 0.993 |

## 3. What is going wrong

1. **Normal children leak into one "soft-sounding" class per task.** Each attribute head makes its own murmur/no-murmur call,
   and its false alarms pile into a single class: 70 of 465 Normal children are called Low pitch, 36 Early timing,
   25 Decrescendo shape, 20 Blowing quality, 53 Soft grade. That is why Low, Early and Decrescendo have precision 0.21 to 0.33
   and are predicted about twice as often as they occur. Per-task false-alarm rates are 0.05 to 0.15, while the dedicated
   presence head reaches specificity 0.94 at sensitivity 0.84. The five heads do not agree with each other or with the
   presence head on who has a murmur.
2. **Wrong-type errors, not missed murmurs, dominate.** Among children with a murmur, the share given the wrong murmur class is
   0.29 (timing), 0.41 (shape), 0.29 (quality), 0.17 (pitch); missed murmurs (called Normal) are 0.14 to 0.24.
   The main swaps: Holo → Early (14 of 65), Plateau → Decrescendo (18) or Diamond (17) of 72, Blowing ↔ Harsh (19 and 15),
   Mid spread across Early and Holo. Murmur-only macro recall is 0.46 to 0.54 for timing, shape and quality.
3. **Soft murmurs and murmurs heard at fewer spots are described much worse.** Murmur-only macro recall, Soft vs Loud:
   timing 0.33 vs 0.52, shape 0.42 vs 0.68, quality 0.27 vs 0.54. Heard at 1-3 spots vs all 4: quality 0.20 vs 0.56,
   timing 0.41 vs 0.56. Soft murmurs carry little energy above the background, so the systole cells that separate classes are noisy.
4. **Ranking is better than the hard decisions for frequent classes, but weak for the rare ones.** Rare-class AUROCs are 0.69 to 0.86,
   yet AUPRCs are only 0.21 to 0.35 (chance 0.02 to 0.09): the model ranks a Mid or Blowing child above a random Normal child,
   but not above the other murmur types. A better decision rule alone cannot fix that part.
5. **High variance, not selection optimism.** Training macro recall is 0.87 to 0.92 for timing and shape against 0.59 to 0.63 on test
   (gap 0.29), but the inner-validation score of the chosen setup sits within 0.03 of the test score (−0.007 to +0.052).
   Nested CV is honest; the models are simply fitted to 12 to 72 examples per murmur class. The chosen setup also changes between
   folds (3 to 4 different setups out of 5 folds for timing, shape and quality).
6. **Probabilities are poorly calibrated for timing and shape** (top-label ECE 0.17 and 0.13; pitch 0.03). Class weights inflate
   rare-class probabilities. This matters for any gate or threshold built on them.
7. **Uncertainty is wide.** Main score ±0.04; single tasks ±0.06 to ±0.08; murmur-only scores ±0.10. Any change smaller than about
   0.04 on the main score cannot be told apart from noise on one partition.
8. **Exploratory flag:** murmur children who are male are described worse than female in every task on primary
   (grading right class 0.65 vs 0.83; about 60 children each). Not tested for significance; may be chance or a confounder
   (age, grade mix). Worth one check before any claim.

## 4. What this suggests trying (feeds `docs/decisions.md` D52)

- One shared murmur/no-murmur decision from the dedicated presence head for all tasks (fixes item 1).
- Calibrate before deciding (bias-corrected temperature scaling on inner out-of-fold probabilities) and use the balanced-accuracy
  rule p(y|x)/π(y) once, not twice (items 1, 6).
- Average the top setups instead of picking one per fold (item 5).
- Features aimed at the swaps in item 2 (systolic envelope shape and duration relative to the S1-S2 gap) only if the literature
  gives a concrete definition not already in the 155-feature physics block.
