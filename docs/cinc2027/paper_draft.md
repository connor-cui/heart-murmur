# Describing Children's Heart Murmurs with Simple Models: A Repeated, Pre-Declared Evaluation on Public Data

Draft 1, 2026-12-15, for a 4-page CinC paper. Not submitted. [Brackets] mark missing results or facts to check. Every number comes from `docs/decisions.md` or `results/tables/`.

## 1. Introduction

A heart murmur is the sound of turbulent blood flow. Many children have harmless ones, and a few have murmurs caused by a heart defect. Doctors describe a murmur by its timing, shape, pitch, quality and loudness, and that description helps decide who needs an echocardiogram. Most published models stop earlier, at whether a murmur is present.

The public CirCor DigiScope dataset includes these descriptions [1], but it has only about 120 children with murmurs, and some classes have 12 to 24. With numbers that small, a lucky split or a setting tuned on the test fold can look like progress. I ask two questions. How well can a small model describe a murmur from four chest positions? Which additions still help when the test is repeated on new splits and the success rule is fixed in advance?

## 2. Data

CirCor's public part has 942 records from two screening campaigns in Brazil, recorded at 4,000 Hz. Records that belong to the same child were linked, which gives 872 children. The test cohort is the 598 records (568 children) with all four positions: aortic, pulmonary, tricuspid and mitral. The other 344 records are used only for training.

| Task | Normal | Murmur classes |
|---|---|---|
| Timing | 465 | Early 41, Mid 12, Holo 65 |
| Shape | 465 | Decrescendo 24, Diamond 22, Plateau 72 |
| Pitch | 465 | Low 55, Medium 33, High 31 |
| Quality | 465 | Blowing 53, Harsh 65 |

Three classes with one child each were removed. A missing label was left missing and never counted as normal. One person labeled all the murmurs, so the labels have no measure of agreement between experts. Grade is left out of the main score because it mostly follows how many positions carry the murmur: a rule using only that count scores 0.886.

## 3. Methods

**Features.** Each recording was high-pass filtered at 20 Hz and scaled to its peak. A spectrogram (40 ms windows, 5 ms steps) was summed into 8 bands from 25 to 2,000 Hz. Using the dataset's heartbeat marks, every beat was divided into 26 phases: 3 for the first heart sound, 12 for systole, 3 for the second sound and 8 for diastole. The same phase bin therefore means the same moment at any heart rate. Each value was stored as a level and as a level relative to that beat's own heart sounds. The median and interquartile range over beats, plus three summary values, give 835 features per position and 3,340 per child.

**Linear model.** For each task, inner cross-validation chose among 17 setups: logistic regression with an L2 or L1 penalty, partial least squares followed by logistic regression, and principal components followed by linear discriminant analysis.

**Multi-task network.** The second model uses the mean and maximum of the features over whichever positions a child has, plus the position count, so records with missing positions can train it. The 256 features that best separate murmur from no murmur in the training children were kept. Each of six tasks starts from a fixed linear model. A shared layer of 64 units, whose output starts at zero, learns a correction to it. A missing label adds nothing to the loss. Ten random starts were averaged.

**Combined model.** The two models' probabilities were averaged with equal weight.

**Evaluation.** Testing used five outer folds and four inner folds. All records of a child stayed in one fold, and every choice was made on inner folds. The whole procedure was repeated on five splits. The main score is recall averaged over a task's classes, then over the four tasks. Chance is 0.271. Gains were tested with a paired bootstrap over children (2,000 resamples). A change counted as better only if the 95% interval stayed above zero on all five splits. Each comparison and rule was written down and committed before its result was read.

## 4. Results

| Model | Timing | Shape | Pitch | Quality | Main score |
|---|---|---|---|---|---|
| Published recipe, rebuilt (one split) | 0.387 | 0.445 | 0.478 | 0.515 | 0.456 |
| Linear model (mean of 5 splits) | 0.603 | 0.598 | 0.735 | 0.613 | 0.637 |
| Combined model (mean of 5 splits) | 0.678 | 0.680 | 0.768 | 0.639 | 0.691 |

[Run the published recipe on all five splits so the rows match.]

The combined model beat the linear model on every split, by +0.042 [+0.012, +0.074], +0.055 [+0.029, +0.081], +0.048 [+0.024, +0.072], +0.055 [+0.026, +0.085] and +0.070 [+0.044, +0.099]. It was the only one of 14 changes tested in that round to pass. I then fixed the model, wrote down one last test and made a sixth split. The gain there was +0.063 [+0.036, +0.092].

| Change to the linear model | Mean gain | Splits with interval above zero |
|---|---|---|
| Combined model | +0.054 | 5 of 5 |
| Multi-task network alone | +0.054 | 3 of 5 |
| All 942 records, pooled features | +0.031 | 2 of 5 |
| TabICL, a pretrained tabular model | +0.029 | 0 of 5 |
| Small CNN | -0.041 | 0 of 5 |
| Small CNN, pretrained on outside recordings | -0.040 | 0 of 5 |

About 16% of murmurs were still called normal. Recall was lowest for Blowing (0.39), Plateau (0.43) and Mid (0.50, from 12 children).

## 5. Discussion

- Incomplete records and several labels at once helped, while outside recordings did not. A classifier could tell every outside dataset from CirCor almost perfectly (AUROC 0.998 or higher), including one made with the same stethoscope model.
- On 29 children seen twice, the linear model agreed with the labels about as well as the labels agreed with themselves at the other visit. The intervals are wide (about ±0.22), and a murmur can change between visits.
- Limits: the splits reuse the same 568 children, the model has not seen a new hospital, one person made the labels, and the combined model has only been tested with the dataset's own heartbeat marks. [Trained beat finder: pending.]
- Many changes were tried on the same children. The pre-set rule and the sixth split reduce the risk of a lucky result, but do not remove it.

## References (to complete)
1. Oliveira J, et al. The CirCor DigiScope dataset: from murmur detection to murmur classification. IEEE J Biomed Health Inform 2022.
2. Nogueira et al. arXiv 2611.03654. [Baseline recipe; check final citation.]
3. Springer DB, Tarassenko L, Clifford GD. Logistic regression-HSMM-based heart sound segmentation. IEEE Trans Biomed Eng 2016.

**AI help:** [I write this statement myself, following CinC's policy.]
