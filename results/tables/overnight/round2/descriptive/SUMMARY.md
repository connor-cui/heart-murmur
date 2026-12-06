# Round 2 descriptive analyses on saved D46 predictions (D50)

Descriptive only: none of these numbers is used to choose a model. Written by `code/analysis/overnight/round2/oof_analyses.py`; every number below is copied from the file named beside it (all in `results/tables/overnight/round2/descriptive/`). 'C-simple' = the grid's C-simple reference cell with the D42 finder (argmax of its outer-test probabilities); 'search' = the nested deployable D46 search. Records: 598 (568 children). Nothing was refitted.

## 1. Murmur-only / detection split

Source: `murmur_only_scores.csv`, `detection_recall.csv`, `murmur_only_bootstrap.json`.

| partition | model | main score | murmur-only (mean of 4) | detection recall Normal / murmur (presence head) | detection recall Normal / murmur (grading head) |
|---|---|---|---|---|---|
| primary | csimple | 0.647 | 0.550 | 0.946 / 0.866 | 0.888 / 0.832 |
| primary | search | 0.665 | 0.559 | no presence head | 0.916 / 0.849 |
| rep1 | csimple | 0.643 | 0.545 | 0.955 / 0.857 | 0.908 / 0.849 |
| rep1 | search | 0.691 | 0.589 | no presence head | 0.918 / 0.866 |
| rep2 | csimple | 0.636 | 0.526 | 0.953 / 0.849 | 0.935 / 0.824 |
| rep2 | search | 0.686 | 0.587 | no presence head | 0.942 / 0.832 |
| rep3 | csimple | 0.673 | 0.585 | 0.948 / 0.874 | 0.946 / 0.773 |
| rep3 | search | 0.660 | 0.555 | no presence head | 0.912 / 0.832 |

Detection counts (presence labels): n Normal = 465, n murmur = 119. Per-task murmur-only recall, the share of murmur records predicted Normal ('missed') and the share given the wrong murmur type are in `murmur_only_scores.csv`; detection from each task head is in `detection_recall.csv`.

Errors on murmur records, mean over the 4 tasks and 4 partitions (`murmur_only_scores.csv`):

- csimple: share predicted Normal 0.176, share wrong murmur type 0.285.
- search: share predicted Normal 0.164, share wrong murmur type 0.298.

Paired bootstrap, search − C-simple, murmur-only scale (`murmur_only_bootstrap.json`):

| partition | difference | 95% interval | 90% interval |
|---|---|---|---|
| primary | 0.009 | [-0.031, 0.052] | [-0.024, 0.045] |
| rep1 | 0.044 | [0.006, 0.085] | [0.012, 0.078] |
| rep2 | 0.060 | [0.023, 0.100] | [0.028, 0.094] |
| rep3 | -0.030 | [-0.076, 0.014] | [-0.069, 0.008] |

Check: the same bootstrap code reproduces each partition's saved D46 main-score contrast (`check_*` fields in the JSON).

## 2. Per-class recall with Wilson 95% intervals

Source: `per_class_recall_wilson.csv` (all tasks, both models, every partition). Primary partition shown:

| task | class | n | C-simple recall [Wilson 95%] | search recall [Wilson 95%] |
|---|---|---|---|---|
| grading | Normal | 465 | 0.888 [0.856, 0.914] | 0.916 [0.887, 0.938] |
| grading | Soft | 73 | 0.589 [0.474, 0.695] | 0.712 [0.600, 0.803] |
| grading | Loud | 46 | 0.870 [0.743, 0.939] | 0.870 [0.743, 0.939] |
| timing | Normal | 465 | 0.944 [0.919, 0.962] | 0.961 [0.940, 0.975] |
| timing | Early | 41 | 0.683 [0.530, 0.804] | 0.683 [0.530, 0.804] |
| timing | Mid | 12 | 0.333 [0.138, 0.609] | 0.583 [0.320, 0.807] |
| timing | Holo | 65 | 0.538 [0.419, 0.654] | 0.462 [0.346, 0.581] |
| shape | Normal | 465 | 0.953 [0.929, 0.969] | 0.942 [0.917, 0.960] |
| shape | Decrescendo | 24 | 0.375 [0.212, 0.573] | 0.458 [0.279, 0.649] |
| shape | Diamond | 22 | 0.636 [0.430, 0.803] | 0.682 [0.473, 0.836] |
| shape | Plateau | 72 | 0.347 [0.248, 0.462] | 0.292 [0.199, 0.405] |
| pitch | Normal | 465 | 0.845 [0.809, 0.875] | 0.940 [0.914, 0.958] |
| pitch | Low | 55 | 0.618 [0.486, 0.735] | 0.564 [0.433, 0.686] |
| pitch | Medium | 33 | 0.545 [0.380, 0.702] | 0.515 [0.352, 0.675] |
| pitch | High | 31 | 0.839 [0.674, 0.929] | 0.903 [0.751, 0.967] |
| quality | Normal | 465 | 0.905 [0.875, 0.929] | 0.951 [0.927, 0.967] |
| quality | Blowing | 53 | 0.491 [0.361, 0.621] | 0.491 [0.361, 0.621] |
| quality | Harsh | 65 | 0.631 [0.509, 0.738] | 0.554 [0.433, 0.668] |
| presence | Normal | 465 | 0.946 [0.922, 0.963] | n/a |
| presence | Murmur | 119 | 0.866 [0.793, 0.916] | n/a |

## 3. Bayesian correlated t-test (search − C-simple, 20 fold differences)

Source: `bayes_correlated_ttest.json` (per-fold scores in `fold_differences.csv`). rho = 0.2.

| scale | ROPE | mean difference | SD | P(left: search worse) | P(in ROPE) | P(right: search better) |
|---|---|---|---|---|---|---|
| main score (as asked) | ±0.03 | 0.022 | 0.039 | 0.013 | 0.623 | 0.365 |
| main score (D50 ROPE, sensitivity) | ±0.04 | 0.022 | 0.039 | 0.005 | 0.783 | 0.213 |
| murmur-only (extra) | ±0.04 | 0.016 | 0.055 | 0.038 | 0.740 | 0.222 |

## 4. Calibration of C-simple's presence probabilities

Source: `calibration_presence.csv` (reliability bins in `calibration_reliability_table.csv`, fitted temperatures in `calibration_temperatures.csv`).

| partition | version | ECE (15 bins, P(murmur)) | top-label ECE | Brier | log loss | mean P(murmur) | observed murmur share | recall Normal / murmur at 0.5 |
|---|---|---|---|---|---|---|---|---|
| primary | raw | 0.127 | 0.100 | 0.070 | 0.259 | 0.329 | 0.204 | 0.946 / 0.866 |
| primary | prior_corrected | 0.037 | 0.032 | 0.050 | 0.183 | 0.204 | 0.204 | 0.987 / 0.714 |
| primary | prior_corrected_temperature | 0.031 | 0.024 | 0.051 | 0.179 | 0.180 | 0.204 | 0.987 / 0.714 |
| rep1 | raw | 0.124 | 0.097 | 0.066 | 0.245 | 0.322 | 0.204 | 0.955 / 0.857 |
| rep1 | prior_corrected | 0.042 | 0.034 | 0.049 | 0.173 | 0.203 | 0.204 | 0.987 / 0.714 |
| rep1 | prior_corrected_temperature | 0.033 | 0.027 | 0.050 | 0.169 | 0.184 | 0.204 | 0.987 / 0.714 |
| rep2 | raw | 0.132 | 0.105 | 0.068 | 0.253 | 0.333 | 0.204 | 0.953 / 0.849 |
| rep2 | prior_corrected | 0.056 | 0.042 | 0.048 | 0.173 | 0.205 | 0.204 | 0.989 / 0.723 |
| rep2 | prior_corrected_temperature | 0.037 | 0.029 | 0.049 | 0.168 | 0.183 | 0.204 | 0.989 / 0.723 |
| rep3 | raw | 0.108 | 0.081 | 0.065 | 0.236 | 0.312 | 0.204 | 0.948 / 0.874 |
| rep3 | prior_corrected | 0.035 | 0.031 | 0.049 | 0.171 | 0.202 | 0.204 | 0.989 / 0.739 |
| rep3 | prior_corrected_temperature | 0.029 | 0.026 | 0.050 | 0.170 | 0.187 | 0.204 | 0.989 / 0.739 |

Fitted temperatures (20 folds): min 0.674, median 0.849, max 0.897 (`calibration_temperatures.csv`).

## 5. Conformal prediction sets (C-simple)

Source: `conformal_summary.csv`, `conformal_per_class.csv`. Calibration 'other folds' = cross-conformal by outer fold as asked (other four folds' outer-test probabilities); 'own inner OOF' = extra variant, fold k's own inner out-of-fold probabilities. Mean over the 4 partitions; per-fold coverage range = min and max over the 20 partition x fold cells:

| task | calibration | alpha | score | marginal coverage | per-fold coverage range | mean set size | share empty | share full |
|---|---|---|---|---|---|---|---|---|
| grading | other folds | 0.1 | standard | 0.900 | [0.810, 0.966] | 1.055 | 0.007 | 0.000 |
| grading | other folds | 0.1 | prior_adjusted | 0.891 | [0.761, 0.983] | 1.670 | 0.000 | 0.145 |
| grading | other folds | 0.2 | standard | 0.773 | [0.479, 0.940] | 0.848 | 0.152 | 0.000 |
| grading | other folds | 0.2 | prior_adjusted | 0.771 | [0.325, 0.966] | 1.455 | 0.000 | 0.058 |
| grading | own inner OOF | 0.1 | standard | 0.895 | [0.838, 0.940] | 1.046 | 0.011 | 0.000 |
| grading | own inner OOF | 0.1 | prior_adjusted | 0.903 | [0.829, 0.957] | 1.672 | 0.000 | 0.161 |
| grading | own inner OOF | 0.2 | standard | 0.807 | [0.701, 0.880] | 0.886 | 0.115 | 0.000 |
| grading | own inner OOF | 0.2 | prior_adjusted | 0.806 | [0.658, 0.897] | 1.508 | 0.012 | 0.119 |
| timing | other folds | 0.1 | standard | 0.895 | [0.769, 0.949] | 1.151 | 0.009 | 0.000 |
| timing | other folds | 0.1 | prior_adjusted | 0.874 | [0.556, 0.983] | 2.310 | 0.000 | 0.235 |
| timing | other folds | 0.2 | standard | 0.756 | [0.274, 0.931] | 0.861 | 0.157 | 0.000 |
| timing | other folds | 0.2 | prior_adjusted | 0.752 | [0.248, 0.957] | 2.094 | 0.000 | 0.099 |
| timing | own inner OOF | 0.1 | standard | 0.896 | [0.845, 0.949] | 1.172 | 0.003 | 0.000 |
| timing | own inner OOF | 0.1 | prior_adjusted | 0.902 | [0.829, 0.974] | 2.282 | 0.000 | 0.291 |
| timing | own inner OOF | 0.2 | standard | 0.804 | [0.675, 0.897] | 0.952 | 0.114 | 0.000 |
| timing | own inner OOF | 0.2 | prior_adjusted | 0.806 | [0.658, 0.923] | 2.127 | 0.038 | 0.232 |
| shape | other folds | 0.1 | standard | 0.903 | [0.863, 0.940] | 1.305 | 0.000 | 0.003 |
| shape | other folds | 0.1 | prior_adjusted | 0.875 | [0.564, 0.966] | 2.232 | 0.000 | 0.172 |
| shape | other folds | 0.2 | standard | 0.768 | [0.364, 0.915] | 0.908 | 0.116 | 0.000 |
| shape | other folds | 0.2 | prior_adjusted | 0.762 | [0.231, 0.949] | 1.978 | 0.001 | 0.055 |
| shape | own inner OOF | 0.1 | standard | 0.898 | [0.845, 0.940] | 1.265 | 0.000 | 0.000 |
| shape | own inner OOF | 0.1 | prior_adjusted | 0.911 | [0.863, 0.957] | 2.230 | 0.000 | 0.222 |
| shape | own inner OOF | 0.2 | standard | 0.799 | [0.735, 0.855] | 0.950 | 0.093 | 0.000 |
| shape | own inner OOF | 0.2 | prior_adjusted | 0.816 | [0.701, 0.889] | 2.025 | 0.018 | 0.175 |
| pitch | other folds | 0.1 | standard | 0.903 | [0.836, 0.966] | 1.235 | 0.000 | 0.000 |
| pitch | other folds | 0.1 | prior_adjusted | 0.898 | [0.812, 0.966] | 1.765 | 0.000 | 0.001 |
| pitch | other folds | 0.2 | standard | 0.798 | [0.698, 0.889] | 0.955 | 0.047 | 0.000 |
| pitch | other folds | 0.2 | prior_adjusted | 0.795 | [0.684, 0.923] | 1.552 | 0.000 | 0.000 |
| pitch | own inner OOF | 0.1 | standard | 0.911 | [0.838, 0.974] | 1.263 | 0.000 | 0.000 |
| pitch | own inner OOF | 0.1 | prior_adjusted | 0.902 | [0.761, 0.957] | 1.772 | 0.000 | 0.000 |
| pitch | own inner OOF | 0.2 | standard | 0.793 | [0.658, 0.871] | 0.961 | 0.052 | 0.000 |
| pitch | own inner OOF | 0.2 | prior_adjusted | 0.792 | [0.684, 0.871] | 1.533 | 0.002 | 0.000 |
| quality | other folds | 0.1 | standard | 0.900 | [0.835, 0.975] | 1.155 | 0.000 | 0.002 |
| quality | other folds | 0.1 | prior_adjusted | 0.898 | [0.769, 0.991] | 1.883 | 0.000 | 0.232 |
| quality | other folds | 0.2 | standard | 0.797 | [0.667, 0.915] | 0.901 | 0.102 | 0.000 |
| quality | other folds | 0.2 | prior_adjusted | 0.786 | [0.525, 0.966] | 1.646 | 0.002 | 0.093 |
| quality | own inner OOF | 0.1 | standard | 0.900 | [0.855, 0.932] | 1.144 | 0.000 | 0.002 |
| quality | own inner OOF | 0.1 | prior_adjusted | 0.915 | [0.872, 0.966] | 1.911 | 0.000 | 0.258 |
| quality | own inner OOF | 0.2 | standard | 0.801 | [0.709, 0.872] | 0.916 | 0.093 | 0.000 |
| quality | own inner OOF | 0.2 | prior_adjusted | 0.806 | [0.667, 0.880] | 1.687 | 0.007 | 0.162 |

C-simple used more than one distinct setup across the 5 outer folds in 20 of 20 partition x task cells (`csimple_chosen_setups.csv`).

Per-class coverage, calibration 'other folds' (as asked), mean over the 4 partitions (`conformal_per_class.csv`); 'flag' = fewer calibration records than 1/alpha − 1 in at least one fold (no class-conditional guarantee possible):

| task | class | n | alpha | coverage (standard) | coverage (prior-adjusted) | flag |
|---|---|---|---|---|---|---|
| grading | Normal | 465 | 0.1 | 0.938 | 0.877 | no |
| grading | Normal | 465 | 0.2 | 0.816 | 0.731 | no |
| grading | Soft | 73 | 0.1 | 0.654 | 0.932 | no |
| grading | Soft | 73 | 0.2 | 0.455 | 0.904 | no |
| grading | Loud | 46 | 0.1 | 0.908 | 0.967 | no |
| grading | Loud | 46 | 0.2 | 0.848 | 0.962 | no |
| timing | Normal | 465 | 0.1 | 0.954 | 0.878 | no |
| timing | Normal | 465 | 0.2 | 0.818 | 0.730 | no |
| timing | Early | 41 | 0.1 | 0.774 | 0.951 | no |
| timing | Early | 41 | 0.2 | 0.518 | 0.945 | no |
| timing | Mid | 12 | 0.1 | 0.583 | 0.792 | no |
| timing | Mid | 12 | 0.2 | 0.438 | 0.729 | no |
| timing | Holo | 65 | 0.1 | 0.608 | 0.812 | no |
| timing | Holo | 65 | 0.2 | 0.519 | 0.792 | no |
| shape | Normal | 465 | 0.1 | 0.975 | 0.882 | no |
| shape | Normal | 465 | 0.2 | 0.867 | 0.749 | no |
| shape | Decrescendo | 24 | 0.1 | 0.635 | 0.917 | no |
| shape | Decrescendo | 24 | 0.2 | 0.396 | 0.906 | no |
| shape | Diamond | 22 | 0.1 | 0.727 | 0.864 | no |
| shape | Diamond | 22 | 0.2 | 0.602 | 0.841 | no |
| shape | Plateau | 72 | 0.1 | 0.580 | 0.819 | no |
| shape | Plateau | 72 | 0.2 | 0.302 | 0.774 | no |
| pitch | Normal | 465 | 0.1 | 0.934 | 0.885 | no |
| pitch | Normal | 465 | 0.2 | 0.842 | 0.757 | no |
| pitch | Low | 55 | 0.1 | 0.718 | 0.959 | no |
| pitch | Low | 55 | 0.2 | 0.523 | 0.950 | no |
| pitch | Medium | 33 | 0.1 | 0.765 | 0.909 | no |
| pitch | Medium | 33 | 0.2 | 0.606 | 0.909 | no |
| pitch | High | 31 | 0.1 | 0.911 | 0.968 | no |
| pitch | High | 31 | 0.2 | 0.815 | 0.960 | no |
| quality | Normal | 465 | 0.1 | 0.960 | 0.895 | no |
| quality | Normal | 465 | 0.2 | 0.880 | 0.761 | no |
| quality | Blowing | 53 | 0.1 | 0.599 | 0.910 | no |
| quality | Blowing | 53 | 0.2 | 0.349 | 0.887 | no |
| quality | Harsh | 65 | 0.1 | 0.719 | 0.908 | no |
| quality | Harsh | 65 | 0.2 | 0.569 | 0.888 | no |

Flagged rows in `conformal_per_class.csv` (both calibration sources): 0. Smallest calibration count of any class in any fold: 9 (threshold 1/alpha − 1 = 9 at alpha 0.1, 4 at alpha 0.2).


## 6. Selective classification (C-simple, confidence = max probability)

Source: `selective_aurc_augrc.csv`, `selective_at_coverage.csv` (full curves in `selective_risk_coverage_curves.csv`). Mean over the 4 partitions:

| task | error rate at full coverage | AURC | AUGRC |
|---|---|---|---|
| grading | 0.124 | 0.051 | 0.034 |
| timing | 0.146 | 0.078 | 0.046 |
| shape | 0.177 | 0.093 | 0.050 |
| pitch | 0.179 | 0.077 | 0.051 |
| quality | 0.150 | 0.063 | 0.039 |

Macro recall of kept records and share of each class's records kept, mean over the 4 partitions (`selective_at_coverage.csv`):

| grading: coverage | macro recall of kept | share of Normal kept | share of Soft kept | share of Loud kept |
|---|---|---|---|---|
| 1.0 | 0.801 | 1.000 | 1.000 | 1.000 |
| 0.9 | 0.821 | 0.908 | 0.815 | 0.962 |
| 0.8 | 0.849 | 0.817 | 0.640 | 0.902 |
| 0.7 | 0.857 | 0.713 | 0.510 | 0.875 |

| timing: coverage | macro recall of kept | share of Normal kept | share of Early kept | share of Mid kept | share of Holo kept |
|---|---|---|---|---|---|
| 1.0 | 0.635 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.9 | 0.656 | 0.899 | 0.817 | 0.938 | 0.954 |
| 0.8 | 0.670 | 0.803 | 0.695 | 0.833 | 0.850 |
| 0.7 | 0.679 | 0.703 | 0.579 | 0.833 | 0.746 |

| shape: coverage | macro recall of kept | share of Normal kept | share of Decrescendo kept | share of Diamond kept | share of Plateau kept |
|---|---|---|---|---|---|
| 1.0 | 0.568 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.9 | 0.584 | 0.916 | 0.854 | 0.943 | 0.806 |
| 0.8 | 0.617 | 0.835 | 0.615 | 0.864 | 0.625 |
| 0.7 | 0.652 | 0.745 | 0.427 | 0.784 | 0.486 |

| pitch: coverage | macro recall of kept | share of Normal kept | share of Low kept | share of Medium kept | share of High kept |
|---|---|---|---|---|---|
| 1.0 | 0.729 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.9 | 0.748 | 0.914 | 0.818 | 0.871 | 0.879 |
| 0.8 | 0.750 | 0.822 | 0.695 | 0.682 | 0.815 |
| 0.7 | 0.756 | 0.737 | 0.518 | 0.462 | 0.726 |

| quality: coverage | macro recall of kept | share of Normal kept | share of Blowing kept | share of Harsh kept |
|---|---|---|---|---|
| 1.0 | 0.668 | 1.000 | 1.000 | 1.000 |
| 0.9 | 0.689 | 0.917 | 0.802 | 0.865 |
| 0.8 | 0.685 | 0.841 | 0.575 | 0.700 |
| 0.7 | 0.706 | 0.753 | 0.420 | 0.565 |


## 7. Label ceiling on children recorded twice

Source: `label_ceiling_kappa.csv`. Children with two records in the cohort: 30. n pairs per task = pairs where both records are labelled. Kappa with child-level bootstrap 95% interval; prediction rows are the mean of the 4 partitions' point kappas (per-partition values and intervals in the CSV).

| task | n pairs | label A vs B | C-simple pred vs other label (A→B / B→A) | C-simple pred A vs pred B | search pred vs other label (A→B / B→A) | search pred A vs pred B |
|---|---|---|---|---|---|---|
| grading | 29 | 0.709 [0.473, 0.908] | 0.595 / 0.750 | 0.639 | 0.577 / 0.721 | 0.675 |
| timing | 29 | 0.663 [0.436, 0.866] | 0.576 / 0.641 | 0.750 | 0.567 / 0.626 | 0.697 |
| shape | 29 | 0.556 [0.327, 0.774] | 0.584 / 0.553 | 0.699 | 0.550 / 0.626 | 0.696 |
| pitch | 29 | 0.457 [0.250, 0.663] | 0.540 / 0.488 | 0.511 | 0.521 / 0.550 | 0.560 |
| quality | 28 | 0.570 [0.323, 0.820] | 0.464 / 0.639 | 0.648 | 0.527 / 0.715 | 0.653 |
| presence | 29 | 0.861 [0.652, 1.000] | 0.828 / 0.807 | 0.744 | n/a / n/a | n/a |

Raw agreement and the number of bootstrap draws where kappa was undefined are in the CSV.

