# Round 2 (D50) of the CirCor murmur project, and the inventory of recommended-but-untested methods

All paths are relative to the project root `D:/Connor's_Drive/heart-murmur/`. Abbreviations used throughout:
- **MO** = murmur-only mean macro recall. Per task, it is the mean recall over the murmur classes among children whose true label is a murmur class (a Normal prediction counts as a miss), averaged over timing, shape, pitch and quality.
- **main** = main score (UMS), the mean macro recall over timing, shape, pitch and quality including the Normal class.
- **P / r1 / r2 / r3** = the partitions primary, rep1, rep2 and rep3. They are the same 568 children (598 records) split differently.

## Q1. Round 2: exactly what was run (cells, contrasts, verdicts, per-task effects)

### Takeaway
Both confirmatory contrasts were Inconclusive, so the named model stays C-simple. C1 (murmur-only heads − all-children heads) was negative on all four partitions, mainly through timing and pitch. C2 (+155 physics descriptors) was positive on all four, with shape up on every partition, but its 97.5% lower bound cleared 0 only on primary. Three exploratory or descriptive signals were consistent: R0's hard gate + τ1.5 on C-simple's own cell, joint timing×shape decoding on R0, and the TabICL head (R3). R3 beat R1 on all four partitions, almost entirely through timing, and its main score (0.680-0.728) is the highest of any Round 2 cell. All of these are post hoc and name no model.

### Cited Findings

**Design (declared before any Round 2 result)**
- **Why D50 was run.** The audit found most remaining errors are wrong-type, not missed murmurs. Every attribute head, and the D46 presence gates, was trained on all children, about 80% Normal. Round 2 was kept small on purpose to limit winner's-curse optimism, which was measured at +0.044 on the D46 null — [docs/decisions.md D50](docs/decisions.md)
- **Shared setup.** The reference is the grid's frozen C-simple copy (`code/analysis/overnight/grid/csimple_ref.py`). Cohort, partitions (P, r1, r2, r3) and outer/inner folds are the same as D46. Features come from the D42 trained finder (`plain_<partition>__none`) — [docs/decisions.md D50](docs/decisions.md)
- **R0 (reference).** C-simple's saved D46 cell. Attribute probabilities get a prior shift τ = 1.5 (score = log p − 0.5 log π, π = class frequencies of the outer-training children). A hard gate follows: Normal if the same cell's raw P(murmur) < 0.5, else the best murmur class. No refit — [docs/decisions.md D50](docs/decisions.md); [code/analysis/overnight/round2/cells.py](code/analysis/overnight/round2/cells.py) `predictions()`
- **R1 (new).**
  - Same presence model and gate as R0.
  - Timing, shape, pitch and quality heads use C-simple's 17-setup menu: L2-LR C ∈ {0.0003, 0.001, 0.003, 0.01, 0.03, 0.1}; L1-LR C ∈ {0.01, 0.03, 0.1, 0.3}; PLS-DA+LR k ∈ {2, 4, 8, 16}; PCA+LDA k ∈ {16, 32, 64}.
  - The heads are fitted only on outer-training children whose true label is a murmur class.
  - Selection is pooled inner macro recall over the murmur classes, on one inner split (`inner_split(k, 0)`), with ties going to the earlier setup.
  - The prior shift τ = 1.5 uses murmur-class frequencies.
  - Sources: [code/analysis/overnight/grid/csimple_ref.py](code/analysis/overnight/grid/csimple_ref.py) lines 25-30; [cells.py](code/analysis/overnight/round2/cells.py) `murmur_head_cell()`
- **R2 (new).** R1 with the 155-column physics block concatenated to C-simple's 3,340 features. They are standardised together and run through the same menu. The presence model and gate are unchanged — [docs/decisions.md D50](docs/decisions.md); [cells.py](code/analysis/overnight/round2/cells.py)
- **Physics block: 31 label-free descriptors per spot × 4 spots, plus a copy of the loudest spot = 155** — [cells.py](code/analysis/overnight/round2/cells.py) `physics_recording()`, `physics_child()`; [docs/decisions.md D50](docs/decisions.md)
  - **Source data.** `env_sys` and `env_dia` are log-energy envelopes with 32 points per beat, taken as the median over beats, in three bands: 25-150, 150-400 and 400-800 Hz.
  - **Excess curve.** Per band, e(t) = systolic envelope minus that band's diastolic floor, on systolic points 2-29 (28 points). The floor is the median of diastolic points 8-23.
  - **Nine per band (×3 bands = 27):**
    1. mean excess
    2. max excess
    3. peak position (argmax / 27)
    4. fraction of points with e > 6 dB (murmur duration)
    5. onset (first point > 6 dB; 1.0 if none)
    6. offset (last point > 6 dB; 0.0 if none)
    7. early-third minus late-third mean (decrescendo > 0, crescendo < 0)
    8. linear coefficient of a quadratic fit of e on normalised time
    9. quadratic coefficient of that fit (negative for diamond)
  - **Four spectral (from the 8-band × 26-phase-bin absolute-dB median matrix).** First, per-band systolic excess = mean of systole bins 3-14 minus mean of diastole bins 18-25. Then:
    1. excess-weighted spectral centroid
    2. high-frequency limit: centre of the highest band with excess ≥ 6 dB (after Noponen et al. 2007)
    3. spectral flatness of the linear excess over bands 1-6
    4. excess-weighted bandwidth (spread)
  - **Spot pooling.** Each spot's values are averaged over that child's recordings at the spot.
  - **Loudest spot.** The spot with the largest mean 150-400 Hz excess (column index 9).
  - **Fixed thresholds.** The 6 dB threshold is fixed and nothing is fitted, so the block is cacheable as `data/interim/overnight/frontend/plain_<p>__none.physics.npy`.
- **R3 (exploratory, conditional on TabICL installing without changing numpy, scipy, pandas or scikit-learn).** It reached its install condition: tabicl 2.2.1 installed with those packages unchanged — [docs/decisions.md D50 result](docs/decisions.md); [code/analysis/overnight/round2/r3_tabicl.py](code/analysis/overnight/round2/r3_tabicl.py)
  - It keeps R1's hurdle: same gate, murmur-only training children, τ = 1.5 on murmur-class frequencies.
  - The head is TabICLClassifier (defaults, random_state = 0, CPU).
  - It has 95 features: PCA-64 of the standardised 3,340 C-simple features, with scaler and PCA fitted on all outer-training children (label-free), plus the 31 loudest-spot physics descriptors.
  - No inner menu.
- **T (exploratory, no refit).** For gate-positive children, the (timing, shape) pair maximising log p(t) + log p(s) + λ·PMI(t, s) is chosen.
  - p = prior-shifted, softmaxed murmur-class probabilities.
  - PMI = log P(t,s)/(P(t)P(s)) over the 3×3 murmur classes, add-one smoothed, from outer-training children.
  - λ ∈ {0, 0.5, 1} is chosen per outer fold on pooled inner out-of-fold MO (ties go to the smallest λ).
  - It is applied to R0 and R1 — [code/analysis/overnight/round2/joint_decoding.py](code/analysis/overnight/round2/joint_decoding.py)
  - The literature report proposed log π̂(t,s) (joint frequency) and also pitch×grade decoding. The implementation uses PMI and does timing×shape only — [Murmur method combinations and new methods.md](agents/literature/reports/Murmur%20method%20combinations%20and%20new%20methods.md)
- **Decision rule (Bonferroni over 2 contrasts)** — [docs/decisions.md D50](docs/decisions.md)
  - **Better:** the 97.5% two-sided lower bound is > 0 on all 4 partitions.
  - **Equivalent:** the 90% CI is inside ±0.04 on all 4.
  - **Harm flag:** any task's MO change has its 97.5% upper bound < 0 on ≥ 2 partitions.
  - **Inconclusive:** otherwise.
  - Statistics: paired stratified child bootstrap (2,000 draws, seed 0). Descriptive alongside it: a Bayesian correlated t-test on the 20 fold differences (ρ = 0.2, ROPE ±0.04).
  - Naming rule: R2 if C2 is Better; else R1 if C1 is Better; else C-simple.
- **Stated prior.** With plausible effects of 0 to +0.06 MO against an MDD of about 0.055-0.08, both contrasts were expected to be Inconclusive — [docs/decisions.md D50](docs/decisions.md)

**Confirmatory results.** Sources: [results/tables/overnight/round2/cells/round2_contrasts.csv](results/tables/overnight/round2/cells/round2_contrasts.csv) and [.json](results/tables/overnight/round2/cells/round2_contrasts.json).

| Partition | C1 = R1−R0, MO [97.5% CI] | C1 MO 90% CI | C1 main [95% CI] | C2 = R2−R1, MO [97.5% CI] | C2 MO 90% CI | C2 main [95% CI] |
|---|---|---|---|---|---|---|
| primary | −0.038 [−0.080, +0.007] | [−0.069, −0.006] | −0.029 [−0.056, −0.000] | +0.037 [+0.008, +0.069] | [+0.016, +0.060] | +0.028 [+0.010, +0.049] |
| rep1 | −0.021 [−0.068, +0.027] | [−0.056, +0.015] | −0.017 [−0.046, +0.015] | +0.024 [−0.015, +0.065] | [−0.006, +0.054] | +0.018 [−0.008, +0.044] |
| rep2 | −0.033 [−0.076, +0.016] | [−0.066, +0.003] | −0.025 [−0.054, +0.006] | +0.009 [−0.032, +0.052] | [−0.019, +0.040] | +0.008 [−0.019, +0.034] |
| rep3 | −0.016 [−0.069, +0.039] | [−0.057, +0.026] | −0.011 [−0.045, +0.025] | +0.005 [−0.026, +0.034] | [−0.018, +0.026] | +0.004 [−0.016, +0.022] |

- **Verdicts:** C1 Inconclusive (lower bound > 0 on 0 of 4; harm-flag tasks: none). C2 Inconclusive (lower bound > 0 on 1 of 4; harm flags: none). Named model by the D50 rule: "C-simple" — [round2_contrasts.json](results/tables/overnight/round2/cells/round2_contrasts.json) `verdicts`, `named_model_by_D50_rule`
- **Bayesian correlated t-test (20 fold differences, ρ 0.2, ROPE ±0.04)** — [round2_contrasts.json](results/tables/overnight/round2/cells/round2_contrasts.json)
  - C1: mean −0.027; P(left) 0.302, P(ROPE) 0.690, P(right) 0.008.
  - C2: mean +0.018; P(left) 0.001, P(ROPE) 0.902, P(right) 0.097.
- **Per-fold MO differences** — [round2_contrasts.json](results/tables/overnight/round2/cells/round2_contrasts.json) `fold_murmur_only_diffs`

  | Contrast | P | r1 | r2 | r3 |
  |---|---|---|---|---|
  | C1 | −0.111, +0.038, −0.050, +0.040, −0.125 | +0.024, −0.058, −0.012, +0.009, −0.017 | +0.011, −0.084, −0.050, −0.032, −0.007 | −0.052, −0.005, +0.016, −0.013, −0.053 |
  | C2 | +0.080, −0.013, +0.069, +0.009, +0.038 | +0.020, +0.059, −0.034, +0.049, +0.008 | +0.002, +0.013, −0.002, +0.007, +0.025 | −0.026, −0.011, +0.026, +0.006, +0.030 |

**Absolute scores per cell (MO / main).** Computed as the mean of the per-task `a_`/`b_` values in [round2_contrasts.json](results/tables/overnight/round2/cells/round2_contrasts.json); R3 is read directly from [r3_tabicl.csv](results/tables/overnight/round2/cells/r3_tabicl.csv).

| Cell | primary | rep1 | rep2 | rep3 |
|---|---|---|---|---|
| C-simple (argmax, no gate) | 0.550 / 0.647 | 0.545 / 0.643 | 0.526 / 0.636 | 0.585 / 0.673 |
| R0 | 0.584 / 0.683 | 0.576 / 0.679 | 0.578 / 0.680 | 0.572 / 0.673 |
| R1 | 0.546 / 0.654 | 0.555 / 0.663 | 0.545 / 0.654 | 0.555 / 0.663 |
| R2 | 0.583 / 0.682 | 0.579 / 0.681 | 0.555 / 0.662 | 0.560 / 0.666 |
| R3 (TabICL) | 0.580 / 0.680 | 0.602 / 0.698 | 0.593 / 0.691 | 0.644 / 0.728 |
| D46 nested deployable search (for reference) | 0.559 / 0.665 | 0.589 / 0.691 | 0.587 / 0.686 | 0.555 / 0.660 |

The D46 search row is from [results/tables/overnight/round2/descriptive/SUMMARY.md §1](results/tables/overnight/round2/descriptive/SUMMARY.md).

**Per-task MO effects (point estimate [97.5% CI])** — [round2_contrasts.json](results/tables/overnight/round2/cells/round2_contrasts.json), [r3_tabicl.json](results/tables/overnight/round2/cells/r3_tabicl.json)

| Contrast / task | primary | rep1 | rep2 | rep3 |
|---|---|---|---|---|
| C1 timing | −0.142 [−0.210, −0.079] | −0.069 [−0.185, +0.026] | −0.063 [−0.161, +0.049] | −0.001 [−0.150, +0.151] |
| C1 shape | +0.050 [−0.070, +0.182] | +0.042 [−0.064, +0.159] | +0.020 [−0.092, +0.124] | +0.038 [−0.089, +0.165] |
| C1 pitch | −0.062 [−0.133, +0.009] | −0.095 [−0.189, +0.003] | −0.119 [−0.212, −0.011] | −0.044 [−0.129, +0.039] |
| C1 quality | +0.002 [−0.063, +0.068] | +0.038 [−0.042, +0.120] | +0.031 [−0.025, +0.088] | −0.057 [−0.110, −0.008] |
| C2 timing | +0.093 [+0.023, +0.187] | +0.013 [−0.105, +0.137] | −0.064 [−0.157, +0.005] | +0.021 [−0.065, +0.086] |
| C2 shape | +0.032 [−0.040, +0.107] | +0.066 [+0.004, +0.135] | +0.074 [−0.026, +0.185] | +0.038 [−0.005, +0.100] |
| C2 pitch | +0.018 [−0.021, +0.058] | +0.038 [−0.020, +0.097] | +0.053 [−0.025, +0.132] | −0.034 [−0.096, +0.022] |
| C2 quality | +0.004 [−0.037, +0.046] | −0.022 [−0.091, +0.046] | −0.027 [−0.062, +0.000] | −0.006 [−0.047, +0.034] |
| R2−R0 timing | −0.049 | −0.056 | −0.127 [−0.241, −0.016] | +0.019 |
| R2−R0 shape | +0.082 | +0.108 [+0.012, +0.220] | +0.094 | +0.077 |
| R2−R0 pitch | −0.044 | −0.057 | −0.066 | −0.079 |
| R2−R0 quality | +0.006 | +0.015 | +0.004 | −0.063 [−0.120, −0.009] |
| R0−Csimple timing | +0.076 | +0.011 | +0.056 | −0.058 |
| R0−Csimple shape | +0.038 | +0.016 | +0.050 | +0.015 |
| R0−Csimple pitch | +0.011 | +0.053 [+0.002, +0.111] | +0.025 | +0.006 |
| R0−Csimple quality | +0.013 | +0.043 | +0.075 [+0.010, +0.151] | −0.017 |
| R3−R1 timing | +0.185 [+0.045, +0.325] | +0.120 [−0.021, +0.271] | +0.132 [+0.021, +0.232] | +0.212 [+0.093, +0.339] |
| R3−R1 shape | −0.062 | +0.023 | +0.031 | +0.058 |
| R3−R1 pitch | +0.040 | +0.060 | +0.066 | +0.040 |
| R3−R1 quality | −0.028 | −0.016 | −0.038 | +0.044 |

**Exploratory and descriptive contrasts on the full MO scale**

R2 − R0 and R0 − C-simple are from [round2_contrasts.csv](results/tables/overnight/round2/cells/round2_contrasts.csv); the R3 rows are from [r3_tabicl.csv](results/tables/overnight/round2/cells/r3_tabicl.csv).

| Contrast | primary | rep1 | rep2 | rep3 |
|---|---|---|---|---|
| R2 − R0 (exploratory), MO [97.5% CI] | −0.001 [−0.041, +0.041] | +0.003 [−0.042, +0.049] | −0.024 [−0.072, +0.025] | −0.012 [−0.063, +0.042] |
| R2 − R0, main | −0.001 | +0.002 | −0.018 | −0.007 |
| R0 − C-simple (descriptive), MO [97.5% CI] | +0.035 [+0.001, +0.072] | +0.031 [−0.004, +0.068] | +0.052 [+0.011, +0.092] | −0.014 [−0.046, +0.018] |
| R0 − C-simple, main [95% CI] | +0.035 [+0.013, +0.059] | +0.036 [+0.014, +0.061] | +0.044 [+0.017, +0.071] | +0.000 [−0.021, +0.022] |
| R3 − R1, MO [97.5% CI] | +0.034 [−0.026, +0.085] | +0.046 [−0.004, +0.102] | +0.048 [−0.001, +0.096] | +0.088 [+0.031, +0.146] |
| R3 − R0, MO [97.5% CI] | −0.004 [−0.060, +0.050] | +0.026 [−0.026, +0.078] | +0.015 [−0.028, +0.061] | +0.072 [+0.015, +0.130] |
| R3 − R2, MO [97.5% CI] | −0.003 [−0.063, +0.050] | +0.023 [−0.029, +0.073] | +0.038 [−0.005, +0.080] | +0.084 [+0.029, +0.139] |
| R3 − R1, main | +0.026 | +0.035 | +0.037 | +0.065 |

- **Bayesian correlated t-test for R3** — [r3_tabicl.json](results/tables/overnight/round2/cells/r3_tabicl.json)

  | Contrast | Mean | P(left) | P(ROPE) | P(right) |
  |---|---|---|---|---|
  | R3−R1 | +0.056 | 0.004 | 0.30 | 0.69 |
  | R3−R0 | +0.030 | 0.02 | 0.61 | 0.37 |
  | R3−R2 | +0.039 | 0.017 | 0.50 | 0.48 |

- **R3 versus R2 on shape.** R3 is below R2 on shape on 3 of 4 partitions (−0.094, −0.043, −0.043, +0.019) — [r3_tabicl.csv](results/tables/overnight/round2/cells/r3_tabicl.csv)

**T, joint timing×shape decoding (MO over timing + shape; joint − independent [95% CI])** — [results/tables/overnight/round2/cells/joint_decoding.csv](results/tables/overnight/round2/cells/joint_decoding.csv), [.json](results/tables/overnight/round2/cells/joint_decoding.json)

| Partition | On R0 | λ per fold (R0) | On R1 | λ per fold (R1) |
|---|---|---|---|---|
| primary | +0.027 [−0.002, +0.059] | 0.5/0.5/1/0.5/0 | −0.019 [−0.041, −0.002] | 0/0/1/0/0 |
| rep1 | +0.029 [−0.019, +0.077] | 1/0.5/1/0.5/0.5 | +0.016 [−0.014, +0.049] | 0.5/0/0/0.5/1 |
| rep2 | +0.044 [+0.006, +0.087] | 0/1/0/1/1 | +0.052 [−0.004, +0.111] | 1/1/1/0/1 |
| rep3 | +0.049 [+0.012, +0.091] | 1/0.5/0/1/0.5 | +0.014 [−0.032, +0.059] | 0/1/0/0/0.5 |

- **Where T's gain on R0 comes from.** It is mostly shape: shape MO went from 0.491 to 0.543 on P, 0.462 to 0.522 on r1, 0.481 to 0.553 on r2 and 0.474 to 0.511 on r3. Timing barely moved, except on r3 (0.522 to 0.583).
- **Mid and Diamond recall under T on R0.** Mid recall (12 children) changed 0.583→0.583 (P), 0.667→0.583 (r1), 0.583→0.667 (r2) and 0.583→0.667 (r3). Diamond recall changed 0.682→0.727 (P), 0.636→0.636 (r1), 0.636→0.727 (r2) and 0.727→0.727 (r3) — [joint_decoding.json](results/tables/overnight/round2/cells/joint_decoding.json)
- **Runtime.** About 3.5 min per cell per partition, and no menu setup was excluded — [docs/decisions.md D50 result](docs/decisions.md)
- **Round 3 condition.** The condition (a consistent direction on ≥ 3 partitions) is stated as met for two post-hoc ideas, to be declared before running: (1) the physics block on the all-children heads (R0 + physics), and (2) joint decoding on top of it — [docs/decisions.md D50 result](docs/decisions.md)
  - REPORT.md adds a third: a TabICL head on all children — [REPORT.md "Round 2"](REPORT.md)
- **Reported interpretation of C1.** "The Normal children seem to help the heads learn what the background sounds like" — [REPORT.md "Round 2"](REPORT.md)

### Inferences
- **The murmur-only head design hurt timing and pitch.** It removed about 80% of training rows. The physics block mostly repaired that loss, since R2 − R0 ≈ 0. So the physics descriptors seem to add real information on shape: shape is up on all 4 partitions in C2 and by +0.077 to +0.108 in R2 − R0. They do not help the other tasks.
- **R0's gain over C-simple comes from the decision rule.** R0 − C-simple (main +0.035/+0.036/+0.044/+0.000) is the same size as the D46 search's gain (+0.018/+0.048/+0.050/−0.013), and needs no search. The D46 winners often chose the hard gate with τ1.5. This is post hoc: the configuration was the grid's most-chosen Tier-2 setting.
- **TabICL beating R1 is mostly a timing recovery.** R3's timing gain over R1 (+0.12 to +0.21) is about the size of R1's timing loss against R0 (−0.001 to −0.142). A TabICL head may cope with the small murmur-only training set (about 95 children) better than the 17-setup linear menu. R3 − R0 is positive on 3 of 4 partitions, with its lower bound > 0 only on rep3.
- **Possible combinations not yet run:**
  - R0 (all-children heads) + physics block
  - T on R2, R3 or R0+physics
  - TabICL on all children
  - TabICL + joint decoding
  - R3 with the shape-strong physics features (R2) via a per-task head choice

### Gaps
- T was not run on R2 or R3. Pitch×grade joint decoding (recommended) was not run.
- The D50 descriptive toolkit was not rerun on Round 2 outputs (R0-R3); the recommendation was to apply it to them. The SUMMARY covers only the D46 C-simple cell and the search. This includes conformal sets, selective classification, calibration and per-class Wilson intervals.
- **Per-class recall for R0-R3** (beyond Mid and Diamond in T) is not tabulated in the files read.
- **R1's menu differs from the recommendation.** The literature recommended a fixed two-member menu {ANOVA-k → L2-LR, shrinkage LDA on PCA}, three inner repeats and a most-regularised tie-break. R1 used C-simple's 17-setup menu, one inner run and an earlier-setup tie-break. So the recommended variant of the hurdle is itself untested.
- **R2's descriptor set is narrower than recommended.** The recommendation was about 30 per spot with median+IQR over beats, plus a two-resolution systolic spectrum and a diastolic-floor view. Implemented: 31 per spot from median envelopes only, with no IQR, no rolloff and no fine-resolution spectrum.

## Q2. Descriptive analyses (D50, on saved D46 predictions; nothing refitted, never used to choose a model)

### Takeaway
On C-simple (D42 finder) and the D46 search, wrong-type errors (about 0.29 of murmur records) outnumber murmurs called Normal (about 0.17). Rare-class Wilson intervals are very wide (Mid 0.333 [0.138, 0.609]). Undoing the class weights fixes most of the presence miscalibration (ECE about 0.12 → about 0.04). Standard conformal sets badly under-cover murmur classes, while a prior-adjusted score fixes that at the cost of larger sets. Abstention sheds rare murmur classes first. On 29 two-record children, the model's cross-visit agreement is in the same range as the label's own test-retest κ (timing 0.66, shape 0.56, pitch 0.46, quality 0.57).

### Cited Findings
All of these are from [results/tables/overnight/round2/descriptive/SUMMARY.md](results/tables/overnight/round2/descriptive/SUMMARY.md) and the CSV or JSON it names, written by [code/analysis/overnight/round2/oof_analyses.py](code/analysis/overnight/round2/oof_analyses.py). The data are 598 records from 568 children.

**Murmur-only / detection split** — [murmur_only_scores.csv, detection_recall.csv, murmur_only_bootstrap.json](results/tables/overnight/round2/descriptive/)
- **MO, C-simple vs search:** P 0.550 vs 0.559, r1 0.545 vs 0.589, r2 0.526 vs 0.587, r3 0.585 vs 0.555.
- **Presence-head detection recall, Normal / murmur:** P 0.946/0.866, r1 0.955/0.857, r2 0.953/0.849, r3 0.948/0.874. Presence labels: n Normal 465, n murmur 119.
- **Errors on murmur records** (mean over 4 tasks × 4 partitions):
  - C-simple: predicted Normal 0.176, wrong murmur type 0.285.
  - Search: 0.164 and 0.298.
- **Search − C-simple on the MO scale** (paired bootstrap, 95% CI):
  - P +0.009 [−0.031, +0.052]
  - r1 +0.044 [+0.006, +0.085]
  - r2 +0.060 [+0.023, +0.100]
  - r3 −0.030 [−0.076, +0.014]
- The same bootstrap reproduces the saved D46 main-score contrasts (the `check_*` fields).

**Per-class recall with Wilson 95% intervals (primary, C-simple vs search)** — [per_class_recall_wilson.csv](results/tables/overnight/round2/descriptive/per_class_recall_wilson.csv)

| Task | Class (n) | C-simple | Search |
|---|---|---|---|
| timing | Early (41) | 0.683 [0.530, 0.804] | — |
| timing | Mid (12) | 0.333 [0.138, 0.609] | 0.583 [0.320, 0.807] |
| timing | Holo (65) | 0.538 [0.419, 0.654] | 0.462 |
| shape | Decrescendo (24) | 0.375 [0.212, 0.573] | 0.458 |
| shape | Diamond (22) | 0.636 [0.430, 0.803] | 0.682 |
| shape | Plateau (72) | 0.347 [0.248, 0.462] | 0.292 [0.199, 0.405] |
| pitch | Low (55) | 0.618 | 0.564 |
| pitch | Medium (33) | 0.545 [0.380, 0.702] | 0.515 |
| pitch | High (31) | 0.839 | 0.903 |
| quality | Blowing (53) | 0.491 [0.361, 0.621] | 0.491 |
| quality | Harsh (65) | 0.631 | 0.554 |
| grading | Soft (73) | 0.589 [0.474, 0.695] | 0.712 [0.600, 0.803] |
| grading | Loud (46) | 0.870 | 0.870 |

**Bayesian correlated t-test on the D46 contrast (search − C-simple, 20 fold differences, ρ 0.2)** — [bayes_correlated_ttest.json](results/tables/overnight/round2/descriptive/bayes_correlated_ttest.json)

| Scale | ROPE | Mean | SD | P(left) | P(ROPE) | P(right) |
|---|---|---|---|---|---|---|
| main | ±0.03 | +0.022 | 0.039 | 0.013 | 0.623 | 0.365 |
| main | ±0.04 | +0.022 | 0.039 | 0.005 | 0.783 | 0.213 |
| MO | ±0.04 | +0.016 | 0.055 | 0.038 | 0.740 | 0.222 |

**Calibration of C-simple's presence probabilities (15-bin ECE on P(murmur))** — [calibration_presence.csv](results/tables/overnight/round2/descriptive/calibration_presence.csv), [calibration_temperatures.csv](results/tables/overnight/round2/descriptive/calibration_temperatures.csv)

| Version | ECE | Brier | Mean P(murmur) | Recall Normal / murmur at 0.5 |
|---|---|---|---|---|
| Raw | 0.127 / 0.124 / 0.132 / 0.108 (P/r1/r2/r3) | about 0.065-0.070 | 0.312-0.333 (observed share 0.204) | P 0.946 / 0.866 |
| Prior-corrected | 0.037 / 0.042 / 0.056 / 0.035 | about 0.048-0.050 | about 0.20 | 0.987 / 0.714 |
| Prior-corrected + temperature | 0.031 / 0.033 / 0.037 / 0.029 | — | — | — |

- Prior correction lowers murmur recall at 0.5 from about 0.85-0.87 to 0.71-0.74.
- Fitted temperatures over 20 folds: min 0.674, median 0.849, max 0.897.
- Calibration was done for presence only. No attribute or location calibration was found.

**Conformal sets (C-simple; scores: "standard" = 1 − p(true), "prior-adjusted" = −p(y|x)/π(y))** — [conformal_summary.csv](results/tables/overnight/round2/descriptive/conformal_summary.csv), [conformal_per_class.csv](results/tables/overnight/round2/descriptive/conformal_per_class.csv); code docstring in [oof_analyses.py](code/analysis/overnight/round2/oof_analyses.py) `conformal()`
- Two calibration sources were used:
  - cross-conformal from the other four folds' outer-test probabilities;
  - fold k's own inner out-of-fold probabilities.
- **Marginal coverage, standard score, other-folds calibration:**
  - α = 0.1: 0.895-0.903 per task, mean set size 1.06-1.31.
  - α = 0.2: 0.756-0.798; per-fold coverage as low as 0.274 (timing).
- **Prior-adjusted score at α = 0.1:** marginal coverage 0.874-0.898, sets 1.67-2.31, share of full sets up to 0.235.
- **Per-class coverage, α = 0.2, standard → prior-adjusted:** shape Plateau 0.302 → 0.774; quality Blowing 0.349 → 0.887; timing Mid 0.438 → 0.729; shape Decrescendo 0.396 → 0.906.
- No class fell below the 1/α − 1 calibration count (smallest count 9).
- C-simple chose more than one distinct setup across the 5 outer folds in 20 of 20 partition×task cells — [csimple_chosen_setups.csv](results/tables/overnight/round2/descriptive/csimple_chosen_setups.csv)

**Selective classification (C-simple, confidence = max probability; mean over 4 partitions)** — [selective_aurc_augrc.csv](results/tables/overnight/round2/descriptive/selective_aurc_augrc.csv), [selective_at_coverage.csv](results/tables/overnight/round2/descriptive/selective_at_coverage.csv)

| Task | Error at full coverage | AURC | AUGRC |
|---|---|---|---|
| grading | 0.124 | 0.051 | 0.034 |
| timing | 0.146 | 0.078 | 0.046 |
| shape | 0.177 | 0.093 | 0.050 |
| pitch | 0.179 | 0.077 | 0.051 |
| quality | 0.150 | 0.063 | 0.039 |

- **At 70% coverage:**
  - Timing macro recall of kept records goes 0.635 → 0.679, shape 0.568 → 0.652.
  - Share kept: Decrescendo 0.427, Blowing 0.420, Plateau 0.486, pitch Medium 0.462, against Normal 0.70-0.75.

**Label ceiling, children with two records in the cohort: 30 (29 labelled pairs per task, 28 for quality)** — [label_ceiling_kappa.csv](results/tables/overnight/round2/descriptive/label_ceiling_kappa.csv)

| Task | Label A vs B κ [95% CI] | C-simple pred vs other label (A→B / B→A) | C-simple pred A vs pred B |
|---|---|---|---|
| grading | 0.709 [0.473, 0.908] | 0.595 / 0.750 | 0.639 |
| timing | 0.663 [0.436, 0.866] | 0.576 / 0.641 | 0.750 |
| shape | 0.556 [0.327, 0.774] | 0.584 / 0.553 | 0.699 |
| pitch | 0.457 [0.250, 0.663] | 0.540 / 0.488 | 0.511 |
| quality | 0.570 [0.323, 0.820] | 0.464 / 0.639 | 0.648 |
| presence | 0.861 [0.652, 1.000] | 0.828 / 0.807 | 0.744 |

### Inferences
- **Pitch and shape may be near the label ceiling.** For pitch and shape, model-vs-other-label κ (0.49-0.58) matches or exceeds label-vs-label κ (0.46, 0.56). With n = 29 pairs, every interval is about ±0.2, so this is suggestive only.
- **Prior correction separates risks from decisions.** Corrected probabilities fit risk reporting. Argmax on them would lower murmur recall, consistent with the report's point that argmax p(y|x)/p(y) is the macro-recall-optimal rule.

### Gaps
- **The label ceiling covers far fewer children than recommended.** The methods and audit reports recommended 140 two-campaign children with label κ 0.55-0.64. The implementation found only 30 children with two records inside the 598-record four-spot cohort. Also not done: the simulation of the ceiling, and a Dawid-Skene sensitivity analysis.
- **Conformal variants not run:** APS, RAPS, clustered conformal and Interp-Q. Child-as-unit exchangeability handling was not checked in the files read.
- **Calibration and selective scope:** Dirichlet calibration was not run. The selective, conformal and calibration analyses cover C-simple only, because the search saved only hard predictions.

## Q3. Inventory of recommended methods, deduplicated, with tested status

### Takeaway
Of more than 60 distinct recommendations across the 8 reports:
- **Tested in Round 2:** the murmur-only hurdle, the physics block, the TabICL head, joint timing×shape decoding and most of the saved-prediction rigour analyses.
- **Run but never chosen in D46:** about 15 front-end and classifier variants.
- **Still untested:**
  - the cut D46 cells (catch22, scattering, LightGBM, ridge, MIL, 12- and 4-bin grids, trimmed mean, envelope PCA, SMOTE, stacking, ordinal grading, bagged winner);
  - every Round 3 structural idea (location-masked per-spot targets, bilinear LR, QUANT, StaPLR stacking, bagged L2-LR);
  - every frozen encoder except AST and CNN14;
  - pitch×grade decoding;
  - all heavy-compute rigour items: repeated nested CV, 20-100 permutation nulls, protocol audit S1-S3/S5-S6, leave-one-campaign-out and age-out, the 750 Hz CNN14 split;
  - all reporting checklists (TRIPOD+AI, REFORMS, PROBAST+AI).

### Cited Findings (status: UNTESTED / PARTLY TESTED / TESTED)

Main recommendation sources:
- **[MC]** [Murmur method combinations and new methods.md](agents/literature/reports/Murmur%20method%20combinations%20and%20new%20methods.md)
- **[RA]** [Research grade audit and future work.md](agents/literature/reports/Research%20grade%20audit%20and%20future%20work.md)
- **[GR]** [Murmur method grid overnight search.md](agents/literature/reports/Murmur%20method%20grid%20overnight%20search.md)
- **[CP]** [CirCor papers gaps methods datasets.md](agents/literature/reports/CirCor%20papers%20gaps%20methods%20datasets.md)
- **[GF]** [Murmur characterization gaps refresh.md](agents/literature/reports/Murmur%20characterization%20gaps%20refresh.md)
- **[MO]** [Murmur methodology overhaul options.md](agents/literature/reports/Murmur%20methodology%20overhaul%20options.md)
- **[MS]** [Multi spot murmur characterization.md](agents/literature/reports/Multi%20spot%20murmur%20characterization.md)
- **[DM]** [Diagnostic metrics for murmur classifiers.md](agents/literature/reports/Diagnostic%20metrics%20for%20murmur%20classifiers.md)

Tested status is cross-checked against [docs/decisions.md](docs/decisions.md) (D29-D50, D46 amendments 3-4) and the result folders under `results/`.

**A. Features and representations**

| Method | Recommended in | Status | Where / result |
|---|---|---|---|
| Physics or murmur-descriptor block (onset, offset, duration, peak, slope, curvature, early/late, centroid, HF limit, flatness, spread; loudest-spot copy) | MC, RA rank 4 | **PARTLY TESTED** | On murmur-only heads only (R2; C2 MO +0.037/+0.024/+0.009/+0.005, Inconclusive; shape up on all 4). Not on all-children heads (named Round 3 candidate, D50 result). Not done: IQR over beats, rolloff, and a "10-25 descriptors vs 3,340 features" standalone descriptor model (RA rank 4). |
| Where-in-systole energy shares (CUED-style timing masks as features) | CP rank 4, MO | **PARTLY TESTED** | D44: 40 numbers per spot (energy share per systole third, centre, flatness) alone on primary +0.007 [−0.021, +0.036]. CUED's HSMM hypothesis selection was not re-implemented (D44 "not done": licence, old torch) — [docs/decisions.md D44](docs/decisions.md) |
| Two-resolution systolic spectrum (Welch 64-100 ms, 10-15 Hz bins, 50-400 Hz, systole − diastole) | MC | **UNTESTED** | Not in the R2 block (R2 uses the 8 existing bands only) — [cells.py](code/analysis/overnight/round2/cells.py) |
| Diastolic-floor-relative view (band dB minus quiet-diastole percentile) | MC | **PARTLY TESTED** | Used only inside the physics excess curves (floor = median of diastolic points 8-23); never as a feature view of its own — [cells.py](code/analysis/overnight/round2/cells.py) |
| Cardiac-cycle-synchronous representation | MO rank 1 | **TESTED** | D29 front end; C's features (MC, CP) — [docs/decisions.md D29](docs/decisions.md) |
| Per-state MFCC (13/state), per-state statistics | GR | **TESTED** | D46 B1; winners "usually added MFCC-per-state or statistics features with an ANOVA filter" — [REPORT.md D46](REPORT.md) |
| Potes 9-band and hybrid band layouts; 10/50/90 percentile pooling; Wiener-denoised segmenter; fixed windows; feature-input denoising; symmetric spot pooling; per-spot decision fusion | GR | **TESTED (never chosen)** | D46 grid — [MC "Wrong-type errors" section](agents/literature/reports/Murmur%20method%20combinations%20and%20new%20methods.md) |
| catch22 per state; wavelet scattering (J=4, Q=2); envelope FPCA/PCA; phase bins 12 and 4; 20% trimmed-mean pooling; 1 s trim + spike removal | GR, MC | **UNTESTED** (cut for budget before any result) | D46 amendment 4 — [docs/decisions.md](docs/decisions.md). Packages pycatch22 1.0.2 (GPL-3) and kymatio 0.3.0 are installed. |
| QUANT (interval quantiles on median-beat envelope curves; numpy reimplementation) | MC (Round 3, "alternative to descriptors") | **UNTESTED** | Listed as not done in D50 |
| MiniRocket / MultiRocket / Hydra | GR, MC | **UNTESTED** | Excluded: aeon would downgrade numpy 2.5.5 (D46) |
| Bilinear band × phase LR (spectral signature × phase envelope, about 154 parameters per class) | MC (Round 3) | **UNTESTED** | Not done in D50 |
| Smooth B-spline / P-spline coefficient LR | MC | **UNTESTED** | Expected ≤ +0.01 |
| Sparse group lasso over band×phase groups | MC | **UNTESTED** | skglm not installed |
| CQT / gammatone / ERB, wavelet packets, deltas, per-child normalisation, harmonicity | MC | **UNTESTED** (dropped as redundant) | — |
| Beat-consistency weighting / k-means representative beat / quality-aware beats (HearTech+) | CP rank 3, MC | **UNTESTED** | D44 declined it (median already ignores odd beats) |
| Spatial-profile (inter-spot ratio) features | MC | **UNTESTED** | — |
| Stability selection; block-weighted MKL-lite | GR, MC | **UNTESTED** (cut; MC says drop) | — |

**B. Learners and heads**

| Method | Recommended in | Status | Where / result |
|---|---|---|---|
| Murmur-only hurdle heads (P(c) = P(murmur) × P(c \| murmur)) | MC | **TESTED** | R1; C1 MO −0.038/−0.021/−0.033/−0.016 (Inconclusive, negative). The recommended variant (two-member menu, 3 inner repeats, most-regularised tie-break) is untested. |
| Shrinkage LDA (Ledoit-Wolf / OAS) | GR, MC | **PARTLY TESTED** | D46 all-children grid, never chosen. As a murmur-only head (MC's R1 menu member): untested. |
| TabICL(v2) head on ≤ 100 features | MC | **PARTLY TESTED** | R3, murmur-only only: vs R1 +0.034/+0.047/+0.048/+0.088; vs R0 −0.004/+0.026/+0.015/+0.072; main 0.680-0.728. Not on all-children heads (REPORT suggests it as a follow-up). |
| TabPFN v2 on ANOVA-top-500 or PCA ≤ 500 | GR, MC (fallback) | **UNTESTED** | Excluded in D46 (token not set) |
| Bagged / random-subspace L2-LR with in-bag ANOVA ("bagged winner") | GR, MC | **UNTESTED** | Cut in D46 (code kept and tested) |
| Balanced bagging (LR, LDA) | GR | **TESTED (never chosen)** | D46 B4 |
| Nearest shrunken centroids | GR | **TESTED (never chosen)** | D46 B1 |
| Ridge; LightGBM (1 regularised); elastic net without reduction; SMOTE | GR | **UNTESTED** (cut) | D46 amendment 4. lightgbm 4.7.0 and imbalanced-learn are installed. |
| RF, gradient boosting, MLP | — | **TESTED** | In C's 13-family menu, rarely picked (D34, D39) — [CP](agents/literature/reports/CirCor%20papers%20gaps%20methods%20datasets.md) |
| StaPLR-style multi-view stacking / joint stacking on all-task OOF probabilities | GR, MC (Round 3) | **UNTESTED** | Cut in D46. An unweighted soft vote of 4 families was tested in D46 Tier 2 and lost (MC). |
| Multi-output PLS across tasks; classifier chains; constrained (timing, shape) powerset | MC | **UNTESTED** | — |
| cleanlab label-issue flags (report only) | MC | **UNTESTED** | Not in the SUMMARY outputs |
| RBF-SVM, TabM / RealMLP, CatBoost, horseshoe MCMC, TabPFN 2.5/3.x | MC | **UNTESTED** (dropped) | — |
| Small CNN from scratch at 4 kHz | MO rank 2 | **TESTED** | D31: 0.564. 5-seed ensemble D43: 0.617 (+0.052 vs single; +0.026 vs M, not shown) — [docs/decisions.md D43](docs/decisions.md) |
| SSL / mean-teacher pretraining of the small CNN (D49 item 2) | GR, RA rank 8 | **UNTESTED** | D49 was not run before D46's result ("now post hoc") |
| Fair published baselines: Elola SepConv-ResNet ensemble (all attributes), Wu feature-attention without the oracle, uke-cardio multi-task heads | RA rank 7, MC (comparator) | **UNTESTED** | — |
| Presence gates (soft or hard) | GR | **TESTED** | D46 Tier 2. Hard gate + τ1.5 was the most-chosen Tier-2 setting (22 of 80 choices, MC). R0 − C-simple main +0.035/+0.036/+0.044/+0.000. |
| Prior shift / logit adjustment τ ∈ {0, 0.5, 1, 1.5} | GR | **TESTED** | D46 Tier 2; used in R0-R3 |
| Ordinal grading / Frank-Hall; grade = spread × loudness decomposition | GR, MC, MO rank 3, RA rank 6 | **UNTESTED** (ordinal cut in D46) | A within-stratum all-four grade test exists: 0.807 [0.708, 0.906] (RA). The D30 neural rule-decoded grade lost: 0.742 vs 0.784 (MC). |

**C. Label structure and spot fusion**

| Method | Recommended in | Status | Where / result |
|---|---|---|---|
| Joint timing × shape decoding with a co-occurrence prior | MC | **TESTED (exploratory)** | T: on R0 +0.027/+0.029/+0.044/+0.049; on R1 −0.019/+0.016/+0.052/+0.014. Uses PMI rather than joint frequency. |
| Joint pitch × grade decoding (High pitch is grade III in 30 of 31) | MC | **UNTESTED** | Not in [joint_decoding.py](code/analysis/overnight/round2/joint_decoding.py) |
| Joint decoding on R2 / R0+physics / R3 | D50 result, REPORT | **UNTESTED** | Declared as a Round 3 candidate |
| Location-masked per-spot targets (spot label absent where no murmur heard) + argmax-presence or StaPLR readout | MC (Round 3 first item) | **UNTESTED** | The copied-label per-spot arm was tested in D46 and lost. D30 per-spot audibility as an auxiliary target: −0.005 [−0.029, +0.018]. |
| Audibility-weighted / presence-weighted / top-k spot pooling (D49 item 1, `phase6.py aud`) | GR, MC | **UNTESTED** | Cut from D46. D49 not run, and no phase6 outputs were found under `results/`. |
| Spot-level audibility supervision with rule-aware grading | MO rank 3 | **PARTLY TESTED** | D30, neural on AST: no effect |
| Hierarchical attribute chains / presence-then-attributes hierarchy | RA rank 8, MS | **PARTLY TESTED** | Neural M-hier-B 0.566 vs M 0.590. Linear hurdle = R1 (negative). |
| Attention-MIL over spots or beats; MIL top-k / log-sum-exp beat pooling | GR, MC | **UNTESTED** | MIL cells cut (D46 amendment 3: more than 35 CPU-min per null cell) |
| Cross-spot attention for attributes; learned spot weights vs annotated most-audible spot | MS | **PARTLY TESTED** | The neural M uses spot attention. Its gated attention helped grading: 0.800 vs M-mean 0.730 (GR). No quantitative weight-vs-location test was found in the files read. |

**D. Frozen encoders and neural fixes**

| Method | Recommended in | Status | Where / result |
|---|---|---|---|
| AST frozen | MS (fallback) | **TESTED** | M 0.590; C-ast 0.555; 5.4 h CPU extraction — [REPORT.md](REPORT.md) |
| PANNs CNN14-8k | MS | **TESTED** | Broken 0.357; AdaBN + 20-1,950 Hz 0.500 (+0.143, still −0.090 vs M) — [docs/decisions.md D43](docs/decisions.md) |
| 750 Hz CNN14 + AdaBN split (separates AdaBN from band width) | RA item 14, GR | **UNTESTED** | Paused or failed: `results/experiments/20261204-124007_m_cnn14_8k_adabn_750_full_failed_paused_memory` plus 3 earlier killed attempts. D46 amendment 4 says it will be rerun unchanged. |
| BEATs | MC (drop) | **UNTESTED** | Literature: frozen UAR 0.493 on CirCor. Listed only as an X level in D46. |
| HeAR | RA rank 8 (one control) | **UNTESTED** | Custom terms, gated |
| CLAP audio tower, phase-pooled | MC (one control at most), MS | **UNTESTED** | — |
| OPERA-CT, Audio-MAE, M2D, CardioPHON (BYOL-A), YAMNet / VGGish, EnCodec / DAC, wav2vec2 | MC, MS, GR | **UNTESTED** | M2D rejected (licence, D9); CardioPHON L-priority, unbudgeted |
| S1-aligned systole/diastole frame pooling of AST / CNN14 embeddings | GF #10, MO | **PARTLY TESTED** | D29 / D43 M-cycle+AST tested (fix C trained-finder +0.035 [−0.006, +0.076]). Phase-pooled embeddings themselves were not found. |
| M-cycle-trained on rep1 / rep2 and a branch-collapse check (D49 item 3) | GR | **UNTESTED** | Only the primary run exists (`20261202-221135_m_cycle_trained_full`) |
| Fine-tuning AST / BEATs / OPERA, continued SSL, audio-LLMs, diffusion synthesis | all (drop) | **UNTESTED** (infeasible on CPU) | — |

**E. Extra data and external checks**

| Method | Recommended in | Status | Where / result |
|---|---|---|---|
| 344 partial-spot children in training (all tasks) | CP rank 2 | **TESTED** | D44 alone −0.014 [−0.049, +0.023]; timing up, pitch down |
| Partial-spot children for timing only + missing-spot indicators, tested on rep3 (D49 item 4) | GR | **UNTESTED** | D49 not run |
| PhysioNet 2016 finder test | CP rank 1 | **TESTED** | D45: S1 F1 0.906 (S2 0.832) vs old finder 0.683 |
| BMD-HS face validity; HLS-CMDS timing check | CP ranks 7-8 | **TESTED** | D45: 6 of 7 BMD-HS expectations seen, but almost everyone called Harsh. On the manikin, everything found is called Holo. |
| PhysioNet 2016 training-b loudness ranking (26 strong vs 37 weak) | CP rank 9 | **UNTESTED** | — |
| C-simple + M probability ensemble | CP rank 5 | **UNTESTED** | D44: M probabilities exist only on primary |
| Beat-bootstrap augmentation (K = 5) | GR | **UNTESTED** (cut) | — |
| pyPCG Springer segmenter benchmark | GR, GF #9 | **UNTESTED** | Needs MS C++ Build Tools (D46) |
| CirCor hidden data (locked-model test); ZCHSound; PASCAL | RA item 16, CP | **UNTESTED** | Outside request needed / no licence |

**F. Evaluation and rigour (saved-prediction and compute-heavy)**

| Method | Recommended in | Status | Where / result |
|---|---|---|---|
| Murmur-only co-primary; detection vs characterization split | RA item 5, MC | **TESTED** | D50 descriptive (Q2 above); MO used as the Round 2 primary scale |
| Quality accuracy conditional on a detected murmur (Wu's terms) | RA item 5, MC | **PARTLY TESTED** | Wrong-type and missed shares exist; no explicit conditional-accuracy figure was found in the SUMMARY |
| Per-class Wilson intervals | RA item 6, GF #6, DM | **TESTED** | D50 descriptive |
| Mid merge / drop sensitivity; precision-based sample-size paragraph | RA item 6, MC | **UNTESTED** | — |
| Prior-corrected + temperature recalibration (presence) | RA item 11, MC, GF #12 | **TESTED** | D50 (presence only) |
| Attribute and location calibration; Dirichlet calibration | GF, MC | **UNTESTED** | — |
| Cross-conformal LAC and prevalence-adjusted (PAS) sets | MC, RA rank 3 | **TESTED** | D50 |
| APS, RAPS, clustered conformal, Interp-Q | MC | **UNTESTED** | — |
| Selective classification (AURC + AUGRC, per-class retention, selective macro recall) | MC, RA rank 3 | **TESTED** | D50 (C-simple only) |
| Label-ceiling comparison | RA rank 1, MC | **PARTLY TESTED** | 30 children / 29 pairs, not the recommended 140. No simulation and no Dawid-Skene. |
| Bayesian correlated t-test (baycomp style, ρ = 0.2) | MC | **TESTED** | D46 contrast plus C1, C2 and R3 |
| Specification curve over 1,452 candidates + fANOVA / mixed-model variance attribution | MC, GR, D46 "descriptive" | **PARTLY TESTED** | Code exists ([code/analysis/overnight/grid/explain.py](code/analysis/overnight/grid/explain.py)). No `effects_per_attribute.csv` or spec-curve table was found in `results/tables/overnight/*_real/`. |
| Winner's curse (protocol audit S4) | MC, RA | **TESTED** | Null +0.044 (0.266 vs 0.319); real +0.025 / −0.002 / +0.004 / +0.034; inner optimism +0.041 to +0.070 |
| Protocol audit S1 (ignore Additional ID), S2 (recording-level split), S3 (segment-level split), S5 (oracle murmur-location filter), S6 (accuracy or murmur-only cohorts); null versions | MC, RA rank 2 | **UNTESTED** | — |
| Repeated nested CV 10×5 with Nadeau-Bengio or Bates interval | MC, RA item 8, GF #5 | **UNTESTED** | No mention in decisions.md |
| C-simple permutation nulls 3-5 and 20-100 permutations | RA item 7, GF #8, DM | **UNTESTED** | [results/tables/overnight/perm_null_csimple.csv](results/tables/overnight/perm_null_csimple.csv) still holds only permutations 1-2. Grid null folders `primary_null2-4` exist; only null1 is summarised. |
| Leave-one-campaign-out (2014 vs 2015; 28.7 s vs 19.1 s mean duration) and leave-one-age-group-out | RA item 13 / rank 5, MC step 6 | **UNTESTED** | No campaign analysis in decisions.md |
| Table 1 and subgroup recall with CIs (age, sex, pregnancy, campaign) | RA item 12 | **UNTESTED** (descriptive line only) | — |
| Sensitivity rerun excluding the 28 children whose beat marks leak into fold-k finder training | RA item 15 | **UNTESTED** | Limitation logged in D46 |
| Confirmatory family of ≤ 3 named; everything after D39 labelled exploratory | RA item 9 | **UNTESTED** | — |
| TRIPOD+AI (27 items + 13 abstract), REFORMS (32 items), PROBAST+AI checklists | RA item 4, GF #13 | **UNTESTED** | Listed as "not yet done" in [REPORT.md §9](REPORT.md) |
| MCC, macro-F1, per-class OvR/OvO AUC, AP/prevalence, weighted κ / macro-MAE for grading, train/inner/outer gap per fold | DM | Status unclear from my sources | Likely covered in `docs/diagnostics_overnight.md` (outside my scope) |
| Blinded second-rater relabelling of "every model wrong" children | RA | **UNTESTED** | Needs clinician access |

### Inferences
- **Most untested candidates aim at the same weakness Round 2 did.** That weakness is wrong-type errors on timing and shape. Among the untested ones:
  - Location-masked per-spot targets, bilinear LR and QUANT were the reports' Round 3 picks.
  - Pitch×grade decoding is the cheapest, because it is a saved-prediction analysis.
  - Combining these with the Round 2 positives (R0's gate+τ, the physics block, TabICL, T) has not been done.
  - The literature expects every one of them to land below the MDD.
- **The cut D46 cells were never seen.** They were cut before any result was read, so they carry no winner's-curse contamination. But adding them as a new search would re-incur selection optimism (+0.044 on the null).

### Gaps
- I did not verify the D46 per-cell outcomes ("run and never chosen") directly. They are taken from [MC](agents/literature/reports/Murmur%20method%20combinations%20and%20new%20methods.md), and the D46 grid researcher covers them.
- I could not confirm whether a phase-pooled frozen-encoder embedding was ever built. D29's cycle front end fed the M back end, which is not the same thing.
- [docs/next_actions.md](docs/next_actions.md) is dated 2026-12-03 and is stale on several items, such as the D44 status.

## Q4. Expected effect sizes and minimum detectable differences (MDD) from the reports

### Takeaway
Every report expected the remaining method candidates to fall at or below the detectable limit.
- **Paired MDD:** about 0.04-0.06 on the main score (≈ 0.055-0.08 on the MO scale), and 0.08-0.10 for a single task.
- **Expected effects:** most candidates 0 to +0.02 main; the hurdle 0 to +0.06 MO; joint decoding ≤ +0.01-0.02 main.
- **Granularity:** one Mid child flipping to correct moves the main score by 0.005.
- **Round 2 outcome:** realized effects of −0.038 to +0.088 MO, mostly inside the predicted band and Inconclusive as predicted.

### Cited Findings
- **D26 MDD, from label counts before results** (base recall 0.6, 60% shared outcomes, power 0.8, paired child bootstrap): primary macro ≈ 0.04-0.06 (power 0.37 at 0.03, 0.70 at 0.04, 0.97 at 0.06). Single tasks: grading and quality 0.08; timing, shape and pitch 0.10. δ = 0.03 is below the detectable range — [docs/decisions.md D26](docs/decisions.md)
- **The main-vs-MO conversion.** If Normal recall is unchanged, the main-score change = (K−1)/K × the MO change per task (0.75 for 4-class tasks, 0.67 for quality, about 0.73 on average). So a main-score MDD of 0.04-0.06 ≈ at most 0.055-0.08 MO — [MC](agents/literature/reports/Murmur%20method%20combinations%20and%20new%20methods.md)
- **Granularity.** One Mid child correct = +0.083 Mid recall, +0.021 timing UMS and +0.005 main. Rescuing 3 Mid children ≈ +0.016 main — [MC](agents/literature/reports/Murmur%20method%20combinations%20and%20new%20methods.md)
- **Expected effects per candidate** — [MC tables](agents/literature/reports/Murmur%20method%20combinations%20and%20new%20methods.md)

  | Candidate | Expected effect |
  |---|---|
  | Descriptor block | main 0 to +0.02; MO 0 to +0.04 |
  | Two-resolution spectrum | pitch 0 to +0.03; main ≤ +0.01 |
  | Diastolic-floor view | ≤ +0.01 |
  | Bilinear LR | ±0.02 |
  | B-spline LR | ≤ +0.01 |
  | StaPLR stacking | 0 to +0.02 |
  | Murmur-only hurdle | MO 0 to +0.06, so main 0 to +0.04; "can be negative for Mid" |
  | Shrinkage LDA | ≤ +0.01 |
  | TabICLv2 | −0.03 to +0.02 |
  | Bagged L2-LR | 0 to +0.01 |
  | QUANT | 0 to +0.02 |
  | CLAP | ≤ 0 to +0.01 |
  | BEATs | ≈ 0 or negative |
  | Joint decoding | timing +0.01 to +0.03; main ≤ +0.01-0.02 |
  | Location-masked per-spot | 0 to +0.03 |
  | Audibility pooling | ≤ +0.01 |
  | SepConv CNN stacked | ≤ +0.01 |

- **Earlier rankings (CP, "my estimates"):**

  | Candidate | Expected main-score change |
  |---|---|
  | All 942 children | +0.01 to +0.03 (the learning curve gains about 0.045 per doubling) |
  | Quality-aware beats | 0 to +0.02 |
  | CUED timing masks | +0.01 to +0.03 |
  | C + M ensemble | +0.01 to +0.02 |
  | Bundled test | +0.02 to +0.06, "borderline" |

  The CP bar was a conservative 0.075 — [CP](agents/literature/reports/CirCor%20papers%20gaps%20methods%20datasets.md)
- **Winner's-curse scale.** With an SE of about 0.018 for a paired difference (MDD 0.05 at 80% power), the expected maximum of K independent equal-merit configurations is about +0.028 (K = 10), +0.045 (K = 100) and +0.058 (K = 1,000). This derivation is the report's own — [GR](agents/literature/reports/Murmur%20method%20grid%20overnight%20search.md)
  - Measured: null +0.044. Effective K about 254 (Li & Ji) and 898 (Nyholt) on primary — [REPORT.md D46](REPORT.md)
- **Refitting variance and equivalence** — [RA](agents/literature/reports/Research%20grade%20audit%20and%20future%20work.md)
  - The partitions disagree by about one CI width: contrast spread 0.063 against a typical 95% half-width of about 0.032.
  - Outer-fold UMS SD is 0.06-0.09 per task.
  - Equivalence at δ = 0.03 "was never demonstrable at this sample size" (CI width ±0.035).
- **Rare-class precision.** At n = 12 a recall has a 95% half-width of about ±0.28, and estimating one recall to ±0.10 needs about 96 cases, which no murmur class reaches — [RA](agents/literature/reports/Research%20grade%20audit%20and%20future%20work.md)
- **Soft murmurs.** About 73 soft-murmur children, so a change in soft detection needs about 10 points (7+ children) to stand out — [CP](agents/literature/reports/CirCor%20papers%20gaps%20methods%20datasets.md)
- **Ceilings** — [RA](agents/literature/reports/Research%20grade%20audit%20and%20future%20work.md)
  - Against a second expert, even a perfect copy of CirCor's annotator would likely score macro recall ≤ about 0.8 (an extrapolation from 81% cardiologist agreement, not a measurement).
  - Reliability of 0.6 caps correlation near √0.6 ≈ 0.77 — [MC](agents/literature/reports/Murmur%20method%20combinations%20and%20new%20methods.md)

### Inferences
- **Realized effects against the predicted bands:**
  - C1 (−0.016 to −0.038 MO) fell at the bottom edge of the hurdle's predicted 0 to +0.06, below it on all partitions.
  - C2 (+0.005 to +0.037 MO) sat inside the descriptor block's predicted 0 to +0.04.
  - T on R0 (+0.027 to +0.049 MO over two tasks) was above the predicted "timing +0.01 to +0.03". Its gain was in shape, not timing.
  - R3 vs R1 (+0.034 to +0.088 MO) exceeded TabICL's predicted −0.03 to +0.02. Measured against R0 instead (−0.004 to +0.072), it is closer to the prediction.
- **What a new Round 3 contrast would face.** It must clear about 0.055-0.08 MO on all four partitions to be called Better. Only R3 − R1 on rep3 (+0.088, lower bound +0.031) has reached that size in Round 2.

### Gaps
- The MDD has not been recomputed for the MO scale with the actual Round 2 bootstrap variances. The 0.055-0.08 figure is an arithmetic conversion, and MC notes the true figure "is probably a little lower".
- No report gives an expected effect size for the R0-style decision-rule change (hard gate + τ1.5 on C-simple), for combined cells (physics + TabICL + T), or for the cut D46 cells beyond "≈ 0" / "≤ +0.01".
