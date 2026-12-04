# Overnight diagnostics: where each task's errors come from (Phase 1, 2026-12-04)

Technical record written by Claude, not the student's conclusions. Every number below is read from a table under
`results/tables/diagnostics/overnight/` (code: `code/analysis/overnight/diag/`, README in that folder). These are
saved out-of-fold predictions from earlier runs, so this is description, not a new test. Unless named otherwise,
the model is C-simple with the experts' marks on the primary partition.

## What the tables show

**1. The models mostly find the murmur. What they get wrong is its type.** (`primary/murmur_views.csv`)

| Task | Murmurs called Normal | Murmur found, wrong type | Sensitivity | False alarms |
|---|---|---|---|---|
| timing | 18 | 34 | 0.847 | 0.103 |
| shape | 16 | 48 | 0.864 | 0.099 |
| pitch | 18 | 20 | 0.849 | 0.153 |

So for timing and shape, most errors happen after the murmur has been noticed.

**2. Soft murmurs are where those type errors pile up.** Shape is the worst case. 78% of soft murmurs are detected, but only 34% get the right shape. Loud murmurs are all detected, and 64% get the right shape (`murmur_views.csv`).

**3. A few classes carry most of the loss.** Per-class recall (`primary/recall_precision.csv`):

| Task | Weak classes | Other classes |
|---|---|---|
| timing | Mid 0.25 (12 children), Holo 0.57 | Early 0.63 |
| shape | Plateau 0.35 | Decrescendo 0.50, Diamond 0.77 |
| quality | Blowing 0.30 | Harsh 0.62 |
| pitch | Low 0.60, Medium 0.64 | High 0.87 |

**4. Some children are missed by every model.** This is the set of child × task pairs that all six core models get wrong (`primary/suspected_label_errors_counts.csv`). Within a class it covers:

| Task | Class | Children every core model got wrong |
|---|---|---|
| timing | Mid | 5 of 12 |
| timing | Holo | 12 of 65 |
| shape | Plateau | 17 of 72 |
| shape | Decrescendo | 7 of 24 |
| quality | Blowing | 19 of 53 |
| pitch | Medium | 7 of 33 |
| pitch | Low | 8 of 55 |

Even an oracle that takes the best of C-simple, C, M and B0-cw for each child reaches only 0.797 on the main score (`primary/oracle_ceiling.csv`).

**5. The labels themselves are only moderately stable.** For children recorded in both campaigns (`common/label_stability.csv`; visits about a year apart, so real change and label noise are mixed):

| Label | Cohen's κ | 95% CI | Children |
|---|---|---|---|
| Presence | 0.61 | [0.45, 0.76] | 70 |
| Grading | 0.59 | [0.41, 0.77] | 58 |
| Timing | 0.64 | — | 58 |
| Shape | 0.61 | — | 58 |
| Pitch | 0.55 | [0.38, 0.70] | 58 |
| Quality | 0.60 | — | 56 |

Restricted to children with four spots at both visits, pitch agreement falls to 0.46 (n = 29).

**6. The models memorise the training set, and selection costs little except on quality.**
- C (13 families) shows training vs inner-validation UMS of 0.93 vs 0.84 (grading) and 0.83 vs 0.74 (pitch) (`primary/overfitting_summary.csv`). The D36 learning curve was still rising at 100% of the data.
- C-simple's inner-minus-outer gap (`selection_stability.csv`):

  | Task | Inner − outer |
  |---|---|
  | grading | +0.004 |
  | pitch | +0.001 |
  | shape | −0.008 |
  | timing | +0.029 |
  | quality | +0.052 |

- Outer-fold UMS varies a lot from fold to fold: SD 0.06–0.09 for timing, shape, pitch and quality (`per_fold_spread.csv`).

**7. The family choice is unstable, and it often lands on the edge of its grid** (`selection_stability.csv`):
- Inner CV picks 2–3 different families across the 5 folds for grading, quality, shape and timing.
- In 14 of 25 task × fold choices the chosen setting sits at an edge of its family's grid.
- For pitch, PLS-DA with k = 2 (the smallest k in the grid) is chosen in 4 of 5 folds.

**8. The probabilities are shifted by the class weights, on purpose.**
- Mean P(Normal) is 0.64 for grading, while the true rate is 0.80 (`probability_metrics.csv`). Top-label ECE falls from 0.100 to 0.048 once the prior is put back (README, table 5).
- Putting the prior back also lowers argmax UMS (timing 0.588 → 0.450), so the balanced decision rule is doing its job.
- The D42 "Normal offset" (a one-class shift) was not adopted: −0.001 [−0.012, +0.009].

**9. Who gets more errors.** The error rates by subgroup (`primary/error_breakdowns.csv`) have wide Wilson intervals, and no subgroup clearly stands out. Boys have more grading and pitch errors than girls (pitch 0.218 vs 0.153, intervals overlap).

## Where the errors come from, per task (ranked by how strongly the tables point to it)

| Task | 1st | 2nd | 3rd |
|---|---|---|---|
| timing | **sample size**: Mid has 12 children, recall 0.25, and 5 of 12 are missed by every model | **features**: wrong type dominates (34 vs 18); Holo and Early are confused | label noise (κ = 0.64 between visits) |
| shape | **features**: wrong type dominates (48 vs 16); Plateau recall 0.35; soft-murmur shape 34% | label noise (Plateau 17 of 72 missed by every model) | classifier variance (fold SD 0.086) |
| pitch | **label noise**: lowest stability, κ = 0.55 and 0.46 for four-spot children | **classifier**: k = 2 grid edge in 4 of 5 folds (it may want more compression) | false alarms 0.153 (prior) |
| quality | **classifier selection / variance**: inner-outer gap +0.052, family switches | **features / label noise**: Blowing 0.30; 19 of 53 missed by every model | sample size |
| grading | spread confound (known, protocol §7) | prior (soft vs loud) | — |

Segmentation is no longer a leading cause with expert marks or with the D42 finder (D42: S1 F1 0.894; the fully automatic C-simple is level with expert marks). It still matters for any untrained segmenter.

## Method changes the diagnosis supports (ranked; Phase 2 tests these first)

1. **Less variance in the model choice.** A soft vote of the four families instead of picking one per fold, plus bagging. Supported by the family switching, the quality gap and the fold SD.
2. **Wider grids where the edge is chosen,** fixed before any grid result: PLS-DA k = 1, PCA → LDA k = 8 and L2 C = 0.0001. This is an inside-the-procedure fix, because it is triggered by inner choices.
3. **Features that describe the shape of the murmur within systole,** for the wrong-type errors in shape and timing:
   - percentile beat pooling;
   - MIL beat scoring;
   - systolic-envelope families (catch22, envelope PCA);
   - per-state MFCC and statistics;
   - coarser or finer phase bins.
4. **Fewer dimensions,** since the problem is variance-limited: symmetric spot pooling, ANOVA top-k, per-spot PCA, nearest shrunken centroids and shrinkage LDA.
5. **A soft presence gate.** It is trained on all children, so it may lower the variance of the Normal class. False alarms run at 0.10–0.15 and 16–21 murmurs per task are missed.
6. **Total-τ prior adjustment.** The evidence is weak: D42's offset was not adopted. It is kept as a cheap Tier-2 level.
7. **Band layout that keeps 400–2,000 Hz,** aimed at quality and pitch (Blowing and High depend on high frequencies). The hybrid layout is H11.

Label noise and sample size cannot be fixed by any method. These ceilings are the context for any result: the label-stability κ of 0.55–0.64 and the oracle ceiling of 0.797.

## Negative controls

- **Existing synthetic null** (`common/synthetic_negative_control.csv`):
  - `synthetic_null_s1`: all 7 stored intervals include chance.
  - `data/interim/synthetic_null`: its README says `null_signal=False`, so it is not a valid null.
  - The seed-0 result exists only as text in D22.
- **Grouped label-permutation null through C-simple's own pipeline** (5 permutations; `results/run_logs/overnight/perm_null.log`): pending. It is filled in from `results/tables/overnight/perm_null_csimple.csv` when the runs finish.
