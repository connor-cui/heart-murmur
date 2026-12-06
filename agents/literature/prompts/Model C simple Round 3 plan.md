# Model C-simple: what to try next, and a Round 3 plan

This plan is built from the study's full record of C-simple: decisions D1 to D50, the D46 grid, Round 2 and its TabICL cell (R3). Every measured number below comes from that record. Expected effects are estimates, and the text says so where they are guesses.


## Summary

The next round should test the decision layer first. That is where C-simple loses the most, and where the cheapest repeatable gains have appeared. C-simple ranks murmur types well (macro AUC 0.82 to 0.93) but names rare types badly: recall is 0.25 for Mid, 0.35 for Plateau and 0.30 for Blowing. And 0.285 of murmur records get the wrong type, against 0.176 that are missed. Three post-hoc signals point at the same kind of fix: a prior shift with a hard presence gate, joint timing × shape decoding, and a small-sample TabICL head for timing. None of them has been confirmed.

I recommend a Round 3 of three nested contrasts, each building on the one before:

- **A, decision bundle:** C-simple's own probabilities with prior shift τ 1.5, a hard presence gate and joint timing × shape decoding, tested against C-simple. Nothing is refitted.
- **B, physics for timing and shape:** the 155 physics descriptors added to C-simple's all-children timing and shape heads, tested against A.
- **C, TabICL as a selectable type head:** inner CV may swap in a TabICL murmur-type head for each task, tested against B.
Everything else on the list below is exploratory. Two cautions apply to the whole round. First, the four-partition rule is strict. Rep3 erased both the decision-layer gain (+0.000) and the D46 search gain (−0.013), so a real effect of +0.03 can still come out Inconclusive. Second, τ 1.5 with a hard gate was also the best fixed configuration on shuffled labels, so part of its real-label gain may be luck. Testing it as one fixed, pre-declared rule is the only fair check.


## Where C-simple loses points

- **Wrong type more than missed murmurs.** Averaged over tasks and partitions, 0.285 of murmur records get the wrong type and 0.176 are called Normal.
- **Rare classes.** Plateau is recalled 25 of 72 times (18 called Decrescendo, 17 Diamond). Blowing is recalled 16 of 53 times (19 called Harsh, 18 Normal). Mid is recalled 3 of 12 times, and 6 are called Holo.
- **Soft murmurs.** They are detected 71 to 78% of the time, but their shape is fully right only 34% of the time, against 64% for loud murmurs.
- **Pitch false alarms.** 70 Normal children are called Low pitch.
- **The decision rule, more than the ranking.** AUCs far exceed the recalls, and class weights push mean P(Normal) to 0.57 to 0.70 against a true rate of 0.80. The model knows more than its argmax uses.
- **A label ceiling.** On 29 two-visit pairs, the labels agree with κ 0.46 (pitch) to 0.66 (timing). For pitch and shape, C-simple already agrees with the other visit's label about as well as the labels agree with each other.

## Ranked proposals

The table summarises the ten proposals, and each one is described after it. "Extra configs" counts the additional candidates inner CV would choose among, which is what feeds the winner's curse.

| # | Proposal | Status | Main target | Expected (main score) | Extra configs |
|---|---|---|---|---|---|
| 1 | Decision bundle: τ 1.5 + hard gate + joint timing × shape | Tested parts, combined | Wrong type; Mid, Plateau | +0.04 to +0.06 (guess) | 3 per task |
| 2 | Physics block on all-children timing and shape heads | Never run | Shape, Plateau | +0.01 to +0.03 | 0 |
| 3 | TabICL as a selectable type head | Partly run (R3) | Timing | 0 to +0.03 | 1 per task |
| 4 | Pitch × grade joint decoding | Never declared | Pitch | up to +0.01 | 3 |
| 5 | Finer systolic spectrum for pitch | Never declared | Low pitch, false alarms | up to +0.01 | 0 |
| 6 | Physics block tuned for soft murmurs | Partly tested | Soft murmurs | murmur-only 0 to +0.04 | 0 |
| 7 | Quality-aware beat pooling | Never declared | Soft murmurs | 0 to +0.02 | 0 |
| 8 | Location-masked per-spot targets | Never declared | Murmurs heard at few spots | 0 to +0.03 | 0 (new model) |
| 9 | All children, missing spots handled | Partly run (D44) | Rare classes, via more data | +0.01 to +0.03 | 0 |
| 10 | Bagged L2 with in-bag ANOVA | Cut, never run | Stability across partitions | 0 to +0.01 | 1 |


### Proposal 1: decision bundle on C-simple's probabilities

**Status:** a combination of tested parts. R0 (τ 1.5 + hard gate) and T (joint decoding on R0, with a PMI prior) both ran. The joint-frequency prior was recommended but never declared.

**What changes:** only the step after predict_proba. For each task, score = log p + (1 − τ) log π, with τ = 1.5 and π the class frequencies of the outer-training children. A child is Normal on every task if P(murmur) < 0.5. Otherwise, timing and shape are chosen together: the pair that maximises log p(t) + log p(s) + λ log P(t, s). P(t, s) is the add-one smoothed pair frequency among outer-training murmur children, and λ ∈ {0, 0.5, 1} is chosen on pooled inner out-of-fold scores.

**Why it should help:** the class weights over-correct, and a separate argmax per task ignores structure the labels carry. Every Mid murmur is Diamond (12 of 12), and no Early murmur is (0 of 41).

**Expected effect:** R0 gave +0.035, +0.036, +0.044 and +0.000 on the main score. Joint decoding on R0 added +0.027 to +0.049 murmur-only on timing and shape, which is roughly +0.01 to +0.02 on the main score. My guess for the bundle is +0.04 to +0.06 on three partitions and about +0.01 on rep3.

**Cost:** minutes and no refit, because csimple_ref.py already saves inner out-of-fold probabilities. It adds three λ candidates per task and fold.

**Risk:** the luck caveat in the summary. Also, Mid recall moved by at most one child under joint decoding, so most of that gain comes from shape.

    s = np.log(p) + (1 - tau) * np.log(prior)
    pair = argmax over (t, s) of log_pt[:, t] + log_ps[:, s] + lam * log_joint[t, s]

### Proposal 2: physics descriptors on the all-children timing and shape heads

**Status:** never run. It was named as a Round 3 candidate after D50.

**What changes:** append the 155 physics columns (cells.physics_child) to X for timing and shape only, before standardize(). The 17-setup menu and the selection rule stay the same. The presence gate keeps C-simple's own presence model, so Normal recall does not move.

**Why it should help:** the physics block measures what shape and timing are defined by: onset, offset, peak position, and rising or falling excess. Against R0 it raised shape by +0.077 to +0.108 on all four partitions. But those heads were trained on murmur children only, which cost timing and pitch. Keeping the Normal children should keep the timing and pitch skill while adding the shape gain.

**Expected effect:** shape +0.05 to +0.10 murmur-only, and +0.01 to +0.03 on the main score. Restricting the block to timing and shape is informed by Round 2, where pitch fell by 0.044 to 0.079 when the block was added. The declaration should say so.

**Cost:** a refit of two tasks per partition, a few minutes each with cached features. No extra configs.

**Risk:** 155 columns among 3,340 may be ignored by L1 and diluted by L2. If so, the effect will look like zero rather than negative.


### Proposal 3: TabICL as a selectable murmur-type head

**Status:** partly run. R3 used TabICL on murmur children only, with C-simple's gate. It beat R0 on three of four partitions (−0.004, +0.026, +0.015 and +0.072 murmur-only), almost all through timing (+0.043, +0.051, +0.068 and +0.211 against R0).

**What changes:** for each task and outer fold, inner CV chooses between the menu winner from proposal 2 and R3's TabICL type head. That head uses PCA-64 fitted label-free inside the fold, plus the 31 loudest-spot physics descriptors, with TabICL's defaults and random_state 0. The gate is unchanged.

**Why it should help:** TabICL predicts from the training rows in context and needs no tuning, which suits the roughly 95 murmur children per fold. Murmur-only training hurt the linear menu but not TabICL.

**Expected effect:** timing +0.04 or more where it is chosen; 0 to +0.03 on the main score. Letting inner CV choose avoids forcing TabICL onto shape, where R3 was below R2.

**Cost:** about 80 extra TabICL fits per partition (4 inner × 5 outer × 4 tasks), under an hour. One extra config per task.

**Risk:** inner CV picks winners noisily (18 distinct winners in 25 slots in D46), and TabICL's variation across seeds has not been measured.


### Proposal 4: pitch × grade joint decoding

**Status:** never declared. **What changes:** decode pitch and grade together, as in proposal 1, using the fact that High pitch is grade III in 30 of 31 children. **Targets:** confusions among Low, Medium and High. **Expected:** pitch +0.01 to +0.03, main score up to +0.01. **Cost:** minutes and three configs. It stays exploratory because grade itself is outside the main score.


### Proposal 5: a finer systolic spectrum for pitch

**Status:** never declared. **What changes:** add a two-resolution systolic spectrum per spot for the pitch head: Welch windows of 64 to 100 ms, 10 to 15 Hz bins, 50 to 400 Hz, systole minus diastole. **Targets:** Low vs Medium pitch, and the 70 Normal-to-Low false alarms that the coarse bands cannot resolve below 400 Hz. **Expected:** pitch 0 to +0.03, main score up to +0.01. **Cost:** new feature extraction from the audio, about an hour. No extra configs.


### Proposal 6: a physics block tuned for soft murmurs

**Status:** partly tested. **What changes:** add a 3 dB threshold next to the 6 dB one, the IQR of each descriptor over beats, and a spectral rolloff. **Targets:** soft murmurs, whose excess often stays under 6 dB, so their onset, offset and duration come out empty. **Expected:** murmur-only 0 to +0.04. **Cost:** a feature recompute, and no extra configs if it replaces the current block.


### Proposal 7: quality-aware beat pooling

**Status:** never declared. **What changes:** in recording_features(), take the median over the cleanest half of the beats (lowest diastolic floor) instead of all beats. **Targets:** soft murmurs buried in noisy beats. **Expected:** 0 to +0.02. **Cost:** a feature recompute. **Risk:** with fewer beats the IQR gets noisier.


### Proposal 8: location-masked per-spot targets

**Status:** never declared. The copied-label per-spot arm ran in D46 and was never chosen. **What changes:** train a per-spot model whose label is the murmur where CirCor marks it as audible and Normal elsewhere. Then read the child's answer from the spot with the highest murmur probability. **Targets:** soft murmurs heard at one or two spots, which the four-spot concatenation dilutes. **Expected:** 0 to +0.03. **Cost:** a new training loop. **Risk:** most-audible-location labels exist for only 120 children.


### Proposal 9: all children, with missing spots handled

**Status:** partly run. D44 added 344 partial-spot children with missing spots filled by the training mean, and scored −0.014. **What changes:** add missing-spot indicator columns, and fill a missing spot from the same child's other spots rather than the training mean. **Why:** the learning curve was still rising (+0.022 from 75% to 100% of the data), and the rarest classes have only 12 to 33 children. **Expected:** +0.01 to +0.03. **Risk:** D44 shows these children can hurt, possibly because they differ from the four-spot cohort.


### Proposal 10: bagged L2 with in-bag ANOVA

**Status:** cut from D46, never run. **What changes:** a menu entry that averages 50 L2 models, each fitted on a bootstrap sample with its own ANOVA filter. **Targets:** instability rather than accuracy. Choices change from fold to fold in every task, and results swing by about 0.06 between partitions. **Expected:** 0 to +0.01 on average, but smaller swings make the four-partition rule easier to meet. **Cost:** about 10 times one L2 fit. One extra config.


## Ideas considered and rejected

- **Trees, random forests, boosting, KNN, naive Bayes and RBF SVM:** all tested in model C on these features. None was chosen and all scored lower.
- **Murmur-only type heads with the linear menu:** C1 was negative on all four partitions.
- **Pretrained audio embeddings instead of the cycle features:** C-ast lost 0.080. As additions they are expected to add about zero, and fine-tuning is not possible on CPU.
- **Re-running the cut D46 cells as a broad search:** no result has touched them, but a search that size costs about +0.044 in winner's-curse optimism, and their expected effects are near zero (catch22, scattering, 12- or 4-bin phase grids).
- **The 9- and 11-band layouts, Wiener denoising and per-spot decision fusion:** all ran in D46 and were never chosen.
- **MIL beat pooling:** over 35 CPU-minutes per cell, and judged not worth it.
- **SMOTE with LDA-type rules, and label-changing audio augmentation:** excluded for design reasons that still hold.
- **The Normal offset:** −0.001 and +0.003, no effect.
- **Prior-corrected probabilities as the decision rule:** better calibrated, but timing recall fell from 0.588 to 0.450.
- **Ordinal grading:** grade is outside the main score and is mostly a spread variable.

## Round 3 design

The reference is C-simple with the trained heartbeat finder, scored by argmax, on the D46 folds of all four partitions. The three contrasts are nested, so each one asks a single question.

| Contrast | New cell | Compared with | Scale | Question |
|---|---|---|---|---|
| A | C-simple probabilities + τ 1.5 + hard gate + joint timing × shape decoding | C-simple (argmax) | Main score | Does the decision layer help? |
| B | A's decision layer on timing and shape heads refit with the physics block | A | Murmur-only | Do physics descriptors help name the type? |
| C | B with TabICL as a selectable murmur-type head | B | Murmur-only | Does a small-sample head help? |

**Decision rule.** Bonferroni over three contrasts. Better: the lower bound of the two-sided 98.3% interval is above 0 on all four partitions. Equivalent: the 90% interval lies inside ±0.03 (main score) or ±0.04 (murmur-only) on all four. Harm flag: any task's upper bound is below 0 on two or more partitions. Otherwise Inconclusive. The paired stratified child bootstrap stays as in D46 and D50 (2,000 draws, seed 0).

**Named model.** Take the last cell in the chain A, B, C whose own contrast and every earlier contrast is Better. If A is not Better, C-simple stays.

**Pre-declared secondary analysis.** Rep3 has erased two earlier gains, so also report each contrast pooled over the four partitions, with a Nadeau-Bengio corrected interval and the Bayesian correlated t-test (ROPE ±0.03 main, ±0.04 murmur-only). This analysis is descriptive and cannot name a model.

**Exploratory only:** proposals 4 to 10, other gate thresholds and τ values, and the calibration, conformal and abstention analyses on the new cells.

**Order of work:**

1. Write the declaration (D51) into the decision log before any result, including the timing-and-shape restriction in B and the reason for it.
2. Summarise C-simple permutation nulls 3 to 5, which already finished, so the null rests on more than two runs.
3. Run A from the saved inner out-of-fold probabilities.
4. Refit timing and shape with the physics block for B.
5. Run the TabICL inner selection for C.
6. Run the exploratory items, then write everything up with per-class recall for Mid, Plateau, Blowing and Low pitch.

## Open questions that would change this ranking

- **Why rep3 differs.** C-simple scores highest there (0.673) and the gains vanish. If rep3's folds are unusual, the all-four rule may be out of reach for any real +0.03 effect, and the pooled analysis should become primary.
- **Whether τ 1.5 is partly luck.** It was the best fixed setup on shuffled labels. Summarising grid nulls 2 to 4, which exist, would show how often it wins by chance.
- **Whether physics descriptors help when the heads see Normal children.** Round 2 only tested them on murmur-only heads.
- **How stable TabICL is.** Its spread across random seeds has not been measured.
- **The real murmur-only detection limit.** It has only been converted from the main-score figure, not computed from bootstrap variance.
- **How much of the error is label noise.** With κ 0.46 to 0.66 on 29 pairs, some Plateau and Blowing errors may be unfixable. A blinded relabelling of the children every model gets wrong would settle it.
