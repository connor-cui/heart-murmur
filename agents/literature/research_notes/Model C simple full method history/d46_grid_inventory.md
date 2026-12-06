# D46 pre-registered method grid ("overnight search"): full inventory of declared, run and cut cells, and results

All paths are relative to the project root `D:/Connor's_Drive/heart-murmur/`. Every number below was read from the named file, or recomputed directly from the named CSV/JSON (recomputation scripts were read-only parsers; nothing in the project was changed). Status labels used throughout:

- **RUN-chosen**: the cell ran (real labels, all 4 partitions) and inner CV picked it at least once for some task and outer fold. "Standalone" means it won on its own; "vote member only" means it won only as one of the four members of a soft-vote candidate.
- **RUN-never-chosen**: the cell ran on all 4 partitions (and the null) but inner CV never picked it, standalone or as a vote member, on any task, fold, partition or procedure.
- **CUT-never-run**: declared, then cut for budget. It has no real-label result on any partition. Do NOT describe these as "tested".
- **EXCLUDED-never-run**: ruled out at declaration (X-level reasoning or practical install/licence blocks). Never became cells.

Pointers to other notes (out of scope here): the D1-D50 chronology outside the grid, C-simple code internals, and Round 2 (D50, `results/tables/overnight/round2/`) are covered by other researchers.

## 1. Grid axes, cells, and how 110 active cells expand to 1,452 candidates

### Takeaway
The grid was declared with 139 Tier-1 cells built on 11 spec axes. After two budget amendments, 110 cells ran (2 reference, 100 H, 2 M bagging, 6 controls). Inner CV chose among 1,452 candidates per task. That count is 121 "bases" × 4 prior-shift τ levels × 3 presence-gate levels. The 121 bases are 108 single cells, 9 four-family soft votes, and 2 per-spot cells × 2 fusion rules. The deployable procedure saw 1,296 of them, because the 13 expert-mark cells (156 candidates) are excluded.

### Cited Findings
**Axes and levels (spec keys in every cell):** `seg, clean, layout, agg, family, spot, reduce, clf, imb, aug, ens` — [grid.yaml](code/configs/grid/grid.yaml). Level counts among the 139 declared cells, active vs cut (parsed from grid.yaml; a cell is cut if it carries a `cut:` field):
- seg (segmenter/front end): active plain 81, expert 13, wiener 12, fixed 4; cut plain 19, expert 5, fixed 5 — [grid.yaml](code/configs/grid/grid.yaml)
- clean: active none 108, fdenoise 2; cut trim 2 — [grid.yaml](code/configs/grid/grid.yaml)
- layout: active b8_26 102, p9_26 4, h11_26 4; cut b8_12 6, b8_4 6 (the phase-bin cells) — [grid.yaml](code/configs/grid/grid.yaml)
- agg (beat aggregation): active mediqr 102, pct 8; cut mil 3, trim 2 — [grid.yaml](code/configs/grid/grid.yaml)
- family (added features): active none 58, mfcc 26, stats 26; cut catch22 2, scatter 1, envpca 1 — [grid.yaml](code/configs/grid/grid.yaml)
- spot (spot fusion): active concat 100, sym 8, perspot 2; cut aud 1, concatmean 1 — [grid.yaml](code/configs/grid/grid.yaml)
- reduce: active none 72, anova 19, spotpca 19 — [grid.yaml](code/configs/grid/grid.yaml)
- clf: active csimple 2, l2lr 24, l1lr 9, plslr 21, pcalda 24, slda 21, nsc 9; cut l2lr 12, slda 6, pcalda 5, mil 3, ridge 2, lgbm 1 — [grid.yaml](code/configs/grid/grid.yaml)
- imb: active cw 108, bag 2; cut smote 1. aug and ens are "none" in every cell — [grid.yaml](code/configs/grid/grid.yaml)

**What the levels mean:**
- Segmenters: `expert` = the experts' .tsv marks (oracle); `plain_<partition>` = the D42 trained finder (cross-fitted per partition); `wiener_<partition>` = finder trained and run on Wiener-denoised sound; `fixed` = fixed 0.8 s windows, no heartbeat alignment (negative control). Clean-up: `trim` = drop first/last 1 s plus Schmidt spike removal; `fdenoise` = Wiener-denoise the feature input (negative control) — [frontend_extract.py](code/analysis/overnight/grid/frontend_extract.py)
- Layouts: B8 = the project's 8 bands 25-2,000 Hz; P9 = Potes' 9 bands 25-400 Hz; H11 = P9 + 400-800 + 800-2,000 Hz. Phase bins 26 = 3/12/3/8 per S1/systole/S2/diastole, 12 = 2/5/2/3, 4 = 1/1/1/1. `b8_26_mediqr` is "the exact C-simple 835-vector" — [frontend_extract.py](code/analysis/overnight/grid/frontend_extract.py)
- Aggregation: `pct` = 10th/50th/90th percentiles over beats; `trim` = 20% trimmed mean + IQR. Families: `mfcc_state` = 13 MFCCs per state (52 features); `stats` = state durations, ratios, skewness, kurtosis (21 features); `env_sys/env_dia` = 4-band log-energy envelopes, 32 points per beat (used by the cut envpca cell) — [frontend_extract.py](code/analysis/overnight/grid/frontend_extract.py)
- Spot fusion: `concat` (C-simple), `sym` = symmetric mean+max over spots, `perspot` = per-spot models fused at decision level by mean or geometric mean — [decisions.md D46](docs/decisions.md); [procedure.py](code/analysis/overnight/grid/procedure.py)
- Classifier hyper-parameter grids, most regularised first: l2lr C ∈ {1e-4 … 0.1}; l1lr C ∈ {0.01, 0.03, 0.1, 0.3}; plslr k ∈ {1, 2, 4, 8} (k = 16 dropped for cost); pcalda k ∈ {8, 16, 32, 64}; slda shrinkage ∈ {OAS, 0.9, 0.6, 0.3}; nsc threshold ∈ {8, 4, 2, 1, 0}; reductions anova top-k ∈ {50, 200, 800}, spotpca ∈ {5, 10, 20} — [models.py](code/analysis/overnight/grid/models.py)
- Reference cells keep C-simple's 17-setup menu and its menu-order tie rule. `csimple_ref.py` copies `model_c_probabilities.py` verbatim, and a test checks equality on primary — [decisions.md D46](docs/decisions.md)

**Declared blocks (139 cells: 2 reference, 100 H, 27 M, 4 L, 6 controls)** — [decisions.md D46](docs/decisions.md):
- B1 (H, fully crossed): family {none, MFCC, stats} × classifier {L2-LR, L1-LR, PLS-DA→LR, PCA→LDA, shrinkage LDA, nearest shrunken centroids} × reduction {none, ANOVA top-k, per-spot PCA}, with the D42 finder. 3×6×3 = 54 cells, all active — [grid.yaml](code/configs/grid/grid.yaml)
- B2 (H): segmenter {expert, Wiener-finder} × family {none, mfcc, stats} × 4 classifiers {l2lr, plslr, pcalda, slda} = 24 cells, plus 4 fixed-window control cells — [grid.yaml](code/configs/grid/grid.yaml)
- B3 (H): beat aggregation {median+IQR, pct} × spot aggregation {concat, sym} × 4 classifiers, excluding the base corner = 12 cells — [grid.yaml](code/configs/grid/grid.yaml)
- B4: balanced bagging × {L2-LR + spotPCA, PCA→LDA + ANOVA} (2 M cells, kept); SMOTE × L2-LR after ANOVA (1 L cell, cut) — [grid.yaml](code/configs/grid/grid.yaml)
- M/L one-at-a-time levels: band layouts p9_26 and h11_26 × 4 classifiers (8, block "M band layout" but priority H, active); fdenoise control × {l2lr, pcalda} (2, active); per-spot decision fusion × {l2lr, pcalda} (2, active); plus the 29 cells later cut (Section 2) — [grid.yaml](code/configs/grid/grid.yaml)

**Final active count:** "Remaining grid: 110 cells: 2 reference, 100 H, 2 M (bagging), 6 controls" — [decisions.md D46 amendment 4](docs/decisions.md). Confirmed by parse: B1 54 + B2 24 + B3 12 + bands 8 + per-spot 2 = 100 H; controls 4 fixed + 2 fdenoise = 6 — [grid.yaml](code/configs/grid/grid.yaml). `n_cells: 110` in every partition's summary — [primary_real/summary.json](results/tables/overnight/primary_real/summary.json)

**Tier 2 (computed from saved probabilities, no refit)** — [procedure.py](code/analysis/overnight/grid/procedure.py); [grid.yaml](code/configs/grid/grid.yaml):
- Calibration: one temperature per (cell, task, outer fold), fitted on that fold's inner out-of-fold probabilities (class-balanced log loss, 41 temperatures from 0.1 to 10). It is always applied, so it is not a candidate level. Inner-score temperatures are cross-fitted over the inner folds (amendment 1).
- Total τ ∈ {1, 0.5, 0, 1.5}: score_c = log p_c + (1 − τ) log π_c. τ = 1 is the cell as fitted (balanced weights or equal priors); τ = 0 puts the prior back; τ = 1.5 over-corrects.
- Gate ∈ {none, soft, hard}, using the cell's own presence model, which is fitted on all children. Soft = P(Normal) replaced by P(no murmur). Hard = Normal if P(murmur) < 0.5, else the best murmur class.
- Vote: soft vote of the calibrated probabilities of l2lr, l1lr, plslr and pcalda on the same front end and reduction. It exists only where all four exist, which means the 9 B1 front ends, because L1-LR was cut from B2/B3.
- Fusion: mean or geo, per-spot cells only.

**Expansion to 1,452 (recomputed from candidate names in `candidates_outer.csv`):** 1,452 rows; 1,404 have fusion "None" and 48 have mean/geo (24 each); each τ level appears 363 times; each gate 484 times; there are 119 distinct base hashes, of which 9 are 4-member votes — [primary_real/candidates_outer.csv](results/tables/overnight/primary_real/candidates_outer.csv). Arithmetic: (108 single non-per-spot cells + 9 votes + 2 per-spot cells × 2 fusions) = 121 × 4 τ × 3 gates = 1,452. `n_candidates_scored: 1452` — [primary_real/winners_curse.json](results/tables/overnight/primary_real/winners_curse.json). Deployable selection rows report `n_candidates` 1,296 and oracle rows 1,452 — [primary_real/selection_deployable.csv](results/tables/overnight/primary_real/selection_deployable.csv), [selection_oracle.csv](results/tables/overnight/primary_real/selection_oracle.csv). 1,452 − 13 expert cells × 12 = 1,296.

**Changes vs C-simple inside new cells (reference cells unchanged):** L1-LR is one-vs-rest liblinear (C-simple uses multinomial saga, tol 1e-2, found non-converged in D37). L2-LR is solved on full-rank PCA scores. Shrinkage LDA uses Woodbury algebra. Grids are widened at the Phase 1 edges (L2 C = 1e-4, PLS k = 1, LDA k = 8). Non-converged grid points are excluded by rule — [decisions.md D46](docs/decisions.md)

### Inferences
- Only 4 of the 11 axes were crossed with each other (family × classifier × reduction in B1; segmenter × family × 4 classifiers in B2; aggregation × spot × 4 classifiers in B3). Band layout, clean-up, per-spot fusion and bagging were each tested one at a time from the base (D42 finder, b8_26, median+IQR, concat, no added family). So, for example, MFCC was never tried with p9/h11 bands or with pct/sym aggregation.
- Because vote candidates exist only on B1 front ends, the "4 C-simple families voted" idea was never tested on Wiener, expert, pct or sym front ends.

### Gaps
- `grid_spec.py` writes grid.yaml but I did not trace every est_min value; per-cell time estimates are in grid.yaml if needed.

## 2. Items cut or excluded (never run)

### Takeaway
29 declared cells were cut before any real-label result was read: 3 MIL cells (amendment 3) and 26 L/M cells (amendment 4). They have no real-label results and also no null results. Another 11 levels were cut at declaration, before they were ever made into cells, and 8 levels were excluded outright. None of these may be called "tested".

### Cited Findings
**CUT-never-run, amendment 3 (2026-12-04 ~13:50, before any real-label result): 3 MIL beat-pooling cells** (seg ∈ {plain, expert, fixed} × agg=mil × clf=mil). Null versions ran "more than 35 CPU-minutes each, unfinished" against a 13-minute estimate. With about 36 beats per recording, the beat-instance matrix is about 600 children × 4 spots × 36 beats. They were cut from both the null and the real grids; "No real-label MIL cell had started" — [decisions.md D46 amendment 3](docs/decisions.md); [grid.yaml cut_for_budget](code/configs/grid/grid.yaml) ("measured cost > 10x estimate").

**CUT-never-run, amendment 4 (2026-12-04 ~15:00, before any real-label result): 26 unstarted cells, "all L cells, then M cells from the end of the priority order", cut from every partition and label mode.** Reason: processor queue about 110 threads, cells more than 5× over estimate, free RAM under 0.7 GB — [decisions.md D46 amendment 4](docs/decisions.md). The 26 cells, from grid.yaml `cut:` fields:
- Phase bins 12 (b8_12) and 4 (b8_4) × seg {plain, expert, fixed} × clf {l2lr, slda}: 12 cells (M)
- Trim + spike clean-up (clean=trim) × {l2lr, pcalda}: 2 (M)
- catch22 family × {l2lr, pcalda}: 2 (M)
- 20% trimmed-mean beat pooling (agg=trim) × {l2lr, pcalda}: 2 (M)
- Audibility-weighted spots (spot=aud) × pcalda: 1 (M); concat+mean spots (spot=concatmean) × pcalda: 1 (M)
- Ridge × {no reduction, ANOVA}: 2 (M)
- LightGBM + spotPCA: 1 (L); scattering family × l2lr: 1 (L); envelope FPCA (envpca) + spotPCA × l2lr: 1 (L); SMOTE × L2-LR after ANOVA: 1 (L)
- Total: 4 L + 22 M = 26 — [grid.yaml](code/configs/grid/grid.yaml)
- Decisions.md lists the losses: "phase bins 12 and 4, trim and spike clean-up, catch22, trimmed-mean pooling, audibility and concat+mean spots, ridge, LightGBM, scattering, envelope PCA, SMOTE". These go to `docs/next_actions.md`. "D30's audibility idea is still tested in Phase 6 (D49 item 1)" — [decisions.md D46 amendment 4](docs/decisions.md)
- Kept despite the rule: the two balanced-bagging cells, "because resampler × classifier is a required crossed interaction" — [decisions.md D46 amendment 4](docs/decisions.md)

**CUT-never-run at declaration (never made into cells)** — [grid.yaml cut_for_budget](code/configs/grid/grid.yaml); [decisions.md D46](docs/decisions.md):
- elastic-net LR (68 min per cell without reduction in the pilot). The yaml says "kept after ANOVA top-k", but no enet cell exists among the 139, and grid.yaml's own elastic-net (M) entry is also cut.
- stability-selected L1 (more than 2 h per cell)
- joint stacking on all-task OOF probabilities
- ordinal grading (Frank-Hall)
- beat bootstrap augmentation (code kept and tested)
- bagged winner (M ensembling)
- balanced bagging of shrinkage LDA; bagged-winner L2-LR; audibility/concat+mean spots with L2-LR
- B2 and B3 with L1-LR (so the four-family vote exists only for B1 front ends)
- PLS-DA k = 16

**EXCLUDED-never-run** — [grid.yaml excluded](code/configs/grid/grid.yaml); [decisions.md D46](docs/decisions.md):
- SMOTE × {LDA, shrinkage LDA, shrunken centroids, QDA}: "does nothing or harms these rules in high dimensions (Blagus & Lusa 2013)"
- label-corrupting augmentation (pitch shift, time stretch, time reversal, gain)
- frozen AST, CNN14, BEATs encoders ("already run (C-ast 0.555, CNN14+AdaBN 0.500)")
- MiniRocket/MultiRocket (installing aeon would downgrade numpy 2.5.5→2.3.5, pandas and scipy)
- pyPCG Springer segmenter (needs Microsoft C++ Build Tools)
- TabPFN v2 (licence token not set)
- CardioPHON encoder (L, not budgeted)
- partial-spot children (extra data; Phase 6 / D49 only)

**Amendment numbering:** decisions.md has "D46 amendment 1" (bug fixes), "D46 note 2" (quick null gate), "D46 amendment 3" (MIL) and "D46 amendment 4" (budget rule). There is no entry titled "amendment 2" — [decisions.md](docs/decisions.md). Amendment 1 fixes: the L1-LR intercept is no longer penalised; the audibility cross-fit is grouped by child; failure rows exclude that task of that cell; inner-score temperatures are cross-fitted; BLAS threads are limited; Li & Ji eigenvalues are rounded. "No outer-test leakage or grouping error was found" — [decisions.md D46 amendment 1](docs/decisions.md)

**Also not done:** D47 and D48 (audit-and-refine rounds, Phases 4-5) and D49 (Phase 6 reruns) "were not run before this result; they are now post hoc" — [decisions.md D46 result](docs/decisions.md). D50 lists "the cut D46 cells" under "Not done in this round" — [decisions.md D50](docs/decisions.md)

### Inferences
- MIL beat pooling, phase-bin resolution (12 or 4 bins), catch22, scattering, envelope FPCA, ridge, LightGBM, SMOTE, trimmed-mean pooling, trim/spike clean-up, audibility-weighted spots and concat+mean spots have no D46 result of any kind. A summary that calls them "tested in the grid" is wrong.
- The amendment 3 text says the "beat-dependent representation × three segmenters" interaction "is still covered by the phase-bin cells". Amendment 4 then cut all 12 phase-bin cells, so that interaction ended up untested in the grid. The only segmenter crossing that ran is B2 (expert and Wiener × family × 4 classifiers, plus fixed-window controls).

### Gaps
- I did not open `docs/next_actions.md` to confirm each cut item's wording there.

## 3. Which cells ran but were never chosen, and which were chosen most per task

### Takeaway
On real labels (4 partitions × 2 procedures × 5 tasks × 5 outer folds = 200 selections), only 27 of the 110 run cells were ever chosen: 18 standalone and 9 only as vote members. The other 83 never won anything. Winners are concentrated on the D42-finder front end with ANOVA top-k plus MFCC or stats features (PLS, L2-LR, PCA-LDA, or the four-family vote) for timing, shape and grading. For pitch and quality, inner CV mostly picked C-simple itself (the reference cell). Every shrinkage-LDA, NSC, Wiener, B2 expert, fixed-window, band-layout, fdenoise, per-spot and bagging cell was RUN-never-chosen.

### Cited Findings
All counts were recomputed from the `winner` and `winner_members` columns of `selection_deployable.csv` and `selection_oracle.csv` in [primary_real](results/tables/overnight/primary_real/), [rep1_real](results/tables/overnight/rep1_real/), [rep2_real](results/tables/overnight/rep2_real/) and [rep3_real](results/tables/overnight/rep3_real/). Each file has 25 rows (5 tasks × 5 outer folds).

**B1 status matrix (54 cells; C = RUN-chosen standalone, V = RUN-chosen only as a vote member, – = RUN-never-chosen):**

| family / reduce | l2lr | l1lr | plslr | pcalda | slda | nsc |
|---|---|---|---|---|---|---|
| none / none | – | – | – | – | – | – |
| none / anova | C | V | C | C | – | – |
| none / spotpca | – | – | C | – | – | – |
| mfcc / none | – | – | – | – | – | – |
| mfcc / anova | C | V | C | C | – | – |
| mfcc / spotpca | – | – | C (grading only) | – | – | – |
| stats / none | V | V | V | V | – | – |
| stats / anova | C | C | C | C | – | – |
| stats / spotpca | V | V | C | V | – | – |

**Other run cells:**
- Reference C-simple (plain D42 finder): RUN-chosen; the most chosen cell (49 task-fold wins across the 8 partition×procedure runs).
- Reference C-simple (expert marks): RUN-chosen (7 wins, oracle procedure only: pitch 4, quality 2, grading 1).
- B3: pct+sym+l2lr chosen (4, shape); pct+sym+plslr chosen (2, pitch); mediqr+sym+plslr chosen (1, pitch). RUN-never-chosen: all 4 pct+concat cells, mediqr+sym {l2lr, pcalda, slda}, pct+sym {pcalda, slda}.
- B2 expert × {none, mfcc, stats} × {l2lr, plslr, pcalda, slda} (12): all RUN-never-chosen.
- B2 Wiener-finder × family × 4 classifiers (12): all RUN-never-chosen.
- Fixed 0.8 s windows control × 4 (4): all RUN-never-chosen.
- Band layouts p9_26 × 4 and h11_26 × 4 (8): all RUN-never-chosen.
- fdenoise control × {l2lr, pcalda} (2): RUN-never-chosen.
- Per-spot decision fusion × {l2lr, pcalda}, mean and geo (2 cells, 4 bases): RUN-never-chosen.
- Balanced bagging × {l2lr+spotpca, pcalda+anova} (2): RUN-never-chosen.
- Vote candidates: chosen on the fronts {none+anova, mfcc+anova, stats+anova, stats+none, stats+spotpca}; never chosen on {none+none, none+spotpca, mfcc+none, mfcc+spotpca}.
- Totals: 83 of 110 run cells were never chosen; 27 were chosen (18 standalone + 9 vote-only).

**Most-chosen per task, deployable procedure only (20 selections per task = 4 partitions × 5 folds):**
- **Timing:** 4-family vote on mfcc+ANOVA 6; votes in total 10 (mfcc+anova 6, none+anova 2, stats+anova 2); stats+ANOVA+PCA-LDA 2; mfcc+ANOVA+PLS 2; C-simple 1. ANOVA is in 19 of 20.
- **Shape:** mfcc+ANOVA+L2-LR 6; votes 7 (mfcc+anova 2, stats+anova 2, stats+none 1, stats+spotpca 1, none+anova 1); B3 pct+sym+L2-LR 2; stats+ANOVA+PLS 2; stats+ANOVA+L1-LR 1; mfcc+ANOVA+PCA-LDA 1; C-simple 1.
- **Pitch:** C-simple (plain) 12; stats+ANOVA+PLS 3; none+ANOVA+PLS 2; mfcc+ANOVA+L2-LR 1; mediqr+sym+PLS 1; pct+sym+PLS 1.
- **Quality:** C-simple (plain) 11; mfcc+ANOVA+L2-LR 2; stats+ANOVA+L2-LR 2; others 1 each (none+spotPCA+PLS, none+ANOVA+L2-LR, votes on mfcc+anova and stats+anova, stats+ANOVA+PLS).
- **Grading (not in main score):** mfcc+spotPCA+PLS 5; stats+spotPCA+PLS 4; mfcc+ANOVA+PLS 3; stats+ANOVA+PLS 2; vote none+anova 2; four others 1 each.

**Factor shares across both procedures (40 selections per task):**
- seg = plain in 40/40 for timing and shape; expert only 4/40 for pitch, 2/40 for quality and 1/40 for grading, always via the expert C-simple reference.
- layout = b8_26 in 200/200 selections.
- reduce = ANOVA for timing 38/40 and shape 30/40.
- family mfcc/stats for timing 32/40 and shape 32/40, but "none" for pitch 33/40 and quality 27/40.

**Tier-2 levels chosen (40 per task, both procedures):**
- timing: τ1.0 + no gate 36/40
- shape: hard gate 36/40 (τ1.0 hard 22, τ1.5 hard 14)
- pitch: τ1.5 hard 19, τ1.0 none 9, τ1.0 hard 5, τ0.5 hard 5, τ1.5 soft 2
- quality: hard gate 40/40 (τ1.0 19, τ1.5 18, τ0.5 2, τ0.0 1)
- grading: τ1.0 none 27/40

**Ties logged per run (sum over 25 selections):** primary 2/2, rep1 6/3, rep2 3/3, rep3 7/7 (deployable/oracle); null 0/0 — [selection_*.csv](results/tables/overnight/).

The REPORT summarises the winners this way: they "usually added MFCC-per-state or statistics features with an ANOVA filter, and often a hard presence gate" — [REPORT.md, Pre-registered method grid](REPORT.md).

**Null run selections differed:** on primary_null1 the most frequent winners were pct+sym+PCA-LDA (pitch, 6 of 10), mediqr+sym+PCA-LDA (timing, 4) and mfcc+spotPCA+L1-LR (pitch, 4). Under the null even an NSC cell was picked (timing, 2) — [primary_null1/selection_*.csv](results/tables/overnight/primary_null1/).

**What each run cell achieved as a fixed configuration** (recomputed from `candidates_outer.csv`, outer main score at τ = 1, no gate, mean of the 4 partitions; this is post hoc and NOT a nested estimate, so it carries winner's-curse optimism) — [<partition>_real/candidates_outer.csv](results/tables/overnight/primary_real/candidates_outer.csv):
- Top fixed cells: plain+stats+ANOVA+PLS 0.681; plain+none+ANOVA+PLS 0.681; plain+mfcc+ANOVA+PLS 0.679; vote on stats+ANOVA 0.678; B3 pct+sym+PLS 0.677; vote on mfcc+ANOVA 0.677; vote on none+ANOVA 0.676.
- C-simple reference (plain) at τ1/no gate: 0.647/0.643/0.636/0.673 (mean 0.650), identical to the reference_main values in the contrasts. Its best Tier-2 variant averaged 0.690.
- Expert C-simple at τ1/no gate: mean 0.640.
- Wiener cells: 0.622-0.666 (best Wiener+mfcc+PCA-LDA 0.666). B2 expert cells: 0.589-0.640. Band layouts: p9 0.619-0.657, h11 0.615-0.655. fdenoise: 0.665 (PCA-LDA), 0.648 (L2-LR). Per-spot fusion: 0.631-0.648. Bagging: 0.641 (PCA-LDA+ANOVA), 0.620 (L2-LR+spotPCA). NSC cells: 0.609-0.657.
- Fixed 0.8 s windows: 0.484-0.520, the clear bottom (negative control behaved as expected).
- Best fixed configuration per partition, all Tier-2 levels: primary B3 pct+sym+PLS, τ1.0, hard gate, 0.693; rep1 pct+sym+shrinkage LDA, τ1.5, no gate, 0.694; rep2 expert C-simple, τ1.5, hard gate, 0.696; rep3 pct+sym+shrinkage LDA, τ1.5, no gate, 0.6945 — [<partition>_real/winners_curse.json](results/tables/overnight/primary_real/winners_curse.json) with members from candidates_outer.csv.

### Inferences
- The pct+sym+shrinkage-LDA cell was the best fixed configuration on two partitions (rep1, rep3), yet inner CV never selected it. This is an example of post-hoc "best cell" results that the nested procedure could not find, which is why the D46 headline is the nested estimate, not the best cell.
- `plain none anova slda` and `plain stats anova slda` have identical fixed scores on all four partitions (0.663/0.673/0.673/0.672), and the NSC ANOVA pair is nearly identical. A plausible reading, not verified, is that the ANOVA top-k filter dropped every stats feature for these classifiers' chosen k.
- For pitch and quality the search mostly fell back to C-simple's own cell plus a τ/gate tweak. So most of the measured gain came from timing and shape, where added MFCC/stats features with ANOVA, and voting, were selected.

### Gaps
- The Phase 8 descriptive outputs declared in D46 (specification curve, per-attribute ANOVA/fANOVA effects, file `effects_per_attribute.csv` in `explain.py`'s docstring) were not found in `results/tables/overnight/<partition>_real/`. Factor-effect sizes therefore cannot be cited from a project file; the selection and fixed-score counts above are my recomputation.
- The choice counts merge the deployable and oracle runs where noted. They often pick the same winner, so the 40-per-task numbers double-count.

## 4. Results per partition, verdict, winner's curse, null, effective number, per-task deltas

### Takeaway
Both confirmatory contrasts were **Inconclusive**. Deployable: +0.018 (primary), +0.048 (rep1), +0.050 (rep2), −0.013 (rep3). The 95% lower bound is above 0 only on rep1 and rep2, and no 90% CI fits inside ±0.03. The null nested estimates (0.266 deployable, 0.275 oracle) sat at chance (0.271). The best fixed configuration on the null scored 0.319, +0.044 above the nested estimate, which measures selection optimism. Shape improved on all four partitions.

### Cited Findings
**Verdict table** — [d46_verdict.csv](results/tables/overnight/d46_verdict.csv) (written by `code/analysis/overnight/d46_verdict.py`):

| Procedure | Partition | Nested main | C-simple ref | Diff | 95% CI | 90% CI |
|---|---|---|---|---|---|---|
| deployable (vs C-simple, D42 finder) | primary | 0.6653 | 0.6475 | +0.0178 | [−0.0128, +0.0496] | [−0.0070, +0.0446] |
| deployable | rep1 | 0.6912 | 0.6434 | +0.0478 | [+0.0194, +0.0791] | [+0.0239, +0.0740] |
| deployable | rep2 | 0.6859 | 0.6362 | +0.0497 | [+0.0219, +0.0798] | [+0.0258, +0.0746] |
| deployable | rep3 | 0.6600 | 0.6731 | −0.0131 | [−0.0458, +0.0195] | [−0.0411, +0.0155] |
| oracle (vs C-simple, expert marks) | primary | 0.6680 | 0.6444 | +0.0236 | [−0.0132, +0.0643] | [−0.0077, +0.0571] |
| oracle | rep1 | 0.6955 | 0.6332 | +0.0623 | [+0.0265, +0.0968] | [+0.0323, +0.0916] |
| oracle | rep2 | 0.6915 | 0.6368 | +0.0547 | [+0.0178, +0.0916] | [+0.0247, +0.0856] |
| oracle | rep3 | 0.6600 | 0.6453 | +0.0147 | [−0.0285, +0.0559] | [−0.0214, +0.0516] |

- Rule: Better = 95% lower bound > 0 on all four partitions; Equivalent = 90% CI within ±0.03 on all four; else Inconclusive. "Better fails: the 95% lower bound is above 0 on 2 of 4 partitions for each contrast. Equivalent fails: no 90% CI lies inside +/-0.03" — [decisions.md D46 result](docs/decisions.md)
- The deployable contrast is the primary one. The pair is outside the Holm family of `docs/evaluation_protocol.md`, with no p-values — [decisions.md D46](docs/decisions.md)
- Sensitivity bootstrap (one shared child draw stratified on presence), deployable 95% CIs: primary [−0.016, +0.052], rep1 [+0.018, +0.077], rep2 [+0.018, +0.082], rep3 [−0.045, +0.022]. These are reported beside the declared version, which still decides — [<partition>_real/summary.json](results/tables/overnight/primary_real/summary.json)
- On rep3 the deployable and oracle nested estimates are identical (0.6600), because no expert-mark candidate won there — [rep3_real/summary.json](results/tables/overnight/rep3_real/summary.json)

**Per-task deltas, deployable nested minus C-simple (D42 finder)** — recomputed from `nested_per_task` and `reference_per_task` in [<partition>_real/contrast_deployable.json](results/tables/overnight/primary_real/contrast_deployable.json):

| Task | primary | rep1 | rep2 | rep3 |
|---|---|---|---|---|
| timing | +0.048 | +0.026 | +0.054 | −0.030 |
| shape | +0.016 | +0.105 | +0.084 | +0.062 |
| pitch | +0.019 | +0.055 | +0.013 | −0.018 |
| quality | −0.011 | +0.006 | +0.049 | −0.067 |

- These match the REPORT's shape values (+0.016, +0.105, +0.084, +0.062), its timing values, and "rep3 lost on quality (−0.067)" — [REPORT.md](REPORT.md)
- Per-task nested deployable scores, primary: timing 0.672, shape 0.593, pitch 0.730, quality 0.665. C-simple: 0.625, 0.578, 0.712, 0.676 — [primary_real/contrast_deployable.json](results/tables/overnight/primary_real/contrast_deployable.json)
- Oracle per-task deltas, primary: timing +0.085, shape −0.037, pitch −0.008, quality +0.054. Shape is not uniformly better under the oracle contrast (rep2 −0.009) — [<partition>_real/contrast_oracle.json](results/tables/overnight/primary_real/contrast_oracle.json)
- Grading (outside the main score; deployable nested vs reference): primary 0.833 vs 0.782, rep1 0.826 vs 0.803, rep2 0.849 vs 0.824, rep3 0.820 vs 0.793 — [<partition>_real/summary.json](results/tables/overnight/primary_real/summary.json)

**Winner's curse (best fixed configuration minus nested oracle estimate)** — [<partition>_real/winners_curse.json](results/tables/overnight/primary_real/winners_curse.json):
- primary: best fixed 0.6932 − 0.6680 = +0.0252
- rep1: 0.6939 − 0.6955 = −0.0017
- rep2: 0.6960 − 0.6915 = +0.0044
- rep3: 0.6945 − 0.6600 = +0.0345
- null (primary_null1): 0.3193 − 0.2749 = +0.0443; best null configuration = plain+ANOVA+PLS, τ1.5, hard gate — [primary_null1/winners_curse.json](results/tables/overnight/primary_null1/winners_curse.json)

**Shuffled-label null (null1: grouped label permutation, whole children permuted; children seen twice permuted among themselves)** — [decisions.md D46](docs/decisions.md):
- Full null nested estimates: deployable 0.2658, oracle 0.2749; C-simple reference on null labels 0.2711 / 0.2677. Contrast diffs −0.0054 [−0.0375, +0.0263] and +0.0073 [−0.0307, +0.0432] — [primary_null1/summary.json](results/tables/overnight/primary_null1/summary.json)
- Chance = 0.271, the mean of 1/K over timing, shape, pitch and quality — [decisions.md D46](docs/decisions.md)
- Quick gate before the real run: 113 of 139 null cells, single inner run, 0.268 [0.240, 0.296] — [decisions.md D46 note 2](docs/decisions.md), citing `results/tables/overnight/primary_null1/quick_null_check.json`
- "picking the best of 1,452 candidates after the fact adds +0.044 by luck alone" — [REPORT.md](REPORT.md)

**Effective number of independent configurations** (from the correlation of per-child correctness across the 1,452 configurations) — [<partition>_real/winners_curse.json](results/tables/overnight/primary_real/winners_curse.json); [primary_null1/winners_curse.json](results/tables/overnight/primary_null1/winners_curse.json):
- Li & Ji: primary real 254, rep1 255, rep2 262, rep3 261, **primary null 243**
- Nyholt: 897.6, 895.2, 905.3, 902.9; null 948.9
- REPORT quotes "about 254 (Li & Ji) and 898 (Nyholt) on primary" — [REPORT.md](REPORT.md). The "~243" figure in the research brief is the null-label value, not the real-label one.

**Cross-partition spread:** "The four partitions reuse the same 568 children, so the spread between them (contrast range -0.013 to +0.050) is refitting and fold-assignment variance that the per-partition bootstrap does not include" — [decisions.md D46 result](docs/decisions.md)

### Inferences
- The real-label winner's-curse gaps (−0.002 to +0.034) are smaller than the null gap (+0.044). With real signal, the inner CV picks configurations closer to the best fixed one. But the cross-partition swing of the contrast (about 0.06) is as large as a full CI, so the gain over C-simple (+0.018 to +0.050 on three partitions, negative on rep3) is not stable.
- The evidence most consistent with a real effect is shape: positive on all four deployable partitions. Shape winners used added MFCC/stats features, ANOVA, often votes, and a hard presence gate. This is descriptive (no per-task confirmatory rule was declared).

### Gaps
- No per-task confidence intervals are stored in the contrast JSONs. Per-task deltas are point estimates only.
- No null runs exist for rep1-rep3 (only `primary_null1`).

## 5. How the nested estimate, deployable vs oracle procedures, and the bootstrap work

### Takeaway
The headline estimate treats the entire search as one algorithm. For each task and each of the 5 outer folds, all candidates are scored by pooled inner out-of-fold UMS. The top 20 are re-scored on 2 extra inner repeats (refitted), and the best mean of 3 runs wins and predicts only that fold's outer-test children. The stitched outer predictions are compared with C-simple by a paired, class-stratified child bootstrap (2,000 draws, seed 0) that holds predictions fixed.

### Cited Findings
**Selection procedure, per task and outer fold k** — [procedure.py](code/analysis/overnight/grid/procedure.py); [decisions.md D46](docs/decisions.md); [grid.yaml selection](code/configs/grid/grid.yaml):
1. Score every candidate (cell × Tier-2 level) by pooled inner out-of-fold UMS over the fixed class list. UMS = the mean over classes of per-class recall (`ums_fixed`).
2. Shortlist the top 20 and re-score them on 2 extra inner repeats: "new grouped, stratified 4-fold splits of the same outer-training children, and every member cell is refitted on them".
3. Final score = the mean over the 3 inner runs. Ties go to fewest features, then the simplest family, then the simplest Tier-2 level. Within a cell, ties go to the most regularised grid point; reference cells use C-simple's menu order. Tie counts are logged.
4. The winner's outer-test predictions for fold k enter the nested estimate. "Outer-test labels never reach selection; a unit test checks this."

- Family simplicity order: `FAMILY_RANK = ["nsc", "slda", "pcalda", "l2lr", "ridge", "plslr", "l1lr", "enet", "lgbm", "mil"]`, csimple ranked −1 and votes ranked last — [models.py](code/analysis/overnight/grid/models.py); [procedure.py](code/analysis/overnight/grid/procedure.py)
- Main score = mean UMS over timing, shape, pitch, quality; grading is reported separately — [common.py](code/analysis/overnight/grid/common.py) (`MAIN = ["timing", "shape", "pitch", "quality"]`); [procedure.py](code/analysis/overnight/grid/procedure.py)

**Deployable vs oracle:**
- Deployable = the procedure restricted to non-expert segmenters (`restrict = seg != "expert"`), compared with C-simple on the D42 finder.
- Oracle-labelled = the full procedure including expert-mark levels, compared with C-simple on expert marks.
- [analyze.py](code/analysis/overnight/grid/analyze.py); [decisions.md D46](docs/decisions.md)

**Non-nested view:** `all_candidate_outer` scores every candidate as one fixed configuration across all folds. It feeds the best fixed configuration and the winner's curse and is "Never used for selection" — [procedure.py](code/analysis/overnight/grid/procedure.py)

**Bootstrap** — [procedure.py `StratifiedChildBootstrap`](code/analysis/overnight/grid/procedure.py):
- Children (group_id) are resampled with replacement within the true class of each child's first record.
- Each task gets its own resample matrix, built with seed 0 and 2,000 draws.
- On each draw, the per-task UMS difference (search − C-simple) is averaged over the 4 main tasks. 95% and 90% percentile intervals are taken from the 2,000 averages. It is paired because both arms are scored on the same resampled children.
- "bootstrap holds predictions fixed: no training or search variance" — [summary.json note](results/tables/overnight/primary_real/summary.json)
- Sensitivity version (amendment 1): one child-level draw shared by all tasks, stratified on murmur presence — [procedure.py](code/analysis/overnight/grid/procedure.py)

**Effective number:** the correlation matrix of per-child correctness across configurations; Li & Ji (2005) eigenvalue rule (sum of [λ ≥ 1] + fractional part of λ), with eigenvalues rounded to 8 decimals (amendment 1); Nyholt (2004) variance rule — [procedure.py `effective_number`](code/analysis/overnight/grid/procedure.py)

**Design rationale from the planning report:**
- The report's thesis is "The search is the algorithm": cross the five interactions that matter (classifier × feature set, segmenter × feature family, resampler × classifier, aggregation × task, reduction × classifier), screen the rest, and report the nested estimate.
- It warns that fANOVA decomposition "is for explanation only and must never feed a second round of selection on the same folds".
- [Murmur method grid overnight search.md](agents/literature/reports/Murmur method grid overnight search.md)

**Data/partitions:**
- rep3 was made with the D28 rule (seed 16) and kept unscored until the grid.
- The D42 finder is cross-fitted per partition. On primary, its vectors were byte-identical to the D42 cache for 2,406 of 2,406 recordings.
- Known limitation: the fold-k finder was trained partly on non-cohort visits of 28 fold-k children. The C-simple-with-finder reference shares this segmentation.
- [decisions.md D46 and amendment 1](docs/decisions.md)

### Inferences
- Because the bootstrap fixes predictions and the 4 partitions share the same 568 children, the per-partition CIs understate total uncertainty. The decisions log says so explicitly. The between-partition spread is the better gauge of refitting variance.

### Gaps
- I did not inspect the unit tests in `code/analysis/overnight/grid/tests/` that check no outer-test leakage and reference-cell equality. Their existence is cited from decisions.md only.
