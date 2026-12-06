# Internal audit: how far the heart-murmur project is from research grade (2026-12-06)

Scope: read-only audit of the project's own documents and result files in `D:\Connor's_Drive\heart-murmur`. No web search. Every number below is cited to the file it came from. Links are relative to this notes file, so `../../../../` is the project root. Where I computed a number myself from a result file, it says "computed here" and names the file. The computation was a pandas read of small CSVs, nothing heavy.

Correction to the brief: the four attribute tasks are **not** scored on murmur-present children only. Every task includes a "Normal" class, and about 80% of the children are Normal: 465 of 583-584 per task ([final_project/report.md:31,47-53](../../../../final_project/report.md); [docs/data_card.md:57-63](../../../../docs/data_card.md)). The main score (UMS) therefore mixes murmur detection with murmur characterization. This matters for several findings below.

## Q1. What is claimed, and does a results file support each claim?

### Takeaway
Almost every number in the documents traces to a results file, and the project's internal bookkeeping is unusually good. There are three exceptions. First, the newest headline (the D46 four-partition contrast) is in no write-up: REPORT.md does not mention D46, and the class report still calls it "still computing". By the declared rule, the files already give an **Inconclusive** verdict for both contrasts. Second, the class report contains two overclaims about the negative control. Third, a few scope numbers are inconsistent between documents.

### Cited findings
**Claims that a file supports:**
- C-simple (expert marks) main score 0.644 [0.606, 0.683]; trained finder 0.647 [0.606, 0.688]; C-simple − B0-cw +0.188 [+0.147, +0.229]; C-simple − M +0.054 [+0.004, +0.103]. All match [results/tables/diagnostics/overnight/primary/main_endpoint.csv](../../../../results/tables/diagnostics/overnight/primary/main_endpoint.csv), as cited in [final_project/report.md:140-147](../../../../final_project/report.md).
- C-simple − M on rep1 and rep2 is +0.044 [−0.011, +0.096] and +0.039 [−0.016, +0.090], so it is "non-inferior, not better" ([docs/decisions.md:462](../../../../docs/decisions.md)).
- Trained finder − expert marks: +0.003 [−0.029, +0.038] on primary; rep1 +0.010 [−0.024, +0.044]; rep2 −0.001 [−0.042, +0.043] ([docs/decisions.md:489,492](../../../../docs/decisions.md)).
- On the primary partition, the deployable search minus C-simple (finder) is +0.018, 95% CI [−0.013, +0.050], 90% CI [−0.007, +0.045]. The nested search scores 0.665 and the reference 0.647 ([results/tables/overnight/primary_real/contrast_deployable.json](../../../../results/tables/overnight/primary_real/contrast_deployable.json)). This matches [final_project/report.md:206](../../../../final_project/report.md) and [docs/overnight/STATE.md:22-24](../../../../docs/overnight/STATE.md).
- The null grid (whole search on permuted labels, null1) gives a nested estimate of 0.266 (deployable) and 0.275 (oracle). The best fixed configuration scores 0.319, a gap of +0.044. Li & Ji effective number: 243 ([results/tables/overnight/primary_null1/winners_curse.json](../../../../results/tables/overnight/primary_null1/winners_curse.json), [summary.json](../../../../results/tables/overnight/primary_null1/summary.json)).
- C-simple permutation null: 0.2677 and 0.2813 on **2** permutations against chance 0.2708 ([results/tables/overnight/perm_null_csimple.json](../../../../results/tables/overnight/perm_null_csimple.json)).
- The grade-spread confound is in the data. Loud ⇒ all four spots 46/46, and a spread-only rule scores 0.886 grading UMS ([docs/data_card.md:84](../../../../docs/data_card.md); [REPORT.md:294](../../../../REPORT.md)). C-simple's Soft/Loud macro recall in the all-four stratum is 0.807 [0.708, 0.906] ([results/tables/diagnostics/overnight/primary/grade_all_four_test.csv](../../../../results/tables/diagnostics/overnight/primary/grade_all_four_test.csv)), as cited in [final_project/report.md:264](../../../../final_project/report.md).
- Label stability between visits (κ 0.55-0.64) comes from [docs/diagnostics_overnight.md:47-56](../../../../docs/diagnostics_overnight.md), citing `common/label_stability.csv`.

**New Phase 7 results that no document reports yet** (deployable contrast, search − C-simple with finder):

| Partition | Diff | 95% CI | 90% CI | Nested | C-simple ref | Source |
|---|---|---|---|---|---|---|
| primary | +0.018 | [−0.013, +0.050] | [−0.007, +0.045] | 0.665 | 0.647 | [primary_real/contrast_deployable.json](../../../../results/tables/overnight/primary_real/contrast_deployable.json) |
| rep1 | +0.048 | [+0.019, +0.079] | [+0.024, +0.074] | 0.691 | 0.643 | [rep1_real/summary.json](../../../../results/tables/overnight/rep1_real/summary.json) |
| rep2 | +0.050 | [+0.022, +0.080] | [+0.026, +0.075] | 0.686 | 0.636 | [rep2_real/contrast_deployable.json](../../../../results/tables/overnight/rep2_real/contrast_deployable.json) |
| rep3 | −0.013 | [−0.046, +0.020] | [−0.041, +0.015] | 0.660 | 0.673 | [rep3_real/contrast_deployable.json](../../../../results/tables/overnight/rep3_real/contrast_deployable.json) |

- The oracle contrast is +0.024 [−0.013, +0.064] on primary (90% [−0.008, +0.057]) and +0.062 [+0.026, +0.097] on rep1 (90% [+0.032, +0.092]) ([primary_real/summary.json](../../../../results/tables/overnight/primary_real/summary.json); [rep1_real/summary.json](../../../../results/tables/overnight/rep1_real/summary.json)). The rep2 and rep3 oracle analyses were still running at 03:09 on 2026-12-06 ([docs/overnight/PROGRESS.md:17-18](../../../../docs/overnight/PROGRESS.md)).
- The D46 rule: **Better** needs the 95% lower bound > 0 on all four partitions. **Equivalent** needs the 90% CI inside ±0.03 on all four. Anything else is **Inconclusive** ([docs/decisions.md:595-600](../../../../docs/decisions.md)).
- REPORT.md never mentions D46 or the overnight grid. A grep for "D46", "overnight" and "grid" finds only the D36 grid-edge line, [REPORT.md:232](../../../../REPORT.md).
- The class report says "The search ran on one fold partition here; reruns on the other partitions are still computing" ([final_project/report.md:221](../../../../final_project/report.md)).

**Overclaims and inconsistencies:**
- [final_project/report.md:274](../../../../final_project/report.md): "A shuffled-label control showed that the model selection is honest". The grid null is one permutation (null1 only, [results/tables/overnight/primary_null1/](../../../../results/tables/overnight/primary_null1/summary.json)), and the C-simple null has 2 permutations ([perm_null_csimple.json](../../../../results/tables/overnight/perm_null_csimple.json)).
- [final_project/report.md:202](../../../../final_project/report.md): "A gap of this size is what statistical theory predicts for picking the best of a few hundred independent tries". No results file computes this theoretical expectation. The only related number is the literature report's "about +0.045 expected at K ≈ 100" ([agents/literature/reports/Murmur method grid overnight search.md:118](../../Murmur%20method%20grid%20overnight%20search.md)).
- [final_project/report.md:55](../../../../final_project/report.md) says "263 children with no murmur have Outcome = Abnormal". That is the all-942 figure ([docs/data_card.md:44](../../../../docs/data_card.md)). In the 598 cohort the report studies, it is 185 of 465 ([docs/decisions.md:257](../../../../docs/decisions.md)).
- [final_project/report.md:57](../../../../final_project/report.md) says "one annotator per recording". The data card says "One annotator labelled all murmurs" ([docs/data_card.md:82](../../../../docs/data_card.md)).
- [docs/overnight/STATE.md:24](../../../../docs/overnight/STATE.md) still says "Oracle contrast and rep1-rep3 pending". The rep1 oracle and all deployable contrasts now exist.
- [docs/cinc_readiness.md:27](../../../../docs/cinc_readiness.md) is dated 2026-11-17 and was never updated. Every box is unticked.

### Inferences
- **Both D46 confirmatory contrasts are already settled as Inconclusive** by the declared rule. Deployable: the lower bounds on primary (−0.013) and rep3 (−0.046) block "Better", and no partition's 90% CI fits inside ±0.03. Oracle: primary's lower bound of −0.013 blocks "Better", and rep1's 90% CI [+0.032, +0.092] blocks "Equivalent". So the oracle verdict cannot change whatever rep2 and rep3 show. This is the honest headline, and no document states it yet.
- The search beat C-simple with a lower bound above 0 on 2 of 4 partitions (rep1, rep2) and fell below it on rep3. The class report's "only slightly beats C-simple", based on primary alone, is now out of date. It should read "partition-dependent; inconclusive by the declared rule".

### Gaps
- I did not recompute any bootstrap. All CIs are as saved.
- The rep2 and rep3 oracle contrasts are not yet written, so their values are unknown. They cannot change the oracle verdict, as shown above.
- I read reviews 1-3 and critique round 1 only by filename and summary. They predate real results. Review 4 and audit 0 were read in full.

## Q2. Which phases of the plan are unfinished?

### Takeaway
Phases 0-3 and the Round-1 grid on all four partitions are done. Unfinished: the oracle analyses on rep2 and rep3, both refinement and audit rounds (Phases 4-5, D47/D48), Phase 6 (D49), C-simple permutation nulls 3-5 (computed in part, none summarized), the Phase 8 write-up, and the final number-checking audit. Several items declared back in D25 (TRIPOD+AI, calibration, Wilson intervals, more null seeds) were never done either.

### Cited findings
- Phase definitions: Phases 4-5 are two fresh-audit-and-refine rounds per method (D47, D48). Phase 6 covers the past methods (D49). Phase 7 runs the contrasts on all four partitions plus the refined procedure. Phase 8 is the write-up plus "Final audit. A fresh subagent checks every number in the new REPORT section" ([docs/overnight_grid_prompt.md:233-285](../../../../docs/overnight_grid_prompt.md)).
- Grid status: primary_real, rep1_real, rep2_real and rep3_real each have 110/110 cells. Analyses: primary_real, rep1_real and primary_null1 are at "exit 0". rep2_real and rep3_real are still in the shortlist re-score ([docs/overnight/PROGRESS.md:5-18](../../../../docs/overnight/PROGRESS.md)). rep2 and rep3 have only deployable outputs: no summary.json, contrast_oracle.json or winners_curse.json (directory listing of [results/tables/overnight/rep3_real/](../../../../results/tables/overnight/rep3_real/contrast_deployable.json)).
- Phases 4-5: "When real primary done → analyze real → Phase 4 audit (fresh subagent, code+logs only) → D47" is still listed under Next ([docs/overnight/STATE.md:69-71](../../../../docs/overnight/STATE.md)). decisions.md holds no D47 or D48 entry: D49 says "D47 and D48 are kept for the two audit-and-refine rounds" ([docs/decisions.md:652](../../../../docs/decisions.md)).
- Phase 6 (D49) was declared ([docs/decisions.md:651-668](../../../../docs/decisions.md)), and STATE says "Phase 6: queued after primary-unchanged" ([docs/overnight/STATE.md:67](../../../../docs/overnight/STATE.md)). `results/run_logs/overnight/` has no phase6 log (directory listing). The D44 timing-extra test is scored on rep3 "only in Phase 7" ([docs/decisions.md:667](../../../../docs/decisions.md)) and has no result.
- Permutation nulls: the summary covers 2 permutations ([perm_null_csimple.json](../../../../results/tables/overnight/perm_null_csimple.json)). The log shows null3 and null4 at "exit 0" and null5 "start" with no exit ([results/run_logs/overnight/perm_null.log](../../../../results/run_logs/overnight/perm_null.log), last lines). Folders `primary_null2/3/4/cells` exist under `results/experiments/overnight_grid/`. [docs/diagnostics_overnight.md:119](../../../../docs/diagnostics_overnight.md) still says "pending".
- Phase 0's 750 Hz CNN14 run (the D43 fix-A explanatory split) was "stopped by Claude … to free memory … rerun unchanged at the end" ([results/run_logs/overnight/run_750.out](../../../../results/run_logs/overnight/run_750.out)). So D43 still "cannot yet say whether AdaBN or the wider band did the work" ([REPORT.md:277](../../../../REPORT.md)).
- Grid cuts made before results under the budget rule: MIL cells (amendment 3), then 26 L and M cells, leaving 110 cells. Lost: phase bins 12 and 4, trim, catch22, trimmed-mean pooling, audibility and concat+mean spots, ridge, LightGBM, scattering, envelope PCA and SMOTE ([docs/decisions.md:640-647](../../../../docs/decisions.md)).
- Items declared in D25 and still not done: "calibration for presence and location, Wilson intervals, M-unfiltered, S1-phase pooling, more negative-control seeds, the TRIPOD+AI checklist" ([REPORT.md:356](../../../../REPORT.md); declared at [docs/decisions.md:134-140](../../../../docs/decisions.md)).
- The student has not signed off the primary endpoint or δ ([REPORT.md:54](../../../../REPORT.md); [docs/evaluation_protocol.md:5](../../../../docs/evaluation_protocol.md); [docs/gaps_and_next_steps.md:15](../../../../docs/gaps_and_next_steps.md)).

### Inferences
- The minimum needed for the declared headline is small: finish the rep2 and rep3 oracle analyses, then write the Inconclusive verdict into REPORT.md and decisions.md. Phases 4-6 are post hoc or explanatory by design, so they can be cut and the cut stated. That is consistent with the prompt's own fallback: "skip what remains of Phases 4-6, then do Phase 7 and Phase 8" ([docs/overnight_grid_prompt.md:118](../../../../docs/overnight_grid_prompt.md)).
- The final number-checking audit (Phase 8) matters more than Phases 4-6 for research grade, because the class report already contains unsupported sentences (Q1).

### Gaps
- I could not tell whether the null3 and null4 permutation cells are complete for all tasks. Their scores are not summarized anywhere, so I report no numbers for them.

## Q3. Statistical issues

### Takeaway
The design is careful: nested CV grouped by child, pre-declared rules, a paired child bootstrap, and a measured winner's curse. The main statistical weaknesses are the following. The CIs ignore training and partition variance, and the four partitions disagree by more than one CI's half-width. Rare classes have 2-3 children per test fold. Dozens of unadjusted contrasts were run on the same 568 children. The negative controls rest on 1-2 permutations. The metric lets Normal-class recall carry much of the score, while murmur-only characterization is weak (quality is near coin-flip).

### Cited findings
**Sample size and rare classes** (computed here, read-only, from [data/processed/patients.csv](../../../../data/processed/patients.csv) and `data/splits/outer_folds.csv`; matches [docs/data_card.md:59-63](../../../../docs/data_card.md)):
- 598 records, 568 groups.
- Timing: Normal 465, Holo 65, Early 41, Mid 12.
- Shape: Normal 465, Plateau 72, Decrescendo 24, Diamond 22.
- Pitch: Normal 465, Low 55, Medium 33, High 31.
- Quality: Normal 465, Harsh 65, Blowing 53.
- Grading: Normal 465, Soft 73, Loud 46.
- Mid timing has 3/2/2/2/3 children per outer test fold. Decrescendo has 4-5 and Diamond 4-5.
- Inferred from these counts: one Mid child flips Mid recall by 1/12 = 0.083. That moves timing UMS by about 0.021 and the main score by about 0.005.

**Per-class recall and the murmur-only view:**
- Per-class recall for C-simple (expert): Mid 0.25 (12 children), Plateau 0.35, Blowing 0.30, Low pitch 0.60 ([docs/diagnostics_overnight.md:24-29](../../../../docs/diagnostics_overnight.md)).
- Murmur-only characterization for C-simple (expert), as UMS over murmur classes on true-murmur children, where a Normal prediction counts as a miss ([results/tables/diagnostics/overnight/primary/murmur_views.csv](../../../../results/tables/diagnostics/overnight/primary/murmur_views.csv); definition in its [README.md:138-142](../../../../results/tables/diagnostics/overnight/README.md)):

  | Task | Murmur-class UMS [95% CI] | Children |
  |---|---|---|
  | timing | 0.484 [0.383, 0.595] | 118 |
  | shape | 0.540 [0.446, 0.623] | 118 |
  | pitch | 0.702 [0.626, 0.774] | 119 |
  | quality | 0.459 [0.373, 0.548] | 118 (2 murmur classes) |

- In the same file, quality murmur errors split into 28 called Normal and 34 wrong type.

**Uncertainty method:**
- The bootstrap "holds predictions fixed, so it does not include training or search variance" ([docs/decisions.md:589](../../../../docs/decisions.md); note field in every contrast JSON, e.g. [rep3_real/contrast_deployable.json](../../../../results/tables/overnight/rep3_real/contrast_deployable.json)). REPORT says the same ([REPORT.md:53,353](../../../../REPORT.md)).
- The partitions "are the same 568 children split differently" ([final_project/report.md:67](../../../../final_project/report.md); [docs/decisions.md:429](../../../../docs/decisions.md)).
- Observed spread across partitions: the deployable diff ranges from −0.013 to +0.050. C-simple (finder) alone scores 0.647 / 0.643 / 0.636 / 0.673 (Q1 table files). A typical 95% CI half-width is about 0.032.
- Outer-fold UMS standard deviation is 0.06-0.09 for timing, shape, pitch and quality ([docs/diagnostics_overnight.md:70](../../../../docs/diagnostics_overnight.md)).
- Audit 0 rated "Bootstrap draws different children per task, so the main-score CI may be too narrow" as PLAUSIBLE. A shared-draw sensitivity version was added ([agents/reviews/overnight_audit0_grid.md:18](../../../reviews/overnight_audit0_grid.md)). It widens the primary deployable 95% CI from [−0.013, +0.050] to [−0.016, +0.052] ([primary_real/summary.json](../../../../results/tables/overnight/primary_real/summary.json)).

**Power:**
- Paired minimum detectable difference (MDD) for the main score is about 0.04-0.06. For single tasks it is 0.08-0.10 ([docs/decisions.md:145-148](../../../../docs/decisions.md)).
- The 95% CI of a model difference is about ±0.035 wide, which is wider than δ = 0.03, so equivalence cannot be shown ([docs/decisions.md:439](../../../../docs/decisions.md)).

**Selection instability and optimism:**
- Inner CV picks 2-3 different families across folds, and 14 of 25 choices sit at a grid edge ([docs/diagnostics_overnight.md:72-75](../../../../docs/diagnostics_overnight.md)).
- The grid's deployable selection picks 18 / 17 / 15 / 18 distinct winners in 25 task × fold slots on primary / rep1 / rep2 / rep3. Ties per partition: 2 / 6 / 3 / 7. A hard presence gate wins in 52-72% of slots. (Computed here from `selection_deployable.csv` in each [results/tables/overnight/*_real/](../../../../results/tables/overnight/primary_real/selection_deployable.csv) folder.)
- Inner-CV optimism of the chosen winners, computed here as the mean inner score over the 4 main tasks minus the nested outer main score: primary 0.729 vs 0.665 (+0.064); rep1 +0.041; rep2 +0.048; rep3 +0.070; null1 0.344 vs 0.266 (+0.078). Same files, plus each contrast JSON.
- Winner's curse on real labels, best fixed configuration minus nested oracle: primary +0.025 (0.693 vs 0.668), rep1 −0.002 ([primary_real/winners_curse.json](../../../../results/tables/overnight/primary_real/winners_curse.json); [rep1_real/winners_curse.json](../../../../results/tables/overnight/rep1_real/winners_curse.json)). On the null: +0.044.

**Multiple comparisons:**
- Holm is applied only to the M − B0-cw per-task family. The D46 contrasts are "a separate, pre-declared pair … with no p-values and no further adjustment" ([docs/decisions.md:601](../../../../docs/decisions.md)).
- Contrasts D28-D49 (cycle, audibility, CNN, outcome, C, C-ast, C-auto, C-lda, C-simple, D42 fixes, D43 fixes, D44, D45, D46) each use their own unadjusted 95% CI on the same children ([docs/decisions.md:161-668](../../../../docs/decisions.md)).
- Several decisions are marked "Not blind" or "post hoc": D39 (C-simple's menu), D42, D43, D44 and D46 ([docs/decisions.md:452,478,496,514,539](../../../../docs/decisions.md)).

**Negative controls:**
- C-simple null: n = 2 ([perm_null_csimple.json](../../../../results/tables/overnight/perm_null_csimple.json)). Grid null: n = 1 (null1).
- The earlier synthetic null seed 0 had p = 0.003 and 0.005 flags that did not replicate on seed 1. The caveat reads: "should be run on more seeds before a publication-grade claim" ([docs/decisions.md:114-117](../../../../docs/decisions.md); [docs/gaps_and_next_steps.md:10](../../../../docs/gaps_and_next_steps.md)).
- One stored synthetic null "is not a valid null" (`null_signal=False`) ([docs/diagnostics_overnight.md:115-118](../../../../docs/diagnostics_overnight.md)).

**Label noise:**
- Cohen's κ between campaigns (visits about a year apart): presence 0.61 [0.45, 0.76], grading 0.59, timing 0.64, shape 0.61, pitch 0.55 [0.38, 0.70], quality 0.60. Pitch falls to 0.46 for four-spot children (n = 29) ([docs/diagnostics_overnight.md:47-56](../../../../docs/diagnostics_overnight.md)).
- Child × task pairs that every core model gets wrong: Mid 5/12, Blowing 19/53, Plateau 17/72 ([docs/diagnostics_overnight.md:33-41](../../../../docs/diagnostics_overnight.md)).

**Calibration:**
- Probabilities are deliberately shifted by the class weights. Mean P(Normal) is 0.64 against a true rate of 0.80 (grading). Grading P(Normal) ECE is 0.156 raw and 0.032 after prior correction ([results/tables/diagnostics/overnight/primary/probability_metrics.csv](../../../../results/tables/diagnostics/overnight/primary/probability_metrics.csv)).
- Prior correction lowers argmax timing UMS from 0.588 to 0.450 ([docs/diagnostics_overnight.md:78-80](../../../../docs/diagnostics_overnight.md)).
- The declared calibration for presence and location has not been reported ([REPORT.md:356](../../../../REPORT.md)).

### Inferences
- **The partition spread is about as large as the bootstrap CI itself.** The deployable contrast moves by 0.063 across partitions of the same children, and the C-simple reference alone moves by 0.037. Single-partition CIs (half-width about 0.03) therefore understate the real uncertainty about a procedure. A reviewer will ask for a variance estimate that includes refitting.
- **The headline metric flatters characterization.** Normal recall (about 0.85-0.95) is one of 3-4 equally weighted classes. Given a true murmur, quality (Blowing vs Harsh) scores 0.459 [0.373, 0.548], which is not distinguishable from a two-class coin flip. Timing scores 0.484 against a three-class chance of 0.33. A reviewer focused on "characterization" will want this murmur-only view as a co-primary result.
- **The rare classes are not estimable.** Mid (12), Diamond (22) and Decrescendo (24) have 2-5 children per test fold, so per-class recalls carry Wilson intervals roughly ±0.25 wide. This is an inference: the Wilson widths were not computed for these classes in any file I read.
- **Forking paths.** The C-simple score of 0.644 is the end of about 45 sequential decisions on the same 568 children, several of them non-blind. Nested CV controls the selection *within* each procedure, but not the history of which procedures were built. The D46 grid is the project's best answer to this, and it came back Inconclusive.
- **The winner's-curse demonstration is sound in kind but rests on n = 1** null. Inner-CV optimism (+0.04 to +0.08) is a second, independent view of the same effect, and it is available on all partitions.

### Gaps
- No file reports per-class Wilson intervals for C-simple, nor any variance estimate that includes refitting (for example, repeated nested CV with a corrected variance).
- Label κ mixes real change over a year with annotator noise. No same-visit second-annotator data exists ([docs/gaps_and_next_steps.md:16](../../../../docs/gaps_and_next_steps.md)).

## Q4. Validity issues

### Takeaway
Internal validity is strong: no leakage found by two independent audits, grouping by child, and missing labels never turned into "Normal". External and construct validity are the weak points. There is one dataset, one annotator and no external attribute test, and the grading label partly measures spread. The "expert" segmentation is semi-automatic. One disclosed beat-mark leak remains in the finder, and the baseline re-implementation could not be checked against the original.

### Cited findings
- **Leakage audits:** review 4 found "no path by which outer-test patients influence training, model selection, early stopping, z-scoring, class weights or the refit", with fold and group checks on the data ([agents/reviews/independent_review_4_real_results.md](../../../reviews/independent_review_4_real_results.md), findings 1-4). Pre-run audit 0 of the grid found "No outer-test leakage and no wrong grouping" and fixed 4 confirmed bugs before any real-label result ([agents/reviews/overnight_audit0_grid.md:5-22](../../../reviews/overnight_audit0_grid.md)).
- **Known leak kept:** "the D42 finder for fold k is trained partly on the non-cohort visits of some fold-k children (28 children, beat marks only)" ([docs/decisions.md:627](../../../../docs/decisions.md); [agents/reviews/overnight_audit0_grid.md:17](../../../reviews/overnight_audit0_grid.md)).
- **Single dataset, no external test:** "One dataset, one annotator, one country. No other public dataset has murmur attribute labels" ([REPORT.md:351](../../../../REPORT.md)). G4 is "permanent" ([docs/gaps_and_next_steps.md:28](../../../../docs/gaps_and_next_steps.md)).
- **Outside-data checks** cover parts of the method only. The finder scores S1 F1 0.906 on PhysioNet 2016 (3,153 recordings), with source f weakest at 0.682. On BMD-HS adults, the ranking is right but the attribute probabilities are not: "almost every patient is called Harsh (0.97 to 1.00 in every group)". Groups are small: 8 AS, 11 MR. On the HLS-CMDS manikin, "the timing labels do not carry over (Holo for everything found)" ([docs/decisions.md:530-535](../../../../docs/decisions.md)).
- **Reference segmentation:** CirCor's .tsv marks "were made by voting among three algorithms, including an HSMM, and then corrected by an expert". Any Springer-style finder is "graded against an answer key partly written by a similar method" ([agents/literature/reports/CirCor papers gaps methods datasets.md:43](../../CirCor%20papers%20gaps%20methods%20datasets.md)). The fraction of each recording with S1-S4 labels has a median of 0.523, and "label 0 regions were never expert-checked" ([docs/data_card.md:31](../../../../docs/data_card.md)).
- **Construct:** grade I/VI is defined partly as "not heard … in all auscultation locations", so Soft-vs-spread is "partly built into the labels" ([REPORT.md:305](../../../../REPORT.md)). Pitch has no operational definition ([docs/data_card.md:85](../../../../docs/data_card.md)).
- **Cohort and scope:** the public data is 942 of 1,568 encounters, and the paper's 735-patient cohort "is not reproducible from public data" ([docs/data_card.md:16,75](../../../../docs/data_card.md)). Excluded: 13 Unknown, plus singleton classes Crescendo, Late-systolic and Musical (1 each) ([docs/data_card.md:59-63](../../../../docs/data_card.md)). Campaign confound: mean recording duration is 28.7 s in 2014 and 19.1 s in 2015 ([docs/data_card.md:24](../../../../docs/data_card.md)).
- **Baseline fidelity:** B0 re-implements Nogueira and scores 0.497 over five tasks, against their reported 85.6-93.8% on 735 partly non-public patients ([docs/decisions.md:519](../../../../docs/decisions.md)). Their code is only "upon reasonable request" ([CirCor papers gaps methods datasets.md:41](../../CirCor%20papers%20gaps%20methods%20datasets.md)).
- **Per-task error profile:** the models "mostly find the murmur. What they get wrong is its type." Wrong-type vs missed errors: timing 34 vs 18, shape 48 vs 16, pitch 20 vs 18. Soft murmurs get the right shape 34% of the time, loud murmurs 64% ([docs/diagnostics_overnight.md:10-20](../../../../docs/diagnostics_overnight.md)). Macro one-vs-rest AUC: grading 0.921, pitch 0.918, timing 0.843, quality 0.818 ([final_project/report.md:164](../../../../final_project/report.md)). Mean ROC AUC is 0.87 with expert marks and 0.89 with the trained finder ([docs/decisions.md:491](../../../../docs/decisions.md)).
- **Subgroups:** "no subgroup clearly stands out" under Wilson intervals. Boys have more pitch errors than girls (0.218 vs 0.153), with overlapping intervals ([docs/diagnostics_overnight.md:82](../../../../docs/diagnostics_overnight.md)).
- **Clinical outcome:** no model beats "murmur heard → abnormal" (Outcome UMS about 0.64) ([REPORT.md:246-258](../../../../REPORT.md)).

### Inferences
- A journal reviewer will treat "no external validation of the attribute heads" as the main validity blocker. A CinC reviewer will more likely accept internal validation if it is clearly framed as such. The project already frames it honestly ([final_project/report.md:261](../../../../final_project/report.md)).
- The 28-child finder leak only touches beat marks, and it affects the reference and the grid equally. Still, a sensitivity rerun that excludes those children would close the point cheaply.
- The D45 BMD-HS result is face validity for murmur presence only. The attribute outputs failed to transfer (Harsh for everyone), which is evidence *against* attribute generalization, not for it.

### Gaps
- No per-pitch-class breakdown of the finder exists, so I cannot say whether segmentation is biased by murmur type. G5 lists this as still to do ([docs/gaps_and_next_steps.md:38](../../../../docs/gaps_and_next_steps.md)).

## Q5. Reproducibility

### Takeaway
Better than most papers in this area: the data is public and hash-verified, protected inputs are hashed, seeds are stated, and the code is in git with a remote. There are concrete gaps, though. The presented model's file has uncommitted edits. requirements.txt lacks the packages the grid needs. The resume and commit scripts live outside the repo. The probabilities are not bit-reproducible, and the test tolerance was loosened after a failure.

### Cited findings
- **Data:** CirCor v1.0.3 zip sha256 recorded, with "all 10,434 files … verified … 0 failures" ([docs/data_card.md:12-13](../../../../docs/data_card.md)). data/ is git-ignored ([docs/decisions.md:14](../../../../docs/decisions.md)). A download, verify and extract command is documented ([README.md:78](../../../../README.md)). The BMD-HS licence is CC BY-NC-ND, and outside datasets are "never committed or shared" ([docs/decisions.md:523](../../../../docs/decisions.md)).
- **Protected hashes:** 6,344 files are recorded, and a checker runs before every commit ([docs/overnight/STATE.md:27](../../../../docs/overnight/STATE.md)).
- **Seeds:** fold seeds were chosen by label-count rank: primary 76, rep1 6, rep2 45 ([docs/decisions.md:163](../../../../docs/decisions.md)), and rep3 16 ([docs/overnight/STATE.md:29](../../../../docs/overnight/STATE.md)). Bootstrap uses seed 0 with 2,000 draws ([docs/decisions.md:589](../../../../docs/decisions.md)).
- **Uncommitted edits to the presented model:** git status at session start shows ` M code/model_c_simple/model_c_simple.py`. A read-only `git diff --stat` shows 36 insertions and 62 deletions across that file and `docs/course_timeline.md`. The overnight rules say "Never edit/stage `code/model_c_simple/model_c_simple.py`" ([docs/overnight/STATE.md:12](../../../../docs/overnight/STATE.md)).
- **Environment:** [requirements.txt](../../../../requirements.txt) is 20 lines pinning numpy 2.5.5, scikit-learn 1.9.1, torch 2.15.0 and others. A grep finds no lightgbm, imbalanced-learn, pycatch22 or kymatio, all of which D46 added to `.venv` ([docs/decisions.md:616](../../../../docs/decisions.md)). There is no lock file, pyproject or container (directory listing). The README claims "Numbers reproduce up to library versions (pinned in `requirements.txt`)" ([README.md:100](../../../../README.md)).
- **Scripts outside the repo:** the resume, auto-commit and front-end scripts are `bash /d/claude_runs/heart_overnight/resume_all.sh`, `autocommit.sh` and `run_frontend.sh` ([docs/overnight/STATE.md:14,20,39](../../../../docs/overnight/STATE.md)), which live outside the project folder.
- **Non-deterministic probabilities:** `test_csimple_cell_reproduces_model_c_probabilities` FAILED at atol 1e-6. The labels are identical, but max |p diff| is 0.00146 for pitch. The appended note reads "tolerance set to 0.005 (floating-point, BLAS threads)" ([results/run_logs/overnight/test_csimple_reproduction.log](../../../../results/run_logs/overnight/test_csimple_reproduction.log)). Earlier C runs did reproduce byte for byte ([docs/decisions.md:377](../../../../docs/decisions.md)).
- **Infrastructure failures and reruns:** WMI-quota kills, DLL-init failures of 146 cells, MemoryError retries ([results/run_logs/overnight/bugfixes.log](../../../../results/run_logs/overnight/bugfixes.log); [docs/decisions.md:617](../../../../docs/decisions.md)). Failed runs are kept under `_failed_` names ([docs/decisions.md:442](../../../../docs/decisions.md)).
- **Manifest bookkeeping:** the git commit is stamped at the end of a run, not the start ([agents/reviews/independent_review_4_real_results.md](../../../reviews/independent_review_4_real_results.md), finding 9). Still open in [docs/gaps_and_next_steps.md:48](../../../../docs/gaps_and_next_steps.md).
- **Licensing:** pycatch22 is GPL-3, "disclosed" ([docs/decisions.md:616](../../../../docs/decisions.md)). Its catch22 cells were later cut ([docs/decisions.md:647](../../../../docs/decisions.md)).
- **Code release:** a git remote `origin` points to GitHub (read-only `git remote -v`). I could not check whether the repo is public.

### Inferences
- A third party could rebuild C-simple from a fresh clone, but not the D46 grid. The missing packages and the out-of-repo scripts would stop them.
- The working-tree edit to `model_c_simple.py` must be either committed with a decision entry or reverted, so that the file the report cites (`final_project/report.md:302`) matches a commit hash.

### Gaps
- I did not check whether `Code_Submission.zip` contains the committed or the modified `model_c_simple.py`.

## Q6. What could support a paper claim now, and the full reviewer weakness register

### Takeaway
Five claims are supported now with the existing files. (1) The grade label largely encodes spread. (2) The published attribute recipe falls to about 0.46-0.50 on public children under nested CV. (3) Cycle-phase features with linear models beat it by about 0.19, robustly across partitions. (4) A trained, cross-fitted heartbeat finder makes the pipeline fully automatic at no measurable cost. (5) A pre-registered 110-cell search does not reliably beat the 17-setup baseline: Inconclusive, with a quantified winner's curse. Not supported: C-simple beating M, any comparison with published scores, attribute generalization, calibrated probabilities, clinical utility, and "label noise explains the errors".

### Cited findings
**Supported now (with the caveat each needs):**
1. **Grade ≈ spread.** I/VI: 46 heard at < 4 spots, 0 at all 4. III/VI: 0 and 46. A spread-only rule scores 0.886 ([docs/data_card.md:84](../../../../docs/data_card.md); [REPORT.md:294](../../../../REPORT.md)). The literature review calls it "the project's most original result" ([CirCor papers gaps methods datasets.md:33](../../CirCor%20papers%20gaps%20methods%20datasets.md)). Within the all-four stratum, C-simple's Soft/Loud macro recall is 0.807 [0.708, 0.906] ([grade_all_four_test.csv](../../../../results/tables/diagnostics/overnight/primary/grade_all_four_test.csv)).
2. **Published recipe on public data.** B0-cw 0.456 [0.426, 0.484] ([main_endpoint.csv](../../../../results/tables/diagnostics/overnight/primary/main_endpoint.csv)). Caveat: different cohort (598 vs 735), and the re-implementation could not be checked against the authors' code.
3. **C-simple vs B0-cw** +0.188 [+0.147, +0.229] ([main_endpoint.csv](../../../../results/tables/diagnostics/overnight/primary/main_endpoint.csv)). C − B0-cw lower bound > 0 on all three partitions: +0.179, +0.167, +0.167 ([docs/decisions.md:361](../../../../docs/decisions.md)).
4. **Fully automatic version.** Finder S1 F1 0.894 on CirCor and 0.906 on PhysioNet 2016 ([docs/decisions.md:489,530](../../../../docs/decisions.md)). Trained finder − expert marks: +0.003 / +0.010 / −0.001 with every CI including 0 ([docs/decisions.md:489,492](../../../../docs/decisions.md)). Caveat: formal equivalence at δ = 0.03 is not shown, since the primary upper bound of 0.038 exceeds 0.03 (inferred from those CIs). The reference marks are semi-automatic.
5. **Search vs simple baseline.** Inconclusive by the pre-declared rule (Q1 table). Effective number about 254 (Li & Ji) out of 1,452 candidates ([primary_real/winners_curse.json](../../../../results/tables/overnight/primary_real/winners_curse.json)). Null gap +0.044 ([primary_null1/winners_curse.json](../../../../results/tables/overnight/primary_null1/winners_curse.json)). Caveat: n = 1 null.
6. **Learning curve still rising** (descriptive; measured on C, not C-simple): 0.545 / 0.589 / 0.613 / 0.635 at 25-100% ([docs/decisions.md:403](../../../../docs/decisions.md); [final_project/report.md:178](../../../../final_project/report.md)).

**Not supported now:**
- **"C-simple better than M":** the lower bound is above 0 only on primary, and the menu choice was non-blind ([docs/decisions.md:452,462](../../../../docs/decisions.md)).
- **Any comparison with published UMS:** those come from non-public children and selection on the reported folds ([docs/data_card.md:75](../../../../docs/data_card.md)).
- **Attribute transfer to other populations:** BMD-HS gives Harsh to everyone ([docs/decisions.md:534](../../../../docs/decisions.md)).
- **Calibrated risk output** ([probability_metrics.csv](../../../../results/tables/diagnostics/overnight/primary/probability_metrics.csv)).
- **Clinical triage value:** Outcome is no better than the murmur rule ([REPORT.md:258](../../../../REPORT.md)).
- **"Model selection is honest" in general:** n = 1 grid null, n = 2 C-simple null.
- **Post-hoc fixes (D42 Normal offset, D43, D44, C-simple-plus) as improvements:** all are labelled post hoc or explanatory ([docs/decisions.md:478,496,514](../../../../docs/decisions.md)).

### Reviewer weakness register (severity, evidence, fix)
Severity is judged for a journal or CinC reviewer. "B" means blocker, "Ma" major, "Mi" minor. Where CinC would be more lenient than a journal, the row says so.

| # | Weakness | Sev. | Evidence | Concrete fix |
|---|---|---|---|---|
| 1 | Confirmatory D46 result not written up; the class report's primary-only framing is superseded; by rule both contrasts are Inconclusive | B | [rep3_real/contrast_deployable.json](../../../../results/tables/overnight/rep3_real/contrast_deployable.json); [REPORT.md](../../../../REPORT.md) (no D46); [final_project/report.md:206,221](../../../../final_project/report.md) | Finish the rep2/rep3 oracle analyses; record "Inconclusive (both)" in decisions.md and in a new REPORT section with all four partitions; rewrite report §4.6 |
| 2 | No external validation of the attribute heads; single dataset, single annotator, one country | B (journal) / Ma (CinC) | [REPORT.md:351](../../../../REPORT.md); [docs/gaps_and_next_steps.md:11,28](../../../../docs/gaps_and_next_steps.md) | Request CirCor's hidden validation and test data from the Challenge organizers for a one-shot locked-model test; otherwise frame as "development with internal validation" (TRIPOD+AI) and drop clinical language |
| 3 | Uncertainty ignores refitting and partition variance; partition spread (0.063 in the contrast, 0.037 in C-simple) is about the size of the CI | Ma | [docs/decisions.md:589](../../../../docs/decisions.md); Q1 table files; [docs/diagnostics_overnight.md:70](../../../../docs/diagnostics_overnight.md) | Report repeated nested CV (for example 10×5 on C-simple, which is cheap) with a corrected variance (Nadeau-Bengio, or a nested-CV CI method); show the distribution across partitions next to each bootstrap CI |
| 4 | Forking paths: about 45 sequential decisions on the same 568 children; the presented model chosen non-blind; no untouched hold-out | Ma (B for any "better than" claim) | [docs/decisions.md:452,478,496,514,539](../../../../docs/decisions.md) | Lock C-simple (commit hash) as the final model; present D46 as the selection-honest estimate; label everything after D39 exploratory; make the hidden-data test (#2) the only confirmatory claim |
| 5 | Headline metric mixes detection and characterization; murmur-only quality 0.459 [0.373, 0.548] and timing 0.484 | Ma | [murmur_views.csv](../../../../results/tables/diagnostics/overnight/primary/murmur_views.csv) | Report murmur-class UMS (and Formulation B, n = 118-119) as co-primary, with chance levels; split the score into detection and characterization-given-detection |
| 6 | Rare classes (Mid 12, Diamond 22, Decrescendo 24; 2-5 per test fold) make per-class recall unstable | Ma | patients.csv / outer_folds.csv counts (Q3); [docs/diagnostics_overnight.md:24-29](../../../../docs/diagnostics_overnight.md) | Give per-class Wilson CIs with n in every table; add a sensitivity analysis merging or dropping Mid; avoid per-class claims |
| 7 | Negative controls thin (C-simple null n = 2, grid null n = 1; earlier unreplicated seed-0 flags) | Ma | [perm_null_csimple.json](../../../../results/tables/overnight/perm_null_csimple.json); [docs/decisions.md:114-117](../../../../docs/decisions.md) | Aggregate nulls 2-4 and finish null 5; add ≥ 20-100 cheap permutations of C-simple (fixed menu, cached features) for an empirical p-value; state the grid null as n = 1 |
| 8 | Many unadjusted contrasts; only one Holm family | Ma | [docs/decisions.md:601](../../../../docs/decisions.md); D28-D49 | Name a confirmatory family of at most about 3 (D46 deployable, C-simple − B0-cw, finder − expert); mark all other CIs as descriptive; optionally FDR-adjust a summary table |
| 9 | Label noise and construct: κ 0.55-0.64, pitch undefined, grade defined partly by spread | Ma | [docs/diagnostics_overnight.md:47-56](../../../../docs/diagnostics_overnight.md); [docs/data_card.md:82-85](../../../../docs/data_card.md) | A second cardiologist relabels the "every model wrong" children plus a random sample; report inter-rater κ; keep grade secondary and publish the spread finding |
| 10 | Primary endpoint and δ never signed off; pre-registration exists only as git commits | Ma | [REPORT.md:54](../../../../REPORT.md); [docs/evaluation_protocol.md:5](../../../../docs/evaluation_protocol.md) | Student records sign-off now, labelled post-results; cite the commit hashes (491356e, d904ad1) as timestamped declarations; consider an OSF snapshot for future work |
| 11 | Calibration: probabilities shifted by class weights; declared presence/location calibration not done | Ma | [probability_metrics.csv](../../../../results/tables/diagnostics/overnight/primary/probability_metrics.csv); [REPORT.md:356](../../../../REPORT.md) | Report prior-corrected or temperature-scaled reliability, ECE and Brier for presence; never present raw probabilities as risks |
| 12 | Uncommitted edits to the presented model file | Ma | git status; `git diff --stat` (36+/62−, with course_timeline.md) | Commit with a D-entry explaining the change, or revert; re-run its self-check against the saved predictions |
| 13 | Environment incomplete: grid packages missing from requirements.txt; no lock file; run scripts outside the repo | Ma | [requirements.txt](../../../../requirements.txt); [docs/decisions.md:616](../../../../docs/decisions.md); [docs/overnight/STATE.md:14,20](../../../../docs/overnight/STATE.md) | Add lightgbm, imbalanced-learn, sklearn-compat, pycatch22 and kymatio pins (or a `uv pip freeze` lock); copy `/d/claude_runs/heart_overnight/*.sh` into `code/scripts/overnight/` |
| 14 | Declared items never done: TRIPOD+AI, Wilson intervals, M-unfiltered, S1-phase pooling, more null seeds; Phases 4-6 and the final audit | Ma | [REPORT.md:356](../../../../REPORT.md); [docs/overnight/STATE.md:69-71](../../../../docs/overnight/STATE.md) | Do TRIPOD+AI and the final number audit; formally cut Phases 4-6 and M-unfiltered with a logged reason |
| 15 | Baseline fidelity: B0 not checkable against the original code; cohort differs | Ma | [docs/decisions.md:519](../../../../docs/decisions.md); [docs/data_card.md:75-79](../../../../docs/data_card.md) | Ask Nogueira et al. for code or predictions; describe B0 as "re-implementation, as described" |
| 16 | Segmentation reference is semi-automatic; finder trained on beat marks of 28 fold-k children | Mi-Ma | [CirCor papers gaps methods datasets.md:43](../../CirCor%20papers%20gaps%20methods%20datasets.md); [docs/decisions.md:627](../../../../docs/decisions.md) | Sensitivity rerun of the finder and C-simple excluding those 28 children; note the reference-label circularity |
| 17 | Class report overclaims and inconsistencies: "selection is honest", "theory predicts", 263 vs 185, annotator wording | Mi | [final_project/report.md:55,57,202,274](../../../../final_project/report.md) | Edit to "on one shuffled-label run…"; cite or drop the theory sentence; use 185/465; harmonize the annotator wording |
| 18 | Probabilities not bit-reproducible; test tolerance loosened after a failure | Mi | [test_csimple_reproduction.log](../../../../results/run_logs/overnight/test_csimple_reproduction.log) | Log this in D46 (it is only in a run log); pin BLAS threads for reference runs; keep label identity as the hard check |
| 19 | Grid cuts reduce the planned factor coverage (phase bins, catch22, ridge, LightGBM, SMOTE, MIL) | Mi | [docs/decisions.md:640-647](../../../../docs/decisions.md) | State the cut list in the methods; cuts were made before results, which is a strength to state |
| 20 | Stale status docs (STATE "pending", CinC checklist 2026-11-17, diagnostics "perm null pending") | Mi | [docs/overnight/STATE.md:24](../../../../docs/overnight/STATE.md); [docs/cinc_readiness.md:27](../../../../docs/cinc_readiness.md); [docs/diagnostics_overnight.md:119](../../../../docs/diagnostics_overnight.md) | Refresh all three after Phase 7 |
| 21 | Manifest commit stamped at the end of a run | Mi | review 4, finding 9; [docs/gaps_and_next_steps.md:48](../../../../docs/gaps_and_next_steps.md) | Stamp at start-up |

### Inferences
- The fastest route to a defensible CinC abstract is a methods-and-audit paper, not a state-of-the-art paper. Its claims would be #1-#5 of the "supported" list, with weaknesses #1, #5, #7, #10 and #17 fixed. All of those are writing or cheap-compute fixes.
- A journal paper additionally needs #2 (an external or hidden-data test) and #3 (variance that includes refitting). Without #2, a journal reviewer would likely reject any characterization-performance claim as internal-only.

### Gaps
- I could not check whether the GitHub repository is public, or whether CirCor's hidden data is obtainable. That needs outside contact, outside the scope of this internal audit.
- Wilson intervals for rare classes and repeated-CV variance were not computed here, because the brief ruled out heavy computation.
