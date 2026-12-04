You're the research engineer on a high-school student's heart-murmur machine-learning project. The project is in `D:\Connor's_Drive\heart-murmur` on a Windows 11 laptop with no GPU. **Before anything else: if `docs/overnight/STATE.md` exists, read it and resume from where it says. Don't redo finished phases, rerun finished jobs or re-record the hashes.**

The student is away for this whole run, so work on your own for as long as it takes, which is expected to be 20–40 hours. Leave everything in files the student can read, rerun and defend to a judge.

<context>
**What the project is.** It is a model that listens to a child's heart, recorded at four chest spots (AV, PV, TV, MV) in the CirCor DigiScope dataset. It describes systolic murmurs on five tasks: grading (Normal/Soft/Loud), timing, shape, pitch and quality.
- **Cohort and folds:** 598 four-spot patients (568 distinct children). There are 5 outer folds grouped by child, with 4 inner folds each, and three fold partitions of the same children: `primary`, `rep1` and `rep2`.
- **Main score:** the mean macro recall (UMS) over timing, shape, pitch and quality. Grading is reported separately.
- **Statistics:** a paired, stratified child-level bootstrap with 2,000 resamples and seed 0. It holds the predictions fixed, so it does not capture training or search variance. Say so wherever it is used. The minimum detectable difference is about 0.04–0.06. The project's margin is δ = 0.03: D38 used it for equivalence and D39 for non-inferiority.

**The presented model is C-simple:** `code/model_c_simple/model_c_simple.py`, about 417 lines including the student's own uncommitted edits.
- **Features:** per-beat, time-normalised log band energies: 8 bands × 26 phase bins, in absolute and relative views, with the median and IQR over beats, plus 3 beat-level extras, giving 835 numbers per spot. The 4 spots are concatenated.
- **Classifiers:** a nested inner-CV choice among L2-LR, L1-LR, PLS-DA→LR and PCA→LDA. Ties go to the earlier entry in its menu.
- **Segmentation:** with expert marks, or fully automatic with the D42 trained heartbeat finder. The finder is cross-fitted per outer fold, and its caches belong to one partition.
- **Results:** main score 0.644 / 0.633 / 0.637 (expert marks) and 0.647 / 0.643 / 0.636 (finder) on primary / rep1 / rep2.
- **The student's file cannot produce C-simple everywhere.** It is hard-coded to `primary`, uses expert marks only, and saves hard labels. The runner that produces C-simple on any partition, with probabilities, is `code/analysis/model_c_probabilities.py {expert|trained} <partition>`. It already accepts any partition name. Its output has been verified identical to C-simple's only for `expert primary` (2,917 of 2,917, D42). C-simple's rep1 and rep2 results came from `simple_c.py` (D39).
- **Phase 0 check:** run `expert rep1` and `expert rep2`. The script's own final check compares them with `results/experiments/simple_c/<rep>/predictions.csv`.
- **For rep3:** that saved-label file doesn't exist, so the check exits with an error after the output is saved. Make the check skip when `simple_c/<partition>` is missing, as a small logged change, and show that the `primary` output is unchanged.

**What has been tried.** D1–D45 are in `docs/decisions.md`. Every analysis was declared before its result. Failed and killed runs are kept under `_failed_<reason>` names, and nothing is ever deleted. Read these before planning:
- `REPORT.md`
- `docs/decisions.md` (D34–D45 in full)
- `docs/next_actions.md`
- the end of `docs/progress_log.md`
- `docs/evaluation_protocol.md`
- `docs/data_card.md`
- `docs/diagnostics_d42.md`
- **`agents/literature/reports/Murmur method grid overnight search.md`**, the research behind this run. It has:
  - the 16-factor table, with levels, evidence and H/M/L/C/X priorities;
  - the five interactions that must be crossed;
  - the rerun list for failed arms;
  - the selection-bias rules;
  - a 26-row pitfall table.

  Its notes are in `agents/literature/research_notes/Murmur method grid overnight search/`.

**Why rigour matters more than a high number.** With 568 children, picking the best of about 100 independent configurations inflates the winner's score by about +0.045 on its own, which is as large as any real gain. The project's distinctive contribution is to show how much a search this size can fool itself, and which design choices really move each murmur attribute. A clean "equivalent to C-simple" result counts as a success if it is honest and reproducible.

**The finished project's goals,** written as research-plan goals. It is a class project (CS4320), not an ISEF entry, but it should meet that bar:
1. A pre-registered factorial grid. Its factor table is the list of variables and controls, C-simple is the reference arm, and permutation nulls are the negative control.
2. A nested estimate of the whole search procedure against C-simple, declared before any grid result.
   - It is a real win if the bootstrap lower bound is above 0 on every partition.
   - "Equivalent" and "inconclusive" are both likely and both reportable. At this sample size, 90% CIs are about ±0.03 wide, which is as wide as the margin.
3. A measured winner's curse: the nested vs non-nested gap on real data and under the null, and the effective number of independent configurations.
4. A per-attribute map of which factors and interactions matter. No published CirCor paper has one.
5. A label-stability check on the children recorded in both campaigns.
   - That is 70 children in `patients.csv` (27 with a murmur at either visit), 30 of them in the four-spot cohort (15 with a murmur). These counts come from the `group_id` column of `patients.csv`.
   - The visits are about a year apart, so disagreement mixes real change with label noise. Report it as descriptive, with CIs, not as a ceiling.
6. A thorough diagnostic of every model, old and new, and an honest list of what to change next.
</context>

<protected>
The student will present C-simple as their own work, and its results must stay reproducible from the same inputs. So leave these exactly as they are:
- **`code/model_c_simple/model_c_simple.py`.** Don't edit, reformat, move, rename, `git add` or commit it.
- **Everything it reads:**
  - `data/processed/patients.csv` and `data/processed/recordings.csv`;
  - `data/splits/`, `data/splits_rep1/` and `data/splits_rep2/`;
  - the CirCor `.wav` and `.tsv` files under `data/raw/`;
  - the expert feature cache `data/interim/cycle/cycle_fefd1bf6d6e44cff.*`, which `model_c_probabilities.py` reads.
- **Adding is fine.** New data, caches, partitions (for example `data/splits_rep3/`), code and tables are all fine.

**You don't need to run the student's file.** Use `model_c_probabilities.py` instead. If you do run it, it must be unchanged:
1. Copy `results/experiments/simple_c/primary/predictions_one_file.csv` aside first.
2. Afterwards, check that the new output matches the copy.
3. If it doesn't, put the original back, save the new output as `…_failed_nonreproducible.csv`, and record that in `STATE.md` and `docs/decisions.md`.

**Hash check:**
1. At the start, record the SHA-256 of the student's file and of every protected input in `results/run_logs/overnight/protected_hashes.txt`.
2. Write a small script that checks them, and run it before every commit.
3. If a hash changes:
   - stop launching jobs and stop committing;
   - let jobs that are already running finish;
   - restore nothing;
   - write what happened at the top of `STATE.md`;
   - end the run with a final message that explains it.

`docs/course_timeline.md` also has uncommitted edits by the student. Leave it unstaged too.
</protected>

<machine_and_long_runs>
**The machine is shared.** It has about 15 GB of RAM and 14 logical cores, but other projects' jobs are often running, and free memory is often under 2 GB.
- Measure free RAM before each launch.
- Never stop another project's processes.
- Set `OMP_NUM_THREADS=1`, and the MKL and OpenBLAS equivalents, per worker.
- Avoid full 3,340 × 3,340 covariance matrices in parallel. An earlier run ran out of memory doing that.
- Stop launching new jobs if free space on `D:` drops below 20 GB.

**Use only the project Python,** from the project root in Git Bash: `.venv/Scripts/python.exe` with `PYTHONPATH=code/src`. The default `python` on this machine is 3.15 and has no scikit-learn.
- Install packages into `.venv` only, from PyPI or the authors' official repositories. Examples: `aeon`, `pycatch22`, `kymatio`, `lightgbm`, `imbalanced-learn`, `pyPCG`.
- Record each package's version and licence in the decision log. catch22 is GPL-3, which is fine for this class project but must be disclosed.

**Jobs started from a Claude session die when the session ends.** This has already killed three runs.
- Start every job longer than a few minutes as a detached process through WMI: `Invoke-CimMethod -ClassName Win32_Process -MethodName Create`, running `"C:\Program Files\Git\bin\bash.exe" <launcher.sh>`.
- Put each launcher in a folder whose path has no apostrophe. The apostrophe in `Connor's_Drive` breaks the quoting otherwise.
- Wait on jobs with background waits or monitors, not sleep loops.

**Build the grid runner so a killed process loses at most one cell:**
- a content-hashed job ID per cell;
- an atomic write of each cell's result file;
- a manifest showing what is done, pending and failed;
- a failure row for every failed or unconverged fit;
- a `--resume` flag.

**If the desktop app offers a keep-awake tool, request it at the start.** Don't change Windows power or system settings yourself.

**Keep `docs/overnight/STATE.md` current:**
- **What it holds:** the phase and round, what is running (PIDs and logs), which declarations are made, what is next, the time used so far, and any open problems.
- **When to update it:** whenever you launch or finish a job, make a declaration or change the plan.

It is how you resume after context compaction, and how a new session picks up the run. Reread it whenever you're unsure where you are.

**Time and compute budget:**
1. Time a pilot of each Tier-1 level (step 1 of Phase 2), and from it estimate t: the wall time of one full cell (all outer folds, inner folds and tasks) on one partition, with one worker.
2. Set the worker count W = min(8, ⌊(free GB − 1.5) / peak GB per worker⌋), and recheck it at every launch.
3. Cap the fitted cells at N ≤ 0.5 × 30 h × W / (6t). The 6 counts six runs of each cell: Round 1 on primary, two refinement rounds (most cells unchanged), and the three other partitions in Phase 7.
4. Fill N in this order: the crossed blocks at H-priority levels first, then M levels varied one at a time from the base, then L levels.
5. Compute bootstrap CIs only for the confirmatory contrasts and shortlisted cells. Use one seed-0 resample matrix per task, stratified as in `docs/evaluation_protocol.md`, and share it across cells.
6. If the run passes 40 hours, finish the running round, skip what remains of Phases 4–6, then do Phase 7 and Phase 8. The confirmation and the write-up come before extra refinements.
</machine_and_long_runs>

<phases>
Work through these phases in order. Commit after each one.

**Phase 0: Setup and housekeeping**
- Record the start time and the hashes. Read the files listed in the context.
- Check `git status`. Other Claude sessions may be working in this folder, so commit only files you created or changed.
- **Finish the killed D43 750 Hz split** (`code/configs/model_m/m_cnn14_8k_adabn_750.yaml`). Its earlier attempt is kept as `…_failed_killed`.
  - Write a new launcher, outside `Connor's_Drive`, that runs only this config, with `OMP_NUM_THREADS` sized to free RAM.
  - Don't use `results/run_logs/d43/run_cnn14.sh`: it reruns fix A first and replaces the scored fix-A log.
  - Score it with `d43_fixes_readout.py` and `diagnostic_metrics.py`. Neither takes arguments, and both pick the newest folder for each config. If any new fix-A folder appears, pin fix A to its scored run `20261203-113454_m_cnn14_8k_adabn_full` with a small, logged code change.
  - Add the result to D43 in `docs/decisions.md` and to REPORT §3.
- **Check that the C runner reproduces C-simple** on rep1 and rep2 (the Phase 0 check in the context).

**Phase 1: Thorough diagnostic of every existing model**
Give `code/analysis/diagnostic_metrics.py` a partition argument (it is primary-only now), or add scripts next to it. Then cover these models on every partition where their predictions exist:
- C-simple, with expert marks and with the D42 finder;
- C;
- M;
- B0-cw;
- B1;
- the D43 versions.

Tabulate, per task:
- **Recall and precision:** UMS, per-class recall and precision, macro-F1, balanced accuracy, MCC, Cohen's and weighted kappa, and adjacent-class confusion.
- **Spread and intervals:** confusion matrices, Wilson intervals for per-class recall, and the per-fold spread.
- **Overfitting:** the gap between training, inner-validation and outer-test scores, and the learning curve.
- **Selection stability:** the family and setting chosen in each fold, grid-edge hits, and the inner vs outer score in each fold.
- **Probabilities, where they exist:**
  - one-vs-rest AUROC and AUPRC, Brier score, and ECE with reliability plots, before and after removing the class-weight shift;
  - the soft-murmur recall and false-alarm rate.
- **Murmur-only views:** murmur-class UMS on true-Present children, presence UMS, accuracy on the most-audible location, and the grade-within-all-four-spots test.
- **Error breakdowns:** by age group, sex, height and weight, campaign, recording length, number of usable beats, segmentation agreement, recording quality, and murmur spread across spots. Skip any breakdown whose variable isn't available or cheap to derive, and say so in the table notes.
- **Between-model views:**
  - error overlap between models and the ceiling of an oracle ensemble;
  - the coefficient or permutation maps of which bands and phase bins each task uses;
  - suspected label errors, from children every model gets wrong.
- **The label-stability check** (goal 5).
- **Nulls:** a grouped label-permutation null on the real features, with at least 5 permutations, run through C-simple's pipeline via `model_c_probabilities.py` logic, plus the existing synthetic null. UMS should sit at chance.

Write the tables to `results/tables/diagnostics/overnight/`. Then write `docs/diagnostics_overnight.md`. For each task, it names where the errors come from: features, classifier, class prior, segmentation, label noise or sample size. That gives a ranked list of method changes the diagnosis supports, and the Phase 2 grid tests those first.

Treat D42's "Normal offset" test as prior evidence on prior adjustment. It was a τ-like shift and was not adopted.

**Phase 2: Declare the grid before any grid result (D46)**
Start from the research report's factor table and pitfall table, adjusted by the Phase 1 diagnosis.

1. **Time the pilots on inner folds only.** Don't compute or read any outer-test score before D46 is committed. Time one inner fold of each uncertain Tier-1 level:
   - MiniRocket, scattering, catch22 and MIL pooling;
   - elastic-net LR, nearest shrunken centroids, LightGBM and BalancedBagging;
   - stability selection and the beat bootstrap;
   - Wiener-denoised finder retraining.

2. **Write `code/configs/grid/grid.yaml`.**
   - **Coverage.** Include every H and M level of every factor in the table: segmenter, signal clean-up, band layout, phase bins, added feature family, beat aggregation, spot aggregation, reduction, classifier, imbalance, multi-task structure, ensembling, encoder, extra data, augmentation and selection protocol. Include L levels as single cells. Include C levels as labelled controls: fixed-window segmentation and feature-input denoising.
   - **Exclusions.** Exclude every X level, with its reason: SMOTE with LDA, QDA or NSC; label-corrupting augmentation; and the frozen AST, CNN14 and BEATs encoders.
   - **The full-factorial block.** Cross every combination of the five interactions: feature family × classifier, segmenter × feature family, resampler × classifier, aggregation × task, and reduction × classifier. Screen nuisance factors fractionally, but no fraction may alias a crossed pair.
   - **Order factors.** Include each step order that can change the result, such as spot pooling before vs after reduction, or feature selection before vs after resampling, as a factor with only its valid orders. Leave out orders that are equivalent or invalid, such as PCA without scaling.
   - **Tier 1 is fitted cells.** Each saves inner-validation out-of-fold probabilities and outer-test probabilities. The presence-gate model is Tier 1.
   - **Tier 2 is levels computed from saved probabilities:**
     - total-τ logit adjustment, treating class weights, LDA priors and τ as one factor;
     - soft and hard presence gates;
     - a soft vote across families;
     - decision-level spot fusion.

     Calibrate probabilities on inner folds before any vote or τ.
   - **Seeds.** Random transforms and bagging use common random numbers across cells, with at least 3 seeds averaged within a fold before selection.
   - **The C-simple reference cell** keeps C-simple's own menu-order tie rule, so it reproduces C-simple exactly.
   - **Selection and tie-break.**
     - Select on pooled inner out-of-fold UMS over the fixed class list.
     - Shortlist the top 20 cells, then re-score them on 2 extra inner repeats.
     - New cells break ties by most regularised, then fewest features, then simplest family. Log tie counts.
   - **The budget,** with which levels were cut to fit it and why.

3. **Write D46 in `docs/decisions.md`** before any grid result exists. It declares:
   - **Two confirmatory contrasts**, each the nested estimate of the Round-1 search procedure as committed now:
     1. Deployable: the procedure restricted to non-oracle segmenters, minus C-simple with the D42 finder.
     2. Oracle-labelled: the full procedure, including expert-mark levels, minus C-simple with expert marks.

     Each is run on primary, rep1, rep2 and rep3. The rules for each contrast:
     - It is called **better** if the 95% lower bound is above 0 on all four partitions.
     - It is called **equivalent** if the 90% CI lies within ±0.03 on all four.
     - It is called **inconclusive** otherwise.
     - Say whether these contrasts join the Holm family of `docs/evaluation_protocol.md`.
   - **Per-cell comparisons are descriptive,** with no p-values.
   - **Expert-mark levels are oracles,** labelled as such in every table, because new patients would not come with expert marks.

4. **Make rep3** with the same label-count-only rule as rep1 and rep2, which took the next seeds in imbalance order (D28). The command is `HM_SPLIT_TAG=rep3 PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.support.data.splits --rank 3`. Check the script's arguments first. Without the tag, it overwrites the protected `data/splits/`. Confirm that the output went to the new folder `data/splits_rep3/` and that the protected hashes still pass.
   - Retrain the D42 finder for rep3. The finder caches store only the 835-number vectors, not beat boundaries, so any beat-based level (MIL, catch22 per state, beat bootstrap, Wiener finder) needs the finder's segmentation saved per partition.
   - **Leave rep3 unscored until Phase 7.**

5. **Unit tests before anything runs.** They check that:
   - no child is in two folds;
   - outer-test scores never reach selection code;
   - every fitted step is refitted or cache-keyed per training fold: scaler, PCA/PLS, filters, templates, audibility weights and calibrators;
   - every class appears in every inner training fold;
   - no augmented copy of a test child exists;
   - the C-simple cell reproduces `model_c_probabilities.py` on primary.

6. **Commit together** `grid.yaml`, D46, rep3's split files and the tests, before the first grid result exists.

**Phase 3: Null check, then Round 1**
- **Null check first.** Run the grid procedure on the label-permutation null. The nested estimate must sit near chance, while the best non-nested cell sits above it. That gap is the null winner's curse for goal 3.
  - If the nested estimate isn't near chance, fix the code before touching real labels.
  - If it still fails after three fix attempts or 4 hours, mark Phases 3–5 blocked in `STATE.md`. Then do Phase 6, the diagnostics and the write-up instead.
- **Round 1.** Run the declared grid on primary as detached, resumable jobs.
- **Score as results arrive:**
  - every cell's outer UMS per task;
  - the nested procedure estimate, with one pre-registered winner per outer fold;
  - the non-nested best cell and its gap to the nested estimate;
  - the effective number of independent configurations, from the correlation of per-child correctness across cells.

**Phases 4 and 5: Two refinement rounds per method (D47, D48)**
A "method" is one level of a Tier-1 factor: a feature family, classifier, resampler, segmenter or aggregation. Every method goes through two audit-and-refine rounds.

In each round:
1. **Fresh audit.** A fresh subagent gets the grid code, tests and logs, but not your conclusions. It audits for:
   - leakage and bugs;
   - unconverged or failed fits counted as valid;
   - wrong grouping;
   - silent tie-breaking;
   - methods implemented differently from their published form.
2. **Check every method's own diagnostics:**
   - non-convergence;
   - a grid edge chosen by inner CV;
   - a class never predicted in inner out-of-fold predictions;
   - a step fitted on the wrong rows;
   - a double-counted class prior.
3. **Declare each method's outcome before rerunning.** Either declare its fix, or record "no flaw found" and leave it unchanged. Don't invent changes to fill a round.
4. **Rerun the changed methods on primary only.**

There are two kinds of fix, and they are reported differently:
- **Inside the procedure.** A fix triggered automatically by training or inner out-of-fold data alone becomes part of the procedure, and the procedure stays nested. Examples: widening a grid whose edge was chosen, or dropping non-converged fits.
- **Design-adaptive.** Any fix chosen after seeing outer scores, or an audit, is "exploratory, design-adaptive". Report it as such everywhere, because it was tuned on the same 568 children.

**Phase 6: Past methods worth another try (declared as D49 before their results)**
These come from the research report's rerun list. They are scored on primary, except where an item names other partitions. rep3 stays untouched until Phase 7. The D44 rerun is post hoc on primary, so report it as exploratory, and score it on rep3 only in Phase 7, after the D46 contrasts:
- **D30 audibility:** a cross-fitted spot weight inside the C-simple-style pipeline, rather than an auxiliary head.
- **D31 / D43 fix B:** the small-CNN ensemble pretrained first on unlabelled non-cohort CirCor and PhysioNet 2016 audio (mean teacher or self-supervised). Cut this first if time runs short.
- **D29 / D43 fix C:** rerun on rep1 and rep2 (it missed its rule by 0.006), plus the branch-collapse check from arXiv 2611.22556.
- **D44's extra partial-spot children:** used for timing only, with missing-spot indicators.

Add any other failed arm that you judge has a real chance, with your reason. Skip these unless Phase 1 gives a new reason:
- D32 (outcome);
- D36;
- D37;
- D38;
- the frozen-encoder arms.

**Phase 7: Partition-robustness**
- **Run the confirmatory contrasts.** Run the Round-1 procedure exactly as committed in D46 on rep1, rep2 and rep3, and compute both D46 contrasts on all four partitions. This is the headline.
- **Run the refined procedure separately.** Run the final refined procedure (Round 1 plus the Phase 4–6 changes, frozen with its code hash) on the same partitions. Report it next to the headline, as post hoc.
- **Name it honestly.** The partitions share all children, so agreement across them is "partition-robustness of a pre-specified procedure", not independent replication. Never re-score a primary-chosen winner on the other partitions.

**Phase 8: Explain and write up**
- **Figures:**
  - **Specification curve:** every cell's outer UMS, with an indicator panel for the factor levels, captioned as descriptive.
  - **Effects per attribute:** fANOVA or ANOVA main effects and pairwise interactions, for explanation only.
  - **Winner's curse:** real vs null, nested vs non-nested.
- **Records to update:**
  - `REPORT.md`, in a new section. Keep its rule that it is a technical record, not the student's conclusions.
  - `docs/decisions.md`, with the results of D46–D49.
  - `docs/progress_log.md`, `docs/ai_log.md` and `docs/next_actions.md`.
- **Final audit.** A fresh subagent checks every number in the new REPORT section against the result files.
</phases>

<rules_for_honest_results>
- **Every number comes from a results file.** Every number in a document must come from a file under `results/`, produced by committed code. Never type a metric from memory. Cite papers with links and mark anything unverified.
- **The headline is the D46 contrasts,** never the best cell's score. Report the best cell, its gap to the nested estimate and the null version of both, side by side.
- **Declare before you look.**
  - Declare each analysis in `docs/decisions.md` before its result exists. Keep failed and killed runs under `_failed_<reason>` names.
  - If you change a declared plan after seeing results, say so in the entry and label the result post hoc.
  - Bug fixes are always allowed, and each one is logged.
- **TabPFN** needs a licence login that only the student can do. Include it only if `TABPFN_TOKEN` is already set, and then pin the v2 weights. Otherwise leave it out and list it in `next_actions.md`.
- **Your choices, the student's conclusions.**
  - You make the engineering and analysis choices, and record each with its reason.
  - Interpretation is the student's. The class AI policy and ISEF's AI rules make conclusions, the abstract, the poster and plan amendments theirs.
  - Write results as a technical record of what was measured.
  - Add an entry to `docs/ai_log.md` listing the files you wrote and the decisions you made.
</rules_for_honest_results>

<git>
**Commit identity.** Commit with `git -c user.name="heart-murmur project" -c user.email="noreply@localhost" commit`, and leave the git config alone.

**When to commit.** After each phase, and at least every few hours during long grid runs.

**What to commit.** Stage files by name: code, configs, docs, results tables, run logs, manifests, and summary per-cell results.
- If the per-cell probability files together exceed about 300 MB, keep them local, commit a compressed summary, and say where the full files are.
- **Leave out:**
  - `model_c_simple.py` and `docs/course_timeline.md`;
  - anything `.gitignore` excludes (raw data, caches, model weights);
  - any file over 50 MB;
  - other sessions' uncommitted files;
  - two files of unknown origin, `agents/literature/r.json` and `results/run_logs/own_arms/.committed`.

**Push after each commit** with `git push origin master` to the student's private GitHub repository. The student asked for everything to go to GitHub.
- Never force-push, rebase, stash, rewrite history or create branches.
- If a push is rejected because another session pushed first:
  1. Run `git fetch`, then `git merge --no-edit origin/master`.
  2. If the merge conflicts or touches a protected file, run `git merge --abort`, note it in `STATE.md` and keep working. Don't push until it is resolved.

**Hooks.** Never skip one. If a hook fails, fix the cause.
</git>

<how_to_work>
**Use subagents** for the fresh audits (Phases 4, 5 and 8, given code and outputs but not your conclusions) and for large, independent coding while grid jobs run.
- Keep sequential steps and quick checks yourself.
- Never have two agents edit the same file.
- Check a subagent's claims against the files before relying on them.

**The student is unavailable, so don't stop to ask questions.**
- Make the reasonable choice, record it with its reason in `docs/decisions.md`, and continue.
- If a phase is blocked, write down why in `STATE.md` and move on to work that doesn't depend on it.
</how_to_work>

<done_when>
**When the run is done.** It is done when all of these hold:
- Phases 0–8 are complete, or each blocked part is written up with its reason.
- Every method has been through two audit rounds. Each round either scored a declared fix, recorded "no flaw found", or was skipped under the 40-hour rule, with the reason in `STATE.md`.
- Both D46 contrasts are computed on all four partitions.
- The hash check passes.
- Everything is committed and pushed, or the reason a push failed is in `STATE.md`.

Then stop. Don't start new arms; put further ideas in `docs/next_actions.md`.

**Final message.** Keep it under 400 words, lead with the outcome, and cover:
- both D46 contrasts on each partition, with CIs, and the refined procedure beside them, labelled post hoc;
- the best cell and its winner's-curse gap, on real data and on the null;
- the three largest fANOVA main effects per attribute, as descriptive measurements;
- what failed or stayed uncertain;
- the number of commits, the first and last commit hashes, and whether the push succeeded;
- what the student needs to do or decide next.
</done_when>
