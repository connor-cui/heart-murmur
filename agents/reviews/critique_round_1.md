# Critique, round 1 (2026-11-17, work block 3)

Reviewer stance: a demanding ISEF grand-award judge who also reviews for CinC. No files other than this one were edited.

How to read the labels:
- **[V]** = verified against a file, log or count in the repo (the evidence is cited).
- **[O]** = opinion or judgement. Reasonable people may disagree.

Evidence checked for this critique: `pytest --collect-only` (64 tests collected); `ls code/configs/` (14 YAML files); `results/tables/data_audit_summary.json`; `results/tables/precision_analysis_label_counts_only.csv`; `results/run_logs/setup/synthetic_e2e_log.txt`, `synthetic_e2e_log2.txt` and `results/run_logs/setup/synthetic_e2e/*.log`; `git log` and `git diff --stat`.

---

## A. Staleness and inconsistency

### A1. REPORT.md predates work blocks 2 and 3 [V]
REPORT.md was not changed after commit `cee0b11` (it does not appear in `git diff --stat`). Since then the project has gained a synthetic workspace (D16), an automatic S1 detector (D18), a second encoder (D17), review 3 (D19) and input z-scoring (D20).

| REPORT.md says | Current state |
|---|---|
| "41 passing tests" (line 12) | 64 tests collected (54 test functions plus parametrised cases, including xfail cases). Review 3 itself reported "50 passed, 1 xfailed". |
| "two independent reviews (no leakage found in the second; …)" (line 12) | Three reviews. Review 3 found a **major** finding: synthetic data had been written *outside* the project (D19). |
| "eight configured experimental arms" (line 12) | 14 configs in `code/configs/`. The protocol arms table lists 14 arms. Even at commit `43ad34c` the progress log said "all 11 configs". |
| "Reviews: 2 independent reviews + responses" (§3 table) | 3 |
| "Variants: audio-only (`alignment: none`) arms quantify dependence on expert segmentation." (§5) | Also `alignment: auto` arms (B0-auto, M-auto) and M-cnn14. None of them are mentioned. |
| "Annotation-assisted S1 alignment, except in the audio-only arms." (§8) | Also except the auto-S1 arms |
| §5 "M: frozen AST (BSD-3) embeddings … → masked gated attention" | Leaves out the per-feature input z-score (D20), which is now the default for every `m_*` config |
| §10 Reproduction | Has no `synthetic_e2e.sh` step. The protocol now says this step **must** pass before any FULL run. |
| Title "Research session report — 2026-11-17" and §3 "start 02:36:46 EST" | The session-end time in the progress log is 04:05, but work continued from 09:36 to about 16:00. |

### A2. Three different success criteria for the headline question [V]
- REPORT §1: "Can one multi-spot, multi-task model … characterize systolic murmurs **as well as** task-specific late-fusion classifiers".
- method_plan H1: "whether a single shared multi-spot model … **matches or beats** a faithful re-implementation of the paper's late-fusion baseline, task by task".
- evaluation_protocol: "The headline claim (H1) needs M to **beat both** B0 and B0-cw on paired bootstrap."

"As well as" and "matches" need an equivalence or non-inferiority margin, and none is defined anywhere. A `grep` for non-inferior, equivalence, Holm, Bonferroni, multiplicity or calibrat* in the non-literature docs finds nothing. "Beat" has no operational definition: it could mean the CI excludes 0 on all five tasks, on any one task, or on the mean. A judge will ask which one, and right now there is no single answer.

### A3. method_plan.md still has M2D-era sentences [V]
- §4 Encoder choice: "**Chosen: frozen AST** … M2D … was rejected", followed directly by "Its licence (`LICENSE.pdf`) must be read before use. If it is restrictive or the loader fails, fall back to AST (BSD-3, `transformers`)." The second sentence only makes sense if M2D is the chosen encoder, so the two contradict each other.
- §5 item 2: "Extract M2D (or AST) embeddings for all recordings". This is stale; review 2 (item 9b) said method_plan had been fixed for "M2D first".
- §4 Proposed model M does not mention `input_norm: zscore` (D20). The bullet "Add a learned location embedding, then a 2-layer MLP projector" is no longer the full input path.
- §4 "Size: about 50–100 k trainable parameters". With the 2048-dimensional CNN14 input, the first projector layer alone is 2048 × 64 ≈ 131 k, so the M-cnn14 arm falls outside this statement. [V, arithmetic from `X=(110, 4, 2048)` in the synthetic log]

### A4. evaluation_protocol.md [V]
- The heading "Arms (updated ~03:20 after review 1, before any scored run)" is now wrong, because the auto and CNN14 rows were added in work block 2 (see the git diff). The pre-registration timeline matters, so every addition should carry its own timestamp.
- "In the four-spot cohort, the grade is **almost entirely determined** by whether the murmur was heard at all four spots" overstates the data. In `data_audit_summary.json`, 25 of the 71 murmurs heard at all four spots are II/VI (Soft). "Loud ⇒ heard at all 4" holds 46/46. "Heard at all 4 ⇒ Loud" holds only 46/71 (65%). REPORT's wording ("largely a proxy") is the defensible one.
- The input z-score is covered only implicitly, by the generic "scalers" in "Fitted on outer-training patients only". Since D20 changed every M arm, the protocol should name it.

### A5. student_guide.md has not been updated since work block 1 [V]
- There is no mention of the synthetic positive and negative controls, the auto-S1 detector (or its pitch-correlated failure), CNN14, or the z-score. These are exactly the topics a judge would ask about after reading the decisions file.
- "The `alignment: none` configs repeat everything without them." This is now incomplete, because `alignment: auto` also exists.

### A6. next_actions.md [V]
- "[ ] Optional second encoder: PANNs CNN14 at 8 kHz (CC-BY-4.0)." This is still unticked, although D17 is done and `m_cnn14_8k` is in the run loop of the same file.
- "Step (a) therefore builds exactly the caches the runners reuse." That is no longer true. Step (a) extracts only MFCC and AST, while `m_cnn14_8k`, `m_auto_s1`, `b0_auto_s1` and `b0_audio_only` each build their own caches, so the time estimates under-count.
- "Independent review 2 of the results and claims". Review 2 already exists, so the name should be "review 4" or "results review". The same stale name appears in `cinc_readiness.md` ("Independent review 2 has checked the results and claims").
- §0b points to `synthetic_e2e_log.txt` and checks only "All arms must clearly beat chance". It has no step that checks the negative control.

### A7. The synthetic controls the protocol requires are incomplete [V]
- The protocol says: "Before any real FULL run, `bash code/scripts/synthetic_e2e.sh` must complete on synthetic data."
- `results/run_logs/setup/synthetic_e2e/neg-b0_late_fusion.log` is **0 bytes**, and no other `neg-*` log exists. The negative control (review 3 item 9c, "B0 and M must be at chance on every attribute") has never produced a number. Review 3 called it "the one that would catch leakage".
- `synthetic_e2e_log2.txt`, the rerun after D20, stops after `pos-m_attention_mtl`. No complete positive-control run exists with the current code.
- `pos-m_hier_B` prints `{"formulation_B_conditional": null, "B_to_A": null}`, even though `pos-compare.log` does compute `m_hier_B_BtoA`. The runner's own summary therefore drops the H3 metrics. This may only be a display bug, but nobody has explained it. [V for the output; cause not checked]

### A8. D20's claim about AST contradicts the logs [V]
- D20 says z-scoring "left AST unchanged (pitch 1.00, shape 0.97)".
- Same workspace, same seeds: `m_attention_mtl` before z-scoring (log 1) scored pitch 0.958, shape 0.944, timing 0.673, quality 0.860. After z-scoring (log 2) it scored pitch 1.000, shape 0.972, timing 0.763, quality 0.950.
- So AST timing and quality each rose by about 9 points. The quoted numbers are the *after* values only. The change is harmless (synthetic data), but the sentence is false as written, and decisions.md is meant to be an audit trail.

### A9. Other cross-document drift [V]
- `docs/ai_log.md`: "D1–D12 in `docs/decisions.md`" and the "most consequential" list stop at D12. Decisions now run to D20. D16–D20 (synthetic data, CNN14, auto S1, the out-of-project write, the z-score) are AI decisions the student must own.
- `docs/progress_log.md` stops at "12:02: resumed". It records nothing about review 3, the `D:\d` incident, D20 or work block 3.
- `decisions.md` D15 ("Second encoder … deferred") is superseded by D17 but is not marked as superseded. The note "entries are numbered in the order they were written…" sits inside D14 instead of at the top of the file.
- `docs/data_card.md` §Preprocessing safety: "A deployed system would need an automatic segmenter." One now exists (D18), with known limits. The "recording-level and safe" list leaves out the CNN14 forward pass, and the "fitted on training-fold patients only" list leaves out the z-score.
- `README.md`: the folder layout says `data/interim/` holds "cached MFCC matrices and AST embeddings". It now also holds CNN14 caches and the `synthetic_ws/` and `synthetic_null/` workspaces. `data/external/models_cache/` and `code/scripts/synthetic_e2e.sh` are not listed. The docs list leaves out `student_guide` and `cinc_readiness`.
- Literature report body:
  - It spells the method "PHANet" (lines 27, 29), while everything else spells it "PAHNet".
  - It still says "four things look unclaimed. … The second is **most-audible location as an explicit prediction target**. No paper predicts that CirCor field." The addendum corrects this, but a reader of the body alone is misled.
  - Its heading "A frozen M2D encoder is the best-supported starting point" is superseded by D9.
- CNN-range inconsistency inside the literature report: the table lists a multi-input CNN quality score of 80.00, while the text says "**72.59% (pitch) to 79.40% (quality)**". method_plan says "72.6–80.0". Pick one and cite its source.
- Timestamp order: D1 (preparation mode) is stamped 02:40, but compliance_review says "Determination (2026-11-17 02:58 EST)". This is minor, but a judge reading a pre-registration timeline notices this kind of thing.

---

## B. Overclaiming and underclaiming

### B1. Claims about real data (counts only)
These are mostly well supported. I re-derived the grade-spread counts and the 49/120 figure from `data_audit_summary.json`.

- [V, overclaim] The protocol's "almost entirely determined" wording (see A4).
- [V, underclaim] The grade-spread finding is actually *stronger* than any document shows. Take a rule that knows true presence and says "Loud iff heard at all four spots". On the four-spot cohort it gets Normal 465/465, Soft 48/73 (65.8%) and Loud 46/46, so grading UMS ≈ (100 + 65.8 + 100)/3 ≈ **88.6**. That is an annotation-based oracle, not a model. Even so, a judge will immediately see the comparison with the paper's 93.28. Stating this number in the data card, clearly labelled as an oracle reference, makes the confound concrete.
- [O, mild overclaim] REPORT: "Grading results, the paper's included, must be read this way." The confound is measured on the *public* 598. The paper's cohort includes 1,568-patient data, which we cannot see. It is probably the same annotator and the same grading rule, so the extrapolation is reasonable, but it should be phrased as "probably also applies to".
- [O, overclaim in tone] REPORT: "One headline number in the paper is inconsistent with its own table." The arithmetic is right (mean of 99.84, 90, 90 = 93.28). However, there is an innocent possibility: if the table's recalls are pooled and the UMS is the mean of per-fold UMS (or the other way round), the two can legitimately differ. Safer wording: "93.81 does not equal the mean of the paper's own Table 8 recalls (93.28); the paper does not say why." The same applies to the data card's "An internal inconsistency in the paper."

### B2. Method and readiness claims
- [V, overclaim] REPORT: "**A leakage-tested pipeline is ready** for when the forms are signed". Under the project's own protocol it is not ready: the required synthetic run has not completed with the current code, and the negative control has never run (A7). The input path of every M arm has changed since the last review (D20, not reviewed). Suggested wording: "pipeline code complete; synthetic negative control and post-D20 positive control still outstanding."
- [V, overclaim] README first paragraph: "A model that listens to a child's heart … and writes a cardiologist-style murmur report. The report says whether a murmur is present and, for systolic murmurs, gives the spot where it is loudest, its grade…". The present tense describes a capability nobody has measured. It should read "aims to" or "is designed to".
- [V, overclaim] method_plan §1 "Why the difference matters": "One model … gives a structured report with internally consistent outputs: no grade without a murmur". Review 1 (S2) established that the heads do **not** enforce this; it is enforced post hoc in `structured_report.py`. Review 1's response says "The method plan says so", but method_plan does not say so (checked by grep). B0 plus the same post-hoc rule would be equally "consistent", so this is not an advantage of the unified model.
- [V, overclaim] method_plan §1: "our test separates 'joint training is the problem' from 'the representation is the problem.'" B0 → B1 changes the features *and* the classifier (RF/XGB → logistic regression). B1 → M changes joint modelling, attention pooling, non-linearity, multitask heads, the auxiliary presence and location supervision, and the 3-seed ensemble (B0 and B1 use `seed: 0`). The comparison separates "AST + a linear probe" from "AST + this particular network". That is narrower than the claim. The protocol's "Only one factor changes per ablation" is true for M-mean, M-noloc and M-cnn14, but not for the B1 vs M step that H1 depends on.
- [O, overclaim] method_plan §6 table: "Student ownership: high (small, explainable code)" and "Validity: high with the nested protocol". The AI wrote all of the code in about one day (see `ai_log.md`), so ownership is something the student has yet to earn, not a property of the code. A judge reading this table will treat it as self-scoring. Validity has not been demonstrated, only designed for.
- [O, overclaim] student_guide §7: "How do you know there's no leakage? → `code/tests/test_leakage.py`". Tests lower the risk but cannot prove there is none. The honest answer is "tests for the specific leaks I could think of, three reviews, and a negative control". The negative-control part is not true yet.
- [O, overclaim] D17 heading "verified bit-exact". The evidence is a difference of exactly 0.0 on three inputs against the authors' implementation. "Matches the reference implementation exactly on three test inputs" is what was shown.
- [V, overclaim] D20: "left AST unchanged" (A8).
- [O, underclaim] The REPORT does not mention two good practices that were genuinely done: the bitwise CNN14 check, and keeping low-pitch detector failures as `xfail` instead of tuning them away. It also omits the out-of-project write incident (D19), which a judge will value seeing disclosed in the main report.
- [O] student_guide §4: "It is **frozen**: never trained on CirCor, so it cannot memorise CirCor labels." That is true of the encoder, but the trainable head *can* overfit 568 children, and judges may hear this as "no overfitting". Add the second half of the sentence.

---

## C. Scientific design weaknesses that remain

### C1. No single pre-registered primary endpoint, and many comparisons [V for the counts, O for the remedy]
- 14 arms × 5 attribute tasks = 70 pooled-UMS numbers before counting presence, location (H2), the secondary 942-patient cohort, the meanprob sensitivity rule, per-seed results and the grade-spread strata.
- `run_compare` reports a p-value (`p_two_sided_approx_bootstrap_sign`) for every paired difference.
- No multiplicity rule exists anywhere in the docs. With about 60 or more paired tests at α = 0.05, a few "significant" differences are expected by chance alone.

What to change (the student must choose; these are options, not a plan):
1. Declare **one** primary endpoint and comparison before FULL mode. One example is "M (ensemble) − B0-cw, mean UMS over the four non-grading attribute tasks, paired child bootstrap, 95% CI". Grading is a weak primary because of the spread confound (C4).
2. Classify every arm as **confirmatory** (the primary plus at most the five per-task H1 contrasts, Holm-corrected), **explanatory** (B1 and the ablations) or **robustness** (audio, auto, heard, cnn14, the secondary cohort). Report CIs only for the latter two groups, with no p-values and no "wins".
3. Keep the protocol's existing "beat both B0 and B0-cw" rule. As an intersection–union test it is conservative, which is good, but write down exactly what "beat" means (for example, the lower 95% bound of the paired difference > 0, or > −δ for non-inferiority).

### C2. "As well as" is untestable without a margin, and the power numbers address the wrong quantity [V]
- `precision_analysis_label_counts_only.csv` gives single-model CI half-widths (4.7–8.5 points). H1 is a *paired difference*.
- method_plan asserts: "Differences of 1–3 UMS points should be expected to be inconclusive". That is a guess, not a computation; no paired simulation exists.
- What to change: extend `precision_analysis` to simulate two correlated classifiers (for example, agreement of 70–90% on each patient) and report the minimum detectable paired difference per task. Then pick a non-inferiority margin δ that is smaller than that. If the minimum detectable difference is about 8 points, say before the experiment that H1 can only detect large effects.
- The same applies to H2: location accuracy on n = 120 has a 95% CI of roughly ±9 points, and the per-fold majority baseline is near 40%. Compute the detectable difference for paired location accuracy (a McNemar-style test).

### C3. "Characterize" mostly measures "detect" in Formulation A [V counts, O on implications]
- In every Formulation-A task, 465 of about 584 patients are Normal, and Normal is one of 3–4 classes in UMS. A model that detects murmurs well but guesses the subtype poorly still scores reasonably: for grading, perfect Normal recall alone contributes 33 points.
- The literature report itself says Formulation B "isolates characterization from detection".
- The protocol reports Formulation-B metrics only for M-B, never for B0, B0-cw, B1 or M.
- What to change: for **every** arm, add a declared secondary metric, "murmur-class UMS among true-Present patients" (n ≈ 118–119), computed from the existing Formulation-A predictions. Count a "Normal" prediction as an error, or report it as a separate miss rate. This is what lets the student say anything about *characterization*. The CIs will be wide, and the student should say so.

### C4. The grade-vs-spread confound has a plan for measuring it but not for interpreting it [V counts, O remedy]
- The declared stratified analysis is good. However, the only stratum where loudness can be separated from spread is "heard at all 4 spots": 25 Soft vs 46 Loud. Its Soft recall will carry a CI of roughly ±18 points.
- method_plan §5 still lists grading **first** in the priority order.
- What to change:
  1. State in advance that no grading result will be interpreted as loudness estimation unless Soft-vs-Loud performance *within the all-four stratum* clearly beats chance.
  2. Add the oracle spread-rule UMS (about 88.6, see B1) to the data card as the reference.
  3. Consider a *model-based* spread control: for each spot, predict murmur heard / not heard (the training targets B0-heard already uses), count the predicted spots, then apply "Loud iff 4". If this audio-only spread rule matches M on grading, the grading head adds nothing beyond spread.
  4. Move grading out of the primary endpoint.

### C5. The hypotheses are comparisons, not hypotheses [O]
REPORT §2 lists "H1: model M vs late-fusion baselines…". This states what is compared, not what is predicted. Judges expect a direction and a falsification condition, for example "M's paired difference vs B0-cw is ≥ −δ" (non-inferiority) or "> 0" (superiority). H3 ("improves the rare attribute classes") names no metric, no classes and no comparator run. Which classes count as rare: Mid, Decrescendo, Diamond, High, AV? Measured by recall or by UMS? Against M or against M-B? The student has to write these (ISEF requires the research plan in their own words), but the protocol needs them filled in before FULL mode.

### C6. Unequal treatment within H1 [V for the configs, O for the size of the effect]
- M is a 3-seed probability-averaged ensemble with auxiliary presence and location supervision and z-scored inputs. B0, B0-cw and B1 use `seed: 0`.
- RF is itself an ensemble, so the gap is smaller than it looks, but a judge may still say "your model won because it was an ensemble". Cheap fixes: report the single-seed M (the per-seed predictions are already saved) next to the ensemble, or give B1 a 3-seed bagged probe.
- Hyperparameter search is also unequal. B0 gets an inner-CV grid (model × n_mfcc). M has a fixed LR and architecture, with only epochs selected. That favours B0, which is fine (conservative) but worth stating.

### C7. Single fixed outer partition [V, O]
- The protocol uses one 5-fold split (seed 76, chosen so every class appears in every test fold).
- The literature report recommended "child-grouped repeated CV".
- With classes of 9–14 patients, the result can depend on the partition. If CPU time allows, repeat the headline comparison (only B0-cw vs M) on 2–4 more outer partitions, and report the spread across partitions as sensitivity.

### C8. No calibration, despite a probability-based report [V, O]
- The literature report recommends temperature scaling ("a characterization tool that reports 'harsh, 0.55' needs calibrated confidence"). The protocol lists "temperature" only among things that would be fitted on training folds; no calibration metric is declared.
- The structured report thresholds presence at 0.5 on a model trained with **class-weighted** cross-entropy, which shifts probabilities toward the rare classes. That fixed threshold is therefore not neutral.
- Add a reliability diagram and Brier score (or ECE) for presence and for the most-audible location as a declared secondary analysis. If the student keeps the "report" framing, also add a temperature fitted in the inner folds.

### C9. No external or pseudo-external validation [V, O]
- REPORT §8 lists "Public cohort only; no external validation". There is no public dataset with these attribute labels, so this limitation is real.
- A cheap partial check exists in the data: **leave-one-campaign-out**. Train on CC2015 children and test on CC2014 children (the two campaigns differ: mean duration 28.7 s vs 19.1 s), keeping the 140 repeat records grouped (drop them from the test campaign).
- This tests robustness to an acquisition shift. Declare it as exploratory.

### C10. Does the design answer the research question? [O]
- Partly. H1 as written can show that M is or is not *different* from late fusion in Formulation A. Without C1–C3 it cannot show "as well as", and it cannot say anything specific about characterization rather than detection.
- H2 is answerable but underpowered for the rare locations (AV n = 9, MV n = 14). Report it mainly as overall accuracy with a paired comparison against majority, and per-site confusion without per-site significance claims.
- H3 is not yet specified enough to be answerable (C5).
- Things a sceptical CinC reviewer would also want:
  - a label-noise statement: one annotator, so the ceiling is unknown;
  - the number of children in each test fold per rare class (`fold_class_counts.csv` exists; cite it);
  - a decision rule for what happens if the positive control is borderline. Synthetic B0 shape was 0.57 and timing 0.69 against chance levels of 0.25 and 0.25, with no numeric pass criterion. "Clearly beat chance" should become, for example, "lower 95% CI bound above 1/k".

---

## D. Clarity for the student

1. **Too many documents with overlapping content.** README, REPORT, method_plan, evaluation_protocol, student_guide, decisions, next_actions and progress_log all restate the cohort, the hypotheses and the arms. Each restatement drifts (A1–A9). Proposal [O]:
   - The **protocol** is the single source for hypotheses, arms and metrics.
   - **REPORT** links to it instead of restating H1–H3.
   - **method_plan** keeps only the reasoning: novelty, why these methods, what was rejected.
   - **cinc_readiness** is premature; shrink it to about 5 lines or move it to an appendix folder.
2. **Jargon with no glossary.** Terms used without definition in the student-facing docs: UMS, OOF, Formulation A/B, B→A, max-severity fusion, masked gated attention, inverse-frequency weights, intersection–union, xfail, stratified child bootstrap, `group_id`, MIL, LayerNorm. Add a one-screen glossary to `student_guide.md`, one plain sentence per term.
3. **REPORT.md is unreadable in places.** Example (§5): "**B0:** k-means S1-aligned 3 s segment, 20–750 Hz filter, 25/10 ms MFCC × 300 frames, RF/XGB, max-severity fusion." A student cannot defend a sentence they can't say aloud. Either keep REPORT at the level of "what was done and what is true" and point to the guide for the mechanics, or expand each step to one plain clause.
4. **Fourteen arms with code-style names.** Add one column to the protocol's arms table: "The question this arm answers", for example "B0-auto: does the baseline still work without expert heart-sound marks?" Group the arms under H1 / H2 / H3 / robustness. The student should be able to recite why each arm exists in one sentence. If they can't, the arm is a candidate to cut.
5. **The AI's first-person voice inside the student's repo.** In decisions.md: "My first synthetic runs wrote to…"; "since tuning a detector to my own synthetic generator would be circular". In D9: "The assistant will not accept a licence agreement for the student". A judge will ask "who is 'my'?". Rewrite these as "The AI's …". The underlying point, AI authorship, is fine and honest; the pronoun is confusing.
6. **Times of day everywhere** ("~03:20", "03:29", "15:50", "12:35"). They matter in `decisions.md` and `compliance_review.md`, where they show what was declared before results existed. Elsewhere they are noise, and they draw attention to the fact that the whole pipeline was built in one day. Keep them in decisions.md only.
7. **Self-rated ranking table** (method_plan §6). Cut it, or replace it with the three rejected alternatives and one sentence on each. Self-assigned "high" scores invite attack (B2).
8. **student_guide §6 "A 2-point 'win' is not a win."** Catchy but wrong in general. A paired difference of 2 points *can* be significant, because shared patients cancel. Rephrase so it does not conflict with the paired-bootstrap explanation two lines earlier, for example "a 2-point gap between two single-model CIs proves nothing on its own; only the paired difference counts."
9. **Missing guide sections the student will be asked about:** the synthetic positive and negative controls (what they prove and what they cannot), why the auto-S1 detector fails on low-pitched murmurs and why that biases the auto arms by label, why CNN14 needed z-scoring, and the grade-spread table. These should be explanations of the code and the data, not conclusions. The student should then rehearse answering in their own words.
10. **Ownership risk (not a doc fix).** `ai_log.md` honestly says that every source file was AI-generated. Judges at the ISEF level will probe this. The best defence is the student re-deriving a few core pieces by hand and logging that they did: the UMS function, the child-grouped bootstrap, the grade-spread table, and one fold's class counts. That is the student's work to do; nothing here should be written for them.

---

## E. Prioritised refinements (at most 12)

| # | File(s) | Change | Why |
|---|---|---|---|
| 1 | `docs/evaluation_protocol.md` | Add a "Primary endpoint" section before FULL mode: one comparison (e.g. M-ensemble vs B0-cw), one metric (e.g. mean UMS over the non-grading tasks), one test (paired child bootstrap CI), the decision rule ("beat" = lower bound > 0, or > −δ), and Holm correction for the per-task H1 contrasts. The student chooses and writes it. | There is currently no primary endpoint, about 70 comparisons with p-values, and no multiplicity rule (C1). |
| 2 | `docs/evaluation_protocol.md` | Add a "Role" column to the arms table (confirmatory / explanatory / robustness) and a "question this arm answers" column. Timestamp the work-block-2 additions. Report only CIs, no p-values, for non-confirmatory arms. | Garden-of-forking-paths risk; the heading is stale (A4, C1, D4). |
| 3 | `REPORT.md`, `docs/method_plan.md`, `docs/evaluation_protocol.md` | Make H1 one sentence with one criterion everywhere: "as well as" / "matches or beats" / "beat both" → a stated non-inferiority or superiority rule. Give H3 a named metric, classes and comparator. | Three inconsistent success criteria; H3 is unanswerable as written (A2, C5). |
| 4 | `code/src/hm/eval/precision_analysis.py` → `results/tables/` and `method_plan.md` §7 | Add a paired-difference simulation (minimum detectable difference per task) and the location-accuracy CI for n = 120. Replace the asserted "1–3 points inconclusive" with the computed number. | The current table answers a single-model question, but H1 and H2 are paired (C2). |
| 5 | `docs/evaluation_protocol.md` (+ `run_compare`) | Declare "murmur-class UMS among true-Present patients" for **every** arm, computed from the Formulation-A predictions. | Formulation-A UMS is dominated by detection; without this, "characterize" is not tested (C3). |
| 6 | `docs/data_card.md`, `docs/evaluation_protocol.md`, `docs/method_plan.md` §5 | Correct "almost entirely determined" to the 46/46 vs 46/71 asymmetry. Add the oracle spread-rule grading UMS (≈ 88.6) as a reference. Pre-state that grading is not interpreted as loudness unless the within-all-four stratum beats chance. Move grading out of first priority and out of the primary endpoint. Optionally add the model-based spread control. | This is the strongest data finding, and the current plan measures it but does not bind the interpretation (A4, B1, C4). |
| 7 | `code/scripts/synthetic_e2e.sh`, `docs/evaluation_protocol.md`, `docs/next_actions.md` §0b | Finish the post-D20 positive run and the never-run negative control. Write numeric pass criteria first (positive: lower CI > 1/k for every arm and task; negative: CI covers chance). Explain the `m_hier_B` null summary. | The protocol's own gate is unmet: the `neg-*` log is 0 bytes and log 2 stops after one arm (A7). |
| 8 | `REPORT.md`, `README.md` | Refresh: 64 tests, 3 reviews, 14 arms, auto-S1 / CNN14 / synthetic controls / z-score, the D19 incident, §8 limitation wording, §10 synthetic step, session timeline. Replace "pipeline is ready" with what is outstanding. Change README's present-tense capability claim to "is designed to". Soften "inconsistent with its own table" to "does not equal the mean of its reported recalls". | Stale or overclaimed headline document (A1, B1, B2). |
| 9 | `docs/method_plan.md` | Delete the stale M2D sentences (§4 "Its licence … fall back to AST"; §5.2 "Extract M2D (or AST)"). Add the z-score to M's description and fix the parameter count for CNN14. Say "no grade without a murmur" is enforced only post hoc. Narrow the "separates joint training from representation" claim to what B1 vs M actually varies. Delete or rewrite the §6 self-rating table. | Contradictions and claims a judge can attack (A3, B2, D7). |
| 10 | `docs/decisions.md` | Correct D20's "left AST unchanged" (timing +9, quality +9 on the same synthetic workspace). Mark D15 as superseded by D17. Move the D14 numbering note to the top. Change the AI's "my" to "the AI's". | The audit trail must be accurate; there is a pronoun ownership confusion (A8, A9, D5). |
| 11 | `docs/student_guide.md` | Add the glossary, plus sections on the synthetic controls, the auto-S1 pitch bias, the CNN14 z-score, and grade-spread. Fix "a 2-point win is not a win" and the "how do you know there's no leakage" row. Add "the head can still overfit" to the frozen-encoder sentence. | This is the student's interview prep, and it currently stops at work block 1 (A5, B2, D2, D8, D9). |
| 12 | `docs/ai_log.md`, `docs/progress_log.md`, `docs/next_actions.md`, `docs/cinc_readiness.md`, literature report | Housekeeping: decisions D1–D20 and the main AI decisions D16–D20 in ai_log; progress-log entries for 12:02–16:00 (review 3, D19, D20); tick the CNN14 item; list the CNN14 and auto-S1 caches in FULL step (a); rename "review 2 of results" to "results review"; "PHANet" → "PAHNet"; flag the superseded literature-report sections (location-open, M2D-first) inline; reconcile 79.40 vs 80.00. Optional, as a declared exploratory analysis: calibration (reliability/Brier) and leave-one-campaign-out (C8, C9). | Form 2A accuracy and cross-document drift (A6, A9). |
