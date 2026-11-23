# What is missing — gaps vs next steps

Started 2026-11-17 ~16:50 EST. Updated as research and real results arrive. "Gap" = something the project currently cannot claim or check. "Next step" = planned work.

## Gaps (things the project cannot yet support)
| # | Gap | Why it matters | Status / plan |
|---|---|---|---|
| G1 | **No real-data results yet** | No scientific outcome until the primary endpoint is measured | FULL run in progress (`results/run_logs/full_run/`; code frozen at `b75d398a94b8b265`) |
| G2 | **Training variability not measured** | Child bootstrap covers one set of out-of-fold predictions, not re-training; a model can win on one CV split and lose on another | Methodology strand researching repeated CV (e.g. 3×5) |
| G3 | **Negative control rests on 2 seeds** | Seed 0 had two strong p-values that did not replicate in seed 1 (D22); this is reassuring but thin | Run 3+ more null seeds after the real run |
| G4 | **No external validation** | All numbers come from one dataset, one annotator and one country | Literature strand searching for public datasets with attribute labels |
| G5 | **Automatic S1 detector unvalidated on real data**, and known to fail on loud low-pitched murmurs | The "fully automatic" arms may be biased against one pitch class | `run_segmentation_check` is in the FULL run; a reference-method benchmark is being researched |
| G6 | **No calibration / confidence reporting** | A structured report should say how sure it is | Methodology strand; candidate: ECE + reliability plots, temperature fitted on inner folds |
| G7 | **Grade ≈ murmur spread confound** | Grading results may reflect how many spots carry the murmur, not loudness (reference rule 0.886) | Declared analysis (`protocol` §7) runs in `run_compare` |
| G8 | **Primary endpoint not signed off by the student** | Pre-registration only counts if the owner commits to it before results | Student decision (`evaluation_protocol.md` §1) |
| G9 | **Single-annotator labels; pitch has no operational definition** | Some of the ceiling is label noise, not model error | Report as a limitation; no fix possible with this data |

## Next steps (planned work)
1. Finish the FULL run → `run_compare` (primary endpoint, Holm family, grade-vs-spread, seed SD, meanprob sensitivity) → `run_location_analysis` → error analysis.
2. Independent review of the real results and claims (fresh subagent, given outputs only).
3. Refresh REPORT.md / README with real results (honest framing; synthetic numbers never mixed in).
4. More negative-control seeds (G3) and the declared synthetic gate report.
5. Apply the research-refresh recommendations (repeated CV? calibration? segmentation benchmark?) as **declared, pre-results** changes or as clearly labelled post-hoc analyses.
6. User housekeeping: delete `D:\d` (synthetic files only; see `next_actions.md`).

## Update after the research refresh (2026-11-17, evening)
Full detail: `agents/literature/reports/Murmur characterization gaps refresh.md`.
- **G4 is permanent:** no public dataset other than CirCor has murmur *attribute* labels. BMD-HS and HLS-CMDS allow exploratory face-validity checks only.
- **Novelty now rests on the combination only.** Attention pooling for one attribute (Wu 2024, with oracle location selection), detection→grading gating (ST-CAG, Oct 2026), task masking (Zhang 2026) and site readout (PAHNet) are all published separately.
- **New candidate original finding:** the grade-vs-spread table (46/46, 46/71, reference rule 0.886) has not been published.
- **Declared before results (D24–D25):** unfiltered-encoder arm, S1-phase pooling arm, gated Holm family, stratum test for grading, Holm-plus-replication negative-control rule, Wilson intervals, 3×5 repeated-partition check, calibration for presence and location, TRIPOD+AI.
- **Still open:** paired MDD numbers (simulation running), benchmark against the pyPCG LR-HSMM segmenter, re-running the citation search before any submission.

## Update after the real-data run (2026-11-18)
Full numbers: `REPORT.md`.
- **G1 closed:** the primary endpoint is measured, M − B0-cw = +0.134 [+0.092, +0.180]. M − B1 = +0.064 [+0.012, +0.114], so the gain splits roughly half representation, half joint model.
- **G2 still open, and now matters most:** the M − B1 lower bound (+0.012) is small enough that partition and seed variability could move it. Run the declared 3×5 repeated-partition check for M vs B0-cw, and extend it to M vs B1.
- **G5 partly answered:** the automatic S1 detector matches expert marks at F1 0.59 (median 0.70 per recording), yet M loses almost nothing without expert alignment (0.590 → 0.589 auto, 0.576 none). A per-pitch breakdown of the detector is still to do.
- **G7 tested** (D25 rule 3): M's grading tracks loudness within the all-four-spots stratum (0.767 [0.660, 0.869] > 0.5); B0-cw's does not.
- **New G10: M-CNN14 is weak, 0.357**, from encoder–input mismatch (D27). The declared M-unfiltered arm (D24) is the direct test.
- **G8 still open:** the student has not signed off the primary endpoint or δ, and results are now visible. Any change to them would be post-hoc and must be labelled so.

### Next steps, in order
1. Student: read `REPORT.md`, sign off or annotate the endpoint (G8), and delete `D:\d`.
2. Repeated-partition check (G2): two extra fold seeds by the label-count rule, M, B1 and B0-cw only. That is about 3 × (2 h B0-cw + 10 min M + 3 min B1) of CPU; the embeddings are reused.
3. M-unfiltered for AST and CNN14 (D24). This needs one new AST extraction (about 5 h) and one CNN14 extraction (about 20 min).
4. Calibration (presence, location), Wilson intervals, more null seeds, the TRIPOD+AI checklist.
5. Small code fixes from review 4: stamp the commit at run start, and document that M's trunk trains on Unknown and ineligible patients.

## Update 2026-11-18 evening
- **G2 answered for partitions:** all three primary verdicts held on two extra partitions (D28; `REPORT.md` §3). Still open: per-seed paired CIs for M, and external validation (G4, permanent).
- Next steps are now items 3–5 of the list above (M-unfiltered, calibration, review-4 code fixes), plus the student's sign-off.

## Update 2026-11-19 — methodology changes tested
- Methodology review: `agents/literature/reports/Murmur methodology overhaul options.md`.
- **Change 1, cycle-synchronous front end (D29):** positive in all three partitions (+0.023 / +0.047 / +0.024), not significant; shape gains most. Not adopted.
- **Change 2, audibility supervision (D30):** no effect. Not adopted.
- **Change 3, from-scratch 4 kHz CNN (D31):** no gain (−0.001 / −0.008 / −0.024); alone it is close to frozen AST (0.564 vs 0.590). Not adopted.
- **Main limit now is statistical power, not modelling.** Gains of 0.02–0.05 are below the detectable range (≈ 0.04–0.06) with 598 patients and tiny rare classes. More data, which no public source provides with attribute labels, would help more than further model changes.
- **Clinical outcome (D32):** predicting CirCor's Outcome from sound does not beat "murmur heard → abnormal" (≈ 0.64). 185 of 465 no-murmur children are Abnormal and are mostly missed. Sound-based triage, as built here, cannot replace an echocardiogram; non-audio data (age, symptoms, examination) would be needed to go further.
