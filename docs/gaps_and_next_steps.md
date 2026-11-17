# What is missing — gaps vs next steps

Started 2026-11-17 ~16:50 EST. Updated as research and real results arrive. "Gap" = something the project currently cannot claim or check. "Next step" = planned work.

## Gaps (things the project cannot yet support)
| # | Gap | Why it matters | Status / plan |
|---|---|---|---|
| G1 | **No real-data results yet** | No scientific outcome until the primary endpoint is measured | FULL run in progress (`experiments/_full/`; code frozen at `b75d398a94b8b265`) |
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
Full detail: `docs/literature/reports/Murmur characterization gaps refresh.md`.
- **G4 is permanent:** no public dataset other than CirCor has murmur *attribute* labels. BMD-HS and HLS-CMDS allow exploratory face-validity checks only.
- **Novelty now rests on the combination only.** Attention pooling for one attribute (Wu 2024, with oracle location selection), detection→grading gating (ST-CAG, Oct 2026), task masking (Zhang 2026) and site readout (PAHNet) are all published separately.
- **New candidate original finding:** the grade-vs-spread table (46/46, 46/71, reference rule 0.886) has not been published.
- **Declared before results (D24–D25):** unfiltered-encoder arm, S1-phase pooling arm, gated Holm family, stratum test for grading, Holm-plus-replication negative-control rule, Wilson intervals, 3×5 repeated-partition check, calibration for presence and location, TRIPOD+AI.
- **Still open:** paired MDD numbers (simulation running), benchmark against the pyPCG LR-HSMM segmenter, re-running the citation search before any submission.
