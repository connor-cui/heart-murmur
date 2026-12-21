# AI assistance log (for ISEF Form 2A and research-plan acknowledgements)

**Tool:** Claude Code (Anthropic), model Claude Opus 5.5, run unattended in a session that began 2026-11-17 02:36 EST. The full session prompt the student gave is in `docs/run_prompt.md`; an expanded version of the same brief was pasted into the chat.

ISEF rules, from the subagent's reading summarised in `docs/compliance_review.md` (the student should confirm them): AI-generated code must be cited with which parts were AI-generated and a prompt log. The research plan, abstract and poster must be written by the student, as must the conclusions. **None of those were drafted here.**

## Files written by the AI (all AI-generated unless noted)
| File | What it is |
|---|---|
| `code/src/hm/utils.py` | paths, seeds, hashing |
| `code/src/hm/data/build_tables.py` | builds patients_raw.csv / recordings.csv from raw files, wav/tsv audit |
| `code/src/hm/data/labels.py` | task label maps, two formulations, eligibility |
| `code/src/hm/data/make_patients.py` | patients.csv, child grouping (Additional ID), label audit |
| `code/src/hm/data/splits.py` | grouped stratified outer/inner folds |
| `code/src/hm/data/audit_report.py` | descriptive dataset tables |
| `code/src/hm/features/audio.py` | filtering, S1-aligned windows, k-means segment selection |
| `code/src/hm/features/mfcc.py` | MFCC matrices with hash-keyed cache |
| `code/src/hm/features/embeddings.py` | frozen AST embeddings with hash-keyed cache |
| `code/src/hm/models/late_fusion.py` | baseline B0 and variants |
| `code/src/hm/models/multispot.py` | proposed unified multi-spot network and losses |
| `code/src/hm/run_late_fusion.py`, `code/src/hm/run_multispot.py`, `code/src/hm/run_location_analysis.py` | experiment runners with the prep-mode guard |
| `code/src/hm/eval/metrics.py`, `report.py`, `location_baselines.py`, `structured_report.py` | metrics, bootstrap, comparisons, report rules |
| `code/tests/*.py` | unit, leakage, comparison and report tests |
| `code/src/hm/run_compare.py`, `code/src/hm/eval/precision_analysis.py`, `code/src/hm/data/download.py`, `code/src/hm/data/audit_report.py` | comparison tables and figures, label-count planning aid, verified downloader, audit tables |
| `code/configs/b1_ast_probe.yaml`, `code/configs/*audio_only.yaml` | B1 representation control, audio-only arms |
| `code/src/hm/data/synthetic.py`, `code/src/hm/features/segmentation.py`, `code/src/hm/features/panns_cnn14.py`, `code/src/hm/run_segmentation_check.py`, `code/scripts/synthetic_e2e.sh`, `code/configs/*auto_s1.yaml`, `code/configs/m_cnn14_8k.yaml`, `code/tests/test_synthetic.py`, `code/tests/test_segmentation.py`, `code/tests/test_panns_cnn14.py`, `code/tests/test_workspace_guards.py`, `code/tests/fixtures/cnn14_8k_reference.npz` | Work block 2: synthetic positive/negative controls, automatic S1 detector, second encoder (CNN14 architecture re-implemented from the PANNs paper/code, MIT licence; fixture produced by the authors' code) |
| `agents/reviews/independent_review_3.md`, `agents/reviews/review_3_response.md` | third independent review and response |
| `agents/reviews/review_1_response.md`, `agents/reviews/review_2_response.md`, `docs/cinc_readiness.md`, `docs/student_guide.md`, `agents/literature/bibliography.md` | review responses, CinC checklist, pipeline guide, bibliography |
| `code/configs/*.yaml`, `code/scripts/smoke_all.sh` | experiment configs and the smoke-test script |
| `docs/progress_log.md`, `decisions.md`, `next_actions.md`, `compliance_review.md`, `data_card.md`, `method_plan.md`, `evaluation_protocol.md`, `review/review_1_response.md`, `ai_log.md`, `REPORT.md`, README update | documentation |
| `agents/literature/research_notes/**`, `agents/literature/reports/*.md` | literature notes and synthesis, written by research subagents |
| `agents/reviews/independent_review_1.md`, `independent_review_2.md` | independent reviews, written by reviewer subagents |

Pre-existing files written by the student (or earlier), not modified: `code/src/download_data.py`, `code/src/check_data.py`, `requirements.txt` (later extended), `docs/run_prompt.md`. The README was updated by the AI; the student's original text is kept in git history (commit e8896a2).

## Sources researched by AI subagents
- The Nogueira et al. paper (arXiv 2611.03654) and its companion (arXiv 2608.21499)
- Novelty search, PhysioNet 2022 Challenge
- Pretrained encoders
- CirCor documentation
- ISEF 2027 rules, CinC 2027

The notes list every URL. The coordinating session re-checked these claims directly:
- the 1,568-patient sentence (arXiv 2608.21499)
- the Table 8 recall/UMS mismatch (arXiv 2611.03654)
- the ISEF "signed before any research" and public-dataset exemption quotes
- the M2D licence text

## Main decisions made by the AI (student should review and own or change)
D1–D12 in `docs/decisions.md`. The most consequential:
- preparation mode
- public four-spot cohort of 598 instead of 735
- grouping by child
- the declared nominal fusion rule
- inner-fold model selection
- AST instead of M2D (licence)
- the two baseline arms

## Class AI policy (stated by the student, 2026-11-26)
For the CS4320 final project, AI is meant as a coding tool; the student is expected to understand the methods. So the AI writes and runs the code and this log discloses it, and the student must be able to explain and defend every method used. The student's own plan, abstract, poster and conclusions stay in their own words (`docs/student_guide.md`).

## Analyses generated by the model
- Descriptive dataset counts only: `data/processed/label_audit.json` and `results/tables/data_audit_summary.json`.
- *(2026-11-17, preparation phase)* No model performance numbers existed then.
- *(2026-11-17 16:35 to 2026-11-18, FULL run, user-authorised for a class project)* The AI ran every experiment arm, the paired comparisons, the location analysis, the grade-stratum test (`code/analysis/grade_stratum_test.py`) and the CNN14 diagnosis (D27). It wrote `REPORT.md` as a technical record of those outputs. All these numbers were produced by AI-written code run by the AI. The interpretation and conclusions you present must be your own.
- Independent review 4 of the real results was done by an AI subagent (`agents/reviews/independent_review_4_real_results.md`).
- *(2026-11-25 to 26, D36 and D37)* The AI declared, coded and ran the D36 checks (C-ast, C-cycle-auto, learning curve, grid edge) and wrote their results into `REPORT.md` and `docs/course_methods.md`. For D37 it adapted the student's own class code (`ML_Class_26-27/P3.py`: ZMUV, sigmoid, gradient-descent logistic regression, ROC AUC, raw-weight folding) into `code/src/hm/models/own_methods.py`. The changes needed at 3,340 features (multi-class softmax, class weights, step size with momentum, PCA-score speed-up, proximal L1) are listed in D37 (`docs/decisions.md`). The student's original P3 code is unchanged in its own folder. All numbers are again from AI-written code run by the AI; the interpretation you present must be your own.
- *(2026-12-02 to 03, D43)* The AI declared, coded and ran the three D43 fixes (CNN14 with AdaBN, a 5-CNN ensemble, M with the trained heartbeat finder), relaunched the fix A run unchanged after two session-end stops, ran `code/analysis/d43_fixes_readout.py` and `code/analysis/diagnostic_metrics.py`, and wrote the results into `docs/decisions.md`, `docs/progress_log.md` and `REPORT.md`. All numbers are from AI-written code run by the AI; `code/model_c_simple/model_c_simple.py` was not changed. The interpretation you present must be your own.

- *(2026-12-10, D51 Round 3)* The AI declared the three-step chain, made the rep4 split, wrote and ran `code/analysis/overnight/round3/chain.py` on five partitions, and wrote the result into `docs/decisions.md` (all Inconclusive; C-simple stays the named model).

## Human decisions needed
1. Complete and sign Forms 1, 1A, the research plan (in your own words) and 1B with your Adult Sponsor. Record the dates in `compliance_review.md`.
2. Decide whether to accept AST as the encoder, or read M2D's licence with your Adult Sponsor.
3. Decide whether the four-spot public cohort is the right primary cohort for your question.
4. Decide on the CinC 2027 plan once the call for abstracts is published.
5. Write your own research plan, abstract, poster and conclusions.
6. Sign off, or annotate, the primary endpoint and δ in `evaluation_protocol.md`. Results are now visible, so say honestly when you did it.
7. Decide whether to run the follow-ups in `docs/gaps_and_next_steps.md` (repeated partitions, M-unfiltered).

## Prompt log
The full session prompt is in the chat transcript and in `docs/run_prompt.md`. Subagent briefs are summarised in `docs/progress_log.md`. If ISEF needs the full prompt log, export this Claude Code session's transcript.

- *(2026-12-21, DPH 2027 extended abstract)* Claude Code (Claude Opus 5.5), at the student's request:
  - ran three research subagents and a report writer on the DPH 2027 workshop, its public-health framing and its reporting standards;
  - declared and ran D65, a descriptive analysis on saved predictions;
  - recorded the D63 result;
  - wrote `code/analysis/round4/dph_table.py`, `dph_figure.py`, `dph_wordcount.py` and `dph_build.py`;
  - drafted every file in `docs/dph2027/`, including the abstract text and the GenAI disclosure;
  - had two independent subagents audit the numbers and the sources, and applied their fixes.

  The student must rewrite the abstract in their own words and edit the disclosure so it is accurate before submitting. DPH allows GenAI with disclosure but may exclude work "generated solely by AI tools". Nothing was submitted, and no account was created.
