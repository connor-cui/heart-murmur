# Research session report — 2026-11-17

## Outcome first
- **No model performance results exist yet, by design.** The session ran in **preparation mode**: nothing in the project shows that ISEF Forms 1, 1A, the research plan and 1B are signed, and ISEF says forms are "filled out and signed before any research takes place." Code was smoke-tested on ≤ 20 real patients, and no metric was computed. Whether that smoke training counts as starting experimentation is a question for the student and the SRC (`docs/compliance_review.md`, disclosure section).
- **The paper's 735-patient cohort cannot be reproduced from public data.** Its companion paper (arXiv 2608.21499, checked) takes the 735 "From the total of 1,568 patients in the dataset", which includes non-public Challenge patients. Public CirCor v1.0.3 has 942 records and **598 four-spot patients** (568 distinct children). The published UMS values are context only.
- **One headline number in the paper is inconsistent with its own table.** Grading recalls 99.84/90/90 average 93.28, but the reported UMS is 93.81 (Table 8, checked).
- **Grade is largely a proxy for murmur spread in this cohort.** All 46 four-spot grade I/VI murmurs were heard at fewer than four spots, and all 46 III/VI at all four (`results/tables/data_audit_summary.json`). Any "grading" model may partly learn *how many spots carry the murmur*. Grading results, the paper's included, must be read this way.
- **The novelty claim was narrowed twice by checked sources.**
  - Five-attribute four-spot prediction exists (Nogueira et al.).
  - Most-audible-site readout from a site branch exists for presence detection (PAHNet, MICCAI 2026).
  - Still apparently open: spot attention and a *supervised* location head inside an attribute model; location head vs attention readout vs simple baselines; a presence → attribute hierarchy; frozen encoders for attributes; a reproducible public-data benchmark.
- **A leakage-tested pipeline is ready** for when the forms are signed: 41 passing tests, two independent reviews (no leakage found in the second; all correctness and leakage findings fixed), and eight configured experimental arms.

## 1. Research question
Can one multi-spot, multi-task model over frozen audio embeddings characterize systolic murmurs as well as task-specific late-fusion classifiers, on identical public-data children and folds?

## 2. Hypotheses (pre-declared in `docs/method_plan.md` and `docs/evaluation_protocol.md`)
- **H1:** model M vs late-fusion baselines B0 (paper rule) and B0-cw (class-weighted), by paired child-level bootstrap. B1 (the same embeddings with per-spot probes) separates representation from joint modelling.
- **H2:** location head vs attention readout vs training-fold majority vs an RMS-energy baseline.
- **H3:** presence → attribute hierarchy (B→A) vs flat prediction.

## 3. Work completed (start 02:36:46 EST; times from `date`)
| Stage | Status | Evidence |
|---|---|---|
| 0 Environment | done | Python 3.12, torch 2.15 CPU; no CUDA GPU (`docs/progress_log.md`) |
| Compliance | prep mode | `docs/compliance_review.md` |
| 1 Literature | done (6 research subagents + 1 report writer) | `docs/literature/` |
| 2 Data audit | done | 10,434/10,434 files SHA256-verified; `docs/data_card.md` |
| 3 Splits, features, tests | done | `data/splits/`, `src/hm/features/`, `tests/` |
| 4–6 Baselines, model, evaluation | code + ≤ 20-patient smoke tests | `src/hm/`, `configs/`, `experiments/*_prep-smoke` |
| Reviews | 2 independent reviews + responses | `docs/review/` |

## 4. Data and cohort (from files)
Four-spot cohort, Formulation A (Normal + paper classes):

| Task | n | Classes |
|---|---|---|
| Grading | 584 | 465 Normal / 73 Soft / 46 Loud |
| Timing | 583 | 465 Normal / 41 Early / 12 Mid / 65 Holo |
| Shape | 583 | 465 Normal / 24 Decrescendo / 22 Diamond / 72 Plateau |
| Pitch | 584 | 465 Normal / 55 Low / 33 Medium / 31 High |
| Quality | 583 | 465 Normal / 53 Blowing / 65 Harsh |

- Unknown-murmur, unlabeled and unmodelled-class patients are excluded, never relabelled Normal.
- 140 records are repeat children, and the folds group them.
- 49 of 120 four-spot murmurs were not heard at every spot, so the paper's practice of copying the patient label to every recording mislabels recordings. Variant B0-heard tests this.

## 5. Methods implemented (none scored)
- **B0:** k-means S1-aligned 3 s segment, 20–750 Hz filter, 25/10 ms MFCC × 300 frames, RF/XGB, max-severity fusion. Model and n_mfcc are chosen in inner folds; the paper appears to choose them on its reported folds.
- **M:** frozen AST (BSD-3) embeddings of 10.24 s chunks → masked gated attention over spots → presence, five attribute heads and a location head. Class-weighted masked losses, inner early stopping then a refit, and a 3-seed ensemble.
- **M2D was rejected:** its licence is an NTT evaluation-only agreement.
- **Variants:** audio-only (`alignment: none`) arms quantify dependence on expert segmentation.

## 6. Uncertainty planning (label counts only)
- One rarest-class patient moves UMS by 0.6–2.1 points.
- For a hypothetical recall of 0.6–0.8, the child-level 95% CI half-width is about 4.7–8.5 points (`results/tables/precision_analysis_label_counts_only.csv`).
- Differences of a few points will be inconclusive. Claims must rest on paired differences.

## 7. Failures and corrections
- **Review 1** found a runner crash and an inner CV that mixed outer folds, plus fairness gaps: only M was class-weighted, the single-task ablation was still multitask, and the bootstrap unit was records. All fixed.
- **Review 2** found:
  - the H3 comparison could not run;
  - a mis-specified majority baseline;
  - cache non-reuse;
  - the missing B1 baseline;
  - several wrong document numbers.
  All fixed (`docs/review/review_2_response.md`).
- **The first AST design was too slow** (3 s windows padded to 10.24 s), so it was redesigned as chunks.
- **The literature report's "location target is open" claim was wrong**; it was corrected after reading PAHNet.
- **An encoding bug in a patch script** truncated one document. It was restored from git and every file was re-verified as UTF-8.

## 8. Limitations
- Single annotator.
- Grade ≈ spread confound.
- Annotation-assisted S1 alignment, except in the audio-only arms.
- Public cohort only; no external validation.
- AST expects 16 kHz audio, so the band above 2 kHz is empty after upsampling.
- CPU only.
- Very small rare classes (Mid timing n = 12; AV location n = 9).

## 9. Three highest-value next experiments (FULL mode, after the forms)
1. H1: B0, B0-cw and B1 vs M on all five tasks.
2. H2: location head vs attention vs majority vs energy.
3. Grade-confound control: grading performance stratified by the number of spots where the murmur was heard, plus the audio-only arms.

## 10. Reproduction
```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/Scripts/python.exe -r requirements.txt
PYTHONPATH=src .venv/Scripts/python.exe -m hm.data.download
PYTHONPATH=src .venv/Scripts/python.exe -m hm.data.build_tables
PYTHONPATH=src .venv/Scripts/python.exe -m hm.data.make_patients
PYTHONPATH=src .venv/Scripts/python.exe -m hm.data.splits
PYTHONPATH=src .venv/Scripts/python.exe -m hm.data.audit_report
PYTHONPATH=src .venv/Scripts/python.exe -m hm.eval.precision_analysis
.venv/Scripts/python.exe -m pytest -q tests
bash scripts/smoke_all.sh
```
- FULL-mode commands: `docs/next_actions.md`.
- CinC 2027 (Auckland, September 2027; deadline not announced): `docs/cinc_readiness.md`. Not ready to submit.
- AI assistance: `docs/ai_log.md`. The research plan, abstract, poster and conclusions must be the student's own.
