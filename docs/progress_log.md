# Progress log

Resume rule: read this file top to bottom, then `docs/next_actions.md`, then `docs/decisions.md`.
All times are local system time (EST) from `date`.

## Session 1 — 2026-11-17

- **Start: 2026-11-17 02:36:46 EST** (recorded with `date` as the first command of the session).

### Stage 0 — environment and audit (02:36–02:45)
- Existing project inspected: `README.md`, `src/download_data.py`, `src/check_data.py`, `requirements.txt`, `.gitignore`, `docs/run_prompt.md` (an earlier copy of the session brief; contains `MODE = full` but conditions it on Forms 1/1A/1B being signed — see compliance review).
- No git repository existed → `git init` (no remote).
- Disk: D: 277 GB free. GPU: **no NVIDIA GPU** (`nvidia-smi` not found); AMD Radeon 760M integrated graphics only → CPU-only work. 12 logical CPUs, ~58 GB RAM.
- Python: default 3.14.5; created `.venv` on **Python 3.12.10** with `uv` (log: `experiments/_setup/venv_log.txt`). torch 2.15.0+cpu, torchaudio 2.11.1+cpu, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, xgboost 3.4.1, librosa 1.0.1. Imports verified.
- Folder layout created (`docs/literature/...`, `data/{raw,interim,processed,splits}`, `src/hm/...`, `configs`, `experiments`, `results/{tables,figures}`, `tests`).

### Stage 2 (started early, while literature agents run) — data acquisition
- Downloaded official zip (471,283,852 bytes) from PhysioNet → `data/raw/circor-1.0.3.zip`; sha256 `8c8126c3…616d` (`experiments/_setup/download_log.txt`).
- Official `SHA256SUMS.txt` fetched from physionet.org; identical to the copy inside the zip. `sha256sum -c` over all 10,434 listed files: **0 failures** (`experiments/_setup/sha256_check.txt` empty = all OK).
- Extracted untouched to `data/raw/extracted/the-circor-digiscope-phonocardiogram-dataset-1.0.3/`: 942 `.txt`, 3,163 each of `.wav/.hea/.tsv`.
- `python -m hm.data.build_tables` → `data/processed/patients_raw.csv`, `data/processed/recordings.csv`, summary json. 942 patients, 3,163 recordings, 0 txt/csv metadata mismatches, 0 invalid recordings.
- **Key observation:** only **598** patients have all four of AV/PV/TV/MV in v1.0.3 (both by the CSV `Recording locations:` field and by the files). The brief says the paper used 735. Among the 598: Murmur Present 120, Absent 465, Unknown 13. This does not match the brief's grading counts (625 normal/40 soft/70 loud). Under investigation — waiting for the full-paper extraction.

### Stage 1 — literature (02:37–03:00), 5 research subagents + 1 report writer
- Agents (deep-research skill): Nogueira extraction; novelty + Challenge 2022; pretrained encoders; CirCor label definitions; ISEF 2027 + CinC 2027. Notes in `docs/literature/research_notes/`; synthesis in `docs/literature/reports/Multi spot murmur characterization.md`.
- Coordinator verified directly: arXiv 2608.21499 "From the total of 1,568 patients in the dataset, 735 met the inclusion criterion"; Table 8 of 2611.03654 grading recalls 99.84/90/90 → mean 93.28 vs reported UMS 93.81; ISEF forms "signed before any research takes place"; public-dataset exemption; M2D licence = NTT evaluation-only agreement.
- Novelty verdict: five-attribute four-spot prediction already published (Nogueira). Open: spot attention for attributes, most-audible-location target + attention agreement test, presence→attribute hierarchy, frozen encoders for attributes, public reproducible benchmark.
- Compliance → PREPARATION MODE (`docs/compliance_review.md`).

### Stage 2/3 — data, labels, splits, pipeline (02:40–03:25)
- `patients.csv` with Formulation A/B labels, eligibility reasons, `group_id` (140 Additional-ID records → 872 children; 568 in four-spot cohort).
- Folds: `data/splits/` (seed 76 chosen on label counts only; every class in every four-spot test fold).
- Features: MFCC paper-style matrices (k-means S1-aligned 3 s segment), AST frozen embeddings (10.24 s chunks; 1.1 s/chunk on CPU → ~1.6 h full).
- Models/runners: B0 late fusion (+ class-weighted and heard-at-spot variants), unified MultiSpotNet (+ 4 ablation configs), location analysis, comparison script, structured report.
- Independent review 1 (fresh subagent) found 2 blocking/major bugs (runner crash; inner CV mixing outer folds) + fairness/protocol gaps; all verified and fixed (`docs/review/review_1_response.md`).
- Tests: 35 passing at that point. Smoke tests (≤20 patients, no metrics) had completed for the five `m_*` configs only. *Correction (review 2):* the B0 smoke runs completed later, at 03:36–03:44 (`experiments/_setup/smoke_rest_log.txt`).

### 03:25–03:45 — novelty check, audio-only variant, speed-up, docs
- PAHNet (MICCAI 2026) verified from the PDF text: it already evaluates most-audible-site prediction from its weakly supervised site branch (presence only) → H2 reframed (D13); report addendum written.
- `alignment: none` audio-only option + configs `b0_audio_only`, `m_audio_only` (D14).
- Planning aid (label counts only): `results/tables/precision_analysis_label_counts_only.csv`; expected 95% CI half-width ≈ 4.7–8.5 UMS points.
- Baseline inner-CV grid parallelised with joblib (equivalence test added); smoke B0 per task-fold ≈ 45 s → ≈ 8–12 s.
- PANNs package rejected (writes to home folder; D15); the empty `~/panns_data` it created was removed.
- Smoke-test run folders (one per config, ≤ 20 patients, no metrics) in `experiments/*_prep-smoke`. Two duplicate folders from a stopped script were deleted.
- Docs added: `docs/cinc_readiness.md`, `docs/student_guide.md`, `docs/literature/bibliography.md`, draft `REPORT.md`.
- Independent review 2 (code + claims + prep-mode compliance) launched at 03:34.

### 03:46–04:00 — independent review 2 and fixes
- Review 2 (`docs/review/independent_review_2.md`): no leakage; 4 major items (H3 compare crash, majority baseline mis-specified, cache non-reuse, missing B1), 1 compliance question, wrong document numbers. All verified, then fixed or disclosed (`docs/review/review_2_response.md`).
- New: B1 baseline (`configs/b1_ast_probe.yaml`), code hash + dirty flag in manifests, grade-vs-spread analysis (`hm.eval.grade_spread`, run by `run_compare`), seed SD and meanprob sensitivity in `run_compare`.
- Key data finding confirmed: four-spot grade I/VI = heard at < 4 spots (46/46); III/VI = heard at all 4 (46/46).
- Incident: a patch script wrote with cp1252, which truncated `docs/data_card.md` (restored from git) and mis-encoded 2 en dashes (repaired). All text files re-verified as UTF-8.
- Tests: 41 passed (40 at 03:52 + grade-spread test; full suite re-run 04:05). Final smoke batch on the final code started 03:52 (`experiments/_setup/smoke_final_log.txt`).
- Final smoke batch 03:52–04:04: all 11 configs + location analysis OK; all manifests share code_hash cf3aaa86aa26d93c (= commit below).

## Session end — 2026-11-17 04:05:56 EST
- Elapsed: 02:36:46 → 04:05:57 EST (about 1 h 30 min of recorded activity; not 6 h).
- Why stopped early: every task allowed in PREPARATION MODE is done. The next step (feature extraction for all patients, then scored runs) waits on the student's signed ISEF forms. Running it now would break the protocol, and adding work for its own sake would not help.
- No processes left running. Final commit follows this entry.
- Resume: read `docs/next_actions.md` (section 1, then 2).

## Work block 2 — 2026-11-17 09:36 → (user: "skip my decisions for now and work"; chose "Prep work only")
- 09:36–09:55: `HM_WORKSPACE` synthetic workspace (D16), synthetic CirCor-format generator, automatic S1 detector with `alignment: auto` (D18), PANNs CNN14-8k encoder verified bit-exact against the authors' code (D17), `run_segmentation_check`.
- The first synthetic end-to-end run (09:38) was stopped when the previous Claude session ended (~10:00). It completed 5 of 6 arms.
- 12:02: resumed. That run showed a generator flaw: attributes were cycled in lockstep, so timing/shape/pitch/grade were collinear. Fixed with independent balanced sequences per attribute; regression test `tests/test_synthetic.py`. Re-ran the full synthetic end-to-end (`FRESH=1 bash scripts/synthetic_e2e.sh`, log `experiments/_setup/synthetic_e2e_log.txt`).
- Synthetic metrics are positive-control checks only (D16). They are not research results and stay in `data/interim/synthetic_ws/` (git-ignored).

## Work block 3 — 2026-11-17 15:31 → (user: "continue … do a critiquing and refinement round")
- 15:31: the previous session had ended during the synthetic run. All 11 positive-control arms had completed; the negative-control training had not.
- Positive-control findings: H3 `null` was only a print issue (the metrics are nested); location and compare work. **CNN14 was at chance** → diagnosed as LayerNorm on sparse, tiny-variance features; fixed by fold-fitted per-feature z-score (D20). CNN14 now 0.45–0.75 on synthetic data.
- `scripts/synthetic_e2e.sh` made resumable (`.done` markers per step).
- Critique round 1 by a fresh subagent (`docs/review/critique_round_1.md`). Applied so far:
  - protocol v2 (proposed single primary endpoint, Holm correction, arm roles, murmur-class UMS, numeric synthetic gates, precise grade confound with reference rule 0.886);
  - method-plan fixes;
  - D20 correction;
  - D21;
  - student guide (lessons learned and glossary);
  - literature-report fixes.
- 16:00 negative control (`synthetic_null`): 8/10 attribute CIs include chance. B0 quality and M timing do not. Label-permutation p-values: B0 quality 0.003, M timing 0.005, B0 timing 0.033. The generator cannot carry label information in null mode (code read). A replication on an independent null dataset (seed 1) is running to separate chance from a systematic leak.
- 16:15: user: "use real data for now … just for a class", then "finish the synthetic data and then add back in the data", then "you're probably going to need to redo the infrastructure or at least edit it for incorporating new data".
- 16:20–16:31: negative-control replicate (seed 1) → no reproducible signal (D22). Dataset registry + `--user-authorized` (D23). Tests: 64 passed, 1 xfailed, 1 xpassed.
- Next: FULL real-data run via `scripts/full_run.sh` (resumable, two lanes), started detached so it survives session restarts.
- 16:35: **FULL real-data run started** (detached; `scripts/full_run.sh`; logs in `experiments/_full/`; resumable). Code frozen at commit 7cd046f / `code_hash b75d398a94b8b265`. **Do not edit `src/` until it finishes.** Post-hoc analysis scripts live in `analysis/`, outside the hashed package. To resume after a restart: `bash scripts/full_run.sh` (finished steps are skipped).
