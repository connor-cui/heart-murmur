# Progress log

Resume rule: read this file top to bottom, then `docs/next_actions.md`, then `docs/decisions.md`.
All times are local system time (EST) from `date`.

## Session 1 — 2026-11-17

- **Start: 2026-11-17 02:36:46 EST** (recorded with `date` as the first command of the session).

### Stage 0 — environment and audit (02:36–02:45)
- Existing project inspected: `README.md`, `code/src/download_data.py`, `code/src/check_data.py`, `requirements.txt`, `.gitignore`, `docs/run_prompt.md` (an earlier copy of the session brief; contains `MODE = full` but conditions it on Forms 1/1A/1B being signed — see compliance review).
- No git repository existed → `git init` (no remote).
- Disk: D: 277 GB free. GPU: **no NVIDIA GPU** (`nvidia-smi` not found); AMD Radeon 760M integrated graphics only → CPU-only work. 12 logical CPUs, ~58 GB RAM.
- Python: default 3.14.5; created `.venv` on **Python 3.12.10** with `uv` (log: `results/run_logs/setup/venv_log.txt`). torch 2.15.0+cpu, torchaudio 2.11.1+cpu, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, xgboost 3.4.1, librosa 1.0.1. Imports verified.
- Folder layout created (`agents/literature/...`, `data/{raw,interim,processed,splits}`, `code/src/hm/...`, `configs`, `experiments`, `results/{tables,figures}`, `tests`).

### Stage 2 (started early, while literature agents run) — data acquisition
- Downloaded official zip (471,283,852 bytes) from PhysioNet → `data/raw/circor-1.0.3.zip`; sha256 `8c8126c3…616d` (`results/run_logs/setup/download_log.txt`).
- Official `SHA256SUMS.txt` fetched from physionet.org; identical to the copy inside the zip. `sha256sum -c` over all 10,434 listed files: **0 failures** (`results/run_logs/setup/sha256_check.txt` empty = all OK).
- Extracted untouched to `data/raw/extracted/the-circor-digiscope-phonocardiogram-dataset-1.0.3/`: 942 `.txt`, 3,163 each of `.wav/.hea/.tsv`.
- `python -m hm.data.build_tables` → `data/processed/patients_raw.csv`, `data/processed/recordings.csv`, summary json. 942 patients, 3,163 recordings, 0 txt/csv metadata mismatches, 0 invalid recordings.
- **Key observation:** only **598** patients have all four of AV/PV/TV/MV in v1.0.3 (both by the CSV `Recording locations:` field and by the files). The brief says the paper used 735. Among the 598: Murmur Present 120, Absent 465, Unknown 13. This does not match the brief's grading counts (625 normal/40 soft/70 loud). Under investigation — waiting for the full-paper extraction.

### Stage 1 — literature (02:37–03:00), 5 research subagents + 1 report writer
- Agents (deep-research skill): Nogueira extraction; novelty + Challenge 2022; pretrained encoders; CirCor label definitions; ISEF 2027 + CinC 2027. Notes in `agents/literature/research_notes/`; synthesis in `agents/literature/reports/Multi spot murmur characterization.md`.
- Coordinator verified directly: arXiv 2608.21499 "From the total of 1,568 patients in the dataset, 735 met the inclusion criterion"; Table 8 of 2611.03654 grading recalls 99.84/90/90 → mean 93.28 vs reported UMS 93.81; ISEF forms "signed before any research takes place"; public-dataset exemption; M2D licence = NTT evaluation-only agreement.
- Novelty verdict: five-attribute four-spot prediction already published (Nogueira). Open: spot attention for attributes, most-audible-location target + attention agreement test, presence→attribute hierarchy, frozen encoders for attributes, public reproducible benchmark.
- Compliance → PREPARATION MODE (`docs/compliance_review.md`).

### Stage 2/3 — data, labels, splits, pipeline (02:40–03:25)
- `patients.csv` with Formulation A/B labels, eligibility reasons, `group_id` (140 Additional-ID records → 872 children; 568 in four-spot cohort).
- Folds: `data/splits/` (seed 76 chosen on label counts only; every class in every four-spot test fold).
- Features: MFCC paper-style matrices (k-means S1-aligned 3 s segment), AST frozen embeddings (10.24 s chunks; 1.1 s/chunk on CPU → ~1.6 h full).
- Models/runners: B0 late fusion (+ class-weighted and heard-at-spot variants), unified MultiSpotNet (+ 4 ablation configs), location analysis, comparison script, structured report.
- Independent review 1 (fresh subagent) found 2 blocking/major bugs (runner crash; inner CV mixing outer folds) + fairness/protocol gaps; all verified and fixed (`agents/reviews/review_1_response.md`).
- Tests: 35 passing at that point. Smoke tests (≤20 patients, no metrics) had completed for the five `m_*` configs only. *Correction (review 2):* the B0 smoke runs completed later, at 03:36–03:44 (`results/run_logs/setup/smoke_rest_log.txt`).

### 03:25–03:45 — novelty check, audio-only variant, speed-up, docs
- PAHNet (MICCAI 2026) verified from the PDF text: it already evaluates most-audible-site prediction from its weakly supervised site branch (presence only) → H2 reframed (D13); report addendum written.
- `alignment: none` audio-only option + configs `b0_audio_only`, `m_audio_only` (D14).
- Planning aid (label counts only): `results/tables/precision_analysis_label_counts_only.csv`; expected 95% CI half-width ≈ 4.7–8.5 UMS points.
- Baseline inner-CV grid parallelised with joblib (equivalence test added); smoke B0 per task-fold ≈ 45 s → ≈ 8–12 s.
- PANNs package rejected (writes to home folder; D15); the empty `~/panns_data` it created was removed.
- Smoke-test run folders (one per config, ≤ 20 patients, no metrics) in `results/experiments/*_prep-smoke`. Two duplicate folders from a stopped script were deleted.
- Docs added: `docs/cinc_readiness.md`, `docs/student_guide.md`, `agents/literature/bibliography.md`, draft `REPORT.md`.
- Independent review 2 (code + claims + prep-mode compliance) launched at 03:34.

### 03:46–04:00 — independent review 2 and fixes
- Review 2 (`agents/reviews/independent_review_2.md`): no leakage; 4 major items (H3 compare crash, majority baseline mis-specified, cache non-reuse, missing B1), 1 compliance question, wrong document numbers. All verified, then fixed or disclosed (`agents/reviews/review_2_response.md`).
- New: B1 baseline (`code/configs/b1_ast_probe.yaml`), code hash + dirty flag in manifests, grade-vs-spread analysis (`hm.eval.grade_spread`, run by `run_compare`), seed SD and meanprob sensitivity in `run_compare`.
- Key data finding confirmed: four-spot grade I/VI = heard at < 4 spots (46/46); III/VI = heard at all 4 (46/46).
- Incident: a patch script wrote with cp1252, which truncated `docs/data_card.md` (restored from git) and mis-encoded 2 en dashes (repaired). All text files re-verified as UTF-8.
- Tests: 41 passed (40 at 03:52 + grade-spread test; full suite re-run 04:05). Final smoke batch on the final code started 03:52 (`results/run_logs/setup/smoke_final_log.txt`).
- Final smoke batch 03:52–04:04: all 11 configs + location analysis OK; all manifests share code_hash cf3aaa86aa26d93c (= commit below).

## Session end — 2026-11-17 04:05:56 EST
- Elapsed: 02:36:46 → 04:05:57 EST (about 1 h 30 min of recorded activity; not 6 h).
- Why stopped early: every task allowed in PREPARATION MODE is done. The next step (feature extraction for all patients, then scored runs) waits on the student's signed ISEF forms. Running it now would break the protocol, and adding work for its own sake would not help.
- No processes left running. Final commit follows this entry.
- Resume: read `docs/next_actions.md` (section 1, then 2).

## Work block 2 — 2026-11-17 09:36 → (user: "skip my decisions for now and work"; chose "Prep work only")
- 09:36–09:55: `HM_WORKSPACE` synthetic workspace (D16), synthetic CirCor-format generator, automatic S1 detector with `alignment: auto` (D18), PANNs CNN14-8k encoder verified bit-exact against the authors' code (D17), `run_segmentation_check`.
- The first synthetic end-to-end run (09:38) was stopped when the previous Claude session ended (~10:00). It completed 5 of 6 arms.
- 12:02: resumed. That run showed a generator flaw: attributes were cycled in lockstep, so timing/shape/pitch/grade were collinear. Fixed with independent balanced sequences per attribute; regression test `code/tests/test_synthetic.py`. Re-ran the full synthetic end-to-end (`FRESH=1 bash code/scripts/synthetic_e2e.sh`, log `results/run_logs/setup/synthetic_e2e_log.txt`).
- Synthetic metrics are positive-control checks only (D16). They are not research results and stay in `data/interim/synthetic_ws/` (git-ignored).

## Work block 3 — 2026-11-17 15:31 → (user: "continue … do a critiquing and refinement round")
- 15:31: the previous session had ended during the synthetic run. All 11 positive-control arms had completed; the negative-control training had not.
- Positive-control findings: H3 `null` was only a print issue (the metrics are nested); location and compare work. **CNN14 was at chance** → diagnosed as LayerNorm on sparse, tiny-variance features; fixed by fold-fitted per-feature z-score (D20). CNN14 now 0.45–0.75 on synthetic data.
- `code/scripts/synthetic_e2e.sh` made resumable (`.done` markers per step).
- Critique round 1 by a fresh subagent (`agents/reviews/critique_round_1.md`). Applied so far:
  - protocol v2 (proposed single primary endpoint, Holm correction, arm roles, murmur-class UMS, numeric synthetic gates, precise grade confound with reference rule 0.886);
  - method-plan fixes;
  - D20 correction;
  - D21;
  - student guide (lessons learned and glossary);
  - literature-report fixes.
- 16:00 negative control (`synthetic_null`): 8/10 attribute CIs include chance. B0 quality and M timing do not. Label-permutation p-values: B0 quality 0.003, M timing 0.005, B0 timing 0.033. The generator cannot carry label information in null mode (code read). A replication on an independent null dataset (seed 1) is running to separate chance from a systematic leak.
- 16:15: user: "use real data for now … just for a class", then "finish the synthetic data and then add back in the data", then "you're probably going to need to redo the infrastructure or at least edit it for incorporating new data".
- 16:20–16:31: negative-control replicate (seed 1) → no reproducible signal (D22). Dataset registry + `--user-authorized` (D23). Tests: 64 passed, 1 xfailed, 1 xpassed.
- Next: FULL real-data run via `code/scripts/full_run.sh` (resumable, two lanes), started detached so it survives session restarts.
- 16:35: **FULL real-data run started** (detached; `code/scripts/full_run.sh`; logs in `results/run_logs/full_run/`; resumable). Code frozen at commit 7cd046f / `code_hash b75d398a94b8b265`. **Do not edit `code/src/` until it finishes.** Post-hoc analysis scripts live in `code/analysis/`, outside the hashed package. To resume after a restart: `bash code/scripts/full_run.sh` (finished steps are skipped).
- 17:40–18:49: MDD bug found and fixed (D26). Primary macro MDD ≈ 4–6 UMS points; single tasks 8–10.
- 18:52: **B0-cw done (first real result; code_hash b75d398a, clean).** UMS: grading 0.635, quality 0.515, pitch 0.478, shape 0.445, timing 0.387. Normal recall ≈ 0.87–0.92, but murmur sub-classes collapse onto one dominant class (Soft 0.08 / Loud 0.96; Low 0.00 / High 0.94; Early 0.02, Mid 0.00 / Holo 0.62). The declared mean-probability fusion rule does not fix it (similar or lower), so the collapse comes from the per-spot classifiers, not the fusion rule. Far below the paper's 85–94 (different cohort). **Preliminary, until the code review checks the label→recording path and B0/M are in.**
- 21:04: **B0 (unweighted) done.** UMS: grading 0.632, quality 0.547, pitch 0.504, shape 0.406, timing 0.395 (`results/experiments/20261117-185319_b0_late_fusion_full/metrics.json`). Close to B0-cw, so class weighting is not what limits the baseline.
- 21:57: AST extraction done (5.4 h; 3,159 recordings, 5,401 windows; cache `da02e7aead3df4f9`).
- 22:06: **M (attention, multi-task) done.** UMS: grading 0.800, pitch 0.682, quality 0.621, shape 0.534, timing 0.524 (`results/experiments/20261117-215827_m_attention_mtl_full/metrics.json`). Location head accuracy 0.592 on 120 patients, vs training-fold majority 0.317 and RMS energy 0.383 (`location_metrics.json`).
- 22:10–22:40: **Independent review 4** (`agents/reviews/independent_review_4_real_results.md`): verdict *trust with caveats*. No leakage found; UMS recomputed from predictions matches for all runs; M and B0-cw use identical patients and folds; B0's sub-class collapse is a genuine weakness (label copied to every spot + max-severity fusion), not a bug. **Major caveat:** M differs from B0 in encoder, audio amount (≈7×) and joint training at once; M-mean is close to M, so attention adds little. B1 (same AST features, late fusion) is needed before crediting the multi-spot design. The reviewer's quick paired bootstrap of the primary endpoint (+0.134, CI +0.092 to +0.179) is **not** the protocol computation; the official `run_compare` is running (`results/tables/main_comparison_prelim/`). The first attempt was stopped by a 25-min time limit set by the session, not by an error.
- 22:53: **Official primary comparison done** (`results/tables/main_comparison_prelim/endpoints.json`, `comparison.csv`; 2,000 paired child-level resamples, 0 failed). Primary endpoint (macro UMS over timing, shape, pitch, quality), M − B0-cw = **+0.134, 95% CI +0.092 to +0.180**; the lower bound clears δ = 3 points (and δ = 5). Per-task differences, all positive after Holm: grading +0.164, pitch +0.204, quality +0.107, timing +0.137 (each p < 0.001, i.e. 0 of 2,000 resamples ≤ 0), shape +0.089 (CI +0.012 to +0.163, Holm p = 0.026). Caveat from review 4 still applies: this compares *pipelines*; B1 is needed to attribute the gain. δ is still awaiting the student's sign-off.
- 22:53–22:57: B0-heard done (grading 0.635, pitch 0.486, quality 0.502, shape 0.422, timing 0.408); segmentation check done; M ablations done: M-mean (0.730 / 0.664 / 0.645 / 0.555 / 0.519, same task order as M), M-no-location-aux (0.769 / 0.660 / 0.619 / 0.545 / 0.518), M single-task grading 0.755. M-hier-B is nested (`metrics.json`): mapped to Formulation A it scores 0.720 / 0.636 / 0.623 / 0.495 / 0.511, below M; within murmur-positive patients only (Formulation B) 0.862 / 0.760 / 0.650 / 0.430 / 0.516.
- 22:56: **B1 crashed: out of memory** (joblib `TerminatedWorkerError`; machine has 5.8 GB RAM, 0.2 GB free while both lanes ran). Not a code error. Log kept as `results/run_logs/full_run/b1_oom_attempt1.log`; partial run dir renamed `results/experiments/_failed_…_b1_ast_probe_oom`.
- 23:00: Because B1 is the arm that attributes M's gain, I stopped lane A's `b0_auto` (~5 min in; dir renamed `_failed_…_b0_auto_s1_stopped`) and started `code/scripts/full_run_resume_b.sh` (detached): B1 → b0_auto → emb_cnn14 → m_cnn14_8k → m_auto_s1 → m_audio_only → b0_audio, **one at a time**. Code unchanged (`code/src/` frozen). Log: `results/run_logs/full_run/resume_b.txt`.
- 23:03: **B1 done** (same AST features as M, per-spot logistic probes, late fusion; `results/experiments/20261117-230106_b1_ast_probe_full`). UMS: grading 0.712, pitch 0.547, quality 0.588, shape 0.507, timing 0.462. Primary macro (4 tasks): B0-cw 0.456 → B1 0.526 → M 0.590, so roughly half the M−B0-cw gap comes with the AST features and half with the joint multi-spot model. Paired M vs B1 test running (`results/tables/m_vs_b1_prelim/`). This split is descriptive until that test is in.
- 23:29: **Paired test M vs B1 done** (`results/tables/m_vs_b1_prelim/endpoints.json`; 2,000 resamples, 0 failed). Primary macro: M − B1 = **+0.064, 95% CI +0.012 to +0.114** (sign p 0.015) → superior by the protocol rule (lower bound > 0). M-mean − B1 = +0.069, CI +0.024 to +0.113. Per task after Holm, M beats B1 only on pitch (+0.135, CI +0.062 to +0.205) and grading (+0.087, CI +0.031 to +0.142); quality, shape and timing CIs include 0. So the joint multi-spot model adds a real but smaller gain on top of the AST features, concentrated in pitch (and grading, for attention). Caveat: M is a 3-seed ensemble and B1 a single deterministic probe; review 4 found single M seeds ~1–3 points lower per task, which matters for a lower bound of +0.012. Note on wording: in the protocol δ = 3 is a *non-inferiority* margin; "superior" means the CI lower bound is above 0.

## 2026-11-18 — FULL run complete
- 06:49: `code/scripts/full_run_resume_b.sh` finished all remaining steps (`results/run_logs/full_run/resume_b.txt`). Every declared arm now has a `metrics.json`.
- Primary macro UMS (timing, shape, pitch, quality) / grading UMS, from each run's `metrics.json` (point estimates; only M vs B0-cw and M/M-mean vs B1 have paired tests so far):
  - B0-cw 0.456 / 0.635; B0 0.463 / 0.632; B0-heard 0.454 / 0.635; B0-auto-S1 0.421 / 0.556; B0-audio-only 0.404 / 0.554
  - B1 (AST probes) 0.526 / 0.712
  - M 0.590 / 0.800; M-mean 0.596 / 0.730; M-no-loc-aux 0.585 / 0.769; M-hier-B (mapped to A) 0.566 / 0.720; M single-task grading — / 0.755
  - M-auto-S1 0.589 / 0.774; M-audio-only 0.576 / 0.751
  - M-CNN14 0.357 / 0.501
- Segmentation check (`results/run_logs/full_run/segcheck.log`): automatic S1 detector vs expert annotations, F1 0.592 pooled (median per recording 0.699) over 3,159 recordings.
- Readings to verify with paired tests: M barely depends on expert S1 annotation (auto-S1 −0.001, audio-only −0.014 macro), while B0 loses 0.035–0.052. **M-CNN14 is suspicious**: even Normal recall is only 0.57–0.71, unlike every other arm (≈0.9), and timing is near chance (0.289 vs 0.25). It passed the synthetic positive control after D20, so this needs investigation before it is reported as a finding about the encoder.
- 2026-11-18 ~10:00: CNN14 diagnosed (D27: encoder–input mismatch, no code error). Grade-stratum test (D25 rule 3; `results/tables/grade_stratum_test.json`): passes for M 0.767 [0.660, 0.869], B1, M-mean, M-audio-only; fails for B0-cw 0.538 [0.475, 0.617].
- ~10:40: Paired CIs for the ablations (`results/tables/ablations_vs_m/`, `results/tables/b0_variants_vs_b0cw/`). Primary: M-auto-S1 −0.002 [−0.036, +0.031], M-audio-only −0.015 [−0.047, +0.015], M-mean +0.005, M-no-loc-aux −0.005 (all CIs include 0). B0-auto-S1 −0.035 [−0.066, −0.004], B0-audio-only −0.052 [−0.085, −0.020], B0-heard −0.002. For M, attention, the location head and alignment each matter for grading only.
- REPORT.md rewritten with real results; gaps file, AI log and D27 updated.
- 10:26: **Repeated-partition check started** (D28; `code/scripts/repeated_partitions.sh`, detached; log `results/run_logs/repeated_partitions/reps.txt`). Partitions rep1 (seed 6) and rep2 (seed 45); arms B1 → M → B0-cw, one at a time, then paired comparisons into `results/tables/repeated_partitions/<tag>/`. Code commit bf53117, code_hash c1bff5dc8aa77583 (only adds partition selection). First check: B1 on rep1 used the rep1 folds (verified against `data/splits_rep1/outer_folds.csv`), manifest `split_tag: rep1`, `src_dirty: false`.
- 13:07: rep1 complete. **M − B0-cw +0.126 [+0.086, +0.167]; M − B1 +0.065 [+0.021, +0.106]; B1 − B0-cw +0.061 [+0.016, +0.106]**, all superior (`results/tables/repeated_partitions/rep1/`). rep2: B1 0.543 and M 0.598 primary macro. **B0-cw on rep2 ran out of memory** (XGBoost `bad_malloc`, about 0.24 GB free; other applications hold most of the 5.8 GB). The comparison after it failed harmlessly on the incomplete run. Failed dir renamed `_failed_…_b0_class_weighted_split-rep2_oom`; logs kept as `*_attempt1.log`. Rerun via `code/scripts/repeated_partitions_rerun_rep2.sh` with `LOKY_MAX_CPU_COUNT=2 OMP_NUM_THREADS=2` (same config and code; only parallelism differs; random forest with a fixed seed does not depend on n_jobs).
- 13:11–13:23: the first rep2 rerun was killed with an empty log, most likely when the previous Claude session closed. Its dir was renamed `_failed_…_split-rep2_killed`. Relaunched at 13:23 via a WMI-created process, outside the session's process tree.
- rep2 M − B1 = +0.055 [+0.015, +0.097]. **M − B1 is superior in all three partitions (+0.064, +0.065, +0.055) → robust by the D28 rule** (`code/analysis/repeated_partitions_summary.py` → `results/tables/repeated_partitions/summary.json`). M − B0-cw is waiting on the rep2 B0-cw rerun.
- 18:19: rep2 B0-cw rerun done (13:23–18:06 with 2 workers), then its comparison. 18:35: B1 − B0-cw on the primary partition (`results/tables/b1_vs_b0cw_primary/`). **D28 result: all three comparisons are robust** (superior in all three partitions): M − B0-cw +0.134 / +0.126 / +0.126; B1 − B0-cw +0.070 / +0.061 / +0.072; M − B1 +0.064 / +0.065 / +0.055 (`results/tables/repeated_partitions/summary.json`). REPORT.md §3 updated.
- 2026-11-18 evening: **Pushed to GitHub at the user's request** ("implement in github … do private"). This overrides the original brief's "never add a remote / never push". Private repo https://github.com/connor-cui/heart-murmur (default branch `master`), created with the official GitHub CLI 2.105.0, installed via winget with the user's OK. The user signed in themselves through GitHub's device page. Uploaded only git-tracked files (545); raw audio, feature caches and model weights stay git-ignored. Pre-push scan: no tokens or keys, no personal emails. A few logs contain the local folder name. The repo can be made public later in Settings → General → Change visibility.

## 2026-11-18 evening — methodology review and change 1
- Deep research (4 strands + report): `agents/literature/reports/Murmur methodology overhaul options.md`. Verdict: keep the multi-spot back end, rebuild the front end. Ranked changes: (1) cardiac-cycle-synchronous representation, (2) small heart-sound-native CNN at 4 kHz, (3) per-spot audibility supervision. Verified against the primary source: CirCor defines grade I/VI partly by "not heard … in all auscultation locations", so the I-vs-II part of the grade-spread link comes from the labelling rule (only the Soft-vs-Loud contrast within the all-four stratum tests loudness).
- Change 1 implemented (D29, declared before results): `code/src/hm/features/cycle.py`, with phase-binned band energies per beat (835-d per recording), the `features:` option in `run_multispot`, configs `m_cycle*.yaml`, and tests `code/tests/test_cycle_features.py` (planted early/late systolic bursts land in the right bins). Full suite: 71 passed, 1 xfailed, 1 xpassed.
- Synthetic positive control passed: M-cycle 0.888 / 0.928 / 0.744 / 0.593 / 0.767 (grading, pitch, quality, shape, timing); M-cycle+AST 0.890 / 1.000 / 0.863 / 0.972 / 0.845.
- Real cycle features: expert segmentation cache `fefd1bf6d6e44cff` (1 recording without a usable beat, median 16 beats).
- 22:44–23:24: D29 arms and comparisons run (`code/scripts/cycle_arms.sh`). **Not adopted by the declared rule:** M-cycle+AST − M = +0.023 / +0.047 / +0.024 on the primary endpoint, with no lower bound above 0. Shape improves in all three partitions (+0.053 / +0.012 / +0.074). M-cycle alone is +0.036 on the primary partition. Details in D29 and REPORT.md §3. REPORT.md §5 corrected: CirCor defines grade I/VI partly by spread.
- 2026-11-18 23:39 to 2026-11-19 00:19: D30 (audibility head) runs. A leakage test caught a crash when the head was off (pos_weight computed unconditionally); fixed before the real runs, with a new test that flips test patients' audibility labels and checks predictions do not change. **Result: not adopted, no effect** (−0.005 / +0.022 / −0.007). Rule-decoded grading is worse (−0.042). Audibility argmax locates the spot at 0.567, close to the location head. Details in D30 and REPORT.md §3.
- 2026-11-19 00:20–00:50: D31 (small CNN from scratch) implemented: `code/src/hm/features/cnn_encoder.py`, per-fold embeddings in `run_multispot` (`features: cnn | cnn+ast`), configs `m_cnn*.yaml`, `code/tests/test_cnn_encoder.py`. The architecture was changed from a 2-D to a 1-D CNN after CPU timing only, before any result (D31 amendment). Synthetic positive control: M-cnn+AST 0.772 / 1.000 / 0.935 / 0.944 / 0.778; M-cnn alone 0.719 / 0.986 / 0.830 / 0.418 / 0.563 (grading, pitch, quality, shape, timing; all above chance).
- 00:55–01:55: D31 runs (`code/scripts/cnn_arms.sh`, 15 per-fold CNN trainings of about 1–6 min each). **Not adopted, no gain:** M-cnn+AST − M = −0.001 / −0.008 / −0.024. CNN alone 0.564 primary macro (vs M 0.590, B1 0.526). All three recommended methodology changes are now tested; M stays the reference (REPORT.md §3 summary).
- 2026-11-22 20:52–21:25: D32 Outcome runs (`code/scripts/outcome_arms.sh`). The primary m_out run hit a transient Windows DLL lock and was rerun unchanged. **Results:** the murmur rule (≈ 0.64 balanced accuracy) is not beaten by M-out (0.61–0.63) or Out-only (0.59–0.62). Murmur tasks are not harmed. Abnormal children without a murmur are mostly missed (13–25%). Details in D32 and REPORT.md §3.
- 2026-11-22 21:30–21:55: **Project layout reorganised (D33)**: `code/`, `data/`, `results/`, `docs/`, `agents/`. Paths fixed in code, scripts and docs. Tests pass, and the synthetic run and the real comparison reproduce earlier numbers exactly.

## 2026-11-22/23 — health check and course-methods model C (D34)
- User: "double check everything is working thus far, and try to make things original… use introductory machine learning methods that will still produce the same results". They pasted their CS4320 course list as the methods to prefer, where they don't worsen results.
- **Health check:**
  - Full test suite passes (79 passed, 1 xfailed, 1 xpassed before D34; 143 passed after the new tests).
  - All 48 numbers in REPORT.md §3's main table match each run's `metrics.json`.
  - The partition summary matches `results/tables/repeated_partitions/summary.json`.
  - The D32 "FAILED" lines from the outcome job are the attempt-1 DLL-lock failures, already rerun.
- **D34 declared and committed before any C result** (`d952a27`): course pipelines on the project's own cycle features, nested selection, adoption rule (a)–(c). Timing amendment, made after CPU timing only:
  - gradient boosting moved to 64 PCA components;
  - L1 tolerance set to 1e-2;
  - random forest cut to 300 trees.
- **Synthetic positive control:** C-cycle 0.73 primary macro on planted-signal data, against chance at 0.25–0.33.
- **Run history:**
  - 2026-11-23 00:35: `course_arms.sh` launched detached with 4 workers.
  - An earlier prep-mode smoke test was stopped by hand. Its 4 joblib workers kept running as orphans until they were found and killed; the smoke folder was deleted.
  - C-cycle on the primary partition took 10.4 h, against about 45 min estimated. Shrinkage LDA averaged 258 s per fit (10 s in the timing test) and the RBF SVM 85 s: the 5.8 GB laptop was paging, with about 1 GB free.
  - 11:00: the C-ast run (started 10:57, stage 1 unfinished, no results) was stopped and kept as `…_c_ast_full_stopped`.
  - The script was reordered to run the rule-critical comparisons and replicate partitions before the slow explanatory arms, with 2 workers. This changes no method.
  - Relaunched 11:04 (`results/run_logs/course_arms/out2.txt`).
- 11:39–12:28: both replicate C-cycle runs failed with out-of-memory errors. Shrinkage LDA needs several 3,340 × 3,340 matrices, about 2 GB of commit was left, and the user's own Jupyter kernels and editor also hold memory. The per-family paired comparison also ran out of memory while reading a CSV. Attempt-1 logs are kept as `*_attempt1_oom.log`, and the partial run folders as `*_failed_oom`.
- 12:30: on the user's instruction ("only do what's best for the project and necessary"), two things were marked SKIPPED in their `.done` files, because they cannot change the D34 decision:
  - the explanatory arms C-ast and C-cycle-auto;
  - the per-family paired comparison. Family point estimates stay in each `families/<name>/metrics.json`.
- 12:31: the replicates were relaunched with 1 worker (`COURSE_WORKERS=1`, `out3.txt`). The same configs, menu and method; only the process count changed.
  - A diagnostic re-run of the launcher accidentally started a second copy at 12:32. It was killed within about 2 minutes, before any fit finished, and its empty run folder was deleted.
  - The step log `c_cycle_rep1.log` may be truncated by that overlap; the run folder's own `log.txt` is the record.
- 15:24 and 18:09: both replicate C-cycle runs finished with 1 worker.
  - Stage 1 took 2.4 h on rep1, against 10.4 h for the primary run with 4 workers. A single worker avoided the paging.
  - The rule-critical comparisons and readouts finished at 18:21 (`COURSE_DONE` in `out3.txt`).
  - `out3.txt` once showed "FAILED: c_cycle_rep1". That line was written by the duplicate copy killed at 12:33. The real job later overwrote the start of the file, leaving the fragment `_rep1.log)`. The real rep1 run did not fail; its `.done` marker was written at 15:24.
- 18:21: the D34 rule was applied as declared (`results/tables/course_arms/decision.json`).
  - (a), (b) and (c) all pass, so C-cycle is adopted as the main model.
  - C − M on the primary endpoint is +0.045, +0.042 and +0.040, with every lower bound above −0.03 and below 0: C is non-inferior to M, not shown to be better.
  - The result is recorded in REPORT.md §3 ("Methodology change 4"), §4, §5 and §9, in `docs/decisions.md` (D34 result) and in README.md.

## 2026-11-23 evening — run time cut from hours to 49 minutes (D35)
- Per inner fold, all 60 pipelines took about 46 s on one core once LDA was replaced (about 86 s before). The MLP, random forest, L1 logistic regression and gradient boosting took most of it.
- Writing results took 20 min, almost all in the bootstrap's per-resample child lookup; it now takes about 2 min.
- Threads (6) and processes (3) both gave about 1.7×: other programs held most of the RAM (about 0.2–0.8 GB free) and CPU. 3 processes were kept.
- Verification rerun of the primary partition: 49 min, with every output identical to the saved run. Details are in D35.

## 2026-11-25 — D36: C's remaining course-methods checks
- Synced with GitHub first. The local checkout was 3 commits behind (D34 result, course guide, D35). Its uncommitted files were copies of those commits plus CRLF-only changes to `data/`, and were stashed (`git stash list`). The user's own edit to `docs/course_timeline.md` was kept, uncommitted.
- `.venv` was broken: Python 3.12 had been removed from the machine, leaving only 3.15. Reinstalled 3.12.10 with `py install 3.12` (user-approved); the venv works unchanged. Tests: 147 passed, 1 xfailed, 1 xpassed.
- D36 was declared and committed (`cef8ff6`) before any run. `course_arms.sh` started at 00:16 and reached `COURSE_DONE` at 15:24 (`results/run_logs/course_arms/out4.txt`).
  - C-ast took 11.5 h of wall-clock time because the laptop slept from about 01:00 to 10:47. C-cycle-auto took 3.6 h with the CPU contested by other programs. The learning curve and grid-edge check took 3 min.
- Results: D36 (decisions), REPORT §3 and §9, `docs/course_methods.md`.

## 2026-11-25 evening — D37 run, first attempt killed
- D37 was declared and committed (`100c5af`) before any run. `own_arms.sh` started at 20:29.
- About 23:50 the Claude session ended and took the run with it, partway through stage 1 with no results. The folder was kept as `results/experiments/20261125-203041_c_own_full_failed_killed` and the logs as `*_attempt1*`.
- Relaunched at 23:58 as a WMI-created process, outside the session's process tree (as in D28), with the same code, config and seed.
- The CPU is shared with two other projects' jobs (`squallnet` download, `run_study.py` with 8 workers), so the run is slower than the 50 min of D35.
- From now on, each finished step is committed and pushed by a separate watcher (`code/scripts/commit_steps.sh`), at the user's request.

## 2026-11-27 — D38 simplification check; D37 run restarted again
- The D37 run had died overnight on 2026-11-26 when the laptop slept and then hibernated on low battery (no results). Its folder is kept as `results/experiments/20261125-235820_c_own_full_failed_slept` and its logs as `*_attempt2*`. Relaunched 2026-11-26 23:34 with the same code, config and seed, plus a helper that holds off idle sleep until the run ends.
- D38 (declared and pushed in `bfe4793` before the replicate numbers were read): can the 13-family model C be replaced by one method, PCA → LDA? Result: same score on average (differences −0.000, −0.000, +0.009 over the three partitions), but the non-inferiority bound misses −0.03 by 0.004–0.005 on two partitions, so by the declared rule the simpler version is explanatory only.

## 2026-11-27 — Plain-language code comments; D37 run stopped a third time
- Added short comments to the main methods so the code can be read in a presentation: frequency cleaning, band energy and beat bins (`features/cycle.py`, `features/audio.py`); scaling, PCA, PLS-DA, LDA with shrinkage, logistic regression with L1/L2 and class weights, the other families and macro recall (`models/course_methods.py`); ZMUV, sigmoid/softmax and gradient descent (`models/own_methods.py`); nested cross-validation (`run_course.py`). Comments only: the parsed code (Python AST) of every edited file is identical to before, and the model, own-methods and feature tests pass (116). `code_hash` changes because it hashes the file bytes; the code that runs does not.
- The relaunched D37 run (started 2026-11-26 23:34) stopped around 2026-11-27 10:37 during stage 1, with no error message, after repeated overnight standby. Folder kept as `results/experiments/20261126-233509_c_own_full_failed_killed`, logs as `*_attempt3*`. No D37 results yet.

## 2026-11-28 — D37 dropped; D39 smaller C adopted as the presented version
- The fourth D37 launch also stopped (2026-11-28 00:19, laptop awake, no error). The student chose to keep C and drop D37 (recorded in `docs/decisions.md`).
- D39, declared and pushed before results: C with only 4 families (L2 LR, L1 LR, PLS-DA → LR, PCA → LDA), built exactly from C's saved results. It passed the rule against C on all three partitions (+0.009, +0.003, −0.002) and is now the presented version; the 13-family C is kept as the reference.
- README now has a "Where model C is" table and explains the run-folder names. `code/configs/c_cycle.yaml` got plain comments (settings unchanged).

## 2026-11-28 — Code folder reorganised (D40)
- Clearer names and folders: `methods/` (features, models), `run/`, `support/`; settings grouped by model; never-run pieces moved to `code/archive/`. Map and old → new table: `code/README.md`. No method or result changed.

## 2026-11-29 — C-simple in one plain file (D41)
- `code/model_c_simple/model_c_simple.py`: the whole presented model in one file in the student's class style, each method labelled (Connor's) or (Claude). Verified on the primary partition: identical features and 100% identical predictions to the saved C-simple.

## 2026-12-02 — Diagnosing the failed methods; trained heartbeat finder (D42)
- Deep research on which metrics show why a model fails (`agents/literature/reports/Diagnostic metrics for murmur classifiers.md`, notes in `research_notes/`).
- `code/analysis/diagnostic_metrics.py`: accuracy, per-class precision / recall / F1, macro and weighted averages, MCC, kappa, confusion matrices, missed-vs-wrong-type, soft vs loud, per-fold spread, train / inner / outer gap, and ROC AUC, PR AUC, Brier, log loss where probabilities exist, for every saved run. Weighted recall equals accuracy in every row.
- `code/analysis/model_c_probabilities.py`: C-simple rerun keeping probabilities (labels identical to the saved C-simple).
- Analysis (`docs/diagnostics_d42.md`): the automatic-heartbeat failures come from the old finder (60% S1 agreement); soft murmurs are every model's weak spot; B0 and C-lda lost through their decision rule, not their features; models memorize (training 0.1–0.3 above validation) but nested selection adds little optimism; several "failed" arms are ties the sample is too small to separate; M-CNN14 is broken (input level, D27).
- Fix 1, `code/analysis/trained_heartbeat_finder.py` (logistic regression per 20 ms step + ordered decoder, cross-fitted): S1 agreement 0.89; fully automatic C-simple 0.647 / 0.643 / 0.636 on the three partitions, the same as with experts' marks, and ahead of M on all three (+0.057, +0.054, +0.038). README and REPORT updated.
- Fix 2 (tuned decision rule): no gain, not adopted.
- Two of the C reruns stopped with out-of-memory errors while other projects' jobs were using most of the RAM; they were rerun unchanged.

## 2026-12-03 — Fixing the failed neural networks (D43)
- The student asked for the neural networks and other failed methods to be fixed, leaving `model_c_simple.py` untouched (it was not changed).
- Declared and pushed before results (D43): CNN14 with AdaBN (BatchNorm re-measured on children outside the cohort), a 5-CNN ensemble for the small CNN, and M with the D42 trained heartbeat finder. New `code/analysis/d43_fixes_readout.py`; `diagnostic_metrics.py` includes the new runs.
- Fix C result: 0.630 against 0.595 with the old finder, +0.035 [−0.006, +0.076]. Not called fixed by the rule (lower bound below 0), though it is the best M version on MCC, false alarms and soft murmurs, and equal to the experts' marks.
- One run crashed on a variable-name clash in the new "trained" option (`SPLIT_TAG`); fixed and rerun unchanged.

## 2026-12-03 — D43 fixes A and B scored
- Fix B (5-CNN ensemble, run `20261203-003949_m_cnn_ensemble_full`) finished overnight: 0.617 on the main score against 0.564 for the single CNN, +0.052 [+0.019, +0.088]. **Called fixed** by the D43 rule. Against M: +0.026 [−0.024, +0.077] (descriptive). Soft murmurs found 69% (single CNN 47%, M 60%).
- Fix A (CNN14 + AdaBN, 20–1,950 Hz): the first launch (22:08) and a restart (02:40) were both stopped when their Claude sessions ended, with no error message. Folders kept as `results/experiments/20261202-220919_m_cnn14_8k_adabn_full_failed_killed` and `…20261203-024111…_failed_killed`, and the restart's log as `results/run_logs/d43/m_cnn14_8k_adabn_attempt2_killed.log`. The AdaBN embedding cache (`emb_429652819a22c0c6`) had been written before the stop, so the unchanged rerun (`results/run_logs/d43/run_cnn14.sh`, started 11:34 as a process outside any session) took 3 minutes.
- Fix A result (run `20261203-113454_m_cnn14_8k_adabn_full`): 0.500 against 0.357 for the broken M-CNN14, +0.143 [+0.096, +0.188]. **Called fixed** by the D43 rule, but still below M: −0.090 [−0.133, −0.045]. MCC 0.382 (broken 0.117), false alarms 13.4% (broken 36.3%).
- The explanatory 750 Hz split (`m_cnn14_8k_adabn_750`) started at 11:37 and was still extracting its own embeddings when this entry was written; it needs scoring with `code/analysis/d43_fixes_readout.py` when it finishes.
- Readout and diagnostics rerun: `results/run_logs/d43/readout.log`, `results/run_logs/d43/diagnostic_metrics.log`, `results/tables/diagnostics/primary/`. `model_c_simple.py` was not touched; its uncommitted edits (student's) were left out of the commit, as was `docs/course_timeline.md`.

## 2026-12-03 — C-simple-plus (D44) and outside-data checks (D45)
- D44 (declared and pushed before results): C-simple plus two ideas from the published papers, the 344 children without all four spots as extra training children, and where-in-systole features. **Not an improvement:** primary +0.004 [−0.032, +0.042], rep1 +0.019, rep2 +0.006. Timing went up on all three partitions and pitch went down on all three, so the average barely moved. The presented model stays C-simple. Code: `code/analysis/c_simple_plus.py`, `code/analysis/d44_readout.py`.
- D45 (declared and pushed before results; downloads approved by the student): checks on PhysioNet 2016, HLS-CMDS and BMD-HS with `code/analysis/d45_outside_data.py`. Data in `data/external/datasets/` (git-ignored; BMD-HS is CC BY-NC-ND and is never committed or shared).
  - The trained heartbeat finder from D42 found S1 with F1 0.906 on 3,153 PhysioNet 2016 recordings it had never seen (old finder 0.683). Rule met.
  - BMD-HS adults: the model ranked aortic stenosis and mitral regurgitation patients far above normal ones (AUC 1.00) and got 6 of 7 textbook attribute directions; only "Holo higher in MR" was not seen. Probabilities are badly calibrated on adults (nearly everything is called Harsh).
  - HLS-CMDS manikin: all early systolic murmurs found, mid systolic mostly missed, and every murmur found was given timing Holo.
- Two runs crashed and were rerun unchanged after the fix: BMD-HS grouping ("N/A" text in the label columns) and the HLS feature save (a `file` keyword clash in `np.savez_compressed`).
- The D43 explanatory CNN14 run at 750 Hz (`m_cnn14_8k_adabn_750`, started 11:37) was still extracting embeddings at 14:40, using CPU; not yet scored.

## 2026-12-10 — Round 3 chain (D51)
- Declared before any result, with a fresh fold split (rep4) made afterwards. Steps: A (decision step on C-simple's probabilities), B (adds D50's physics descriptors), C (TabICL timing head).
- All three contrasts Inconclusive. A − C-simple was above 0 on 4 of 5 partitions (rep3 missed: +0.019 [−0.004, +0.042]); on rep4 alone +0.039 [+0.011, +0.068]. B − A was about 0 everywhere. C − B gained timing on every partition (+0.053 to +0.097) but no interval cleared 0.
- Named model: C-simple, unchanged. Outputs in `results/tables/overnight/round3/`, logs in `results/run_logs/round3/`.

## 2026-12-21 — DPH 2027 extended abstract, D63 and D65
- Deep research on DPH 2027 (rules, framing, baselines, reporting): report `agents/literature/reports/DPH 2027 murmur extended abstract.md`, notes in `agents/literature/research_notes/DPH 2027 murmur extended abstract/`.
- D65 (descriptive, no refit): B4 murmur-detection AUROC 0.963 (0.957 to 0.967); B4 − rebuilt recipe +0.213 to +0.230; share of murmur records called Normal: B4 15%, C-simple 17%.
- D63 finished: Inconclusive. B4 on trained-finder marks gained +0.026 to +0.051, and rep5's lower bound was −0.0005.
- Drafted `docs/dph2027/`: abstract (980 words with title), Table 1, Figure 1, formatted PDF and DOCX, EasyChair fields, number-to-file notes. Two independent audits: every project number recomputed and matched; cited facts checked at the source, with two errors fixed (Challenge scoring, preprint cohort) plus five wording fixes. Committed locally, not pushed.
