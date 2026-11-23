# Response to independent review 2 (2026-11-17)

Review: `agents/reviews/independent_review_2.md`. It was written by a fresh subagent given the code and documents, and it found no leakage. Each item below was checked by the coordinator before acting.

| # | Issue | Verified? | Action |
|---|---|---|---|
| 1 | H3 comparison cannot run: `run_compare` crashes on Formulation-B runs | yes | `load_run` now loads `predictions_BtoA.csv` for B runs (named `<run>_BtoA`), and the confusion figure is skipped when there are no tasks. Test added. |
| 2 | Majority location baseline used all 942 patients and is not a fixed "TV" | yes | Majority is now computed from four-spot training-fold labels only, per outer fold. The protocol text was corrected: the per-fold majority alternates TV/PV. |
| 3 | Feature caches would not be reused: the runners asked for a different recording set than the extract step | yes | In FULL mode the runners request the cache for all 942 patients' primary-spot recordings, then subset rows. Smoke mode still reads only the ≤ 20 smoke patients. `next_actions.md` updated. |
| 4 | Baseline B1 promised but missing | yes | Implemented: `features: ast` + `logreg` (scaler inside the estimator) + the same fusion, `code/configs/b1_ast_probe.yaml`. Scaler-invariance test added. |
| 5 | Compliance: real-data smoke training before forms are signed | a real question | **Not decided by the AI.** A disclosure section was added to `compliance_review.md` with times and options. The session brief permitted ≤ 20-patient smoke tests, but the fair or SRC decides how to treat them. |
| 6 | Manifests record HEAD only; the M smoke runs predate later code | yes | Manifests now record `code_hash` (hash of `code/src/hm/**/*.py`) and `src_dirty`. All smoke runs were redone on the final code (03:5x onward). |
| 7 | The grade I/VI confound is understated | yes, and stronger than stated | All 46 four-spot I/VI murmurs were heard at < 4 spots, and all 46 III/VI at 4 (`results/tables/data_audit_summary.json`). Now reported prominently in REPORT, data card and method plan. |
| 8a | 10,433 vs 10,434 files | yes (off-by-one in the printed count only; every line was checked) | Fixed in `download.py` and REPORT. |
| 8b | 50 vs 49 patients not heard at all four spots | yes | Corrected to 49 (D11, REPORT). |
| 8c | Fallback-segment count | yes | 5 recordings (2 in the four-spot cohort), now computed in `audit_report.py`. |
| 8d | "half the band empty" | yes | Now "the band above 2 kHz (75% of the linear spectrum)". |
| 8e | Chunk timing 1.1 vs 0.996 s | yes | Now "1.0–1.2 s across three smoke caches". |
| 8f | Inconsistent test counts | yes | One final count is given in REPORT and the progress log. |
| 9a | "all findings fixed" overstated | yes | Reworded. |
| 9b | method_plan stale (M2D first; 3 s windows; PHANet/PAHNet) | yes | Fixed. |
| 9c | Audio-only arms undeclared; `annotation_assisted: true` | yes | Declared in the protocol arms table; the flags were corrected. |
| 9d | B0-cw weights not identical to M's | yes | The protocol now says they use the same formula computed over training recordings. |
| 9e | Refit when early stopping never improves | yes | Refit is skipped when `best_epoch == 0`, which is consistent with `train_one`. |
| 9f | No code for seed mean ± SD or meanprob sensitivity | yes | Both are computed in `run_compare` (`__seed_ums`, `__meanprob_rule` in `metrics_all.json`). |
| 9g | `run_location_analysis --full-mode` and `run_compare --allow-smoke` would score smoke runs | yes | Both now refuse runs whose config mode is not `full`. `--allow-smoke` is refused for any folder under `results/experiments/`. Test added. |
| 9h | Progress-log claim about B0 smoke at 03:25 | yes | Corrected in place, with a note. |
| 9i | Compliance flags text, stale README quote, decision ordering, student-guide claim, stale next_actions | yes | All corrected. |
| — | PAHNet "site weights" wording | yes | Changed to "site branch" where it is stated as fact. |
| — | One tautological test (string search in `test_baseline_runner_passes_only_current_outer_fold`) | yes | Kept as a cheap regression guard. The behavioural guard is the assertion inside `select_config`, which `test_baseline_selection_rejects_whole_inner_table` exercises. |

**Incident during the fixes:** a patch script used Windows' default cp1252 encoding. One write failed partway, which truncated `docs/data_card.md`; it was restored from git commit 78acba8 and the edits were re-applied. Two files received a cp1252 en dash; these were repaired. A repository-wide check now shows every text file is valid UTF-8.
