# Response to independent review 1 (2026-11-17)

Review: `agents/reviews/independent_review_1.md`. It was written by a fresh subagent that got the code and the task definition but not the coordinator's conclusions. Each issue was checked against the code before fixing.

| # | Issue (severity) | Verified? | Action |
|---|---|---|---|
| 1 | Baseline runner crashes: a missing `+` makes Python call a string (major, blocking) | yes, `run_late_fusion.py` | Fixed. New test `test_runners_compile_without_syntax_warnings` compiles every module with warnings as errors. |
| 2 | Baseline inner CV mixes the rows of all 5 outer folds, so validation sets overlap and training shrinks (major) | yes, `late_fusion.py: select_config` | Fixed. The runner passes `inner[inner.outer_fold == k]`, and `select_config` asserts that it receives a single outer fold with unique patients. Two new tests. |
| 3 | Only the proposed model is class-weighted (major, fairness) | yes | Added `code/configs/b0_class_weighted.yaml`, a sensitivity arm with the same inverse-frequency weights. The protocol now names **both** B0 arms and compares M with each. |
| 4 | B→A mapping not implemented (major) | yes, it was a stub | Implemented: `predictions_BtoA.csv`, plus a separate `B_to_A` block in metrics. |
| 5 | The "single-task" ablation was still multitask (major) | yes | `m_single_task_grading.yaml` now sets `presence_head: false` and `location_aux: false`. |
| 6 | Unified model trained on about 75% of outer-training patients; no refit (major) | yes | The model now refits on all outer-training patients for the epoch count chosen by inner early stopping (`refit_on_all_training: true`). The LR grid stays fixed at one value (declared in the protocol). |
| 7 | Per-seed predictions discarded (minor/major) | yes | `predictions_per_seed.csv` is now saved. |
| 8 | Bootstrap resamples records, not children (minor) | yes | `bootstrap_metric` and `paired_bootstrap_diff` take `groups`; `report.py` passes `group_id`. New test. |
| 9 | `compare` continues when populations differ; the p-value is approximate (minor) | yes | `compare` now raises on any population or fold mismatch. The p-value key was renamed `p_two_sided_approx_bootstrap_sign`. |
| 10 | Some leakage tests cannot fail; the runners' split construction is untested; the deterministic flag leaks (minor) | yes | Split construction was extracted into `split_indices()` and tested on the real fold files. The deterministic flag is restored after its test. |
| 11a | With mean pooling, `attention_argmax` is always AV | yes | Now `None` when pooling is mean. |
| 11b | `train_one` crashes on all-NaN validation loss; the reported epoch count includes patience | yes | Initial state saved; NaN losses ignored; returns the best epoch. |
| 11c | `heard_at_spot` uses expert murmur locations | n/a | Already a separate, labelled variant (training targets only). Declared in the protocol. |
| S1 | Presence and location are not evaluated by the runners | partly | Location analysis is planned as a separate script for FULL mode (`next_actions.md`). Presence predictions are in `predictions_wide.csv`. |
| S2 | "No grade without a murmur" is not enforced by the heads | correct | Enforced only in the deterministic structured report (`hm.eval.structured_report`) and by the B→A mapping. The method plan says so. |
| S3 | Encoder revision not pinned | fixed earlier | The manifest records the snapshot hash `f826b80d…`, and the cache key includes it. |
| S4 | `n_fft=128` leaves some of the 40 mel filters empty | checked: **not reproduced** | `librosa.filters.mel(sr=4000, n_fft=128, n_mels=40, fmax=2000)` has 0 all-zero filters. No change. |
| S5 | The alternative fusion-rule column is never evaluated | correct | Will be evaluated in FULL mode as the declared sensitivity analysis. |

Tests after the fixes: 34 passed (`pytest -q code/tests`).
