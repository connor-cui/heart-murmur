# Response to independent review 3 (2026-11-17, ~12:30)

Review: `agents/reviews/independent_review_3.md`. It covers the work-block-2 code (synthetic workspace, automatic S1, CNN14).

| # | Finding | Verified? | Action |
|---|---|---|---|
| 1 | `synthetic_e2e.sh` exported a Git-Bash path `/d/...`, which Windows Python resolved to `D:\d\Connor's_Drive\...`, **outside the project** | **yes**: `D:\d\Connor's_Drive\heart-murmur\data\interim\synthetic_ws` existed, 1,640 synthetic files (44 MB), created 09:39–12:26 by this session's runs, with nothing else under `D:\d` | Runs stopped. `utils.py` now refuses POSIX-style `HM_WORKSPACE` on Windows and requires the synthetic workspace to be under `data/interim/`. The script uses `pwd -W`. Tests in `code/tests/test_workspace_guards.py`. **Deleting `D:\d` was blocked by Claude Code's safety check (drive-root folder), so the user must delete it; see `next_actions.md`.** |
| 2 | In synthetic mode `run_compare --allow-smoke` could score real smoke runs | yes (path logic) | Synthetic mode now accepts only `mode: synthetic` runs inside the synthetic workspace. `--allow-smoke` is checked against the *real* `ROOT/experiments`. |
| 3 | The synthetic guard trusted the env var, not the data | yes | `assert_synthetic_workspace()` runs at every entry point. It requires the generator's marker file, CirCor folder not resolving into the real raw data, and a `training_data.csv` hash different from the official one. |
| 4 | The generator could write into real data folders | yes (by reading) | `_check_out` refuses any folder in the project outside `data/interim/`, and any non-empty unmarked folder. Tested. |
| 5 | S1/S2 parity decided once per recording, so one missed sound flipped everything | yes | Parity is now decided per run of sounds, with resync at full-cycle or odd gaps. On synthetic data a missing S2 now gives F1 1.0 (was ≈ 0.5). Tests added. |
| 6 | Detector coverage narrower than D18 claimed (low-pitch murmurs; ≥ 145 bpm) | yes | Peak spacing is now rate-adaptive, and 140–170 bpm clean gives F1 1.0. **Low-pitched murmurs still degrade detection** (moderate ≈ 0.6–0.8, loud ≈ 0.1–0.2); recorded as xfail tests. `run_segmentation_check` now reports agreement **by murmur pitch**, because auto-alignment failure correlates with a label. D18 was corrected. |
| 7 | Cache keys miss segmenter/CNN14 code changes; seed not in dataset version | yes | `SEG_CODE_VERSION` and `CNN14_CODE_VERSION` are in the cache keys. Synthetic seeds: the generator records seed and null flag in the marker file; separate workspaces are used for positive and negative controls. |
| 8a | Location analysis in synthetic mode accepted any run folder | yes | Restricted to runs inside the synthetic workspace. |
| 8b | CNN14 allowlist wider than needed | yes | Reduced to `_reconstruct`, `ndarray`, `dtype` and three concrete dtype classes. Still loads with `strict=True`. |
| 8c | CNN14 docstring ignored the 20–750 Hz band-pass | yes | Docstring corrected. |
| 8d | Segmentation check counted label-0 gaps as false positives | yes | Detections are now restricted to expert-labelled stretches. The check still runs on raw audio; this is noted in its docstring as a design choice (the detector does its own filtering). |
| 9a | Every Unknown patient got heavy noise | yes | Now about 60%. |
| 9b | Generator crashed above ~182 bpm | yes | Heart rate capped at 180 bpm in `make_recording`. |
| 9c | No negative control | yes | Added: `synthetic_null` workspace with the same labels and no murmur sound. B0 and M must be at chance on every attribute. |
