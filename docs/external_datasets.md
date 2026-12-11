# Outside heart-sound datasets on disk

Downloaded with the student's OK (PhysioNet 2016, HLS-CMDS and BMD-HS on 2026-12-03 for D45; ZCHSound, PASCAL and Yaseen on 2026-12-11). All live in `data/external/datasets/`, which is git-ignored: none of the audio or labels is committed or shared. Audit: `code/analysis/round4/external_data_audit.py`, summary in `results/tables/round4/external_audit.csv`, per-file list with a `usable` flag in `data/external/datasets/manifest.csv` (local only).

None of these has CirCor's timing, shape, pitch or quality labels. Their use is pretraining or sanity checks for the neural networks (D55 and later), not the main score.

| Dataset | Source | Who | Files (usable) | Rate | Hours | Labels | License |
|---|---|---|---|---|---|---|---|
| PhysioNet 2016 training | physionet.org (official) | children and adults, 6 sources | 3,240 (3,240) | 2 kHz | 20.2 | normal / abnormal | ODC-By 1.0 |
| ZCHSound | GitHub of the paper's first author, checksum matches the official file | 1,259 children, Zhejiang | 1,259 (1,253) | 8 kHz | 7.0 | normal vs heart-defect type, in two CSVs | none stated; cite Jia et al., IEEE TBME 2024 |
| PASCAL A and B | peterjbentley.com (official) | mostly adults; A from an iPhone app | 832 (753) | 44.1 kHz (A), 4 kHz (B) | 1.6 | normal, murmur, extra sound, artifact; the two "unlabelled test" folders have no labels | challenge terms, cite Bentley et al. 2011 |
| Yaseen 2018 | GitHub of the paper's first author | adults | 1,000 (951) | 8 kHz | 0.7 | normal, AS, MR, MS, MVP | none stated; cite Yaseen et al. 2018 |
| BMD-HS | GitHub copy kept by S.M. Sakeef Sani, a co-author (the lab's own repo is gone) | 109 adults, 8 recordings each | 872 (867) | 4 kHz | 4.8 | AS, AR, MR, MS, normal (multi-label) | CC BY-NC-ND 4.0 |
| HLS-CMDS | UCI repository (official) | teaching manikin | 50 (50) | 4 kHz | 0.2 | murmur type incl. early, mid and late systolic | CC BY 4.0 |

## Cleaning decisions
- **Exact copies dropped (usable = false):** 6 ZCHSound files are byte-for-byte copies of other ZCHSound files, and 5 BMD-HS recordings are the same audio filed under two chest spots of one patient (an error in the source). The later file of each pair is marked unusable.
- **Clips under 2 s dropped:** 79 PASCAL and 49 Yaseen clips; too short for two heartbeats with the 2 s minimum the feature code needs.
- **Kept but noted:** 197 ZCHSound files are stereo (the first channel is used); about 1% of files in most sets hit full scale (clipping), which matches CirCor and is left in.
- **BMD-HS kept:** the copy has every recording named in its label table, the original license and the published citation, and it passed 6 of 7 textbook checks in D45. Nothing found justified discarding it.
- **Code from the Yaseen repository** (MATLAB files and compiled binaries) was moved to `yaseen/code_from_repo_not_run/` and is never run.
