# Where every number in the DPH 2027 abstract comes from

Each line gives the number as written in `abstract.md`, the file it was read from, and the exact value there. Paths are relative to the repository root. Rerun `code/analysis/round4/dph_table.py` to print the summary values again. Model names in the files: "C-simple" or "ref" = the linear model, "MR" = the multi-task network, "B4" = the combined model, "B0-cw" = the rebuilt published recipe.

## Introduction
- **568 children:** `fe.cohort()` has 598 records in 568 child groups (`docs/decisions.md` D5 and D6).
- **+0.042 to +0.070:** `results/tables/round4/d58_contrasts.csv`, rows `B4 - ref`, scope `MAIN`, primary to rep4: 0.0421, 0.0554, 0.0481, 0.0546, 0.0703.
- **+0.063, 95% CI 0.036 to 0.092:** `results/tables/round4/d62_contrast.json`: diff 0.06266, ci95 [0.03590, 0.09243], verdict Confirmed.
- **AUROC 0.963:** `results/tables/round4/d65_detection.csv`, model B4: the mean of the six partitions is 0.9631.

## Background (published sources; checked in `agents/literature/research_notes/DPH 2027 murmur extended abstract/`)
- **9.4 per 1,000 births in 2010 to 2017 [1]:** pooled 9.410 per 1,000 for 2010–17 (`public_health_framing.md`).
- **About 261,000 deaths in 2017, mostly in low and low-middle SDI countries [2]:** 261,247 (`public_health_framing.md`).
- **0.13 vs 8.68 surgeons per million children [3]:** under-15s, low-income vs high-income countries (`public_health_framing.md`).
- **4.09 to 11.62 per 1,000 live births in Paraíba [4]:** detection before (2001–11) and after (2012–14) the telemedicine network (Mattos 2015, PMC4669725). **CirCor recorded in Paraíba [6]:** the dataset paper (PMC9253493) places both campaigns there (independent source audit).
- **Holosystolic, harsh and diastolic murmurs [5]:** Ford et al. referral criteria (`public_health_framing.md`).
- **The Challenge scored presence and clinical outcome, not the attributes [8]:** Reyna 2023 (PMC10495026); `baselines_and_reporting.md` Q1 item 4.
- **735 four-site patients, partly non-public [9,12]:** the preprint used 735 four-site patients (`baselines_and_reporting.md` Q1 item 6); the public release has only 598 four-site records (`docs/decisions.md` D5), and the companion preprint arXiv:2608.21499 says the 735 came from all 1,568 patients.

## Methods and datasets
- **942 public records:** `docs/decisions.md` D5.
- **598 records, 568 children:** `docs/decisions.md` D5 and D6.
- **120 with a murmur, 465 without, 13 unknown:** `data/processed/patients.csv`, column `Murmur`, restricted to the 598 cohort records (Present 120, Absent 465, Unknown 13). Detection and the "15% labeled Normal" figure use the 118 records with a non-Normal timing label against the 465 without (`d65_detection.csv` columns n_murmur and n_none); 2 of the 120 Present records have no timing label. With `Murmur == Present` as the definition instead, the share is 16% for the combined model and 18% for the linear model (independent audit).
- **344 partial-site records (network training only):** `docs/decisions.md` D54 and D58.
- **One annotator:** `docs/data_card.md` line 82.
- **835 features per site, 17 linear setups:** `docs/decisions.md` D29/line 309 (835) and `docs/project_summary.md` section 2 (17 setups from 4 linear families).
- **942 records for the network, six task heads, one 64-unit layer, frozen class-weighted logistic regression, missing label adds no loss:** `docs/decisions.md` D58 (MR arm).
- **Nested 5×4 cross-validation grouped by child; five partitions:** `docs/decisions.md` D6, D51, D58.
- **Chance 0.271:** `REPORT.md` line 296; it is the mean of 1/k over the four tasks (0.25, 0.25, 0.25, 0.333).
- **2,000 resamples:** `docs/decisions.md` D58 and D62 decision rules.
- **Rebuilt recipe (S1-aligned segment, MFCC, tree classifier per site, class weighting):** `REPORT.md` lines 60 and 61 (B0 and B0-cw).

## Results
- **Rule committed before the results; fresh partition declared before it existed:** `docs/decisions.md` D55/D57/D58 decision rules (declared before any result) and D62 (declared before any rep6 split existed, after the five-partition result).
- **0.637 to 0.692:** `docs/dph2027/table1.csv`, the mean of the six partitions: C-simple 0.63651, B4 0.69204.
- **Only one of 12 changes:** `docs/decisions.md`, "D53 to D58 — results" table, 12 arms, only B4 Better.
- **+0.213 to +0.230:** `results/tables/round4/d65_baseline.csv`, `B4 - B0-cw`: primary 0.2304 [0.1938, 0.2651], rep1 0.2251 [0.1891, 0.2630], rep2 0.2125 [0.1744, 0.2538].
- **Recipe rarely recognized mid-systolic timing and low pitch:** `results/tables/round4/d65_per_class.csv`, B0-cw recall Mid 0.03 (n = 12), Low 0.06 (n = 55).
- **AUROC mean 0.963, range 0.957 to 0.967:** `d65_detection.csv`, B4: 0.9654, 0.9645, 0.9579, 0.9672, 0.9566, 0.9672.
- **Sensitivity 0.92, specificity 0.88:** `d65_detection.csv`, B4 means 0.9181 and 0.8846 at P(murmur) ≥ 0.5.
- **About 15% of murmur records labelled Normal (linear 17%):** `results/tables/round4/d65_missed.csv`, column `mean` (share of murmur records each task head calls Normal, averaged over the four tasks), mean of six partitions: B4 0.150, C-simple 0.171.
- **Finder marks, +0.026 to +0.051, one lower bound −0.0005:** `results/tables/round4/d63_contrasts.csv`, rows `B4f - C-simple`: 0.0398, 0.0463, 0.0506, 0.0263, 0.0420, 0.0280 (primary to rep5); rep5 lo95 −0.0005; `d63_verdict.json` Inconclusive (`docs/decisions.md` D63 result).
- **Blowing recall 0.40:** `d65_per_class.csv`, B4, quality, Blowing: 0.40 (mean of six partitions).

## Table 1
- Every cell: `docs/dph2027/table1.csv` (full precision; rounded to 3 decimals only in the abstract) (built by `code/analysis/round4/dph_table.py` from `d58_contrasts.csv`, `d62_contrast.json` and `d65_detection.csv`). Partitions 1 to 5 are the files' primary and rep1 to rep4; 6 is rep6.

## Figure 1
- `results/figures/dph2027/fig1_per_class_recall.png` and `.pdf`, drawn by `code/analysis/round4/dph_figure.py` from `d65_per_class.csv`. Class sizes (n) are the cohort counts in that file.

## Conclusion
- **Same 568 children:** as above.
- **86.3% to 80.4% [11]:** Elola et al. 2023 (PMC10482086), unweighted mean sensitivity in cross-validation vs hidden test.
- **100 patients aged 16 to 85 in Jordan, AUROC 0.405:** ages from the dataset's annotation sheet (independent audit); `results/tables/round4/jordan_transfer.csv`, row MR+TR+AR: 0.405 [0.343, 0.467]; `docs/decisions.md` D59. These were CirCor-trained recording-level models from this project (D45), not B4.
- **120 records with a murmur:** as in Methods.

## Changes from earlier drafts
- The CinC drafts say "about 16% of murmurs were still called normal" and "blowing 0.39" (five-partition means from an unsaved script). The saved D65 values are 15% and 0.40 over six partitions. Update `docs/cinc2027/` to the saved numbers before that submission.
- The CinC abstract says "the only one of 14 changes tested in that round"; the D53 to D58 results table has 12 arms.
