# Independent number audit: docs/dph2027/abstract.md

I recomputed everything with my own scripts in this folder (`audit.py`, `more.py`, `miss2.py`, `boot.py`, `b0cls.py`). I did not import or read the author's round-4 analysis scripts, `numbers.md` or `table1.csv`.

## Sources and definitions

- **Cohort:** `data/processed/patients.csv`, filtered to `has_all_four_spots` and sorted by patient_id (598 rows). This order matches the saved arrays: B0-cw `y_true` matched my labels exactly for every task and partition. Labels come from `y_<task>_A`, with classes in the order Normal first.
- **C-simple:** the round-3 grid cell with `clf=csimple, seg=expert` in `results/experiments/overnight_grid/<part>_real/cells/*.npz`, key `<task>__test` (598×K). I found it by scanning each cell's meta. rep6 has only the expert cell. D52 and D60 name the expert cell as the reference.
- **MR:** `results/experiments/round4/<part>/d58_MR_<task>.npz`, key `test`.
- **B4:** (C-simple + MR) / 2, predicted class = argmax.
- **B0-cw:** the column `y_pred` in the three `predictions.csv` files. The other column, `y_pred_meanprob_rule`, gives B4 − B0 of +0.265 to +0.273, which does not match the abstract.
- **Main score:** mean over timing, shape, pitch and quality of macro recall over the classes present, with records missing a label excluded.
- **Presence label:** murmur if the timing label is not Normal (118), no murmur if it is Normal (465), excluded if missing (15).

## Evidence table

| # | Claim (section) | Reported | Recomputed (full precision → rounded) | File / method | Verdict |
|---|---|---|---|---|---|
| 1 | Public records (Methods) | 942 | 942 rows | patients.csv | match |
| 2 | Test cohort records (Methods) | 598 | 598 (`has_all_four_spots` and `has_all_four_valid` both 598) | patients.csv | match |
| 3 | Children (Intro, Methods, Conclusion) | 568 | 568 unique group_id in the cohort | patients.csv | match |
| 4 | With a murmur / without / unknown | 120 / 465 / 13 | Present 120, Absent 465, Unknown 13 | patients.csv `Murmur` | match |
| 5 | Partial-site records, training only | 344 | 942 − 598 = 344 | patients.csv | match |
| 6 | 835 features per site; 17 linear setups | 835; 17 | `nfeat` = 3,340 = 4 × 835; the cell meta grid lists 17 setups | C-simple cell npz | match |
| 7 | Nested 5×4 CV grouped by child | 5×4, grouped | 5 outer and 4 inner folds; no group_id split across outer folds (checked on primary and rep6) | data/splits*/ | match |
| 8 | Chance is 0.271 | 0.271 | mean(1/4, 1/4, 1/4, 1/3) = 0.27083 → 0.271 | arithmetic | match |
| 9 | T1 Linear, partitions 1 to 6 | .644 .633 .637 .645 .625 .634 | .64441 .63324 .63677 .64534 .62547 .63381 → .644 .633 .637 .645 .625 .634 | own macro recall | match (all 6) |
| 10 | T1 Combined, partitions 1 to 6 | .687 .689 .685 .700 .696 .696 | .68650 .68862 .68490 .69992 .69580 .69647 → .687 .689 .685 .700 .696 .696 | own | match (all 6; primary .686504 is close to the rounding boundary but correct) |
| 11 | T1 Difference, partitions 1 to 6 | +.042 +.055 +.048 +.055 +.070 +.063 | +.042098 +.055381 +.048126 +.054578 +.070323 +.062664 | own | match (all 6) |
| 12 | Intro range "+0.042 to +0.070" | +0.042 to +0.070 | min +0.0421 (primary), max +0.0703 (rep4) | own | match |
| 13 | Mean main score, linear → combined (Results) | 0.637 → 0.692 | 0.636507 → 0.637; 0.692036 → 0.692 | own, 6-partition mean | match (see note A) |
| 14 | T1 Difference 95% CIs, partitions 1 to 5 | [.012,.074] [.029,.081] [.024,.072] [.026,.085] [.044,.099] | file: [.0117,.0739] [.0292,.0813] [.0237,.0725] [.0263,.0854] [.0437,.0991] | d58_contrasts.csv, "B4 - ref, MAIN"; checked against the file, not recomputed | match with file. The file's point values (a, b, diff) equal mine to ≥10 digits. My own bootstrap (different seed and stratification) gives [.011,.072] [.030,.080] [.024,.073] [.026,.084] [.044,.097], all within 0.003 |
| 15 | Fresh partition +0.063 [0.036, 0.092] (Intro, T1) | +0.063 [0.036, 0.092] | diff 0.062664 (mine); file CI [0.03590, 0.09243] | d62_contrast.json; CI checked against the file | match. My bootstrap gives [.034, .091] |
| 16 | Rep6 shape gain +0.102 [0.035, 0.176]; largest of the four tasks | +0.102 [.035, .176] | shape +0.101568 → +0.102 (timing +.067, pitch +.036, quality +.046); file CI [.03484, .17575] | own + d62_contrast.json | match |
| 17 | B4 − B0-cw "+0.213 to +0.230" on 3 partitions | +0.213 to +0.230 | primary +0.230331, rep1 +0.225407, rep2 +0.213220 | own (B0 `y_pred`); d65_baseline.csv agrees exactly | match |
| 18 | Gain "mostly on classes the recipe almost never predicted, such as mid-systolic timing and low pitch" | qualitative | B0-cw recall (3-partition mean): Mid 0.028 (0, 0, 0.083), Low 0.061 (0, 0.091, 0.091). Rare-class recall gains (Early, Mid, Decrescendo, Diamond, Low, Medium, Blowing) make up about all of the +0.22. B0 does predict Mid 5 to 10 times and Low 14 to 30 times per partition, mostly wrongly | own | match in substance (see note C on wording) |
| 19 | Detection AUROC, partitions 1 to 6 (T1) | .965 .964 .958 .967 .957 .967 | .96541 .96446 .95786 .96718 .95659 .96720 | own `roc_auc_score`, P(murmur) = 1 − mean P(Normal), 118 vs 465 | match (all 6) |
| 20 | Mean AUROC 0.963, range 0.957 to 0.967 (Intro, Results) | 0.963 (0.957–0.967) | 0.963120; min 0.95659, max 0.96720 | own | match |
| 21 | Detection AUROC 95% CIs, partitions 1 to 6 | [.947,.982] [.943,.982] [.932,.979] [.948,.983] [.931,.977] [.949,.983] | file: [.94689,.98170] [.94306,.98169] [.93187,.97857] [.94791,.98271] [.93075,.97678] [.94946,.98331] | d65_detection.csv; checked against the file, not recomputed | match with file. The file's AUROC/sens/spec equal mine. My bootstrap is within 0.003 on every bound |
| 22 | Sensitivity averaged 0.92 at P ≥ 0.5 | 0.92 | 0.91808 (range 0.881 to 0.941) | own | match |
| 23 | Specificity averaged 0.88 | 0.88 | 0.88459 (range 0.869 to 0.910) | own | match |
| 24 | "About 15% of murmur records labelled Normal" per descriptor (B4) | ~15% | 0.15045 → 15%, using D65's definition (murmur = timing-based presence, among records labelled for that task) | own | match (see note B: depends on definition) |
| 25 | Linear model 17% | 17% | 0.17063 → 17% (same definition) | own | match |
| 26 | Recall for blowing murmurs 0.40 (B4, six-partition mean) | 0.40 | 0.40252 (range 0.340 to 0.472) | own | match |
| 27 | "Only one of 12 changes declared in that round to pass" | 1 of 12 | The D53–D58 results table lists 12 arms (E, S, N1, N2, P1, P2, B1, R, T, MR, CL, B4); only B4 is Better (5 of 5) | docs/decisions.md | match with the table (see note D) |
| 28 | "Small networks alone and pretraining on outside recordings scored lower" | qualitative | N1 −0.030, N2 −0.041, P1 −0.075, P2 −0.040 mean vs C-simple, 0 of 5 lower bounds above 0 | decisions.md table | match |
| 29 | Jordan: 100 people, AUROC 0.405 for regurgitation | 100; 0.405 | jordan_transfer.csv "MR+TR+AR" auroc 0.405 [0.343, 0.467]; 400 wav files from 100 patient IDs (+1 ME file) | jordan_transfer.csv; wav filenames | match |
| 30 | Jordan patients are "adults" | adults | Annotation sheet ages for the 100 recorded patients: 16 to 85; **two are 16** | Heart Data_Annotation.xlsx (read with zipfile; openpyxl not installed) | minor wording issue (note E) |
| 31 | "Same stethoscope model" (Jordan) | — | Not checkable from data; D59 states Littmann 3200 at 4 kHz | decisions.md D59 | could not check (documentation only) |
| 32 | 64-unit shared layer, frozen LR start, 942 training records for MR, 2,000 resamples | — | Method descriptions from D58/D62. Not recomputed: the d58 code is excluded from this audit, and d62_contrast.json does not store n_boot | — | could not check |
| 33 | Published grading model lost about six points [11] | — | literature number, out of scope | — | not checked |

## Mismatches

No number in the Introduction, Methods, Results, Table 1 or Conclusion disagrees with my recomputation, even in the last digit. Every saved CI I compared (d58_contrasts.csv, d62_contrast.json, d65_detection.csv, d65_baseline.csv) rounds to the abstract's value, and the point values in those files equal my own to ≥10 digits.

Notes worth acting on (none is a wrong number):

- **A. Table 1 rounding.** Reader arithmetic on Table 1 does not quite close. Linear + Difference ≠ Combined at 3 decimals on rows 1, 2 and 6:
  - row 1: .644 + .042 = .686, table shows .687
  - row 2: .633 + .055 = .688, table shows .689
  - row 6: .634 + .063 = .697, table shows .696

  Averaging the rounded Linear column gives 0.636, against 0.637 in the text. All are rounding effects; the full-precision values are correct. A footnote such as "computed from unrounded values" would head off a reviewer query.
- **B. The "about 15%" figure depends on the definition.** It holds when "murmur records" means the 118 with a non-Normal timing label, restricted to records labelled for that task: B4 0.150, linear 0.171, MR 0.110, the same as D65. Other definitions give:
  - each task's own non-Normal label: B4 0.156 (16%), linear 0.173
  - `Murmur == Present` (120 records): B4 0.158 (16%), linear 0.177 (18%)

  The detection results also use 118 murmur records, not the 120 the Methods quote. That is correct (2 Present records have no timing label), but the abstract never says so.
- **C. "Almost never predicted".** The recipe does predict Mid (5 to 10 times) and Low (14 to 30 times) per partition. It almost never gets them right: recall is 0.028 for Mid and 0.061 for Low. "Almost never recognised" would be exact.
- **D. "12 changes declared in that round".** This matches the D53–D58 table. decisions.md also titles D52 (arms A and B) "Round 4", which would make 14 changes. B4 is still the only pass, so only the count depends on where the round starts.
- **E. Jordan "100 adults".** Two of the 100 recorded patients are aged 16 in the dataset's annotation sheet. "100 patients aged 16 to 85" or "mostly adult" would be exact.
- **Side note outside the abstract.** decisions.md D62 says "B4 0.697" on rep6. Recomputed, it is 0.69647 → 0.696, so the abstract is right and the decisions log is off by one in the last digit.
