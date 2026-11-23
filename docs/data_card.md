# Data card — CirCor DigiScope Phonocardiogram Dataset v1.0.3 (as used here)

All numbers below were extracted from the local files by code:
- `code/src/hm/data/build_tables.py` → `data/processed/patients_raw.csv`, `recordings.csv`, `build_tables_summary.json`
- `code/src/hm/data/make_patients.py` → `data/processed/patients.csv`, `label_audit.json`
- `code/src/hm/data/audit_report.py` → `results/tables/data_audit_summary.json`

Documentation facts (definitions, protocol) come from `agents/literature/research_notes/Multi spot murmur characterization/circor_label_definitions.md`, which has quotes and links.

## Source and integrity
- **Source:** https://physionet.org/content/circor-heart-sound/1.0.3/ (DOI 10.13026/tshs-mw03). Licence: Open Data Commons Attribution v1.0, so attribution is required. Dataset paper: Oliveira et al., IEEE JBHI 2022, doi:10.1109/JBHI.2021.3137048.
- **Download:** official zip, 471,283,852 bytes, sha256 `8c8126c36f3b566b898a4d16f78e2370790fe2eec85a0ac30f7cb2109b23616d`, on 2026-11-17.
- **Integrity:** all 10,434 files listed in the official `SHA256SUMS.txt` (fetched separately from physionet.org and identical to the copy in the zip) verified with `sha256sum -c`: 0 failures.
- **Location:** originals kept untouched in `data/raw/` (git-ignored).
- **Contents:** 942 patient `.txt` files and 3,163 `.wav`, `.hea` and `.tsv` files each. `training_data.csv` matches the `.txt` headers for every patient and field (0 mismatches).
- **Scope:** this is only the public Challenge-2022 *training* portion, 942 of 1,568 patient encounters. The hidden validation and test portions are not public.

## Recordings
| Item | Value |
|---|---|
| Recordings by location | MV 861, AV 800, PV 766, TV 732, Phc 4 |
| Sampling rate | 4,000 Hz for all 3,163 recordings |
| Duration (s) | min 5.15, median 21.46, mean 22.87, max 64.51 |
| Mean duration by campaign | CC2014 28.73 s, CC2015 19.09 s (campaign confound) |
| Shorter than 10.24 s (AST chunk) | 127 |
| Repeated recordings at a spot (`AV_1`, `AV_2`, …) | 43 recordings across 17 patients |
| Phc (other location) | 4 recordings, 3 patients; excluded from the four-spot model |
| Header length ≠ wav length, NaN, flat or wrong fs | 0 |
| Recordings with > 1% clipped samples | 20 (kept, flagged in `recordings.csv`) |
| `.tsv` segmentation missing | 0. 1 recording has no annotated S1. **5 recordings** (2 primary-spot recordings in the four-spot cohort) have no S1 that starts a full 3 s window, so they use the centre-window fallback. |
| Fraction of recording with S1–S4 labels | median 0.523; label 0 regions were never expert-checked |

## Patients
| Item | Value |
|---|---|
| Patients (records) | 942 |
| Distinct children | 872, because 140 records name another public record via `Additional ID` (same child in 2014 and 2015). Splits group on this. |
| Murmur status | Absent 695, Present 179, Unknown 68 |
| Campaign | CC2015 557, CC2014 385 |
| Age group | Child 664, Infant 126, Adolescent 72, Neonate 6, missing 74 |
| Pregnant | 70 |
| Diastolic murmur annotated | 5 patients; not modelled |
| Present but no systolic label | 1 patient; ineligible for attribute tasks |
| `Outcome` | A clinical-notes/echo judgement, *not* a murmur label: 263 Absent-murmur patients are Outcome = Abnormal. Not used as a target or input. |

### Spot coverage
Patients with all four of AV/PV/TV/MV: **598**. The rest have 3 (120), 2 (162) or 1 (62). Coverage is worse for Unknown-murmur patients: only 13 of 68 have four spots.

| Spots recorded | Absent | Present | Unknown |
|---|---|---|---|
| 4 | 465 | 120 | 13 |
| 3 | 89 | 21 | 10 |
| 2 | 105 | 28 | 29 |
| 1 | 36 | 10 | 16 |

## Labels and per-task eligibility (four-spot cohort, Formulation A)
| Task | n eligible | Normal | Murmur classes | Not eligible (reason) |
|---|---|---|---|---|
| Grading | 584 | 465 | Soft (I–II/VI) 73, Loud (III/VI) 46 | Unknown 13, no systolic label 1 |
| Timing | 583 | 465 | Early 41, Mid 12, Holo 65 | + Late-systolic 1 |
| Shape | 583 | 465 | Decrescendo 24, Diamond 22, Plateau 72 | + Crescendo 1 |
| Pitch | 584 | 465 | Low 55, Medium 33, High 31 | |
| Quality | 583 | 465 | Blowing 53, Harsh 65 | + Musical 1 |
| Presence | 598 | Absent 465, Present 120, Unknown 13 | — | — |
| Most-audible location | 120 | — | TV 50, PV 47, MV 14, AV 9 | Absent/Unknown patients |

- **Missing labels are never converted to Normal** (test: `code/tests/test_leakage.py::test_missing_labels_are_not_normal`).
- Formulation B keeps the same murmur classes but only Present patients (n = 118–119).
- In the four-spot cohort, every annotated most-audible location is among that patient's `Murmur locations` (120/120).
- **The murmur is not heard at every spot:** of 120 four-spot murmur patients, it was heard at 1 spot (12), 2 (21), 3 (16), 4 (70) and 5 including Phc (1). Copying the patient label onto every recording, as the paper's per-spot classifiers do, therefore gives "murmur" labels to recordings where the annotator heard none.

## Discrepancies with Nogueira et al. (arXiv 2611.03654)
| Paper | Public v1.0.3 | Explanation |
|---|---|---|
| 735 four-spot patients | 598 | The companion paper (arXiv 2608.21499) selects them "From the total of 1,568 patients", which includes non-public Challenge patients. **Not reproducible from public data.** |
| Normal 625 | 465 | Same cause; the definition of Normal is not stated in the paper. |
| Grading Soft 40 / Loud 70 | Soft 73 / Loud 46 (four-spot); all public: I 104, II 28, III 46 | The paper's 40:70 ratio is the reverse of the public ratio. Its "III–IV/VI" class has no IV in CirCor. Unexplained; possibly a different mapping or the non-public portion. |
| Shape total 731, timing 734, quality 734 (< 735) | Ineligible here: Crescendo, Late-systolic, Musical, no systolic label | Likely the same exclusions, but the paper does not say. |
| Grading UMS 93.81 | mean of its own Table 8 recalls (99.84, 90, 90) = 93.28 | An internal inconsistency in the paper. |

## Label quality caveats (from documentation)
- One annotator labelled all murmurs, with no inter-rater agreement reported.
- Attributes describe the murmur at its most-audible spot.
- **Grade ≈ number of spots where the murmur was heard.** In the four-spot cohort, I/VI: 46 heard at < 4 spots, 0 at all 4. II/VI: 2 and 25. III/VI: 0 and 46 (`results/tables/data_audit_summary.json`). This follows the documented rule that I/VI partly means "not heard at all locations". A model could predict "grade" by detecting how widely the murmur spreads, so grade results are not pure loudness estimates. III/VI means "III or louder".
- Pitch has no operational definition.
- Unknown means the annotator could not decide, mostly because of poor quality.

## Preprocessing safety
- **Recording-level and safe before splitting** (no cross-patient statistics): band-pass 20–750 Hz, peak normalisation, S1-aligned segment choice (k-means within one recording), MFCC computation, frozen AST forward pass, LayerNorm inside the model (per vector).
- **Fitted on training-fold patients only:** classifiers, class weights, model and n_mfcc selection, early stopping.
- **Annotation-assisted:** S1 onsets come from the expert-checked `.tsv` files. A deployed system would need an automatic segmenter.

## Privacy
The data are de-identified and public. No patient-level rows are reproduced in project documents beyond the IDs in derived CSVs that ship with the public dataset.
