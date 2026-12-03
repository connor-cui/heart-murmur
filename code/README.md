# What's in `code/`

Reorganised on 2026-11-28 (D40) so the folder and file names say what each thing is. Nothing was deleted. The three pieces that never produced a result were moved to `archive/`.

```
code/
├── model_c_simple/          START HERE: the presented model in one plain file (like the CS4320 class code)
├── src/heart_murmur/        the Python package
│   ├── methods/             THE METHODS: everything the project tried
│   │   ├── features/        turning heart sounds into numbers
│   │   └── models/          the models that learn from those numbers
│   ├── run/                 programs that train and test a method, or compare two
│   └── support/             not methods: data, labels, folds, scoring, file paths
├── configs/                 settings for each experiment, grouped by model
├── analysis/                one-off checks and summaries run on saved results
├── scripts/                 shell scripts that run whole experiments
├── tests/                   automatic tests (run: pytest code/tests)
└── archive/                 tried but never finished; kept, not used anywhere
```

## `model_c_simple/`: the presented model, in one plain file
`model_c_simple.py` is the whole model in one file, written in the same style as the CS4320 class code: numpy, pandas, `for` loops over folds, and sklearn's `PCA`, `PLSRegression`, `LinearDiscriminantAnalysis` and `LogisticRegression` used directly. From top to bottom it:

1. loads the files: heart-sound recordings, the experts' heartbeat marks, labels and folds;
2. makes the features: frequency cleaning, cutting into heartbeats, loudness per pitch band and heartbeat slice;
3. runs nested cross-validation over the 4 kept methods (L2 LR, L1 LR, PLS-DA → LR, PCA → LDA) for each task;
4. prints the results: macro recall per task, the main score (0.644 on the primary split) and which method was picked in each fold.

It only tests the class methods. Comparisons are kept elsewhere: with the full C in `analysis/model_c_simple_4_methods.py`, with model M through `src/heart_murmur/run/compare_models.py`.

The bigger code in `src/heart_murmur/` is kept because it also runs the full 13-method C and the other models. The one-file menu leaves out shrinkage LDA on all 3,340 features, which inner cross-validation never chose, so the choices are unchanged.

## `methods/`: the methods

### Features: sound to numbers
| File | What it does | Used by |
|---|---|---|
| `audio_cleaning.py` | Loads a recording, filters out noise outside 20 to 750 Hz, picks the 3-second piece to use | B0, B1, M |
| `heartbeat_cycle_features.py` | Cuts each heartbeat into S1, systole, S2 and diastole, and measures loudness in 8 pitch bands × 26 time bins | **C (main model)** |
| `heartbeat_detector.py` | Finds S1 and S2 automatically from the sound, without the experts' marks | the "auto" versions |
| `mfcc_features.py` | MFCCs, the classic speech features the published paper used | B0 |
| `ast_embeddings.py` | Runs each recording through AST, a large pretrained audio network, and keeps its summary numbers | M, B1, C-ast |
| `small_cnn.py` | A small neural network trained from scratch on the 4 kHz audio | M-cnn variants |
| `pretrained_cnn14.py` | CNN14, another pretrained audio network, rebuilt for 8 kHz; `adapt_batchnorm` re-measures its normalisation on heart sounds (D43) | M-cnn14 |

### Models: learning from the numbers
| File | What it is |
|---|---|
| `model_c_course_methods.py` | **Model C**: the course methods (logistic regression, PCA, PLS-DA, LDA, SVM, trees, ...), one picked per task by nested cross-validation |
| `model_m_attention.py` | **Model M**: a neural network that weighs the four chest spots (attention) and predicts all tasks at once |
| `baseline_b0_random_forest.py` | **Baseline B0**: the published paper's method, a random forest per spot, then the most severe spot wins |

## `run/`: programs that use the methods
| File | What it does |
|---|---|
| `train_test_model_c.py` | Trains and tests model C with nested cross-validation |
| `train_test_model_m.py` | Trains and tests model M and its variants |
| `train_test_baseline_b0.py` | Trains and tests baselines B0 and B1 |
| `compare_models.py` | Compares two models on the same children (bootstrap confidence intervals) |
| `location_check.py` | Checks how well the loudest chest spot is found |
| `heartbeat_detector_check.py` | Checks the automatic S1/S2 detector against the experts' marks |

## `support/`: not methods
- `data/`: download the dataset, check files, build label tables (`labels.py`, `build_tables.py`, `make_patients.py`), split children into folds (`splits.py`), make fake test patients (`synthetic.py`), label audit (`audit_report.py`).
- `evaluation/`: scores (`metrics.py`, macro recall and more), per-grade breakdowns, the written murmur report, power analysis.
- `paths_and_helpers.py`: where every folder is, which dataset is in use, the code fingerprint saved with each run.

## `analysis/`: checks on saved results
| File | What it checks |
|---|---|
| `model_c_simple_4_methods.py` | D39: C with only 4 methods vs the full C (now the presented version) |
| `model_c_lda_only.py` | D38: C with only PCA → LDA vs the full C |
| `model_c_learning_curve.py` | D36: does C get better with more children? |
| `model_c_readouts.py` | D34/D36: tables and figures for C |
| `minimum_detectable_difference.py` | the smallest difference this many children can detect |
| `repeated_partitions_summary.py` | results across the three ways of splitting the children |
| `grade_stratum_test.py`, `audibility_readouts.py`, `outcome_readouts.py` | readouts for earlier experiments (D30, D32) |
| `diagnostic_metrics.py` | D42: every metric for every saved method (precision, recall, F1, MCC, kappa, confusion matrices, ROC/PR AUC, calibration, overfitting gap). Write-up: `docs/diagnostics_d42.md` |
| `model_c_probabilities.py` | D42: C-simple again, keeping class probabilities (for ROC/AUC), plus the tuned decision rule (not adopted) |
| `trained_heartbeat_finder.py` | D42: a heartbeat finder trained on the experts' marks (logistic regression + ordered decoder); makes C fully automatic |
| `d42_fixes_readout.py` | D42: did the fixes work? Paired bootstrap comparisons |
| `d43_fixes_readout.py` | D43: did the neural-network fixes work? Same comparisons for the three M fixes |
| `c_simple_plus.py` | D44: C-simple plus the 344 partial-spot children in training and where-in-systole features (`plus`, `extra`, `timing`) |
| `d44_readout.py` | D44: C-simple-plus against C-simple, paired child bootstrap on each partition |
| `d45_outside_data.py` | D45: checks on outside datasets: the trained heartbeat finder on PhysioNet 2016, a recording-level model on HLS-CMDS and BMD-HS |

## `configs/`: settings for each experiment
The file name is the run name: results are in `results/experiments/<date>-<time>_<name>_full`.

**Model C** (`configs/model_c/`)
| File | What changes |
|---|---|
| `c_cycle.yaml` | **the main model**: cycle features, expert heartbeat marks |
| `c_cycle_auto.yaml` | same, but heartbeats found automatically |
| `c_ast.yaml` | same methods, but on AST features instead of cycle features |

**Model M and its variants** (`configs/model_m/`). Each changes one thing from `m_attention_mtl.yaml`.
| File | What changes |
|---|---|
| `m_attention_mtl.yaml` | **model M** itself |
| `m_mean_pool.yaml` | averages the four spots instead of attention |
| `m_single_task_grading.yaml` | learns grading only, not all tasks together |
| `m_no_loc_aux.yaml` | drops the extra "which spot is loudest" task |
| `m_hier_B.yaml` | a different label setup (formulation B) |
| `m_audio_only.yaml`, `m_auto_s1.yaml` | no expert heartbeat marks (sliding windows / automatic S1) |
| `m_cnn14_8k.yaml` | CNN14 features instead of AST |
| `m_cnn14_8k_adabn.yaml`, `m_cnn14_8k_adabn_750.yaml` | D43 fix A: CNN14 with its normalisation re-measured on heart sounds (AdaBN), wider 1,950 Hz input or the usual 750 Hz |
| `m_cnn.yaml`, `m_cnn_ast.yaml` | small CNN features, alone or added to AST (D31) |
| `m_cnn_ensemble.yaml` | D43 fix B: five small CNNs from different random starts, trained longer |
| `m_cycle.yaml`, `m_cycle_ast.yaml`, `m_cycle_auto.yaml`, `m_cycle_ast_auto.yaml` | cycle features, alone or with AST, expert or automatic marks (D29) |
| `m_cycle_trained.yaml` | D43 fix C: cycle features cut by the D42 trained heartbeat finder |
| `m_aud.yaml`, `m_cycle_aud.yaml` | adds a per-spot "was it heard here" task (D30) |
| `m_out.yaml`, `out_only.yaml` | adds or only predicts the clinical outcome, normal or abnormal (D32) |

**Baselines** (`configs/baselines/`)
| File | What changes |
|---|---|
| `b0_late_fusion.yaml` | **baseline B0**: the published paper's method |
| `b0_class_weighted.yaml` | B0 with rare classes weighted up (the fair comparison) |
| `b0_heard_at_spot.yaml` | B0 trained on "heard at this spot" labels |
| `b0_audio_only.yaml`, `b0_auto_s1.yaml` | B0 without expert heartbeat marks |
| `b1_ast_probe.yaml` | **baseline B1**: AST features + logistic regression per spot |

`datasets.yaml` lists the real dataset and the fake test datasets.

## `scripts/`
| File | What it runs |
|---|---|
| `reproduce_model_c.sh` | model C on all three fold splits, plus its comparisons (about 50 min per split) |
| `checks/synthetic_e2e.sh` | the whole pipeline on fake patients: with a planted murmur it must beat chance, without one it must not |
| `checks/smoke_all.sh` | every runner on 20 patients, to catch crashes |
| `data/download_data.py`, `data/check_data.py` | download CirCor and check the files |
| `helpers/commit_steps.sh` | commits each finished step of a long run |
| `past_runs/` | the scripts that produced the earlier results (the first full run, then D28 to D32), kept so they can be rerun |

## `archive/`: never produced a result
| File | Why it's here |
|---|---|
| `own_methods.py`, `test_own_methods.py`, `own_presence_readout.py`, `own_rule.py`, `own_arms.sh`, `c_own.yaml` | D37, model C with the student's own P3 code. The run stopped four times and was withdrawn. |
| `b0_class_weighted_allpatients.yaml`, `m_attention_mtl_allpatients.yaml` | settings for an all-patients cohort that was never run |

## Old names → new names
Older notes (`docs/decisions.md`, `docs/progress_log.md`, run manifests) use the old names.

| Old | New |
|---|---|
| `src/hm/` (package `hm`) | `src/heart_murmur/` (package `heart_murmur`) |
| `hm/features/audio.py` | `methods/features/audio_cleaning.py` |
| `hm/features/cycle.py` | `methods/features/heartbeat_cycle_features.py` |
| `hm/features/segmentation.py` | `methods/features/heartbeat_detector.py` |
| `hm/features/mfcc.py` | `methods/features/mfcc_features.py` |
| `hm/features/embeddings.py` | `methods/features/ast_embeddings.py` |
| `hm/features/cnn_encoder.py` | `methods/features/small_cnn.py` |
| `hm/features/panns_cnn14.py` | `methods/features/pretrained_cnn14.py` |
| `hm/models/course_methods.py` | `methods/models/model_c_course_methods.py` |
| `hm/models/multispot.py` | `methods/models/model_m_attention.py` |
| `hm/models/late_fusion.py` | `methods/models/baseline_b0_random_forest.py` |
| `hm/models/own_methods.py` | `archive/own_methods.py` |
| `hm/run_course.py` | `run/train_test_model_c.py` |
| `hm/run_multispot.py` | `run/train_test_model_m.py` |
| `hm/run_late_fusion.py` | `run/train_test_baseline_b0.py` |
| `hm/run_compare.py` | `run/compare_models.py` |
| `hm/run_location_analysis.py` | `run/location_check.py` |
| `hm/run_segmentation_check.py` | `run/heartbeat_detector_check.py` |
| `hm/utils.py` | `support/paths_and_helpers.py` |
| `hm/data/`, `hm/eval/` | `support/data/`, `support/evaluation/` |
| `src/download_data.py`, `src/check_data.py` | `scripts/data/` |
| `analysis/course_learning_curve.py` | `analysis/model_c_learning_curve.py` |
| `analysis/course_readouts.py` | `analysis/model_c_readouts.py` |
| `analysis/simple_c.py` | `analysis/model_c_simple_4_methods.py` |
| `analysis/simplified_lda.py` | `analysis/model_c_lda_only.py` |
| `analysis/precision_mdd.py` | `analysis/minimum_detectable_difference.py` |
| `scripts/course_arms.sh` | `scripts/reproduce_model_c.sh` |
| `configs/<name>.yaml` | `configs/model_c/`, `configs/model_m/` or `configs/baselines/` |
