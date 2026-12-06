# Code for "Describing Children's Heart Murmurs from Four-Spot Stethoscope Recordings"

The data (CirCor DigiScope v1.0.3) is not included. Download it from https://physionet.org/content/circor-heart-sound/1.0.3/ and unzip it into `data/raw/` (`code/src/heart_murmur/support/data/download.py` does this and checks every file's SHA-256).

## Setup
Python 3.12 with the packages in `requirements.txt`. Run everything from the project root with `PYTHONPATH=code/src`.

## Order of steps
1. `python -m heart_murmur.support.data.build_tables` and `python -m heart_murmur.support.data.make_patients`: build the patient and recording tables and the labels.
2. `python -m heart_murmur.support.data.splits`: the child-grouped outer and inner folds. Use `HM_SPLIT_TAG=rep1 ... --rank 1` (and rep2, rank 2) for the extra partitions.
3. `python code/model_c_simple/model_c_simple.py`: the final model, C-simple, end to end (features, nested cross-validation, predictions saved to `results/experiments/simple_c/<partition>/predictions_one_file.csv`, scores printed).
4. `python code/analysis/trained_heartbeat_finder.py primary`: the trained heartbeat finder (fully automatic version).
5. `python code/analysis/model_c_probabilities.py expert primary` (or `trained`): C-simple with class probabilities saved, on any partition.
6. Baselines and comparison models: `python -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b0_class_weighted.yaml --full-mode ...` and `python -m heart_murmur.run.train_test_model_m --config code/configs/model_m/m_attention_mtl.yaml --full-mode ...`.
7. `python code/analysis/overnight/diag/diagnostics_full.py primary`: every metric in the report (ROC/AUC, confusion matrices, calibration, error breakdowns, label stability).
8. `python final_project/make_figures.py`: every figure in the report, drawn from the saved results.

`code/analysis/overnight/grid/` holds the pre-registered configuration search and its shuffled-label negative control; `code/analysis/overnight/d46_verdict.py` applies its decision rule. `code/analysis/overnight/round2/` holds the follow-up experiments (decision D50 in `docs/decisions.md`): `cells.py`, `joint_decoding.py`, `oof_analyses.py` and `r3_tabicl.py` (needs `tabicl`, see `requirements.txt`). `code/README.md` maps every file.
