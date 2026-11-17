# Heart murmur

A model that listens to a child's heart at the four standard chest spots (aortic, pulmonary, tricuspid, mitral) and writes a cardiologist-style murmur report. The report says whether a murmur is present and, for systolic murmurs, gives the spot where it is loudest, its grade, timing, shape, pitch and quality.

> Research prototype only. This is not a medical device and makes no diagnostic claims.

**Status (2026-11-17): preparation mode.** Data, labels, folds, pipeline and tests are ready. Scored experiments wait until the ISEF forms are signed; see `docs/compliance_review.md`. No model performance numbers exist yet. Start with `REPORT.md`, then `docs/next_actions.md`.

## Data
[CirCor DigiScope Phonocardiogram Dataset v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/) (PhysioNet, ODC-By 1.0, DOI 10.13026/tshs-mw03). The public release has 942 patient records (872 distinct children) and 3,163 recordings. Of these, 598 patients have all four spots. See `docs/data_card.md`.

## Baseline paper
Nogueira et al., "Towards Automatic Heart Murmur Characterization from Multi-spot Phonocardiograms" ([arXiv 2611.03654](https://arxiv.org/abs/2611.03654)). They report late-fusion UMS of 85.6–93.8 on a 735-patient cohort, but that cohort was drawn from all 1,568 CirCor patients, including non-public data. It cannot be rebuilt from the public release, so their numbers are context only. We re-implement their method on our own public-data folds. Details: `docs/literature/reports/Multi spot murmur characterization.md`.

## Folder layout
```
README.md  REPORT.md  requirements.txt
docs/        progress_log, decisions, next_actions, compliance_review, ai_log, data_card,
             method_plan, evaluation_protocol, review/, literature/{research_notes,reports}
data/raw/        CirCor zip + untouched extraction (git-ignored)
data/interim/    cached MFCC matrices and AST embeddings, hash-keyed (git-ignored)
data/processed/  patients.csv, recordings.csv, label_audit.json
data/splits/     outer_folds.csv, inner_folds.csv, fold_class_counts.csv, splits_meta.json
src/hm/          data/ features/ models/ eval/ utils.py, run_*.py experiment runners
configs/         one YAML per experiment arm
experiments/     one folder per run: config.yaml, log.txt, predictions*.csv, metrics.json, manifest.json
results/         tables/ figures/
tests/           unit + leakage tests
scripts/         smoke_all.sh
```

## Setup (Git Bash; for PowerShell, set `$env:PYTHONPATH="src"` instead of the prefix)
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
PYTHONPATH=src .venv/Scripts/python.exe -m hm.data.download        # download, SHA256-verify, extract
PYTHONPATH=src .venv/Scripts/python.exe -m hm.data.build_tables
PYTHONPATH=src .venv/Scripts/python.exe -m hm.data.make_patients
PYTHONPATH=src .venv/Scripts/python.exe -m hm.data.splits
.venv/Scripts/python.exe -m pytest -q tests
bash scripts/smoke_all.sh                                           # <=20 patients, no metrics
```
The original scripts still work: `python src/download_data.py` (now delegates to `hm.data.download`) and `python src/check_data.py`.

The FULL-mode experiment commands are in `docs/next_actions.md`.

## Testing without real patients
```bash
FRESH=1 bash scripts/synthetic_e2e.sh   # synthetic CirCor-format data, whole pipeline incl. metrics
```
This writes only to `data/interim/synthetic_ws/` (git-ignored). Its numbers only show that the code can learn a planted synthetic signal.

## ISEF notes
- Write the research plan, abstract and poster in your own words. ISEF does not allow generative AI for those.
- Get Forms 1, 1A, the research plan and 1B completed and signed before running experiments.
- Log AI help for Form 2A. The AI's contributions are listed in `docs/ai_log.md`.
