# Heart murmur

A research model that listens to a child's heart at the four standard chest spots (aortic, pulmonary, tricuspid,
mitral) and writes a cardiologist-style murmur report. By Connor Cui.

> Research prototype only. This is not a medical device and makes no diagnostic claims.

Doctors usually catch murmurs with a stethoscope, and describing them well takes years of training. A tool like this
could one day help decide which children should see a specialist, especially where specialists are hard to reach.

## Highlights

- **Beats the published baseline by a wide margin.** The first main model scored 0.590 against the reimplemented
  baseline's 0.456, a gain of +0.134 [+0.092, +0.180].
- **The best model, B4, scores 0.697,** and its lead was confirmed on a fresh data partition held back for that purpose.
- **Fully automatic.** A heartbeat finder trained on expert marks lets C-simple run without expert annotation, at the
  same accuracy.
- **Finds where the murmur is loudest** 59% of the time, against 32% for the most common answer.
- **Built for scrutiny.** Every comparison is declared before its result is seen, and intervals are computed over
  children so one child's recordings never count twice.
- **Aimed at Computing in Cardiology (CinC) 2027.**

## What the report says

Whether a murmur is present and, for systolic murmurs, the spot where it is loudest, its grade, timing, shape, pitch
and quality. The data is CirCor DigiScope, a public set of heart recordings from 942 children.

## How it is tested

- A published baseline (MFCC audio features with random forest or XGBoost, one model per chest spot) is reimplemented
  and compared on exactly the same children and folds.
- Every comparison and its decision rule is written in `docs/decisions.md` before the result is looked at.
- Intervals come from a paired bootstrap over children, so several recordings from one child never count as separate
  evidence. Folds are grouped by child, and every model choice is made inside the training folds.
- Each result is repeated on several fold partitions, and the main ones are confirmed on a fresh partition.

## Results so far

The main score is the macro unweighted mean recall over timing, shape, pitch and quality (higher is better).

| Model | What it is | Result |
|---|---|---|
| B0 | The published baseline, reimplemented (class-weighted) | 0.456 |
| M | Frozen AST audio features with an attention model over all four spots | 0.590; M minus B0 = +0.134 [+0.092, +0.180] |
| C-simple | The project's own heartbeat-cycle features with four scikit-learn method families | 0.633 to 0.644 across three partitions |
| **B4** | The average of C-simple and a multi-task network | Better than C-simple on all five partitions (+0.042 to +0.070); confirmed on a fresh partition: 0.697 vs 0.634, +0.063 [+0.036, +0.092] |

The final primary endpoint still needs Connor's sign-off. Every number traces to a saved file: start with `REPORT.md`,
then `docs/decisions.md` for the latest rounds. The target venue is Computing in Cardiology (CinC) 2027.

## Model history

**Main model (since 2026-11-23, D34):** course-methods model C. It uses the project's own heartbeat-cycle features and scikit-learn pipelines (logistic regression, LDA, PCA/PLS, SVM, trees, MLP and others), chosen per attribute by nested cross-validation, with no pretrained network. On all three fold partitions it is non-inferior to the earlier AST-attention model M (+0.040 to +0.045 on the primary endpoint), but not shown to be better. Which course topics are used where, and how validation and overfitting are handled: `docs/course_methods.md`. C's gain over M comes from the cycle features, which need expert S1/S2 segmentation: with automatic segmentation C falls below M (D36). A heartbeat finder trained on the experts' marks (D42, `code/analysis/trained_heartbeat_finder.py`) removes that limitation: the fully automatic C-simple scores the same as with expert marks on all three partitions. To reproduce it, run `bash code/scripts/reproduce_model_c.sh` (about 50 min per partition on a 6-core laptop CPU with 3 workers).

**Presented version since 2026-11-28 (D39): C-simple.** The same model with the menu cut from 13 method families to the 4 that each have a clear reason for this data: L2 logistic regression, L1 logistic regression, PLS-DA → logistic regression, and PCA → LDA. By the rule declared before its results, it is as good as the 13-family C on all three partitions (main score 0.644, 0.633, 0.637 against C's 0.635, 0.631, 0.638), so the simpler menu is presented. The 13-family C is kept unchanged as the reference.

## Where model C is
| What | File |
|---|---|
| Settings | `code/configs/model_c/c_cycle.yaml` |
| Features (frequency cleaning, loudness per band and heartbeat bin) | `code/src/heart_murmur/methods/features/heartbeat_cycle_features.py` |
| The methods (scaling, PCA, PLS-DA, LDA, logistic regression, ...) | `code/src/heart_murmur/methods/models/model_c_course_methods.py` |
| Nested cross-validation (choosing a method without touching test children) | `code/src/heart_murmur/run/train_test_model_c.py` |
| C-simple (the 4-family version, built from C's saved results) | `code/analysis/model_c_simple_4_methods.py` |
| C's results | `results/experiments/20261123-003546_c_cycle_full/` (and `..._split-rep1`, `..._split-rep2`) |
| C-simple's results and its comparison with C and M | `results/experiments/simple_c/`, `results/tables/simple_c/` |

Run folders are named `<date>-<time>_<model>_full`: `20261123-003546_c_cycle_full` is model C started on 2026-11-23 at 00:35:46. `_split-rep1` and `_split-rep2` are the same model on the two other ways of splitting the children into folds.

## Data
[CirCor DigiScope Phonocardiogram Dataset v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/) (PhysioNet, ODC-By 1.0, DOI 10.13026/tshs-mw03). The public release has 942 patient records (872 distinct children) and 3,163 recordings. Of these, 598 patients have all four spots. See `docs/data_card.md`.

## Baseline paper
Nogueira et al., "Towards Automatic Heart Murmur Characterization from Multi-spot Phonocardiograms" ([arXiv 2611.03654](https://arxiv.org/abs/2611.03654)). They report late-fusion UMS of 85.6–93.8 on a 735-patient cohort, but that cohort was drawn from all 1,568 CirCor patients, including non-public data. It cannot be rebuilt from the public release, so their numbers are context only. We re-implement their method on our own public-data folds. Details: `agents/literature/reports/Multi spot murmur characterization.md`.

## Folder layout
Code, inputs, outputs and writing are kept apart, following Wilson et al. 2017 ("Good enough practices in scientific computing") and Noble 2009. AI-agent work has its own folder.

```
heart-murmur/
├── README.md  REPORT.md  requirements.txt
│
├── code/                 EVERYTHING YOU RUN OR EDIT (full map: code/README.md)
│   ├── src/heart_murmur/ the Python package
│   │   ├── methods/      the methods tried: features/ (sound -> numbers) and models/ (C, M, B0)
│   │   ├── run/          programs that train and test a method, or compare two
│   │   └── support/      not methods: data, labels, folds, scoring, paths
│   ├── configs/          settings per experiment: model_c/, model_m/, baselines/, plus datasets.yaml
│   ├── scripts/          reproduce_model_c.sh; checks/, data/, helpers/, past_runs/
│   ├── analysis/         checks on saved results (learning curve, simpler C, power, readouts)
│   ├── tests/            unit and leakage tests (pytest)
│   └── archive/          tried but never finished (D37 and two never-run settings); not used
│
├── data/                 INPUTS ONLY (never edited by hand)
│   ├── raw/              CirCor zip + untouched extraction (git-ignored)
│   ├── interim/          hash-keyed feature caches; synthetic test workspaces (git-ignored)
│   ├── processed/        patients.csv, recordings.csv, label_audit.json
│   ├── splits/           primary fold assignment; splits_rep1/, splits_rep2/ = replicate partitions (D28)
│   └── external/models_cache/   downloaded pretrained weights: AST, CNN14 (git-ignored)
│
├── results/              EVERYTHING GENERATED
│   ├── experiments/      one folder per run: config.yaml, log.txt, predictions*.csv, metrics.json, manifest.json
│   ├── tables/           comparisons, endpoints, stratum tests, partition summary
│   ├── figures/
│   └── run_logs/         batch-script logs and .done markers (full_run, repeated_partitions, *_arms, setup)
│
├── docs/                 HUMAN-FACING DOCUMENTS
│                         decisions.md (D1-D33), evaluation_protocol.md, student_guide.md, progress_log.md,
│                         gaps_and_next_steps.md, compliance_review.md, ai_log.md, data_card.md, method_plan.md, ...
│
└── agents/               WORK DONE BY AI AGENTS
    ├── literature/       deep-research notes (research_notes/) and synthesised reports (reports/)
    └── reviews/          independent reviews and the responses to them
```

The layout changed on 2026-11-22 (D33). Files inside `results/experiments/` and `results/run_logs/` are historical records and still mention the old paths (`experiments/`, `src/`, `configs/`).

## Setup (Git Bash, run from the project root; for PowerShell, set `$env:PYTHONPATH="code/src"` instead of the prefix)
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.support.data.download        # download, SHA256-verify, extract
PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.support.data.build_tables
PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.support.data.make_patients
PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.support.data.splits
.venv/Scripts/python.exe -m pytest -q code/tests
bash code/scripts/checks/smoke_all.sh                                           # <=20 patients, no metrics
```
The original scripts still work: `python code/scripts/data/download_data.py` (now delegates to `heart_murmur.support.data.download`) and `python code/scripts/data/check_data.py`.

## Reproducing the real-data results from a fresh clone
1. Do the setup steps above. The tables, splits, configs and every run's predictions and metrics are in the repo. The raw audio, feature caches and model weights are not, because they are large or under someone else's licence.
2. Encoder weights:
   - **AST** (`MIT/ast-finetuned-audioset-10-10-0.4593`, BSD-3) downloads from Hugging Face on first use into `data/external/models_cache/`.
   - **CNN14-8k** (CC-BY 4.0) must be downloaded by hand from Zenodo record 3987831 (file `Cnn14_8k_mAP=0.416.pth`) and saved as `data/external/models_cache/panns/Cnn14_8k_mAP=0.416.pth`. The loader checks its MD5 hash.
3. Run the arms:
   ```bash
   bash code/scripts/past_runs/full_run.sh
   bash code/scripts/past_runs/repeated_partitions.sh
   ```
   Both are resumable. `full_run.sh` runs two lanes in parallel; on a machine with under 8 GB of RAM, use `code/scripts/past_runs/full_run_resume_b.sh`, which runs one step at a time. CPU only: AST extraction took about 5.4 h, and each MFCC baseline about 1.5–2 h.
4. Comparisons and analyses: the commands are in `REPORT.md` §11.

Numbers reproduce up to library versions (pinned in `requirements.txt`). The manifest in each run folder records the code hash, commit, dataset version and fold partition used.

## Testing without real patients
```bash
FRESH=1 bash code/scripts/checks/synthetic_e2e.sh   # synthetic CirCor-format data, whole pipeline incl. metrics
```
This writes only to `data/interim/synthetic_ws/` (git-ignored). Its numbers only show that the code can learn a planted synthetic signal.

## ISEF notes
- Write the research plan, abstract and poster in your own words. ISEF does not allow generative AI for those.
- The real-data runs were done for a class project before any ISEF forms existed. If this goes to ISEF, disclose that and never backdate forms (`docs/compliance_review.md`).
- Log AI help for Form 2A. The AI's contributions are listed in `docs/ai_log.md`.
